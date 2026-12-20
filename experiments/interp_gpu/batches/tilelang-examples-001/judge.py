"""Development-side bundle judge for `tilelang-examples-001` (Issue #235 Wave 1).

Validates a raw Protocol 1 `compare` result bundle (manifest, request commit, DONE
marker, DL-03 platform facts, environment pins, compile_options echo, input/output
SHA-256 digests, shapes, and dtypes), scores every `ok` case against its bundled
Torch reference via `interp.compare.compare`, distinguishes tagged compile/lowering
rejections (`compile_rejected`) from untagged compile or runtime errors, and emits
deterministic JSON or Markdown summaries.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import env, run  # noqa: E402
from gpurun.platform_facts import require_platform  # noqa: E402
from interp import tensorfile  # noqa: E402
from interp.compare import compare, decode  # noqa: E402


def _load_runner():
    spec = importlib.util.spec_from_file_location("tilelang_examples_001_runner", HERE / "runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load_runner()
CASES = RUNNER.CASES

HEX40_RE = re.compile(r"[0-9a-f]{40}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")

PASSING_CLASSIFICATIONS = ("match_bit_identical", "match_within_tolerance")
CLASSIFICATION_ORDER = (
    "match_bit_identical",
    "match_within_tolerance",
    "compile_rejected",
    "compile_error",
    "numerical_mismatch",
    "footprint_mismatch",
    "runtime_error",
    "timeout",
    "input_mismatch",
    "skipped_env",
)


def _extract_error_summary(stderr_path: Path) -> str | None:
    if not stderr_path.is_file():
        return None
    lines = [line.strip() for line in stderr_path.read_text(encoding="utf-8", errors="replace").splitlines()]
    non_empty = [line for line in lines if line]
    if not non_empty:
        return None
    marker = "The above exception was the direct cause of the following exception:"
    if marker in non_empty:
        idx = non_empty.index(marker)
        if idx > 0:
            return non_empty[idx - 1][:240]
    return non_empty[-1][:240]


def inspect_test(test: dict, spec: dict, raw: Path) -> dict:
    """Validate and classify one test directory from a raw result bundle."""
    directory = raw / test["id"]
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    status = meta["status"]
    row = {
        "id": test["id"],
        "wave_group": spec["wave_group"],
        "family": spec["family"],
        "op": spec["op"],
        "control_kind": spec["control_kind"],
        "gpu_status": status,
        "classification": None,
        "vs_torch": None,
        "error_summary": None,
    }

    expected_opts = test["launch"].get("compile_options")
    if expected_opts is not None and meta.get("compile_options") != expected_opts:
        raise ValueError(f"{test['id']}: missing or mismatched compile_options in meta.json")

    if status in ("skipped_env", "input_mismatch", "timeout", "runtime_error"):
        row["classification"] = status
        row["error_summary"] = _extract_error_summary(directory / "stderr.log")
        return row

    expected_inputs = {
        inp["name"]: {
            "match": True,
            "sha256": inp["sha256"],
            "expected_sha256": inp["sha256"],
        }
        for inp in test["inputs"]
    }
    if meta.get("inputs") != expected_inputs or meta.get("repeats") != 1:
        raise ValueError(f"{test['id']}: missing input evidence or wrong repeat count")

    if status == "compile_error":
        if meta.get("outputs") or meta.get("exit_code") != run.COMPILE_ERROR_EXIT:
            raise ValueError(f"{test['id']}: inconsistent compile_error metadata")
        stderr_path = directory / "stderr.log"
        if not stderr_path.is_file():
            raise ValueError(f"{test['id']}: missing stderr.log for compile_error")
        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
        tagged = RUNNER.COMPILE_ERROR_TAG in stderr_text
        row["classification"] = "compile_rejected" if tagged else "compile_error"
        row["error_summary"] = _extract_error_summary(stderr_path)
        return row

    if status != "ok" or set(meta.get("outputs", ())) != {"out/out.tensor", "ref/out.tensor"}:
        raise ValueError(f"{test['id']}: unexpected status {status!r} or output keys")

    out_spec, = test["outputs"]

    def _read_tensor(kind: str):
        rel_name = f"{kind}/out.tensor"
        digest = meta["outputs"][rel_name]
        if not isinstance(digest, str) or not HEX64_RE.fullmatch(digest):
            raise ValueError(f"{test['id']}: invalid output hash for {rel_name}")
        tensor = tensorfile.read(directory / rel_name, digest)
        if tensor.dtype != out_spec["dtype"] or list(tensor.shape) != out_spec["shape"]:
            raise ValueError(f"{test['id']}: wrong output dtype or shape for {rel_name}")
        return tensor

    out_tensor = _read_tensor("out")
    ref_tensor = _read_tensor("ref")
    ref_values = decode(ref_tensor)[0]
    if not spec["allow_nonfinite"]:
        if not all(map(math.isfinite, ref_values)) or not any(ref_values):
            raise ValueError(f"{test['id']}: non-finite or all-zero reference tensor")
    elif not any(v != 0 for v in ref_values if math.isfinite(v)):
        raise ValueError(f"{test['id']}: degenerate special reference tensor")

    vs_torch = compare(out_tensor, ref_tensor, out_spec["sentinel"])
    row["vs_torch"] = vs_torch
    if vs_torch["passed"]:
        row["classification"] = (
            "match_bit_identical" if vs_torch["bit_identical"] else "match_within_tolerance"
        )
    elif vs_torch["footprint"]:
        row["classification"] = "footprint_mismatch"
    else:
        row["classification"] = "numerical_mismatch"
    return row


def judge(raw: Path | str, request_commit: str) -> dict:
    """Judge a complete raw `tilelang-examples-001` result bundle."""
    raw = Path(raw)
    batch = run.load_batch(HERE)
    expected_batch = RUNNER.build_batch()
    if batch != expected_batch:
        raise ValueError("batch.json drift against runner.build_batch()")

    if not isinstance(request_commit, str) or not HEX40_RE.fullmatch(request_commit):
        raise ValueError("request_commit must be a 40-hex SHA")
    if not (raw / "DONE").is_file():
        raise ValueError("incomplete bundle: missing DONE marker")

    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("request_commit") != request_commit
        or any(manifest.get(k) != batch[k] for k in ("batch_id", "protocol", "mode"))
        or manifest.get("limits_exceeded")
        or set(manifest.get("tests", ())) != {t["id"] for t in batch["tests"]}
    ):
        raise ValueError("wrong commit, batch identity, test set, or oversized bundle")

    require_platform(batch, raw)

    machine = json.loads((raw / "env.json").read_text(encoding="utf-8"))
    if any(status != "skipped_env" for status in manifest["tests"].values()):
        if (
            manifest.get("env_mismatch")
            or env.mismatches(batch["requires"], machine)
            or not machine.get("gpus")
            or machine["gpus"][0].get("sm") != 90
        ):
            raise ValueError("wrong GPU platform or tilelang environment pin")

    tests_by_id = {test["id"]: test for test in batch["tests"]}
    rows = []
    for spec in CASES.WAVE1_CASES:
        test = tests_by_id[spec["id"]]
        row = inspect_test(test, spec, raw)
        if row["gpu_status"] != manifest["tests"][spec["id"]]:
            raise ValueError(f"{spec['id']}: meta.json status disagrees with manifest.json")
        rows.append(row)

    counts = {name: 0 for name in CLASSIFICATION_ORDER}
    by_wave = {}
    for row in rows:
        cls = row["classification"]
        counts[cls] += 1
        bucket = by_wave.setdefault(
            row["wave_group"],
            {"total": 0, "counts": {name: 0 for name in CLASSIFICATION_ORDER}},
        )
        bucket["total"] += 1
        bucket["counts"][cls] += 1

    all_passed = all(row["classification"] in PASSING_CLASSIFICATIONS for row in rows)
    return {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "tilelang_pin": CASES.TILELANG_PIN,
        "total_cases": len(rows),
        "counts": counts,
        "by_wave": by_wave,
        "all_passed": all_passed,
        "rows": rows,
    }


def _fmt_float(value) -> str:
    if value is None:
        return "-"
    if value == 0:
        return "0"
    return f"{value:.3g}"


def render_markdown(report: dict) -> str:
    """Render a deterministic Markdown summary table from a judged report."""
    lines = [
        f"# `{report['batch_id']}` Development-Side Verdict",
        "",
        f"- Request commit: `{report['request_commit']}`",
        f"- Total cases: {report['total_cases']}",
        f"- All passed: `{report['all_passed']}`",
        "",
        "| Case | Wave | Family | Kind | GPU status | Classification | Footprint | Gate 1e-2 | Strict fp32 | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["rows"]:
        vs = row["vs_torch"]
        if vs is None:
            fp = gate = strict = max_abs = max_rel = max_ulp = "-"
        else:
            fp = str(vs["footprint"])
            gate = str(vs["gate"])
            strict = "-" if vs["strict"] is None else str(vs["strict"])
            max_abs = _fmt_float(vs["max_abs"])
            max_rel = _fmt_float(vs["max_rel"])
            max_ulp = str(vs["max_ulp"])
        lines.append(
            f"| `{row['id']}` | `{row['wave_group']}` | `{row['family']}` | `{row['control_kind']}` "
            f"| `{row['gpu_status']}` | `{row['classification']}` | {fp} | {gate} | {strict} "
            f"| {max_abs} | {max_rel} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to raw results/tilelang-examples-001/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA from announcement.")
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)
    try:
        report = judge(args.bundle, args.request_commit)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
