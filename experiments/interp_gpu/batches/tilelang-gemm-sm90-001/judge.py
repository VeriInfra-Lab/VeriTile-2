"""Development-side bundle judge for `tilelang-gemm-sm90-001` (#98).

Validates a raw Protocol 1 `compare` result bundle (manifest, request commit,
DONE marker, DL-03 platform facts, environment pins, input/output SHA-256
digests, shapes, and dtypes), scores every `ok` case against its bundled Torch
reference via `interp.compare.compare`, distinguishes tagged compile/lowering
rejections (`compile_rejected`) from untagged compile or runtime errors, and
emits deterministic JSON or Markdown summaries.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3] / "scripts")]

from gpurun import env, run
from gpurun.platform_facts import require_platform
from interp import tensorfile
from interp.compare import compare, decode
import runner

HEX40_RE = re.compile(r"[0-9a-f]{40}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")

PASSING_MATCHES = ("match_bit_identical", "match_within_tolerance")
EXPECTED_NON_CONSERVATIVE = ("match_bit_identical", "match_within_tolerance", "compile_rejected")
GROUP_ORDER = (
    "baseline_control",
    "sr",
    "rr",
    "rs_control",
    "rs_trans_a",
    "ss_variants",
    "fragment_copy",
)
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


def _extract_error_summary(stderr_path):
    """Return a concise single-line summary from `stderr.log`, or None."""
    if not stderr_path.is_file():
        return None
    lines = [line.strip() for line in stderr_path.read_text(encoding="utf-8", errors="replace").splitlines()]
    non_empty = [line for line in lines if line]
    if not non_empty:
        return None
    # Prefer the underlying cause right before the chained-exception separator if present.
    cause_marker = "The above exception was the direct cause of the following exception:"
    if cause_marker in non_empty:
        idx = non_empty.index(cause_marker)
        if idx > 0:
            summary = non_empty[idx - 1]
            return summary[:240]
    return non_empty[-1][:240]


def inspect_test(test, spec, raw):
    """Validate and classify one test directory from a raw result bundle."""
    directory = raw / test["id"]
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    status = meta["status"]
    base_row = {
        "id": test["id"],
        "group": spec["group"],
        "kind": spec["kind"],
        "conservative_admits": spec["conservative_admits"],
        "prediction": spec["prediction"],
        "gpu_status": status,
        "classification": None,
        "vs_torch": None,
        "error_summary": None,
    }
    if spec["kind"] == "gemm":
        base_row.update(
            placement=spec["placement"],
            transpose_a=spec["transpose_a"],
            transpose_b=spec["transpose_b"],
            in_dtype=spec["in_dtype"],
            accum_dtype=spec["accum_dtype"],
        )
    else:
        base_row.update(
            layout_mode=spec["layout_mode"],
            src_dtype=spec["src_dtype"],
            dst_dtype=spec["dst_dtype"],
        )

    if status in ("skipped_env", "input_mismatch", "timeout", "runtime_error"):
        base_row["classification"] = status
        base_row["error_summary"] = _extract_error_summary(directory / "stderr.log")
        return base_row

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
        tagged = runner.COMPILE_ERROR_TAG in stderr_text
        base_row["classification"] = "compile_rejected" if tagged else "compile_error"
        base_row["error_summary"] = _extract_error_summary(stderr_path)
        return base_row

    if status != "ok" or set(meta.get("outputs", ())) != {"out/out.tensor", "ref/out.tensor"}:
        raise ValueError(f"{test['id']}: unexpected status {status!r} or output keys")

    out_spec, = test["outputs"]

    def _read_tensor(kind):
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
    if not all(map(math.isfinite, ref_values)) or not any(ref_values):
        raise ValueError(f"{test['id']}: non-finite or all-zero reference tensor")

    vs_torch = compare(out_tensor, ref_tensor, out_spec["sentinel"])
    base_row["vs_torch"] = vs_torch
    if vs_torch["passed"]:
        base_row["classification"] = (
            "match_bit_identical" if vs_torch["bit_identical"] else "match_within_tolerance"
        )
    elif vs_torch["footprint"]:
        base_row["classification"] = "footprint_mismatch"
    else:
        base_row["classification"] = "numerical_mismatch"
    return base_row


def judge(raw, request_commit):
    """Judge a complete raw result bundle and return a deterministic JSON-serializable report."""
    raw = Path(raw)
    batch = run.load_batch(HERE)
    expected_batch = runner.build_batch()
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
    for spec in runner.CASE_SPECS:
        test = tests_by_id[spec["id"]]
        row = inspect_test(test, spec, raw)
        if row["gpu_status"] != manifest["tests"][spec["id"]]:
            raise ValueError(f"{spec['id']}: meta.json status disagrees with manifest.json")
        rows.append(row)

    counts = {name: 0 for name in CLASSIFICATION_ORDER}
    groups = {
        group: {"total": 0, "counts": {name: 0 for name in CLASSIFICATION_ORDER}}
        for group in GROUP_ORDER
    }
    for row in rows:
        cls = row["classification"]
        counts[cls] += 1
        groups[row["group"]]["total"] += 1
        groups[row["group"]]["counts"][cls] += 1

    conservative_rows = [row for row in rows if row["conservative_admits"]]
    non_conservative_rows = [row for row in rows if not row["conservative_admits"]]
    conservative_controls_passed = all(
        row["classification"] in PASSING_MATCHES for row in conservative_rows
    )
    all_clean = conservative_controls_passed and all(
        row["classification"] in EXPECTED_NON_CONSERVATIVE for row in non_conservative_rows
    )

    return {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "tilelang_pin": runner.TILELANG_PIN,
        "total_cases": len(rows),
        "counts": counts,
        "groups": groups,
        "conservative_controls_passed": conservative_controls_passed,
        "all_clean": all_clean,
        "rows": rows,
    }


def _fmt_float(value):
    if value is None:
        return "-"
    if value == 0:
        return "0"
    return f"{value:.3g}"


def render_markdown(report):
    """Render a deterministic Markdown summary table from a judged report."""
    lines = [
        f"# `{report['batch_id']}` Development-Side Verdict",
        "",
        f"- Request commit: `{report['request_commit']}`",
        f"- Total cases: {report['total_cases']}",
        f"- Conservative controls passed: `{report['conservative_controls_passed']}`",
        f"- All clean: `{report['all_clean']}`",
        "",
        "| Case | Group | Conservative | GPU status | Classification | Footprint | Gate 1e-2 | Strict fp32 | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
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
            f"| `{row['id']}` | `{row['group']}` | {'yes' if row['conservative_admits'] else 'no'} "
            f"| `{row['gpu_status']}` | `{row['classification']}` | {fp} | {gate} | {strict} "
            f"| {max_abs} | {max_rel} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to raw results/<batch-id>/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA from announcement.")
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args()
    try:
        report = judge(args.bundle, args.request_commit)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["all_clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
