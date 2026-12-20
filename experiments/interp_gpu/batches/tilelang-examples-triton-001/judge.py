"""Development-side bundle judge for `tilelang-examples-triton-001` and Triton <-> TileLang agreement (#235).

Supports two offline modes:
1. Single-bundle Triton compare mode:
   `python3 -B judge.py <triton-bundle> --request-commit <sha>`
2. Cross-front-end Triton <-> TileLang agreement mode:
   `python3 -B judge.py <triton-bundle> --request-commit <triton-sha> \
       --tilelang-bundle <tilelang-bundle> --tilelang-request-commit <tl-sha>`

In cross-front-end mode, both raw bundles are validated independently (DONE marker,
manifest, request commit, DL-03 platform facts, environment pins, input/output SHA-256s),
byte-identical inputs are verified across all 28 paired tests, and `compare(tilelang_out,
triton_out, sentinel)` scores TileLang (candidate) against Triton (original) alongside
each front-end's GPU Torch reference comparison.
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


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRITON_RUNNER = _load_module("tilelang_examples_triton_runner", HERE / "runner.py")
CASES = TRITON_RUNNER.CASES
TILELANG_DIR = HERE.parent / TRITON_RUNNER.PAIRED_TILELANG_BATCH_ID
TILELANG_RUNNER = _load_module("tilelang_examples_001_runner", TILELANG_DIR / "runner.py")

HEX40_RE = re.compile(r"[0-9a-f]{40}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")

PASSING_CLASSIFICATIONS = ("match_bit_identical", "match_within_tolerance")
SINGLE_CLASSIFICATIONS = (
    "match_bit_identical",
    "match_within_tolerance",
    "compile_error",
    "numerical_mismatch",
    "footprint_mismatch",
    "runtime_error",
    "timeout",
    "input_mismatch",
    "skipped_env",
)
PAIR_CLASSIFICATIONS = (
    "agree_bit_identical",
    "agree_within_tolerance",
    "tilelang_compile_rejected",
    "triton_failed",
    "tilelang_failed",
    "reference_drift",
    "footprint_mismatch",
    "numerical_mismatch",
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


def _validate_bundle_header(batch_dir: Path, expected_batch: dict, raw: Path, request_commit: str):
    batch = run.load_batch(batch_dir)
    if batch != expected_batch:
        raise ValueError(f"{batch_dir.name}: batch.json drift against runner.build_batch()")
    if not isinstance(request_commit, str) or not HEX40_RE.fullmatch(request_commit):
        raise ValueError("request_commit must be a 40-hex SHA")
    if not (raw / "DONE").is_file():
        raise ValueError(f"{raw}: incomplete bundle: missing DONE marker")
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("request_commit") != request_commit
        or any(manifest.get(k) != batch[k] for k in ("batch_id", "protocol", "mode"))
        or manifest.get("limits_exceeded")
        or set(manifest.get("tests", ())) != {t["id"] for t in batch["tests"]}
    ):
        raise ValueError(f"{batch['batch_id']}: wrong commit, identity, test set, or oversized bundle")
    require_platform(batch, raw)
    machine = json.loads((raw / "env.json").read_text(encoding="utf-8"))
    if any(status != "skipped_env" for status in manifest["tests"].values()):
        if (
            manifest.get("env_mismatch")
            or env.mismatches(batch["requires"], machine)
            or not machine.get("gpus")
            or machine["gpus"][0].get("sm") != 90
        ):
            raise ValueError(f"{batch['batch_id']}: wrong GPU platform or environment pin")
    return batch, manifest


def _inspect_compare_test(test: dict, spec: dict, raw: Path, *, compile_tag: str | None = None):
    directory = raw / test["id"]
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    status = meta["status"]

    expected_opts = test["launch"].get("compile_options")
    if expected_opts is not None and meta.get("compile_options") != expected_opts:
        raise ValueError(f"{test['id']}: missing or mismatched compile_options in meta.json")

    if status in ("skipped_env", "input_mismatch", "timeout", "runtime_error"):
        return {
            "gpu_status": status,
            "classification": status,
            "vs_torch": None,
            "error_summary": _extract_error_summary(directory / "stderr.log"),
        }, None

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
        tagged = bool(compile_tag and compile_tag in stderr_text)
        return {
            "gpu_status": status,
            "classification": "compile_rejected" if tagged else "compile_error",
            "vs_torch": None,
            "error_summary": _extract_error_summary(stderr_path),
        }, None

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
    if vs_torch["passed"]:
        classification = (
            "match_bit_identical" if vs_torch["bit_identical"] else "match_within_tolerance"
        )
    elif vs_torch["footprint"]:
        classification = "footprint_mismatch"
    else:
        classification = "numerical_mismatch"
    return {
        "gpu_status": status,
        "classification": classification,
        "vs_torch": vs_torch,
        "error_summary": None,
    }, (out_tensor, ref_tensor)


def judge_triton(raw: Path | str, request_commit: str) -> dict:
    """Judge a single raw `tilelang-examples-triton-001` result bundle."""
    raw = Path(raw)
    batch, manifest = _validate_bundle_header(HERE, TRITON_RUNNER.build_batch(), raw, request_commit)
    tests_by_id = {test["id"]: test for test in batch["tests"]}

    rows = []
    counts = {name: 0 for name in SINGLE_CLASSIFICATIONS}
    for spec in CASES.TRITON_PAIRED_CASES:
        test = tests_by_id[spec["id"]]
        info, _ = _inspect_compare_test(test, spec, raw)
        if info["gpu_status"] != manifest["tests"][spec["id"]]:
            raise ValueError(f"{spec['id']}: meta.json status disagrees with manifest.json")
        row = {
            "id": spec["id"],
            "wave_group": spec["wave_group"],
            "family": spec["family"],
            "op": spec["op"],
            "control_kind": spec["control_kind"],
            **info,
        }
        rows.append(row)
        counts[row["classification"]] += 1

    all_passed = all(row["classification"] in PASSING_CLASSIFICATIONS for row in rows)
    return {
        "mode": "triton_compare",
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "request_commit": request_commit,
        "triton_pin": CASES.TRITON_PIN,
        "total_cases": len(rows),
        "counts": counts,
        "all_passed": all_passed,
        "rows": rows,
    }


def judge_cross_frontend(
    triton_raw: Path | str,
    triton_commit: str,
    tilelang_raw: Path | str,
    tilelang_commit: str,
) -> dict:
    """Judge cross-front-end Triton <-> TileLang agreement across the paired bundles."""
    triton_raw = Path(triton_raw)
    tilelang_raw = Path(tilelang_raw)

    tr_batch, tr_manifest = _validate_bundle_header(HERE, TRITON_RUNNER.build_batch(), triton_raw, triton_commit)
    tl_batch, tl_manifest = _validate_bundle_header(
        TILELANG_DIR, TILELANG_RUNNER.build_batch(), tilelang_raw, tilelang_commit
    )
    tr_tests = {test["id"]: test for test in tr_batch["tests"]}
    tl_tests = {test["id"]: test for test in tl_batch["tests"]}

    rows = []
    counts = {name: 0 for name in PAIR_CLASSIFICATIONS}
    for spec in CASES.TRITON_PAIRED_CASES:
        tid = spec["id"]
        tr_test = tr_tests[tid]
        tl_test = tl_tests[tid]
        if tr_test["inputs"] != tl_test["inputs"] or tr_test["outputs"] != tl_test["outputs"]:
            raise ValueError(f"{tid}: paired Triton and TileLang input/output specs drifted")

        tr_info, tr_tensors = _inspect_compare_test(tr_test, spec, triton_raw)
        tl_info, tl_tensors = _inspect_compare_test(
            tl_test, spec, tilelang_raw, compile_tag=TILELANG_RUNNER.COMPILE_ERROR_TAG
        )
        if tr_info["gpu_status"] != tr_manifest["tests"][tid]:
            raise ValueError(f"{tid}: triton meta.json status disagrees with manifest.json")
        if tl_info["gpu_status"] != tl_manifest["tests"][tid]:
            raise ValueError(f"{tid}: tilelang meta.json status disagrees with manifest.json")

        row = {
            "id": tid,
            "wave_group": spec["wave_group"],
            "family": spec["family"],
            "op": spec["op"],
            "control_kind": spec["control_kind"],
            "triton": tr_info,
            "tilelang": tl_info,
            "tilelang_vs_triton": None,
            "ref_agreement": None,
            "classification": None,
        }
        sentinel = tr_test["outputs"][0]["sentinel"]
        if tr_tensors is None or tr_info["classification"] not in PASSING_CLASSIFICATIONS:
            row["classification"] = "triton_failed"
        elif tl_info["classification"] == "compile_rejected":
            row["classification"] = "tilelang_compile_rejected"
        elif tl_tensors is None:
            row["classification"] = "tilelang_failed"
        else:
            tr_out, tr_ref = tr_tensors
            tl_out, tl_ref = tl_tensors
            ref_cmp = compare(tl_ref, tr_ref, sentinel)
            pair_cmp = compare(tl_out, tr_out, sentinel)
            row["ref_agreement"] = ref_cmp
            row["tilelang_vs_triton"] = pair_cmp
            if not ref_cmp["passed"]:
                row["classification"] = "reference_drift"
            elif not pair_cmp["passed"]:
                row["classification"] = (
                    "footprint_mismatch" if pair_cmp["footprint"] else "numerical_mismatch"
                )
            elif tl_info["classification"] not in PASSING_CLASSIFICATIONS:
                row["classification"] = "tilelang_failed"
            else:
                row["classification"] = (
                    "agree_bit_identical" if pair_cmp["bit_identical"] else "agree_within_tolerance"
                )

        rows.append(row)
        counts[row["classification"]] += 1

    all_agreed = all(
        row["classification"] in ("agree_bit_identical", "agree_within_tolerance") for row in rows
    )
    return {
        "mode": "cross_frontend_agree",
        "triton_batch_id": tr_batch["batch_id"],
        "tilelang_batch_id": tl_batch["batch_id"],
        "triton_request_commit": triton_commit,
        "tilelang_request_commit": tilelang_commit,
        "triton_pin": CASES.TRITON_PIN,
        "tilelang_pin": CASES.TILELANG_PIN,
        "total_pairs": len(rows),
        "counts": counts,
        "all_agreed": all_agreed,
        "rows": rows,
    }


def _fmt_float(value) -> str:
    if value is None:
        return "-"
    if value == 0:
        return "0"
    return f"{value:.3g}"


def render_markdown(report: dict) -> str:
    """Render deterministic Markdown for either single-bundle or cross-frontend reports."""
    if report["mode"] == "triton_compare":
        lines = [
            f"# `{report['batch_id']}` Development-Side Verdict",
            "",
            f"- Request commit: `{report['request_commit']}`",
            f"- Total cases: {report['total_cases']}",
            f"- All passed: `{report['all_passed']}`",
            "",
            "| Case | Wave | Family | GPU status | Classification | Footprint | Gate 1e-2 | Strict fp32 | Max abs | Max rel | Max ULP |",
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
                f"| `{row['id']}` | `{row['wave_group']}` | `{row['family']}` "
                f"| `{row['gpu_status']}` | `{row['classification']}` | {fp} | {gate} | {strict} "
                f"| {max_abs} | {max_rel} | {max_ulp} |"
            )
        return "\n".join(lines) + "\n"

    lines = [
        "# Triton <-> TileLang Cross-Front-End Agreement Verdict (Wave 1)",
        "",
        f"- Triton batch: `{report['triton_batch_id']}` at `{report['triton_request_commit']}`",
        f"- TileLang batch: `{report['tilelang_batch_id']}` at `{report['tilelang_request_commit']}`",
        f"- Total pairs: {report['total_pairs']}",
        f"- All agreed: `{report['all_agreed']}`",
        "",
        "| Pair | Wave | Family | Triton | TileLang | Agreement | Footprint | Gate 1e-2 | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["rows"]:
        pair = row["tilelang_vs_triton"]
        if pair is None:
            fp = gate = max_abs = max_rel = max_ulp = "-"
        else:
            fp = str(pair["footprint"])
            gate = str(pair["gate"])
            max_abs = _fmt_float(pair["max_abs"])
            max_rel = _fmt_float(pair["max_rel"])
            max_ulp = str(pair["max_ulp"])
        lines.append(
            f"| `{row['id']}` | `{row['wave_group']}` | `{row['family']}` "
            f"| `{row['triton']['classification']}` | `{row['tilelang']['classification']}` "
            f"| `{row['classification']}` | {fp} | {gate} | {max_abs} | {max_rel} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to raw results/tilelang-examples-triton-001/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA for the Triton batch.")
    parser.add_argument(
        "--tilelang-bundle",
        type=Path,
        default=None,
        help="Optional raw results/tilelang-examples-001/ directory for cross-front-end agreement judging.",
    )
    parser.add_argument(
        "--tilelang-request-commit",
        default=None,
        help="Full 40-hex commit SHA for the TileLang batch (defaults to --request-commit when omitted).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)
    try:
        if args.tilelang_bundle is not None:
            tl_commit = args.tilelang_request_commit or args.request_commit
            report = judge_cross_frontend(args.bundle, args.request_commit, args.tilelang_bundle, tl_commit)
            ok = report["all_agreed"]
        else:
            report = judge_triton(args.bundle, args.request_commit)
            ok = report["all_passed"]
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
