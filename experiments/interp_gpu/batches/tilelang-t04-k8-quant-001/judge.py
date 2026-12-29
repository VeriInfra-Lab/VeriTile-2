"""Development-side bundle judge for `tilelang-t04-k8-quant-001` (#2587)."""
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

HEX40_RE = re.compile(r"[0-9a-f]{40}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")

CLASSIFICATION_ORDER = (
    "match_bit_identical",
    "match_within_tolerance",
    "expected_negative_disagreement",
    "compile_rejected",
    "compile_error",
    "guard_overwritten",
    "unexpected_positive_match",
    "negative_output_mismatch",
    "numerical_mismatch",
    "footprint_mismatch",
    "runtime_error",
    "timeout",
    "input_mismatch",
    "skipped_env",
)


def _load_runner():
    spec = importlib.util.spec_from_file_location("tilelang_t04_k8_quant_runner", HERE / "runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load_runner()


def _extract_error_summary(stderr_path: Path) -> str | None:
    if not stderr_path.is_file():
        return None
    lines = [line.strip() for line in stderr_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    return lines[-1][:240] if lines else None


def _read_case_tensors(test: dict, meta: dict, directory: Path) -> tuple[dict, dict]:
    from interp import tensorfile

    expected_keys = {
        f"{kind}/{out_spec['name']}.tensor"
        for kind in ("out", "ref")
        for out_spec in test["outputs"]
    }
    if set(meta.get("outputs", ())) != expected_keys:
        raise ValueError(f"{test['id']}: unexpected output keys {sorted(meta.get('outputs', ()))}")

    out_tensors = {}
    ref_tensors = {}
    for out_spec in test["outputs"]:
        name = out_spec["name"]
        for kind, dest in (("out", out_tensors), ("ref", ref_tensors)):
            rel_name = f"{kind}/{name}.tensor"
            digest = meta["outputs"][rel_name]
            if not isinstance(digest, str) or not HEX64_RE.fullmatch(digest):
                raise ValueError(f"{test['id']}: invalid output hash for {rel_name}")
            tensor = tensorfile.read(directory / rel_name, digest)
            if tensor.dtype != out_spec["dtype"] or list(tensor.shape) != out_spec["shape"]:
                raise ValueError(f"{test['id']}: wrong output dtype or shape for {rel_name}")
            dest[name] = tensor
    return out_tensors, ref_tensors


def _inspect_guard_rows(out_scale_tensor, m: int, scale_rows: int, num_groups: int) -> dict | None:
    if scale_rows <= m:
        return None
    total_guard = (scale_rows - m) * num_groups
    canary_exact = 0
    zero_exact = 0
    other_indices = []
    for row in range(m, scale_rows):
        for g in range(num_groups):
            idx = row * num_groups + g
            raw_bytes = out_scale_tensor.element(idx)
            if raw_bytes == RUNNER.GUARD_CANARY_BYTES:
                canary_exact += 1
            elif raw_bytes == RUNNER.ZERO_F32_BYTES:
                zero_exact += 1
            else:
                other_indices.append(idx)
    return {
        "m": m,
        "scale_rows": scale_rows,
        "total_guard_elements": total_guard,
        "canary_preserved_elements": canary_exact,
        "clobbered_zero_elements": zero_exact,
        "other_elements": len(other_indices),
        "all_canary_preserved": canary_exact == total_guard,
        "all_clobbered_to_zero": zero_exact == total_guard,
    }


def inspect_test(test: dict, spec: dict, raw: Path) -> dict:
    from gpurun import run
    from interp import tensorfile
    from interp.compare import compare, decode

    directory = raw / test["id"]
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    status = meta["status"]
    control_kind = spec["control_kind"]
    row = {
        "id": test["id"],
        "op": spec["op"],
        "control_kind": control_kind,
        "gpu_status": status,
        "classification": None,
        "vs_torch": None,
        "vs_dev_ref": None,
        "vs_negative_expected": None,
        "vs_t04_fp8_model": None,
        "guard_check": None,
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
        row["classification"] = "compile_rejected" if RUNNER.COMPILE_ERROR_TAG in stderr_text else "compile_error"
        row["error_summary"] = _extract_error_summary(stderr_path)
        return row

    if status != "ok":
        raise ValueError(f"{test['id']}: unexpected status {status!r}")

    out_tensors, ref_tensors = _read_case_tensors(test, meta, directory)
    dev_pos_tensors = RUNNER.positive_expected_tensors(test, spec)

    # Reject any sentinel residue on GPU outputs or GPU references (never trust GPU-only footprint).
    for out_spec in test["outputs"]:
        name = out_spec["name"]
        sentinel = out_spec["sentinel"]
        if not all(tensorfile.written_mask(out_tensors[name], sentinel)):
            row["vs_torch"] = {
                s["name"]: compare(out_tensors[s["name"]], ref_tensors[s["name"]], s["sentinel"])
                for s in test["outputs"]
            }
            row["vs_dev_ref"] = {
                s["name"]: compare(out_tensors[s["name"]], dev_pos_tensors[s["name"]], s["sentinel"])
                for s in test["outputs"]
            }
            row["classification"] = "footprint_mismatch"
            return row
        if not all(tensorfile.written_mask(ref_tensors[name], sentinel)):
            raise ValueError(f"{test['id']}: sentinel residue in reference tensor {name}")
        ref_vals = decode(ref_tensors[name])[0]
        if not all(map(math.isfinite, ref_vals)):
            raise ValueError(f"{test['id']}: non-finite reference tensor for {name}")
        if not any(ref_vals):
            raise ValueError(f"{test['id']}: all-zero reference tensor for {name}")

    vs_torch = {
        out_spec["name"]: compare(out_tensors[out_spec["name"]], ref_tensors[out_spec["name"]], out_spec["sentinel"])
        for out_spec in test["outputs"]
    }
    vs_dev_ref = {
        out_spec["name"]: compare(
            out_tensors[out_spec["name"]], dev_pos_tensors[out_spec["name"]], out_spec["sentinel"]
        )
        for out_spec in test["outputs"]
    }
    row["vs_torch"] = vs_torch
    row["vs_dev_ref"] = vs_dev_ref

    if any(cmp_row["footprint"] for cmp_row in vs_torch.values()) or any(
        cmp_row["footprint"] for cmp_row in vs_dev_ref.values()
    ):
        row["classification"] = "footprint_mismatch"
        return row

    p = spec["params"]
    guard_info = _inspect_guard_rows(out_tensors["out_scale"], p["m"], p["scale_rows"], p["num_groups"])
    row["guard_check"] = guard_info

    if control_kind == "negative":
        must_disagree = spec.get("must_disagree_outputs", ())
        must_agree = spec.get("must_agree_outputs", ())
        if not must_disagree:
            raise ValueError(f"{test['id']}: negative control missing must_disagree_outputs")
        if any(vs_torch[name]["passed"] or vs_dev_ref[name]["passed"] for name in must_disagree):
            row["classification"] = "unexpected_positive_match"
            return row
        if any(not (vs_torch[name]["passed"] and vs_dev_ref[name]["passed"]) for name in must_agree):
            row["classification"] = "negative_output_mismatch"
            return row
        expected_neg = RUNNER.negative_expected_tensors(test, spec)
        vs_neg = {
            out_spec["name"]: compare(
                out_tensors[out_spec["name"]], expected_neg[out_spec["name"]], out_spec["sentinel"]
            )
            for out_spec in test["outputs"]
        }
        row["vs_negative_expected"] = vs_neg
        if any(cmp_row["footprint"] for cmp_row in vs_neg.values()):
            row["classification"] = "footprint_mismatch"
            return row
        if spec["op"] == "quant_neg_drop_scale_row_guard":
            if guard_info is None or not guard_info["all_clobbered_to_zero"]:
                row["classification"] = "negative_output_mismatch"
                return row
        if all(cmp_row["passed"] for cmp_row in vs_neg.values()):
            row["classification"] = "expected_negative_disagreement"
        else:
            row["classification"] = "negative_output_mismatch"
        return row

    if guard_info is not None and not guard_info["all_canary_preserved"]:
        row["classification"] = "guard_overwritten"
        return row

    if spec.get("t04_fp8_matched"):
        expected_t04 = RUNNER.t04_fp8_matched_expected_tensors(test, spec)
        vs_t04 = {
            out_spec["name"]: compare(
                out_tensors[out_spec["name"]], expected_t04[out_spec["name"]], out_spec["sentinel"]
            )
            for out_spec in test["outputs"]
        }
        row["vs_t04_fp8_model"] = vs_t04
        if any(cmp_row["footprint"] for cmp_row in vs_t04.values()):
            row["classification"] = "footprint_mismatch"
            return row
        if not all(cmp_row["bit_identical"] for cmp_row in vs_t04.values()):
            row["classification"] = "numerical_mismatch"
            return row

    if all(cmp_row["passed"] for cmp_row in vs_torch.values()) and all(
        cmp_row["passed"] for cmp_row in vs_dev_ref.values()
    ):
        all_bit_identical = all(cmp_row["bit_identical"] for cmp_row in vs_torch.values()) and all(
            cmp_row["bit_identical"] for cmp_row in vs_dev_ref.values()
        )
        row["classification"] = "match_bit_identical" if all_bit_identical else "match_within_tolerance"
    else:
        row["classification"] = "numerical_mismatch"
    return row


def judge(raw: Path | str, request_commit: str) -> dict:
    from gpurun import env, run
    from gpurun.platform_facts import require_platform

    raw = Path(raw)
    RUNNER.verify_pinned_source()
    batch = run.load_batch(HERE)
    if batch != RUNNER.build_batch():
        raise ValueError(f"{HERE.name}: batch.json drift against runner.build_batch()")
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
    counts = {name: 0 for name in CLASSIFICATION_ORDER}
    for spec in RUNNER.CASE_SPECS:
        test = tests_by_id[spec["id"]]
        if test["launch"].get("source_sha256") != RUNNER.SOURCE_SHA256:
            raise ValueError(f"{spec['id']}: launch source_sha256 mismatch")
        row = inspect_test(test, spec, raw)
        if row["gpu_status"] != manifest["tests"][spec["id"]]:
            raise ValueError(f"{spec['id']}: meta.json status disagrees with manifest.json")
        rows.append(row)
        counts[row["classification"]] += 1

    positive_passed = counts["match_bit_identical"] + counts["match_within_tolerance"]
    negative_disagreed = counts["expected_negative_disagreement"]
    passed_count = positive_passed + negative_disagreed
    failed_count = len(rows) - passed_count
    return {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "tilelang_pin": RUNNER.TILELANG_PIN,
        "source_sha256": RUNNER.SOURCE_SHA256,
        "total_cases": len(rows),
        "positive_passed": positive_passed,
        "negative_disagreed": negative_disagreed,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "counts": counts,
        "all_passed": failed_count == 0,
        "rows": rows,
    }


def _fmt_float(value) -> str:
    if value is None:
        return "-"
    if value == 0:
        return "0"
    return f"{value:.3g}"


def render_markdown(report: dict) -> str:
    lines = [
        f"# `{report['batch_id']}` Development-Side Verdict",
        "",
        f"- Request commit: `{report['request_commit']}`",
        f"- TileLang pin: `{report['tilelang_pin']}`",
        f"- Pinned source SHA-256: `{report['source_sha256']}`",
        f"- Total cases: {report['total_cases']} (positive passed: {report['positive_passed']}, expected negative disagreements: {report['negative_disagreed']})",
        f"- Failed: {report['failed_count']}",
        f"- All passed: `{report['all_passed']}`",
        "",
        "| Case | Control | GPU status | Classification | Max abs | Max rel | Max ULP |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in report["rows"]:
        if not row["vs_torch"]:
            ma = mr = mu = "-"
        else:
            ma = _fmt_float(max(m["max_abs"] for m in row["vs_torch"].values()))
            mr = _fmt_float(max(m["max_rel"] for m in row["vs_torch"].values()))
            mu = str(max(m["max_ulp"] for m in row["vs_torch"].values()))
        lines.append(
            f"| `{row['id']}` | `{row['control_kind']}` | `{row['gpu_status']}` | `{row['classification']}` | {ma} | {mr} | {mu} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=f"Development-side bundle judge for {RUNNER.BATCH_ID}.")
    parser.add_argument("bundle", type=Path, help=f"Path to raw results/{RUNNER.BATCH_ID}/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA from announcement.")
    parser.add_argument("--format", choices=("json", "markdown"), default="json", help="Output format (default: json).")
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
