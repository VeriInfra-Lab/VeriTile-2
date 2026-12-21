"""Development-side offline Protocol-1 `agree` bundle judge for `v3-nanogpt-fusion-001` (V3.9 / #257).

Validates a raw Protocol-1 `mode: "agree"` result bundle:
  - Batch specification and pinned source SHA-256 integrity (`harness.build_batch()`).
  - Bundle completeness (`DONE` present, `TIMEOUT` absent, `manifest.json`, `env.json`).
  - Merged request commit pin (`--request-commit`, 40-hex lowercase SHA).
  - DL-03 platform metadata (`gpurun.platform_facts.require_platform`) and `compile_options` echo.
  - Per-test input and output SHA-256 digests (`tensorfile.read(path, digest)`).
  - Untouched fill sentinel rejection (`sentinel_untouched`) on BOTH `original` and `candidate`.
  - Tight FP32 agreement gates for all positive pairs (`exact_0ulp`, `fp32_strict_2ulp`,
    `fp32_strict_4ulp`) and deterministic mismatch gates for all three negative controls
    (`negative_dropped_gelu`, `negative_tanh_gelu`, `negative_dropped_residual`), rejecting
    accidental agreement.
  - Optional Python/CPU spec sanity check against `bench/equiv/nanogpt_fusion/kernels.py`
    (explicitly reported as a Python/CPU spec reference, never as Lean interpreter execution).

Exit codes:
  - 0: valid bundle and every positive + negative-control verdict passed.
  - 1: valid bundle, but one or more test verdicts failed.
  - 2: invalid, incomplete, timed-out, or corrupt bundle (`BundleError`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import env as gpurun_env, platform_facts, run  # noqa: E402
from interp import compare, gen_inputs, tensorfile  # noqa: E402


def _load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HARNESS = _load_local_module("v3_nanogpt_fusion_001_harness", HERE / "harness.py")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CPU_REFERENCE_SOURCE = (
    "bench/equiv/nanogpt_fusion/kernels.py (Python CPU spec reference; not Lean execution)"
)

CLASSIFICATION_ORDER = (
    "agree_bit_identical",
    "agree_within_tolerance",
    "negative_mismatch_killed",
    "sentinel_untouched",
    "unexpected_agreement",
    "numerical_mismatch",
    "cpu_reference_mismatch",
    "external_reference_mismatch",
    "nan_inf_failure",
    "compile_error",
    "runtime_error",
    "timeout",
    "input_mismatch",
    "skipped_env",
    "other_failure",
)


class BundleError(ValueError):
    """Raised when a Protocol-1 request or result bundle is missing, incomplete, or corrupt."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BundleError(message)


def _load_json(path: Path, label: str) -> dict:
    _require(path.is_file(), f"missing {label}: {path.name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BundleError(f"invalid JSON in {label}: {error}") from error
    _require(isinstance(data, dict), f"{label} must be a JSON object")
    return data


def _load_spec_kernels(root: Path = ROOT):
    path = HARNESS.verify_pinned_source(
        HARNESS.NANOGPT_FUSION_KERNELS_REL,
        HARNESS.NANOGPT_FUSION_KERNELS_SHA256,
        root=root,
    )
    return _load_local_module("nanogpt_fusion_cpu_spec_kernels", path)


def _decode_matrix(tensor: tensorfile.Tensor, rows: int, cols: int) -> list[list[float]]:
    if tensor.dtype == "int32":
        vals = [float(v) for (v,) in struct.iter_unpack("<i", tensor.data)]
    elif tensor.dtype == "fp32":
        vals = [float(v) for (v,) in struct.iter_unpack("<f", tensor.data)]
    else:
        raise BundleError(f"unsupported input dtype {tensor.dtype!r}")
    return [vals[r * cols : (r + 1) * cols] for r in range(rows)]


def _decode_vector(tensor: tensorfile.Tensor) -> list[float]:
    if tensor.dtype == "int32":
        return [float(v) for (v,) in struct.iter_unpack("<i", tensor.data)]
    if tensor.dtype == "fp32":
        return [float(v) for (v,) in struct.iter_unpack("<f", tensor.data)]
    raise BundleError(f"unsupported input dtype {tensor.dtype!r}")


def _pack_fp32_matrix(mat: list[list[float]], rows: int, cols: int) -> tensorfile.Tensor:
    flat = [float(val) for row in mat for val in row]
    return tensorfile.Tensor("fp32", (rows, cols), struct.pack(f"<{rows * cols}f", *flat))


def compute_cpu_references(test: dict, root: Path = ROOT) -> tuple[tensorfile.Tensor, tensorfile.Tensor]:
    """Compute Python/CPU spec tensors `(original_ref, candidate_ref)` via `kernels.py`.

    This is an independent Python/CPU arithmetic reference check, NOT Lean execution.
    """
    spec_kernels = _load_spec_kernels(root=root)
    launch = test["launch"]
    rows, in_dim, out_dim, block = launch["rows"], launch["inputs"], launch["outputs"], launch["block"]
    tensors = {}
    for inp in test["inputs"]:
        tensor = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
        _require(tensor.sha256() == inp["sha256"], f"{test['id']}: input {inp['name']} hash drift")
        tensors[inp["name"]] = tensor

    x = _decode_matrix(tensors["x"], rows, in_dim)
    w = _decode_matrix(tensors["w"], out_dim, in_dim)
    b = _decode_vector(tensors["b"]) if launch["add_bias"] else None
    res = _decode_matrix(tensors["res"], rows, out_dim) if "res" in tensors else None

    if launch["pair_kind"] == "linear_gelu":
        orig_mat = spec_kernels.pair1_two_pass(x, w, b, block=block)
    elif launch["pair_kind"] == "linear_residual":
        orig_mat = spec_kernels.pair2_two_pass(res, x, w, b, block=block)
    else:
        raise BundleError(f"{test['id']}: unsupported pair_kind {launch['pair_kind']!r}")

    cand_kind = launch["candidate_kind"]
    if cand_kind == "fused_linear_gelu":
        cand_mat = spec_kernels.pair1_fused(x, w, b, block=block)
    elif cand_kind in ("fused_linear_no_gelu", "fused_linear_no_residual"):
        cand_mat = spec_kernels.linear_pass(x, w, b, block=block)
    elif cand_kind == "fused_linear_tanh_gelu":
        cand_mat = spec_kernels.pair1_fused_tanh_neg(x, w, b, block=block)
    elif cand_kind == "fused_linear_residual":
        cand_mat = spec_kernels.pair2_fused(res, x, w, b, block=block)
    else:
        raise BundleError(f"{test['id']}: unsupported candidate_kind {cand_kind!r}")

    return _pack_fp32_matrix(orig_mat, rows, out_dim), _pack_fp32_matrix(cand_mat, rows, out_dim)


def _all_finite(tensor: tensorfile.Tensor) -> bool:
    values, _ = compare.decode(tensor)
    return all(math.isfinite(v) for v in values)


def _positive_pair_passes(tolerance: str, metrics: dict) -> tuple[bool, str | None]:
    if metrics.get("footprint"):
        return False, f"footprint mismatch ({metrics['footprint']})"
    if metrics.get("nan_inf"):
        return False, f"nan/inf mismatch ({metrics['nan_inf']})"
    if tolerance == "exact_0ulp":
        if metrics["max_abs"] == 0.0 and metrics["max_ulp"] == 0 and metrics["bit_identical"]:
            return True, None
        return False, f"exact_0ulp failed: max_abs={metrics['max_abs']}, max_ulp={metrics['max_ulp']}"
    if tolerance == "fp32_strict_2ulp":
        if metrics["gate"] == 0 and metrics["strict"] == 0 and metrics["max_ulp"] <= 2:
            return True, None
        return (
            False,
            f"fp32_strict_2ulp failed: gate={metrics['gate']}, strict={metrics['strict']}, max_ulp={metrics['max_ulp']}",
        )
    if tolerance == "fp32_strict_4ulp":
        if metrics["gate"] == 0 and metrics["strict"] == 0 and metrics["max_ulp"] <= 4:
            return True, None
        return (
            False,
            f"fp32_strict_4ulp failed: gate={metrics['gate']}, strict={metrics['strict']}, max_ulp={metrics['max_ulp']}",
        )
    raise BundleError(f"unknown positive tolerance policy {tolerance!r}")


def _negative_pair_killed(tolerance: str, metrics: dict) -> tuple[bool, str | None]:
    if metrics.get("footprint"):
        return False, f"footprint mismatch ({metrics['footprint']})"
    if metrics.get("nan_inf"):
        return False, f"nan/inf mismatch ({metrics['nan_inf']})"
    if tolerance == "negative_gate_1e-2":
        if metrics["gate"] > 0 and metrics["max_abs"] > 1e-2:
            return True, None
        return (
            False,
            f"negative control failed to disagree beyond 1e-2 gate: gate={metrics['gate']}, max_abs={metrics['max_abs']}",
        )
    if tolerance == "negative_strict_1e-4_100ulp":
        if metrics["strict"] > 0 and metrics["max_abs"] > 1e-4 and metrics["max_ulp"] > 100:
            return True, None
        return (
            False,
            f"negative tanh-GELU failed to disagree beyond strict/1e-4/100ULP: "
            f"strict={metrics['strict']}, max_abs={metrics['max_abs']}, max_ulp={metrics['max_ulp']}",
        )
    raise BundleError(f"unknown negative tolerance policy {tolerance!r}")


def _cpu_ref_passes(case_spec: dict, metrics: dict) -> bool:
    if metrics.get("footprint") or metrics.get("nan_inf"):
        return False
    if case_spec["tolerance"] == "exact_0ulp":
        return metrics["max_abs"] == 0.0 and metrics["max_ulp"] == 0 and metrics["bit_identical"]
    if case_spec["input_dtype"] == "int32":
        return metrics["gate"] == 0 and metrics["strict"] == 0
    return bool(metrics["passed"])


def judge(
    raw: Path | str,
    request_commit: str,
    *,
    references: Path | str | None = None,
    check_cpu_ref: bool = True,
    root: Path = ROOT,
) -> dict:
    """Judge a raw Protocol-1 `v3-nanogpt-fusion-001` result bundle offline."""
    raw = Path(raw)
    try:
        HARNESS.verify_pinned_sources(root=root)
        batch = run.load_batch(HERE)
    except (OSError, ValueError, TypeError) as error:
        raise BundleError(f"invalid request or pinned source: {error}") from error

    _require(batch == HARNESS.build_batch(), "batch.json drift against harness.build_batch()")
    _require(
        isinstance(request_commit, str) and bool(HEX40_RE.fullmatch(request_commit)),
        "request_commit must be a 40-hex lowercase SHA",
    )
    _require(raw.is_dir(), f"bundle directory does not exist: {raw}")
    _require(not (raw / "TIMEOUT").exists(), "incomplete bundle: TIMEOUT marker present")
    _require((raw / "DONE").is_file(), "incomplete bundle: missing DONE marker")

    manifest = _load_json(raw / "manifest.json", "manifest.json")
    expected_ids = {t["id"] for t in batch["tests"]}
    _require(
        manifest.get("request_commit") == request_commit
        and manifest.get("protocol") == batch["protocol"]
        and manifest.get("batch_id") == batch["batch_id"]
        and manifest.get("mode") == batch["mode"]
        and not manifest.get("limits_exceeded")
        and isinstance(manifest.get("tests"), dict)
        and set(manifest["tests"]) == expected_ids,
        "manifest identity, request_commit, test set, or limits_exceeded check failed",
    )

    machine = _load_json(raw / "env.json", "env.json")
    if any(status != "skipped_env" for status in manifest["tests"].values()):
        versions = machine.get("versions") if isinstance(machine.get("versions"), dict) else {}
        gpus = machine.get("gpus") if isinstance(machine.get("gpus"), list) else []
        _require(
            not manifest.get("env_mismatch")
            and not gpurun_env.mismatches(batch["requires"], machine)
            and bool(gpus)
            and gpus[0].get("sm") == 90
            and bool(versions.get("torch"))
            and bool(versions.get("triton")),
            "wrong GPU platform (sm_90) or triton/torch environment metadata",
        )

    try:
        platform_facts.require_platform(batch, raw)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise BundleError(f"DL-03 platform verification failed: {error}") from error

    ref_root = Path(references) if references is not None else None
    counts = {name: 0 for name in CLASSIFICATION_ORDER}
    rows = []

    for test in batch["tests"]:
        tid = test["id"]
        launch = test["launch"]
        case_spec = HARNESS.CASE_BY_ID[tid]
        out_spec = test["outputs"][0]
        sentinel = out_spec["sentinel"]
        test_dir = raw / tid
        meta = _load_json(test_dir / "meta.json", f"{tid}/meta.json")
        status = manifest["tests"][tid]
        _require(meta.get("status") == status, f"{tid}: meta.json status disagrees with manifest.json")
        _require(
            meta.get("compile_options") == launch["compile_options"],
            f"{tid}: missing or mismatched compile_options in meta.json",
        )

        row = {
            "test": tid,
            "pair_kind": launch["pair_kind"],
            "role": launch["role"],
            "expected_outcome": launch["expected_outcome"],
            "tolerance": launch["tolerance"],
            "lean_ref": launch["lean_ref"],
            "output": out_spec["name"],
            "status": status,
            "passed": False,
            "classification": "other_failure",
            "reason": None,
        }

        if status != "ok":
            cls = status if status in counts else "other_failure"
            row["classification"] = cls
            row["reason"] = f"test status is {status}"
            counts[cls] += 1
            rows.append(row)
            continue

        expected_inputs = {
            inp["name"]: {
                "match": True,
                "sha256": inp["sha256"],
                "expected_sha256": inp["sha256"],
            }
            for inp in test["inputs"]
        }
        _require(
            meta.get("inputs") == expected_inputs and meta.get("repeats") == 1,
            f"{tid}: missing/mismatched input evidence or wrong repeat count",
        )

        outputs_map = meta.get("outputs")
        expected_out_keys = {"original/y.tensor", "candidate/y.tensor"}
        _require(
            isinstance(outputs_map, dict) and set(outputs_map) == expected_out_keys,
            f"{tid}: meta.json outputs must contain exactly original/y.tensor and candidate/y.tensor",
        )

        tensors = {}
        for side in ("original", "candidate"):
            rel_key = f"{side}/y.tensor"
            digest = outputs_map[rel_key]
            _require(
                isinstance(digest, str) and bool(HEX64_RE.fullmatch(digest)),
                f"{tid}: invalid SHA-256 digest for {rel_key}",
            )
            tensor_path = test_dir / side / "y.tensor"
            try:
                tensor = tensorfile.read(tensor_path, digest)
            except (OSError, ValueError) as error:
                raise BundleError(f"{tid}: failed reading {rel_key}: {error}") from error
            _require(
                tensor.dtype == out_spec["dtype"] and list(tensor.shape) == out_spec["shape"],
                f"{tid}: {rel_key} dtype/shape mismatch ({tensor.dtype}{list(tensor.shape)})",
            )
            tensors[side] = tensor

        orig_tensor = tensors["original"]
        cand_tensor = tensors["candidate"]

        orig_untouched = tensorfile.written_mask(orig_tensor, sentinel).count(False)
        cand_untouched = tensorfile.written_mask(cand_tensor, sentinel).count(False)
        row["sentinel_untouched"] = {"original": orig_untouched, "candidate": cand_untouched}

        pair_metrics = compare.compare(cand_tensor, orig_tensor, sentinel)
        row.update(
            {
                "footprint": pair_metrics["footprint"],
                "nan_inf": pair_metrics["nan_inf"],
                "gate": pair_metrics["gate"],
                "strict": pair_metrics["strict"],
                "max_abs": pair_metrics["max_abs"],
                "max_rel": pair_metrics["max_rel"],
                "max_ulp": pair_metrics["max_ulp"],
                "bit_identical": pair_metrics["bit_identical"],
            }
        )

        if orig_untouched > 0 or cand_untouched > 0:
            row["classification"] = "sentinel_untouched"
            row["reason"] = (
                f"untouched sentinel cells: original={orig_untouched}, candidate={cand_untouched}"
            )
            counts["sentinel_untouched"] += 1
            rows.append(row)
            continue

        if not _all_finite(orig_tensor) or not _all_finite(cand_tensor) or pair_metrics["nan_inf"]:
            row["classification"] = "nan_inf_failure"
            row["reason"] = "non-finite value observed in original or candidate output"
            counts["nan_inf_failure"] += 1
            rows.append(row)
            continue

        if check_cpu_ref:
            orig_cpu, cand_cpu = compute_cpu_references(test, root=root)
            orig_vs_cpu = compare.compare(orig_tensor, orig_cpu, sentinel)
            cand_vs_cpu = compare.compare(cand_tensor, cand_cpu, sentinel)
            row["cpu_reference"] = {
                "original_max_abs": orig_vs_cpu["max_abs"],
                "original_max_ulp": orig_vs_cpu["max_ulp"],
                "original_ok": _cpu_ref_passes(case_spec, orig_vs_cpu),
                "candidate_max_abs": cand_vs_cpu["max_abs"],
                "candidate_max_ulp": cand_vs_cpu["max_ulp"],
                "candidate_ok": _cpu_ref_passes(case_spec, cand_vs_cpu),
            }
            if not (row["cpu_reference"]["original_ok"] and row["cpu_reference"]["candidate_ok"]):
                row["classification"] = "cpu_reference_mismatch"
                row["reason"] = (
                    f"Python/CPU spec mismatch (original_ok={row['cpu_reference']['original_ok']}, "
                    f"candidate_ok={row['cpu_reference']['candidate_ok']})"
                )
                counts["cpu_reference_mismatch"] += 1
                rows.append(row)
                continue

        if ref_root is not None:
            ref_path = ref_root / tid / "y.tensor"
            try:
                ref_tensor = tensorfile.read(ref_path)
            except (OSError, ValueError) as error:
                raise BundleError(f"{tid}: missing/corrupt external reference {ref_path}: {error}") from error
            _require(
                ref_tensor.dtype == out_spec["dtype"] and list(ref_tensor.shape) == out_spec["shape"],
                f"{tid}: external reference dtype/shape mismatch",
            )
            orig_vs_ref = compare.compare(orig_tensor, ref_tensor, sentinel)
            cand_vs_ref = compare.compare(cand_tensor, ref_tensor, sentinel)
            row["external_reference"] = {
                "original_passed": orig_vs_ref["passed"],
                "candidate_passed": cand_vs_ref["passed"],
            }
            if launch["expected_outcome"] == "agree":
                ext_ok = orig_vs_ref["passed"] and cand_vs_ref["passed"]
            else:
                ext_ok = orig_vs_ref["passed"] and (
                    _negative_pair_killed(launch["tolerance"], cand_vs_ref)[0]
                )
            if not ext_ok:
                row["classification"] = "external_reference_mismatch"
                row["reason"] = "external reference comparison failed"
                counts["external_reference_mismatch"] += 1
                rows.append(row)
                continue

        if launch["expected_outcome"] == "agree":
            ok, reason = _positive_pair_passes(launch["tolerance"], pair_metrics)
            if ok:
                cls = "agree_bit_identical" if pair_metrics["bit_identical"] else "agree_within_tolerance"
                row["passed"] = True
                row["classification"] = cls
            else:
                row["classification"] = "numerical_mismatch"
                row["reason"] = reason
        elif launch["expected_outcome"] == "expected_mismatch":
            killed, reason = _negative_pair_killed(launch["tolerance"], pair_metrics)
            if killed:
                row["passed"] = True
                row["classification"] = "negative_mismatch_killed"
            else:
                row["classification"] = "unexpected_agreement"
                row["reason"] = reason
        else:
            raise BundleError(f"{tid}: unsupported expected_outcome {launch['expected_outcome']!r}")

        counts[row["classification"]] += 1
        rows.append(row)

    passed = bool(rows) and all(row["passed"] for row in rows)
    positive_rows = [r for r in rows if r["role"] == "positive"]
    negative_rows = [r for r in rows if r["role"] == "negative_control"]

    return {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": request_commit,
        "source_pins": dict(HARNESS.PINNED_SOURCES),
        "reference_requested": ref_root is not None,
        "cpu_reference_checked": check_cpu_ref,
        "cpu_reference_source": CPU_REFERENCE_SOURCE if check_cpu_ref else None,
        "total_pairs": len(rows),
        "positive_passed": sum(1 for r in positive_rows if r["passed"]),
        "positive_total": len(positive_rows),
        "negative_killed": sum(1 for r in negative_rows if r["passed"]),
        "negative_total": len(negative_rows),
        "counts": counts,
        "passed": passed,
        "rows": rows,
    }


def _fmt_float(value) -> str:
    if value is None:
        return "-"
    if value == 0:
        return "0"
    return f"{value:.3g}"


def render_markdown(report: dict) -> str:
    """Render deterministic Markdown summary for a `v3-nanogpt-fusion-001` bundle."""
    lines = [
        f"# `{report['batch_id']}` Development-Side Agree Verdict",
        "",
        f"- Request commit: `{report['request_commit']}`",
        f"- Positive pairs passed: {report['positive_passed']} / {report['positive_total']}",
        f"- Negative controls killed: {report['negative_killed']} / {report['negative_total']}",
        f"- External reference requested: `{report['reference_requested']}`",
        f"- Python/CPU spec checked: `{report['cpu_reference_checked']}`"
        + (f" (`{report['cpu_reference_source']}`)" if report["cpu_reference_source"] else ""),
        f"- Passed: `{report['passed']}`",
        "",
        "| Pair | Role | Tolerance | Status | Classification | Passed | Bit-id | Gate 1e-2 | Strict | Max abs | Max ULP |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["rows"]:
        bit_id = "-" if "bit_identical" not in row else f"`{row['bit_identical']}`"
        gate = "-" if row.get("gate") is None else str(row["gate"])
        strict = "-" if row.get("strict") is None else str(row["strict"])
        max_abs = _fmt_float(row.get("max_abs"))
        max_ulp = "-" if row.get("max_ulp") is None else str(row["max_ulp"])
        lines.append(
            f"| `{row['test']}` | `{row['role']}` | `{row['tolerance']}` | `{row['status']}` "
            f"| `{row['classification']}` | `{row['passed']}` | {bit_id} | {gate} | {strict} | {max_abs} | {max_ulp} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Path to raw results/v3-nanogpt-fusion-001/ directory.")
    parser.add_argument("--request-commit", required=True, help="Full 40-hex commit SHA from announcement.")
    parser.add_argument("--references", type=Path, default=None, help="Optional external reference directory.")
    parser.add_argument(
        "--no-cpu-ref",
        action="store_true",
        help="Skip the Python/CPU spec sanity check against bench/equiv/nanogpt_fusion/kernels.py.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    args = parser.parse_args(argv)
    try:
        report = judge(
            args.bundle,
            args.request_commit,
            references=args.references,
            check_cpu_ref=not args.no_cpu_ref,
        )
    except BundleError as error:
        print(f"invalid evidence: {error}", file=sys.stderr)
        return 2
    if args.format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
