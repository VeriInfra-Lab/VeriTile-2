#!/usr/bin/env python3
"""Score the 40 failing tensors of seq-full-001 under the source-rounded carrier.

Reads the probe output directory produced by `source_rounded_probe.lean` and
compares each of the 40 binary64-failing tensors (plus sibling outputs of every
executed case to check for regressions) against the published H800 bundle.

Usage:
  PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/seq-full-001/source_rounded_residual.py \
      <sr-out-dir> <raw-seq-full-001-bundle>
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from interp import compare, report, tensorfile

# The 40 tensors that failed under binary64 in seq-full-001, with the carrier
# exclusion/limitation note when outside sourceRoundedAlgebra's fragment.
FAILING_TENSORS = (
    ("A1/fifth_order_sph_harmonics/special", "output_ptr", None),
    ("A1/geglu_tanh_triton_bwd/special", "a", None),
    ("A2/layernorm_fwd_triton/special", "Y", None),
    ("A2/rmsnorm_fused_llama/special", "Y", None),
    ("B1/bgmv_shrink_kernel/special", "out_ptr", "fp16 + atomicAdd unsupported by sourceRoundedAlgebra"),
    ("B1/lora_expand_gemv/special", "out_ptr", "fp16 unrounded by sourceFormat (treated as identity)"),
    ("C1/token_attn_llama2/special", "Att_Out", None),
    ("C1/triton_attention_bwd_preprocess/special", "Delta", None),
    ("C1/triton_attention_bwd_preprocess_shifted/special", "Delta", None),
    ("C2/chunk_bwd_dqkg/normal", "dq", "dotTyped unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_bwd_dqkg/normal", "dk", "dotTyped unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_bwd_dqkg/normal", "dg", "dotTyped unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_bwd_dqkg/boundary", "dq", "dotTyped unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_bwd_dqkg/boundary", "dk", "dotTyped unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_bwd_dqkg/special", "dk", "dotTyped unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_delta_fwd/special", "corrected", "dot unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_gate_recurrence/special", "O", None),
    ("C2/chunk_gated_attention/special", "o", "dot unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_linear_attn/special", "history", "dot unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_retention/special", "h", "dot unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_retention/special", "final_state", "dot unsupported by sourceRoundedAlgebra"),
    ("C2/chunk_retention_ops/special", "h", "dot unsupported by sourceRoundedAlgebra"),
    ("C2/fused_recurrent_hgrn/special", "o", None),
    ("C2/fused_recurrent_hgrn/special", "ht", None),
    ("C2/fused_recurrent_retention/special", "o", None),
    ("C2/fused_rwkv6_kernel/special", "o", None),
    ("C2/fused_rwkv6_kernel/special", "ht", None),
    ("C2/rope_embedding/special", "Q", None),
    ("C2/rope_transform/special", "q_ptr", None),
    ("C2/rotary_transform_ops/special", "OUT", None),
    ("C2/schedules/chunk_gla_fwd_split/special", "A", None),
    ("C2/schedules/diag_ssm_triton_backward/special", "grad_lambda_ptr", None),
    ("C2/schedules/diag_ssm_triton_backward_complex/special", "grad_s_ptr", None),
    ("C2/schedules/diag_ssm_triton_backward_complex/special", "grad_x_ptr", None),
    ("C2/schedules/diag_ssm_triton_backward_complex/special", "grad_lambda_ptr", None),
    ("C2/schedules/diag_ssm_triton_forward_complex/special", "y_ptr", None),
    ("C2/schedules/fast_rope_embedding_backward/special", "Q", None),
    ("C2/schedules/fused_recurrent_delta_backward/special", "dq", None),
    ("C2/schedules/rope_transform_backward/special", "k_ptr", None),
    ("C2/streamk_matmul/special", "C", "custom StreamK control-source executor (not a QKernel)"),
)


def evaluate(sr_dir, raw_dir, batch_path=None, targets=FAILING_TENSORS):
    """Score `targets` in `sr_dir` against `raw_dir` and check sibling regressions."""
    sr_root, raw_root = Path(sr_dir), Path(raw_dir)
    batch_file = Path(batch_path) if batch_path is not None else HERE / "batch.json"
    batch = json.loads(batch_file.read_text())
    by_id = {test["id"]: test for test in batch["tests"]}
    status_path = sr_root / "status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}

    rows = []
    family_order, families = [], {}
    for case_id, output_name, note in targets:
        family = report.family_of(case_id, batch["batch_id"])
        if family not in families:
            family_order.append(family)
            families[family] = {
                "family": family,
                "binary64_failed": 0,
                "executed": 0,
                "bit_identical": 0,
                "within_tolerance": 0,
                "failed": 0,
                "unsupported": 0,
            }
        bucket = families[family]
        bucket["binary64_failed"] += 1

        sentinel = next(
            (o.get("sentinel") for o in by_id[case_id]["outputs"] if o["name"] == output_name),
            None,
        )
        rel = Path(case_id) / "out" / f"{output_name}.tensor"
        sr_path = sr_root / rel
        if not sr_path.is_file():
            bucket["unsupported"] += 1
            rows.append({
                "case": case_id,
                "output": output_name,
                "family": family,
                "admits": bool(status.get(case_id, {}).get("admits", False)),
                "executed": False,
                "category": "unsupported",
                "note": note or status.get(case_id, {}).get("error") or "not executed",
            })
            continue

        bucket["executed"] += 1
        gpu_tensor = tensorfile.read(raw_root / rel)
        sr_tensor = tensorfile.read(sr_path)
        verdict = compare.compare(gpu_tensor, sr_tensor, sentinel)
        category = report.classify_row(verdict)
        bucket[category] += 1
        rows.append({
            "case": case_id,
            "output": output_name,
            "family": family,
            "admits": bool(status.get(case_id, {}).get("admits", False)),
            "executed": True,
            "category": category,
            "note": note,
            **verdict,
        })

    # Verify sibling outputs of executed cases did not regress.
    target_set = {(case_id, output_name) for case_id, output_name, _ in targets}
    regressions = []
    for case_id in sorted({c for c, _, _ in targets}):
        for desc in by_id[case_id]["outputs"]:
            name = desc["name"]
            if (case_id, name) in target_set:
                continue
            rel = Path(case_id) / "out" / f"{name}.tensor"
            if not (sr_root / rel).is_file():
                continue
            verdict = compare.compare(
                tensorfile.read(raw_root / rel),
                tensorfile.read(sr_root / rel),
                desc.get("sentinel"),
            )
            if not verdict["passed"]:
                regressions.append({"case": case_id, "output": name, **verdict})

    family_rows = [families[name] for name in family_order]
    summary = {
        key: sum(item[key] for item in family_rows)
        for key in ("binary64_failed", "executed", "bit_identical", "within_tolerance", "failed", "unsupported")
    }
    summary["resolved"] = summary["bit_identical"] + summary["within_tolerance"]
    summary["residual_total"] = summary["failed"] + summary["unsupported"]
    return {
        "families": family_rows,
        "summary": summary,
        "rows": rows,
        "sibling_regressions": regressions,
    }


def render_markdown(result):
    lines = [
        "| Family | Binary64 failed | Executed | Bit-identical | Within-tolerance | Failed | Unsupported / unexecuted | Residual total |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in result["families"]:
        residual = item["failed"] + item["unsupported"]
        lines.append(
            f"| {item['family']} | {item['binary64_failed']} | {item['executed']} | "
            f"{item['bit_identical']} | {item['within_tolerance']} | {item['failed']} | "
            f"{item['unsupported']} | {residual} |"
        )
    s = result["summary"]
    lines.append(
        f"| Total | {s['binary64_failed']} | {s['executed']} | {s['bit_identical']} | "
        f"{s['within_tolerance']} | {s['failed']} | {s['unsupported']} | {s['residual_total']} |"
    )
    lines.append("")
    lines.append(
        f"Resolved: {s['resolved']}/{s['binary64_failed']} "
        f"({s['bit_identical']} bit-identical, {s['within_tolerance']} within-tolerance); "
        f"residual: {s['residual_total']}/{s['binary64_failed']} "
        f"({s['failed']} executed failed, {s['unsupported']} unsupported/unexecuted); "
        f"sibling regressions: {len(result['sibling_regressions'])}."
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sr_dir", type=Path, help="output directory from source_rounded_probe.lean")
    parser.add_argument("raw_dir", type=Path, help="published results/seq-full-001 bundle directory")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    args = parser.parse_args(argv)
    result = evaluate(args.sr_dir, args.raw_dir)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(render_markdown(result), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
