# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Check the deterministic fixtures and run Family C2 through veritile-run."""

import csv
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "experiments/interp_gpu/specs"
GENERATOR = ROOT / "tests/interp/fixtures/family_c2/generate.py"


def check_coverage(specs):
    with (SPECS / "ASSIGNMENT.tsv").open() as f:
        assigned = {row["task"] for row in csv.DictReader(f, delimiter="\t") if row["family"] == "C2"}
    unsupported = (SPECS / "C2/UNSUPPORTED.md").read_text()
    names = [name for name, _ in re.findall(r"^\| `(\w+)` \| (.+?) \|$", unsupported, re.MULTILINE)]
    if len(names) != len(set(names)):
        raise SystemExit("Family C2 unsupported table contains duplicate tasks")
    runnable = {path.stem for path in specs}
    if overlap := runnable & set(names):
        raise SystemExit(f"Family C2 tasks have both a spec and an unsupported entry: {sorted(overlap)}")
    accounted = runnable | set(names)
    missing, extra = assigned - accounted, accounted - assigned
    if missing or extra:
        raise SystemExit(f"Family C2 coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    print(f"Family C2: {len(runnable)} launches, {len(names)} unsupported, {len(assigned)} assigned",
          flush=True)


def main():
    specs = sorted((SPECS / "C2").glob("*.json"))
    if not specs:
        raise SystemExit("Family C2 has no launch specs")
    check_coverage(specs)
    subprocess.run([sys.executable, GENERATOR, "--check"], cwd=ROOT, check=True)
    # Further schedules of a task's launch (#1395) are replayed but not counted as tasks.
    schedules = sorted((SPECS / "C2/schedules").glob("*.json"))
    secondary = {"diag_ssm_triton_backward", "diag_ssm_triton_forward_complex",
                 "diag_ssm_triton_backward_complex", "fused_recurrent_hgrn_backward",
                 "fast_rope_embedding_backward", "rope_embedding_backward",
                 "rope_transform_backward", "rope_backward_transform_forward"}
    secondary.update({
        "chunk_gated_attention_h",
        "chunk_gla_fwd_intra",
        "chunk_gla_fwd_merge",
        "chunk_gla_fwd_output",
        "chunk_gla_fwd_split",
        "chunk_linear_attn_bwd_dh",
        "chunk_linear_attn_bwd_dqkv",
        "chunk_linear_attn_fwd_o",
        "chunk_retention_bwd_dh",
        "chunk_retention_bwd_dqkv",
        "chunk_retention_fwd_o",
        "chunk_retention_ops_bwd_dh",
        "chunk_retention_ops_bwd_dqkv",
        "chunk_retention_ops_fwd_o",
        "fused_recurrent_delta_backward",
        "fused_recurrent_retention_backward",
        "rotary_emb_nopad_cached",
    })
    if missing := secondary - {path.stem for path in schedules}:
        raise SystemExit(f"Missing secondary launches: {sorted(missing)}")
    print(f"Family C2: {len(schedules)} further schedules", flush=True)
    subprocess.run([sys.executable, SPECS / "examples/run.py", "--family", "--jobs", "16",
                    *specs, *schedules], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
