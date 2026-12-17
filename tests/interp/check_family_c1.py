# /// script
# requires-python = ">=3.11"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Check the deterministic fixtures and run Family C1 through veritile-run."""

import csv
import re
from pathlib import Path
import subprocess
import sys

from family_specs import family_specs

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "experiments/interp_gpu/specs"
GENERATOR = ROOT / "tests/interp/fixtures/family_c1/generate.py"


def check_coverage(specs):
    with (SPECS / "ASSIGNMENT.tsv").open() as f:
        assigned = {row["task"] for row in csv.DictReader(f, delimiter="\t") if row["family"] == "C1"}
    unsupported = (SPECS / "C1/UNSUPPORTED.md").read_text()
    names = re.findall(r"^\| `(\w+)` \| .+? \|$", unsupported, re.MULTILINE)
    if len(names) != len(set(names)):
        raise SystemExit("Family C1 unsupported table contains duplicate tasks")
    runnable = {path.stem for path in specs}
    if overlap := runnable & set(names):
        raise SystemExit(f"Family C1 tasks have both a spec and an unsupported entry: {sorted(overlap)}")
    secondary = {"triton_attention_bwd_preprocess", "triton_attention_bwd_preprocess_shifted"}
    secondary.add("parallel_attention_bwd")
    secondary.add("parallel_attention_bwd_fused")
    secondary.add("parallel_retention_attention_bwd")
    secondary.add("parallel_retention_attention_bwd_fused")
    secondary.add("lightning_attention_bwd_intra_kernel")
    secondary.add("lightning_attention_bwd_intra_kernel_candidate")
    secondary.add("lightning_attention_bwd_inter_kernel")
    secondary.add("lightning_attention_bwd_inter_kernel_candidate")
    secondary.add("triton_attention_bwd")
    if missing := secondary - runnable:
        raise SystemExit(f"Missing C1 launches: {sorted(missing)}")
    accounted = (runnable - secondary) | set(names)
    missing, extra = assigned - accounted, accounted - assigned
    if missing or extra:
        raise SystemExit(f"Family C1 coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    print(f"Family C1: {len(runnable)} launches, {len(names)} unsupported, {len(assigned)} assigned",
          flush=True)


def main():
    specs = family_specs("C1")
    if not specs:
        raise SystemExit("Family C1 has no launch specs")
    check_coverage(specs)
    subprocess.run([sys.executable, GENERATOR, "--check"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, SPECS / "examples/run.py", "--family", "--jobs", "16", *specs],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
