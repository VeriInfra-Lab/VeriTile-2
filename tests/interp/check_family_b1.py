# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Check the deterministic fixtures and run Family B1 through veritile-run."""

import csv
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "experiments/interp_gpu/specs"
GENERATOR = ROOT / "tests/interp/fixtures/family_b1/generate.py"


def check_coverage(specs):
    with (SPECS / "ASSIGNMENT.tsv").open() as f:
        assigned = {row["task"] for row in csv.DictReader(f, delimiter="\t") if row["family"] == "B1"}
    unsupported = (SPECS / "B1/UNSUPPORTED.md").read_text()
    names = re.findall(r"^\| `(\w+)` \| .+ \|$", unsupported, re.MULTILINE)
    if len(names) != len(set(names)):
        raise SystemExit("Family B1 unsupported table contains duplicate tasks")
    runnable = {path.stem for path in specs}
    if overlap := runnable & set(names):
        raise SystemExit(f"Family B1 tasks have both a spec and an unsupported entry: {sorted(overlap)}")
    secondary = {"bmm_chunk_fwd_clear_upper": "bmm_chunk_fwd"}
    for name, base in secondary.items():
        if name not in runnable or base not in assigned:
            raise SystemExit(f"Family B1 missing secondary {name} or base task {base}")
    accounted = (runnable - secondary.keys()) | set(names)
    missing, extra = assigned - accounted, accounted - assigned
    if missing or extra:
        raise SystemExit(f"Family B1 coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    print(f"Family B1: {len(runnable)} launches, {len(names)} unsupported, {len(assigned)} assigned", flush=True)


def main():
    specs = sorted((SPECS / "B1").glob("*.json"))
    if not specs:
        raise SystemExit("Family B1 has no launch specs")
    check_coverage(specs)
    subprocess.run([sys.executable, GENERATOR, "--check"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, SPECS / "examples/run.py", "--family", "--jobs", "12", *specs],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
