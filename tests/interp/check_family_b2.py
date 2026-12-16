# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Check the deterministic fixtures and run Family B2 through veritile-run."""

import csv
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "experiments/interp_gpu/specs"
GENERATOR = ROOT / "tests/interp/fixtures/family_b2/generate.py"


def check_coverage(specs):
    with (SPECS / "ASSIGNMENT.tsv").open() as f:
        assigned = {row["task"] for row in csv.DictReader(f, delimiter="\t") if row["family"] == "B2"}
    unsupported = re.findall(r"^\| `(\w+)` \| .+ \|$", (SPECS / "B2/UNSUPPORTED.md").read_text(), re.MULTILINE)
    if len(unsupported) != len(set(unsupported)):
        raise SystemExit("Family B2 unsupported table contains duplicate tasks")
    runnable = {path.stem for path in specs}
    if overlap := runnable & set(unsupported):
        raise SystemExit(f"Family B2 tasks have both a spec and an unsupported entry: {sorted(overlap)}")
    secondaries = {"decay_cumsum_prepare", "decay_cumsum_backward"}
    if not secondaries <= runnable or "decay_cumsum" not in assigned:
        raise SystemExit("Family B2 missing a secondary decay launch or its base task")
    accounted = (runnable - secondaries) | set(unsupported)
    if accounted != assigned:
        raise SystemExit(f"Family B2 coverage mismatch: missing={sorted(assigned - accounted)}, "
                         f"extra={sorted(accounted - assigned)}")
    print(f"Family B2: {len(runnable)} launches, {len(unsupported)} unsupported, {len(assigned)} assigned",
          flush=True)


def main():
    specs = sorted((SPECS / "B2").glob("*.json"))
    if not specs:
        raise SystemExit("Family B2 has no launch specs")
    check_coverage(specs)
    subprocess.run([sys.executable, GENERATOR, "--check"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, SPECS / "examples/run.py", "--family", "--jobs", "16", *specs],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
