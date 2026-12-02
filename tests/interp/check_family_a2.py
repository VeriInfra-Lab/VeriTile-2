# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Check the deterministic fixtures and run Family A2 through veritile-run."""

import csv
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "experiments/interp_gpu/specs"
GENERATOR = ROOT / "tests/interp/fixtures/family_a2/generate.py"


def check_coverage(specs):
    with (SPECS / "ASSIGNMENT.tsv").open() as f:
        assigned = {row["task"] for row in csv.DictReader(f, delimiter="\t") if row["family"] == "A2"}
    unsupported = (SPECS / "A2/UNSUPPORTED.md").read_text()
    excluded = re.findall(r"^\| `(\w+)` \| (.+?) \|$", unsupported, re.MULTILINE)
    names = [name for name, _ in excluded]
    if len(names) != len(set(names)):
        raise SystemExit("Family A2 unsupported table contains duplicate tasks")
    runnable = {path.stem for path in specs}
    if overlap := runnable & set(names):
        raise SystemExit(f"Family A2 tasks have both a spec and an unsupported entry: {sorted(overlap)}")
    accounted = runnable | set(names)
    missing, extra = assigned - accounted, accounted - assigned
    if missing or extra:
        raise SystemExit(f"Family A2 coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    print(f"Family A2: {len(runnable)} launches, {len(names)} unsupported, {len(assigned)} assigned",
          flush=True)


def main():
    specs = sorted((SPECS / "A2").glob("*.json"))
    if not specs:
        raise SystemExit("Family A2 has no launch specs")
    check_coverage(specs)
    subprocess.run([sys.executable, GENERATOR, "--check"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, SPECS / "examples/run.py", "--family", "--jobs", "16", *specs],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
