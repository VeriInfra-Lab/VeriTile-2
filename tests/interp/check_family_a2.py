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


SECONDARY_RUNNABLE = {
    "max_reduction_stage2": "max_reduction",
}
SECONDARY_UNSUPPORTED = {
    "max_reduction_dim": "max_reduction",
}


def check_coverage(specs):
    with (SPECS / "ASSIGNMENT.tsv").open() as f:
        assigned = {row["task"] for row in csv.DictReader(f, delimiter="\t") if row["family"] == "A2"}
    for secondary, base in (SECONDARY_RUNNABLE | SECONDARY_UNSUPPORTED).items():
        if base not in assigned:
            raise SystemExit(f"Family A2 secondary entry {secondary} names unknown task {base}")
    unsupported = (SPECS / "A2/UNSUPPORTED.md").read_text()
    excluded = re.findall(r"^\| `(\w+)` \| (.+?) \|$", unsupported, re.MULTILINE)
    names = [name for name, _ in excluded]
    if len(names) != len(set(names)):
        raise SystemExit("Family A2 unsupported table contains duplicate tasks")
    runnable = {path.stem for path in specs}
    if overlap := runnable & set(names):
        raise SystemExit(f"Family A2 tasks have both a spec and an unsupported entry: {sorted(overlap)}")
    missing_sec_run = sorted(set(SECONDARY_RUNNABLE) - runnable)
    if missing_sec_run:
        raise SystemExit(f"Family A2 missing secondary specs: {missing_sec_run}")
    missing_sec_unsup = sorted(set(SECONDARY_UNSUPPORTED) - set(names))
    if missing_sec_unsup:
        raise SystemExit(f"Family A2 missing secondary unsupported entries: {missing_sec_unsup}")
    primary_runnable = runnable - set(SECONDARY_RUNNABLE)
    primary_unsupported = set(names) - set(SECONDARY_UNSUPPORTED)
    accounted = primary_runnable | primary_unsupported
    missing, extra = assigned - accounted, accounted - assigned
    if missing or extra:
        raise SystemExit(f"Family A2 coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    print(
        f"Family A2: {len(primary_runnable)} primary + {len(SECONDARY_RUNNABLE)} secondary launches, "
        f"{len(primary_unsupported)} primary + {len(SECONDARY_UNSUPPORTED)} secondary unsupported, "
        f"{len(assigned)} assigned",
        flush=True,
    )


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
