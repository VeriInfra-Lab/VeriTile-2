# /// script
# requires-python = ">=3.10"
# dependencies = ["jsonschema==4.25.1"]
# ///
"""Check the deterministic fixtures and run Family A2 through veritile-run."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "experiments/interp_gpu/specs"
GENERATOR = ROOT / "tests/interp/fixtures/family_a2/generate.py"


def main():
    specs = sorted((SPECS / "A2").glob("*.json"))
    if not specs:
        raise SystemExit("Family A2 has no launch specs")
    subprocess.run([sys.executable, GENERATOR, "--check"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, SPECS / "examples/run.py", "--jobs", "16", *specs],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
