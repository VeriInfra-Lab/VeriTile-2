#!/usr/bin/env bash
# Check Family A1 fixtures, specs, 26-task coverage, and veritile-run execution.
set -euo pipefail
cd "$(dirname "$0")/../.."
lake build InterpFamilyA1 veritile-run
python3 tests/interp/fixtures/family_a1.py --check
uv run --no-project --python 3.11 --script experiments/interp_gpu/specs/A1/run.py
