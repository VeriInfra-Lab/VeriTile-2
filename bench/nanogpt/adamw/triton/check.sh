#!/usr/bin/env bash
# From the project root, after building the imports:
#   lake build VeriTile.Triton VeriTile.Examples.Common VeriTile.Triton.DSL.CallSignature VeriTile.Triton.Launch.Composition
#   lake env bash bench/nanogpt/adamw/triton/check.sh
# PYTHON may select a Python with torch and triton. The interpreter works on CPU.
set -eu
cd "$(git rev-parse --show-toplevel)"
dir=bench/nanogpt/adamw
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/$dir/triton"
export LEAN_PATH="$work:${LEAN_PATH:?run via lake env}"
for module in Spec triton/Kernels triton/RealCorrect; do
    lean -o "$work/$dir/$module.olean" "$dir/$module.lean"
done
cat >"$work/Client.lean" <<'LEAN'
import bench.nanogpt.adamw.triton.RealCorrect
open VeriTile.NanoGPT.AdamW
#print axioms no_decay
#print axioms matrix_vs_vector
#print axioms launch_correct
#print axioms launch_frame
#print axioms vector_launch
#print axioms tensor_launch
LEAN
lean "$work/Client.lean" > "$work/axioms"
cat "$work/axioms"
python3 - "$work/axioms" <<'PYTHON'
from pathlib import Path
import re
import sys

rows = Path(sys.argv[1]).read_text().splitlines()
if len(rows) != 6:
    raise SystemExit("expected six axiom reports")
for row in rows:
    if row.endswith("does not depend on any axioms"):
        continue
    match = re.search(r"depends on axioms: \[(.*)\]$", row)
    if not match or set(match[1].split(", ")) - {"propext", "Classical.choice", "Quot.sound"}:
        raise SystemExit(row)
PYTHON
python3 -B scripts/bench/generate_jit_correspondence.py "$dir/triton"
TRITON_INTERPRET="${TRITON_INTERPRET:-1}" "${PYTHON:-python3}" -B "$dir/triton/test_adamw.py"
