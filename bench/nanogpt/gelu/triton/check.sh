#!/usr/bin/env bash
# TRITON_PYTHON must provide Triton and a CPU installation of PyTorch.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
lake build VeriTile.Meta.StatementAudit VeriTile.Triton.DSL.ModuleMathConstants VeriTile.Triton.Launch.Composition Mathlib.Analysis.Real.Pi.Bounds VeriTile.Examples.ApproxGeLU.Kernel
objects=$(mktemp -d)
trap 'rm -rf -- "$objects"' EXIT
gelu=bench/nanogpt/gelu
mkdir -p "$objects/$gelu/triton"
python3 scripts/bench/generate_jit_correspondence.py "$gelu/triton" --check
python3 scripts/bench/jit_correspondence.py "$gelu/triton/jit-correspondence.json" |
  python3 -c 'import json, sys
rows = json.load(sys.stdin)
assert [(r["python_function"], r["statements"]) for r in rows] == [("gelu_forward", 4), ("gelu_backward", 6)]'
lake env bash -eu -c '
  export LEAN_PATH="$1:$LEAN_PATH"
  lean -o "$1/$2/Spec.olean" "$2/Spec.lean"
  lean -o "$1/$2/triton/SourceKernels.olean" "$2/triton/SourceKernels.lean"
  lean -o "$1/$2/triton/Kernels.olean" "$2/triton/Kernels.lean"
  lean -o "$1/$2/triton/Grid.olean" "$2/triton/Grid.lean"
  lean "$2/triton/Check.lean"
' bash "$objects" "$gelu"
TRITON_INTERPRET=1 "${TRITON_PYTHON:-python3}" "$gelu/triton/test_kernels.py"
