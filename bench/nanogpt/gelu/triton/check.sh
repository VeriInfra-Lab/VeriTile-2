#!/usr/bin/env bash
# TRITON_PYTHON must provide Triton and a CPU installation of PyTorch.
set -eu
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
lake build Mathlib.Analysis.Real.Pi.Irrational VeriTile.Examples.ApproxGeLU.Kernel
objects=$(mktemp -d)
trap 'rm -rf -- "$objects"' EXIT
gelu=bench/nanogpt/gelu
mkdir -p "$objects/$gelu/triton"
lake env bash -eu -c '
  export LEAN_PATH="$1:$LEAN_PATH"
  lean -o "$1/$2/Spec.olean" "$2/Spec.lean"
  lean -o "$1/$2/triton/Kernels.olean" "$2/triton/Kernels.lean"
  lean "$2/triton/Check.lean"
' bash "$objects" "$gelu"
TRITON_INTERPRET=1 "${TRITON_PYTHON:-python3}" "$gelu/triton/test_kernels.py"
