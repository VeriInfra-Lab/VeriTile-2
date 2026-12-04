#!/usr/bin/env bash
# PYTHON may select a Python with torch and triton. The interpreter works on CPU.
set -eu
cd "$(git rev-parse --show-toplevel)"
dir=bench/nanogpt/adamw
lake build NanoGPTAdamW
python3 -B scripts/bench/generate_jit_correspondence.py "$dir/triton"
TRITON_INTERPRET="${TRITON_INTERPRET:-1}" "${PYTHON:-python3}" -B "$dir/triton/test_adamw.py"
