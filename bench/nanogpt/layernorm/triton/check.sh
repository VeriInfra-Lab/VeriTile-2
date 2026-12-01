#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
dir=bench/nanogpt/layernorm/triton
python3 scripts/bench/generate_jit_correspondence.py "$dir" --check
python3 scripts/bench/jit_correspondence.py "$dir/jit-correspondence.json"
lake env lean "$dir/Check.lean"
