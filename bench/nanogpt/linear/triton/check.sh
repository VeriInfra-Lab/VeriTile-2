#!/usr/bin/env bash
# Compile the owned modules against the current checkout's built dependencies.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
folder=bench/nanogpt/linear
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
mkdir -p "$out/$folder/triton"
export PYTHONDONTWRITEBYTECODE=1
python3 "$folder/triton/test_source.py"
lake build VeriTile.Meta.StatementAudit
lake env bash -euc '
  out=$1
  folder=$2
  export LEAN_PATH="$out:$LEAN_PATH"
  for file in Spec triton/Kernels triton/Correct triton/Grid triton/Client; do
    lean -DwarningAsError=true -o "$out/$folder/$file.olean" "$folder/$file.lean"
  done
' check-linear "$out" "$folder"
