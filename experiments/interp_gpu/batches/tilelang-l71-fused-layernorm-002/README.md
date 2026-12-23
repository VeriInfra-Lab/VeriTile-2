# List 71 TileLang `FusedLayerNorm` GPU compare batch (`tilelang-l71-fused-layernorm-002`, Refs #2585, #2710)

This Protocol 1 `compare` request supersedes
[tilelang-l71-fused-layernorm-001](../tilelang-l71-fused-layernorm-001/README.md)
(`#2710`) on one visible `sm_90` GPU in the pinned `tilelang` environment
(`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is opened here;
no GPU result is attached.

## Why `-002` supersedes `tilelang-l71-fused-layernorm-001` (`#2710`)

In `tilelang-l71-fused-layernorm-001` (judged in
[#2710](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2710#issuecomment-7981966174),
`gpu-results` `3ccaf51ff816f1e1b040e3fed55e97df9fb1d7b9`), all 5 cases—including the
`layernorm_no_beta` negative control—were `compile_error` (`exit_code = 3`) at
`rstd = 1.0 / ((var + Eps[0]) ** 0.5)` in
[fused_layernorm/kernels.py](../../../../bench/tilelang/examples/fused_layernorm/kernels.py)
(lines 80, 110, and 136):

```text
TypeError: unsupported operand type(s) for ** or pow(): 'Add' and 'float'
```

Checked against the pinned TileLang source (`35850c06875bcc84751417982bf7b4d662bafdbc`):

- `tilelang/language/tir/ir.py:251` defines `rsqrt = _op_wrapper(_tir_op.rsqrt)`
  (wrapping `tvm.tir.op.rsqrt`, the same `_op_wrapper` mechanism used by `T.exp2`
  which passed on GPU in `#2709`).
- `tilelang/language/common.py:18` re-exports `from .tir.ir import *` into
  `tilelang.language as T`, matching `examples/norm/layernorm.py:45` and
  `testing/python/math/test_math_fast_math.py:324` (`("rsqrt", T.rsqrt)`).

Accordingly, [kernels.py](kernels.py) replaces that single line in all three
`@tilelang.jit` functions (`two_pass_layernorm`, `fused_layernorm`,
`layernorm_no_beta`) with:

```python
rstd = T.rsqrt(var + Eps[0])
```

## Source departure disclosure (required for the FusedLayerNorm cell)

- `bench/tilelang/examples/fused_layernorm/kernels.py` is a **project-authored**
  TileLang counterpart to Triton
  [FusedLayerNorm.py](../../../../bench/examples/FusedLayerNorm/FusedLayerNorm.py)
  (it is **not** a pinned upstream TileLang example).
- **`tilelang-l71-fused-layernorm-002` departs from the Lean-verified project source
  `bench/tilelang/examples/fused_layernorm/kernels.py`** at the single expression
  `rstd = 1.0 / ((var + Eps[0]) ** 0.5)` -> `rstd = T.rsqrt(var + Eps[0])` in
  `two_pass_layernorm`, `fused_layernorm`, and `layernorm_no_beta`.
- Because `bench/tilelang/examples/fused_layernorm/{Kernels,Correct,Check}.lean`
  and `check_correspondence.py` remain tied to the `** 0.5` form (until `T.rsqrt`
  is modeled in `VeriTile.TileLang`), the FusedLayerNorm cell **must state this
  departure**. `tilelang-l71-fused-layernorm-001` and
  `bench/tilelang/examples/fused_layernorm/` are left untouched.
- **Stated limit on `T.rsqrt`:** `T.rsqrt` is a separate reciprocal-square-root
  intrinsic whose CUDA lowering (for example, approximate `rsqrtf` vs `1.0 / sqrtf`)
  is not verified here; under the `1e-2` tolerance with BF16 output this difference
  is stated as a limit of the GPU compare evidence rather than proved equivalent.

## Scope (unchanged from `-001`: 5 cases, byte-identical inputs/references/controls)

- `fused_layernorm/two_pass_layernorm/normal` (`positive`, `[4, 64]`, `S=64`, BF16 output)
- `fused_layernorm/two_pass_layernorm/boundary` (`positive`, `[4, 32]`, strided `S=48`, BF16 output)
- `fused_layernorm/fused_layernorm/normal` (`variant`, `[4, 64]`, `S=64`, BF16 output)
- `fused_layernorm/fused_layernorm/boundary` (`variant`, `[4, 32]`, strided `S=48`, BF16 output)
- `fused_layernorm/layernorm_no_beta/normal` (`negative`, `[4, 64]`, omits `+ Beta[j]`, BF16 output)

Every case keeps byte-identical input generators and SHA-256 digests, output
shapes/dtypes/sentinels, `TL_ENABLE_FAST_MATH: False`, PyTorch reference
(`cases.torch_reference`), and negative control (`layernorm_no_beta/normal`) paired
with [tilelang-examples-l71-triton-001](../tilelang-examples-l71-triton-001/README.md).

## Reproduction and offline judging

```sh
B=experiments/interp_gpu/batches/tilelang-l71-fused-layernorm-002
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

Single-bundle and cross-front-end judging after the GPU bundle returns on `gpu-results`:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$TL_BUNDLE" &&
python3 -B "$B/judge.py" "$TL_BUNDLE" --request-commit "$TL_COMMIT" --format markdown
python3 -B "$B/judge.py" "$TL_BUNDLE" --request-commit "$TL_COMMIT" \
  --triton-bundle "$TRITON_BUNDLE" --triton-request-commit "$TRITON_COMMIT" --format markdown
```
