# List 71 Triton counterpart and cross-front-end agreement batch (`tilelang-examples-l71-triton-001`, Refs #2585)

This Protocol 1 `compare` request runs all 20 unmodified Triton counterparts for the
five List 71 Item 10.3a worked examples on one visible sm_90 GPU in the pinned
`triton` (`3.5.1`) environment on **byte-identical inputs** to
[tilelang-examples-l71-001](../tilelang-examples-l71-001/README.md). No GPU request
issue is opened here; no GPU result is attached.

## Why cross-front-end agreement uses paired batches

[GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)
fixes one Python environment per batch and separates `triton` (`3.5.1`) from
`tilelang` (`35850c0`). Consequently, this `env: "triton"` batch runs the unmodified
Triton counterparts on byte-identical inputs (identical SHA-256 digests and output
descriptors), and [judge.py](judge.py) scores `compare(tilelang_out, triton_out)`
offline across both raw result bundles alongside both GPU Torch references.

## Coverage (20 Triton / TileLang pairs across 5 families)

1. **`FlatVectorAdd`** ([FlatVectorAdd.py](../../../../bench/examples/FlatVectorAdd/FlatVectorAdd.py)) — 4 pairs:
   `flat_vector_add` and `flat_vector_add_commuted` on `normal` (`N=256, block=64`) and
   `boundary` (`N=100, block=64`, exercising hardware-masked tail loads/stores).
2. **`FloatDTypeAdd`** ([FloatDTypeAdd.py](../../../../bench/examples/FloatDTypeAdd/FloatDTypeAdd.py)) — 4 pairs:
   `float_add` and `float_add_commuted` on `normal` (`N=256, block=128`) and `special`
   (`N=256, block=128`), FP32 inputs and FP32 outputs.
3. **`AdamUpdateGridLaunch`** ([AdamUpdateGridLaunch.py](../../../../bench/examples/AdamUpdateGridLaunch/AdamUpdateGridLaunch.py)) — 4 pairs:
   `update_fn_repaired` (autotuned `update_fn_kernel`) and `commuted_update` on `normal`
   (`M=256, N=256`) and `boundary` (`M=128, N=100`, preserving tail `[100:128]`), cloning
   in-place `p` and `exp_avg` buffers before launch.
4. **`FloatDTypeSoftmax`** ([FloatDTypeSoftmax.py](../../../../bench/examples/FloatDTypeSoftmax/FloatDTypeSoftmax.py)) — 4 pairs:
   `stable_softmax_fp64` and `reciprocal_softmax_fp64` on `normal` (`[4, 64]`) and
   `single_row` (`[1, 32]`). Note the documented FP64-vs-FP32 contract boundary: Triton
   widens internally to `tl.float64` while TileLang computes in `T.float32` (since
   `T.float64` is outside the admitted TileLang subset); both emit FP32 outputs.
5. **`FusedLayerNorm`** ([FusedLayerNorm.py](../../../../bench/examples/FusedLayerNorm/FusedLayerNorm.py)) — 4 pairs:
   `twoPassLayerNormKernel` and `fusedLayerNormKernel` on `normal` (`[4, 64], S=64`) and
   strided `boundary` (`[4, 32], S=48`, BF16 output) with `enable_fp_fusion=False` and
   positional arguments for Unicode parameter names (`γReg`, `βReg`, `ε`).

The five TileLang-only negative controls (`flat_vector_sub`, `float_sub`,
`adam_update_wrong_sign`, `unnormalized_softmax_fp32`, `layernorm_no_beta`) have no
Triton counterparts and live in
[tilelang-examples-l71-001](../tilelang-examples-l71-001/README.md).

## Reference status and Lean value ties

`cases.torch_reference` in [cases.py](../tilelang-examples-l71-001/cases.py) (shared by
both this batch and [tilelang-examples-l71-001](../tilelang-examples-l71-001/README.md))
is a **PyTorch/Python re-implementation of each kernel's specification**; it is **not**
mechanically derived from Lean. Committed CPU unit tests in
[test_tilelang_examples_l71.py](../tilelang-examples-l71-001/test_tilelang_examples_l71.py)
and [test_tilelang_examples_l71_triton.py](test_tilelang_examples_l71_triton.py) check
`cases.torch_reference` numerically against the closed concrete Lean output-value
witnesses in all five `Check.lean` modules.

## Reproduction and offline judging

Run from the repository root (CPU-only, no GPU required):

```sh
B=experiments/interp_gpu/batches/tilelang-examples-l71-triton-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

Single-bundle Triton compare verdict:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$TRITON_BUNDLE" &&
python3 -B "$B/judge.py" "$TRITON_BUNDLE" --request-commit "$TRITON_COMMIT" --format markdown
```

Cross-front-end Triton <-> TileLang agreement verdict across both raw bundles:

```sh
python3 -B "$B/judge.py" "$TRITON_BUNDLE" --request-commit "$TRITON_COMMIT" \
  --tilelang-bundle "$TILELANG_BUNDLE" --tilelang-request-commit "$TILELANG_COMMIT" \
  --format markdown
```
