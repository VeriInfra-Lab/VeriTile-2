# List 71 Triton counterpart and cross-front-end comparison batch (`tilelang-examples-l71-triton-001`, Refs #2585)

This Protocol 1 `compare` request runs all 20 unmodified Triton counterparts for the
five List 71 Item 10.3a worked examples on one visible sm_90 GPU in the pinned
`triton` (`3.5.1`) environment on **byte-identical inputs** to the five per-source
TileLang batches. No GPU request issue is opened here; no GPU result is attached.

## Per-source GPU tickets (Owner List 71 Rule 10.6)

Once PR #2593 lands on `main`, **six** `[gpu]` request tickets (each labelled
`gpu:request` at creation) will be opened — one per newly written TileLang source plus
this paired Triton counterpart batch:

1. `[gpu] tilelang-l71-flat-vector-add-001` ([README](../tilelang-l71-flat-vector-add-001/README.md))
2. `[gpu] tilelang-l71-float-dtype-add-001` ([README](../tilelang-l71-float-dtype-add-001/README.md))
3. `[gpu] tilelang-l71-adam-update-001` ([README](../tilelang-l71-adam-update-001/README.md))
4. `[gpu] tilelang-l71-float-dtype-softmax-001` ([README](../tilelang-l71-float-dtype-softmax-001/README.md))
5. `[gpu] tilelang-l71-fused-layernorm-001` ([README](../tilelang-l71-fused-layernorm-001/README.md))
6. `[gpu] tilelang-examples-l71-triton-001` (this batch)

## Why cross-front-end comparison uses paired batches

[GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)
fixes one Python environment per batch and separates `triton` (`3.5.1`) from
`tilelang` (`35850c0`). Consequently, this `env: "triton"` batch runs the unmodified
Triton counterparts on byte-identical inputs (identical SHA-256 digests and output
descriptors), and [judge.py](judge.py) scores `compare(tilelang_out, triton_out)`
offline across either one per-source TileLang bundle (5 pairs: 4 positive/variant + 1
expected-to-disagree negative control) or all five per-source TileLang bundles together
(25 pairs: 20 positive/variant + 5 expected-to-disagree negative controls).

## Coverage (20 positive/variant pairs + 5 expected-to-disagree negative control pairs)

1. **`FlatVectorAdd`** ([FlatVectorAdd.py](../../../../bench/examples/FlatVectorAdd/FlatVectorAdd.py), paired with `tilelang-l71-flat-vector-add-001`):
   - 4 positive/variant pairs: `flat_vector_add` and `flat_vector_add_commuted` on `normal` (`N=256, block=64`) and `boundary` (`N=100, block=64`).
   - 1 expected-to-disagree cross-front-end control: TileLang `flat_vector_add/flat_vector_sub/normal` vs Triton `flat_vector_add/flat_vector_add/normal`.
2. **`FloatDTypeAdd`** ([FloatDTypeAdd.py](../../../../bench/examples/FloatDTypeAdd/FloatDTypeAdd.py), paired with `tilelang-l71-float-dtype-add-001`):
   - 4 positive/variant pairs: `float_add` and `float_add_commuted` on `normal` (`N=256, block=128`) and `special` (`N=256, block=128`), FP32 inputs and FP32 outputs.
   - 1 expected-to-disagree cross-front-end control: TileLang `float_dtype_add/float_sub/normal` vs Triton `float_dtype_add/float_add/normal`.
3. **`AdamUpdateGridLaunch`** ([AdamUpdateGridLaunch.py](../../../../bench/examples/AdamUpdateGridLaunch/AdamUpdateGridLaunch.py), paired with `tilelang-l71-adam-update-001`):
   - 4 positive/variant pairs: `update_fn_repaired` (autotuned `update_fn_kernel`) and `commuted_update` on `normal` (`M=256, N=256`) and `boundary` (`M=128, N=100`, preserving tail `[100:128]`), cloning in-place `p` and `exp_avg` buffers before launch.
   - 1 expected-to-disagree cross-front-end control: TileLang `adam_update/adam_update_wrong_sign/normal` vs Triton `adam_update/adam_update/normal` (`must_disagree_outputs=("p_out",)`).
4. **`FloatDTypeSoftmax`** ([FloatDTypeSoftmax.py](../../../../bench/examples/FloatDTypeSoftmax/FloatDTypeSoftmax.py), paired with `tilelang-l71-float-dtype-softmax-001`):
   - 4 positive/variant pairs: `stable_softmax_fp64` and `reciprocal_softmax_fp64` on `normal` (`[4, 64]`) and `single_row` (`[1, 32]`). Triton widens internally to `tl.float64` while TileLang computes in `T.float32` (since `T.float64` is outside the admitted TileLang subset); both emit FP32 outputs.
   - 1 expected-to-disagree cross-front-end control: TileLang `float_dtype_softmax/unnormalized_softmax_fp32/normal` vs Triton `float_dtype_softmax/stable_softmax_fp32/normal`.
5. **`FusedLayerNorm`** ([FusedLayerNorm.py](../../../../bench/examples/FusedLayerNorm/FusedLayerNorm.py), paired with `tilelang-l71-fused-layernorm-001`):
   - 4 positive/variant pairs: `twoPassLayerNormKernel` and `fusedLayerNormKernel` on `normal` (`[4, 64], S=64`) and strided `boundary` (`[4, 32], S=48`, BF16 output) with `enable_fp_fusion=False` and positional arguments for Unicode parameter names (`γReg`, `βReg`, `ε`).
   - 1 expected-to-disagree cross-front-end control: TileLang `fused_layernorm/layernorm_no_beta/normal` vs Triton `fused_layernorm/two_pass_layernorm/normal`.

Every negative-control cross-front-end pair is classified as
`expected_negative_disagreement` (and NEVER counted in `agree_count`) only when every
`must_disagree_outputs` tensor disagrees between TileLang and Triton beyond tolerance
AND matches `cases.negative_expected_tensors`; unexpected agreement with Triton's
positive output fails the judge as `unexpected_negative_agreement`.

## Reference status and Lean value ties

`cases.torch_reference` and `cases.negative_expected_tensors` in [cases.py](cases.py)
are **PyTorch/Python re-implementations of each kernel's specification**; they are
**not** mechanically derived from Lean. Committed CPU unit tests in each per-source
batch tie them numerically to the concrete closed Lean output-value witnesses in all
five `Check.lean` modules.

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

Cross-front-end Triton <-> TileLang verdict (one per-source TileLang bundle, or repeat `--tilelang-bundle` for all 5):

```sh
python3 -B "$B/judge.py" "$TRITON_BUNDLE" --request-commit "$TRITON_COMMIT" \
  --tilelang-bundle "$TL_FLAT_BUNDLE" \
  --tilelang-bundle "$TL_FLOAT_ADD_BUNDLE" \
  --tilelang-bundle "$TL_ADAM_BUNDLE" \
  --tilelang-bundle "$TL_SOFTMAX_BUNDLE" \
  --tilelang-bundle "$TL_LN_BUNDLE" \
  --tilelang-request-commit "$TL_COMMIT" \
  --format markdown
```
