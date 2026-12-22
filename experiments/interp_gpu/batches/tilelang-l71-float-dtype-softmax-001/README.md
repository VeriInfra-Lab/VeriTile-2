# List 71 TileLang `FloatDTypeSoftmax` GPU compare batch (`tilelang-l71-float-dtype-softmax-001`, Refs #2585)

This Protocol 1 `compare` request runs the newly authored List 71 Item 10.3a
TileLang `FloatDTypeSoftmax` source
([float_dtype_softmax/kernels.py](../../../../bench/tilelang/examples/float_dtype_softmax/kernels.py))
on one visible sm_90 GPU in the pinned `tilelang` environment
(`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is opened here;
no GPU result is attached.

## Scope (5 cases: 2 positive + 2 variant + 1 expected-to-fail negative control)

- `float_dtype_softmax/stable_softmax_fp32/normal` (`positive`, `[4, 64]`, FP32)
- `float_dtype_softmax/stable_softmax_fp32/single_row` (`positive`, `[1, 32]`, FP32)
- `float_dtype_softmax/reciprocal_softmax_fp32/normal` (`variant`, `[4, 64]`, FP32)
- `float_dtype_softmax/reciprocal_softmax_fp32/single_row` (`variant`, `[1, 32]`, FP32)
- `float_dtype_softmax/unnormalized_softmax_fp32/normal` (`negative`, `[4, 64]`, omits sum normalization)

## Per-source GPU tickets (Owner List 71 Rule 10.6)

Once PR #2593 lands on `main`, **six** `[gpu]` request tickets (labelled `gpu:request`
at creation) will be opened — one for each newly written TileLang source plus the
paired Triton counterpart batch:

1. `[gpu] tilelang-l71-flat-vector-add-001` ([README](../tilelang-l71-flat-vector-add-001/README.md))
2. `[gpu] tilelang-l71-float-dtype-add-001` ([README](../tilelang-l71-float-dtype-add-001/README.md))
3. `[gpu] tilelang-l71-adam-update-001` ([README](../tilelang-l71-adam-update-001/README.md))
4. `[gpu] tilelang-l71-float-dtype-softmax-001` (this batch)
5. `[gpu] tilelang-l71-fused-layernorm-001` ([README](../tilelang-l71-fused-layernorm-001/README.md))
6. `[gpu] tilelang-examples-l71-triton-001` ([README](../tilelang-examples-l71-triton-001/README.md))

## Reference status and Lean value tie

`cases.torch_reference` and `cases.negative_expected_tensors` in
[cases.py](../tilelang-examples-l71-triton-001/cases.py) are **PyTorch/Python
re-implementations of the specification**; they are **not** mechanically derived
from Lean. Committed CPU unit tests in
[test_tilelang_l71_float_dtype_softmax.py](test_tilelang_l71_float_dtype_softmax.py)
check them numerically against the concrete closed Lean witnesses in
[float_dtype_softmax/Check.lean](../../../../bench/tilelang/examples/float_dtype_softmax/Check.lean)`#L79-L90,L114-L117`
(`[0, 0] -> [1/2, 1/2]`, `[0, ln 3] -> [1/4, 3/4]`; `unnormalized_softmax_fp32`: `Out[0, 0] = 1 != 1/2`).

## Model boundaries and harness notes

- Fast math is disabled (`TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options`).
- Compile failures are tagged with `TileLangCompileError` (exit code 3 -> `compile_rejected`).
- **FP64 vs FP32 working precision boundary:** Triton's `stable_softmax_fp64` /
  `reciprocal_softmax_fp64` widen internally to `tl.float64` and narrow to `tl.float32`,
  whereas TileLang computes in `T.float32` because `T.float64` is outside the admitted
  TileLang subset. Both emit FP32 outputs compared under Protocol 1 tolerances (`1e-2`
  gate, `1e-5 + 1e-4*|ref|` strict FP32 column).
- Cross-front-end comparison against [tilelang-examples-l71-triton-001](../tilelang-examples-l71-triton-001/README.md)
  scores all 4 positive/variant pairs plus the expected-to-disagree negative control pair
  (`float_dtype_softmax/unnormalized_softmax_fp32/normal` vs Triton
  `float_dtype_softmax/stable_softmax_fp32/normal` on byte-identical input SHA-256 digests).

## Reproduction and offline judging

```sh
B=experiments/interp_gpu/batches/tilelang-l71-float-dtype-softmax-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

Single-bundle and cross-front-end judging after GPU bundles return on `gpu-results`:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$TL_BUNDLE" &&
python3 -B "$B/judge.py" "$TL_BUNDLE" --request-commit "$TL_COMMIT" --format markdown
python3 -B "$B/judge.py" "$TL_BUNDLE" --request-commit "$TL_COMMIT" \
  --triton-bundle "$TRITON_BUNDLE" --triton-request-commit "$TRITON_COMMIT" --format markdown
```
