# List 71 TileLang `FlatVectorAdd` GPU compare batch (`tilelang-l71-flat-vector-add-002`, Refs #2585)

This Protocol 1 `compare` request runs the newly authored List 71 Item 10.3a
TileLang `FlatVectorAdd` source
([flat_vector_add/kernels.py](../../../../bench/tilelang/examples/flat_vector_add/kernels.py))
on one visible sm_90 GPU in the pinned `tilelang` environment
(`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is opened here;
no GPU result is attached.

## Scope (5 cases: 2 positive + 2 variant + 1 expected-to-fail negative control)

- `flat_vector_add/flat_vector_add/normal` (`positive`, `M=256, N=256`, FP32)
- `flat_vector_add/flat_vector_add/boundary` (`positive`, `M=128, N=100`, active slice `Out[:100]`, FP32)
- `flat_vector_add/flat_vector_add_commuted/normal` (`variant`, `M=256, N=256`, FP32)
- `flat_vector_add/flat_vector_add_commuted/boundary` (`variant`, `M=128, N=100`, active slice `Out[:100]`, FP32)
- `flat_vector_add/flat_vector_sub/normal` (`negative`, `M=256, N=256`, expected active-lane `x - y != x + y` disagreement)

## Per-source GPU tickets (Owner List 71 Rule 10.6)

Once PR #2593 lands on `main`, **six** `[gpu]` request tickets (labelled `gpu:request`
at creation) will be opened — one for each newly written TileLang source plus the
paired Triton counterpart batch:

1. `[gpu] tilelang-l71-flat-vector-add-002` (this batch)
2. `[gpu] tilelang-l71-float-dtype-add-002` ([README](../tilelang-l71-float-dtype-add-002/README.md))
3. `[gpu] tilelang-l71-adam-update-002` ([README](../tilelang-l71-adam-update-002/README.md))
4. `[gpu] tilelang-l71-float-dtype-softmax-001` ([README](../tilelang-l71-float-dtype-softmax-001/README.md))
5. `[gpu] tilelang-l71-fused-layernorm-001` ([README](../tilelang-l71-fused-layernorm-001/README.md))
6. `[gpu] tilelang-examples-l71-triton-002` ([README](../tilelang-examples-l71-triton-002/README.md))

## Reference status and Lean value tie

`cases.torch_reference` and `cases.negative_expected_tensors` in
[cases.py](../tilelang-examples-l71-triton-002/cases.py) are **PyTorch/Python
re-implementations of the specification**; they are **not** mechanically derived
from Lean. Committed CPU unit tests in
[test_tilelang_l71_flat_vector_add.py](test_tilelang_l71_flat_vector_add.py) check
them numerically against the concrete closed Lean witnesses in
[flat_vector_add/Check.lean](../../../../bench/tilelang/examples/flat_vector_add/Check.lean)`#L89-L103,L138-L141`
(`[10, 1, -4] + [5, 3, 4] = [15, 4, 0]`, tail `Out[3] = 99`; `flat_vector_sub`: `1 - 3 = -2 != 4`).

## Model boundaries and harness notes

- Fast math is disabled (`TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options`).
- Compile failures are tagged with `TileLangCompileError` (exit code 3 -> `compile_rejected`).
- `flat_vector_add` allocates `Out = T.empty([M], T.float32)`; on `boundary` (`M=128, N=100`),
  the harness launches all `M=128` CTAs and copies `Out[:100]` into the `[100]` protocol buffer.
  `flat_vector_sub` is the memory-safe active-lane GPU negative control; `flat_vector_add_unmasked`
  is witnessed in `Check.lean` against pre-populated `Out[3] = 99`.
- Cross-front-end comparison against [tilelang-examples-l71-triton-002](../tilelang-examples-l71-triton-002/README.md)
  scores all 4 positive/variant pairs plus the expected-to-disagree negative control pair
  (`flat_vector_add/flat_vector_sub/normal` vs Triton `flat_vector_add/flat_vector_add/normal`
  on byte-identical input SHA-256 digests).

## Reproduction and offline judging

```sh
B=experiments/interp_gpu/batches/tilelang-l71-flat-vector-add-002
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
