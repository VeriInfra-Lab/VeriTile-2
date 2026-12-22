# List 71 TileLang `FusedLayerNorm` GPU compare batch (`tilelang-l71-fused-layernorm-001`, Refs #2585)

This Protocol 1 `compare` request runs the newly authored List 71 Item 10.3a
TileLang `FusedLayerNorm` source
([fused_layernorm/kernels.py](../../../../bench/tilelang/examples/fused_layernorm/kernels.py))
on one visible sm_90 GPU in the pinned `tilelang` environment
(`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is opened here;
no GPU result is attached.

## Scope (5 cases: 2 positive + 2 variant + 1 expected-to-fail negative control)

- `fused_layernorm/two_pass_layernorm/normal` (`positive`, `[4, 64]`, `S=64`, BF16 output)
- `fused_layernorm/two_pass_layernorm/boundary` (`positive`, `[4, 32]`, strided `S=48`, BF16 output)
- `fused_layernorm/fused_layernorm/normal` (`variant`, `[4, 64]`, `S=64`, BF16 output)
- `fused_layernorm/fused_layernorm/boundary` (`variant`, `[4, 32]`, strided `S=48`, BF16 output)
- `fused_layernorm/layernorm_no_beta/normal` (`negative`, `[4, 64]`, omits `+ Beta[j]`, BF16 output)

## Per-source GPU tickets (Owner List 71 Rule 10.6)

Once PR #2593 lands on `main`, **six** `[gpu]` request tickets (labelled `gpu:request`
at creation) will be opened — one for each newly written TileLang source plus the
paired Triton counterpart batch:

1. `[gpu] tilelang-l71-flat-vector-add-001` ([README](../tilelang-l71-flat-vector-add-001/README.md))
2. `[gpu] tilelang-l71-float-dtype-add-001` ([README](../tilelang-l71-float-dtype-add-001/README.md))
3. `[gpu] tilelang-l71-adam-update-001` ([README](../tilelang-l71-adam-update-001/README.md))
4. `[gpu] tilelang-l71-float-dtype-softmax-001` ([README](../tilelang-l71-float-dtype-softmax-001/README.md))
5. `[gpu] tilelang-l71-fused-layernorm-001` (this batch)
6. `[gpu] tilelang-examples-l71-triton-001` ([README](../tilelang-examples-l71-triton-001/README.md))

## Reference status and Lean value tie

`cases.torch_reference` and `cases.negative_expected_tensors` in
[cases.py](../tilelang-examples-l71-triton-001/cases.py) are **PyTorch/Python
re-implementations of the specification**; they are **not** mechanically derived
from Lean. Committed CPU unit tests in
[test_tilelang_l71_fused_layernorm.py](test_tilelang_l71_fused_layernorm.py) check
them numerically against the concrete closed Lean witnesses in
[fused_layernorm/Check.lean](../../../../bench/tilelang/examples/fused_layernorm/Check.lean)`#L133-L145,L170-L173`
(`M=2, N=2, S=4, eps=3`, `Y=[4, 1]` and `[6, -3]`; `layernorm_no_beta`: `Y[0] = -1 != 4`).

## Model boundaries and harness notes

- Fast math is disabled (`TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options`).
- Compile failures are tagged with `TileLangCompileError` (exit code 3 -> `compile_rejected`).
- On strided rows (`S=48 > N=32`), TileLang allocates `Y = T.empty([M, S], T.bfloat16)` and
  writes `Y[:, :N]`; the harness copies the active slice `Y[:, :32]` into the `[4, 32]` BF16
  protocol buffer.
- Cross-front-end comparison against [tilelang-examples-l71-triton-001](../tilelang-examples-l71-triton-001/README.md)
  scores all 4 positive/variant pairs plus the expected-to-disagree negative control pair
  (`fused_layernorm/layernorm_no_beta/normal` vs Triton `fused_layernorm/two_pass_layernorm/normal`
  on byte-identical input SHA-256 digests).

## Reproduction and offline judging

```sh
B=experiments/interp_gpu/batches/tilelang-l71-fused-layernorm-001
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
