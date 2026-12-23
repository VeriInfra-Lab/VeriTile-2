# List 71 TileLang `AdamUpdateGridLaunch` GPU compare batch (`tilelang-l71-adam-update-002`, Refs #2585)

This Protocol 1 `compare` request runs the newly authored List 71 Item 10.3a
TileLang `AdamUpdateGridLaunch` (Lion optimizer update) source
([adam_update/kernels.py](../../../../bench/tilelang/examples/adam_update/kernels.py))
on one visible sm_90 GPU in the pinned `tilelang` environment
(`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is opened here;
no GPU result is attached.

## Scope (5 cases: 2 positive + 2 variant + 1 expected-to-fail negative control)

- `adam_update/adam_update/normal` (`positive`, `M=256, N=256`, FP32 `p_out` and `exp_avg_out`)
- `adam_update/adam_update/boundary` (`positive`, `M=128, N=100`, active prefix `[:100]` updated, tail `[100:128]` preserved)
- `adam_update/adam_update_commuted/normal` (`variant`, `M=256, N=256`)
- `adam_update/adam_update_commuted/boundary` (`variant`, `M=128, N=100`)
- `adam_update/adam_update_wrong_sign/normal` (`negative`, `M=256, N=256`, flips sign step so `p_out` disagrees by `2 * lr = 0.5`)

## Per-source GPU tickets (Owner List 71 Rule 10.6)

Once PR #2593 lands on `main`, **six** `[gpu]` request tickets (labelled `gpu:request`
at creation) will be opened — one for each newly written TileLang source plus the
paired Triton counterpart batch:

1. `[gpu] tilelang-l71-flat-vector-add-002` ([README](../tilelang-l71-flat-vector-add-002/README.md))
2. `[gpu] tilelang-l71-float-dtype-add-002` ([README](../tilelang-l71-float-dtype-add-002/README.md))
3. `[gpu] tilelang-l71-adam-update-002` (this batch)
4. `[gpu] tilelang-l71-float-dtype-softmax-001` ([README](../tilelang-l71-float-dtype-softmax-001/README.md))
5. `[gpu] tilelang-l71-fused-layernorm-001` ([README](../tilelang-l71-fused-layernorm-001/README.md))
6. `[gpu] tilelang-examples-l71-triton-002` ([README](../tilelang-examples-l71-triton-002/README.md))

## Reference status and Lean value tie

`cases.torch_reference` and `cases.negative_expected_tensors` in
[cases.py](../tilelang-examples-l71-triton-002/cases.py) are **PyTorch/Python
re-implementations of the specification**; they are **not** mechanically derived
from Lean. Committed CPU unit tests in
[test_tilelang_l71_adam_update.py](test_tilelang_l71_adam_update.py) check them
numerically against the concrete closed Lean witnesses in
[adam_update/Check.lean](../../../../bench/tilelang/examples/adam_update/Check.lean)`#L128-L144,L191-L194`
(`M=4, N=3`, `P=[3/2, 15/4, 7, 99]`, `ExpAvg=[2, -3, 0, -55]`; `adam_update_wrong_sign`: `P[0] = 2 != 3/2`).

## Model boundaries and harness notes

- Fast math is disabled (`TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options`).
- Compile failures are tagged with `TileLangCompileError` (exit code 3 -> `compile_rejected`).
- Because `adam_update` modifies `P` and `ExpAvg` in place, the harness clones `inputs["p"]`
  and `inputs["exp_avg"]` before launching so `run` and `reference` never corrupt shared inputs.
  `adam_update_wrong_sign` is the memory-safe GPU negative control; `adam_update_unmasked` is
  witnessed in `Check.lean`.
- Cross-front-end comparison against [tilelang-examples-l71-triton-002](../tilelang-examples-l71-triton-002/README.md)
  scores all 4 positive/variant pairs plus the expected-to-disagree negative control pair
  (`adam_update/adam_update_wrong_sign/normal` vs Triton `adam_update/adam_update/normal`
  on byte-identical input SHA-256 digests, `must_disagree_outputs=("p_out",)`).

## Reproduction and offline judging

```sh
B=experiments/interp_gpu/batches/tilelang-l71-adam-update-002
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
