# K-L TileLang original/variant agree batch (`tilelang-examples-agree-001`, Refs #235)

This Protocol 1 `agree` request runs all 7 same-environment **Wave 1** K-L.2
([#229](https://github.com/VeriInfra-Lab/VeriTile-2/issues/229)) TileLang
original vs comparison-variant pairs on one visible sm_90 GPU in the pinned `tilelang`
environment (`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is opened
here; no GPU result is attached.

## Pairs covered

All pairs share byte-identical inputs with
[tilelang-examples-001](../tilelang-examples-001/README.md) and execute kernels from
[elementwise/kernels.py](../../../../bench/tilelang/examples/elementwise/kernels.py)
with `TL_ENABLE_FAST_MATH: False`:

| Pair ID | Original | Candidate | Input class / shape |
| --- | --- | --- | --- |
| `elementwise/vector_add_vs_commuted/normal` | `vector_add` | `vector_add_commuted` | `normal`, `fp32 [256]` |
| `elementwise/vector_add_vs_commuted/special` | `vector_add` | `vector_add_commuted` | `special`, `fp32 [256]` |
| `elementwise/vector_add_tiled_vs_commuted/normal` | `vector_add_tiled` | `vector_add_tiled_commuted` | `normal`, `fp32 [256]`, `BLOCK=128` |
| `elementwise/vector_add_scalar_vs_tiled/normal` | `vector_add` | `vector_add_tiled` | `normal`, `fp32 [256]`, `BLOCK=128` |
| `elementwise/fused_silu_vs_unfused/normal` | `fused_silu` | `silu_gate -> silu_activation -> silu_residual` | `normal`, `fp32 [256] -> bf16 [256]` |
| `elementwise/fused_swiglu_vs_unfused/normal` | `fused_swiglu` | `swiglu_silu_step -> swiglu_mul_step` | `normal`, `fp32 [256] -> bf16 [256]` |
| `elementwise/fused_swiglu_vs_unfused/boundary` | `fused_swiglu` | `swiglu_silu_step -> swiglu_mul_step` | `boundary`, `fp32 [100] -> bf16 [100]` (`M=128`) |

Cross-front-end Triton <-> TileLang pairs cannot share one Protocol 1 environment
([GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments))
and are judged offline across [tilelang-examples-001](../tilelang-examples-001/README.md)
and [tilelang-examples-triton-001](../tilelang-examples-triton-001/README.md).
**Wave 2** (K-L.3 `#230`, K-L.4 `#231`, K-L.5 `#232`) will follow once those PRs land
on `main`.

## Reference status and Lean value ties

This `mode: "agree"` batch compares TileLang original and candidate kernels directly on
device without invoking a Torch reference during GPU execution. Whenever a Torch/Python
reference is used in the companion compare batches ([tilelang-examples-001](../tilelang-examples-001/README.md)
and [tilelang-examples-triton-001](../tilelang-examples-triton-001/README.md)) or offline
judges via `cases.torch_reference` in [cases.py](../tilelang-examples-001/cases.py), that
reference is a **PyTorch/Python re-implementation of each kernel's specification** and is
**not** mechanically derived from Lean.

Every K-L.2 kernel pair in this batch has a concrete closed Lean output-value witness in
[elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean) that is
checked against `cases.torch_reference` in committed CPU unit tests
([test_tilelang_examples.py](../tilelang-examples-001/test_tilelang_examples.py) and
[test_tilelang_examples_agree.py](test_tilelang_examples_agree.py)):

- **`VectorAdd` (`vector_add`, `vector_add_commuted`, `vector_add_tiled`, `vector_add_tiled_commuted`):**
  [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L65-L66,L100-L112`
  (`witness_vector_add_reversed`: `[10, 1, -4] + [5, 3, 4] = [15, 4, 0]`) and `L131-L132,L172-L184`
  (`witness_vector_add_tiled_reversed`: `[1, 2, 3, 4] + [10, 20, 30, 40] -> Out[0]=11, Out[3]=44`);
  symbolic spec [elementwise/Correct.lean](../../../../bench/tilelang/examples/elementwise/Correct.lean)`#L72,L533,L556`.
- **`FusedSiLU` (`fused_silu` vs 3-launch `unfused_silu`):**
  [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L216-L218,L271-L284`
  (`witness_fused_silu_reversed`: `X=[0, 1], Gate=[2, 1], Residual=[5, 2] -> Out=[5, 2 + sigmoid(1)]`);
  symbolic spec [elementwise/Correct.lean](../../../../bench/tilelang/examples/elementwise/Correct.lean)`#L75-L76,L1490,L1530`.
- **`FusedSwiglu` (`fused_swiglu` vs 2-launch `unfused_swiglu`):**
  [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L339-L340,L413-L431`
  (`witness_fused_swiglu_tail_reversed`: `M=4, N=3, X=[0, 1, 2], Y=[7, 2, -3] -> Out[0..2]=[0, sigmoid(1)*2, 2*sigmoid(2)*(-3)]`,
  untouched tail `Out[3]=99`); symbolic spec
  [elementwise/Correct.lean](../../../../bench/tilelang/examples/elementwise/Correct.lean)`#L79-L80,L2493,L2526`.

## Reproduction and offline judging

Run from the repository root (CPU-only, no GPU required):

```sh
B=experiments/interp_gpu/batches/tilelang-examples-agree-001
PYTHONPATH=scripts python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After a GPU result bundle is returned on `gpu-results`, judge it via either the
protocol's `interp.compare_pair` CLI or the batch-local `judge.py`:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
PYTHONPATH=scripts python3 -m interp.compare_pair "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT" --format markdown
```
