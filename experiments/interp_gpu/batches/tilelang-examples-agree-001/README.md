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
