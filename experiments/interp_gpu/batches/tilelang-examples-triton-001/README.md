# K-L Triton counterpart and cross-front-end agreement batch (`tilelang-examples-triton-001`, Refs #235)

This Protocol 1 `compare` request runs every landed **Wave 1** Triton counterpart on
one visible sm_90 GPU in the pinned `triton` (`3.5.1`) environment on **byte-identical
inputs** to [tilelang-examples-001](../tilelang-examples-001/README.md). No GPU request
issue is opened here; no GPU result is attached.

## Why cross-front-end agreement uses paired batches

[GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)
fixes one Python environment per batch and forbids installing `triton` (`3.5.1`) and
`tilelang` (`35850c0`) in the same environment. Native Protocol 1 `mode: "agree"`
executes both sides in one child process under a single `requires.env`, so:

- Same-environment TileLang original/variant pairs run in
  [tilelang-examples-agree-001](../tilelang-examples-agree-001/README.md) (`mode: "agree"`,
  `env: "tilelang"`).
- Cross-front-end Triton <-> TileLang pairs run as this `env: "triton"` batch paired
  byte-for-byte on inputs with [tilelang-examples-001](../tilelang-examples-001/README.md)
  (`env: "tilelang"`), and [judge.py](judge.py) scores `compare(tilelang_out, triton_out)`
  offline alongside both GPU Torch references.

## Coverage (28 Triton / TileLang pairs)

- **K-L.2 ([#229](https://github.com/VeriInfra-Lab/VeriTile-2/issues/229)) — 12 pairs:**
  - [VectorAdd.py](../../../../bench/examples/VectorAdd/VectorAdd.py): `add_kernel` and
    `add_commuted_kernel` (`normal`, `special`, and tiled pairings).
  - [FusedSiLU.py](../../../../bench/examples/FusedSiLU/FusedSiLU.py): `fused_silu` and
    3-launch `silu_gate -> silu_activation -> silu_residual` on FP32 inputs/intermediates
    with BF16 output (matching K-L.2's admitted TileLang dtype subset).
  - [FusedSwiglu.py](../../../../bench/examples/FusedSwiglu/FusedSwiglu.py): `swiglu_fused`
    and 2-launch `silu_step -> mul_step` (`normal` `N=256` and `boundary` `N=100`,
    `enable_fp_fusion=False`).
- **K-L.6 ([#233](https://github.com/VeriInfra-Lab/VeriTile-2/issues/233)) — 16 pairs:**
  - A1 [vector_addition.py](../../../../bench/tritonbench_g/vector_addition/vector_addition.py):
    `add` (`N=2048`, `1280`, `1091`).
  - B2 [matrix_transpose.py](../../../../bench/tritonbench_g/matrix_transpose/matrix_transpose.py):
    `kernel` (`32x32`, `16x64`, and `16x32` `special`).
  - B1 [matmul_triton1.py](../../../../bench/tritonbench_g/matmul_triton1/matmul_triton1.py):
    `matmul` (`64x64x64` and boundary `37x53x41`).
  - A2 [softmax_triton3.py](../../../../bench/tritonbench_g/softmax_triton3/softmax_triton3.py):
    `softmax` (unmasked `16x64`, unmasked `13x37`, and masked `13x37`).
  - C1 [attention_fwd_triton2.py](../../../../bench/tritonbench_g/attention_fwd_triton2/attention_fwd_triton2.py):
    `forward` (`N=64` single key tile and `N=144` multi-Q/K-scale with 16-key tail).
  - C2 [rotary_transform.py](../../../../bench/tritonbench_g/rotary_transform/rotary_transform.py):
    `apply_rotary` (fixed normal, fixed interleaved+conjugate+per-batch+suffix+fallback,
    and varlen `int64`+per-batch+conjugate+suffix+fallback).

The three TileLang-only negative controls (`vector_sub`, `fused_silu_no_residual`,
`fused_swiglu_unmasked`) have no Triton counterparts and appear only in
[tilelang-examples-001](../tilelang-examples-001/README.md).
**Wave 2** (K-L.3 `#230`, K-L.4 `#231`, K-L.5 `#232`) will follow once those PRs land
on `main`.

## Reproduction and offline judging

Run from the repository root (CPU-only, no GPU required):

```sh
B=experiments/interp_gpu/batches/tilelang-examples-triton-001
PYTHONPATH=scripts python3 -B "$B/runner.py" --check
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
