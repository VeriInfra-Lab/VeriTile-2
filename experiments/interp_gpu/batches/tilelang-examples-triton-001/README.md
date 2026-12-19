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

## Reference status and Lean value ties

`cases.torch_reference` in [cases.py](../tilelang-examples-001/cases.py) (used by both this
batch's [runner.py](runner.py) and its paired TileLang batch, and compared by
[judge.py](judge.py)) is a **PyTorch/Python re-implementation of each kernel's
specification**; it is **not** mechanically derived from Lean.

Committed hand-checked CPU unit tests in
[test_tilelang_examples.py](../tilelang-examples-001/test_tilelang_examples.py) and
[test_tilelang_examples_triton.py](test_tilelang_examples_triton.py) execute
`cases.torch_reference` numerically against every concrete Lean output-value witness
present in the landed K-L.2 and K-L.6 proofs, and explicitly document the three K-L.6
families that currently have symbolic theorems only:

- **Concrete Lean output-value witnesses tied and unit-tested:**
  - K-L.2 `VectorAdd`: [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L65-L66,L100-L112` (`witness_vector_add_reversed`: `[15, 4, 0]`) and `L131-L132,L172-L184` (`witness_vector_add_tiled_reversed`: `Out[0]=11, Out[3]=44`); symbolic Triton spec in [VectorAdd/RealCorrect.lean](../../../../bench/examples/VectorAdd/RealCorrect.lean)`#L24-L25,L41-L42`.
  - K-L.2 `FusedSiLU`: [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L216-L218,L271-L284` (`witness_fused_silu_reversed`: `Out=[5, 2 + sigmoid(1)]`); symbolic Triton spec in [FusedSiLU/RealCorrect.lean](../../../../bench/examples/FusedSiLU/RealCorrect.lean)`#L17-L19,L32-L34`.
  - K-L.2 `FusedSwiglu`: [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L339-L340,L413-L431` (`witness_fused_swiglu_tail_reversed`: `M=4, N=3`, active `Out[0..2]=[0, sigmoid(1)*2, 2*sigmoid(2)*(-3)]`); symbolic Triton spec in [FusedSwiglu/RealCorrect.lean](../../../../bench/examples/FusedSwiglu/RealCorrect.lean)`#L17-L18,L31-L32`.
  - K-L.6 A2 `softmax_triton3`: [families/SoftmaxExecution.lean](../../../../bench/tilelang/examples/families/SoftmaxExecution.lean)`#L448-L469` (`masked_pair`: `X=[0, 1], Mask=[0, -1] -> Out=[0.5, 0.5]`); symbolic spec in [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L32-L38`.
  - K-L.6 C1 `attention_fwd_triton2`: [families/AttentionExecution.lean](../../../../bench/tilelang/examples/families/AttentionExecution.lean)`#L404-L411` (`tail_key`: `N=65`, `Out[64,95]=1.0`, dropped tail `0.0`); symbolic spec in [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L66-L79`.
  - K-L.6 C2 `rotary_transform`: [families/RotaryExecution.lean](../../../../bench/tilelang/examples/families/RotaryExecution.lean)`#L450-L478` (`in_place`: `X=[1,2,3,4,5], Cos=0, Sin=1 -> Out=[2,-1,4,-3,5]`); symbolic spec in [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L82-L105`.
- **Stated boundaries (no concrete Lean output-value witness in `families/` yet):**
  - K-L.6 A1 `vector_addition` (`masked_add`): [families/MaskedAdd.lean](../../../../bench/tilelang/examples/families/MaskedAdd.lean)`#L49` proves concrete window widths only; tied symbolically to [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L16-L30` (`add`, `add_output`) and [families/Schedules.lean](../../../../bench/tilelang/examples/families/Schedules.lean)`#L121-L125` (and shares `inputs["x"] + inputs["y"]` in `cases.torch_reference` with K-L.2 `VectorAdd`).
  - K-L.6 B1 `matmul_triton1` (`product`): [families/Check.lean](../../../../bench/tilelang/examples/families/Check.lean)`#L26` checks structural specialization only; tied symbolically to [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L40-L53` (`product`, `product_output`), [families/Product.lean](../../../../bench/tilelang/examples/families/Product.lean)`#L141-L155`, and [families/Arithmetic.lean](../../../../bench/tilelang/examples/families/Arithmetic.lean)`#L52-L64`.
  - K-L.6 B2 `matrix_transpose` (`transpose`): [families/Check.lean](../../../../bench/tilelang/examples/families/Check.lean)`#L25,L32-L35` checks structural specialization and `transpose_loop` AST only; tied symbolically to [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L55-L64` (`transpose`, `transpose_output`), [families/Layout.lean](../../../../bench/tilelang/examples/families/Layout.lean)`#L31-L45`, and [families/Schedules.lean](../../../../bench/tilelang/examples/families/Schedules.lean)`#L56-L68`.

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
