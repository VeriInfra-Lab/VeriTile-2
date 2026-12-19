# K-L TileLang examples GPU compare batch (`tilelang-examples-001`, Refs #235)

This Protocol 1 `compare` request runs every landed **Wave 1** K-L TileLang kernel
on one visible sm_90 GPU in the pinned `tilelang` environment
(`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request issue is opened here;
no GPU result is attached.

## Wave 1 scope and Wave 2 deferral

- **Included (Wave 1, landed on `main`):**
  - **K-L.2 ([#229](https://github.com/VeriInfra-Lab/VeriTile-2/issues/229)):** all 14
    `@tilelang.jit` kernels in
    [elementwise/kernels.py](../../../../bench/tilelang/examples/elementwise/kernels.py)
    (15 tests covering `VectorAdd` original/commuted/tiled/tiled-commuted + `vector_sub`
    negative control, `FusedSiLU` fused / 3-launch unfused + `fused_silu_no_residual`
    negative control, and `FusedSwiglu` fused / 2-launch unfused + `fused_swiglu_unmasked`
    negative control across `normal`, `boundary`, and `special` inputs).
  - **K-L.6 ([#233](https://github.com/VeriInfra-Lab/VeriTile-2/issues/233)):** all 6
    I10.1 family representatives in
    [families/kernels.py](../../../../bench/tilelang/examples/families/kernels.py)
    (16 tests covering A1 `vector_addition`, A2 `softmax_triton3`, B1 `matmul_triton1`,
    B2 `matrix_transpose`, C1 `attention_fwd_triton2`, and C2 `rotary_transform`
    across aligned, tail-boundary, masked, special, interleaved, conjugate, suffix,
    cache-fallback, and varlen `int64` branches).
- **Deferred to Wave 2:** K-L.3 (`#230` `RowWiseSum` / `RowWiseMax`), K-L.4
  (`#231` `SoftmaxStable` / `OnlineSoftmax`), and K-L.5 (`#232` `StableLogSumExp` /
  `Welford`) will follow in a separate Wave 2 batch set once those PRs land on `main`.

## Companion batches for agreement

Per [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments),
a single Protocol 1 batch uses one Python environment, and `triton` (`3.5.1`) cannot
share an environment with `tilelang` (`35850c0`):

- [tilelang-examples-triton-001](../tilelang-examples-triton-001/README.md) (`mode: "compare"`,
  `env: "triton"`): runs all 28 Triton counterparts on byte-identical inputs and pairs
  with this batch for offline cross-front-end Triton <-> TileLang agreement judging.
- [tilelang-examples-agree-001](../tilelang-examples-agree-001/README.md) (`mode: "agree"`,
  `env: "tilelang"`): runs native Protocol 1 `agree` for the 7 same-environment K-L.2
  TileLang original vs comparison-variant pairs.

## Reference status and Lean value ties

`cases.torch_reference` in [cases.py](cases.py) (and every PyTorch/Python reference used
in this batch and its companion judges) is a **PyTorch/Python re-implementation of each
kernel's specification**; it is **not** mechanically derived from Lean.

To tie this PyTorch re-implementation to the landed Lean proofs,
[test_tilelang_examples.py](test_tilelang_examples.py) runs committed hand-checked CPU
unit tests executing `cases.torch_reference` numerically against every concrete Lean
output-value witness that exists in the landed K-L.2 and K-L.6 Lean files, and records an
explicit boundary where a landed family only has symbolic theorems so far:

| Kernel / Family | Concrete Lean output-value witness (`file:line`) | Symbolic Lean spec theorem (`file:line`) | Tied status in `test_tilelang_examples.py` |
| --- | --- | --- | --- |
| K-L.2 `VectorAdd` (`vector_add`, `vector_add_commuted`, `vector_add_tiled`, `vector_add_tiled_commuted`, `vector_sub`) | [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L65-L66,L100-L112` (`witness_vector_add_reversed`: `[10, 1, -4] + [5, 3, 4] = [15, 4, 0]`), `L131-L132,L172-L184` (`witness_vector_add_tiled_reversed`: `[1, 2, 3, 4] + [10, 20, 30, 40] -> Out[0]=11, Out[3]=44`), `L204-L207` (`witness_vector_sub_negative`: `1 - 3 = -2 != 4`) | [elementwise/Correct.lean](../../../../bench/tilelang/examples/elementwise/Correct.lean)`#L72,L533,L556`; [VectorAdd/RealCorrect.lean](../../../../bench/examples/VectorAdd/RealCorrect.lean)`#L24-L25,L41-L42` | Concrete Lean witness checked |
| K-L.2 `FusedSiLU` (`fused_silu`, `unfused_silu`, `fused_silu_no_residual`) | [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L216-L218,L271-L284` (`witness_fused_silu_reversed`: `X=[0, 1], Gate=[2, 1], Residual=[5, 2] -> Out=[5, 2 + sigmoid(1)]`), `L324-L327` (`witness_fused_silu_no_residual_negative`: `Out[0]=0 != 5`) | [elementwise/Correct.lean](../../../../bench/tilelang/examples/elementwise/Correct.lean)`#L75-L76,L1490,L1530`; [FusedSiLU/RealCorrect.lean](../../../../bench/examples/FusedSiLU/RealCorrect.lean)`#L17-L19,L32-L34` | Concrete Lean witness checked (BF16 cast verified against exact real formula) |
| K-L.2 `FusedSwiglu` (`fused_swiglu`, `unfused_swiglu`, `fused_swiglu_unmasked`) | [elementwise/Check.lean](../../../../bench/tilelang/examples/elementwise/Check.lean)`#L339-L340,L413-L431` (`witness_fused_swiglu_tail_reversed`: `M=4, N=3, X=[0, 1, 2], Y=[7, 2, -3] -> Out[0..2]=[0, sigmoid(1)*2, 2*sigmoid(2)*(-3)]`, untouched `Out[3]=99`), `L485-L488` (`witness_fused_swiglu_unmasked_negative`: `Out[3]=0`) | [elementwise/Correct.lean](../../../../bench/tilelang/examples/elementwise/Correct.lean)`#L79-L80,L2493,L2526`; [FusedSwiglu/RealCorrect.lean](../../../../bench/examples/FusedSwiglu/RealCorrect.lean)`#L17-L18,L31-L32` | Concrete Lean witness checked (BF16 intermediate/output cast verified against exact real formula) |
| K-L.6 A1 `vector_addition` (`masked_add`) | **None yet (stated boundary):** [families/MaskedAdd.lean](../../../../bench/tilelang/examples/families/MaskedAdd.lean)`#L49` proves concrete window widths (`width 1025 1 = 1`, `width 1024 1 = 0`, `width 0 0 = 0`), but no concrete Lean output-value witness exists in `families/` yet | [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L16-L30` (`add`, `add_output`); [families/Schedules.lean](../../../../bench/tilelang/examples/families/Schedules.lean)`#L121-L125` (`masked_add_all`) | Stated boundary; symbolic formula checked (shares `inputs["x"] + inputs["y"]` branch with K-L.2 `VectorAdd`) |
| K-L.6 A2 `softmax_triton3` (`row_softmax`) | [families/SoftmaxExecution.lean](../../../../bench/tilelang/examples/families/SoftmaxExecution.lean)`#L448-L469` (`exampleState`, `masked_pair`: `X=[0, 1], Mask=[0, -1], masked=true -> Out=[0.5, 0.5]`) | [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L32-L38` (`softmax`, `softmax_output`); [families/SoftmaxExecution.lean](../../../../bench/tilelang/examples/families/SoftmaxExecution.lean)`#L435-L443` (`outputs`) | Concrete Lean witness checked (exact `[0.5, 0.5]`) |
| K-L.6 B1 `matmul_triton1` (`product`) | **None yet (stated boundary):** [families/Check.lean](../../../../bench/tilelang/examples/families/Check.lean)`#L26` checks structural specialization via `inspectEntry` only; no concrete Lean output-value witness exists in `families/` yet | [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L40-L53` (`product`, `product_output`); [families/Product.lean](../../../../bench/tilelang/examples/families/Product.lean)`#L141-L155`; [families/Arithmetic.lean](../../../../bench/tilelang/examples/families/Arithmetic.lean)`#L52-L64` | Stated boundary; symbolic formula `sum_j a[r,j]*b[j,c]` checked |
| K-L.6 B2 `matrix_transpose` (`transpose`) | **None yet (stated boundary):** [families/Check.lean](../../../../bench/tilelang/examples/families/Check.lean)`#L25,L32-L35` checks structural specialization and `transpose_loop` AST only; no concrete Lean output-value witness exists in `families/` yet | [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L55-L64` (`transpose`, `transpose_output`); [families/Layout.lean](../../../../bench/tilelang/examples/families/Layout.lean)`#L31-L45`; [families/Schedules.lean](../../../../bench/tilelang/examples/families/Schedules.lean)`#L56-L68` | Stated boundary; symbolic formula `out[c,r] = x[r,c]` checked |
| K-L.6 C1 `attention_fwd_triton2` (`attention`) | [families/AttentionExecution.lean](../../../../bench/tilelang/examples/families/AttentionExecution.lean)`#L404-L411` (`tail_key`: `N=65`, `Q=0`, `K=1`, `V[64,:]=65` else `0`, `qs=ks=1 -> Out[64,95]=1.0`, dropping tail key gives `0.0`) | [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L66-L79` (`attentionScore`, `attention`, `attention_output`); [families/AttentionExecution.lean](../../../../bench/tilelang/examples/families/AttentionExecution.lean)`#L392-L401` (`stored`) | Concrete Lean witness checked (exact `1.0` and dropped-tail `0.0`) |
| K-L.6 C2 `rotary_transform` (`rotary`) | [families/RotaryExecution.lean](../../../../bench/tilelang/examples/families/RotaryExecution.lean)`#L450-L478` (`exampleGeometry`, `exampleMemory`, `in_place`: `D=5, Half=2, interleaved=true, conjugate=true, X=[1,2,3,4,5], Cos=0, Sin=1 -> Out=[2,-1,4,-3,5]`) | [families/Bindings.lean](../../../../bench/tilelang/examples/families/Bindings.lean)`#L82-L105` (`rotation`, `rotation_output`); [families/RotaryExecution.lean](../../../../bench/tilelang/examples/families/RotaryExecution.lean)`#L440-L448` (`outputs`) | Concrete Lean witness checked (exact `[2, -1, 4, -3, 5]`) |

## Model boundaries and harness notes

- Every TileLang kernel disables fast math (`TL_ENABLE_FAST_MATH: False`), echoed in
  `launch.compile_options` (`{"tl.enable_fast_math": false}`) for DL-03 metadata.
- **Source pinning:** [cases.py](cases.py) pins the exact SHA-256 digests of every
  TileLang and Triton source file loaded by the harnesses; [runner.py](runner.py)
  verifies the digests before importing or compiling any kernel.
- **Compile vs launch separation:** compilation failures are wrapped in
  `TileLangCompileError`, which `gpurun.child_main` maps to `compile_error` (exit code 3)
  and [judge.py](judge.py) classifies as `compile_rejected` without stopping the batch.
  In particular, [families/README.md](../../../../bench/tilelang/examples/families/README.md)
  notes that admitted TileLang kernels (such as FP32 `T.gemm` in B1 `product` or a
  non-128-multiple `T.Parallel` tail window in A1 `masked_add`) are not assumed
  compilable without device evidence; this batch collects that evidence empirically.
- **FusedSwiglu active slice (`M > N`):** `fused_swiglu` and `swiglu_mul_step` allocate
  `Out = T.empty([M], T.bfloat16)`, leaving tail indices `N..M-1` uninitialized in
  TileLang's eager output buffer. On boundary tests (`M=128, N=100`), the harness still
  launches all `M=128` CTAs (exercising the `i < N` false branch on device) and copies
  the active slice `Out[:N]` into the `[100]` protocol buffer. The negative control
  `fused_swiglu_unmasked` explicitly writes `0.0` to all `M=128` cells and is checked
  across the full `[128]` output.
- **FusedSiLU dtype:** K-L.2 uses `T.float32` inputs/intermediates and `T.bfloat16`
  output because `T.float64` is outside the admitted TileLang subset; the paired Triton
  batch uses the same FP32 inputs.

## Reproduction and offline judging

Run from the repository root (CPU-only, no GPU required):

```sh
B=experiments/interp_gpu/batches/tilelang-examples-001
PYTHONPATH=scripts python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After a GPU result bundle is returned on `gpu-results`, judge it on the development host:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT" --format markdown
```
