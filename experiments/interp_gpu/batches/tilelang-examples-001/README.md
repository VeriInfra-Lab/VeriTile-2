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
