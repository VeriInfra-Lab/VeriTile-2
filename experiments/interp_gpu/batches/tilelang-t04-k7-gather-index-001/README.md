# Tutorial 04 K7 (`calc_gather_index._kernel`) TileLang Single-GPU Compare Batch (`tilelang-t04-k7-gather-index-001`, Refs #2587)

This Protocol 1 `compare` batch runs the **project-authored** single-GPU TileLang port
([k7_gather_index.py](../../../../bench/tilelang/tutorials/T04_local/k7_gather_index.py))
mirroring K7 `calc_gather_index._kernel` in the repaired Tutorial 04 source
([04-deepseek-infer-all2all-fixed.py](../../../../bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py),
lines 299–316; textually identical to `04-deepseek-infer-all2all.py` lines 296–313, shifted by +3 lines).
There is no upstream TileLang counterpart at pinned `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.
No GPU request issue is opened here; no GPU result is attached.

- **Exclusive pair:** no (single-GPU local index inversion, `gpus: 1`, `nodes: 1`, `sm: 90`, `env: tilelang`, `free_memory_per_gpu_gib: 1`).

## Scope (3 cases: 2 positive + 1 deterministic negative control)

- `k7_gather_index/gather_index_kernel/normal` (`positive`, `ntokens=32, topk=4, TOTAL=128, ROW_START=32, ROW_END=96, OUT_LEN=64`, `int32`)
- `k7_gather_index/gather_index_kernel/boundary` (`positive`, `ntokens=25, topk=4, TOTAL=100, ROW_START=17, ROW_END=73, OUT_LEN=56`, `int32`)
- `k7_gather_index/gather_index_neg_no_topk_div/normal` (`negative`, `ntokens=32, topk=4, TOTAL=128, ROW_START=32, ROW_END=96, OUT_LEN=64`, drops `// TOPK`, verified offline to disagree on active lanes and match `negative_expected_tensors`)

## Deviations from Tutorial 04

- Tutorial `calc_gather_index._kernel` runs `BLOCK_SIZE = 1024` lanes per program with mask
  `offset < ntokens * topk` and `other=-1`, reads a 2-D `scatter_index`, and writes into a
  host-zeroed `gather_index` (`torch.zeros`).
- This port runs one single-thread CTA per offset with no lane mask on a flattened 1-D
  `ScatterIndex`, allocates `T.empty` output (relying on the permutation premise to write every
  cell in `[0, ROW_END - ROW_START)`), binds `TOPK`, `ROW_START`, and `ROW_END` as compile-time
  parameters, and encodes `s >= ROW_START and s < ROW_END` as nested `if` statements (since `and`
  in `if` is TileScale-only in `VeriTile.TileLang`).

## Rule 10.6 Cross-Front-End Note

In `t04-fp8-001`, K7 runs internally inside the multi-rank T04 pipeline (where `gather_index` is
derived over the full rank range `0..ntokens*topk` as an intermediate input to `all_to_all_kernel`
rather than a standalone sliced `[ROW_START, ROW_END)` single-kernel batch). Standalone Torch
reference comparison is therefore used here, while `Check.lean::k7GatherIndexSpec_eq_tritonDist`
proves definitional equality between `k7GatherIndexSpec` and Triton-distributed `gatherIndexSpec`.

## Lean Theorems, Proved Geometry vs GPU Test Geometry

- **Quotations & acceptance:** [Kernels.lean](../../../../bench/tilelang/tutorials/T04_local/Kernels.lean) (`k7GatherIndexKernel`, `k7GatherIndexNegDropRowStartKernel`, `k7GatherIndexNegNoTopkDivKernel`), checked against `k7_gather_index.py` by [check_correspondence.py](../../../../bench/tilelang/tutorials/T04_local/check_correspondence.py).
- **Correctness theorems:** [Correct.lean](../../../../bench/tilelang/tutorials/T04_local/Correct.lean) & [Check.lean](../../../../bench/tilelang/tutorials/T04_local/Check.lean):
  - `k7_gather_index_cta` and `k7_gather_index_grid`: proved for all `ntokens, topk, rowStart, rowEnd, outLen` with `0 < ntokens * topk < 2^31`, `0 < topk < 2^31`, `rowStart <= rowEnd <= ntokens * topk`, `outLen = rowEnd - rowStart`, any host permutation `sortedPos : Equiv.Perm (Fin (ntokens * topk))`, and every `Nodup` covering CTA schedule via `Program.execCta` (exact signed int32; no floating-point claim).
  - `k7GatherIndexSpec_eq_tritonDist` (`Check.lean`): proves `@k7GatherIndexSpec = @VeriTile.Bench.T04.Proofs.LocalHelpers.gatherIndexSpec := rfl`.
  - Negative controls: `k7_gather_index_neg_drop_row_start_disagrees` (drops `- ROW_START`; proved on a **widened output buffer** `rowEnd <= outLen` — in the kernel's own `outLen = rowEnd - rowStart` geometry that control writes out of bounds) and `k7_gather_index_neg_no_topk_div_disagrees` (drops `// TOPK`, stays in-geometry).
- **Concrete zero-binder witnesses:** [Check.lean](../../../../bench/tilelang/tutorials/T04_local/Check.lean):
  - `witness_k7_gather_index_reversed` and `witness_k7_neg_no_topk_div`: `ntokens=3, topk=2, rowStart=2, rowEnd=5, outLen=3` (`GatherIndex = [2, 0, 1]`, exterior sentinels untouched).
  - `witness_k7_neg_drop_row_start`: `ntokens=3, topk=2, rowStart=2, rowEnd=5`, **widened buffer `outLen=5`** (disclosed above).
- **GPU test geometry:** `ntokens=32, topk=4` (`OUT_LEN=64`) and `ntokens=25, topk=4` (`OUT_LEN=56`), both inside the proved `ntokens * topk < 2^31` envelope.
- **Reference note:** `runner.py::reference` is a PyTorch re-implementation of `k7GatherIndexSpec` (not mechanically extracted from Lean). Committed CPU unit tests in [test_tilelang_t04_k7_gather_index.py](test_tilelang_t04_k7_gather_index.py) check the reference and negative control numerically against `Check.lean` and verify offline that the negative control disagrees on the generated `batch.json` inputs.

## Model Boundaries and Harness Notes

- Fast math is disabled (`TL_ENABLE_FAST_MATH: False`, echoed in `launch.compile_options`).
- Compile failures are tagged with `TileLangCompileError` (exit code 3 -> `compile_rejected`).
- Both `run` and `reference` derive `scatter_index = exp_indices.flatten().argsort(stable=True).argsort().to(torch.int32)` matching `04-deepseek-infer-all2all-fixed.py:318-319`, guaranteeing a deterministic bijection on `0..TOTAL-1` with zero write races and full `OUT_LEN` coverage.
- `gather_index_neg_no_topk_div` is the memory-safe in-geometry GPU negative control (writes all `OUT_LEN` cells); `gather_index_neg_drop_row_start` is proved in `Correct.lean` and `Check.lean` on a widened buffer (`outLen = 5`).
- Output sentinel is `0x80000000` (Protocol 1 default `int32` sentinel).

## Reproduction and Offline Judging

```sh
B=experiments/interp_gpu/batches/tilelang-t04-k7-gather-index-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

After the GPU bundle returns on `gpu-results`:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$COMMIT" --format markdown
```
