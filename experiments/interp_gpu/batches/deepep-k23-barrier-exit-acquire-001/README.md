# `deepep-k23-barrier-exit-acquire-001` — K23-Shaped `T.barrier_blocks` Exit-Acquire GPU Batch

Protocol-1 distributed GPU batch for Issue `#2164` (owner list 48 item 2, K23
`DD:70` in-kernel handoff). Measurements are pending; this README and
[`batch.json`](batch.json) commit the K23-shaped design, pinned TileScale source
references, pre-run prediction table, statistical upper-bound formulas, and
judging commands before any GPU execution.

## Background and claim boundary

In the prior litmus batch
[`deepep-barrier-exit-acquire-litmus-001`](../../reports/deepep-barrier-exit-acquire-litmus-001.md),
the L1-stress variant (`264` CTAs, with `263` co-resident helper CTAs reading
read-only sector anchor words during the `T.barrier_blocks` wait) reproduced
stale initial-sentinel reads in `40,319` of `49,152` handoff trials while its
paired acquire-exit control read `0` stale values. The direct 1-CTA variant (no
helper CTAs) read `0` stale values across `49,152` trials (`3 / 49,152 ≈ 6.10e-5`
95% confidence upper bound).

This batch tests the **K23 `notify_dispatch_main` (`DD:37–120`, specifically the
`DD:70` in-kernel handoff) shape directly**, under the registered reading of
`T.barrier_blocks` ([`TileScaleSubset.md`](../../../../documents/dist/TileScaleSubset.md),
[`PrimitiveSources.md`](../../../../documents/dist/PrimitiveSources.md) E-TS7,
E-TS8, E-TS19, A10; [`EventControlFlow.md`](../../../../documents/dist/EventControlFlow.md)
sections 3, 4.2, and 5; [`DeepEPInventory.md`](../../../../documents/dist/DeepEPInventory.md)
section 4.2):

- **K23 CTA geometry, zero helper CTAs:** launches `num_ranks + 1 = 3`
  blocks of `128` threads (4 warps × 32 threads, matching `DD:30, 55`). There
  are **no helper CTAs beyond those K23 itself launches** and no artificial
  L1-warming loops.
- **K23-shaped buffers, barrier, and post-exit loads (see deviations below):**
  - Block `0` (`bx == 0`, `DD:59–99`) executes `DD:61` `T.sync_blocks`, writes
    peer and local counts via `DD:66–68` `T.st(per_rank_buffer[rank, tx], ..., dst_pe=tx)`
    and `T.st(per_expert_buffer[rank, e], ..., dst_pe=tx)` (`per_rank_buffer`
    shape `(2, 2)`, `per_expert_buffer` shape `(2, 32)`), crosses `DD:70`
    `T.barrier_blocks`, immediately performs plain global loads of
    `per_rank_buffer` (`DD:73–77`) and `per_expert_buffer` (`DD:80–86`),
    synchronizes with `DD:87` `T.sync_threads()`, clears the four channel
    metadata arrays (`DD:94–97`), and completes the trial at `DD:99`
    `T.barrier_blocks` followed by an explicit trial-boundary `T.fence_sys()` +
    `T.sync_threads()` so `DD:70` is isolated as the sole barrier without an
    exit acquire fence.
  - Blocks `1..2` (`bx in {1, 2}`, `DD:100–118`) concurrently scan
    `is_token_in_rank` and compute the inclusive per-channel prefix sums in
    `channel_prefix_matrix` with `T.sync_threads()` (`DD:114`). They never touch
    `per_rank_buffer`, `per_expert_buffer`, or any barrier tensor.
- **Deviations from K23 (`notify_dispatch_main` in `dispatch.py`):**
  1. **Three barrier tensors instead of one:** K23 uses a single `barrier_signal`
     tensor for `DD:61`, `DD:70`, and `DD:99` (`EventControlFlow.md`, K23 table).
     This batch uses three separate barrier tensors (`start_barrier`,
     `handoff_barrier`, and `end_barrier`).
  2. **Read-only `per_rank_buffer` and omitted host-polled counter write:** In
     K23, `DD:75` reads and writes `per_rank_buffer` (under `L-count DD:74`) and
     `DD:76-77` writes the host-polled counter. This batch reads the two
     `per_rank_buffer` words and writes their sum to a sink, leaving out both
     the `per_rank_buffer` write-back and the host-polled counter write.
  3. **In-kernel 50,000-step loop with a fenced `DD:99` trial boundary:** K23
     runs once per launch, and the next handoff occurs after a kernel boundary.
     This batch loops `50,000` consecutive steps inside a single launch and adds
     `T.fence_sys()` + `T.sync_threads()` after `DD:99` as a trial boundary so
     `DD:70` is isolated as the sole barrier without an exit acquire.
  4. **Document-transcribed kernels (checkout pin does not check transcription
     fidelity):** The kernels were written from the `DD:` line references in the
     repository documents (`EventControlFlow.md`, `DeepEPInventory.md`) because
     the development host has no local copy of `dispatch.py`. The GPU-side
     SHA-256 check verifies the pinned TileScale `9ba8a605` checkout (`sync.h`,
     `ldst.h`, `dispatch.py`), not the fidelity of this transcription.
- **Why a faithful K23-shaped multi-trial kernel rather than launching pinned
  `notify_dispatch_main` in a Python loop:**
  1. The development host does not contain a local copy of
     `examples/distributed/deepseek_deepep/intranode/dispatch.py` (`9ba8a605`),
     so patching `DD:70` blind to create the `acquire_exit_control` variant
     would risk patch-context drift. Compiling standalone `@T.prim_func`
     factories against the SHA-256-verified TileScale `9ba8a605` runtime and
     `sync.h` template guarantees exact AST and lowered-CUDA equivalence
     (`kernels.verify_generated_cuda` and
     `kernels.verify_generated_cuda_pair_diff`).
  2. Calling `notify_dispatch_main` `1,000,000` times from Python with host
     counter polling would spend excessive wall time in per-launch overhead and
     would drain L1 at every kernel boundary. Running `50,000` consecutive K23
     steps per round on GPU achieves **`1,000,000` bidirectional K23 steps**
     (**`2,000,000` directed peer handoffs**, **`66,000,000` peer-written cell
     observations**) across 5 fresh 2-rank repeats within a few minutes on 2×
     H800.

**Scope and classification boundary:**

- Empirical protocol-1 GPU observations only. **No outcome of this batch is
  called a DeepEP or TileScale issue.**
- The `#1709` classification for K23 `DD:70` remains **class 甲
  (`undocumented reliance`)** unless the coordinator records otherwise from the
  judged result.
- Every test exercises only the in-kernel K23 `DD:70` handoff shape
  (`per_rank_buffer` and `per_expert_buffer` across `T.barrier_blocks`). The
  cross-kernel handoffs K23 `DD:99 -> K25` and K24 `DD:208 -> K26` are not
  exercised and remain stated boundaries whatever this batch observes.
- **`observed_consistent`** (0 stale prior-value reads across all repeats,
  rounds, trials, and peer cells, with 0 other/self/auxiliary mismatches and 0
  A8/protocol errors) on `k23_dd70/plain_exit` cannot prove hardware ordering;
  it yields a per-trial empirical 95% confidence upper bound (rule of three
  `3 / N`) of **`1.50e-6`** per directed peer handoff (`3 / 2,000,000`) and
  **`3.00e-6`** per bidirectional K23 step (`3 / 1,000,000`) on the recorded
  GPU, driver, and pinned TileScale `9ba8a605` template, while class 甲
  (`undocumented reliance`) remains in effect unless the coordinator records
  otherwise. This bound is per trial and assumes independent trials; because the
  `50,000` steps of a round share one kernel launch, SM placement, and timing
  and are therefore correlated, the **`20` fresh launches** (`5` repeats × `4`
  rounds) are the only independent units, giving a launch-level rule-of-three
  95% upper bound of **`3 / 20` (`0.15`)** if no stale read is seen.
- **`observed_inconsistent`** (`stale_prior_cells > 0` — either a stale initial
  sentinel or a stale value from an earlier trial — with
  `other_mismatch_cells == 0`, `self_mismatch_cells == 0`,
  `aux_mismatch_cells == 0`, and no A8 or protocol errors) on
  `k23_dd70/plain_exit` while `k23_dd70/acquire_exit_control` reports
  `observed_consistent` (0 stale reads) reproduces the missing-exit-acquire weak
  outcome in K23's own 3-CTA geometry (without helper CTAs) on this platform.
  Exact counts, observed rate, and first-witness records are emitted by
  [`judge.py`](judge.py); class 甲 (`undocumented reliance`) still remains unless
  the coordinator records otherwise from the judged result.
- **`unavailable`** covers any non-`ok` GPU status (`skipped_env`,
  `compile_error`, `runtime_error`, `timeout`, `input_mismatch`), any A8 link
  failure (`cudaDevP2PAttrNativeAtomicSupported != true`), any protocol/invariant
  error (`other_mismatch_cells > 0`, `self_mismatch_cells > 0`,
  `aux_mismatch_cells > 0`, or witness/config/topology mismatch), or a
  strong-control anomaly (`stale_prior_cells > 0` on
  `k23_dd70/acquire_exit_control`, which invalidates paired comparison).
- This batch does not alter `TargetLedger.md`, `PrimitiveSources.md`,
  `SourceTrust.tsv`, Lean proofs, `VeriTile/Dist/Frontend/TritonDist/`, D3 files,
  or any existing GPU batch. No ledger row changes occur until the GPU result is
  in and judged.

## Pinned sources and templates

Before any GPU work runs, [`harness.py`](harness.py) verifies the SHA-256
digests of the repository reference files, all 10 imported TileScale Python
modules listed in [`modules.json`](modules.json), the editable TileScale
checkout `HEAD` (`9ba8a605d347f600a95d0275e2639cb00122c084`), and the pinned
CUDA template files, and verifies the lowered CUDA barrier/fence/store sequence
of each compiled kernel in memory via [`kernels.py`](kernels.py)
(`verify_generated_cuda`, without emitting `.ptx` or `.ttir` files):

| Source | Pinned commit / path | Pinned SHA-256 | Role |
| --- | --- | --- | --- |
| `src/tl_templates/cuda/sync.h` | TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` | `2e582f954447acefdedacabeffe035f859c55e4ed2210e093f421e054009edbf` | Pinned `tl::barrier_blocks<need_fence>` (`L156-185`) and `tl::memory_fence_sys` (`L29-31`) |
| `src/tl_templates/cuda/ldst.h` | TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` | `0f0a0d5d9a964422b7c22e5333234fd6737cd0fd20524c1c5bd226b18a78da2e` | Pinned `tl::st` / `tl::ld` weak and relaxed templates |
| `examples/distributed/deepseek_deepep/intranode/dispatch.py` | TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` | `39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb` | DeepEP v1 K23 (`DD:37-120`, `DD:70`) reference |
| [`b11_barrier_blocks_then_load.py`](../../../../tests/dist_litmus/b11_barrier_blocks_then_load.py) | Repo `tests/dist_litmus/` | `f277cf7028a3755987264ef528f4eb3638bcb4230cd2728cc39ba3f41dc6fc29` | Formal model litmus `LIT-b11` |
| [`source-sha256.json`](../../deepep_v1/source-sha256.json) | Repo `experiments/interp_gpu/deepep_v1/` | `f10042f188de45a5670ab97010eaeb66147eec1f54aca7b7bdd3f7f29f8079cf` | DeepEP v1 original source digest table |

## Pre-run prediction and expected-outcome table

All 3 tests run under protocol 1 on one idle NVLink pair (`sm_90`, `gpus=2`,
`nodes=1`, `env="tilescale-deepep"`, `launcher="tilescale-deepep"` at TileScale
`9ba8a605d347f600a95d0275e2639cb00122c084`), with `5` fresh 2-rank repeats each.
Each repeat executes `4` rounds of `50,000` bidirectional K23 steps (`200,000`
K23 steps per repeat = `400,000` directed peer handoffs per repeat across both
ranks; **`1,000,000` bidirectional K23 steps**, **`2,000,000` directed peer
handoffs**, and **`66,000,000` peer-written cell observations** per test across
5 repeats — **40.7×** more directed trials than `LIT-b11`'s `49,152`). Every
trial exchanges `1` peer `per_rank_buffer` word (`(2, 2)` shared 32-byte L1
sector) and `32` peer `per_expert_buffer` words (`(2, 32)`) using globally
unique `(round, writer_rank, trial, slot)` signed `int32` tags so stale initial
sentinels, stale earlier-trial values, and unexpected mismatches are cleanly
separated.

| Test ID | Role | CTA geometry (helper CTAs) | `DD:70` barrier | `DD:70` exit fence | Pre-run prediction | Interpretation if `stale_prior > 0` | Interpretation if `stale_prior == 0` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `k23_dd70/plain_exit` | `candidate_under_test` | `3` CTAs (`0` helpers) | `T.barrier_blocks` | none | `observed_consistent` expected (no helper CTA re-populates L1 after entry fence); `observed_inconsistent` possible | `observed_inconsistent` (reproduces missing exit acquire in K23's own 3-CTA geometry if control is clean; class 甲 remains unless coordinator records otherwise) | `observed_consistent` (no reproduction in K23 3-CTA shape; 95% UB `3 / 2,000,000 = 1.50e-6` directed, `3 / 1,000,000 = 3.00e-6` per K23 step; class 甲 remains unless coordinator records otherwise) |
| `k23_dd70/acquire_exit_control` | `strong_control` | `3` CTAs (`0` helpers) | `T.barrier_blocks` | `T.fence_sys()` + `T.sync_threads()` | 0 stale reads (`observed_consistent`) | `unavailable` (`control_anomaly`; invalidates paired comparison) | `observed_consistent` (control valid) |
| `k23_dd70/sync_blocks_control` | `negative_control` | `3` CTAs (`0` helpers) | `T.sync_blocks` | none | Stale reads expected (`observed_inconsistent`, 3-CTA sensitivity check) | `observed_inconsistent` (harness stale-read sensitivity demonstrated in K23 3-CTA geometry) | `observed_consistent` (sensitivity not triggered in 3-CTA geometry on this platform) |

`k23_dd70/sync_blocks_control` also removes the writer's entry release
(`tl::barrier_blocks<false>`), so stale reads there may originate from the
writer side. A stale read there demonstrates that the K23-shaped harness
detects stale peer counts on this platform; it does not establish that the
reader-side L1 window tested by `k23_dd70/plain_exit` was exercised.

## Commands

GPU runner (protocol-1 execution on one idle H800 NVLink pair in `tilescale-deepep`
with CUDA toolkit >= 12.8):

```sh
PYTHONPATH=scripts python -m gpurun check-env \
    experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001
PYTHONPATH=scripts python -m gpurun run \
    experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 \
    --out <work>/results/deepep-k23-barrier-exit-acquire-001
```

Development-side DL-03 check, offline judge, and CPU self-test:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform \
    experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 <bundle-dir>
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
env -u PYTHONPATH python3 -B -m unittest discover \
    -s experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 -p 'test_*.py' -v
```

See [`GpuExchangeProtocol.md`](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform metadata, and A8 P2P native-atomic checks.
