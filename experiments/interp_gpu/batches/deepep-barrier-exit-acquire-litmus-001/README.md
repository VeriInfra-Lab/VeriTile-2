# `deepep-barrier-exit-acquire-litmus-001` — DeepEP `T.barrier_blocks` Exit-Acquire GPU Litmus Batch

Protocol-1 distributed GPU litmus batch for Issue `#2132` (owner list 46 item 5,
K23/K24 candidate). Measurements are pending; this README and [`batch.json`](batch.json)
commit the pre-run prediction, pinned TileScale source references, test matrix,
and judging commands before any GPU execution.

## Background and claim boundary

Under the registered reading of `T.barrier_blocks`
([`TileScaleSubset.md`](../../../../documents/dist/TileScaleSubset.md),
[`PrimitiveSources.md`](../../../../documents/dist/PrimitiveSources.md) E-TS7,
E-TS8, E-TS19, A10), `T.barrier_blocks` performs a system-scope release on entry
(`tl::memory_fence_sys()` = `fence.acq_rel.sys`) and exits from a
`ld_volatile_global` spin loop with `__syncthreads()` and **no exit acquire
fence**. In DeepEP intranode dispatch, K23 reads peer-written buffers after
`T.barrier_blocks` at `DD:70`, and K23 (`DD:99`) and K24 (`DD:208`) hand off
zeroed metadata to K25/K26 across their final `T.barrier_blocks`. The event-level
litmus [`LIT-b11`](../../../../tests/dist_litmus/b11_barrier_blocks_then_load.py)
formalizes this pattern and finds a data race in 12 of 12 schedules (`#2077`).

Scope: every test hands data over inside one kernel launch, as at K23 `DD:70` (the LIT-b11 shape). The cross-kernel handoffs K23 `DD:99` → K25 and K24 `DD:208` → K26 are not exercised: a kernel boundary lies between their barrier exit and the later accesses. A reproduction here confirms the missing exit acquire for the in-kernel handoff of K23 `DD:70` only. The `DD:99` and `DD:208` handoffs, and with them K24, stay candidate findings whatever this batch observes.

Empirical protocol-1 GPU observations only:

- **`observed_inconsistent`** on a `plain_exit` variant (`stale_init_sentinel_cells > 0`
  with `other_mismatch_cells == 0`, `warmup_mismatch_cells == 0`,
  `anchor_mismatch_cells == 0`, and no A8 or protocol errors) while its paired
  `acquire_exit_control` reports `observed_consistent` (0 stale reads) reproduces
  the LIT-b11 weak outcome on the recorded GPU, driver, and pinned TileScale
  `9ba8a605` template. Exact trial counts, cell counts, and first-witness values
  are recorded by [`judge.py`](judge.py).
- **`observed_consistent`** (0 stale initial-sentinel reads across all repeats,
  rounds, trials, and cells) on the `plain_exit` variants cannot prove hardware
  ordering and leaves the missing acquire at `T.barrier_blocks` exit as an
  unconfirmed candidate finding (K22–K28 remain stated boundaries). Sensitivity
  must be read alongside `lit_b11_l1_stress/sync_blocks_control`.
- **`unavailable`** covers any non-`ok` GPU status (`skipped_env`,
  `compile_error`, `runtime_error`, `timeout`, `input_mismatch`), any A8 link
  failure (`cudaDevP2PAttrNativeAtomicSupported != true`), any protocol/invariant
  error (`other_mismatch_cells > 0`, `warmup_mismatch_cells > 0`,
  `anchor_mismatch_cells > 0`, or witness/config/topology mismatch), or a
  strong-control anomaly (`stale_init_sentinel_cells > 0` on an
  `acquire_exit_control` variant, which invalidates comparison for its paired
  `plain_exit` test).
- This batch does not alter `TargetLedger.md`, `PrimitiveSources.md`,
  `SourceTrust.tsv`, Lean proofs, `VeriTile/Dist/Frontend/TritonDist/`, D3 files,
  or any existing GPU batch. No ledger row changes occur until the GPU result is
  in and judged.

## Pinned sources and templates

Before any GPU work runs, [`harness.py`](harness.py) verifies the SHA-256
digests of the repository reference files, all 10 imported TileScale Python
modules listed in [`modules.json`](modules.json), the editable TileScale
checkout `HEAD` (`9ba8a605d347f600a95d0275e2639cb00122c084`), and the pinned
CUDA template files, and verifies the lowered CUDA barrier/fence sequence of
each compiled kernel in memory via [`kernels.py`](kernels.py)
(`verify_generated_cuda`, without emitting `.ptx` or `.ttir` files):

| Source | Pinned commit / path | Pinned SHA-256 | Role |
| --- | --- | --- | --- |
| `src/tl_templates/cuda/sync.h` | TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` | `2e582f954447acefdedacabeffe035f859c55e4ed2210e093f421e054009edbf` | Pinned `tl::barrier_blocks<need_fence>` (`L156-185`) and `tl::memory_fence_sys` (`L29-31`) |
| `src/tl_templates/cuda/ldst.h` | TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` | `0f0a0d5d9a964422b7c22e5333234fd6737cd0fd20524c1c5bd226b18a78da2e` | Pinned `tl::st` / `tl::ld` weak and relaxed templates |
| `examples/distributed/deepseek_deepep/intranode/dispatch.py` | TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` | `39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb` | DeepEP v1 K23 (`DD:66-75, 99`) and K24 (`DD:201-208`) reference |
| [`b11_barrier_blocks_then_load.py`](../../../../tests/dist_litmus/b11_barrier_blocks_then_load.py) | Repo `tests/dist_litmus/` | `f277cf7028a3755987264ef528f4eb3638bcb4230cd2728cc39ba3f41dc6fc29` | Formal model litmus `LIT-b11` |
| [`source-sha256.json`](../../deepep_v1/source-sha256.json) | Repo `experiments/interp_gpu/deepep_v1/` | `f10042f188de45a5670ab97010eaeb66147eec1f54aca7b7bdd3f7f29f8079cf` | DeepEP v1 original source digest table |

## Pre-run prediction and expected-outcome table

All 5 tests run under protocol 1 on one idle NVLink pair (`sm_90`, `gpus=2`,
`nodes=1`, `env="tilescale-deepep"`, `launcher="tilescale-deepep"` at TileScale
`9ba8a605d347f600a95d0275e2639cb00122c084`), with `3` fresh 2-rank repeats each.
Each repeat executes `4` alternating-direction rounds (`0->1` on even rounds,
`1->0` on odd rounds) of `4096` fresh non-reused trials (`16,384` handoff trials
per repeat; `49,152` trials and `11,010,048` payload cell observations across 3
repeats). Each trial spans `32` 32-byte L1 sectors (`8` `int32` words/sector:
word `0` is a read-only anchor never written by either rank; words `1..7` are
payload words written by the writer via `T.st(..., dst_pe=peer)`).

Because `tl::barrier_blocks<true>` executes `memory_fence_sys()` at barrier
*entry* (before the spin), the `lit_b11_l1_stress` pair launches co-resident
reader-rank helper CTAs (`num_ctas = 264`, 1 warp per helper CTA) that
continuously load only the read-only sector anchor word (`word 0`) during the
barrier wait while the writer sweeps a deterministic arrival skew
(`(trial % 32) * 8` dependent steps). This re-populates the reader SM's L1
sectors *after* the entry fence and *before* the peer writes land in L2, without
introducing any data race on payload words (`words 1..7`).

| Test ID | Role | Handoff barrier | Exit fence | L1 stress (`num_ctas`) | Pre-run prediction | Interpretation if `stale_init > 0` | Interpretation if `stale_init == 0` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `lit_b11_direct/plain_exit` | `candidate_under_test` | `T.barrier_blocks` | none | off (`1`) | Stale reads possible (`observed_inconsistent` or `observed_consistent`) | `observed_inconsistent` (reproduces candidate if paired control is `observed_consistent`) | `observed_consistent` (no reproduction in 1-CTA direct shape) |
| `lit_b11_direct/acquire_exit_control` | `strong_control` | `T.barrier_blocks` | `T.fence_sys()` + `T.sync_threads()` | off (`1`) | 0 stale reads (`observed_consistent`) | `unavailable` (`control_anomaly`; invalidates paired comparison) | `observed_consistent` (control valid) |
| `lit_b11_l1_stress/plain_exit` | `candidate_under_test` | `T.barrier_blocks` | none | on (`264`) | Stale reads possible (`observed_inconsistent` or `observed_consistent`) | `observed_inconsistent` (reproduces candidate if paired control is `observed_consistent`) | `observed_consistent` (no reproduction; candidate stays unconfirmed) |
| `lit_b11_l1_stress/acquire_exit_control` | `strong_control` | `T.barrier_blocks` | `T.fence_sys()` + `T.sync_threads()` | on (`264`) | 0 stale reads (`observed_consistent`) | `unavailable` (`control_anomaly`; invalidates paired comparison) | `observed_consistent` (control valid) |
| `lit_b11_l1_stress/sync_blocks_control` | `negative_control` | `T.sync_blocks` | none | on (`264`) | Stale reads expected (`observed_inconsistent`, sensitivity check) | `observed_inconsistent` (batch stale-read sensitivity demonstrated) | `observed_consistent` (batch sensitivity not demonstrated on this platform) |

The `sync_blocks_control` also removes the writer's entry release, so its stale reads may come from the writer side. A stale read there shows that the harness can detect stale values on this platform. It does not show that the reader-side window tested by the `plain_exit` variants was exercised.

## Commands

GPU runner (protocol-1 execution on one idle H800 NVLink pair in `tilescale-deepep`
with CUDA toolkit >= 12.8):

```sh
PYTHONPATH=scripts python -m gpurun check-env \
    experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001
PYTHONPATH=scripts python -m gpurun run \
    experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 \
    --out <work>/results/deepep-barrier-exit-acquire-litmus-001
```

Development-side DL-03 check, offline judge, and CPU self-test:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform \
    experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 <bundle-dir>
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
env -u PYTHONPATH python3 -B -m unittest discover \
    -s experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 -p 'test_*.py' -v
```

See [`GpuExchangeProtocol.md`](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform metadata, and A8 P2P native-atomic checks.
