# `moe-reduce-001` — D4 (`moe_reduce_rs`) and D5 (`moe_reduce_ar`) Original & Repaired GPU Batch

Protocol-1 distributed GPU batch for Issue `#1923` (owner list 40 items 14(b) & 16;
DL-52; Refs `#1590`, `#1517`). Measurements are pending; only a GPU result bundle
at the merged request commit supplies empirical evidence. No existing GPU batch
(`moe-coop-launch-001`, `moe-coop-launch-002`, `tutorials-repaired-001`, etc.)
is modified.

## Scope and interpretation notes

- **Matching repeats do not show race freedom.** Passing outputs across the 3
  fresh repeats on observed GPU schedules establish only bit-identical repeats
  and absence of observed `semantics`-class mismatches on those runs; race
  freedom rests on the Lean theorems and their stated assumptions and scope
  boundaries.
- **The reference is a numerical check, not an FP claim (tolerance outcome is
  not predicted).** Floating-point numerics and accuracy belong to
  `#1677–#1691`. Because inputs are `normal`/`boundary` on the `2^-16` grid and
  the deterministic host reference in [judge.py](judge.py) sums in sequential
  FP32 while the GPU grouped GEMM uses `tl.dot`, agreement within the
  comparator's `1e-2 + 1e-2 * |ref|` tolerance gate is **not predicted** for
  repaired runs. On every test, `judge.py` enforces expected `launch_mode`,
  bit-identical repeats (`len(distinct) == 1`), zero sentinel `footprint`,
  zero `nan_inf`, zero `semantics`-class deviation beyond `TOLERANCE_BAND`
  (`0.1 + 0.05 * max|ref|`), and DL-03 + A8 platform checks. When a test's only
  difference from the host reference is `tolerance`-class (exceeding
  `1e-2 + 1e-2 * |ref|` while staying inside `TOLERANCE_BAND`, with bit-identical
  repeats, valid `launch_mode`, zero footprint/NaN/Inf, and valid A8/DL-03),
  `judge.py` reports `verdict: "tolerance_discrepancy"` with
  `numerical_discrepancy_ref: "#1677-#1691"` and does not fail
  `repaired_passed` or exit status.
- **Launch-mode and platform gates.** Every test records the exact 10-element
  `int32` cooperative `launch_mode` vector matching
  `moe-coop-launch-002` (`[rank, ranks, triton_major, triton_minor, support_coop, options_has_coop, kw_launch_cooperative_grid, kw_use_cooperative, grid_x, compiled_coop]`).
  Both D4 and D5 cite A8 (`p2p_native_atomic_supported`); `judge.py` enforces
  DL-03 platform evidence and A8 native P2P atomic support on both directed
  links (`0->1`, `1->0`).

## Pinned source files (SHA-256)

The per-rank harness ([harness.py](harness.py)) verifies every repository source
file and every installed `triton-dist` `7908e4ea` module by exact SHA-256 before
loading or launching:

| File / module | Role | Pinned SHA-256 |
| --- | --- | --- |
| [moe_reduce_rs.py](../../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py) | D4 original (vendored) | `7b85b48a923a55ca2215c253833969dd139fa019831adc6ffa4705124eae7333` |
| [moe_reduce_rs_fixed.py](../../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py) | D4 repaired (vendored) | `50b26519e1fc042b02df69b9f79e99977c92cc2071c9c13bb9b21a88733efa79` |
| [moe_utils.py](../../../../bench/dist/moe/moe_reduce_rs/moe_utils.py) | D4 routing/topk helper (vendored) | `d493cce28c3df4d50935f932b3cd799a9d5a867ebf6457a1e2ade4645c4d7d4b` |
| [moe_reduce_ar.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py) | D5 original (vendored) | `eb6db5e0dde75a6aa4fa90c838c392bc7ee6828382869144570d54558c5bb488` |
| [moe_reduce_ar_fixed.py](../../../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py) | D5 repaired (vendored) | `503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79` |
| `triton_dist/utils.py` | Installed `7908e4ea` runtime | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| `triton_dist/kernels/nvidia/common_ops.py` | Installed `7908e4ea` runtime | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |
| `triton_dist/kernels/nvidia/moe_utils.py` | Installed `7908e4ea` runtime | `889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d` |

## Tests, geometries, and predicted verdicts

All 12 tests run under protocol 1 on one idle NVLink pair (`sm_90`, `gpus=2`,
`nodes=1`, `env="triton-dist"` at `7908e4ea`), with 3 fresh 2-rank repeats and
`rounds=2` per repeat (Call 1 warms JIT and populates context state with zero
inputs; a quiescent barrier isolates Call 2 on the test inputs, exercising
context reuse and warm-JIT stream overlap).

| Test ID | Row / path | Input set & geometry | Launch mode expectation | Predicted verdict | Lean / ledger reference |
| --- | --- | --- | --- | --- | --- |
| `d4/original/a2a/normal` | D4 `a2a` original | `ntokens=512, topk=2, E=4, K=64, N=512, n_chunks=2` | `grid_x=16, use_cooperative=1` | **pass or fail** (schedule-dependent; `1e-2 + 1e-2·\|ref\|` tolerance not predicted) | D4 ledger row (`moe_reduce_rs`), `#1590`, F08 (`stale_flag_allows_early_scatter`), F07 (`original_release_counter_not_drf`) |
| `d4/original/a2a/boundary` | D4 `a2a` original | `ntokens=256, topk=4, E=8, K=128, N=512, n_chunks=4` | `grid_x=16, use_cooperative=1` | **pass or fail** (schedule-dependent; `1e-2 + 1e-2·\|ref\|` tolerance not predicted) | D4 ledger row (`moe_reduce_rs`), `#1590`, F08 (`stale_flag_allows_early_scatter`), F07 (`original_release_counter_not_drf`) |
| `d4/fixed/a2a/normal` | D4 `a2a` repaired | `ntokens=512, topk=2, E=4, K=64, N=512, n_chunks=2` | `grid_x=16, use_cooperative=1` | **pass on exact checks** (`launch_mode`, `len(distinct)==1`, zero footprint/NaN/Inf/`semantics`, DL-03 + A8; tolerance not predicted, `#1677–#1691`) | D4 ledger row (`moe_reduce_rs`), `#1590`, signed `a2a_implements_all` / `a2a_completes` / `a2a_can_complete`, `check_host_rounds.py` |
| `d4/fixed/a2a/boundary` | D4 `a2a` repaired | `ntokens=256, topk=4, E=8, K=128, N=512, n_chunks=4` | `grid_x=16, use_cooperative=1` | **pass on exact checks** (`launch_mode`, `len(distinct)==1`, zero footprint/NaN/Inf/`semantics`, DL-03 + A8; tolerance not predicted, `#1677–#1691`) | D4 ledger row (`moe_reduce_rs`), `#1590`, signed `a2a_implements_all` / `a2a_completes` / `a2a_can_complete`, `check_host_rounds.py` |
| `d4/original/ring/normal` | D4 `ring` original | `ntokens=512, topk=2, E=4, K=64, N=512, n_chunks=2` | `grid_x=6, use_cooperative=-1` | **pass or fail** (schedule-dependent; `1e-2 + 1e-2·\|ref\|` tolerance not predicted) | D4 ledger row (`moe_reduce_rs`), `#1590`, F08 (`stale_flag_allows_early_scatter`), F07 (`original_release_counter_not_drf`), ring release-only counter & missing fence (`CounterRepair.lean`, `RingConsumerNegative.lean`) |
| `d4/original/ring/boundary` | D4 `ring` original | `ntokens=256, topk=4, E=8, K=128, N=512, n_chunks=4` | `grid_x=6, use_cooperative=-1` | **pass or fail** (schedule-dependent; `1e-2 + 1e-2·\|ref\|` tolerance not predicted) | D4 ledger row (`moe_reduce_rs`), `#1590`, F08 (`stale_flag_allows_early_scatter`), F07 (`original_release_counter_not_drf`), ring release-only counter & missing fence (`CounterRepair.lean`, `RingConsumerNegative.lean`) |
| `d4/fixed/ring/normal` | D4 `ring` repaired | `ntokens=512, topk=2, E=4, K=64, N=512, n_chunks=2` | `grid_x=6, use_cooperative=-1` | **pass on exact checks** (`launch_mode`, `len(distinct)==1`, zero footprint/NaN/Inf/`semantics`, DL-03 + A8; tolerance not predicted, `#1677–#1691`) | D4 ledger row (`moe_reduce_rs`), `#1590`, signed `ring_implements_all` / `ring_completes` / `ring_can_complete` (A21/A22) |
| `d4/fixed/ring/boundary` | D4 `ring` repaired | `ntokens=256, topk=4, E=8, K=128, N=512, n_chunks=4` | `grid_x=6, use_cooperative=-1` | **pass on exact checks** (`launch_mode`, `len(distinct)==1`, zero footprint/NaN/Inf/`semantics`, DL-03 + A8; tolerance not predicted, `#1677–#1691`) | D4 ledger row (`moe_reduce_rs`), `#1590`, signed `ring_implements_all` / `ring_completes` / `ring_can_complete` (A21/A22) |
| `d5/original/allreduce/normal` | D5 `allreduce` original | `ntokens=64, topk=2, E=4, K=64, N=512, n_chunks=2` | `grid_x=32, use_cooperative=1` | **pass or fail** (schedule-dependent; `1e-2 + 1e-2·\|ref\|` tolerance not predicted) | D5 ledger row (`moe_reduce_ar`), `#1517`, F09 (`source_missing_grid_barrier_race`, `source_not_drf`, `no_pre_barrier_race_and_wrong_output`), F10 (`Producer.lean`, `unrepaired_counter_not_drf`, `unrepaired_counter_32_2chunk_not_drf`) |
| `d5/original/allreduce/boundary` | D5 `allreduce` original | `ntokens=70, topk=3, E=4, K=128, N=512, n_chunks=2` | `grid_x=32, use_cooperative=1` | **pass or fail** (schedule-dependent; `1e-2 + 1e-2·\|ref\|` tolerance not predicted) | D5 ledger row (`moe_reduce_ar`), `#1517`, F09 (`source_missing_grid_barrier_race`, `source_not_drf`, `no_pre_barrier_race_and_wrong_output`), F10 (`Producer.lean`, `unrepaired_counter_not_drf`, `unrepaired_counter_32_2chunk_not_drf`) |
| `d5/fixed/allreduce/normal` | D5 `allreduce` repaired | `ntokens=64, topk=2, E=4, K=64, N=512, n_chunks=2` | `grid_x=32, use_cooperative=1` | **pass on exact checks** (`launch_mode`, `len(distinct)==1`, zero footprint/NaN/Inf/`semantics`, DL-03 + A8; tolerance not predicted, `#1677–#1691`) | D5 ledger row (`moe_reduce_ar`), `#1517`, signed `unified_implements_all` / `scaled_implements_all` / `scaledSource_post`, `UnifiedScaledProofs.lean` |
| `d5/fixed/allreduce/boundary` | D5 `allreduce` repaired | `ntokens=70, topk=3, E=4, K=128, N=512, n_chunks=2` | `grid_x=32, use_cooperative=1` | **pass on exact checks** (`launch_mode`, `len(distinct)==1`, zero footprint/NaN/Inf/`semantics`, DL-03 + A8; tolerance not predicted, `#1677–#1691`) | D5 ledger row (`moe_reduce_ar`), `#1517`, signed `unified_implements_all` / `scaled_implements_all` / `scaledSource_post`, `UnifiedScaledProofs.lean` |

### Predicted hardware behaviour of the original files

- **D4 original (`moe_reduce_rs.py`, a2a and ring):**
  - **Stream-capture ready-reset race (D4 ledger row model counterexample F08, `VeriTile.Bench.MoeReduceRS.Distributed.stale_flag_allows_early_scatter` in [Negatives.lean](../../../../bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean)):**
    In `run_moe_reduce_rs`, `ctx.reduce_stream.wait_stream(current_stream)` (upstream `D4:920`) precedes `ctx.gemm_done_flag.zero_()` (upstream `D4:945`). On Call 2 of `rounds=2` (reusing `ctx` while `ctx.gemm_done_flag` holds `1` from Call 1), the consumer on `reduce_stream` can pass `dl.wait(..., waitValue=1)` before Call 2 zeroes the flag and produces `grouped_gemm_out`, scattering uninitialized or stale values into `symm_reduce_scatter_buffer`. If that race window triggers on hardware, `reduced` fails the `semantics` check or differs across the 3 repeats (`flaky`); if `current_stream` wins the race on all 3 repeats, the run passes exact batch checks despite the model counterexample.
  - **Release-only producer tile counters (D4 ledger row model counterexample F07, `VeriTile.Bench.MoeReduceRS.Distributed.original_release_counter_not_drf` in [Negatives.lean](../../../../bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean)):**
    Both grouped-GEMM producers increment `gemm_counter[group_id]` with GPU release-only `atomic_add` (`D4:243`/`324`) and reset it with a plain store (`D4:246`/`327`). On `sm_90` hardware, L2 coherence commonly masks the missing acquire edge.
  - **Ring last-arriver counter and missing fence (`CounterRepair.lean`, [RingConsumerNegative.lean](../../../../bench/dist/moe/moe_reduce_rs/Proofs/RingConsumerNegative.lean)):**
    In `reduce_topk_reduce_scatter_ring_intra_node_kernel`, `rs_counter` uses system release-only `atomic_add` (`D4:723`) and the last-arriver branch calls `libshmem_device.signal_op` (`D4:725`) without a preceding `libshmem_device.fence()` after peer stores. If a peer store lags behind the signal, the receiver reads stale/zero values (`semantics` mismatch or `flaky`); on an NVLink pair, hardware ordering may mask this and allow the run to pass exact batch checks.
- **D5 original (`moe_reduce_ar.py`, `run_moe_reduce_ar`):**
  - **Missing pre-publish grid barrier (D5 ledger row model counterexample F09, `VeriTile.Bench.MoeReduceAR.SourceRace.source_missing_grid_barrier_race` / `source_not_drf` in [SourceRace.lean](../../../../bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean); `no_pre_barrier_race_and_wrong_output` in [Negatives.lean](../../../../bench/dist/moe/moe_reduce_ar/Proofs/Negatives.lean)):**
    In `reduce_topk_allreduce_kernel` (32 CTAs), CTA `0` publishes `topk_done_ptr[n_chunk] = 1` (`D5:617`) and polls peers (`D5:619–622`) with no preceding `barrier_on_this_grid`. With `ntokens=64` (2 M-tiles: CTAs `0..1`) and `ntokens=70` (3 M-tiles: CTAs `0..2`), CTA `0` can publish before CTAs `1..2` finish writing `symm_reduce_buffer`, allowing remote CTAs `1..2` to read zero/stale tiles (`D5:640`), surfacing as a `semantics` mismatch or `flaky` repeats. On small tile counts, CTAs `1..2` may finish before the remote read, in which case the run passes exact batch checks despite the proved race.
  - **Release-only producer tile counters (D5 ledger row undocumented reliance F10; [Producer.lean](../../../../bench/dist/moe/moe_reduce_ar/Proofs/Producer.lean), `unrepaired_counter_not_drf` in [Negatives.lean](../../../../bench/dist/moe/moe_reduce_ar/Proofs/Negatives.lean), `unrepaired_counter_32_2chunk_not_drf` in [UnifiedScaledProofs.lean](../../../../bench/dist/moe/moe_reduce_ar/Proofs/UnifiedScaledProofs.lean)):**
    Both grouped-GEMM producers use GPU release-only `atomic_add` (`D5:398`/`479`) and plain counter reset (`D5:401`/`482`), which `sm_90` L2 coherence commonly masks on hardware.

## Offline judging and self-test

```sh
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-reduce-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-reduce-001 -p 'test_*.py'
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform evidence, and A8 judging rules,
[D4 REPORT.md](../../../../bench/dist/moe/moe_reduce_rs/REPORT.md), and
[D5 REPORT.md](../../../../bench/dist/moe/moe_reduce_ar/REPORT.md).
