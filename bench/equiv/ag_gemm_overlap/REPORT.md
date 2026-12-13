# Multi-Rank Overlapped AG+GEMM Equivalence Report (`#255`, V3.7)

## Overview

This benchmark establishes multi-rank equivalence between the repaired overlapped AllGather+GEMM launch of Tutorial 07 (`GlobalShape.t07Launch`) and the non-overlapped two-phase composition (`allgather` then `GEMM`, `seqLaunch`) across **all schedules** on every signed Tutorial 07 geometry (`GlobalShape`), proved directly from the signed T07 theorems (the headline does **not** use `#244` `Chunked.overlap`), together with concrete nonzero FP16 multi-rank witnesses and missing-wait negative controls (including an unconditional single-node witness with no open premises). The public client also instantiates `#244` `VeriTile.Equiv.Optimization.Chunked.overlap` on an illustrative hand-written 2-chunk layout at T07 cell addresses; this layout is **not** linked to the T07 launch or front end.

## Architecture

- **`bench/equiv/ag_gemm_overlap/SeqLaunch.lean`**:
  - Defines the non-overlapped multi-rank launch `seqLaunch g w` on the exact same signed T07 `GlobalShape` and initial distributed state (`g.InitData aIn bIn init`).
  - Producer agents (`k18`, direct intra-node `put_segment_signal`, and 2-hop relay `await_forward` + `put_segment_signal`) are identical to `g.t07Launch w`.
  - Each K17 consumer CTA (`k17Agent dst pid`) runs two non-overlapped phases:
    1. **AllGather barrier phase (`.gather q`, `q = 0 .. g.w - 1`)**: waits on every source shard's ready word `ready[dst][q] == g.value` (`.shmem .acquire`) before executing any GEMM tile.
    2. **Pure GEMM phase (`.gather g.w`)**: executes the quoted K17 prologue followed by all `ctaTurns pid` GEMM tiles of CTA `(dst, pid)` in a single sequential `Segment` (`seqGemmSegment`) with zero interleaved communication events.
  - Proves `seq_soundLaunch` (`SoundLaunch (seqLaunch g w)`).
- **`bench/equiv/ag_gemm_overlap/SeqProof.lean`**:
  - Establishes a simulation invariant (`SeqInv`) projecting every reachable configuration `s` of `seqLaunch g w` (erasing K17 consumer steps) to a reachable configuration `u` of `g.t07Launch w` via a strictly monotone history embedding.
  - Proves `seq_drf` (`DRF`), `seq_no_fault` (`¬ Fault`), `seq_implementsAll` / `seq_implementsAll_spec` (`ImplementsAll` matching signed S7.1 `allGatherGemm` via `T07.Correct.expectedC_eq_allGatherGemm`), `seq_canCompleteFromEveryPrefix` (`CanCompleteFromEveryPrefix`), and `seq_completes` (`Completes`).
- **`bench/equiv/ag_gemm_overlap/Equiv.lean`**:
  - Proves `ag_gemm_overlap_equiv_seq`: for every signed T07 `GlobalShape`, `CellWrites`, valid initial state `g.InitData aIn bIn init`, and B3(b) relay stream-order witness `order : g.RelayStreamOrder`, both `g.t07Launch w` and `seqLaunch g w` satisfy `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, exact per-cell output agreement across every pair of complete schedules matching signed S7.1 `allGatherGemm`, `DistEquiv` on `observeC g`, and `CompleteOutput` on `specObserveC g aIn bIn`.
  - Proves the negative control theorems `t07_skipWait_dataRace` and `t07_skipWait_not_equiv`: removing K17 CTA `(dst0, pid0)`'s turn-0 ready wait (`g.t07SkipWaitLaunch w dst0 pid0`) breaks both safety (concrete 4-step racing execution reaching `DataRace`, hence `¬ DRF` and `¬ Safe`) and equivalence (concrete completed stale-read execution producing a distinct output cell, hence `¬ DistEquiv` against both `seqLaunch g w` and `g.t07Launch w`).
  - Provides concrete non-vacuous multi-rank witnesses (`Examples.example4x2_equiv_seq`, `Examples.example1x2_straddle_equiv_seq`, `Examples.example4x2_noWait_not_equiv`, and the unconditional single-node negative witness `Examples.example1x2_straddle_noWait_not_equiv`).
- **`tests/lean/equiv/AgGemmOverlap.lean`** (zero `open private`):
  - Public client instantiating all multi-rank equivalence and negative theorems on signed 4-rank (`2 × 2` multi-node, `K = 65`, `C[0][128, 0] = 66`, `C[3][0, 0] = 260`, overwriting sentinel `C = 73`) and 2-rank (`1 × 2` single-node straddling-tile, zero relay hops, discharging `RelayStreamOrder` unconditionally for both positive equivalence and the missing-wait negative `C[1][0, 0] = 7040 ≠ 128`) geometries.
  - Also instantiates `#244` `VeriTile.Equiv.Optimization.Chunked.overlap` (`eager` vs `delayed`) on a separate illustrative hand-written 2-chunk FP16 layout (`t07ChunkedLayout`) placed at T07 cell addresses (not linked to the T07 launch or front end), proving `Layout.Valid`, `Safe`, `Completes`, `DistEquiv`, concrete `CompleteOutput` `(130, 132)` matching `specObserveC multiNodeShape nonzeroA nonzeroB` numerically on that single instance, and the no-wait negative `client_chunked_t07_noWait_unsafe` (`DataRace`, `¬ DRF`, `¬ Safe`, and stale read `238 ≠ 130`).
- **`VeriTile/Equiv/ChunkedMulti.lean`** (unsigned, `#1575`):
  - Generalizes signed `#244`/`#1565` `Chunked.Layout` / `Chunked.overlap` (without modifying signed `EquivLibSpec.lean`) to multiple concurrent producer CTAs, per-chunk synchronization family (`.atomic .sys` or `.shmem`), and `.eq`/`.ge` wait comparisons (`MultiLayout`, `MultiLayout.Valid`, `MultiLayout.overlap`, `MultiLayout.overlap_completeOutput`, and the backward specialization `ofSignedLayout`).
- **`bench/equiv/ag_gemm_overlap/T07ChunkedLink.lean`** (unsigned, `#1575`):
  - Interface-level link from Tutorial 07's geometry (`GlobalShape`), cell addresses (`aCell`, `bCell`, `cCell`, `readyCell`), initial state (`InitData`), and S7.1 output definitions (`specObserveC` / `allGatherGemm`) to `ChunkedMulti.MultiLayout.overlap` (`t07ReceiverLayout`, `t07ReceiverLayout_valid_t07Launch`, `t07_chunked_overlap`, `t07_chunked_agrees_with_t07Launch`, and the dropped-wait negative `t07_chunked_noWait_fails`).
- **`tests/lean/equiv/T07ChunkedOverlap.lean`** (unsigned, `#1575`, zero `open private`):
  - Public client exercising backward specialization of signed `Chunked.Layout` (`ofSignedLayout_recovers_chunked_overlap`), the 4-rank (`2 × 2`, 3 concurrent modelled remote producers) T07 `MultiLayout.overlap` link for both `.eq` and `.ge` `.shmem` waits and `.global`/`.ownRank` reach, output agreement with `t07Launch` on `observeRemoteC` (`C[0][128, 0] = 66`), and negative controls (dropped `.shmem` wait → `DataRace` + stale `3575 ≠ 66` + `¬ DistEquiv`; `waitVal = 0`, flag aliasing, and mixed `.atomic .sys`/`.shmem` family → `¬ Valid`).

## Headline Theorems and Trust Assumptions

| Theorem | Module | Axiom Audit | `#print_trust_assumptions` |
| --- | --- | --- | --- |
| `seq_soundLaunch` | `bench.equiv.ag_gemm_overlap.SeqLaunch` | Standard base ✓ | `none` |
| `seq_no_fault` | `bench.equiv.ag_gemm_overlap.SeqProof` | Standard base ✓ | `none` |
| `seq_canCompleteFromEveryPrefix` | `bench.equiv.ag_gemm_overlap.SeqProof` | Standard base ✓ | `none` |
| `seq_drf` / `seq_implementsAll_spec` / `seq_completes` | `bench.equiv.ag_gemm_overlap.SeqProof` | Standard base ✓ | `same_rank_current_stream_order (semantic source)` |
| `ag_gemm_overlap_equiv_seq` | `bench.equiv.ag_gemm_overlap.Equiv` | Standard base ✓ | `same_rank_current_stream_order (semantic source)` |
| `t07_skipWait_dataRace` | `bench.equiv.ag_gemm_overlap.Equiv` | Standard base ✓ | `none` |
| `t07_skipWait_not_equiv` | `bench.equiv.ag_gemm_overlap.Equiv` | Standard base ✓ | `same_rank_current_stream_order (semantic source)` |
| `client_4x2_equiv_seq` / `client_1x2_straddle_equiv_seq` | `tests.lean.equiv.AgGemmOverlap` | Standard base ✓ | `same_rank_current_stream_order (semantic source)` |
| `client_4x2_noWait_not_equiv` / `client_1x2_straddle_noWait_not_equiv` | `tests.lean.equiv.AgGemmOverlap` | Standard base ✓ | `same_rank_current_stream_order (semantic source)` |
| `client_chunked_t07_overlap` | `tests.lean.equiv.AgGemmOverlap` | Standard base ✓ | `none` |
| `client_chunked_t07_noWait_unsafe` | `tests.lean.equiv.AgGemmOverlap` | Standard base ✓ | `none` |
| `t07_chunked_overlap` (unsigned, `#1575`) | `bench.equiv.ag_gemm_overlap.T07ChunkedLink` | Standard base ✓ | `none` |
| `t07_chunked_agrees_with_t07Launch` (unsigned, `#1575`) | `bench.equiv.ag_gemm_overlap.T07ChunkedLink` | Standard base ✓ | `same_rank_current_stream_order (semantic source)` |
| `t07_chunked_noWait_fails` (unsigned, `#1575`) | `bench.equiv.ag_gemm_overlap.T07ChunkedLink` | Standard base ✓ | `none` |
| `client_4x2_t07_chunked_overlap_eq` / `_ge` / `_ownRank` (unsigned, `#1575`) | `tests.lean.equiv.T07ChunkedOverlap` | Standard base ✓ | `none` |
| `client_4x2_t07_chunked_agrees_t07Launch` (unsigned, `#1575`) | `tests.lean.equiv.T07ChunkedOverlap` | Standard base ✓ | `same_rank_current_stream_order (semantic source)` |
| `client_4x2_t07_chunked_noWait_fails` / `client_t07_invalid_layouts` (unsigned, `#1575`) | `tests.lean.equiv.T07ChunkedOverlap` | Standard base ✓ | `none` |

## Scope and Caveats

- The headline T07 equivalence (`ag_gemm_overlap_equiv_seq`) is proved directly from the signed T07 theorems and does **not** use `#244` `Chunked.overlap` or `#1575` `ChunkedMulti.MultiLayout.overlap`. The client `AgGemmOverlap.lean`'s `Chunked.overlap` instantiation (`t07ChunkedLayout`) is a separate hand-written 2-chunk layout at T07 cell addresses that is not linked to the T07 launch or front end; its chunk function `(a0 + 64) * B` fits `nonzeroA`/`nonzeroB` numerically for that single instance rather than modeling K17.
- The unsigned `#1575` link (`T07ChunkedLink.lean` / `T07ChunkedOverlap.lean`) is an **interface-level** link from T07's geometry, addresses, initial state, and S7.1 output definitions to `ChunkedMulti.MultiLayout.overlap`, not a proof about K17/K18/relay programs or the T07 host launch. Specifically: `q.launch (g.t07Launch canonicalWriter) ...` reuses the environment fields (`symm`, `reach`, `gridRank`, `roster`, `cells`) of `g.t07Launch canonicalWriter` with generic publisher programs (using the `g.intraAgent src dst` identifier for every remote `src ≠ dst`, whereas `g.t07Launch` routes cross-node shards via `k18Agent`/`relayPutAgent`) and a single receiver CTA `g.k17Agent dst pid` that computes all remote-shard rows of `C[dst]` (not K17's multi-CTA tile split or K17/K18/relay control flow, and excluding the own-rank shard `src = dst`, which is already local in `InitData`). `t07_chunked_agrees_with_t07Launch` links `q.launch` and `g.t07Launch` through their shared S7.1 remote-shard output `specRemoteC g aIn bIn dst` rather than by relating their traces.
- Follows Tutorial 07's signed Option (a2) scope: S3 real arithmetic (no floating-point rounding claim), whole-CTA participation, initialized K17 scalar registers and local bootstrap folded into `InitData`, and multi-node relay ordering conditioned on signed B3(b) `RelayStreamOrder` (`same_rank_current_stream_order`, vacuously discharged on single-node shapes such as `straddleShape`, though transitively listed by `#print_trust_assumptions` through the general multi-node theorem).
- GPU numerical execution / hardware agreement (V3.12, `#260`) is tracked separately and is outside the scope of this proof artifact.
