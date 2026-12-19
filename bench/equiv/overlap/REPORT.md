# K-S.6 (`#295`): Cross-Frontend Equivalence — Triton-Distributed ≡ TileScale for AG+GEMM and GEMM+RS

## Overview

This directory establishes multi-rank cross-frontend equivalence between the signed Triton-distributed overlap implementations and the TileScale overlap implementations for both overlapping collective+compute pairs without modifying any Triton-distributed, TileScale, or core `VeriTile/` file:

1. **Pair 1 — AllGather + GEMM (`[AllGatherGemm.lean](AllGatherGemm.lean)`):**
   - **Triton-distributed:** signed Tutorial 07 (`bench/dist/tutorials/T07/Correct.lean`, `g.t07Launch w`).
   - **TileScale:** `allgather_gemm` (`bench/tilelang/overlap/allgather_gemm/Contract.lean`, `allgather_gemm_proof/RealCorrect.lean`, `allgather_gemm_proof/Symbolic.lean`), covering both the unmodified launches (`agGemmLaunch fixedVariant`, `Symbolic.launch`, arbitrary-shape `Proof.overlap`) and an FP16-carrier `ChunkedMulti` receiver instantiation `tsAgFP16Launch` over the identical TileScale pull protocol and `env := agGemmLaunch fixedVariant` sharing one single physical `DistState` (`sharedAGInit`) with unmodified signed T07.
2. **Pair 2 — GEMM + Reduce-Scatter (`[GemmReduceScatter.lean](GemmReduceScatter.lean)`):**
   - **Triton-distributed:** signed `N = 4` Tutorial 08 (`bench/dist/tutorials/T08/Proofs/RingHandoff.lean`, `RingHandoff.launch`) and symbolic `N ≥ 2` Tutorial 08 (`RingHandoffN.lean`, `RingHandoffN.launch`).
   - **TileScale:** `gemm_reducescatter` (`bench/tilelang/overlap/gemm_reducescatter_proof/Correct.lean`), covering the unmodified two-phase `(stage, job)` launch, unmodified Phase-2 `(job N w).launch`, `shared_counter_scope`, and a BF16-cell `Job` projection `tsReduceBF16Job` for raw-`MemCell` V2.2 `DistCrossFrontendEquiv`.
3. **Closed public client (`[Check.lean](Check.lean)`):**
   Zero-`open private`, zero-`native_decide`, zero-`sorry` client instantiating concrete multi-rank positive witnesses with nonzero readbacks (`C[0] = [19, 43]`, `C[1] = [14, 30]` on 2-rank AG+GEMM; `6` on 3-rank AG+GEMM; `[98, 122, 146, 170]` on 4-rank GEMM+RS; `[3, 3]` on 2-rank GEMM+RS) and all discriminating negative controls.

## Shared Observable Surfaces

### Pair 1 (AllGather + GEMM)

- **Shared physical output addresses (`rankCAddrs n r`):** `cAddr r.val q.val = (t07SymShape n hn).cCell r.val q.val 0 = ⟨.global r.val, "C", q.val⟩` for every destination rank `r : Fin (n + 2)` and gathered row `q : Fin (n + 2)`.
- **Shared physical initial state (`sharedAGInit n hn A B`):** both unmodified signed T07 `(t07SymShape n hn).t07Launch` and TileScale `tsAgFP16Launch n hn A B r` read the exact same `.fp16` local weights in `"B"` (`bAddr r k = g.bCell r 0 k`) and overwrite the exact same `.fp16` output cells in `"C"` (starting from sentinel `73`). Private sync regions (`"ready"` / `"t07_relay_stream"` for T07; `"signal_buffer"` for TileScale) and pre-delivery shard sentinels (`55` in `"A"` vs `99` in `"ag_buffer"`) remain cleanly separated.
- **Direct unmodified comparison (`decodeAGCell`):** decodes `.fp16` (T07), `.nat` (TileScale K-S.2 `agGemmLaunch`), and `.real` (TileScale K-S.3 `Symbolic.launch`) to `Option ℝ` while keeping absent or ill-typed cells distinct from `some 0`. Both front ends match signed S7.1 `VeriTile.Dist.allGatherGemm`.

### Pair 2 (GEMM + Reduce-Scatter)

- **Zero region collision:** T08 uses `"cnt"`, `"in_flag"`, `"red_flag"`, `"in#..."` / `"in0..3"`, `"red#..."` / `"red0..3"`, and `"out"`; TileScale uses `"A"`, `"B"`, `"scattered"`, and `"result"`. One single physical state (`sharedRSInit`) satisfies both front ends' preconditions simultaneously.
- **Explicit reduction orders (`reductionOrders_agree_real`, `reductionOrders_agree_real_4`):** T08 uses clockwise right-associated `RingHandoffN.ringOrder` / `RingHandoff.ringOrder`, whereas TileScale uses counter-clockwise left-associated `AllReduceTritonDist.ringOrder` (T6 L187–196). Both cover `Fin N` exactly once (`ringOrder_covers`), so both equal signed S7 `gemmReduceScatter` in exact real arithmetic (`ℝ`).
- **Direct unmodified V0.1 `DistEquiv` (`observeRS N` / `observeRS4`):** on a single post-scatter state whose `"out"` starts non-`.bf16` (`.of .nat 0`), reads `.bf16` from T08's `outAddr r false` or `.real` from TileScale's `out r`, equating the 100% unmodified launches `RingHandoffN.launch` / `RingHandoff.launch` and `(job N w).launch`.
- **Raw-`MemCell` V0.1 `DistEquiv` & V2.2 `DistCrossFrontendEquiv` (`sharedRSOutAddrs N`):** `tsReduceBF16Job` writes `.of .bf16 (some (reduce r m))` to `RingHandoffN.outAddr r false = ⟨.global r.val, "out", 0⟩`, equating raw `MemCell`s across both front ends' distinct PC types.

## Theorem Inventory

| File | Theorem | Summary | `#axiomsClean` | `#print_trust_assumptions` |
| --- | --- | --- | --- | --- |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `tsAgFP16_correct` | `ImplementsAll` and `Completes` for FP16-carrier TileScale `tsAgFP16Launch` on `sharedAGInit`. | Pass | `none` |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `t07_tileScale_agGemm_distEquiv` | Symbolic `R = n + 2 ≤ 2^15` V0.1 `DistEquiv`, `Safe`, `Completes`, and S7.1 `allGatherGemm` agreement on `sharedAGInit`. | Pass | `same_rank_current_stream_order` (vacuous on `n = 1`) |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `t07_tileScale_agGemm_distCrossFrontendEquiv` | Symbolic `R = n + 2 ≤ 2^15` V2.2 `DistCrossFrontendEquiv` on `rankCAddrs n r`. | Pass | `same_rank_current_stream_order` (vacuous on `n = 1`) |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `t07_unmodified_agrees_with_tileScale_twoRank` | Direct unmodified signed T07 ↔ unmodified K-S.2/K-S.3 `agGemmLaunch fixedVariant` (`C[0] = [19, 43]`, `C[1] = [14, 30]`). | Pass | `same_rank_current_stream_order` (vacuous on `n = 1`) |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `t07_unmodified_agrees_with_tileScale_symbolic` | Direct unmodified signed T07 ↔ unmodified K-S.3 `Symbolic.launch A B r` for arbitrary `R = n + 2 ≤ 2^15`. | Pass | `same_rank_current_stream_order` (vacuous on `n = 1`) |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `t07_unmodified_agrees_with_tileScale_arbitrary_shape` | Every signed T07 `GlobalShape g` agrees with TileScale K-S.3 `Proof.overlap` for every `Ordered t g.bm`. | Pass | `same_rank_current_stream_order` |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `tileScale_dropWait_breaks_equiv_same_state` | **Neg 1A:** TileScale dropped-wait breaks `Safe` (`DataRace`), writes stale `198 ≠ 6`, and refutes `DistEquiv` & `DistCrossFrontendEquiv` on `sharedAGInit` where unmodified passes. | Pass | `same_rank_current_stream_order` (vacuous on `n = 1`) |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `t07_dropWait_breaks_equiv_same_state` | **Neg 1B:** T07 `t07SkipWaitLaunch` breaks `DRF`/`Safe`, writes stale `660 ≠ 43`, and refutes `DistEquiv` & `DistCrossFrontendEquiv` on `sharedAGInit` where unmodified passes. | Pass | `same_rank_current_stream_order` (vacuous on `n = 1`) |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `tileScale_wrongPayload_breaks_equiv_same_state` | **Neg 1C:** Safe/DRF perturbed TileScale (`constA4` vs `constA3`) refutes `DistEquiv` & `DistCrossFrontendEquiv` on `sharedAGInit` where unmodified passes. | Pass | `same_rank_current_stream_order` (vacuous on `n = 1`) |
| [AllGatherGemm.lean](AllGatherGemm.lean) | `tileScale_unmodified_negatives_discriminating` | **Neg 1D:** Unmodified K-S.2/K-S.3 single-change negatives (`1188 ≠ 43`, `origHostSignal`, `relaxedSignal`, `nonSymmetric`) + `crossing_fails` (`99 ≠ 3`). | Pass | `none` |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `reductionOrders_agree_real` | Exact-real agreement between T08 `RingHandoffN.ringOrder` and TileScale `ringOrder` for arbitrary `N ≥ 2`. | Pass | `none` |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `tsReduceBF16Job_correct` | `ImplementsAll` and `Completes` for `tsReduceBF16Job` (zero `open private`). | Pass | `none` |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `t08_ringN_agrees_with_tileScale_twoPhase`, `t08_signed4_agrees_with_tileScale_twoPhase` | Direct unmodified two-phase agreement (`RingHandoffN`/`RingHandoff` ↔ TileScale `stage` → `job`) from one shared physical state. | Pass | `t08_ring_wait_acquire` (signed A24) |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `t08_ringN_distEquiv_tileScale_job`, `t08_signed4_distEquiv_tileScale_job` | Direct unmodified V0.1 `DistEquiv` (`RingHandoffN`/`RingHandoff` ↔ unmodified `(job N w).launch`) under `observeRS` / `observeRS4`. | Pass | `t08_ring_wait_acquire` (signed A24) |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `t08_ringN_tileScale_distCrossFrontendEquiv`, `t08_signed4_tileScale_distCrossFrontendEquiv` | Raw-`MemCell` V0.1 `DistEquiv` and V2.2 `DistCrossFrontendEquiv` on `sharedRSOutAddrs`. | Pass | `t08_ring_wait_acquire` (signed A24) |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `t08_noWait_breaks_equiv_same_state` | **Neg 2A:** Signed `N = 4` T08 `noWaitLaunch` breaks `DRF`/`Safe`, writes stale `0 ≠ 98`, and refutes both `DistEquiv`s and `DistCrossFrontendEquiv` on `sharedRSInit` where unmodified passes. | Pass | `t08_ring_wait_acquire` (signed A24) |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `tileScale_truncatedReduce_breaks_equiv_same_state` | **Neg 2B:** Safe/DRF truncated TileScale job (`truncateRank0 = true`) refutes `DistEquiv` and `DistCrossFrontendEquiv` on `sharedRSInit` where unmodified passes. | Pass | `t08_ring_wait_acquire` (signed A24) |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `tileScale_preScatter_stale_breaks_equiv` | **Neg 2C:** Running unmodified `(job 4 w).launch` without Phase 1 `stage` reads stale `-7` slots (`-28 ≠ 98`), refuting `DistEquiv` on `initPre`. | Pass | `none` |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `tileScale_sharedCounter_scope_negative` | **Neg 2D:** T4's `gpu`/`release` shared counter fails S5 `scopeConsistent .ownRank`. | Pass | `none` |
| [GemmReduceScatter.lean](GemmReduceScatter.lean) | `bf16_t08_vs_tilescale_order_separates` | **Neg 2E:** Kernel-checked (`decide +kernel`) BF16 separation (`258 ≠ 256`) between T08's `RingHandoff.ringOrder 0` and TileScale's `ringOrder 4 0` on `[0, 256, 1, 1]`. | Pass | `none` |
| [Check.lean](Check.lean) | `check_agGemm_twoRank_equiv`, `check_agGemm_threeRank_equiv`, `check_agGemm_negatives`, `check_gemmRS_fourRank_equiv`, `check_gemmRS_twoRank_equiv`, `check_gemmRS_negatives`, `check_zeroTrust_controls` | Closed public client witnesses for all positive readbacks and discriminating negative controls across both pairs. | Pass | Transparently inherited (`same_rank_current_stream_order` / `t08_ring_wait_acquire` / `none`) |

## Honest Boundaries and Non-Claims

1. **Adequacy-by-construction on `DistCrossFrontendEquiv`:** matching `VeriTile.Equiv.CrossFrontend`, `DistFrontendSemantics.complete` is defined from each side's lowered S4 `Dist.Launch`, so `DistSegmentProjection.adequate` holds by construction rather than proving an independent Python/TIR operational semantics (pending `#1606` TileScale front-end admission).
2. **Carrier adaptation vs direct unmodified comparisons:**
   - In Pair 1, signed T07 reads `"B"` and writes `"C"` as `.of .fp16 (some x)`, whereas TileScale K-S.2 (`agGemmLaunch`) uses `.of .nat` and K-S.3 (`Symbolic.launch`) uses `.real`. `AllGatherGemm.lean` proves BOTH direct unmodified agreement via `decodeAGCell` (zero carrier adapter) AND shared-state raw-`MemCell` `DistEquiv` / `DistCrossFrontendEquiv` via `tsAgFP16Launch` (adapting `Symbolic.launch`'s carrier to `.fp16` over the identical pull protocol and `env := agGemmLaunch fixedVariant`).
   - In Pair 2, signed T08 writes `"out"` as `.of .bf16 (some x)` while TileScale K-S.5 writes `"result"` as `.real x` after an explicit two-phase bulk boundary (`stage` completes before `job`). `GemmReduceScatter.lean` proves BOTH direct unmodified two-phase agreement and direct unmodified V0.1 `DistEquiv` (`observeRS` / `observeRS4`) AND raw-`MemCell` `DistCrossFrontendEquiv` via `tsReduceBF16Job`.
3. **Inherited trust assumptions (zero new assumptions introduced):**
   - Pair 1 theorems invoking signed `T07.t07_implementsAll` transitively report `same_rank_current_stream_order (semantic source)` via `#print_trust_assumptions` even on single-node (`n = 1`) shapes where `RelayStreamOrder` holds vacuously (zero relay hops).
   - Pair 2 theorems invoking signed `T08.RingHandoff.ring_implements_all` / `RingHandoffN.ringN_implements_all` carry signed A24 (`t08_ring_wait_acquire (semantic source)`).
   - TileScale-only, scope-check, exact-real order, and BF16-separation theorems report `#print_trust_assumptions: none`.
4. **Inherited scope limits (DL-31 / A14 / upstream proofs):** single call from cleared flags/markers, CTA-level granularity, exact real arithmetic inside typed `.fp16`/`.bf16`/`.real`/`.nat` cells (no hardware floating-point rounding claim; `bf16_t08_vs_tilescale_order_separates` explicitly demonstrates that software nearest-even BF16 separates T08's and TileScale's reduction trees), T08 producer cut (`gemmVals`), TileScale K-S.5 explicit two-phase bulk boundary (not justifying T4/T6's unverified overlap), no GPU agreement run, UNSIGNED.
