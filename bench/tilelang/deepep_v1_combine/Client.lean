import bench.tilelang.deepep_v1_combine.Proofs
import bench.tilelang.deepep_v1_combine.NotifyCombineContract
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! # Public Client for DeepEP v1 Intranode Part 2 (K22, K27, K28 Combine)

Zero-`open private` public client exercising:
1. Unconditional kernel-checked theorems on the full 7-agent, two-rank (`WORLD_SIZE = 2`),
   singleton-event K28 combine launch (`twoRankCombineLaunch repairedVariant`):
   `combineSoundLaunch`, `twoRankCombine_drf`, `twoRankCombine_noFault`, `twoRankCombine_safe`,
   `twoRankCombine_all_complete_runs_unconditional`, `twoRankCombine_implementsAll`,
   `twoRankCombine_completes`, and `twoRankCombine_canCompleteFromEveryPrefix`;
2. Optional compiled `#guard` sanity checks of `VeriTile.Dist.Explore` on single-channel slices
   and the four behavioral/fault single-change negative controls (compiled `#guard` evaluation
   only; zero theorems depend on `#guard` results), alongside kernel-checked `¬ DRF` theorems for
   the two single-change memory-mode negative controls (`unrepairedHeadMode_not_drf` for G2(a)
   and `unrepairedCtaSharedMode_not_drf` for G3);
3. The `moeCombine_of_moeDispatch` round-trip witness and exact IEEE BF16 / FP32 witness;
4. 100% `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`) on every public
   theorem of `Kernels`, `CombineContract`, `Proofs`, and `Client`.
-/
namespace VeriTile.Bench.TileScaleDeepEPV1Combine.Client

open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Bench.TileScaleDeepEPV1Combine.Kernels
open VeriTile.Bench.TileScaleDeepEPV1Combine.Contract
open VeriTile.Bench.TileScaleDeepEPV1Combine.Proofs
open VeriTile.Bench.TileScaleDeepEPV1Combine.NotifyCombineContract

/-! ## Optional Compiled `#guard` Explorer Sanity Checks (Single-Channel Slices & Negative Controls)

These `#guard`s are compiled evaluation sanity checks only; the full two-rank all-runs, DRF,
fault-freedom, and liveness guarantees are proved unconditionally in the Lean kernel in `Proofs.lean`. -/

-- Optional compiled `#guard` sanity check on Channel 1 → 0 (Rank 1 sender → Rank 0 3-warp
-- receiver CTA with 1-slot ring reuse, singleton events, `SoundLaunch` proved).
#guard
  let r := combineReport ringReuseChannelVariant Bool.true
  !r.truncated && r.finals == [expectedRingReuseChannelObs] && r.deadlocks.isEmpty && r.schedules ≥ 1

-- Optional compiled `#guard` sanity check on Channel 0 → 1 (Rank 0 sender → Rank 1 2-warp
-- receiver CTA, singleton events, `SoundLaunch` proved).
#guard
  let r := combineReport peerRank1ChannelVariant Bool.true
  !r.truncated && r.finals == [expectedPeerRank1ChannelObs] && r.deadlocks.isEmpty && r.schedules ≥ 1

-- Single-change negative control 1 (dropped-wait: drop `recvW0_0`'s waits on
-- `warp_retired` / `warp_channel_head_idx` before token-0 head advance): exhaustive search on
-- the ring-reuse channel observes corrupt overwrite `out0_0 = 6 ≠ 4` alongside `out0_0 = 4`.
-- (Full two-rank corrupt run is kernel-proved in `droppedCtaSharedSync_corrupt_witness`; the
-- single-change G3 plain memory-mode control is kernel-proved in `unrepairedCtaSharedMode_not_drf`.)
#guard
  let r := combineReport { droppedCtaSharedSyncVariant with includeRank1 := Bool.false } Bool.true
  !r.truncated && r.finals.length > 1 &&
    r.finals.any fun o => o.contains ("out0_0", some 6)

-- Single-change negative control 2 (dropped-wait: drop `sender1`'s `DC:175` room wait on 1-slot
-- ring reuse): exhaustive search observes corrupt overwrite `out0_0 = 6 ≠ 4`. (Full two-rank
-- corrupt run is kernel-proved in `droppedRoomWait_corrupt_witness`; the single-change G2(a)
-- relaxed memory-mode control is kernel-proved in `unrepairedHeadMode_not_drf`.)
#guard
  let r := combineReport { droppedRoomWaitVariant with includeRank1 := Bool.false } Bool.true
  !r.truncated && r.finals.length > 1 &&
    r.finals.any fun o => o.contains ("out0_0", some 6)

-- Single-change negative control 3 (dropped cross-rank `DC:253` `sys` acquire on
-- `channel_tail_idx`): exhaustive search observes stale sentinel `out0_0 = 100 ≠ 4`. (Full
-- two-rank corrupt run is also kernel-proved in `droppedTailAcquire_corrupt_witness`.)
#guard
  let r := combineReport { droppedTailAcquireVariant with includeRank1 := Bool.false } Bool.true
  !r.truncated && r.finals.length > 1 &&
    r.finals.any fun o => o.contains ("out0_0", some 100)

-- Single-change negative control 4 (non-symmetric heap fault, `symmetric := false`, full
-- two-rank launch): exhaustive search confirms 0 complete runs and non-empty stuck/fault prefixes.
#guard
  let r := combineReport nonSymmetricVariant Bool.true
  !r.truncated && r.finals.isEmpty && !r.deadlocks.isEmpty

/-! ## Public Client Instantiation of Headline Theorems -/

/-- Public client check instantiating the K22/K27 boundary records, `SoundLaunch`, unconditional
kernel-checked `Safe` (`DRF` + `¬ Fault`), `ImplementsAll` (connecting `combineOfState f.mem`
directly to signed `moeCombine twoRankOrder twoRankBack`), `Completes`, and
`CanCompleteFromEveryPrefix` on the full 7-agent two-rank combine launch. -/
theorem client_deepep_v1_combine_summary :
    (k22Boundary 2 2).distEvents = [] ∧
    (k22Boundary 2 2).hasSourceIntraCtaBarrier = Bool.false ∧
    Primitive.Rows.TileScale.«barrier_blocks» ∈ VeriTile.TileLang.Scale.Comm.noCounterpart ∧
    SoundLaunch (twoRankCombineLaunch repairedVariant) ∧
    Safe (twoRankCombineLaunch repairedVariant) initialCombineState ∧
    ImplementsAll (twoRankCombineLaunch repairedVariant) initialCombineState
      (fun f => observe combineObs f = expectedCombineObs ∧
        combineOfState f.mem = moeCombine twoRankOrder twoRankBack) ∧
    Completes (twoRankCombineLaunch repairedVariant) initialCombineState ∧
    CanCompleteFromEveryPrefix (twoRankCombineLaunch repairedVariant) initialCombineState :=
  ⟨k22_emits_no_dist_events 2 2, (k22_unestablished_intra_cta_order 2 2).1,
    k27_barrier_blocks_in_noCounterpart, combineSoundLaunch repairedVariant,
    twoRankCombine_safe, twoRankCombine_implementsAll, twoRankCombine_completes,
    twoRankCombine_canCompleteFromEveryPrefix⟩

/-! ## Axiom Cleanliness (`#axiomsClean`) on Every Public Theorem -/

-- Kernels.lean (stated boundaries, lowerings, SyncEdges, negative primitive controls, MoE & BF16)
#axiomsClean k22_emits_no_dist_events
#axiomsClean k22_unestablished_intra_cta_order
#axiomsClean dc36_sync_blocks_lower
#axiomsClean dc39_barrier_blocks_lower
#axiomsClean dc56_send_head_ld_nc_lower
#axiomsClean k27_barrier_blocks_in_noCounterpart
#axiomsClean k27_sync_blocks_in_noCounterpart
#axiomsClean k27_barrier_blocks_no_exit_acquire_syncEdge
#axiomsClean k27_sync_blocks_no_syncEdge
#axiomsClean dc175_wait_ge_head_lower
#axiomsClean dc189_put_warp_lower
#axiomsClean dc201_src_idx_ld_nc_lower
#axiomsClean dc202_channel_src_idx_st_lower
#axiomsClean dc207_topk_weights_ld_nc_lower
#axiomsClean dc208_channel_topk_weights_st_lower
#axiomsClean dc218_channel_tail_st_release_lower
#axiomsClean dc230_232_shared_init_lower
#axiomsClean dc247_warp_retired_ld_cta_acquire_lower
#axiomsClean dc253_channel_tail_ld_sys_acquire_lower
#axiomsClean dc255_shared_tail_st_cta_release_lower
#axiomsClean dc261_warp_retired_ld_cta_acquire_lower
#axiomsClean dc262_warp_head_ld_cta_acquire_lower
#axiomsClean dc265_channel_head_st_sys_release_lower
#axiomsClean dc265_unmodified_channel_head_st_sys_relaxed_lower
#axiomsClean dc281_send_head_ld_nc_lower
#axiomsClean dc284_286_shared_tail_ld_cta_acquire_lower
#axiomsClean dc312_channel_x_ld_nc_lower
#axiomsClean dc333_channel_weights_ld_nc_lower
#axiomsClean dc343_345_warp_head_st_cta_release_lower
#axiomsClean dc350_warp_retired_st_cta_release_lower
#axiomsClean k28_unmodified_g3_cta_plain_and_relaxed_lower
#axiomsClean a11_cta_scope_restricted_to_deepep_pin
#axiomsClean k28_channel_tail_sys_syncEdge
#axiomsClean k28_channel_head_g2a_repaired_syncEdge
#axiomsClean k28_shared_tail_cta_syncEdge
#axiomsClean k28_warp_head_cta_syncEdge
#axiomsClean k28_warp_retired_cta_syncEdge
#axiomsClean k28_cta_no_syncEdge_across_ctas
#axiomsClean k28_g3_unmodified_plain_shared_no_syncEdge_and_conflict
#axiomsClean k28_g2a_unmodified_head_relaxed_no_syncEdge
#axiomsClean twoRank_moeDispatch
#axiomsClean twoRank_expert
#axiomsClean twoRank_storeBack
#axiomsClean twoRank_order_valid
#axiomsClean twoRankCombine_roundtrip_moeCombine_of_moeDispatch
#axiomsClean twoRankCombine_bf16_exact

-- CombineContract.lean, Proofs.lean, & Client.lean
#axiomsClean combineReduceSound
#axiomsClean combineSoundLaunch
#axiomsClean initialCombineState_satisfies_postK27Boundary
#axiomsClean expectedCombineObs_implies_moeCombine
#axiomsClean replaySchedule_sound
#axiomsClean within_of_run
#axiomsClean replayReachesObs_sound
#axiomsClean twoRankCombine_completes_witness
#axiomsClean droppedCtaSharedSync_corrupt_witness
#axiomsClean droppedRoomWait_corrupt_witness
#axiomsClean droppedTailAcquire_corrupt_witness
#axiomsClean nonSymmetric_no_complete_runs
#axiomsClean unrepairedHeadMode_not_drf
#axiomsClean unrepairedCtaSharedMode_not_drf
#axiomsClean twoRankCombine_drf
#axiomsClean twoRankCombine_noFault
#axiomsClean twoRankCombine_safe
#axiomsClean twoRankCombine_all_complete_runs_unconditional
#axiomsClean twoRankCombine_implementsAll
#axiomsClean twoRankCombine_completes
#axiomsClean twoRankCombine_canCompleteFromEveryPrefix
#axiomsClean client_deepep_v1_combine_summary

-- NotifyCombineContract.lean (#2599: repaired K27 + K25/K26 -> K27 AfterNotify discharge)
#axiomsClean k27BackwardScan_correct
#axiomsClean k25_then_k27_pure_exact
#axiomsClean repairedK27_soundLaunch
#axiomsClean repairedK27_drf
#axiomsClean repairedK27PeerProbe_drf
#axiomsClean k27_noFault
#axiomsClean k27_canCompleteFromEveryPrefix
#axiomsClean repairedK27_completes
#axiomsClean repairedK27_implementsAll
#axiomsClean repairedK27_cross_rank_hb
#axiomsClean repairedK27_correct
#axiomsClean k25_then_repairedK27_discharges_afterNotify
#axiomsClean k25_then_repairedK27_completes_to_afterNotify
#axiomsClean neg_k27_droppedExitAcquire_no_cross_rank_hb
#axiomsClean neg_k27_droppedExitAcquire_not_drf
#axiomsClean neg_k27_without_k25_fails_afterNotify
#axiomsClean neg_k27_droppedBackwardScan_fails_afterNotify
#axiomsClean k25_then_repairedK27_premises_satisfiable
#axiomsClean repairedK27_premises_satisfiable
#axiomsClean k27SendHead_eq_parametric
#axiomsClean afterNotifyCombine_to_parametric
#axiomsClean k25_then_repairedK27_parametricCombine_correct
#axiomsClean repairedK27_barrier_matches_lower

/-! ## Trust-Assumption Checks (`#guard_msgs in #print_trust_assumptions`, all `none`) -/

/-- info: Trust assumptions used by k22_emits_no_dist_events:
  none -/
#guard_msgs in #print_trust_assumptions k22_emits_no_dist_events

/-- info: Trust assumptions used by k22_unestablished_intra_cta_order:
  none -/
#guard_msgs in #print_trust_assumptions k22_unestablished_intra_cta_order

/-- info: Trust assumptions used by dc36_sync_blocks_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc36_sync_blocks_lower

/-- info: Trust assumptions used by dc39_barrier_blocks_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc39_barrier_blocks_lower

/-- info: Trust assumptions used by dc56_send_head_ld_nc_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc56_send_head_ld_nc_lower

/-- info: Trust assumptions used by k27_barrier_blocks_in_noCounterpart:
  none -/
#guard_msgs in #print_trust_assumptions k27_barrier_blocks_in_noCounterpart

/-- info: Trust assumptions used by k27_sync_blocks_in_noCounterpart:
  none -/
#guard_msgs in #print_trust_assumptions k27_sync_blocks_in_noCounterpart

/-- info: Trust assumptions used by k27_barrier_blocks_no_exit_acquire_syncEdge:
  none -/
#guard_msgs in #print_trust_assumptions k27_barrier_blocks_no_exit_acquire_syncEdge

/-- info: Trust assumptions used by k27_sync_blocks_no_syncEdge:
  none -/
#guard_msgs in #print_trust_assumptions k27_sync_blocks_no_syncEdge

/-- info: Trust assumptions used by dc175_wait_ge_head_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc175_wait_ge_head_lower

/-- info: Trust assumptions used by dc189_put_warp_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc189_put_warp_lower

/-- info: Trust assumptions used by dc201_src_idx_ld_nc_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc201_src_idx_ld_nc_lower

/-- info: Trust assumptions used by dc202_channel_src_idx_st_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc202_channel_src_idx_st_lower

/-- info: Trust assumptions used by dc207_topk_weights_ld_nc_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc207_topk_weights_ld_nc_lower

/-- info: Trust assumptions used by dc208_channel_topk_weights_st_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc208_channel_topk_weights_st_lower

/-- info: Trust assumptions used by dc218_channel_tail_st_release_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc218_channel_tail_st_release_lower

/-- info: Trust assumptions used by dc230_232_shared_init_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc230_232_shared_init_lower

/-- info: Trust assumptions used by dc247_warp_retired_ld_cta_acquire_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc247_warp_retired_ld_cta_acquire_lower

/-- info: Trust assumptions used by dc253_channel_tail_ld_sys_acquire_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc253_channel_tail_ld_sys_acquire_lower

/-- info: Trust assumptions used by dc255_shared_tail_st_cta_release_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc255_shared_tail_st_cta_release_lower

/-- info: Trust assumptions used by dc261_warp_retired_ld_cta_acquire_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc261_warp_retired_ld_cta_acquire_lower

/-- info: Trust assumptions used by dc262_warp_head_ld_cta_acquire_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc262_warp_head_ld_cta_acquire_lower

/-- info: Trust assumptions used by dc265_channel_head_st_sys_release_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc265_channel_head_st_sys_release_lower

/-- info: Trust assumptions used by dc265_unmodified_channel_head_st_sys_relaxed_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc265_unmodified_channel_head_st_sys_relaxed_lower

/-- info: Trust assumptions used by dc281_send_head_ld_nc_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc281_send_head_ld_nc_lower

/-- info: Trust assumptions used by dc284_286_shared_tail_ld_cta_acquire_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc284_286_shared_tail_ld_cta_acquire_lower

/-- info: Trust assumptions used by dc312_channel_x_ld_nc_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc312_channel_x_ld_nc_lower

/-- info: Trust assumptions used by dc333_channel_weights_ld_nc_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc333_channel_weights_ld_nc_lower

/-- info: Trust assumptions used by dc343_345_warp_head_st_cta_release_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc343_345_warp_head_st_cta_release_lower

/-- info: Trust assumptions used by dc350_warp_retired_st_cta_release_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc350_warp_retired_st_cta_release_lower

/-- info: Trust assumptions used by k28_unmodified_g3_cta_plain_and_relaxed_lower:
  none -/
#guard_msgs in #print_trust_assumptions k28_unmodified_g3_cta_plain_and_relaxed_lower

/-- info: Trust assumptions used by a11_cta_scope_restricted_to_deepep_pin:
  none -/
#guard_msgs in #print_trust_assumptions a11_cta_scope_restricted_to_deepep_pin

/-- info: Trust assumptions used by k28_channel_tail_sys_syncEdge:
  none -/
#guard_msgs in #print_trust_assumptions k28_channel_tail_sys_syncEdge

/-- info: Trust assumptions used by k28_channel_head_g2a_repaired_syncEdge:
  none -/
#guard_msgs in #print_trust_assumptions k28_channel_head_g2a_repaired_syncEdge

/-- info: Trust assumptions used by k28_shared_tail_cta_syncEdge:
  none -/
#guard_msgs in #print_trust_assumptions k28_shared_tail_cta_syncEdge

/-- info: Trust assumptions used by k28_warp_head_cta_syncEdge:
  none -/
#guard_msgs in #print_trust_assumptions k28_warp_head_cta_syncEdge

/-- info: Trust assumptions used by k28_warp_retired_cta_syncEdge:
  none -/
#guard_msgs in #print_trust_assumptions k28_warp_retired_cta_syncEdge

/-- info: Trust assumptions used by k28_cta_no_syncEdge_across_ctas:
  none -/
#guard_msgs in #print_trust_assumptions k28_cta_no_syncEdge_across_ctas

/-- info: Trust assumptions used by k28_g3_unmodified_plain_shared_no_syncEdge_and_conflict:
  none -/
#guard_msgs in #print_trust_assumptions k28_g3_unmodified_plain_shared_no_syncEdge_and_conflict

/-- info: Trust assumptions used by k28_g2a_unmodified_head_relaxed_no_syncEdge:
  none -/
#guard_msgs in #print_trust_assumptions k28_g2a_unmodified_head_relaxed_no_syncEdge

/-- info: Trust assumptions used by twoRank_moeDispatch:
  none -/
#guard_msgs in #print_trust_assumptions twoRank_moeDispatch

/-- info: Trust assumptions used by twoRank_expert:
  none -/
#guard_msgs in #print_trust_assumptions twoRank_expert

/-- info: Trust assumptions used by twoRank_storeBack:
  none -/
#guard_msgs in #print_trust_assumptions twoRank_storeBack

/-- info: Trust assumptions used by twoRank_order_valid:
  none -/
#guard_msgs in #print_trust_assumptions twoRank_order_valid

/-- info: Trust assumptions used by twoRankCombine_roundtrip_moeCombine_of_moeDispatch:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_roundtrip_moeCombine_of_moeDispatch

/-- info: Trust assumptions used by twoRankCombine_bf16_exact:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_bf16_exact

/-- info: Trust assumptions used by combineReduceSound:
  none -/
#guard_msgs in #print_trust_assumptions combineReduceSound

/-- info: Trust assumptions used by combineSoundLaunch:
  none -/
#guard_msgs in #print_trust_assumptions combineSoundLaunch

/-- info: Trust assumptions used by initialCombineState_satisfies_postK27Boundary:
  none -/
#guard_msgs in #print_trust_assumptions initialCombineState_satisfies_postK27Boundary

/-- info: Trust assumptions used by expectedCombineObs_implies_moeCombine:
  none -/
#guard_msgs in #print_trust_assumptions expectedCombineObs_implies_moeCombine

/-- info: Trust assumptions used by replaySchedule_sound:
  none -/
#guard_msgs in #print_trust_assumptions replaySchedule_sound

/-- info: Trust assumptions used by within_of_run:
  none -/
#guard_msgs in #print_trust_assumptions within_of_run

/-- info: Trust assumptions used by replayReachesObs_sound:
  none -/
#guard_msgs in #print_trust_assumptions replayReachesObs_sound

/-- info: Trust assumptions used by twoRankCombine_completes_witness:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_completes_witness

/-- info: Trust assumptions used by droppedCtaSharedSync_corrupt_witness:
  none -/
#guard_msgs in #print_trust_assumptions droppedCtaSharedSync_corrupt_witness

/-- info: Trust assumptions used by droppedRoomWait_corrupt_witness:
  none -/
#guard_msgs in #print_trust_assumptions droppedRoomWait_corrupt_witness

/-- info: Trust assumptions used by droppedTailAcquire_corrupt_witness:
  none -/
#guard_msgs in #print_trust_assumptions droppedTailAcquire_corrupt_witness

/-- info: Trust assumptions used by nonSymmetric_no_complete_runs:
  none -/
#guard_msgs in #print_trust_assumptions nonSymmetric_no_complete_runs

/-- info: Trust assumptions used by unrepairedHeadMode_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions unrepairedHeadMode_not_drf

/-- info: Trust assumptions used by unrepairedCtaSharedMode_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions unrepairedCtaSharedMode_not_drf

/-- info: Trust assumptions used by twoRankCombine_drf:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_drf

/-- info: Trust assumptions used by twoRankCombine_noFault:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_noFault

/-- info: Trust assumptions used by twoRankCombine_safe:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_safe

/-- info: Trust assumptions used by twoRankCombine_all_complete_runs_unconditional:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_all_complete_runs_unconditional

/-- info: Trust assumptions used by twoRankCombine_implementsAll:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_implementsAll

/-- info: Trust assumptions used by twoRankCombine_completes:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_completes

/-- info: Trust assumptions used by twoRankCombine_canCompleteFromEveryPrefix:
  none -/
#guard_msgs in #print_trust_assumptions twoRankCombine_canCompleteFromEveryPrefix

/-- info: Trust assumptions used by client_deepep_v1_combine_summary:
  none -/
#guard_msgs in #print_trust_assumptions client_deepep_v1_combine_summary

-- NotifyCombineContract.lean trust-assumption checks (#2599)

/-- info: Trust assumptions used by k27BackwardScan_correct:
  none -/
#guard_msgs in #print_trust_assumptions k27BackwardScan_correct

/-- info: Trust assumptions used by k25_then_k27_pure_exact:
  none -/
#guard_msgs in #print_trust_assumptions k25_then_k27_pure_exact

/-- info: Trust assumptions used by repairedK27_soundLaunch:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_soundLaunch

/-- info: Trust assumptions used by repairedK27_drf:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_drf

/-- info: Trust assumptions used by repairedK27PeerProbe_drf:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27PeerProbe_drf

/-- info: Trust assumptions used by k27_noFault:
  none -/
#guard_msgs in #print_trust_assumptions k27_noFault

/-- info: Trust assumptions used by k27_canCompleteFromEveryPrefix:
  none -/
#guard_msgs in #print_trust_assumptions k27_canCompleteFromEveryPrefix

/-- info: Trust assumptions used by repairedK27_completes:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_completes

/-- info: Trust assumptions used by repairedK27_implementsAll:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_implementsAll

/-- info: Trust assumptions used by repairedK27_cross_rank_hb:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_cross_rank_hb

/-- info: Trust assumptions used by repairedK27_correct:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_correct

/-- info: Trust assumptions used by k25_then_repairedK27_discharges_afterNotify:
  none -/
#guard_msgs in #print_trust_assumptions k25_then_repairedK27_discharges_afterNotify

/-- info: Trust assumptions used by k25_then_repairedK27_completes_to_afterNotify:
  none -/
#guard_msgs in #print_trust_assumptions k25_then_repairedK27_completes_to_afterNotify

/-- info: Trust assumptions used by neg_k27_droppedExitAcquire_no_cross_rank_hb:
  none -/
#guard_msgs in #print_trust_assumptions neg_k27_droppedExitAcquire_no_cross_rank_hb

/-- info: Trust assumptions used by neg_k27_droppedExitAcquire_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions neg_k27_droppedExitAcquire_not_drf

/-- info: Trust assumptions used by neg_k27_without_k25_fails_afterNotify:
  none -/
#guard_msgs in #print_trust_assumptions neg_k27_without_k25_fails_afterNotify

/-- info: Trust assumptions used by neg_k27_droppedBackwardScan_fails_afterNotify:
  none -/
#guard_msgs in #print_trust_assumptions neg_k27_droppedBackwardScan_fails_afterNotify

/-- info: Trust assumptions used by k25_then_repairedK27_premises_satisfiable:
  none -/
#guard_msgs in #print_trust_assumptions k25_then_repairedK27_premises_satisfiable

/-- info: Trust assumptions used by repairedK27_premises_satisfiable:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_premises_satisfiable

/-- info: Trust assumptions used by k27SendHead_eq_parametric:
  none -/
#guard_msgs in #print_trust_assumptions k27SendHead_eq_parametric

/-- info: Trust assumptions used by afterNotifyCombine_to_parametric:
  none -/
#guard_msgs in #print_trust_assumptions afterNotifyCombine_to_parametric

/-- info: Trust assumptions used by k25_then_repairedK27_parametricCombine_correct:
  none -/
#guard_msgs in #print_trust_assumptions k25_then_repairedK27_parametricCombine_correct

/-- info: Trust assumptions used by repairedK27_barrier_matches_lower:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_barrier_matches_lower

/-! ## Sign-package witness (`#2600`) -/

open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract in
/-- Closed witness for `repairedK27_correct`: the `send_head` state left by a complete run of
`k25SendHeadLaunch` from garbage (`999`) memory on `sampleRouting` meets the premise, and from it
repaired K27 is race-free, some run completes, and every complete run ends in `AfterNotifyCombine`. -/
theorem repairedK27_correct_witness :
    ∃ σ : DistState, PostDispatchSendHeadState 2 2 sampleRouting σ ∧
      DRF (repairedK27Launch 2 2 repairedK27Variant) σ ∧
      Completes (repairedK27Launch 2 2 repairedK27Variant) σ ∧
      ImplementsAll (repairedK27Launch 2 2 repairedK27Variant) σ
        (fun f => AfterNotifyCombineState 2 2 sampleRouting f.mem ∧
          AfterNotifyCombine sampleRouting (combineNotifyViewOfState 2 2 f.mem)) := by
  obtain ⟨sched₁, f₁, r₁, hc₁, -⟩ :=
    k25SendHead_completes 2 2 sampleRouting (mkGarbageSendHeadState 2)
  have hpost : PostDispatchSendHeadState 2 2 sampleRouting f₁.mem :=
    ((k25SendHead_implementsAll 2 2 sampleRouting (mkGarbageSendHeadState 2) rfl).2
      sched₁ f₁ r₁ hc₁).1
  have h := repairedK27_correct 2 2 sampleRouting f₁.mem hpost
  exact ⟨f₁.mem, hpost, h.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩

#axiomsClean repairedK27_correct_witness

/-- info: Trust assumptions used by repairedK27_correct_witness:
  none -/
#guard_msgs in #print_trust_assumptions repairedK27_correct_witness

end VeriTile.Bench.TileScaleDeepEPV1Combine.Client
