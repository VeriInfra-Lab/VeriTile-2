import bench.tilelang.deepep_v1.Kernels
import bench.tilelang.deepep_v1.DispatchContract
import bench.tilelang.deepep_v1.ParametricRing
import bench.tilelang.deepep_v1.ParametricDispatchContract
import bench.tilelang.deepep_v1.CachedDispatchContract
import bench.tilelang.deepep_v1.NotifyRepairContract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for DeepEP v1 Intranode Dispatch Path (`#179`, Part 1)

Zero-`open private` public client exercising:
1. All K23/K24/K25/K26 primitive-lowering lemmas, positive `SyncEdge` theorems,
   frozen `MoEDispatch` agreement, and exact BF16 representability from `Kernels.lean`;
2. All three primitive-level negative controls in `Kernels.lean`:
   (a) unmodified `scope="gpu"` offset loads (`DD:432, 434, 674, 676`) conflict across
       ranks under A7 and form no cross-rank `SyncEdge`;
   (b) `T.barrier_blocks` (`DD:70, 99, 208`, E-TS8 / E-TS19) is in `noCounterpart` and
       has no exit acquire (`¬ SyncEdge`);
   (c) unrepaired `sem="relaxed"` head stores (`DD:511, 740`) form no `SyncEdge`;
3. Unconditional kernel-checked S4 contract theorems on the 8-agent concurrent per-peer
   warp-group singleton-event launch (`DispatchContract.lean`, zero `#guard`-only claims):
   `twoRankDispatch_soundLaunch`, `twoRankDispatch_drf`, `twoRankDispatch_noFault`,
   `twoRankDispatch_canComplete`, `twoRankDispatch_completes`, `twoRankDispatch_implementsAll`,
   and `twoRankDispatch_correct`;
4. Five single-change kernel-checked protocol negative controls (`DispatchContract.lean`):
   (i) `neg_droppedOffsetSync_breaks_moeDispatch` (`offsetWait := false` only),
   (ii) `neg_droppedRoomWait_breaks_moeDispatch` (`roomWait := false` only),
   (iii) `neg_unrepairedHeadMode_dataRace` (`headMode := .atomic .sys .relaxed` only, G2(a)),
   (iv) `neg_unmodifiedOffsetLd_dataRace` (`offsetLdMode := .atomic .gpu .relaxed` only, A7),
   (v) `neg_nonSymmetric_fault` (`symmetric := false` only);
5. `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`) on every public
   theorem. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.Client

open VeriTile.Dist
open VeriTile.Bench.TileScaleDeepEPV1
open VeriTile.Bench.TileScaleDeepEPV1.DispatchContract
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract

/-! ## 1. Public Re-Checks & Axiom / Trust-Assumption Audits -/

-- Kernels.lean public theorems
#axiomsClean notify_sync_blocks_lower
#axiomsClean notify_barrier_blocks_lower
#axiomsClean notify_barrier_blocks_in_noCounterpart
#axiomsClean notify_barrier_blocks_no_exit_acquire
#axiomsClean notify_sync_blocks_no_syncEdge
#axiomsClean dispatch_offset_store_lower
#axiomsClean dispatch_offset_wait_ne_lower
#axiomsClean dispatch_offset_wait_ne_no_dl
#axiomsClean dispatch_offset_ld_unmodified_lower
#axiomsClean dispatch_offset_ld_repaired_lower
#axiomsClean dispatch_offset_ld_unmodified_cross_rank_negative
#axiomsClean dispatch_offset_ld_repaired_atomic_cross_rank
#axiomsClean dispatch_put_warp_lower
#axiomsClean dispatch_tail_release_lower
#axiomsClean dispatch_tail_acquire_lower
#axiomsClean dispatch_tail_syncEdge
#axiomsClean dispatch_tail_wait_syncEdge
#axiomsClean dispatch_head_wait_ge_lower
#axiomsClean dispatch_head_store_unrepaired_lower
#axiomsClean dispatch_head_store_unrepaired_no_syncEdge
#axiomsClean dispatch_head_store_repaired_lower
#axiomsClean dispatch_head_repaired_syncEdge
#axiomsClean twoRankFixture_meets_moeDispatch
#axiomsClean twoRankPayloads_bf16_exact

-- DispatchContract.lean public theorems
#axiomsClean expectedDispatchObs_implies_moeDispatch
#axiomsClean twoRankDispatch_soundLaunch
#axiomsClean twoRankDispatch_drf
#axiomsClean twoRankDispatch_noFault
#axiomsClean twoRankDispatch_canComplete
#axiomsClean twoRankDispatch_completes
#axiomsClean twoRankDispatch_complete_post
#axiomsClean twoRankDispatch_implementsAll
#axiomsClean twoRankDispatch_correct
#axiomsClean neg_droppedOffsetSync_breaks_moeDispatch
#axiomsClean neg_droppedRoomWait_breaks_moeDispatch
#axiomsClean neg_unrepairedHeadMode_dataRace
#axiomsClean neg_unmodifiedOffsetLd_dataRace
#axiomsClean neg_nonSymmetric_fault

-- ParametricRing.lean public routing/layout theorems
#axiomsClean DispatchParams.rows_assigns
#axiomsClean DispatchParams.sum_localExpertWeight_eq_routing_weight

-- ParametricDispatchContract.lean (K25 dispatch_main, fully symbolic)
#axiomsClean afterNotifyDispatch_satisfiable
#axiomsClean parametricDispatch_soundLaunch
#axiomsClean parametricDispatch_drf
#axiomsClean parametricDispatch_noFault
#axiomsClean parametricDispatch_canComplete
#axiomsClean parametricDispatch_completes
#axiomsClean parametricDispatch_implementsAll
#axiomsClean parametricDispatch_correct
#axiomsClean neg_k25_droppedOffsetSync_breaks_moeDispatch
#axiomsClean neg_k25_droppedRoomWait_breaks_moeDispatch
#axiomsClean neg_k25_unrepairedHeadMode_not_drf
#axiomsClean neg_k25_unmodifiedOffsetLd_not_drf
#axiomsClean neg_k25_nonSymmetric_fault
#axiomsClean twoRankFixtureParams_routing_dest
#axiomsClean twoRankFixtureParams_rows
#axiomsClean twoRankFixtureParams_tokens

-- CachedDispatchContract.lean (K26 cached_dispatch_main, fully symbolic)
#axiomsClean afterNotifyCachedDispatch_satisfiable
#axiomsClean k25_post_rezero_satisfies_afterNotifyCached
#axiomsClean parametricCachedDispatch_soundLaunch
#axiomsClean parametricCachedDispatch_drf
#axiomsClean parametricCachedDispatch_noFault
#axiomsClean parametricCachedDispatch_canComplete
#axiomsClean parametricCachedDispatch_completes
#axiomsClean parametricCachedDispatch_implementsAll
#axiomsClean parametricCachedDispatch_correct
#axiomsClean neg_k26_droppedOffsetSync_breaks_moeDispatch
#axiomsClean neg_k26_droppedRoomWait_breaks_moeDispatch
#axiomsClean neg_k26_unrepairedHeadMode_not_drf
#axiomsClean neg_k26_unmodifiedOffsetLd_not_drf
#axiomsClean neg_k26_nonSymmetric_fault
#axiomsClean neg_k26_missingTailLeader_not_completes

-- NotifyRepairContract.lean public theorems (#2599: repaired K23, repaired K24, K25/K26 routed send_head, direct #2613 bridges)
#axiomsClean repairedBarrierBlocks_lower_eq
#axiomsClean repaired_barrier_blocks_syncEdge
#axiomsClean unrepaired_barrier_blocks_no_roundEdge
#axiomsClean unrepaired_vs_repaired_barrier_blocks
#axiomsClean repairedK23_soundLaunch
#axiomsClean repairedK23_drf
#axiomsClean repairedK23_noFault
#axiomsClean repairedK23_canCompleteFromEveryPrefix
#axiomsClean repairedK23_completes
#axiomsClean repairedK23_implementsAll
#axiomsClean repairedK23_cross_rank_hb
#axiomsClean repairedK23_correct
#axiomsClean neg_k23_droppedExitAcquire_not_drf
#axiomsClean neg_k23_nonSymmetric_fault
#axiomsClean repairedK23_premises_satisfiable
#axiomsClean repairedK24_soundLaunch
#axiomsClean repairedK24_drf
#axiomsClean repairedK24PeerProbe_drf
#axiomsClean k24_noFault
#axiomsClean k24_canCompleteFromEveryPrefix
#axiomsClean repairedK24_completes
#axiomsClean repairedK24_frame
#axiomsClean repairedK24_implementsAll_frame
#axiomsClean repairedK24_implementsAll
#axiomsClean repairedK24_cross_rank_hb
#axiomsClean repairedK24_correct
#axiomsClean neg_k24_droppedExitAcquire_no_cross_rank_hb
#axiomsClean neg_k24_droppedExitAcquire_not_drf
#axiomsClean repairedK24_premises_satisfiable
#axiomsClean k25SendHeadPass_spec
#axiomsClean k25SendHeadPass_postDispatch
#axiomsClean k25SendHead_soundLaunch
#axiomsClean k25SendHead_drf
#axiomsClean k25SendHead_noFault
#axiomsClean k25SendHead_canCompleteFromEveryPrefix
#axiomsClean k25SendHead_completes
#axiomsClean k25SendHead_frame
#axiomsClean k25SendHead_implementsAll
#axiomsClean k25SendHead_correct
#axiomsClean k25SendHead_premises_satisfiable
#axiomsClean count_dispatchParams_eq_routeLen
#axiomsClean prefixSum_dispatchParams_eq_startOffset
#axiomsClean endOffset_dispatchParams_eq_endOffset
#axiomsClean ringChannelZero_to_parametric
#axiomsClean afterNotifyDispatchState_to_parametric
#axiomsClean repairedK23_discharges_parametricDispatch
#axiomsClean repairedK23_parametricDispatch_correct
#axiomsClean repairedK24_discharges_parametricCachedDispatch
#axiomsClean repairedK24_parametricCachedDispatch_correct
#axiomsClean k25_then_repairedK24_discharges_parametricCachedDispatch
#axiomsClean k25_then_repairedK24_parametricCachedDispatch_correct
#axiomsClean repairedK23_repairedK24_parametric_premises_satisfiable
#axiomsClean repairedK23_barrier1_matches_lower
#axiomsClean repairedK23_barrier2_matches_lower
#axiomsClean repairedK24_barrier_matches_lower

/--
info: Trust assumptions used by notify_sync_blocks_lower:
  none
-/
#guard_msgs in #print_trust_assumptions notify_sync_blocks_lower

/--
info: Trust assumptions used by notify_barrier_blocks_lower:
  none
-/
#guard_msgs in #print_trust_assumptions notify_barrier_blocks_lower

/--
info: Trust assumptions used by notify_barrier_blocks_in_noCounterpart:
  none
-/
#guard_msgs in #print_trust_assumptions notify_barrier_blocks_in_noCounterpart

/--
info: Trust assumptions used by notify_barrier_blocks_no_exit_acquire:
  none
-/
#guard_msgs in #print_trust_assumptions notify_barrier_blocks_no_exit_acquire

/--
info: Trust assumptions used by notify_sync_blocks_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions notify_sync_blocks_no_syncEdge

/--
info: Trust assumptions used by dispatch_offset_store_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_offset_store_lower

/--
info: Trust assumptions used by dispatch_offset_wait_ne_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_offset_wait_ne_lower

/--
info: Trust assumptions used by dispatch_offset_wait_ne_no_dl:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_offset_wait_ne_no_dl

/--
info: Trust assumptions used by dispatch_offset_ld_unmodified_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_offset_ld_unmodified_lower

/--
info: Trust assumptions used by dispatch_offset_ld_repaired_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_offset_ld_repaired_lower

/--
info: Trust assumptions used by dispatch_offset_ld_unmodified_cross_rank_negative:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_offset_ld_unmodified_cross_rank_negative

/--
info: Trust assumptions used by dispatch_offset_ld_repaired_atomic_cross_rank:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_offset_ld_repaired_atomic_cross_rank

/--
info: Trust assumptions used by dispatch_put_warp_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_put_warp_lower

/--
info: Trust assumptions used by dispatch_tail_release_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_tail_release_lower

/--
info: Trust assumptions used by dispatch_tail_acquire_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_tail_acquire_lower

/--
info: Trust assumptions used by dispatch_tail_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_tail_syncEdge

/--
info: Trust assumptions used by dispatch_tail_wait_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_tail_wait_syncEdge

/--
info: Trust assumptions used by dispatch_head_wait_ge_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_head_wait_ge_lower

/--
info: Trust assumptions used by dispatch_head_store_unrepaired_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_head_store_unrepaired_lower

/--
info: Trust assumptions used by dispatch_head_store_unrepaired_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_head_store_unrepaired_no_syncEdge

/--
info: Trust assumptions used by dispatch_head_store_repaired_lower:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_head_store_repaired_lower

/--
info: Trust assumptions used by dispatch_head_repaired_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions dispatch_head_repaired_syncEdge

/--
info: Trust assumptions used by twoRankFixture_meets_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankFixture_meets_moeDispatch

/--
info: Trust assumptions used by twoRankPayloads_bf16_exact:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankPayloads_bf16_exact

/--
info: Trust assumptions used by expectedDispatchObs_implies_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions expectedDispatchObs_implies_moeDispatch

/--
info: Trust assumptions used by twoRankDispatch_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_soundLaunch

/--
info: Trust assumptions used by twoRankDispatch_drf:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_drf

/--
info: Trust assumptions used by twoRankDispatch_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_noFault

/--
info: Trust assumptions used by twoRankDispatch_canComplete:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_canComplete

/--
info: Trust assumptions used by twoRankDispatch_completes:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_completes

/--
info: Trust assumptions used by twoRankDispatch_complete_post:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_complete_post

/--
info: Trust assumptions used by twoRankDispatch_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_implementsAll

/--
info: Trust assumptions used by twoRankDispatch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_correct

/--
info: Trust assumptions used by neg_droppedOffsetSync_breaks_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions neg_droppedOffsetSync_breaks_moeDispatch

/--
info: Trust assumptions used by neg_droppedRoomWait_breaks_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions neg_droppedRoomWait_breaks_moeDispatch

/--
info: Trust assumptions used by neg_unrepairedHeadMode_dataRace:
  none
-/
#guard_msgs in #print_trust_assumptions neg_unrepairedHeadMode_dataRace

/--
info: Trust assumptions used by neg_unmodifiedOffsetLd_dataRace:
  none
-/
#guard_msgs in #print_trust_assumptions neg_unmodifiedOffsetLd_dataRace

/--
info: Trust assumptions used by neg_nonSymmetric_fault:
  none
-/
#guard_msgs in #print_trust_assumptions neg_nonSymmetric_fault

-- NotifyRepairContract.lean trust-assumption checks (#2599)

/--
info: Trust assumptions used by repairedBarrierBlocks_lower_eq:
  none
-/
#guard_msgs in #print_trust_assumptions repairedBarrierBlocks_lower_eq

/--
info: Trust assumptions used by repaired_barrier_blocks_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions repaired_barrier_blocks_syncEdge

/--
info: Trust assumptions used by unrepaired_barrier_blocks_no_roundEdge:
  none
-/
#guard_msgs in #print_trust_assumptions unrepaired_barrier_blocks_no_roundEdge

/--
info: Trust assumptions used by unrepaired_vs_repaired_barrier_blocks:
  none
-/
#guard_msgs in #print_trust_assumptions unrepaired_vs_repaired_barrier_blocks

/--
info: Trust assumptions used by repairedK23_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_soundLaunch

/--
info: Trust assumptions used by repairedK23_drf:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_drf

/--
info: Trust assumptions used by repairedK23_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_noFault

/--
info: Trust assumptions used by repairedK23_canCompleteFromEveryPrefix:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_canCompleteFromEveryPrefix

/--
info: Trust assumptions used by repairedK23_completes:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_completes

/--
info: Trust assumptions used by repairedK23_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_implementsAll

/--
info: Trust assumptions used by repairedK23_cross_rank_hb:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_cross_rank_hb

/--
info: Trust assumptions used by repairedK23_correct:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_correct

/--
info: Trust assumptions used by neg_k23_droppedExitAcquire_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k23_droppedExitAcquire_not_drf

/--
info: Trust assumptions used by neg_k23_nonSymmetric_fault:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k23_nonSymmetric_fault

/--
info: Trust assumptions used by repairedK23_premises_satisfiable:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_premises_satisfiable

/--
info: Trust assumptions used by repairedK24_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_soundLaunch

/--
info: Trust assumptions used by repairedK24_drf:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_drf

/--
info: Trust assumptions used by repairedK24PeerProbe_drf:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24PeerProbe_drf

/--
info: Trust assumptions used by k24_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions k24_noFault

/--
info: Trust assumptions used by k24_canCompleteFromEveryPrefix:
  none
-/
#guard_msgs in #print_trust_assumptions k24_canCompleteFromEveryPrefix

/--
info: Trust assumptions used by repairedK24_completes:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_completes

/--
info: Trust assumptions used by repairedK24_frame:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_frame

/--
info: Trust assumptions used by repairedK24_implementsAll_frame:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_implementsAll_frame

/--
info: Trust assumptions used by repairedK24_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_implementsAll

/--
info: Trust assumptions used by repairedK24_cross_rank_hb:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_cross_rank_hb

/--
info: Trust assumptions used by repairedK24_correct:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_correct

/--
info: Trust assumptions used by neg_k24_droppedExitAcquire_no_cross_rank_hb:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k24_droppedExitAcquire_no_cross_rank_hb

/--
info: Trust assumptions used by neg_k24_droppedExitAcquire_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k24_droppedExitAcquire_not_drf

/--
info: Trust assumptions used by repairedK24_premises_satisfiable:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_premises_satisfiable

/--
info: Trust assumptions used by k25SendHeadPass_spec:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHeadPass_spec

/--
info: Trust assumptions used by k25SendHeadPass_postDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHeadPass_postDispatch

/--
info: Trust assumptions used by k25SendHead_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_soundLaunch

/--
info: Trust assumptions used by k25SendHead_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_drf

/--
info: Trust assumptions used by k25SendHead_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_noFault

/--
info: Trust assumptions used by k25SendHead_canCompleteFromEveryPrefix:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_canCompleteFromEveryPrefix

/--
info: Trust assumptions used by k25SendHead_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_completes

/--
info: Trust assumptions used by k25SendHead_frame:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_frame

/--
info: Trust assumptions used by k25SendHead_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_implementsAll

/--
info: Trust assumptions used by k25SendHead_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_correct

/--
info: Trust assumptions used by k25SendHead_premises_satisfiable:
  none
-/
#guard_msgs in #print_trust_assumptions k25SendHead_premises_satisfiable

/--
info: Trust assumptions used by repairedK23_discharges_parametricDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_discharges_parametricDispatch

/--
info: Trust assumptions used by repairedK23_parametricDispatch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_parametricDispatch_correct

/--
info: Trust assumptions used by repairedK24_discharges_parametricCachedDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_discharges_parametricCachedDispatch

/--
info: Trust assumptions used by repairedK24_parametricCachedDispatch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_parametricCachedDispatch_correct

/--
info: Trust assumptions used by k25_then_repairedK24_discharges_parametricCachedDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions k25_then_repairedK24_discharges_parametricCachedDispatch

/--
info: Trust assumptions used by k25_then_repairedK24_parametricCachedDispatch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k25_then_repairedK24_parametricCachedDispatch_correct

/--
info: Trust assumptions used by repairedK23_repairedK24_parametric_premises_satisfiable:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_repairedK24_parametric_premises_satisfiable

/--
info: Trust assumptions used by repairedK23_barrier1_matches_lower:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_barrier1_matches_lower

/--
info: Trust assumptions used by repairedK23_barrier2_matches_lower:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_barrier2_matches_lower

/--
info: Trust assumptions used by repairedK24_barrier_matches_lower:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_barrier_matches_lower

/--
info: Trust assumptions used by DispatchParams.rows_assigns:
  none
-/
#guard_msgs in #print_trust_assumptions DispatchParams.rows_assigns

/--
info: Trust assumptions used by DispatchParams.sum_localExpertWeight_eq_routing_weight:
  none
-/
#guard_msgs in #print_trust_assumptions DispatchParams.sum_localExpertWeight_eq_routing_weight

/--
info: Trust assumptions used by afterNotifyDispatch_satisfiable:
  none
-/
#guard_msgs in #print_trust_assumptions afterNotifyDispatch_satisfiable

/--
info: Trust assumptions used by parametricDispatch_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_soundLaunch

/--
info: Trust assumptions used by parametricDispatch_drf:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_drf

/--
info: Trust assumptions used by parametricDispatch_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_noFault

/--
info: Trust assumptions used by parametricDispatch_canComplete:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_canComplete

/--
info: Trust assumptions used by parametricDispatch_completes:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_completes

/--
info: Trust assumptions used by parametricDispatch_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_implementsAll

/--
info: Trust assumptions used by parametricDispatch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions parametricDispatch_correct

/--
info: Trust assumptions used by neg_k25_droppedOffsetSync_breaks_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k25_droppedOffsetSync_breaks_moeDispatch

/--
info: Trust assumptions used by neg_k25_droppedRoomWait_breaks_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k25_droppedRoomWait_breaks_moeDispatch

/--
info: Trust assumptions used by neg_k25_unrepairedHeadMode_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k25_unrepairedHeadMode_not_drf

/--
info: Trust assumptions used by neg_k25_unmodifiedOffsetLd_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k25_unmodifiedOffsetLd_not_drf

/--
info: Trust assumptions used by neg_k25_nonSymmetric_fault:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k25_nonSymmetric_fault

/--
info: Trust assumptions used by twoRankFixtureParams_routing_dest:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankFixtureParams_routing_dest

/--
info: Trust assumptions used by twoRankFixtureParams_rows:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankFixtureParams_rows

/--
info: Trust assumptions used by twoRankFixtureParams_tokens:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankFixtureParams_tokens

/--
info: Trust assumptions used by afterNotifyCachedDispatch_satisfiable:
  none
-/
#guard_msgs in #print_trust_assumptions afterNotifyCachedDispatch_satisfiable

/--
info: Trust assumptions used by k25_post_rezero_satisfies_afterNotifyCached:
  none
-/
#guard_msgs in #print_trust_assumptions k25_post_rezero_satisfies_afterNotifyCached

/--
info: Trust assumptions used by parametricCachedDispatch_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_soundLaunch

/--
info: Trust assumptions used by parametricCachedDispatch_drf:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_drf

/--
info: Trust assumptions used by parametricCachedDispatch_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_noFault

/--
info: Trust assumptions used by parametricCachedDispatch_canComplete:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_canComplete

/--
info: Trust assumptions used by parametricCachedDispatch_completes:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_completes

/--
info: Trust assumptions used by parametricCachedDispatch_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_implementsAll

/--
info: Trust assumptions used by parametricCachedDispatch_correct:
  none
-/
#guard_msgs in #print_trust_assumptions parametricCachedDispatch_correct

/--
info: Trust assumptions used by neg_k26_droppedOffsetSync_breaks_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k26_droppedOffsetSync_breaks_moeDispatch

/--
info: Trust assumptions used by neg_k26_droppedRoomWait_breaks_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k26_droppedRoomWait_breaks_moeDispatch

/--
info: Trust assumptions used by neg_k26_unrepairedHeadMode_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k26_unrepairedHeadMode_not_drf

/--
info: Trust assumptions used by neg_k26_unmodifiedOffsetLd_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k26_unmodifiedOffsetLd_not_drf

/--
info: Trust assumptions used by neg_k26_nonSymmetric_fault:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k26_nonSymmetric_fault

/--
info: Trust assumptions used by neg_k26_missingTailLeader_not_completes:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k26_missingTailLeader_not_completes

/-! ## Sign-package witnesses (`#2600`)

Closed instances of the bundled K23 and K24 theorems for `FrozenWitnesses.tsv`: two ranks,
two tokens and the four-expert `sampleRouting`. -/

/-- Closed witness for `repairedK23_correct` from the zeroed state `mkNotifyState 2`: the run is
race-free, some run completes, and every complete run ends in `AfterNotifyDispatchState`. -/
theorem repairedK23_correct_witness :
    DRF (repairedK23Launch 2 2 sampleRouting repairedNotifyVariant) (mkNotifyState 2) ∧
    Completes (repairedK23Launch 2 2 sampleRouting repairedNotifyVariant) (mkNotifyState 2) ∧
    ImplementsAll (repairedK23Launch 2 2 sampleRouting repairedNotifyVariant) (mkNotifyState 2)
      (fun f => AfterNotifyDispatchState 2 2 sampleRouting f.mem) :=
  let h := repairedK23_correct 2 2 sampleRouting (mkNotifyState 2) rfl
  ⟨h.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩

/-- Closed witness for `repairedK24_correct` from `mkDirtyCachedDispatchState sampleRouting`,
whose channel control words are dirty (`42`) and whose cached metadata is given. -/
theorem repairedK24_correct_witness :
    DRF (repairedK24Launch 2 repairedNotifyVariant) (mkDirtyCachedDispatchState sampleRouting) ∧
    Completes (repairedK24Launch 2 repairedNotifyVariant) (mkDirtyCachedDispatchState sampleRouting) ∧
    ImplementsAll (repairedK24Launch 2 repairedNotifyVariant)
      (mkDirtyCachedDispatchState sampleRouting)
      (fun f => AfterNotifyCachedDispatchState 2 2 1 sampleRouting
        (fun _ _ _ _ _ => 0) (fun _ _ _ _ _ => 1) f.mem ∧
        AfterNotifyCachedDispatchFrame 2 (mkDirtyCachedDispatchState sampleRouting) f.mem) :=
  let h := repairedK24_correct 2 2 1 sampleRouting (fun _ _ _ _ _ => 0) (fun _ _ _ _ _ => 1)
    (mkDirtyCachedDispatchState sampleRouting) rfl
    (mkDirtyCachedDispatchState_metadata sampleRouting)
  ⟨h.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩

#axiomsClean repairedK23_correct_witness
#axiomsClean repairedK24_correct_witness

/--
info: Trust assumptions used by repairedK23_correct_witness:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK23_correct_witness

/--
info: Trust assumptions used by repairedK24_correct_witness:
  none
-/
#guard_msgs in #print_trust_assumptions repairedK24_correct_witness

end VeriTile.Bench.TileScaleDeepEPV1.Client
