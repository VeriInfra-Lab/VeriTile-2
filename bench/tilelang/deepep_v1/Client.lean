import bench.tilelang.deepep_v1.Kernels
import bench.tilelang.deepep_v1.DispatchContract
import bench.tilelang.deepep_v1.ParametricRing
import bench.tilelang.deepep_v1.ParametricDispatchContract
import bench.tilelang.deepep_v1.CachedDispatchContract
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

end VeriTile.Bench.TileScaleDeepEPV1.Client
