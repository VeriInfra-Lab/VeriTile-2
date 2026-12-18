import bench.tilelang.deepep_v1.Kernels
import bench.tilelang.deepep_v1.DispatchContract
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
3. The kernel-checked completing witness (`twoRankDispatch_completes_witness`) and
   conditional exhaustive lifting theorems (`twoRankDispatch_all_complete_runs_in_report`,
   `twoRankDispatch_all_complete_runs_moeDispatch`) from `DispatchContract.lean`;
4. Concrete `#guard` compiled evaluations of `VeriTile.Dist.Explore.explore` on the
   repaired two-rank dispatch launch and three protocol-level negative controls:
   (i) `droppedOffsetSyncVariant` (stale `0` offset read corrupts `recv_x`),
   (ii) `droppedRoomWaitVariant` (missing `T.wait_ge` causes ring-slot overwrite `13 ≠ 11`),
   (iii) `nonSymmetricVariant` (non-symmetric heap faults / deadlocks);
5. `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`) on every public
   theorem. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.Client

open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Bench.TileScaleDeepEPV1
open VeriTile.Bench.TileScaleDeepEPV1.DispatchContract

/-! ## 1. Exhaustive Explorer `#guard` Checks (Positive & 3 Negative Controls) -/

-- Positive: repaired G2(a) + `scope="sys"` two-rank dispatch completes across every
-- explored reduced interleaving with 0 deadlocks, `truncated = false`, multiple distinct
-- schedules, and unique final observation `expectedDispatchObs` matching `MoEDispatch`.
#guard
  let r := twoRankDispatchReport repairedVariant Bool.true
  !r.truncated && r.deadlocks.isEmpty && r.finals == [expectedDispatchObs] && r.schedules > 1

-- Negative control (i): dropping cross-rank offset wait (`offsetWait = false`, unmodified
-- `scope="gpu"` offset load) lets receiver 0 read stale offset `0` before sender 1 publishes,
-- clobbering `r0_row0` and leaving `r0_row2` at sentinel `99` (`≠ expectedDispatchObs`).
#guard
  let r := twoRankDispatchReport droppedOffsetSyncVariant Bool.true
  !r.truncated && r.finals.length > 1 &&
    r.finals.any (fun o => o.contains ("r0_row2", some recvSentinel))

-- Negative control (ii): dropping `T.wait_ge` room wait (`roomWait = false`, unrepaired
-- `sem="relaxed"` head store) lets sender 0 overwrite `slot[0,1]` with `13` before receiver 1
-- drains round 0 (`11`), producing corrupted `r1_row0 = 13 ≠ 11`.
#guard
  let r := twoRankDispatchReport droppedRoomWaitVariant Bool.true
  !r.truncated && r.finals.length > 1 &&
    r.finals.any (fun o => o.contains ("r1_row0", some 13))

-- Negative control (iii): non-symmetric heap (`symmetric = false`) blocks cross-rank
-- stores with an accessibility fault (0 complete schedules, non-empty deadlocks).
#guard
  let r := twoRankDispatchReport nonSymmetricVariant Bool.true
  !r.truncated && r.finals.isEmpty && r.schedules == 0 && !r.deadlocks.isEmpty

/-! ## 2. Public Re-Checks & Axiom / Trust-Assumption Audits -/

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
#axiomsClean twoRankDispatchReduceSound
#axiomsClean expectedDispatchObs_implies_moeDispatch
#axiomsClean twoRankDispatch_completes_witness
#axiomsClean twoRankDispatch_all_complete_runs_in_report
#axiomsClean twoRankDispatch_all_complete_runs_moeDispatch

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
info: Trust assumptions used by twoRankDispatchReduceSound:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatchReduceSound

/--
info: Trust assumptions used by expectedDispatchObs_implies_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions expectedDispatchObs_implies_moeDispatch

/--
info: Trust assumptions used by twoRankDispatch_completes_witness:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_completes_witness

/--
info: Trust assumptions used by twoRankDispatch_all_complete_runs_in_report:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_all_complete_runs_in_report

/--
info: Trust assumptions used by twoRankDispatch_all_complete_runs_moeDispatch:
  none
-/
#guard_msgs in #print_trust_assumptions twoRankDispatch_all_complete_runs_moeDispatch

end VeriTile.Bench.TileScaleDeepEPV1.Client
