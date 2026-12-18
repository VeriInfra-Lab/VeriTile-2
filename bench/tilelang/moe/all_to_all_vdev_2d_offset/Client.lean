import bench.tilelang.moe.all_to_all_vdev_2d_offset.Kernels
import bench.tilelang.moe.all_to_all_vdev_2d_offset.Contract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.19 (#284): Public Client — Interpreter Guards, Exhaustive S4 Exploration & Axiom Audit

Zero `open private`. Verifies:
1. `VeriTile.Interp.Run.runGrid` execution of all four reflected TileScale phases on the
   asymmetric two-rank BF16 fixture.
2. Exhaustive `VeriTile.Dist.Explore.explore` execution of the two-rank S4 launch
   (`defaultVariant`) and all four negative controls (`noMetaWaitVariant`,
   `noCompWaitVariant`, `deadlockMetaVariant`, `nonSymmetricVariant`).
3. `#axiomsClean` and `#print_trust_assumptions` (`none`) on every public theorem of
   `Kernels.lean` and `Contract.lean`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffset.Client

open VeriTile.Bench.TileScale.AllToAllVdev2DOffset
open VeriTile.Dist.Explore

/-! ## 1. `VeriTile.Interp.Run.runGrid` Two-Rank Execution Guards -/

#guard readNatSlice runTwoRankInterp "in_offsets" 0 4 == some [0, 1, 3, 3]
#guard readNatSlice runTwoRankInterp "in_offsets" 4 4 == some [0, 2, 2, 3]
#guard readNatSlice runTwoRankInterp "out_splits" 0 4 == some [1, 2, 2, 0]
#guard readNatSlice runTwoRankInterp "out_splits" 4 4 == some [0, 1, 1, 1]
#guard readNatSlice runTwoRankInterp "local_split_offset" 0 4 == some [0, 1, 3, 5]
#guard readNatSlice runTwoRankInterp "local_split_offset" 4 4 == some [0, 0, 1, 2]
#guard readNatSlice runTwoRankInterp "source_offset" 0 4 == some [0, 1, 3, 5]
#guard readNatSlice runTwoRankInterp "source_offset" 4 4 == some [0, 0, 1, 2]
#guard readBF16RatSlice runTwoRankInterp "recv_data" 0 10 ==
  some ([11, 12, 51, 52, 53, 54, 21, 22, 23, 24].map fun (n : Nat) => some (n : ℚ))
#guard readBF16RatSlice runTwoRankInterp "recv_data" 12 6 ==
  some ([61, 62, 31, 32, 71, 72].map fun (n : Nat) => some (n : ℚ))

/-! ## 2. `VeriTile.Dist.Explore` Exhaustive Two-Rank S4 Execution Guards -/

-- Normal protocol: exhaustive (`!truncated`), zero deadlocks, multiple interleavings,
-- unique final state equal to `expectedObservation`.
#guard
  let r := twoRankReport defaultVariant Bool.true
  !r.truncated && r.deadlocks.isEmpty && r.schedules > 1 && r.finals == [expectedObservation]

-- Seeded sampling matches the unique final observation.
#guard
  sampledFinals (twoRankExplorable defaultVariant) initialDistState fixtureObs exploreFuel 7 16 ==
    [expectedObservation]

-- Negative control 1 (`noMetaWaitVariant`): omitting Phase 2's cross-rank metadata acquire
-- wait produces multiple final states including the corrupted observation missing rank 1's rows.
#guard
  let r := twoRankReport noMetaWaitVariant Bool.true
  !r.truncated && r.finals.length > 1 &&
    r.finals.contains expectedObservation &&
    r.finals.contains corruptNoMetaExpected

-- Negative control 2 (`noCompWaitVariant`): omitting Phase 4's completion acquire wait
-- allows premature `send_data` reuse (`999`), producing corrupted `r0_recv_2 = 999`.
#guard
  let r := twoRankReport noCompWaitVariant Bool.true
  !r.truncated && r.finals.length > 1 &&
    r.finals.contains expectedObservation &&
    r.finals.contains corruptNoCompExpected

-- Negative control 3 (`deadlockMetaVariant`): waiting for an unreachable flag threshold (`99`)
-- yields zero complete schedules and nonempty deadlocks.
#guard
  let r := twoRankReport deadlockMetaVariant Bool.true
  !r.truncated && r.finals.isEmpty && r.schedules == 0 && !r.deadlocks.isEmpty

-- Negative control 4 (`nonSymmetricVariant`): disabling symmetric peer heap reachability
-- faults on remote metadata stores (`finals = []`, nonempty deadlocks).
#guard
  let r := twoRankReport nonSymmetricVariant Bool.true
  !r.truncated && r.finals.isEmpty && r.schedules == 0 && !r.deadlocks.isEmpty

/-! ## 3. Complete `#axiomsClean` and `#print_trust_assumptions` Audit (`Kernels.lean`) -/

#axiomsClean lower_get_rank
/--
info: Trust assumptions used by lower_get_rank:
  none
-/
#guard_msgs in #print_trust_assumptions lower_get_rank

#axiomsClean lower_get_num_ranks
/--
info: Trust assumptions used by lower_get_num_ranks:
  none
-/
#guard_msgs in #print_trust_assumptions lower_get_num_ranks

#axiomsClean lower_meta_plain_store
/--
info: Trust assumptions used by lower_meta_plain_store:
  none
-/
#guard_msgs in #print_trust_assumptions lower_meta_plain_store

#axiomsClean lower_sys_release_store
/--
info: Trust assumptions used by lower_sys_release_store:
  none
-/
#guard_msgs in #print_trust_assumptions lower_sys_release_store

#axiomsClean lower_sys_acquire_wait
/--
info: Trust assumptions used by lower_sys_acquire_wait:
  none
-/
#guard_msgs in #print_trust_assumptions lower_sys_acquire_wait

#axiomsClean lower_grid_atom_add_release
/--
info: Trust assumptions used by lower_grid_atom_add_release:
  none
-/
#guard_msgs in #print_trust_assumptions lower_grid_atom_add_release

#axiomsClean lower_grid_acquire_wait
/--
info: Trust assumptions used by lower_grid_acquire_wait:
  none
-/
#guard_msgs in #print_trust_assumptions lower_grid_acquire_wait

#axiomsClean lower_get_block
/--
info: Trust assumptions used by lower_get_block:
  none
-/
#guard_msgs in #print_trust_assumptions lower_get_block

#axiomsClean sys_release_acquire_crossRank_syncEdge
/--
info: Trust assumptions used by sys_release_acquire_crossRank_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions sys_release_acquire_crossRank_syncEdge

#axiomsClean gpu_grid_barrier_sameRank_syncEdge
/--
info: Trust assumptions used by gpu_grid_barrier_sameRank_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions gpu_grid_barrier_sameRank_syncEdge

#axiomsClean gpu_scope_crossRank_no_syncEdge
/--
info: Trust assumptions used by gpu_scope_crossRank_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions gpu_scope_crossRank_no_syncEdge

#axiomsClean volatile_wait_no_syncEdge
/--
info: Trust assumptions used by volatile_wait_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions volatile_wait_no_syncEdge

#axiomsClean weak_store_no_syncEdge
/--
info: Trust assumptions used by weak_store_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions weak_store_no_syncEdge

#axiomsClean get_block_plain_no_syncEdge
/--
info: Trust assumptions used by get_block_plain_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions get_block_plain_no_syncEdge

#axiomsClean barrier_blocks_avoided
/--
info: Trust assumptions used by barrier_blocks_avoided:
  none
-/
#guard_msgs in #print_trust_assumptions barrier_blocks_avoided

#axiomsClean ref_inOffsets_eq
/--
info: Trust assumptions used by ref_inOffsets_eq:
  none
-/
#guard_msgs in #print_trust_assumptions ref_inOffsets_eq

#axiomsClean ref_outSplits_eq
/--
info: Trust assumptions used by ref_outSplits_eq:
  none
-/
#guard_msgs in #print_trust_assumptions ref_outSplits_eq

#axiomsClean ref_sourceOffsetsPreWb_eq
/--
info: Trust assumptions used by ref_sourceOffsetsPreWb_eq:
  none
-/
#guard_msgs in #print_trust_assumptions ref_sourceOffsetsPreWb_eq

#axiomsClean ref_localOffsets_eq
/--
info: Trust assumptions used by ref_localOffsets_eq:
  none
-/
#guard_msgs in #print_trust_assumptions ref_localOffsets_eq

#axiomsClean ref_localOffsets_align4_eq
/--
info: Trust assumptions used by ref_localOffsets_align4_eq:
  none
-/
#guard_msgs in #print_trust_assumptions ref_localOffsets_align4_eq

#axiomsClean ref_empty_row_align4
/--
info: Trust assumptions used by ref_empty_row_align4:
  none
-/
#guard_msgs in #print_trust_assumptions ref_empty_row_align4

#axiomsClean fixture_send_bf16_exact
/--
info: Trust assumptions used by fixture_send_bf16_exact:
  none
-/
#guard_msgs in #print_trust_assumptions fixture_send_bf16_exact

#axiomsClean fixture_recv_bf16_exact
/--
info: Trust assumptions used by fixture_recv_bf16_exact:
  none
-/
#guard_msgs in #print_trust_assumptions fixture_recv_bf16_exact

#axiomsClean phase1_toReal_mirror
/--
info: Trust assumptions used by phase1_toReal_mirror:
  none
-/
#guard_msgs in #print_trust_assumptions phase1_toReal_mirror

#axiomsClean phase2_toReal_mirror
/--
info: Trust assumptions used by phase2_toReal_mirror:
  none
-/
#guard_msgs in #print_trust_assumptions phase2_toReal_mirror

#axiomsClean phase3_toReal_mirror
/--
info: Trust assumptions used by phase3_toReal_mirror:
  none
-/
#guard_msgs in #print_trust_assumptions phase3_toReal_mirror

#axiomsClean phase4_toReal_mirror
/--
info: Trust assumptions used by phase4_toReal_mirror:
  none
-/
#guard_msgs in #print_trust_assumptions phase4_toReal_mirror

#axiomsClean ref_recvData_eq
/--
info: Trust assumptions used by ref_recvData_eq:
  none
-/
#guard_msgs in #print_trust_assumptions ref_recvData_eq

/-! ## 4. Complete `#axiomsClean` and `#print_trust_assumptions` Audit (`Contract.lean`) -/

#axiomsClean twoRank_reduceSound
/--
info: Trust assumptions used by twoRank_reduceSound:
  none
-/
#guard_msgs in #print_trust_assumptions twoRank_reduceSound

#axiomsClean twoRank_explore_complete
/--
info: Trust assumptions used by twoRank_explore_complete:
  none
-/
#guard_msgs in #print_trust_assumptions twoRank_explore_complete

#axiomsClean twoRank_all_runs_exact
/--
info: Trust assumptions used by twoRank_all_runs_exact:
  none
-/
#guard_msgs in #print_trust_assumptions twoRank_all_runs_exact

#axiomsClean replayAgents_sound
/--
info: Trust assumptions used by replayAgents_sound:
  none
-/
#guard_msgs in #print_trust_assumptions replayAgents_sound

#axiomsClean within_run
/--
info: Trust assumptions used by within_run:
  none
-/
#guard_msgs in #print_trust_assumptions within_run

#axiomsClean replayObserve_sound
/--
info: Trust assumptions used by replayObserve_sound:
  none
-/
#guard_msgs in #print_trust_assumptions replayObserve_sound

#axiomsClean twoRank_complete_witness
/--
info: Trust assumptions used by twoRank_complete_witness:
  none
-/
#guard_msgs in #print_trust_assumptions twoRank_complete_witness

#axiomsClean negative_noMetaWait_corrupt_witness
/--
info: Trust assumptions used by negative_noMetaWait_corrupt_witness:
  none
-/
#guard_msgs in #print_trust_assumptions negative_noMetaWait_corrupt_witness

#axiomsClean negative_noCompWait_corrupt_witness
/--
info: Trust assumptions used by negative_noCompWait_corrupt_witness:
  none
-/
#guard_msgs in #print_trust_assumptions negative_noCompWait_corrupt_witness

#axiomsClean negative_nonSymmetric_fault
/--
info: Trust assumptions used by negative_nonSymmetric_fault:
  none
-/
#guard_msgs in #print_trust_assumptions negative_nonSymmetric_fault

end VeriTile.Bench.TileScale.AllToAllVdev2DOffset.Client
