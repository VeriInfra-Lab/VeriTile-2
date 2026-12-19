import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Negative

/-!
# K-M.20 (#285): Zero-Binder Concrete Witness Suite for TileScale `all_to_all_vdev_2d_offset`

Instantiates both the universal S4+S7 correctness theorems (`ts_correct`, `ts_step_bound`) and
both offset-read-before-wait negative controls (`skipGridWait0`, `skipMetaWait`) on the concrete
2-rank × 2-expert asymmetric fixture (`fixtureParams`, `fixtureInit`) with the physical
`DistState.putCell` `CellWrites` instance (`distCellWrites`), plus a 3-rank multi-rank witness.
Every theorem below has zero free parameters and pins `#axiomsClean` and `#print_trust_assumptions`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof.Check

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof

/-- Canonical physical `CellWrites` backed by `DistState.putCell`. -/
def distCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

/-- Concrete 3-rank, 2-expert parameters (`W = 3, E = 2, nsplits = 6, rankInRow = true`)
demonstrating multi-rank instantiation beyond `W = 2`. -/
def threeRankParams : Params 3 where
  E := 2
  rankInRow := Bool.true
  inSplits s j := 1 + (s + j) % 2
  inOff _ j := 2 * j

def threeRankInit : DistState where
  numRanks := 3
  cell q := match q.space with
    | .global r =>
      if q.region = "in_splits" then .of .nat (threeRankParams.inSplits r q.offset)
      else if q.region = "in_offset" then .of .nat (threeRankParams.inOff r q.offset)
      else if q.region = "send_data" then .of .nat (100 * r + q.offset + 1)
      else .of .nat 0
    | _ => .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 2 }

theorem threeRank_tsPre : TSPre threeRankParams threeRankInit := by
  refine ⟨fun s j _ => ⟨?_, ?_⟩, ⟨fun d s => ⟨?_, ?_⟩, fun r => ⟨?_, ?_⟩⟩⟩
  all_goals simp [ReadsNat, threeRankInit, inSplitsCell, inOffCell, metaFlagCell, compFlagCell,
    gridBarCell]

/-- Zero-binder positive witness on the 2-rank asymmetric fixture: full S4+S7 correctness,
exact readback of delivered rows (`recv_data[0, 0] = 10`, `recv_data[0, 1] = 11`,
`recv_data[0, 2] = 20`, `recv_data[1, 0] = 12`, `recv_data[1, 1] = 21`), and closed-form step bound. -/
theorem twoRank_positive_witness :
    let l := tsLaunch fixtureParams distCellWrites
    Safe l fixtureInit ∧
    Completes l fixtureInit ∧
    CanCompleteFromEveryPrefix l fixtureInit ∧
    ImplementsAll l fixtureInit (TSPost fixtureParams fixtureInit) ∧
    (∃ sched final, Run l (l.initial fixtureInit) sched final ∧ Complete final ∧
      sched.length ≤ tsStepBound fixtureParams ∧
      final.mem.cell (recvCell 0 0) = .of .nat 10 ∧
      final.mem.cell (recvCell 0 1) = .of .nat 11 ∧
      final.mem.cell (recvCell 0 2) = .of .nat 20 ∧
      final.mem.cell (recvCell 1 0) = .of .nat 12 ∧
      final.mem.cell (recvCell 1 1) = .of .nat 21) := by
  obtain ⟨himpl, hcomp, hcan, _⟩ := ts_correct fixtureParams distCellWrites fixture_tsPre
  have ⟨sched, final, run, hc, _⟩ := hcomp
  have hpost := himpl.2 sched final run hc
  have hlen := ts_step_bound fixture_tsPre run
  refine ⟨himpl.1, hcomp, hcan, himpl, sched, final, run, hc, hlen, ?_, ?_, ?_, ?_, ?_⟩
  · exact hpost.1 0 0 (by decide) 0 (by decide)
  · exact hpost.1 0 1 (by decide) 0 (by decide)
  · exact hpost.1 0 2 (by decide) 0 (by decide)
  · exact hpost.1 1 1 (by decide) 0 (by decide)
  · exact hpost.1 1 2 (by decide) 0 (by decide)

/-- Zero-binder 3-rank positive witness (`W = 3, E = 2, rankInRow = true`) with exact readback. -/
theorem threeRank_positive_witness :
    let l := tsLaunch threeRankParams distCellWrites
    Safe l threeRankInit ∧
    Completes l threeRankInit ∧
    ImplementsAll l threeRankInit (TSPost threeRankParams threeRankInit) ∧
    (∃ sched final, Run l (l.initial threeRankInit) sched final ∧ Complete final ∧
      final.mem.cell (recvCell 2 0) = .of .nat 9) := by
  obtain ⟨himpl, hcomp, _, _⟩ := ts_correct threeRankParams distCellWrites threeRank_tsPre
  have ⟨sched, final, run, hc, _⟩ := hcomp
  have hpost := himpl.2 sched final run hc
  refine ⟨himpl.1, hcomp, himpl, sched, final, run, hc, ?_⟩
  have hEq := hpost.1 2 0 (by decide) 0 (by decide)
  exact hEq

/-- Zero-binder negative witness 1 (`skipGridWait0Cfg`): CTA 1 reads `local_split_offset` before
`grid_barrier[0]` wait → exhibits concrete `DataRace` (`¬ DRF`, `¬ Safe`) AND a complete run
producing stale wrong output (`¬ ImplementsAll`). -/
theorem skipGridWait0_negative_witness :
    let l := tsLaunchCfg fixtureParams skipGridWait0Cfg distCellWrites
    ¬ DRF l fixtureInit ∧
    ¬ Safe l fixtureInit ∧
    ¬ ImplementsAll l fixtureInit (TSPost fixtureParams fixtureInit) :=
  ⟨skipGridWait0_not_drf distCellWrites,
   skipGridWait0_not_safe distCellWrites,
   skipGridWait0_not_implementsAll distCellWrites⟩

/-- Zero-binder negative witness 2 (`skipMetaWaitCfg`): CTA 0 reads `out_splits` before
`meta_flags` wait → exhibits concrete cross-rank `DataRace` (`¬ DRF`, `¬ Safe`) AND a complete
run missing rank 1's token (`¬ ImplementsAll`). -/
theorem skipMetaWait_negative_witness :
    let l := tsLaunchCfg fixtureParams skipMetaWaitCfg distCellWrites
    ¬ DRF l fixtureInit ∧
    ¬ Safe l fixtureInit ∧
    ¬ ImplementsAll l fixtureInit (TSPost fixtureParams fixtureInit) :=
  ⟨skipMetaWait_not_drf distCellWrites,
   skipMetaWait_not_safe distCellWrites,
   skipMetaWait_not_implementsAll distCellWrites⟩

#axiomsClean twoRank_positive_witness
/--
info: Trust assumptions used by twoRank_positive_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions twoRank_positive_witness

#axiomsClean threeRank_positive_witness
/--
info: Trust assumptions used by threeRank_positive_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions threeRank_positive_witness

#axiomsClean skipGridWait0_negative_witness
/--
info: Trust assumptions used by skipGridWait0_negative_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait0_negative_witness

#axiomsClean skipMetaWait_negative_witness
/--
info: Trust assumptions used by skipMetaWait_negative_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_negative_witness

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof.Check
