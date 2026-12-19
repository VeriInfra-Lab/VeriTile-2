import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Negative

/-!
# K-M.21 (#286): Zero-Binder Concrete Witness Suite for TileScale `all_to_all_vdev_2d_offset_inter_node`

Instantiates:
1. **Positive witness (`hasInputOff = false`):** `tsLaunch Bool.false fixtureParams distCellWrites`
   on `fixtureInitZeroInOff` (initial `in_offsets` zeroed, proving Phase 1 computes `in_offsets`
   before inter-node dispatch), with exact S4+S7 correctness, step bound, `in_offsets` readback
   (`inOffCell 0 3 = 2`), and cross-node `output` readbacks (`0 → 3`: `14`, `15`; `2 → 0`: `30`;
   `2 → 1`: `32`).
2. **Positive witness (`hasInputOff = true`):** `tsLaunch Bool.true fixtureParams distCellWrites`
   on `fixtureInit` (caller-supplied `in_offsets`), with exact S4+S7 correctness, step bound, and
   cross-node `output` readbacks.
3. **All four negative control witnesses** backed by `distCellWrites` (`DistState.putCell`):
   - `skipMetaWait_negative_witness` (missing inter-node metadata wait),
   - `skipFwdWait_negative_witness` (missing Hop-2 forward wait),
   - `skipGridWait1_negative_witness` (missing intra-rank GR2 barrier),
   - `gpuScope_negative_witness` (weakened `.sys → .gpu` scope — **W6 model counterexample**, not a
     hardware observation).

Every theorem below has zero free parameters, zero `open private`, zero `native_decide`, and pins
`#axiomsClean` and `#print_trust_assumptions: none`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode.Check

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode

/-- Canonical physical `CellWrites` backed by `DistState.putCell`. -/
def distCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

/-- Zero-binder positive witness for `hasInputOff = false` on `fixtureInitZeroInOff`:
Phase 1 computes `in_offsets` from zero (`inOffCell 0 3 = 2`), all cross-node tokens are delivered
(`0 → 3` via relay 2 gives `output[3, 0] = 14, output[3, 1] = 15`; `2 → 0` gives `output[0, 2] = 30`;
`2 → 1` gives `output[1, 2] = 32`), and `sched.length ≤ tsStepBound false fixtureParams`. -/
theorem interNode_hasInputOff_false_witness :
    let l := tsLaunch Bool.false fixtureParams distCellWrites
    Safe l fixtureInitZeroInOff ∧
    Completes l fixtureInitZeroInOff ∧
    CanCompleteFromEveryPrefix l fixtureInitZeroInOff ∧
    ImplementsAll l fixtureInitZeroInOff (TSPost Bool.false fixtureParams fixtureInitZeroInOff) ∧
    (∃ sched final, Run l (l.initial fixtureInitZeroInOff) sched final ∧ Complete final ∧
      sched.length ≤ tsStepBound Bool.false fixtureParams ∧
      final.mem.cell (inOffCell 0 3) = .of .nat 2 ∧
      final.mem.cell (outputCell 3 0) = .of .nat 14 ∧
      final.mem.cell (outputCell 3 1) = .of .nat 15 ∧
      final.mem.cell (outputCell 0 2) = .of .nat 30 ∧
      final.mem.cell (outputCell 1 2) = .of .nat 32) := by
  obtain ⟨himpl, hcomp, hcan, _⟩ := ts_correct Bool.false fixtureParams distCellWrites
    fixtureParams_fitsRelay fixtureParams_H_pos fixtureInitZeroInOff_tsPre_false
  have ⟨sched, final, run, hc, _⟩ := hcomp
  have hpost := himpl.2 sched final run hc
  have hlen := ts_step_bound fixtureParams_fitsRelay fixtureParams_H_pos
    fixtureInitZeroInOff_tsPre_false run
  refine ⟨himpl.1, hcomp, hcan, himpl, sched, final, run, hc, hlen, ?_, ?_, ?_, ?_, ?_⟩
  · exact (hpost.2.1 0 3).2
  · exact hpost.2.2.2.1 0 3 0 (by decide)
  · exact hpost.2.2.2.1 0 3 1 (by decide)
  · exact hpost.2.2.2.1 2 0 0 (by decide)
  · exact hpost.2.2.2.1 2 1 0 (by decide)

/-- Zero-binder positive witness for `hasInputOff = true` on `fixtureInit` (caller-supplied
`in_offsets`): full S4+S7 correctness, closed-form step bound, and exact cross-node readbacks. -/
theorem interNode_hasInputOff_true_witness :
    let l := tsLaunch Bool.true fixtureParams distCellWrites
    Safe l fixtureInit ∧
    Completes l fixtureInit ∧
    CanCompleteFromEveryPrefix l fixtureInit ∧
    ImplementsAll l fixtureInit (TSPost Bool.true fixtureParams fixtureInit) ∧
    (∃ sched final, Run l (l.initial fixtureInit) sched final ∧ Complete final ∧
      sched.length ≤ tsStepBound Bool.true fixtureParams ∧
      final.mem.cell (outputCell 3 0) = .of .nat 14 ∧
      final.mem.cell (outputCell 3 1) = .of .nat 15 ∧
      final.mem.cell (outputCell 0 2) = .of .nat 30 ∧
      final.mem.cell (outputCell 1 2) = .of .nat 32 ∧
      final.mem.cell (outputCell 0 1) = .of .nat 11) := by
  obtain ⟨himpl, hcomp, hcan, _⟩ := ts_correct Bool.true fixtureParams distCellWrites
    fixtureParams_fitsRelay fixtureParams_H_pos (fixtureInit_tsPre Bool.true)
  have ⟨sched, final, run, hc, _⟩ := hcomp
  have hpost := himpl.2 sched final run hc
  have hlen := ts_step_bound fixtureParams_fitsRelay fixtureParams_H_pos
    (fixtureInit_tsPre Bool.true) run
  refine ⟨himpl.1, hcomp, hcan, himpl, sched, final, run, hc, hlen, ?_, ?_, ?_, ?_, ?_⟩
  · exact hpost.2.2.2.1 0 3 0 (by decide)
  · exact hpost.2.2.2.1 0 3 1 (by decide)
  · exact hpost.2.2.2.1 2 0 0 (by decide)
  · exact hpost.2.2.2.1 2 1 0 (by decide)
  · exact hpost.2.2.2.1 0 0 1 (by decide)

/-- Zero-binder positive witness on the negatives' start state (`negParams`, `negInit`):
proves the unmodified TileScale kernel (`tsLaunch Bool.true negParams distCellWrites`) satisfies
`DRF`, `Safe`, `Completes`, `ImplementsAll`, and exact positive readbacks
(`out_splits[0,2] = 1`, `output[0,1] = 30`, `output[3,0] = 14`, `output[0,0] = 20`) on the exact
same initial state `negInit` where all four negative controls below fail. -/
theorem interNode_negInit_positive_witness :
    let l := tsLaunch Bool.true negParams distCellWrites
    DRF l negInit ∧
    Safe l negInit ∧
    Completes l negInit ∧
    ImplementsAll l negInit (TSPost Bool.true negParams negInit) ∧
    (∃ sched final,
      Run l (l.initial negInit) sched final ∧
      Complete final ∧
      final.mem.cell (outSplitsCell 0 2) = .of .nat 1 ∧
      final.mem.cell (outputCell 0 1) = .of .nat 30 ∧
      final.mem.cell (outputCell 3 0) = .of .nat 14 ∧
      final.mem.cell (outputCell 0 0) = .of .nat 20) := by
  have hpre := negInit_tsPre Bool.true
  have hdrf := ts_drf Bool.true negParams distCellWrites negParams_fitsRelay negParams_H_pos hpre
  obtain ⟨himpl, hcomp, _, _⟩ := ts_correct Bool.true negParams distCellWrites
    negParams_fitsRelay negParams_H_pos hpre
  have ⟨sched, final, hrun, hc, _⟩ := hcomp
  have hpost := himpl.2 sched final hrun hc
  refine ⟨hdrf, himpl.1, hcomp, himpl, sched, final, hrun, hc, ?_, ?_, ?_, ?_⟩
  · exact (hpost.1.1 0 2).2
  · exact hpost.2.2.2.1 2 0 0 (by decide)
  · exact hpost.2.2.2.1 0 3 0 (by decide)
  · exact hpost.2.2.2.1 1 0 0 (by decide)

/-- Zero-binder negative witness 1 (`skipMetaWaitCfg`): offset-read-before-wait / missing
inter-node metadata wait fails `DRF`, `Safe`, and `ImplementsAll`. -/
theorem skipMetaWait_negative_witness :
    let l := tsLaunchCfg Bool.true skipMetaWaitCfg negParams distCellWrites
    ¬ DRF l negInit ∧
    ¬ Safe l negInit ∧
    ¬ ImplementsAll l negInit (TSPost Bool.true negParams negInit) :=
  ⟨skipMetaWait_not_drf distCellWrites,
   skipMetaWait_not_safe distCellWrites,
   skipMetaWait_not_implementsAll distCellWrites⟩

/-- Zero-binder negative witness 2 (`skipFwdWaitCfg`): missing Hop-2 forward signal wait fails
`DRF`, `Safe`, and `ImplementsAll`. -/
theorem skipFwdWait_negative_witness :
    let l := tsLaunchCfg Bool.true skipFwdWaitCfg negParams distCellWrites
    ¬ DRF l negInit ∧
    ¬ Safe l negInit ∧
    ¬ ImplementsAll l negInit (TSPost Bool.true negParams negInit) :=
  ⟨skipFwdWait_not_drf distCellWrites,
   skipFwdWait_not_safe distCellWrites,
   skipFwdWait_not_implementsAll distCellWrites⟩

/-- Zero-binder negative witness 3 (`skipGridWait1Cfg`): missing intra-rank GR2 barrier fails
`DRF`, `Safe`, and `ImplementsAll`. -/
theorem skipGridWait1_negative_witness :
    let l := tsLaunchCfg Bool.true skipGridWait1Cfg negParams distCellWrites
    ¬ DRF l negInit ∧
    ¬ Safe l negInit ∧
    ¬ ImplementsAll l negInit (TSPost Bool.true negParams negInit) :=
  ⟨skipGridWait1_not_drf distCellWrites,
   skipGridWait1_not_safe distCellWrites,
   skipGridWait1_not_implementsAll distCellWrites⟩

/-- Zero-binder negative witness 4 (`gpuScopeCfg` — **W6 model counterexample**, not a hardware
observation): weakening cross-rank `.sys` flags to `.gpu` fails `DRF`, `Safe`, and `ImplementsAll`. -/
theorem gpuScope_negative_witness :
    let l := tsLaunchCfg Bool.true gpuScopeCfg negParams distCellWrites
    ¬ DRF l negInit ∧
    ¬ Safe l negInit ∧
    ¬ ImplementsAll l negInit (TSPost Bool.true negParams negInit) :=
  ⟨gpuScope_not_drf distCellWrites,
   gpuScope_not_safe distCellWrites,
   gpuScope_not_implementsAll distCellWrites⟩

#axiomsClean interNode_hasInputOff_false_witness
/--
info: Trust assumptions used by interNode_hasInputOff_false_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions interNode_hasInputOff_false_witness

#axiomsClean interNode_hasInputOff_true_witness
/--
info: Trust assumptions used by interNode_hasInputOff_true_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions interNode_hasInputOff_true_witness

#axiomsClean interNode_negInit_positive_witness
/--
info: Trust assumptions used by interNode_negInit_positive_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions interNode_negInit_positive_witness

#axiomsClean skipMetaWait_negative_witness
/--
info: Trust assumptions used by skipMetaWait_negative_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_negative_witness

#axiomsClean skipFwdWait_negative_witness
/--
info: Trust assumptions used by skipFwdWait_negative_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions skipFwdWait_negative_witness

#axiomsClean skipGridWait1_negative_witness
/--
info: Trust assumptions used by skipGridWait1_negative_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait1_negative_witness

#axiomsClean gpuScope_negative_witness
/--
info: Trust assumptions used by gpuScope_negative_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions gpuScope_negative_witness

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode.Check
