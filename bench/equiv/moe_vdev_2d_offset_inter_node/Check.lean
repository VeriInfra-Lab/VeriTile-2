import bench.equiv.moe_vdev_2d_offset_inter_node.Negative
import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Check

/-!
# K-M.21 (#286): Concrete Inter-Node Equivalence Witnesses (Signed D3 Rows 315–318)

Instantiates:
1. **`interNode_equiv_hasInputOff_false_witness`**: Triton-distributed D3 ≡ TileScale
   (`hasInputOff = false`, `fixtureInitZeroInOff`, Phase 1 computes `in_offsets` from zero) at
   BOTH D3 `reach = .ownRank` and `reach = .global` via owner-signed D3 rows 315–318
   (`d3Lowered_R1..R4_onModel`, carrying `D3HostLaunch2x2.canonical` and `A23`).
2. **`interNode_equiv_hasInputOff_true_witness`**: Triton-distributed D3 ≡ TileScale
   (`hasInputOff = true`, `fixtureInit`, caller-supplied `in_offsets`) at BOTH `.ownRank` and
   `.global` via owner-signed D3 rows 315–318.
3. **`interNode_equiv_negInit_positive_witness`**: Passing positive equivalence on the exact
   negatives' start state (`negParams`, `negInit`) proving the unmodified Triton-distributed D3 ≡
   TileScale pair satisfies `Safe`, `DistEquiv`, and `DistCrossFrontendEquiv` on the same state
   where `skipMetaWaitCfg`, `skipFwdWaitCfg`, and `skipGridWait1Cfg` fail below.
4. **`negative_equiv_witnesses`**: all four negative equivalence controls (`skipMetaWaitCfg`,
   `skipFwdWaitCfg`, `skipGridWait1Cfg`, and safe/DRF misrouted `fixtureParamsWrongH`) refuting
   both `DistEquiv` and `DistCrossFrontendEquiv` backed by `distCellWrites`.

Zero `open private`, zero `native_decide`, all `#axiomsClean` and `#print_trust_assumptions` pinned.
-/

namespace VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode.Check

open VeriTile.Dist VeriTile.Triton VeriTile.Equiv
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode.Check
open VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode
open VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode.Negative

private theorem fixtureParams_host :
    D3HostLaunch2x2 fixtureParams 40 8 (7 * (fixtureParams.maxNumToken * fixtureParams.H)) :=
  D3HostLaunch2x2.canonical fixtureParams fixtureParams_H_pos fixtureParams_fitsRelay (by decide)

private theorem negParams_host :
    D3HostLaunch2x2 negParams 40 8 (7 * (negParams.maxNumToken * negParams.H)) :=
  D3HostLaunch2x2.canonical negParams negParams_H_pos negParams_fitsRelay (by decide)

/-- Concrete positive equivalence witness for `hasInputOff = false` (`fixtureInitZeroInOff`) at
BOTH D3 `reach = .ownRank` and `reach = .global`, resting on owner-signed D3 rows 315–318. -/
theorem interNode_equiv_hasInputOff_false_witness (hA23 : Assumption.d3_signal_wait_acquire) :
    let d3Own := sourceExactSingleLaunch .ownRank fixtureParams distCellWrites
    let d3Glob := sourceExactSingleLaunch .global fixtureParams distCellWrites
    let ts := tsLaunch Bool.false fixtureParams distCellWrites
    DistEquiv d3Own ts fixtureInitZeroInOff (observeSharedOutputs fixtureParams) ∧
    DistEquiv d3Own ts fixtureInitZeroInOff (observeAllToAllV fixtureParams) ∧
    DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
      ⟨.ownRank, fixtureParams, distCellWrites⟩
      ⟨Bool.false, fixtureParams, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
      fixtureInitZeroInOff ∧
    DistEquiv d3Glob ts fixtureInitZeroInOff (observeSharedOutputs fixtureParams) ∧
    DistEquiv d3Glob ts fixtureInitZeroInOff (observeAllToAllV fixtureParams) ∧
    DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
      ⟨.global, fixtureParams, distCellWrites⟩
      ⟨Bool.false, fixtureParams, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
      fixtureInitZeroInOff := by
  have hpre : JointPre Bool.false fixtureParams fixtureInitZeroInOff :=
    fixtureZeroInOff_jointPre
  exact ⟨
    tritonDist_tileScale_distEquiv Bool.false .ownRank fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distEquiv_allToAllV Bool.false .ownRank fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distCrossFrontendEquiv Bool.false .ownRank fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distEquiv Bool.false .global fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distEquiv_allToAllV Bool.false .global fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distCrossFrontendEquiv Bool.false .global fixtureParams distCellWrites
      fixtureParams_host hpre hA23⟩

/-- Concrete positive equivalence witness for `hasInputOff = true` (`fixtureInit`) at BOTH D3
`reach = .ownRank` and `reach = .global`, resting on owner-signed D3 rows 315–318. -/
theorem interNode_equiv_hasInputOff_true_witness (hA23 : Assumption.d3_signal_wait_acquire) :
    let d3Own := sourceExactSingleLaunch .ownRank fixtureParams distCellWrites
    let d3Glob := sourceExactSingleLaunch .global fixtureParams distCellWrites
    let ts := tsLaunch Bool.true fixtureParams distCellWrites
    DistEquiv d3Own ts fixtureInit (observeSharedOutputs fixtureParams) ∧
    DistEquiv d3Own ts fixtureInit (observeAllToAllV fixtureParams) ∧
    DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
      ⟨.ownRank, fixtureParams, distCellWrites⟩
      ⟨Bool.true, fixtureParams, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
      fixtureInit ∧
    DistEquiv d3Glob ts fixtureInit (observeSharedOutputs fixtureParams) ∧
    DistEquiv d3Glob ts fixtureInit (observeAllToAllV fixtureParams) ∧
    DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
      ⟨.global, fixtureParams, distCellWrites⟩
      ⟨Bool.true, fixtureParams, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
      fixtureInit := by
  have hpre : JointPre Bool.true fixtureParams fixtureInit :=
    fixture_jointPre Bool.true
  exact ⟨
    tritonDist_tileScale_distEquiv Bool.true .ownRank fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distEquiv_allToAllV Bool.true .ownRank fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distCrossFrontendEquiv Bool.true .ownRank fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distEquiv Bool.true .global fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distEquiv_allToAllV Bool.true .global fixtureParams distCellWrites
      fixtureParams_host hpre hA23,
    tritonDist_tileScale_distCrossFrontendEquiv Bool.true .global fixtureParams distCellWrites
      fixtureParams_host hpre hA23⟩

/-- Passing positive equivalence witness on the negatives' exact start state (`negParams`,
`negInit`): shows the unmodified Triton-distributed D3 ≡ TileScale pair passes `Safe`,
`DistEquiv`, and `DistCrossFrontendEquiv` on the exact same initial state where
`skipMetaWaitCfg`, `skipFwdWaitCfg`, and `skipGridWait1Cfg` fail below. -/
theorem interNode_equiv_negInit_positive_witness (hA23 : Assumption.d3_signal_wait_acquire) :
    let d3Neg := sourceExactSingleLaunch .global negParams distCellWrites
    let tsNeg := tsLaunch Bool.true negParams distCellWrites
    Safe d3Neg negInit ∧
    Safe tsNeg negInit ∧
    DistEquiv d3Neg tsNeg negInit (observeSharedOutputs negParams) ∧
    DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
      ⟨.global, negParams, distCellWrites⟩
      ⟨Bool.true, negParams, normalCfg, distCellWrites, sharedOutputAddrs negParams⟩
      negInit := by
  have hpre : JointPre Bool.true negParams negInit :=
    neg_jointPre
  have hboth := tritonDist_tileScale_both_safe_and_complete Bool.true .global negParams distCellWrites
    negParams_host hpre hA23
  exact ⟨
    hboth.1,
    hboth.2.2.2.1,
    tritonDist_tileScale_distEquiv Bool.true .global negParams distCellWrites
      negParams_host hpre hA23,
    tritonDist_tileScale_distCrossFrontendEquiv Bool.true .global negParams distCellWrites
      negParams_host hpre hA23⟩

/-- Zero-binder negative equivalence witnesses: all four negative controls (`skipMetaWaitCfg`,
`skipFwdWaitCfg`, `skipGridWait1Cfg`, and safe/DRF misrouted `fixtureParamsWrongH`) refute both
V0.1 `DistEquiv` and V2.2 `DistCrossFrontendEquiv` against Triton-distributed D3 (`distCellWrites`). -/
theorem negative_equiv_witnesses :
    let d3Neg := sourceExactSingleLaunch .global negParams distCellWrites
    let d3Fix := sourceExactSingleLaunch .global fixtureParams distCellWrites
    let specNeg : TritonDistD3Spec := ⟨.global, negParams, distCellWrites⟩
    let specFix : TritonDistD3Spec := ⟨.global, fixtureParams, distCellWrites⟩
    ¬ DistEquiv d3Neg (tsLaunchCfg Bool.true skipMetaWaitCfg negParams distCellWrites)
        negInit (observeSharedOutputs negParams) ∧
    ¬ DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection specNeg
        ⟨Bool.true, negParams, skipMetaWaitCfg, distCellWrites, sharedOutputAddrs negParams⟩
        negInit ∧
    ¬ DistEquiv d3Neg (tsLaunchCfg Bool.true skipFwdWaitCfg negParams distCellWrites)
        negInit (observeSharedOutputs negParams) ∧
    ¬ DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection specNeg
        ⟨Bool.true, negParams, skipFwdWaitCfg, distCellWrites, sharedOutputAddrs negParams⟩
        negInit ∧
    ¬ DistEquiv d3Neg (tsLaunchCfg Bool.true skipGridWait1Cfg negParams distCellWrites)
        negInit (observeSharedOutputs negParams) ∧
    ¬ DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection specNeg
        ⟨Bool.true, negParams, skipGridWait1Cfg, distCellWrites, sharedOutputAddrs negParams⟩
        negInit ∧
    Safe (tsLaunch Bool.false fixtureParamsWrongH distCellWrites) fixtureInit ∧
    ¬ DistEquiv d3Fix (tsLaunch Bool.false fixtureParamsWrongH distCellWrites)
        fixtureInit (observeSharedOutputs fixtureParams) ∧
    ¬ DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection specFix
        ⟨Bool.false, fixtureParamsWrongH, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
        fixtureInit :=
  ⟨skipMetaWait_not_distEquiv .global distCellWrites,
   skipMetaWait_not_distCrossFrontendEquiv .global distCellWrites,
   skipFwdWait_not_distEquiv .global distCellWrites,
   skipFwdWait_not_distCrossFrontendEquiv .global distCellWrites,
   skipGridWait1_not_distEquiv .global distCellWrites,
   skipGridWait1_not_distCrossFrontendEquiv .global distCellWrites,
   (misrouted_tileScale_safe_and_completes distCellWrites).1,
   misrouted_not_distEquiv .global distCellWrites,
   misrouted_not_distCrossFrontendEquiv .global distCellWrites⟩

#axiomsClean interNode_equiv_hasInputOff_false_witness
/--
info: Trust assumptions used by interNode_equiv_hasInputOff_false_witness:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions interNode_equiv_hasInputOff_false_witness

#axiomsClean interNode_equiv_hasInputOff_true_witness
/--
info: Trust assumptions used by interNode_equiv_hasInputOff_true_witness:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions interNode_equiv_hasInputOff_true_witness

#axiomsClean interNode_equiv_negInit_positive_witness
/--
info: Trust assumptions used by interNode_equiv_negInit_positive_witness:
  d3_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions interNode_equiv_negInit_positive_witness

#axiomsClean negative_equiv_witnesses
/--
info: Trust assumptions used by negative_equiv_witnesses:
  none
-/
#guard_msgs in
#print_trust_assumptions negative_equiv_witnesses

end VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode.Check
