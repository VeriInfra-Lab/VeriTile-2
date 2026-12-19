import bench.equiv.moe_vdev_2d_offset_inter_node.Negative
import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Check

/-!
# K-M.21 (#286): Zero-Binder Concrete Inter-Node Equivalence Witnesses

Instantiates:
1. **`interNode_equiv_hasInputOff_false_witness`**: Triton-distributed D3 ≡ TileScale
   (`hasInputOff = false`, `fixtureInitZeroInOff`, Phase 1 computes `in_offsets` from zero) at
   BOTH D3 `reach = .ownRank` and `reach = .global` — V0.1 `DistEquiv` on shared outputs, V0.1
   `DistEquiv` on signed S7 `AllToAllV`, and V2.2 `DistCrossFrontendEquiv`.
2. **`interNode_equiv_hasInputOff_true_witness`**: Triton-distributed D3 ≡ TileScale
   (`hasInputOff = true`, `fixtureInit`, caller-supplied `in_offsets`) at BOTH `.ownRank` and
   `.global` — V0.1 `DistEquiv`, signed S7 `AllToAllV` `DistEquiv`, and V2.2
   `DistCrossFrontendEquiv`.
3. **`negative_equiv_witnesses`**: all four negative equivalence controls (`skipMetaWaitCfg`,
   `skipFwdWaitCfg`, `skipGridWait1Cfg`, and safe/DRF misrouted `fixtureParamsWrongH`) refuting
   both `DistEquiv` and `DistCrossFrontendEquiv` backed by `distCellWrites`.

Zero free parameters, zero `open private`, zero `native_decide`, all `#axiomsClean` and
`#print_trust_assumptions: none`.
-/

namespace VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode.Check

open VeriTile.Dist VeriTile.Triton VeriTile.Equiv
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode.Check
open VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode
open VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode.Negative

/-- Zero-binder positive equivalence witness for `hasInputOff = false` (`fixtureInitZeroInOff`) at
BOTH D3 `reach = .ownRank` and `reach = .global`. -/
theorem interNode_equiv_hasInputOff_false_witness :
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
    DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
      ⟨.global, fixtureParams, distCellWrites⟩
      ⟨Bool.false, fixtureParams, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
      fixtureInitZeroInOff :=
  ⟨tritonDist_tileScale_distEquiv Bool.false .ownRank fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos fixtureZeroInOff_jointPre,
   tritonDist_tileScale_distEquiv_allToAllV Bool.false .ownRank fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos fixtureZeroInOff_jointPre,
   tritonDist_tileScale_distCrossFrontendEquiv Bool.false .ownRank fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos fixtureZeroInOff_jointPre,
   tritonDist_tileScale_distEquiv Bool.false .global fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos fixtureZeroInOff_jointPre,
   tritonDist_tileScale_distCrossFrontendEquiv Bool.false .global fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos fixtureZeroInOff_jointPre⟩

/-- Zero-binder positive equivalence witness for `hasInputOff = true` (`fixtureInit`) at BOTH D3
`reach = .ownRank` and `reach = .global`. -/
theorem interNode_equiv_hasInputOff_true_witness :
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
    DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
      ⟨.global, fixtureParams, distCellWrites⟩
      ⟨Bool.true, fixtureParams, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
      fixtureInit :=
  ⟨tritonDist_tileScale_distEquiv Bool.true .ownRank fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos (fixture_jointPre Bool.true),
   tritonDist_tileScale_distEquiv_allToAllV Bool.true .ownRank fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos (fixture_jointPre Bool.true),
   tritonDist_tileScale_distCrossFrontendEquiv Bool.true .ownRank fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos (fixture_jointPre Bool.true),
   tritonDist_tileScale_distEquiv Bool.true .global fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos (fixture_jointPre Bool.true),
   tritonDist_tileScale_distCrossFrontendEquiv Bool.true .global fixtureParams distCellWrites
     fixtureParams_fitsRelay fixtureParams_H_pos (fixture_jointPre Bool.true)⟩

/-- Zero-binder negative equivalence witnesses: all three broken-wait variants AND the safe/DRF
misrouted variant fail both `DistEquiv` and `DistCrossFrontendEquiv`. -/
theorem negative_equiv_witnesses :
    let d3Neg := sourceExactSingleLaunch .global negParams distCellWrites
    let specNeg : TritonDistD3Spec := ⟨.global, negParams, distCellWrites⟩
    let d3Fix := sourceExactSingleLaunch .global fixtureParams distCellWrites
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
  none
-/
#guard_msgs in
#print_trust_assumptions interNode_equiv_hasInputOff_false_witness

#axiomsClean interNode_equiv_hasInputOff_true_witness
/--
info: Trust assumptions used by interNode_equiv_hasInputOff_true_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions interNode_equiv_hasInputOff_true_witness

#axiomsClean negative_equiv_witnesses
/--
info: Trust assumptions used by negative_equiv_witnesses:
  none
-/
#guard_msgs in
#print_trust_assumptions negative_equiv_witnesses

end VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode.Check
