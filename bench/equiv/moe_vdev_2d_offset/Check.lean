import bench.equiv.moe_vdev_2d_offset.Negative
import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Check

/-!
# K-M.20 (#285): Zero-Binder Concrete Multi-Rank Equivalence Witnesses

Instantiates both positive multi-rank equivalence theorems (`DistEquiv`, S7 `AllToAllV` `DistEquiv`,
`DistCrossFrontendEquiv`) and all three negative controls (`skipGridWait0`, `skipMetaWait`,
`fixtureParamsMisrouted`) on concrete 2-rank and 3-rank fixtures with `distCellWrites` and zero
free parameters. Every witness pins `#axiomsClean` and `#print_trust_assumptions`.
-/

namespace VeriTile.Bench.Equiv.MoeVdev2DOffset.Check

open VeriTile.Dist VeriTile.Triton VeriTile.Equiv
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadModel
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof.Check
open VeriTile.Bench.Equiv.MoeVdev2DOffset
open VeriTile.Bench.Equiv.MoeVdev2DOffset.Negative

theorem threeRank_jointPre : JointPre threeRankParams threeRankInit := by
  refine ⟨⟨fun s j => ⟨?_, ?_⟩, fun s j => ?_, fun r j => ?_⟩, threeRank_tsPre.2⟩
  all_goals simp [ReadsNat, threeRankInit]

/-- Zero-binder 2-rank positive equivalence witness (`Triton-distributed D2 ≡ TileScale`):
V0.1 `DistEquiv` on shared outputs, V0.1 `DistEquiv` on S7 `AllToAllV` decoded tensors for both
experts, and V2.2 `DistCrossFrontendEquiv`. -/
theorem twoRank_equiv_witness :
    let d2 := d2Launch fixtureParams (perThreadComp 2 (le_refl 2) fixtureParams) .global distCellWrites
    let ts := tsLaunch fixtureParams distCellWrites
    DistEquiv d2 ts fixtureInit (observeSharedOutputs fixtureParams) ∧
    DistEquiv d2 ts fixtureInit (observeAllToAllV fixtureParams (fun c => ((c.readAs .nat).getD 0 : ℝ)) 0) ∧
    DistEquiv d2 ts fixtureInit (observeAllToAllV fixtureParams (fun c => ((c.readAs .nat).getD 0 : ℝ)) 1) ∧
    DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection
      ⟨2, 2, le_refl 2, fixtureParams, .global, distCellWrites⟩
      ⟨2, fixtureParams, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
      fixtureInit :=
  ⟨tritonDist_tileScale_distEquiv 2 (le_refl 2) fixtureParams .global distCellWrites fixture_jointPre,
   tritonDist_tileScale_distEquiv_allToAllV 2 (le_refl 2) fixtureParams .global distCellWrites
     fixture_jointPre (fun c => ((c.readAs .nat).getD 0 : ℝ)) (by decide),
   tritonDist_tileScale_distEquiv_allToAllV 2 (le_refl 2) fixtureParams .global distCellWrites
     fixture_jointPre (fun c => ((c.readAs .nat).getD 0 : ℝ)) (by decide),
   tritonDist_tileScale_distCrossFrontendEquiv 2 (le_refl 2) fixtureParams .global distCellWrites
     fixture_jointPre⟩

/-- Zero-binder 3-rank positive equivalence witness (`W = 3, T = 4, E = 2, rankInRow = true`):
V0.1 `DistEquiv` and V2.2 `DistCrossFrontendEquiv`. -/
theorem threeRank_equiv_witness :
    let d2 := d2Launch threeRankParams (perThreadComp 4 (by decide) threeRankParams) .global distCellWrites
    let ts := tsLaunch threeRankParams distCellWrites
    DistEquiv d2 ts threeRankInit (observeSharedOutputs threeRankParams) ∧
    DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection
      ⟨3, 4, by decide, threeRankParams, .global, distCellWrites⟩
      ⟨3, threeRankParams, normalCfg, distCellWrites, sharedOutputAddrs threeRankParams⟩
      threeRankInit :=
  ⟨tritonDist_tileScale_distEquiv 4 (by decide) threeRankParams .global distCellWrites threeRank_jointPre,
   tritonDist_tileScale_distCrossFrontendEquiv 4 (by decide) threeRankParams .global distCellWrites
     threeRank_jointPre⟩

/-- Zero-binder negative equivalence witnesses: both offset-read-before-wait variants AND the
safe/DRF misrouted variant fail both `DistEquiv` and `DistCrossFrontendEquiv`. -/
theorem negative_equiv_witnesses :
    let d2 := d2Launch fixtureParams (perThreadComp 2 (le_refl 2) fixtureParams) .global distCellWrites
    let specD2 : TritonDistD2Spec := ⟨2, 2, le_refl 2, fixtureParams, .global, distCellWrites⟩
    ¬ DistEquiv d2 (tsLaunchCfg fixtureParams skipGridWait0Cfg distCellWrites)
        fixtureInit (observeSharedOutputs fixtureParams) ∧
    ¬ DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection specD2
        ⟨2, fixtureParams, skipGridWait0Cfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
        fixtureInit ∧
    ¬ DistEquiv d2 (tsLaunchCfg fixtureParams skipMetaWaitCfg distCellWrites)
        fixtureInit (observeSharedOutputs fixtureParams) ∧
    ¬ DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection specD2
        ⟨2, fixtureParams, skipMetaWaitCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
        fixtureInit ∧
    Safe (tsLaunch fixtureParamsMisrouted distCellWrites) fixtureInit ∧
    ¬ DistEquiv d2 (tsLaunch fixtureParamsMisrouted distCellWrites)
        fixtureInit (observeSharedOutputs fixtureParams) ∧
    ¬ DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection specD2
        ⟨2, fixtureParamsMisrouted, normalCfg, distCellWrites, sharedOutputAddrs fixtureParams⟩
        fixtureInit :=
  ⟨skipGridWait0_not_distEquiv 2 (le_refl 2) .global distCellWrites,
   skipGridWait0_not_distCrossFrontendEquiv 2 (le_refl 2) .global distCellWrites,
   skipMetaWait_not_distEquiv 2 (le_refl 2) .global distCellWrites,
   skipMetaWait_not_distCrossFrontendEquiv 2 (le_refl 2) .global distCellWrites,
   (misrouted_tileScale_safe_and_completes distCellWrites).1,
   misrouted_not_distEquiv 2 (le_refl 2) .global distCellWrites,
   misrouted_not_distCrossFrontendEquiv 2 (le_refl 2) .global distCellWrites⟩

#axiomsClean twoRank_equiv_witness
/--
info: Trust assumptions used by twoRank_equiv_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions twoRank_equiv_witness

#axiomsClean threeRank_equiv_witness
/--
info: Trust assumptions used by threeRank_equiv_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions threeRank_equiv_witness

#axiomsClean negative_equiv_witnesses
/--
info: Trust assumptions used by negative_equiv_witnesses:
  none
-/
#guard_msgs in
#print_trust_assumptions negative_equiv_witnesses

end VeriTile.Bench.Equiv.MoeVdev2DOffset.Check
