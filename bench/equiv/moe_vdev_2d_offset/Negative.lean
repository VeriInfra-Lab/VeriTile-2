import bench.equiv.moe_vdev_2d_offset.Equiv
import bench.tilelang.moe.all_to_all_vdev_2d_offset_proof.Negative

/-!
# K-M.20 (#285): Negative Controls for Multi-Rank Triton-Distributed D2 ≡ TileScale Equivalence

Proves three independent negative controls on the concrete 2-rank × 2-expert asymmetric fixture
(`fixtureParams`, `fixtureInit`) for arbitrary `T ≥ 2`, `reach : ShmemReach`, and `w : CellWrites`:

1. **Same-rank offset read before wait (`skipGridWait0Cfg`):**
   - `skipGridWait0_not_distEquiv`: TileScale reading `local_split_offset` before `grid_barrier[0]`
     wait is NOT `DistEquiv` to Triton-distributed D2 on `observeSharedOutputs fixtureParams`
     (admits a complete run with `recv_data[0, 1] = 0`, whereas every complete D2 run produces `11`).
   - `skipGridWait0_not_distCrossFrontendEquiv`: refutes V2.2 `DistCrossFrontendEquiv` on the exact
     same declared output surface `sharedOutputAddrs fixtureParams`.

2. **Cross-rank offset read before wait (`skipMetaWaitCfg`):**
   - `skipMetaWait_not_distEquiv`: TileScale reading `out_splits` before `meta_flags` wait is NOT
     `DistEquiv` to Triton-distributed D2 on `observeSharedOutputs fixtureParams` (admits a complete
     run with `recv_data[0, 2] = 0`, whereas every complete D2 run produces `20`).
   - `skipMetaWait_not_distCrossFrontendEquiv`: refutes V2.2 `DistCrossFrontendEquiv` on
     `sharedOutputAddrs fixtureParams`.

3. **Safe/DRF misrouted split-table TileScale launch (`fixtureParamsMisrouted`):**
   - `misrouted_tileScale_safe_and_completes`: `tsLaunch fixtureParamsMisrouted w` satisfies `Safe`,
     `DRF`, `Completes`, and `CanCompleteFromEveryPrefix` on `fixtureInit`.
   - `misrouted_not_distEquiv`: despite being safe and race-free, it is NOT `DistEquiv` to
     Triton-distributed D2 on `observeSharedOutputs fixtureParams` (every complete misrouted run
     writes `out_splits[0, 2] = 0`, whereas every complete D2 run writes `out_splits[0, 2] = 1`).
   - `misrouted_not_distCrossFrontendEquiv`: refutes V2.2 `DistCrossFrontendEquiv` even when both
     sides declare the identical output list `sharedOutputAddrs fixtureParams`.
-/

namespace VeriTile.Bench.Equiv.MoeVdev2DOffset.Negative

open VeriTile.Dist VeriTile.Triton VeriTile.Equiv
open VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.FixedPart
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadModel
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetProof
open VeriTile.Bench.Equiv.MoeVdev2DOffset

/-- `fixtureInit` satisfies `JointPre fixtureParams fixtureInit`. -/
theorem fixture_jointPre : JointPre fixtureParams fixtureInit :=
  ⟨fixture_d2Pre, fixture_tsPre.2⟩

private theorem mem_recv01 : recvCell 0 1 ∈ sharedOutputAddrs fixtureParams :=
  (mem_sharedOutputAddrs fixtureParams _).mpr (Or.inl ⟨0, 1, by decide, 0, by decide, rfl⟩)

private theorem mem_recv02 : recvCell 0 2 ∈ sharedOutputAddrs fixtureParams :=
  (mem_sharedOutputAddrs fixtureParams _).mpr (Or.inl ⟨0, 2, by decide, 0, by decide, rfl⟩)

private theorem mem_outSplits02 : outSplitsCell 0 2 ∈ sharedOutputAddrs fixtureParams :=
  (mem_sharedOutputAddrs fixtureParams _).mpr (Or.inr ⟨0, 2, by decide, Or.inl rfl⟩)

/-! ## 1. Negative Control 1: `skipGridWait0Cfg` ≢ Triton-distributed D2 -/

theorem skipGridWait0_not_distEquiv (T : Nat) (hT : 2 ≤ T) (reach : ShmemReach) (w : CellWrites) :
    ¬ DistEquiv
        (d2Launch fixtureParams (perThreadComp T hT fixtureParams) reach w)
        (tsLaunchCfg fixtureParams skipGridWait0Cfg w)
        fixtureInit (observeSharedOutputs fixtureParams) := by
  intro heq
  obtain ⟨schedB, finalB, runB, hcB, hrecv0, _, _, _, _⟩ := skipGridWait0_stale_wrong_output w
  have hcompA :
      CompleteOutput (d2Launch fixtureParams (perThreadComp T hT fixtureParams) reach w)
        fixtureInit (observeSharedOutputs fixtureParams)
        (observeSharedOutputs fixtureParams finalB.mem.cell) :=
    (heq _).mpr ⟨schedB, finalB, runB, hcB, rfl⟩
  obtain ⟨schedA, finalA, runA, hcA, hobs⟩ := hcompA
  have hpostA := perThread_final_post fixture_d2Pre runA hcA
  have hrecv11 : finalA.mem.cell (recvCell 0 1) = .of .nat 11 :=
    hpostA.1 0 1 (by decide) 0 (by decide)
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp mem_recv01
  have hcell := congrFun hobs idx
  simp only [observeSharedOutputs, hidx] at hcell
  rw [hrecv11, hrecv0] at hcell
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hcell
  simp at hnat

theorem skipGridWait0_not_distCrossFrontendEquiv (T : Nat) (hT : 2 ≤ T)
    (reach : ShmemReach) (w : CellWrites) :
    ¬ DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection
        ⟨2, T, hT, fixtureParams, reach, w⟩
        ⟨2, fixtureParams, skipGridWait0Cfg, w, sharedOutputAddrs fixtureParams⟩
        fixtureInit := by
  rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
  cases hl₁; cases hl₂
  exact skipGridWait0_not_distEquiv T hT reach w hde

/-! ## 2. Negative Control 2: `skipMetaWaitCfg` ≢ Triton-distributed D2 -/

theorem skipMetaWait_not_distEquiv (T : Nat) (hT : 2 ≤ T) (reach : ShmemReach) (w : CellWrites) :
    ¬ DistEquiv
        (d2Launch fixtureParams (perThreadComp T hT fixtureParams) reach w)
        (tsLaunchCfg fixtureParams skipMetaWaitCfg w)
        fixtureInit (observeSharedOutputs fixtureParams) := by
  intro heq
  obtain ⟨schedB, finalB, runB, hcB, hrecv0, _, _, _, _⟩ := skipMetaWait_stale_wrong_output w
  have hcompA :
      CompleteOutput (d2Launch fixtureParams (perThreadComp T hT fixtureParams) reach w)
        fixtureInit (observeSharedOutputs fixtureParams)
        (observeSharedOutputs fixtureParams finalB.mem.cell) :=
    (heq _).mpr ⟨schedB, finalB, runB, hcB, rfl⟩
  obtain ⟨schedA, finalA, runA, hcA, hobs⟩ := hcompA
  have hpostA := perThread_final_post fixture_d2Pre runA hcA
  have hrecv20 : finalA.mem.cell (recvCell 0 2) = .of .nat 20 :=
    hpostA.1 0 2 (by decide) 0 (by decide)
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp mem_recv02
  have hcell := congrFun hobs idx
  simp only [observeSharedOutputs, hidx] at hcell
  rw [hrecv20, hrecv0] at hcell
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hcell
  simp at hnat

theorem skipMetaWait_not_distCrossFrontendEquiv (T : Nat) (hT : 2 ≤ T)
    (reach : ShmemReach) (w : CellWrites) :
    ¬ DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection
        ⟨2, T, hT, fixtureParams, reach, w⟩
        ⟨2, fixtureParams, skipMetaWaitCfg, w, sharedOutputAddrs fixtureParams⟩
        fixtureInit := by
  rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
  cases hl₁; cases hl₂
  exact skipMetaWait_not_distEquiv T hT reach w hde

/-! ## 3. Negative Control 3: Safe/DRF misrouted TileScale launch ≢ Triton-distributed D2 -/

/-- The misrouted TileScale launch (`fixtureParamsMisrouted`, `rankInRow = true`) is completely
`Safe`, `DRF`, `Completes`, and `CanCompleteFromEveryPrefix` on `fixtureInit`. -/
theorem misrouted_tileScale_safe_and_completes (w : CellWrites) :
    let l := tsLaunch fixtureParamsMisrouted w
    Safe l fixtureInit ∧ DRF l fixtureInit ∧ Completes l fixtureInit ∧
      CanCompleteFromEveryPrefix l fixtureInit :=
  ⟨ts_safe fixtureParamsMisrouted w fixture_misrouted_tsPre,
   ts_drf fixtureParamsMisrouted w fixture_misrouted_tsPre,
   ts_completes fixtureParamsMisrouted w fixture_misrouted_tsPre,
   ts_canComplete fixtureParamsMisrouted w fixture_misrouted_tsPre⟩

/-- Even though `tsLaunch fixtureParamsMisrouted w` is safe, race-free, and completes on
`fixtureInit`, it is NOT `DistEquiv` to Triton-distributed D2 (`fixtureParams`): every complete
misrouted run writes `out_splits[0, 2] = 0`, while every complete D2 run writes `1`. -/
theorem misrouted_not_distEquiv (T : Nat) (hT : 2 ≤ T) (reach : ShmemReach) (w : CellWrites) :
    ¬ DistEquiv
        (d2Launch fixtureParams (perThreadComp T hT fixtureParams) reach w)
        (tsLaunch fixtureParamsMisrouted w)
        fixtureInit (observeSharedOutputs fixtureParams) := by
  intro heq
  obtain ⟨schedB, finalB, runB, hcB, _⟩ := ts_completes fixtureParamsMisrouted w fixture_misrouted_tsPre
  have hpostB := ts_post fixtureParamsMisrouted w fixture_misrouted_tsPre _ _ runB hcB
  have hout0 : finalB.mem.cell (outSplitsCell 0 2) = .of .nat 0 :=
    readsNat_iff.mp (hpostB.2.2.1 0 2 (by decide)).1
  have hcompA :
      CompleteOutput (d2Launch fixtureParams (perThreadComp T hT fixtureParams) reach w)
        fixtureInit (observeSharedOutputs fixtureParams)
        (observeSharedOutputs fixtureParams finalB.mem.cell) :=
    (heq _).mpr ⟨schedB, finalB, runB, hcB, rfl⟩
  obtain ⟨schedA, finalA, runA, hcA, hobs⟩ := hcompA
  have hpostA := perThread_final_post fixture_d2Pre runA hcA
  have hout1 : finalA.mem.cell (outSplitsCell 0 2) = .of .nat 1 :=
    readsNat_iff.mp (hpostA.2.2.1 0 2 (by decide)).1
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp mem_outSplits02
  have hcell := congrFun hobs idx
  simp only [observeSharedOutputs, hidx] at hcell
  rw [hout1, hout0] at hcell
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hcell
  simp at hnat

/-- Even when both sides expose the exact same declared output list `sharedOutputAddrs fixtureParams`,
the safe/DRF misrouted TileScale launch fails V2.2 `DistCrossFrontendEquiv`. -/
theorem misrouted_not_distCrossFrontendEquiv (T : Nat) (hT : 2 ≤ T)
    (reach : ShmemReach) (w : CellWrites) :
    ¬ DistCrossFrontendEquiv tritonDistD2Projection tileScaleD2Projection
        ⟨2, T, hT, fixtureParams, reach, w⟩
        ⟨2, fixtureParamsMisrouted, normalCfg, w, sharedOutputAddrs fixtureParams⟩
        fixtureInit := by
  rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
  cases hl₁; cases hl₂
  exact misrouted_not_distEquiv T hT reach w hde

/-! ## 4. Axiom and trust-assumption pins -/

#axiomsClean skipGridWait0_not_distEquiv
/--
info: Trust assumptions used by skipGridWait0_not_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait0_not_distEquiv

#axiomsClean skipGridWait0_not_distCrossFrontendEquiv
/--
info: Trust assumptions used by skipGridWait0_not_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait0_not_distCrossFrontendEquiv

#axiomsClean skipMetaWait_not_distEquiv
/--
info: Trust assumptions used by skipMetaWait_not_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_not_distEquiv

#axiomsClean skipMetaWait_not_distCrossFrontendEquiv
/--
info: Trust assumptions used by skipMetaWait_not_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions skipMetaWait_not_distCrossFrontendEquiv

#axiomsClean misrouted_tileScale_safe_and_completes
/--
info: Trust assumptions used by misrouted_tileScale_safe_and_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions misrouted_tileScale_safe_and_completes

#axiomsClean misrouted_not_distEquiv
/--
info: Trust assumptions used by misrouted_not_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions misrouted_not_distEquiv

#axiomsClean misrouted_not_distCrossFrontendEquiv
/--
info: Trust assumptions used by misrouted_not_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions misrouted_not_distCrossFrontendEquiv

end VeriTile.Bench.Equiv.MoeVdev2DOffset.Negative
