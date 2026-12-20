import bench.equiv.moe_vdev_2d_offset_inter_node.Equiv
import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Negative

/-!
# K-M.21 (#286): Negative Controls for Inter-Node Triton-Distributed D3 ≡ TileScale Equivalence

Proves four independent negative controls against Triton-distributed D3
(`sourceExactSingleLaunch reach ... w`, arbitrary `reach : ShmemReach`, arbitrary `w : CellWrites`):

1. **Missing inter-node metadata wait (`skipMetaWaitCfg`):**
   - `skipMetaWait_not_distEquiv`: NOT `DistEquiv` to Triton-distributed D3 on
     `observeSharedOutputs negParams` (admits a complete run with `output[0, 1] = 0`, whereas every
     complete D3 run produces `30`).
   - `skipMetaWait_not_distCrossFrontendEquiv`: refutes V2.2 `DistCrossFrontendEquiv`.

2. **Missing Hop-2 forward signal wait (`skipFwdWaitCfg`):**
   - `skipFwdWait_not_distEquiv`: NOT `DistEquiv` to Triton-distributed D3 on
     `observeSharedOutputs negParams` (admits a complete run with `output[3, 0] = 0`, whereas every
     complete D3 run produces `14`).
   - `skipFwdWait_not_distCrossFrontendEquiv`: refutes V2.2 `DistCrossFrontendEquiv`.

3. **Missing intra-rank GR2 barrier (`skipGridWait1Cfg`):**
   - `skipGridWait1_not_distEquiv`: NOT `DistEquiv` to Triton-distributed D3 on
     `observeSharedOutputs negParams` (admits a complete run with `output[0, 0] = 0`, whereas every
     complete D3 run produces `20`).
   - `skipGridWait1_not_distCrossFrontendEquiv`: refutes V2.2 `DistCrossFrontendEquiv`.

4. **Safe/DRF misrouted TileScale launch (`fixtureParamsWrongH`, `H = 1` vs D3 `H = 2`):**
   - `misrouted_tileScale_safe_and_completes`: `tsLaunch false fixtureParamsWrongH w` satisfies
     `Safe`, `DRF`, `Completes`, and `CanCompleteFromEveryPrefix` on `fixtureInit`.
   - `misrouted_not_distEquiv`: despite being safe and race-free, it is NOT `DistEquiv` to
     Triton-distributed D3 (`fixtureParams`, `H = 2`) on `observeSharedOutputs fixtureParams`:
     every complete misrouted run writes `output[0, 1] = 30`, whereas every complete D3 run writes
     `output[0, 1] = 11`.
   - `misrouted_not_distCrossFrontendEquiv`: refutes V2.2 `DistCrossFrontendEquiv` even when both
     sides declare the identical output list `sharedOutputAddrs fixtureParams`.
-/

namespace VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode.Negative

open VeriTile.Dist VeriTile.Triton VeriTile.Equiv
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs
open VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
open VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode

/-- `fixtureInit` satisfies `JointPre hasInputOff fixtureParams fixtureInit` for both routes. -/
theorem fixture_jointPre (hasInputOff : Bool) : JointPre hasInputOff fixtureParams fixtureInit :=
  ⟨(fixtureInit_tsPre hasInputOff).1, (fixtureInit_tsPre hasInputOff).2.1,
   (fixtureInit_tsPre hasInputOff).2.2⟩

/-- `fixtureInitZeroInOff` satisfies `JointPre false fixtureParams fixtureInitZeroInOff`. -/
theorem fixtureZeroInOff_jointPre : JointPre Bool.false fixtureParams fixtureInitZeroInOff :=
  ⟨fixtureInitZeroInOff_tsPre_false.1, fixtureInitZeroInOff_tsPre_false.2.1,
   fixtureInitZeroInOff_tsPre_false.2.2⟩

/-- `negInit` satisfies `JointPre true negParams negInit`. -/
theorem neg_jointPre : JointPre Bool.true negParams negInit :=
  ⟨(negInit_tsPre Bool.true).1, (negInit_tsPre Bool.true).2.1, (negInit_tsPre Bool.true).2.2⟩

private theorem mem_negOut20 : negParams.outputDataCell 2 0 0 ∈ sharedOutputAddrs negParams :=
  (mem_sharedOutputAddrs negParams _).mpr (Or.inl ⟨2, 0, 0, by decide, rfl⟩)

private theorem mem_negOut03 : negParams.outputDataCell 0 3 0 ∈ sharedOutputAddrs negParams :=
  (mem_sharedOutputAddrs negParams _).mpr (Or.inl ⟨0, 3, 0, by decide, rfl⟩)

private theorem mem_negOut10 : negParams.outputDataCell 1 0 0 ∈ sharedOutputAddrs negParams :=
  (mem_sharedOutputAddrs negParams _).mpr (Or.inl ⟨1, 0, 0, by decide, rfl⟩)

private theorem mem_fixtureOut01 : outputCell 0 1 ∈ sharedOutputAddrs fixtureParams :=
  (mem_sharedOutputAddrs fixtureParams _).mpr (Or.inl ⟨0, 0, 1, by decide, rfl⟩)

/-! ## 1. Negative Control 1: `skipMetaWaitCfg` ≢ Triton-distributed D3 -/

theorem skipMetaWait_not_distEquiv (reach : ShmemReach) (w : CellWrites) :
    ¬ DistEquiv
        (sourceExactSingleLaunch reach negParams w)
        (tsLaunchCfg Bool.true skipMetaWaitCfg negParams w)
        negInit (observeSharedOutputs negParams) := by
  intro heq
  obtain ⟨schedB, finalB, runB, hcB, _, hdata0, _⟩ := skipMetaWait_stale_wrong_output w
  have hcompA :
      CompleteOutput (sourceExactSingleLaunch reach negParams w)
        negInit (observeSharedOutputs negParams)
        (observeSharedOutputs negParams finalB.mem.cell) :=
    (heq _).mpr ⟨schedB, finalB, runB, hcB, rfl⟩
  obtain ⟨schedA, finalA, runA, hcA, hobs⟩ := hcompA
  have hpostA := sourceExact_post 1 (by decide) reach negParams w
    negParams_fitsRelay negParams_H_pos neg_jointPre.toValidInit runA hcA
  have hdata30 : finalA.mem.cell (negParams.outputDataCell 2 0 0) = .of .nat 30 :=
    hpostA.2.2.1 2 0 0 (by decide)
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp mem_negOut20
  have hcell := congrFun hobs idx
  simp only [observeSharedOutputs, hidx] at hcell
  rw [hdata30, hdata0] at hcell
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hcell
  simp at hnat

theorem skipMetaWait_not_distCrossFrontendEquiv (reach : ShmemReach) (w : CellWrites) :
    ¬ DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
        ⟨reach, negParams, w⟩
        ⟨Bool.true, negParams, skipMetaWaitCfg, w, sharedOutputAddrs negParams⟩
        negInit := by
  rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
  cases hl₁; cases hl₂
  exact skipMetaWait_not_distEquiv reach w hde

/-! ## 2. Negative Control 2: `skipFwdWaitCfg` ≢ Triton-distributed D3 -/

theorem skipFwdWait_not_distEquiv (reach : ShmemReach) (w : CellWrites) :
    ¬ DistEquiv
        (sourceExactSingleLaunch reach negParams w)
        (tsLaunchCfg Bool.true skipFwdWaitCfg negParams w)
        negInit (observeSharedOutputs negParams) := by
  intro heq
  obtain ⟨schedB, finalB, runB, hcB, hdata0, _, _⟩ := skipFwdWait_stale_wrong_output w
  have hcompA :
      CompleteOutput (sourceExactSingleLaunch reach negParams w)
        negInit (observeSharedOutputs negParams)
        (observeSharedOutputs negParams finalB.mem.cell) :=
    (heq _).mpr ⟨schedB, finalB, runB, hcB, rfl⟩
  obtain ⟨schedA, finalA, runA, hcA, hobs⟩ := hcompA
  have hpostA := sourceExact_post 1 (by decide) reach negParams w
    negParams_fitsRelay negParams_H_pos neg_jointPre.toValidInit runA hcA
  have hdata14 : finalA.mem.cell (negParams.outputDataCell 0 3 0) = .of .nat 14 :=
    hpostA.2.2.1 0 3 0 (by decide)
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp mem_negOut03
  have hcell := congrFun hobs idx
  simp only [observeSharedOutputs, hidx] at hcell
  rw [hdata14, hdata0] at hcell
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hcell
  simp at hnat

theorem skipFwdWait_not_distCrossFrontendEquiv (reach : ShmemReach) (w : CellWrites) :
    ¬ DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
        ⟨reach, negParams, w⟩
        ⟨Bool.true, negParams, skipFwdWaitCfg, w, sharedOutputAddrs negParams⟩
        negInit := by
  rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
  cases hl₁; cases hl₂
  exact skipFwdWait_not_distEquiv reach w hde

/-! ## 3. Negative Control 3: `skipGridWait1Cfg` ≢ Triton-distributed D3 -/

theorem skipGridWait1_not_distEquiv (reach : ShmemReach) (w : CellWrites) :
    ¬ DistEquiv
        (sourceExactSingleLaunch reach negParams w)
        (tsLaunchCfg Bool.true skipGridWait1Cfg negParams w)
        negInit (observeSharedOutputs negParams) := by
  intro heq
  obtain ⟨schedB, finalB, runB, hcB, hdata0, _, _⟩ := skipGridWait1_stale_wrong_output w
  have hcompA :
      CompleteOutput (sourceExactSingleLaunch reach negParams w)
        negInit (observeSharedOutputs negParams)
        (observeSharedOutputs negParams finalB.mem.cell) :=
    (heq _).mpr ⟨schedB, finalB, runB, hcB, rfl⟩
  obtain ⟨schedA, finalA, runA, hcA, hobs⟩ := hcompA
  have hpostA := sourceExact_post 1 (by decide) reach negParams w
    negParams_fitsRelay negParams_H_pos neg_jointPre.toValidInit runA hcA
  have hdata20 : finalA.mem.cell (negParams.outputDataCell 1 0 0) = .of .nat 20 :=
    hpostA.2.2.1 1 0 0 (by decide)
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp mem_negOut10
  have hcell := congrFun hobs idx
  simp only [observeSharedOutputs, hidx] at hcell
  rw [hdata20, hdata0] at hcell
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hcell
  simp at hnat

theorem skipGridWait1_not_distCrossFrontendEquiv (reach : ShmemReach) (w : CellWrites) :
    ¬ DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
        ⟨reach, negParams, w⟩
        ⟨Bool.true, negParams, skipGridWait1Cfg, w, sharedOutputAddrs negParams⟩
        negInit := by
  rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
  cases hl₁; cases hl₂
  exact skipGridWait1_not_distEquiv reach w hde

/-! ## 4. Negative Control 4: Safe/DRF misrouted TileScale launch (`H = 1`) ≢ Triton-distributed D3 (`H = 2`) -/

/-- `tsLaunch Bool.false fixtureParamsWrongH w` is completely `Safe`, `DRF`, `Completes`, and
`CanCompleteFromEveryPrefix` on `fixtureInit`. -/
theorem misrouted_tileScale_safe_and_completes (w : CellWrites) :
    let l := tsLaunch Bool.false fixtureParamsWrongH w
    Safe l fixtureInit ∧ DRF l fixtureInit ∧ Completes l fixtureInit ∧
      CanCompleteFromEveryPrefix l fixtureInit :=
  ⟨ts_safe Bool.false fixtureParamsWrongH w fixtureParamsWrongH_fitsRelay fixtureParamsWrongH_H_pos
     fixtureInit_wrongH_tsPre_false,
   ts_drf Bool.false fixtureParamsWrongH w fixtureParamsWrongH_fitsRelay fixtureParamsWrongH_H_pos
     fixtureInit_wrongH_tsPre_false,
   ts_completes Bool.false fixtureParamsWrongH w fixtureParamsWrongH_fitsRelay fixtureParamsWrongH_H_pos
     fixtureInit_wrongH_tsPre_false,
   ts_canComplete Bool.false fixtureParamsWrongH w fixtureParamsWrongH_fitsRelay fixtureParamsWrongH_H_pos
     fixtureInit_wrongH_tsPre_false⟩

/-- Even though `tsLaunch Bool.false fixtureParamsWrongH w` is safe, race-free, and completes on
`fixtureInit`, it is NOT `DistEquiv` to Triton-distributed D3 (`fixtureParams`, `H = 2`): every
complete misrouted run writes `output[0, 1] = 30`, while every complete D3 run writes `11`. -/
theorem misrouted_not_distEquiv (reach : ShmemReach) (w : CellWrites) :
    ¬ DistEquiv
        (sourceExactSingleLaunch reach fixtureParams w)
        (tsLaunch Bool.false fixtureParamsWrongH w)
        fixtureInit (observeSharedOutputs fixtureParams) := by
  intro heq
  obtain ⟨schedB, finalB, runB, hcB, _⟩ := ts_completes Bool.false fixtureParamsWrongH w
    fixtureParamsWrongH_fitsRelay fixtureParamsWrongH_H_pos fixtureInit_wrongH_tsPre_false
  have hpostB := ts_post Bool.false fixtureParamsWrongH w
    fixtureParamsWrongH_fitsRelay fixtureParamsWrongH_H_pos fixtureInit_wrongH_tsPre_false
    _ _ runB hcB
  have hout30 : finalB.mem.cell (outputCell 0 1) = .of .nat 30 :=
    hpostB.2.2.2.1 2 0 0 (by decide)
  have hcompA :
      CompleteOutput (sourceExactSingleLaunch reach fixtureParams w)
        fixtureInit (observeSharedOutputs fixtureParams)
        (observeSharedOutputs fixtureParams finalB.mem.cell) :=
    (heq _).mpr ⟨schedB, finalB, runB, hcB, rfl⟩
  obtain ⟨schedA, finalA, runA, hcA, hobs⟩ := hcompA
  have hpostA := sourceExact_post 1 (by decide) reach fixtureParams w
    fixtureParams_fitsRelay fixtureParams_H_pos (fixture_jointPre Bool.false).toValidInit runA hcA
  have hout11 : finalA.mem.cell (outputCell 0 1) = .of .nat 11 :=
    hpostA.2.2.1 0 0 1 (by decide)
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp mem_fixtureOut01
  have hcell := congrFun hobs idx
  simp only [observeSharedOutputs, hidx] at hcell
  rw [hout11, hout30] at hcell
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) hcell
  simp at hnat

/-- Even when both sides expose the identical declared output list `sharedOutputAddrs fixtureParams`,
the safe/DRF misrouted TileScale launch fails V2.2 `DistCrossFrontendEquiv`. -/
theorem misrouted_not_distCrossFrontendEquiv (reach : ShmemReach) (w : CellWrites) :
    ¬ DistCrossFrontendEquiv tritonDistD3Projection tileScaleD3Projection
        ⟨reach, fixtureParams, w⟩
        ⟨Bool.false, fixtureParamsWrongH, normalCfg, w, sharedOutputAddrs fixtureParams⟩
        fixtureInit := by
  rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
  cases hl₁; cases hl₂
  exact misrouted_not_distEquiv reach w hde

/-! ## 5. Axiom and trust-assumption pins -/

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

#axiomsClean skipFwdWait_not_distEquiv
/--
info: Trust assumptions used by skipFwdWait_not_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions skipFwdWait_not_distEquiv

#axiomsClean skipFwdWait_not_distCrossFrontendEquiv
/--
info: Trust assumptions used by skipFwdWait_not_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions skipFwdWait_not_distCrossFrontendEquiv

#axiomsClean skipGridWait1_not_distEquiv
/--
info: Trust assumptions used by skipGridWait1_not_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait1_not_distEquiv

#axiomsClean skipGridWait1_not_distCrossFrontendEquiv
/--
info: Trust assumptions used by skipGridWait1_not_distCrossFrontendEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions skipGridWait1_not_distCrossFrontendEquiv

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

end VeriTile.Bench.Equiv.MoeVdev2DOffsetInterNode.Negative
