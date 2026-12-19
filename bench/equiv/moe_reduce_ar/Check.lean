import bench.equiv.moe_reduce_ar.Negative
import bench.tilelang.moe.moe_reduce_ar.Check
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.22 (`#287`): Zero-Binder Concrete Witnesses for `Triton-distributed D5 ≡ TileScale moe_reduce_ar`

Zero-`open private`, zero-binder witnesses exercising:
1. `check_tritonDist_unified_equiv_tileScale_fixture`: V0.1 `DistEquiv`, V2.2
   `DistCrossFrontendEquiv`, `Safe`, `Completes`, and concrete readback `[[13, 19], [13, 19]]`
   on `fixtureRows` for BOTH `persistent = false` and `persistent = true` compiled D5 unified
   launches against TileScale at `.ownRank`.
2. `check_tritonDist_repaired8_agree_tileScale_fixture`: parametric-`reach` bridge connecting
   D5 8-actor `Repaired.repLaunch` (`.ownRank` and `.global`) with TileScale (`.ownRank`),
   reading back `13` and `19` on both ranks.
3. `check_equiv_ar_negatives`: zero-binder invocations of all four negative controls
   (`scopeDowngrade_breaks_safe_crossFrontend`, `wrongPayload_not_crossFrontendEquiv`,
   `missingWait_not_crossFrontendEquiv`, `bf16_reductionOrder_separates`).
-/

namespace VeriTile.Bench.Equiv.MoeReduceAR.Check

open VeriTile VeriTile.Triton VeriTile.Triton.FP VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.MoeReduceAR VeriTile.Bench.TileScale.MoeReduceAR
open VeriTile.Bench.TileScale.MoeReduceAR.Proof.Check

noncomputable section

/-- Shared clean initial state satisfying `SharedUnifiedInit` (both `UnifiedValidInit` and
`ClearedTSFlags`) AND `SharedRepairedInit` (both `ClearedD5Flags` and `ClearedTSFlags`), with
`symm_reduce_buffer` initialized to BF16 `0` (matching `torch.zeros`). -/
def sharedCleanInit : DistState where
  numRanks := 2
  cell p :=
    if p.region = "symm_reduce_buffer" then .of .bf16 (some 0)
    else .of .nat 0
  context a :=
    match a with
    | .cta ⟨0, [0]⟩ | .cta ⟨0, [1]⟩ =>
        ⟨RepairedSourceConsumer.initRegs 0, fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩
    | .cta ⟨1, [0]⟩ | .cta ⟨1, [1]⟩ =>
        ⟨RepairedSourceConsumer.initRegs 1, fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩
    | .thread ⟨0, [2]⟩ 0 0 | .thread ⟨0, [3]⟩ 0 0 | .thread ⟨1, [2]⟩ 0 0 | .thread ⟨1, [3]⟩ 0 0 =>
        ⟨UnifiedCompiled.prodInitRegs, fun _ _ => 0, fun _ => 1⟩
    | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

theorem sharedCleanInit_unified : SharedUnifiedInit sharedCleanInit := by
  refine ⟨⟨rfl, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · intro r p; fin_cases r <;> fin_cases p <;> rfl
  · intro r k; fin_cases r <;> fin_cases k <;> rfl
  · intro r; simp [sharedCleanInit, UnifiedCompiled.cntCell]
  · intro r; simp [sharedCleanInit, RepairedSourceConsumer.gemmDoneCell]
  · intro r; simp [sharedCleanInit, RepairedSourceConsumer.topkDoneCell]
  · exact {
      cntZero := fun r => by simp [sharedCleanInit, Proof.cntAddr]
      flagZero := fun r => by simp [sharedCleanInit, Proof.flagAddr]
      topkDoneZero := fun d src => by simp [sharedCleanInit, Proof.topkDoneAddr] }

theorem sharedCleanInit_repaired : SharedRepairedInit sharedCleanInit := by
  refine ⟨?_, sharedCleanInit_unified.2⟩
  intro r
  exact ⟨by simp [sharedCleanInit, Contract.cntCell],
         by simp [sharedCleanInit, Contract.gemmDoneCell],
         by simp [sharedCleanInit, Contract.topkDoneCell]⟩

/-- Zero-binder concrete witness: Triton-distributed D5 compiled unified launch
(`persistent = false` AND `persistent = true`) and TileScale `moe_reduce_ar` (`.ownRank`)
satisfy `Safe`, `Completes`, `DistEquiv`, `DistCrossFrontendEquiv`, and both produce the exact
all-reduce fixture outputs `[[13, 19], [13, 19]]` in explicit order `sharedRankOrder` /
`Proof.tsSlotOrder`. -/
theorem check_tritonDist_unified_equiv_tileScale_fixture :
    (∀ persistent : Bool,
      Safe (UnifiedCompiled.unifiedLaunch persistent fixtureVals physWrites) sharedCleanInit ∧
      Safe (Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals) sharedCleanInit ∧
      DistEquiv (UnifiedCompiled.unifiedLaunch persistent fixtureVals physWrites)
        (Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals) sharedCleanInit observeSharedOutputs ∧
      DistCrossFrontendEquiv (tritonDistUnifiedProjection persistent physWrites)
        (tileScaleMoEARProjection .sys Bool.true .ownRank physWrites) fixtureVals fixtureVals sharedCleanInit) ∧
    (∃ schedD fD schedTS fTS,
      Run (UnifiedCompiled.unifiedLaunch Bool.false fixtureVals physWrites)
        ((UnifiedCompiled.unifiedLaunch Bool.false fixtureVals physWrites).initial sharedCleanInit) schedD fD ∧
      Complete fD ∧
      Run (Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals)
        ((Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals).initial sharedCleanInit) schedTS fTS ∧
      Complete fTS ∧
      fD.mem.cell (RepairedSourceConsumer.outCell 0 0) = .of .bf16 (some 13) ∧
      fD.mem.cell (RepairedSourceConsumer.outCell 0 1) = .of .bf16 (some 19) ∧
      fD.mem.cell (RepairedSourceConsumer.outCell 1 0) = .of .bf16 (some 13) ∧
      fD.mem.cell (RepairedSourceConsumer.outCell 1 1) = .of .bf16 (some 19) ∧
      (∀ dst col : Fin 2,
        fD.mem.cell (RepairedSourceConsumer.outCell dst.val col.val) =
          fTS.mem.cell (Proof.outAddr dst col))) := by
  refine ⟨fun persistent => ?_, ?_⟩
  · have hB := tritonDist_unified_tileScale_safe_crossFrontend persistent .ownRank physWrites physWrites
      fixtureVals sharedCleanInit sharedCleanInit_unified
    exact ⟨hB.1, hB.2.1, hB.2.2.2.2.2.2.2.1, hB.2.2.2.2.2.2.2.2⟩
  · have hB := tritonDist_unified_tileScale_safe_crossFrontend Bool.false .ownRank physWrites physWrites
      fixtureVals sharedCleanInit sharedCleanInit_unified
    obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := hB.2.2.1
    obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := hB.2.2.2.1
    have hAgree := completed_unified_runs_agree_outputs sharedCleanInit_unified hRunD hDoneD hRunTS hDoneTS
    have hRef : ∀ dst col : Fin 2,
        Reference.output sharedRankOrder (Proof.toRefRows fixtureVals) dst (0, col) =
          (Kernels.fixtureExpected dst col : ℝ) :=
      Kernels.fixture_matches_reference
    refine ⟨schedD, fD, schedTS, fTS, hRunD, hDoneD, hRunTS, hDoneTS, ?_, ?_, ?_, ?_,
      fun dst col => (hAgree dst col).1⟩
    · have h := hAgree 0 0; dsimp only [Fin.val_zero] at h
      rw [h.1, h.2.1, hRef 0 0]; norm_num [Kernels.fixtureExpected]
    · have h := hAgree 0 1; dsimp only [Fin.val_zero, Fin.val_one] at h
      rw [h.1, h.2.1, hRef 0 1]; norm_num [Kernels.fixtureExpected]
    · have h := hAgree 1 0; dsimp only [Fin.val_zero, Fin.val_one] at h
      rw [h.1, h.2.1, hRef 1 0]; norm_num [Kernels.fixtureExpected]
    · have h := hAgree 1 1; dsimp only [Fin.val_one] at h
      rw [h.1, h.2.1, hRef 1 1]; norm_num [Kernels.fixtureExpected]

/-- Zero-binder concrete witness bridging D5 8-actor `Repaired.repLaunch` (`.ownRank`) and
TileScale (`.ownRank`) under real-value `DistEquiv` and reading back `13` and `19` on both ranks. -/
theorem check_tritonDist_repaired8_agree_tileScale_fixture :
    DistEquiv (Repaired.repLaunch fixtureVals .ownRank physWrites)
      (Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals) sharedCleanInit observeSharedReals ∧
    (∃ schedD fD schedTS fTS,
      Run (Repaired.repLaunch fixtureVals .ownRank physWrites)
        ((Repaired.repLaunch fixtureVals .ownRank physWrites).initial sharedCleanInit) schedD fD ∧
      Complete fD ∧
      Run (Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals)
        ((Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals).initial sharedCleanInit) schedTS fTS ∧
      Complete fTS ∧
      Contract.readReal (fD.mem.cell (Contract.outCell 0 0)) = 13 ∧
      bf16RealVal (fTS.mem.cell (Proof.outAddr 0 0)) = 13 ∧
      Contract.readReal (fD.mem.cell (Contract.outCell 0 1)) = 19 ∧
      bf16RealVal (fTS.mem.cell (Proof.outAddr 0 1)) = 19 ∧
      Contract.readReal (fD.mem.cell (Contract.outCell 1 0)) = 13 ∧
      bf16RealVal (fTS.mem.cell (Proof.outAddr 1 0)) = 13 ∧
      Contract.readReal (fD.mem.cell (Contract.outCell 1 1)) = 19 ∧
      bf16RealVal (fTS.mem.cell (Proof.outAddr 1 1)) = 19) := by
  have hR := tritonDist_repaired8_agree_with_tileScale .ownRank .ownRank physWrites physWrites
    fixtureVals sharedCleanInit sharedCleanInit_repaired
  obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := hR.2.2.1
  obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := hR.2.2.2.1
  have hAgree := hR.2.2.2.2.2.2.2 schedD fD schedTS fTS hRunD hDoneD hRunTS hDoneTS
  have hRef : ∀ dst col : Fin 2,
      Reference.output sharedRankOrder (Proof.toRefRows fixtureVals) dst (0, col) =
        (Kernels.fixtureExpected dst col : ℝ) :=
    Kernels.fixture_matches_reference
  refine ⟨hR.2.2.2.2.2.2.1, schedD, fD, schedTS, fTS, hRunD, hDoneD, hRunTS, hDoneTS,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hAgree 0 0; dsimp only [Fin.val_zero] at h
    rw [h.1, h.2, hRef 0 0]; norm_num [Kernels.fixtureExpected]
  · rw [(hAgree 0 0).2, hRef 0 0]; norm_num [Kernels.fixtureExpected]
  · have h := hAgree 0 1; dsimp only [Fin.val_zero, Fin.val_one] at h
    rw [h.1, h.2, hRef 0 1]; norm_num [Kernels.fixtureExpected]
  · rw [(hAgree 0 1).2, hRef 0 1]; norm_num [Kernels.fixtureExpected]
  · have h := hAgree 1 0; dsimp only [Fin.val_zero, Fin.val_one] at h
    rw [h.1, h.2, hRef 1 0]; norm_num [Kernels.fixtureExpected]
  · rw [(hAgree 1 0).2, hRef 1 0]; norm_num [Kernels.fixtureExpected]
  · have h := hAgree 1 1; dsimp only [Fin.val_one] at h
    rw [h.1, h.2, hRef 1 1]; norm_num [Kernels.fixtureExpected]
  · rw [(hAgree 1 1).2, hRef 1 1]; norm_num [Kernels.fixtureExpected]

/-- Zero-binder concrete witness invoking all four negative controls on `fixtureVals` / `sharedCleanInit`. -/
theorem check_equiv_ar_negatives :
    (scopeConsistent .ownRank (Proof.tsReliances .gpu .gpu) = Bool.false ∧
      ¬ DRF (Proof.tsLaunch .gpu Bool.true .ownRank physWrites fixtureVals) sharedCleanInit ∧
      ¬ (Safe (UnifiedCompiled.unifiedLaunch Bool.false fixtureVals physWrites) sharedCleanInit ∧
         Safe (Proof.tsLaunch .gpu Bool.true .ownRank physWrites fixtureVals) sharedCleanInit ∧
         DistCrossFrontendEquiv (tritonDistUnifiedProjection Bool.false physWrites)
           (tileScaleMoEARProjection .gpu Bool.true .ownRank physWrites)
           fixtureVals fixtureVals sharedCleanInit)) ∧
    ¬ DistCrossFrontendEquiv (tritonDistUnifiedProjection Bool.false physWrites)
        (tileScaleMoEARProjection .sys Bool.true .ownRank physWrites)
        fixtureVals (droppedPeerVals fixtureVals) sharedCleanInit ∧
    ¬ DistCrossFrontendEquiv (tritonDistUnifiedProjection Bool.false physWrites)
        (tileScaleNoWaitProjection .ownRank physWrites)
        fixtureVals fixtureVals sharedCleanInit ∧
    (let w256 := FP.round .bf16 .ieeeValue (256 : Rat) Bool.false
     let w1 := FP.round .bf16 .ieeeValue (1 : Rat) Bool.false
     FP.add .ieeeValue (FP.add .ieeeValue w256 w1) w1 ≠
       FP.add .ieeeValue w256 (FP.add .ieeeValue w1 w1)) := by
  refine ⟨scopeDowngrade_breaks_safe_crossFrontend Bool.false .ownRank physWrites physWrites
      fixtureVals sharedCleanInit sharedCleanInit_unified, ?_, ?_,
    bf16_reductionOrder_separates.2.2⟩
  · apply wrongPayload_not_crossFrontendEquiv Bool.false .ownRank physWrites physWrites
      fixtureVals sharedCleanInit sharedCleanInit_unified
    norm_num [fixtureVals, Kernels.fixtureRows]
  · apply missingWait_not_crossFrontendEquiv Bool.false .ownRank physWrites physWrites
      fixtureVals sharedCleanInit sharedCleanInit_unified
    · intro col; simp [sharedCleanInit, Proof.reduceAddr]
    · norm_num [fixtureVals, Kernels.fixtureRows]

#axiomsClean check_tritonDist_unified_equiv_tileScale_fixture
#axiomsClean check_tritonDist_repaired8_agree_tileScale_fixture
#axiomsClean check_equiv_ar_negatives

/--
info: Trust assumptions used by check_tritonDist_unified_equiv_tileScale_fixture:
  none
-/
#guard_msgs in
#print_trust_assumptions check_tritonDist_unified_equiv_tileScale_fixture

/--
info: Trust assumptions used by check_tritonDist_repaired8_agree_tileScale_fixture:
  none
-/
#guard_msgs in
#print_trust_assumptions check_tritonDist_repaired8_agree_tileScale_fixture

/--
info: Trust assumptions used by check_equiv_ar_negatives:
  none
-/
#guard_msgs in
#print_trust_assumptions check_equiv_ar_negatives

end
end VeriTile.Bench.Equiv.MoeReduceAR.Check
