import bench.nanogpt.attention.triton.Backward.GenericConcreteBridge
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Client tests for `#1971` / `#1286` item 3 (`GenericConcreteBridge`):
one non-vacuous nonzero concrete instance per bridge corollary (rows 122–126,
147, 148, 150, 152, 154), using public API only.

Each client invokes the matching `GenericConcreteBridge.row*_generic_bridge`
corollary, constructs a concrete `ProgramRun` family from physical inputs,
checks a nonzero all-schedule `dQ` sum, checks nonzero concrete owner `dK`/`dV`
readback and byte-for-byte peer preservation, and verifies `Bd = 2 > D = 1`
padded columns on rows 152 and 154. Every client is pinned with `#axiomsClean`
and `#guard_msgs in #print_trust_assumptions` (`none`). -/

namespace VeriTile.Tests.BackwardGenericConcreteBridge

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward VeriTile.Examples.FA1Score
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors Inputs rowOff blockOff distinct)
open VeriTile.Bench.NanoGPT.Attention.MaskedEvents
  (MaskedRegions MaskedInputs partialMask sampleQ sampleK sampleV sampleDO sampleLSE
   sampleRegions sampleTensors sampleState sample_inputs)
open VeriTile.Bench.NanoGPT.Attention.BoundaryInputEvents (BoundaryInputs)
open VeriTile.Bench.NanoGPT.Attention.ScoreVariantConcreteEvents
  (ScoreVariantRegions ScoreVariantInputs
   scoreVariantKernel alibiKernel slidingWindowKernel softcapKernel alibiSlidingSoftcapKernel
   stdRegions svRegions ones21 k12 k01 v01
   svMask svScore svScoreGrad svLSE svTensors svState
   alibiLSE alibiTensors alibiState
   swLSE swTensors swState
   softcapLSE softcapTensors softcapState
   combLSE combTensors combState)
open VeriTile.Bench.NanoGPT.Attention.GenericConcreteBridge
open scoped BigOperators

/-! ## Local public client fixtures -/

private theorem stdRegions_distinct : distinct stdRegions := by
  unfold distinct stdRegions; decide

private theorem svRegions_distinct : svRegions.distinct := by
  unfold ScoreVariantRegions.distinct svRegions stdRegions; decide

private theorem maskedRegions_distinct : sampleRegions.distinct := by
  unfold MaskedRegions.distinct sampleRegions; decide

private theorem tanh_one_pos : 0 < Real.tanh 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq]
  have h1 : Real.exp (-1) < Real.exp 1 := Real.exp_lt_exp.mpr (by norm_num)
  exact div_pos (by linarith) (Real.cosh_pos 1)

private theorem tanh_one_sq_lt_one : (Real.tanh 1) ^ 2 < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_pow, div_lt_one (by positivity)]
  have hc := Real.cosh_sq_sub_sinh_sq 1
  linarith

private def bQ : TileIndex [1, 1] → ℝ := fun _ => 1
private def bKV : TileIndex [1 * 2, 1] → ℝ := fun a => if a.1.val = 0 then 0 else 1
private noncomputable def bLSE : Fin 1 → ℝ := fun _ => Real.log (1 + Real.exp 1)
private def bRow0 : TileIndex [2, 1] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def bRow1 : TileIndex [2, 1] := (⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit)

private noncomputable def bInit : BlockState where
  mem r o :=
    if r = "Q" ∨ r = "dO" then MemCell.real 1
    else if r = "K" ∨ r = "V" then MemCell.real (if o = 0 then 0 else 1)
    else if r = "LSE" then MemCell.real (Real.log (1 + Real.exp 1))
    else MemCell.real 0
  regs _ _ _ := none
  pids _ := 0
  numPids _ := 1
  undef _ _ := 0

private theorem bInit_inputs : BoundaryInputs stdRegions bQ bKV bKV bQ bLSE bInit := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d; rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d; rfl
  · rintro ⟨i, u⟩; fin_cases i; rfl

private def onesQ : TileIndex [1, 1] → ℝ := fun _ => 1
private def onesKV : TileIndex [1 * 2, 1] → ℝ := fun _ => 1
private def zeroLSE : Fin 1 → ℝ := fun _ => 0

private def onesInit : BlockState where
  mem r _ :=
    if r = "Q" ∨ r = "K" ∨ r = "V" ∨ r = "dO" then MemCell.real 1
    else MemCell.real 0
  regs _ _ _ := none
  pids _ := 0
  numPids _ := 1
  undef _ _ := 0

private theorem onesInit_inputs :
    BoundaryInputs stdRegions onesQ onesKV onesKV onesQ zeroLSE onesInit := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d; rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i; fin_cases d; rfl
  · rintro ⟨i, u⟩; fin_cases i; rfl

private def bdCell00 : TileIndex [2, 2] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def bdCell01 : TileIndex [2, 2] := (⟨0, by decide⟩, ⟨1, by decide⟩, PUnit.unit)
private def bdCell10 : TileIndex [2, 2] := (⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def blkCell00 : TileIndex [1, 2] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
private def blkCell01 : TileIndex [1, 2] := (⟨0, by decide⟩, ⟨1, by decide⟩, PUnit.unit)
private def blkCell1D : TileIndex [1, 1] := (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit)

private theorem sv_inputs :
    ScoreVariantInputs svRegions svMask svScore svScoreGrad svTensors svState := by
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, svMask]
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, svScore]
  · intro i j; fin_cases i <;> fin_cases j <;>
      simp [svRegions, svState, BlockState.readMem, MemCell.real, MemCell.readAs_of_same, svScoreGrad]

private theorem alibi_inputs : Inputs stdRegions alibiTensors alibiState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

private theorem sw_inputs : Inputs stdRegions swTensors swState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

private theorem softcap_inputs : Inputs stdRegions softcapTensors softcapState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

private theorem comb_inputs : Inputs stdRegions combTensors combState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨j, d, u⟩; fin_cases j <;> fin_cases d <;> rfl
  · rintro ⟨i, d, u⟩; fin_cases i <;> fin_cases d <;> rfl
  · rintro ⟨i, u⟩; fin_cases i <;> rfl

/-! ## Row 147 nonzero client instance -/

theorem row147_bridge_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (VeriTile.Bench.NanoGPT.Attention.MaskedEvents.kernel sampleRegions
          sampleTensors) (tokenGrid 2) sampleState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        sampleState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) = 0 ∧
        sampleState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) =
          Real.exp 1 / (1 + Real.exp 1) ^ 2 ∧
        0 < sampleState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1)) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
      owner0.readMem "dV" 0 = 1 / (1 + Real.exp 1) ∧
      peer1.mem "dK" 0 = sampleState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = sampleState.mem "dV" 0 := by
  classical
  have h := row147_masked_generic_bridge sampleRegions partialMask sampleTensors sampleState
    sample_inputs maskedRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have hpos : 0 < Real.exp 1 + Real.exp 2 := by positivity
  have hexp2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
  have hpos1 : 0 < 1 + Real.exp 1 := by positivity
  have hposE : 0 < Real.exp 1 := Real.exp_pos 1
  have hposDQ : 0 < Real.exp 1 / (1 + Real.exp 1) ^ 2 := by positivity
  have hdQ0 : (attentionBackwardRealMasked partialMask sampleQ sampleK sampleV sampleDO sampleLSE 1).dQ
      (0, 0, PUnit.unit) = 0 := by
    norm_num [attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked,
      probability, dP, StreamingAccumulator.scaledScore, partialMask, sampleQ, sampleK, sampleV,
      sampleDO, sampleLSE, Fin.sum_univ_two]
  have hdQ1 : (attentionBackwardRealMasked partialMask sampleQ sampleK sampleV sampleDO sampleLSE 1).dQ
      (1, 0, PUnit.unit) = Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
    norm_num [attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked,
      probability, dP, StreamingAccumulator.scaledScore, partialMask, sampleQ, sampleK, sampleV,
      sampleDO, sampleLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp; ring
  have hdK0 : (attentionBackwardRealMasked partialMask sampleQ sampleK sampleV sampleDO sampleLSE 1).dK
      (0, 0, PUnit.unit) = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) := by
    norm_num [attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked,
      probability, dP, StreamingAccumulator.scaledScore, partialMask, sampleQ, sampleK, sampleV,
      sampleDO, sampleLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp
  have hdV0 : (attentionBackwardRealMasked partialMask sampleQ sampleK sampleV sampleDO sampleLSE 1).dV
      (0, 0, PUnit.unit) = 1 / (1 + Real.exp 1) := by
    norm_num [attentionBackwardRealMasked, probabilityMasked, probability,
      StreamingAccumulator.scaledScore, partialMask, sampleQ, sampleK, sampleDO, sampleLSE,
      Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp
  have howner := hruns.2 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · have h0' : sampleState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) = 0 := by
      simpa [sampleRegions, rowOff, Offset.rowMajor2D, Offset.strided, sampleTensors] using
        (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
    have h1' : sampleState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) =
        Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
      simpa [sampleRegions, rowOff, Offset.rowMajor2D, Offset.strided, sampleTensors] using
        (hruns.1 sched hperm (1, 0, PUnit.unit)).trans hdQ1
    exact ⟨h0', h1', h1' ▸ hposDQ⟩
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, sampleTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hdK0
  · simpa [sampleRegions, blockOff, Offset.rowMajor2D, Offset.strided, sampleTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hdV0

/-! ## Row 148 nonzero client instance -/

theorem row148_bridge_nonzero :
    let k := (fa1BackwardAtomicDQBoundaryKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 1 2 0 1).toAlgKernel
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k (tokenGrid 2) bInit i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        bInit.readMem "dQ" (rowOff bRow0) + sched.atomicAddRealSum ("dQ", rowOff bRow0) =
          Real.exp 1 / (1 + Real.exp 1) ^ 2 ∧
        0 < bInit.readMem "dQ" (rowOff bRow0) + sched.atomicAddRealSum ("dQ", rowOff bRow0) ∧
        bInit.readMem "dQ" (rowOff bRow1) + sched.atomicAddRealSum ("dQ", rowOff bRow1) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
      owner0.readMem "dV" 0 = 1 / (1 + Real.exp 1) ∧
      peer1.mem "dK" 0 = bInit.mem "dK" 0 ∧
      peer1.mem "dV" 0 = bInit.mem "dV" 0 := by
  classical
  have h := row148_boundary_generic_bridge (M := 2) stdRegions 0 1 bInit bQ bKV bKV bQ bLSE
    bInit_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have hpos : (0 : ℝ) < 1 + Real.exp 1 := by positivity
  have hposDQ : 0 < Real.exp 1 / (1 + Real.exp 1) ^ 2 := by positivity
  have hexp_sub1 : Real.exp (1 - Real.log (1 + Real.exp 1)) = Real.exp 1 / (1 + Real.exp 1) := by
    rw [Real.exp_sub, Real.exp_log hpos]
  have hRow0Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dQ bRow0 =
      Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      bQ, bKV, bLSE, bRow0, Fin.sum_univ_two, hexp_sub1]
    field_simp; ring
  have hRow1Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dQ bRow1 = 0 := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      probabilityMasked, queryBoundaryVisible, bRow1]
  have hDK0Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dK (0, 0, PUnit.unit) =
      -(Real.exp 1 / (1 + Real.exp 1) ^ 2) := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      bQ, bKV, bLSE, Fin.sum_univ_two, Real.exp_neg, Real.exp_log hpos, hexp_sub1]
    field_simp
  have hDV0Eq : (attentionBackwardRealBoundary (M := 2) 0 bQ bKV bKV bQ bLSE 1).dV (0, 0, PUnit.unit) =
      1 / (1 + Real.exp 1) := by
    simp [attentionBackwardRealBoundary, attentionBackwardRealMasked,
      probabilityMasked, probability, StreamingAccumulator.scaledScore,
      queryBoundaryVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      bQ, bKV, bLSE, Fin.sum_univ_two, Real.exp_neg, Real.exp_log hpos]
  have howner := hruns.2 ((gridEquiv 2).symm 0) blkCell1D
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · have h0' : bInit.readMem "dQ" (rowOff bRow0) + sched.atomicAddRealSum ("dQ", rowOff bRow0) =
        Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
      simpa [stdRegions] using (hruns.1 sched hperm bRow0).trans hRow0Eq
    have h1' : bInit.readMem "dQ" (rowOff bRow1) + sched.atomicAddRealSum ("dQ", rowOff bRow1) = 0 := by
      simpa [stdRegions] using (hruns.1 sched hperm bRow1).trans hRow1Eq
    exact ⟨h0', h0' ▸ hposDQ, h1'⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell1D,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hDK0Eq
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell1D,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hDV0Eq

/-! ## Row 150 nonzero client instance -/

theorem row150_bridge_nonzero :
    let k := (fa1BackwardAtomicDQCausalBoundaryKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 1 2 0 1).toAlgKernel
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k (tokenGrid 2) onesInit i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        onesInit.readMem "dQ" (rowOff bRow0) + sched.atomicAddRealSum ("dQ", rowOff bRow0) =
          Real.exp 1 * (1 - Real.exp 1) ∧
        onesInit.readMem "dQ" (rowOff bRow0) + sched.atomicAddRealSum ("dQ", rowOff bRow0) ≠ 0 ∧
        onesInit.readMem "dQ" (rowOff bRow1) + sched.atomicAddRealSum ("dQ", rowOff bRow1) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = Real.exp 1 * (1 - Real.exp 1) ∧
      owner0.readMem "dV" 0 = Real.exp 1 ∧
      peer1.mem "dK" 0 = onesInit.mem "dK" 0 ∧
      peer1.mem "dV" 0 = onesInit.mem "dV" 0 := by
  classical
  have h := row150_causalBoundary_generic_bridge (M := 2) stdRegions 0 1 onesInit
    onesQ onesKV onesKV onesQ zeroLSE onesInit_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have hne : Real.exp 1 * (1 - Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  have hRow0Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bRow0 =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      onesQ, onesKV, zeroLSE, bRow0, Fin.sum_univ_two]
  have hRow1Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bRow1 = 0 := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
      probabilityMasked, queryBoundaryCausalVisible, bRow1]
  have hDK0Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 0, PUnit.unit) =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked, dSMasked,
      rowCorrectionMasked, probabilityMasked, probability, dP, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      onesQ, onesKV, zeroLSE, Fin.sum_univ_two]
  have hDV0Eq : (attentionBackwardRealCausalBoundary (M := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 0, PUnit.unit) =
      Real.exp 1 := by
    simp [attentionBackwardRealCausalBoundary, attentionBackwardRealMasked,
      probabilityMasked, probability, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      onesQ, onesKV, zeroLSE, Fin.sum_univ_two]
  have howner := hruns.2 ((gridEquiv 2).symm 0) blkCell1D
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · have h0' : onesInit.readMem "dQ" (rowOff bRow0) + sched.atomicAddRealSum ("dQ", rowOff bRow0) =
        Real.exp 1 * (1 - Real.exp 1) := by
      simpa [stdRegions] using (hruns.1 sched hperm bRow0).trans hRow0Eq
    have h1' : onesInit.readMem "dQ" (rowOff bRow1) + sched.atomicAddRealSum ("dQ", rowOff bRow1) = 0 := by
      simpa [stdRegions] using (hruns.1 sched hperm bRow1).trans hRow1Eq
    exact ⟨h0', h0' ▸ hne, h1'⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell1D,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hDK0Eq
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell1D,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hDV0Eq

/-! ## Row 152 nonzero client instance (`Bd = 2 > D = 1`) -/

theorem row152_bridge_nonzero :
    let k := (fa1BackwardAtomicDQBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 2 1 2 0 1).toAlgKernel
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k (tokenGrid 2) onesInit i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        onesInit.readMem "dQ" (rowOff bdCell00) + sched.atomicAddRealSum ("dQ", rowOff bdCell00) =
          2 * Real.exp 1 * (1 - 2 * Real.exp 1) ∧
        onesInit.readMem "dQ" (rowOff bdCell00) + sched.atomicAddRealSum ("dQ", rowOff bdCell00) ≠ 0 ∧
        onesInit.readMem "dQ" (rowOff bdCell01) + sched.atomicAddRealSum ("dQ", rowOff bdCell01) = 0 ∧
        onesInit.readMem "dQ" (rowOff bdCell10) + sched.atomicAddRealSum ("dQ", rowOff bdCell10) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = Real.exp 1 * (1 - 2 * Real.exp 1) ∧
      owner0.readMem "dK" 1 = 0 ∧
      owner0.readMem "dV" 0 = Real.exp 1 ∧
      owner0.readMem "dV" 1 = 0 ∧
      peer1.mem "dK" 0 = onesInit.mem "dK" 0 ∧
      peer1.mem "dV" 0 = onesInit.mem "dV" 0 := by
  classical
  have h := row152_boundaryD_generic_bridge (Bd := 2) (M := 2) stdRegions 0 1 onesInit
    onesQ onesKV onesKV onesQ zeroLSE onesInit_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have hne : 2 * Real.exp 1 * (1 - 2 * Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  have h00Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell00 =
      2 * Real.exp 1 * (1 - 2 * Real.exp 1) := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, rowCorrectionMasked, probabilityMasked, probability, dP,
      StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
      boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, bdCell00]
    ring
  have h01Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell01 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      Examples.padHeadD, bdCell01]
  have h10Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell10 = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, probabilityMasked, queryBoundaryVisible, bdCell10]
  have hDK00Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 0, PUnit.unit) =
      Real.exp 1 * (1 - 2 * Real.exp 1) := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      dSMasked, rowCorrectionMasked, probabilityMasked, probability, dP,
      StreamingAccumulator.scaledScore, queryBoundaryVisible, boundaryQBlock, boundaryDOBlock,
      boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE]
  have hDK01Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 1, PUnit.unit) = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      boundaryQBlock, Examples.padHeadD]
  have hDV00Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 0, PUnit.unit) =
      Real.exp 1 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      probabilityMasked, probability, StreamingAccumulator.scaledScore, queryBoundaryVisible,
      boundaryQBlock, boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE]
  have hDV01Eq : (attentionBackwardRealBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 1, PUnit.unit) = 0 := by
    simp [attentionBackwardRealBoundaryD, attentionBackwardRealBoundary, attentionBackwardRealMasked,
      boundaryDOBlock, Examples.padHeadD]
  have howner0 := hruns.2 ((gridEquiv 2).symm 0) blkCell00
  have howner1 := hruns.2 ((gridEquiv 2).symm 0) blkCell01
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner0.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · have h00' : onesInit.readMem "dQ" (rowOff bdCell00) + sched.atomicAddRealSum ("dQ", rowOff bdCell00) =
        2 * Real.exp 1 * (1 - 2 * Real.exp 1) := by
      simpa [stdRegions] using (hruns.1 sched hperm bdCell00).trans h00Eq
    have h01' : onesInit.readMem "dQ" (rowOff bdCell01) + sched.atomicAddRealSum ("dQ", rowOff bdCell01) = 0 := by
      simpa [stdRegions] using (hruns.1 sched hperm bdCell01).trans h01Eq
    have h10' : onesInit.readMem "dQ" (rowOff bdCell10) + sched.atomicAddRealSum ("dQ", rowOff bdCell10) = 0 := by
      simpa [stdRegions] using (hruns.1 sched hperm bdCell10).trans h10Eq
    exact ⟨h00', h00' ▸ hne, h01', h10'⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell00,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner0.1.trans hDK00Eq
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell01,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner1.1.trans hDK01Eq
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell00,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner0.2.1.trans hDV00Eq
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell01,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner1.2.1.trans hDV01Eq

/-! ## Row 154 nonzero client instance (`Bd = 2 > D = 1`) -/

theorem row154_bridge_nonzero :
    let k := (fa1BackwardAtomicDQCausalBoundaryDKernel "Q" "K" "V" "dO" "LSE" "dQ" "dK" "dV"
      1 2 1 2 1 2 0 1).toAlgKernel
    ∃ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun k (tokenGrid 2) onesInit i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        onesInit.readMem "dQ" (rowOff bdCell00) + sched.atomicAddRealSum ("dQ", rowOff bdCell00) =
          Real.exp 1 * (1 - Real.exp 1) ∧
        onesInit.readMem "dQ" (rowOff bdCell00) + sched.atomicAddRealSum ("dQ", rowOff bdCell00) ≠ 0 ∧
        onesInit.readMem "dQ" (rowOff bdCell01) + sched.atomicAddRealSum ("dQ", rowOff bdCell01) = 0 ∧
        onesInit.readMem "dQ" (rowOff bdCell10) + sched.atomicAddRealSum ("dQ", rowOff bdCell10) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = Real.exp 1 * (1 - Real.exp 1) ∧
      owner0.readMem "dK" 1 = 0 ∧
      owner0.readMem "dV" 0 = Real.exp 1 ∧
      owner0.readMem "dV" 1 = 0 ∧
      peer1.mem "dK" 0 = onesInit.mem "dK" 0 ∧
      peer1.mem "dV" 0 = onesInit.mem "dV" 0 := by
  classical
  have h := row154_causalBoundaryD_generic_bridge (Bd := 2) (M := 2) stdRegions 0 1 onesInit
    onesQ onesKV onesKV onesQ zeroLSE onesInit_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have hne : Real.exp 1 * (1 - Real.exp 1) ≠ 0 := by
    have hgt : (1 : ℝ) < Real.exp 1 := Real.one_lt_exp_iff.mpr one_pos
    nlinarith
  have h00Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell00 =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
      dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
      boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, bdCell00,
      Fin.sum_univ_two]
  have h01Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell01 = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, Examples.padHeadD, bdCell01]
  have h10Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dQ bdCell10 = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, probabilityMasked, queryBoundaryCausalVisible, bdCell10]
  have hDK00Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 0, PUnit.unit) =
      Real.exp 1 * (1 - Real.exp 1) := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, dSMasked, rowCorrectionMasked, probabilityMasked, probability,
      dP, StreamingAccumulator.scaledScore, queryBoundaryCausalVisible, boundaryQBlock,
      boundaryDOBlock, boundaryLSEBlock, Examples.padHeadD, onesQ, onesKV, zeroLSE, Fin.sum_univ_two]
  have hDK01Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dK (0, 1, PUnit.unit) = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, boundaryQBlock, Examples.padHeadD]
  have hDV00Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 0, PUnit.unit) =
      Real.exp 1 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, probabilityMasked, probability, StreamingAccumulator.scaledScore,
      queryBoundaryCausalVisible, boundaryQBlock, boundaryDOBlock, boundaryLSEBlock,
      Examples.padHeadD, onesQ, onesKV, zeroLSE, Fin.sum_univ_two]
  have hDV01Eq : (attentionBackwardRealCausalBoundaryD (M := 2) (Bd := 2) 0 onesQ onesKV onesKV onesQ zeroLSE 1).dV (0, 1, PUnit.unit) = 0 := by
    simp [attentionBackwardRealCausalBoundaryD, attentionBackwardRealCausalBoundary,
      attentionBackwardRealMasked, boundaryDOBlock, Examples.padHeadD]
  have howner0 := hruns.2 ((gridEquiv 2).symm 0) blkCell00
  have howner1 := hruns.2 ((gridEquiv 2).symm 0) blkCell01
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner0.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · have h00' : onesInit.readMem "dQ" (rowOff bdCell00) + sched.atomicAddRealSum ("dQ", rowOff bdCell00) =
        Real.exp 1 * (1 - Real.exp 1) := by
      simpa [stdRegions] using (hruns.1 sched hperm bdCell00).trans h00Eq
    have h01' : onesInit.readMem "dQ" (rowOff bdCell01) + sched.atomicAddRealSum ("dQ", rowOff bdCell01) = 0 := by
      simpa [stdRegions] using (hruns.1 sched hperm bdCell01).trans h01Eq
    have h10' : onesInit.readMem "dQ" (rowOff bdCell10) + sched.atomicAddRealSum ("dQ", rowOff bdCell10) = 0 := by
      simpa [stdRegions] using (hruns.1 sched hperm bdCell10).trans h10Eq
    exact ⟨h00', h00' ▸ hne, h01', h10'⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell00,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner0.1.trans hDK00Eq
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell01,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner1.1.trans hDK01Eq
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell00,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner0.2.1.trans hDV00Eq
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, blkCell01,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner1.2.1.trans hDV01Eq

/-! ## Row 122 nonzero client instance -/

theorem row122_bridge_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (scoreVariantKernel svRegions svTensors) (tokenGrid 2) svState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        svState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) = 0 ∧
        svState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = (1 : ℝ) / 2) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(1 : ℝ) / 4 ∧
      owner0.readMem "dV" 0 = (1 : ℝ) / 2 ∧
      peer1.mem "dK" 0 = svState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = svState.mem "dV" 0 := by
  classical
  have h := row122_scoreVariant_generic_bridge svRegions svMask svScore svScoreGrad
    svTensors svState sv_inputs svRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hdQ0 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dQ (0, 0, PUnit.unit) = 0 := by
    norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, svMask, svScore, svScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two]
  have hdQ1 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dQ (1, 0, PUnit.unit) = (1 : ℝ) / 2 := by
    norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, svMask, svScore, svScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two,
      Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  have hdK0 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dK (0, 0, PUnit.unit) = -(1 : ℝ) / 4 := by
    norm_num [attentionBackwardRealScoreVariant, dSScore, rowCorrectionScore, probabilityScore,
      dPScore, svMask, svScore, svScoreGrad, ones21, v01, svLSE, Fin.sum_univ_two,
      Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  have hdV0 : (attentionBackwardRealScoreVariant svMask svScore svScoreGrad
      ones21 ones21 v01 ones21 svLSE 1).dV (0, 0, PUnit.unit) = (1 : ℝ) / 2 := by
    norm_num [attentionBackwardRealScoreVariant, probabilityScore,
      svMask, svScore, ones21, svLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_neg, Real.exp_log h2pos]
  have howner := hruns.2 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ⟨?_, ?_⟩, ?_, ?_, hpeer.1, hpeer.2⟩
  · simpa [svRegions, stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, svTensors] using
      (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
  · simpa [svRegions, stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, svTensors] using
      (hruns.1 sched hperm (1, 0, PUnit.unit)).trans hdQ1
  · simpa [svRegions, stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, svTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hdK0
  · simpa [svRegions, stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, svTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hdV0

/-! ## Row 123 nonzero client instance -/

theorem row123_bridge_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (alibiKernel stdRegions 0 1 alibiTensors) (tokenGrid 2) alibiState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        alibiState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) = (1 : ℝ) / 4) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(1 : ℝ) / 4 - Real.exp 2 / (1 + Real.exp 2) ^ 2 ∧
      owner0.readMem "dV" 0 = (1 : ℝ) / 2 + 1 / (1 + Real.exp 2) ∧
      peer1.mem "dK" 0 = alibiState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = alibiState.mem "dV" 0 := by
  classical
  have h := row123_alibi_generic_bridge stdRegions 0 1 alibiTensors alibiState
    alibi_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have h1e2pos : 0 < 1 + Real.exp 2 := by positivity
  have hexp : Real.exp (1 - (1 + Real.log 2)) = (1 : ℝ) / 2 := by
    rw [show (1 : ℝ) - (1 + Real.log 2) = -Real.log 2 by ring, Real.exp_neg, Real.exp_log h2pos]
    ring
  have hdQ0 : (attentionBackwardRealAlibi 0 1 ones21 k12 v01 ones21 alibiLSE 1).dQ
      (0, 0, PUnit.unit) = (1 : ℝ) / 4 := by
    simp only [attentionBackwardRealAlibi, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, natAbsDiff, unitScoreGrad,
      ones21, k12, v01, alibiLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [hexp, Real.exp_neg, Real.exp_log h2pos]
  have hdK0 : (attentionBackwardRealAlibi 0 1 ones21 k12 v01 ones21 alibiLSE 1).dK
      (0, 0, PUnit.unit) = -(1 : ℝ) / 4 - Real.exp 2 / (1 + Real.exp 2) ^ 2 := by
    simp only [attentionBackwardRealAlibi, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, natAbsDiff, unitScoreGrad,
      ones21, k12, v01, alibiLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [hexp, Real.exp_sub, Real.exp_neg, Real.exp_log h2pos, Real.exp_log h1e2pos]
    field_simp; ring
  have hdV0 : (attentionBackwardRealAlibi 0 1 ones21 k12 v01 ones21 alibiLSE 1).dV
      (0, 0, PUnit.unit) = (1 : ℝ) / 2 + 1 / (1 + Real.exp 2) := by
    simp only [attentionBackwardRealAlibi, attentionBackwardRealScoreVariant, probabilityScore,
      allVisible, alibiScore, dotScore, StreamingAccumulator.scaledScore, alibiBias, natAbsDiff,
      ones21, k12, alibiLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [hexp, Real.exp_sub, Real.exp_neg, Real.exp_log h2pos, Real.exp_log h1e2pos]
  have howner := hruns.2 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, alibiTensors] using
      (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, alibiTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hdK0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, alibiTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hdV0

/-! ## Row 124 nonzero client instance -/

theorem row124_bridge_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (slidingWindowKernel stdRegions 1 2 swTensors) (tokenGrid 2) swState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        swState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
          Real.exp 1 / (1 + Real.exp 1) ^ 2 ∧
        0 < swState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) ∧
        swState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = 0) ∧
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) ∧
      owner0.readMem "dV" 0 = 1 / (1 + Real.exp 1) ∧
      peer1.mem "dK" 0 = swState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = swState.mem "dV" 0 := by
  classical
  have h := row124_slidingWindow_generic_bridge stdRegions 1 2 swTensors swState
    sw_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  have hpos : 0 < Real.exp 1 + Real.exp 2 := by positivity
  have hexp2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
  have hpos1 : 0 < 1 + Real.exp 1 := by positivity
  have hposE : 0 < Real.exp 1 := Real.exp_pos 1
  have hposDQ : 0 < Real.exp 1 / (1 + Real.exp 1) ^ 2 := by positivity
  have hdQ0 : (attentionBackwardRealSlidingWindow 1 2 ones21 k12 v01 ones21 swLSE 1).dQ
      (0, 0, PUnit.unit) = Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff, dotScore,
      StreamingAccumulator.scaledScore, unitScoreGrad, ones21, k12, v01, swLSE,
      Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp; ring
  have hdQ1 : (attentionBackwardRealSlidingWindow 1 2 ones21 k12 v01 ones21 swLSE 1).dQ
      (1, 0, PUnit.unit) = 0 := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff, dotScore,
      StreamingAccumulator.scaledScore, unitScoreGrad, ones21, k12, v01, swLSE, Fin.sum_univ_two]
  have hdK0 : (attentionBackwardRealSlidingWindow 1 2 ones21 k12 v01 ones21 swLSE 1).dK
      (0, 0, PUnit.unit) = -(Real.exp 1 / (1 + Real.exp 1) ^ 2) := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff, dotScore,
      StreamingAccumulator.scaledScore, unitScoreGrad, ones21, k12, v01, swLSE,
      Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp
  have hdV0 : (attentionBackwardRealSlidingWindow 1 2 ones21 k12 v01 ones21 swLSE 1).dV
      (0, 0, PUnit.unit) = 1 / (1 + Real.exp 1) := by
    norm_num [attentionBackwardRealSlidingWindow, attentionBackwardRealScoreVariant,
      probabilityScore, slidingVisible, natAbsDiff, dotScore, StreamingAccumulator.scaledScore,
      ones21, k12, swLSE, Fin.sum_univ_two, Real.exp_sub, Real.exp_log hpos]
    rw [hexp2]; field_simp
  have howner := hruns.2 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · have h0' : swState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
        Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, swTensors] using
        (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
    have h1' : swState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = 0 := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, swTensors] using
        (hruns.1 sched hperm (1, 0, PUnit.unit)).trans hdQ1
    exact ⟨h0', h0' ▸ hposDQ, h1'⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, swTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hdK0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, swTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hdV0

/-! ## Row 125 nonzero client instance -/

theorem row125_bridge_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (softcapKernel stdRegions 1 softcapTensors) (tokenGrid 2) softcapState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        let E := Real.exp (Real.tanh 1)
        softcapState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
          E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 ∧
        0 < softcapState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0)) ∧
      let E := Real.exp (Real.tanh 1)
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(2 * E / (1 + E) ^ 2) ∧
      owner0.readMem "dV" 0 = 2 / (1 + E) ∧
      peer1.mem "dK" 0 = softcapState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = softcapState.mem "dV" 0 := by
  classical
  have h := row125_softcap_generic_bridge stdRegions 1 softcapTensors softcapState
    softcap_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  let E := Real.exp (Real.tanh 1)
  have hEpos : 0 < E := Real.exp_pos _
  have h1Epos : 0 < 1 + Real.exp (Real.tanh 1) := by positivity
  have hGradPos : 0 < 1 - (Real.tanh 1) ^ 2 := sub_pos.mpr tanh_one_sq_lt_one
  have hdQPos : 0 < E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by positivity
  have hdQ0 : (attentionBackwardRealSoftcap 1 ones21 k01 v01 ones21 softcapLSE 1).dQ
      (0, 0, PUnit.unit) = E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by
    simp only [attentionBackwardRealSoftcap, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, softcapDotScore, softcapScore,
      softcapScoreGrad, dotScore, StreamingAccumulator.scaledScore, ones21, k01, v01, softcapLSE,
      Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have hdK0 : (attentionBackwardRealSoftcap 1 ones21 k01 v01 ones21 softcapLSE 1).dK
      (0, 0, PUnit.unit) = -(2 * E / (1 + E) ^ 2) := by
    simp only [attentionBackwardRealSoftcap, attentionBackwardRealScoreVariant, dSScore,
      rowCorrectionScore, probabilityScore, dPScore, allVisible, softcapDotScore, softcapScore,
      softcapScoreGrad, dotScore, StreamingAccumulator.scaledScore, ones21, k01, v01, softcapLSE,
      Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have hdV0 : (attentionBackwardRealSoftcap 1 ones21 k01 v01 ones21 softcapLSE 1).dV
      (0, 0, PUnit.unit) = 2 / (1 + E) := by
    simp only [attentionBackwardRealSoftcap, attentionBackwardRealScoreVariant, probabilityScore,
      allVisible, softcapDotScore, softcapScore, dotScore, StreamingAccumulator.scaledScore,
      ones21, k01, softcapLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have howner := hruns.2 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · have h0' : softcapState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
        E * (1 - (Real.tanh 1) ^ 2) / (1 + E) ^ 2 := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, softcapTensors] using
        (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
    exact ⟨h0', h0' ▸ hdQPos⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, softcapTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hdK0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, softcapTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hdV0

/-! ## Row 126 nonzero client instance -/

theorem row126_bridge_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (alibiSlidingSoftcapKernel stdRegions 1 2 1 1 combTensors)
          (tokenGrid 2) combState i,
      (∀ sched : Trace, sched.Perm (allEvents runs) →
        let E := Real.exp (Real.tanh 1)
        combState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
          -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) ∧
        combState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) < 0 ∧
        combState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = 0) ∧
      let E := Real.exp (Real.tanh 1)
      let owner0 := (runs ((gridEquiv 2).symm 0)).final
      let peer1 := (runs ((gridEquiv 2).symm 1)).final
      owner0.readMem "dK" 0 = -(E / (1 + E) ^ 2) ∧
      owner0.readMem "dV" 0 = 1 / (1 + E) ∧
      peer1.mem "dK" 0 = combState.mem "dK" 0 ∧
      peer1.mem "dV" 0 = combState.mem "dV" 0 := by
  classical
  have h := row126_alibiSlidingSoftcap_generic_bridge stdRegions 1 2 1 1 combTensors combState
    comb_inputs stdRegions_distinct (fun _ => rfl)
  let runs := fun i => Classical.choice (h.1 i)
  have hruns := h.2 runs
  let E := Real.exp (Real.tanh 1)
  have hEpos : 0 < E := Real.exp_pos _
  have h1Epos : 0 < 1 + Real.exp (Real.tanh 1) := by positivity
  have htpos : 0 < (Real.tanh 1) ^ 2 := sq_pos_of_pos tanh_one_pos
  have hdQNeg : -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) < 0 := by
    have : 0 < E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2 := by positivity
    linarith
  have hdQ0 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dQ
      (0, 0, PUnit.unit) = -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      dSScore, rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff,
      softcapScore, softcapScoreGradOf, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, ones21, v01, combLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp; ring
  have hdQ1 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dQ
      (1, 0, PUnit.unit) = 0 := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      dSScore, rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff,
      softcapScore, softcapScoreGradOf, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, ones21, v01, combLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero]
  have hdK0 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dK
      (0, 0, PUnit.unit) = -(E / (1 + E) ^ 2) := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      dSScore, rowCorrectionScore, probabilityScore, dPScore, slidingVisible, natAbsDiff,
      softcapScore, softcapScoreGradOf, alibiScore, dotScore, StreamingAccumulator.scaledScore,
      alibiBias, ones21, v01, combLSE, Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    dsimp only [E]; field_simp
  have hdV0 : (attentionBackwardRealAlibiSlidingSoftcap 1 2 1 1 ones21 ones21 v01 ones21 combLSE 1).dV
      (0, 0, PUnit.unit) = 1 / (1 + E) := by
    simp only [attentionBackwardRealAlibiSlidingSoftcap, attentionBackwardRealScoreVariant,
      probabilityScore, slidingVisible, natAbsDiff, softcapScore, alibiScore, dotScore,
      StreamingAccumulator.scaledScore, alibiBias, ones21, combLSE,
      Fin.sum_univ_two, Fin.sum_univ_one]
    norm_num [Real.tanh_zero, Real.exp_sub, Real.exp_neg, Real.exp_log h1Epos]
    rfl
  have howner := hruns.2 ((gridEquiv 2).symm 0) (0, 0, PUnit.unit)
  have hdiff : (gridEquiv 2).symm 1 ≠ (gridEquiv 2).symm 0 :=
    (gridEquiv 2).symm.injective.ne (by decide)
  have hpeer := howner.2.2 ((gridEquiv 2).symm 1) hdiff
  refine ⟨runs, fun sched hperm => ?_, ?_, ?_, hpeer.1, hpeer.2⟩
  · have h0' : combState.readMem "dQ" 0 + sched.atomicAddRealSum ("dQ", 0) =
        -(E * (Real.tanh 1) ^ 2 / (1 + E) ^ 2) := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, combTensors] using
        (hruns.1 sched hperm (0, 0, PUnit.unit)).trans hdQ0
    have h1' : combState.readMem "dQ" 1 + sched.atomicAddRealSum ("dQ", 1) = 0 := by
      simpa [stdRegions, rowOff, Offset.rowMajor2D, Offset.strided, combTensors] using
        (hruns.1 sched hperm (1, 0, PUnit.unit)).trans hdQ1
    exact ⟨h0', h0' ▸ hdQNeg, h1'⟩
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, combTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.1.trans hdK0
  · simpa [stdRegions, blockOff, Offset.rowMajor2D, Offset.strided, combTensors,
      StreamingAccumulator.blockIndex, tokenOf, gridEquiv] using howner.2.1.trans hdV0

/-! ## Axiom and trust-assumption pins -/

#axiomsClean row147_bridge_nonzero
#axiomsClean row148_bridge_nonzero
#axiomsClean row150_bridge_nonzero
#axiomsClean row152_bridge_nonzero
#axiomsClean row154_bridge_nonzero
#axiomsClean row122_bridge_nonzero
#axiomsClean row123_bridge_nonzero
#axiomsClean row124_bridge_nonzero
#axiomsClean row125_bridge_nonzero
#axiomsClean row126_bridge_nonzero

/--
info: Trust assumptions used by row147_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row147_bridge_nonzero
/--
info: Trust assumptions used by row148_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row148_bridge_nonzero
/--
info: Trust assumptions used by row150_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row150_bridge_nonzero
/--
info: Trust assumptions used by row152_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row152_bridge_nonzero
/--
info: Trust assumptions used by row154_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row154_bridge_nonzero
/--
info: Trust assumptions used by row122_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row122_bridge_nonzero
/--
info: Trust assumptions used by row123_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row123_bridge_nonzero
/--
info: Trust assumptions used by row124_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row124_bridge_nonzero
/--
info: Trust assumptions used by row125_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row125_bridge_nonzero
/--
info: Trust assumptions used by row126_bridge_nonzero:
  none
-/
#guard_msgs in #print_trust_assumptions row126_bridge_nonzero

end VeriTile.Tests.BackwardGenericConcreteBridge
