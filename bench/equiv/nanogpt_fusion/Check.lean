import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.equiv.nanogpt_fusion.Equiv

/-!
# Public Client Witnesses for nanoGPT Fusion Equivalence (V3.9 / #257)

Zero-`open private` public client instantiating concrete non-vacuous 2×2×2
witnesses for:

1. **Pair 1 (Linear → exact-erf GELU ≡ Fused Linear+GELU)** — both with bias
   (`addBias = true`) and without bias (`addBias = false`), checking exact
   readback on all 4 output cells (including exact zero at `(1, 1)` where
   `GELU.forward 0 = 0`), whole-grid agreement between two-pass and fused
   ordinary launches, and untouched exterior sentinels (`"y"[4] = 99`,
   `"other"[0] = 42`, and `"z"[0] = 77` untouched by the fused kernel).
2. **Pair 2 (Linear → Residual Add at `dropout = 0.0` ≡ Fused Linear+Residual)**
   — both with bias (`4, 3, 1, 4`) and without bias (`4, 2, 1, 3`), checking
   exact rational readbacks and untouched exterior sentinels.
3. **All three negative controls** (dropped GELU, dropped residual add, and
   tanh-GELU vs exact-erf GELU).

Every public client theorem passes `#axiomsClean` and `#guard_msgs in
#print_trust_assumptions` (`none`).
-/

namespace VeriTile.Bench.Equiv.NanoGPTFusion.Client

open VeriTile.Triton
open VeriTile.Equiv
open VeriTile.Bench.Equiv.NanoGPTFusion

noncomputable section

/-- Concrete 2×2×2 Pair 1 (with bias) witness: both two-pass Linear → GELU and
fused Linear+GELU exist, agree cell-for-cell on all 4 outputs
(`GELU(-1), GELU(5), GELU(-2), 0`), preserve exterior sentinels (`"y"[4] = 99`,
`"other"[0] = 42`), and the fused kernel leaves scratch `"z"[0] = 77` untouched. -/
theorem client_pair1_concrete_2x2_bias :
    (∃ sTwo, TwoPassOrdinaryLaunch (linearToScratchAlg 2 2 2 Bool.true) geluPassAlg
      (matrixGrid 2 2) (flatGrid 2 2) witnessState sTwo) ∧
    (∃ sFused, Nonempty (Kernel.GridLaunchedOrdinary (fusedLinearGeluAlg 2 2 2 Bool.true)
      (matrixGrid 2 2) witnessState sFused)) ∧
    ∀ sTwo sFused,
      TwoPassOrdinaryLaunch (linearToScratchAlg 2 2 2 Bool.true) geluPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) witnessState sTwo →
      Kernel.GridLaunchedOrdinary (fusedLinearGeluAlg 2 2 2 Bool.true)
        (matrixGrid 2 2) witnessState sFused →
      (∀ r : Fin 2, ∀ o : Fin 2,
        sTwo.mem ⟨"y"⟩ (r.val * 2 + o.val) = sFused.mem ⟨"y"⟩ (r.val * 2 + o.val)) ∧
      sFused.mem ⟨"y"⟩ 0 = MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward (-1)) ∧
      sFused.mem ⟨"y"⟩ 1 = MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward 5) ∧
      sFused.mem ⟨"y"⟩ 2 = MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward (-2)) ∧
      sFused.mem ⟨"y"⟩ 3 = MemCell.real 0 ∧
      sFused.mem ⟨"y"⟩ 4 = MemCell.real 99 ∧
      sFused.mem ⟨"z"⟩ 0 = MemCell.real 77 ∧
      sFused.mem ⟨"other"⟩ 0 = MemCell.real 42 ∧
      sTwo.mem ⟨"y"⟩ 4 = MemCell.real 99 ∧
      sTwo.mem ⟨"other"⟩ 0 = MemCell.real 42 := by
  obtain ⟨hExTwo, hExFused, hAll⟩ :=
    pair1_ordinary_launch_equiv (rows := 2) (inputs := 2) (outputs := 2) 2 witnessState
      witnessX witnessW (some witnessB) (by decide)
      witnessState_loadedX witnessState_loadedW witnessState_loadedB
  refine ⟨hExTwo, hExFused, fun sTwo sFused hTwo hFused => ?_⟩
  obtain ⟨hEq, hSpec, hFrameF, hFrameT⟩ := hAll sTwo sFused hTwo hFused
  refine ⟨hEq, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hSpec 0 0
    norm_num [linearGeluSpec, VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec 0 1
    norm_num [linearGeluSpec, VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec 1 0
    norm_num [linearGeluSpec, VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec 1 1
    have hlin : VeriTile.NanoGPT.Linear.forward witnessX witnessW (some witnessB) 1 1 = 0 := by
      norm_num [VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, witnessB, Fin.sum_univ_succ]
    simpa [linearGeluSpec, hlin, VeriTile.Bench.NanoGPT.GELU.forward_eq] using h
  · exact (hFrameF ⟨"y"⟩ 4 (Or.inr (by decide))).trans (by simp [witnessState])
  · exact (hFrameF ⟨"z"⟩ 0 (Or.inl (by decide))).trans (by simp [witnessState])
  · exact (hFrameF ⟨"other"⟩ 0 (Or.inl (by decide))).trans (by simp [witnessState])
  · exact (hFrameT ⟨"y"⟩ 4 (Or.inr (by decide)) (Or.inl (by decide))).trans (by simp [witnessState])
  · exact (hFrameT ⟨"other"⟩ 0 (Or.inl (by decide)) (Or.inl (by decide))).trans (by simp [witnessState])

/-- Concrete 2×2×2 Pair 1 (bias-free, `block = 4 > inputs = 2` padded tile) witness. -/
theorem client_pair1_concrete_2x2_nobias_padded :
    (∃ sTwo, TwoPassOrdinaryLaunch (linearToScratchAlg 2 2 4 Bool.false) geluPassAlg
      (matrixGrid 2 2) (flatGrid 2 2) witnessState sTwo) ∧
    (∃ sFused, Nonempty (Kernel.GridLaunchedOrdinary (fusedLinearGeluAlg 2 2 4 Bool.false)
      (matrixGrid 2 2) witnessState sFused)) ∧
    ∀ sTwo sFused,
      TwoPassOrdinaryLaunch (linearToScratchAlg 2 2 4 Bool.false) geluPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) witnessState sTwo →
      Kernel.GridLaunchedOrdinary (fusedLinearGeluAlg 2 2 4 Bool.false)
        (matrixGrid 2 2) witnessState sFused →
      (∀ r : Fin 2, ∀ o : Fin 2,
        sTwo.mem ⟨"y"⟩ (r.val * 2 + o.val) = sFused.mem ⟨"y"⟩ (r.val * 2 + o.val)) ∧
      sFused.mem ⟨"y"⟩ 0 = MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward (-1)) ∧
      sFused.mem ⟨"y"⟩ 1 = MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward 4) ∧
      sFused.mem ⟨"y"⟩ 2 = MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward (-2)) ∧
      sFused.mem ⟨"y"⟩ 3 = MemCell.real (VeriTile.Bench.NanoGPT.GELU.forward (-1)) ∧
      sFused.mem ⟨"z"⟩ 0 = MemCell.real 77 := by
  obtain ⟨hExTwo, hExFused, hAll⟩ :=
    pair1_ordinary_launch_equiv (rows := 2) (inputs := 2) (outputs := 2) 4 witnessState
      witnessX witnessW none (by decide)
      witnessState_loadedX witnessState_loadedW (by intro _ h; cases h)
  refine ⟨hExTwo, hExFused, fun sTwo sFused hTwo hFused => ?_⟩
  obtain ⟨hEq, hSpec, hFrameF, _⟩ := hAll sTwo sFused hTwo hFused
  refine ⟨hEq, ?_, ?_, ?_, ?_, (hFrameF ⟨"z"⟩ 0 (Or.inl (by decide))).trans (by simp [witnessState])⟩
  · have h := hSpec ⟨0, by decide⟩ ⟨0, by decide⟩
    norm_num [linearGeluSpec, VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨0, by decide⟩ ⟨1, by decide⟩
    norm_num [linearGeluSpec, VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨1, by decide⟩ ⟨0, by decide⟩
    norm_num [linearGeluSpec, VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨1, by decide⟩ ⟨1, by decide⟩
    norm_num [linearGeluSpec, VeriTile.NanoGPT.Linear.forward, witnessX, witnessW, Fin.sum_univ_succ] at h
    exact h

/-- Concrete 2×2×2 Pair 2 (with bias) witness: both two-pass Linear → Residual Add
and fused Linear+Residual exist, agree cell-for-cell on all 4 exact outputs
(`[[4, 3], [1, 4]]`), preserve exterior sentinels (`"y"[4] = 99`, `"other"[0] = 42`),
and the fused kernel leaves scratch `"z"[0] = 77` untouched. -/
theorem client_pair2_concrete_2x2_bias :
    (∃ sTwo, TwoPassOrdinaryLaunch (linearToScratchAlg 2 2 2 Bool.true) residualAddPassAlg
      (matrixGrid 2 2) (flatGrid 2 2) witnessState sTwo) ∧
    (∃ sFused, Nonempty (Kernel.GridLaunchedOrdinary (fusedLinearResidualAlg 2 2 2 Bool.true)
      (matrixGrid 2 2) witnessState sFused)) ∧
    ∀ sTwo sFused,
      TwoPassOrdinaryLaunch (linearToScratchAlg 2 2 2 Bool.true) residualAddPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) witnessState sTwo →
      Kernel.GridLaunchedOrdinary (fusedLinearResidualAlg 2 2 2 Bool.true)
        (matrixGrid 2 2) witnessState sFused →
      (∀ r : Fin 2, ∀ o : Fin 2,
        sTwo.mem ⟨"y"⟩ (r.val * 2 + o.val) = sFused.mem ⟨"y"⟩ (r.val * 2 + o.val)) ∧
      sFused.mem ⟨"y"⟩ 0 = MemCell.real 4 ∧
      sFused.mem ⟨"y"⟩ 1 = MemCell.real 3 ∧
      sFused.mem ⟨"y"⟩ 2 = MemCell.real 1 ∧
      sFused.mem ⟨"y"⟩ 3 = MemCell.real 4 ∧
      sFused.mem ⟨"y"⟩ 4 = MemCell.real 99 ∧
      sFused.mem ⟨"z"⟩ 0 = MemCell.real 77 ∧
      sFused.mem ⟨"other"⟩ 0 = MemCell.real 42 ∧
      sTwo.mem ⟨"y"⟩ 4 = MemCell.real 99 ∧
      sTwo.mem ⟨"other"⟩ 0 = MemCell.real 42 := by
  obtain ⟨hExTwo, hExFused, hAll⟩ :=
    pair2_ordinary_launch_equiv (rows := 2) (inputs := 2) (outputs := 2) 2 witnessState
      witnessRes witnessX witnessW (some witnessB) (by decide)
      witnessState_loadedRes witnessState_loadedX witnessState_loadedW witnessState_loadedB
  refine ⟨hExTwo, hExFused, fun sTwo sFused hTwo hFused => ?_⟩
  obtain ⟨hEq, hSpec, hFrameF, hFrameT⟩ := hAll sTwo sFused hTwo hFused
  refine ⟨hEq, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hSpec ⟨0, by decide⟩ ⟨0, by decide⟩
    norm_num [linearResidualSpec, VeriTile.NanoGPT.Linear.forward, witnessRes, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨0, by decide⟩ ⟨1, by decide⟩
    norm_num [linearResidualSpec, VeriTile.NanoGPT.Linear.forward, witnessRes, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨1, by decide⟩ ⟨0, by decide⟩
    norm_num [linearResidualSpec, VeriTile.NanoGPT.Linear.forward, witnessRes, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨1, by decide⟩ ⟨1, by decide⟩
    norm_num [linearResidualSpec, VeriTile.NanoGPT.Linear.forward, witnessRes, witnessX, witnessW, witnessB, Fin.sum_univ_succ] at h
    exact h
  · exact (hFrameF ⟨"y"⟩ 4 (Or.inr (by decide))).trans (by simp [witnessState])
  · exact (hFrameF ⟨"z"⟩ 0 (Or.inl (by decide))).trans (by simp [witnessState])
  · exact (hFrameF ⟨"other"⟩ 0 (Or.inl (by decide))).trans (by simp [witnessState])
  · exact (hFrameT ⟨"y"⟩ 4 (Or.inr (by decide)) (Or.inl (by decide))).trans (by simp [witnessState])
  · exact (hFrameT ⟨"other"⟩ 0 (Or.inl (by decide)) (Or.inl (by decide))).trans (by simp [witnessState])

/-- Concrete 2×2×2 Pair 2 (bias-free, `block = 4 > inputs = 2` padded tile) witness
producing exact outputs `[[4, 2], [1, 3]]`. -/
theorem client_pair2_concrete_2x2_nobias_padded :
    (∃ sTwo, TwoPassOrdinaryLaunch (linearToScratchAlg 2 2 4 Bool.false) residualAddPassAlg
      (matrixGrid 2 2) (flatGrid 2 2) witnessState sTwo) ∧
    (∃ sFused, Nonempty (Kernel.GridLaunchedOrdinary (fusedLinearResidualAlg 2 2 4 Bool.false)
      (matrixGrid 2 2) witnessState sFused)) ∧
    ∀ sTwo sFused,
      TwoPassOrdinaryLaunch (linearToScratchAlg 2 2 4 Bool.false) residualAddPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) witnessState sTwo →
      Kernel.GridLaunchedOrdinary (fusedLinearResidualAlg 2 2 4 Bool.false)
        (matrixGrid 2 2) witnessState sFused →
      (∀ r : Fin 2, ∀ o : Fin 2,
        sTwo.mem ⟨"y"⟩ (r.val * 2 + o.val) = sFused.mem ⟨"y"⟩ (r.val * 2 + o.val)) ∧
      sFused.mem ⟨"y"⟩ 0 = MemCell.real 4 ∧
      sFused.mem ⟨"y"⟩ 1 = MemCell.real 2 ∧
      sFused.mem ⟨"y"⟩ 2 = MemCell.real 1 ∧
      sFused.mem ⟨"y"⟩ 3 = MemCell.real 3 ∧
      sFused.mem ⟨"z"⟩ 0 = MemCell.real 77 := by
  obtain ⟨hExTwo, hExFused, hAll⟩ :=
    pair2_ordinary_launch_equiv (rows := 2) (inputs := 2) (outputs := 2) 4 witnessState
      witnessRes witnessX witnessW none (by decide)
      witnessState_loadedRes witnessState_loadedX witnessState_loadedW (by intro _ h; cases h)
  refine ⟨hExTwo, hExFused, fun sTwo sFused hTwo hFused => ?_⟩
  obtain ⟨hEq, hSpec, hFrameF, _⟩ := hAll sTwo sFused hTwo hFused
  refine ⟨hEq, ?_, ?_, ?_, ?_, (hFrameF ⟨"z"⟩ 0 (Or.inl (by decide))).trans (by simp [witnessState])⟩
  · have h := hSpec ⟨0, by decide⟩ ⟨0, by decide⟩
    norm_num [linearResidualSpec, VeriTile.NanoGPT.Linear.forward, witnessRes, witnessX, witnessW, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨0, by decide⟩ ⟨1, by decide⟩
    norm_num [linearResidualSpec, VeriTile.NanoGPT.Linear.forward, witnessRes, witnessX, witnessW, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨1, by decide⟩ ⟨0, by decide⟩
    norm_num [linearResidualSpec, VeriTile.NanoGPT.Linear.forward, witnessRes, witnessX, witnessW, Fin.sum_univ_succ] at h
    exact h
  · have h := hSpec ⟨1, by decide⟩ ⟨1, by decide⟩
    norm_num [linearResidualSpec, VeriTile.NanoGPT.Linear.forward, witnessRes, witnessX, witnessW, Fin.sum_univ_succ] at h
    exact h

/-- Public client bundle exercising both whole-grid `TwoPassOutput ↔ GridOutput`
equivalences and all three negative controls. -/
theorem client_equiv_and_negative_controls :
    (∀ out,
      TwoPassOutput .triv (linearToScratchAlg 2 2 2 Bool.true) geluPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) witnessState (observeMatrix ⟨"y"⟩ 2 2) out ↔
      GridOutput .triv (fusedLinearGeluAlg 2 2 2 Bool.true)
        (.grid (matrixGrid 2 2)) witnessState (observeMatrix ⟨"y"⟩ 2 2) out) ∧
    (∀ out,
      TwoPassOutput .triv (linearToScratchAlg 2 2 2 Bool.true) residualAddPassAlg
        (matrixGrid 2 2) (flatGrid 2 2) witnessState (observeMatrix ⟨"y"⟩ 2 2) out ↔
      GridOutput .triv (fusedLinearResidualAlg 2 2 2 Bool.true)
        (.grid (matrixGrid 2 2)) witnessState (observeMatrix ⟨"y"⟩ 2 2) out) ∧
    ¬ GridEquiv .triv (fusedLinearGeluAlg 2 2 2 Bool.true) (fusedLinearNoGeluAlg 2 2 2 Bool.true)
      (.grid (matrixGrid 2 2)) (.grid (matrixGrid 2 2)) witnessState (observeMatrix ⟨"y"⟩ 2 2) ∧
    ¬ GridEquiv .triv (fusedLinearResidualAlg 2 2 2 Bool.true) (fusedLinearNoResidualAlg 2 2 2 Bool.true)
      (.grid (matrixGrid 2 2)) (.grid (matrixGrid 2 2)) witnessState (observeMatrix ⟨"y"⟩ 2 2) ∧
    (∃ s : BlockState,
      ¬ GridEquiv .triv (fusedLinearGeluAlg 2 2 2 Bool.true) (fusedLinearTanhGeluAlg 2 2 2 Bool.true)
        (.grid (matrixGrid 2 2)) (.grid (matrixGrid 2 2)) s (observeMatrix ⟨"y"⟩ 2 2)) :=
  ⟨(pair1_twoPass_equiv_fused 2 2 2 2 Bool.true witnessState).2.2.2.2.2.2,
   (pair2_twoPass_equiv_fused 2 2 2 2 Bool.true witnessState).2.2.2.2.2.2,
   neg_pair1_dropped_gelu_not_equiv.1,
   neg_pair2_dropped_residual_not_equiv.1,
   let ⟨s, h1, _⟩ := neg_pair1_tanh_gelu_not_equiv.1; ⟨s, h1⟩⟩

#axiomsClean client_pair1_concrete_2x2_bias
#axiomsClean client_pair1_concrete_2x2_nobias_padded
#axiomsClean client_pair2_concrete_2x2_bias
#axiomsClean client_pair2_concrete_2x2_nobias_padded
#axiomsClean client_equiv_and_negative_controls

/--
info: Trust assumptions used by client_pair1_concrete_2x2_bias:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair1_concrete_2x2_bias

/--
info: Trust assumptions used by client_pair1_concrete_2x2_nobias_padded:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair1_concrete_2x2_nobias_padded

/--
info: Trust assumptions used by client_pair2_concrete_2x2_bias:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair2_concrete_2x2_bias

/--
info: Trust assumptions used by client_pair2_concrete_2x2_nobias_padded:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair2_concrete_2x2_nobias_padded

/--
info: Trust assumptions used by client_equiv_and_negative_controls:
  none
-/
#guard_msgs in
#print_trust_assumptions client_equiv_and_negative_controls

end
end VeriTile.Bench.Equiv.NanoGPTFusion.Client
