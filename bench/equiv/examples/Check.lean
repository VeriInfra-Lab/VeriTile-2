import bench.equiv.examples.Elementwise
import bench.equiv.examples.Reduce
import bench.equiv.examples.Softmax
import bench.equiv.examples.Negative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Closed Concrete Witnesses for K-L.7 (`#234`): Triton ≡ TileLang for K-L Examples

Public client (zero `open private`, zero `native_decide`, zero `sorry`) verifying closed,
zero-premise witnesses across all 7 K-L Triton / TileLang pairs from K-L.2, K-L.3, and
K-L.4, plus all 8 universal (`∀ P₂`) negative controls:

1. **Pair 1 — VectorAdd (`client_pair1_vectorAdd_all_variants`):**
   direct, commuted, quoted-bound (`vectorAddBound 4`), and tiled `T.copy` + `T.Parallel`
   (`vectorAddTiledKernel` on CTA `pid = 1`), with concrete readbacks (`out[0] = 11`,
   `out[2] = 33`, `out[3] = 44`, exterior sentinel `"sentinel"[0] = 99`).
2. **Pair 2 — FusedSiLU (`client_pair2_fusedSiLU`):**
   `FusedSiLUCorrect.fusedIO 2` ≡ `fusedSiLUKernel`, with concrete readbacks
   (`out[0] = 3 + 2 * Real.sigmoid 2`, `out[1] = 4`, exterior sentinel `99`).
3. **Pair 3 — FusedSwiglu (`client_pair3_fusedSwiglu_with_tail`):**
   `FusedSwigluCorrect.fusedIO 2 4` ≡ `fusedSwigluKernel` with masked boundary (`n = 2, B = 4`),
   verifying active lanes (`out[0] = 0`, `out[1] = 2 * Real.sigmoid 2 * 3`) and untouched
   inactive tail cells (`out[2] = 77`, `out[3] = 77`).
4. **Pair 4 — RowWiseSum (`client_pair4_rowWiseSum_variants`):**
   forward, reversed, and cross-order (Triton forward ≡ TileLang reversed) on row `pid = 1`
   of a 2×4 matrix (`[5, 6, 7, 8]` → `y[1] = 26`, row 0 sentinel `y[0] = 99` untouched).
5. **Pair 5 — RowWiseMax (`client_pair5_rowWiseMax_variants`):**
   standard and inlined row-wise max on row `pid = 1` of a 2×4 matrix (`[5, 12, 7, 8]` →
   `y[1] = 12`, row 0 sentinel `y[0] = 99` untouched).
6. **Pair 6 — SoftmaxStable & Naive (`client_pair6_softmaxStable_and_naive`):**
   stable and naive softmax on row `pid = 1` of a 2×2 matrix (`[0, Real.log 3]` →
   `y[2] = 1/4`, `y[3] = 3/4`, row 0 sentinel `y[0] = 99` untouched).
7. **Pair 7 — OnlineSoftmax & Batch (`client_pair7_onlineSoftmax_and_batch`):**
   batch and online softmax on row `pid = 1` of a 2×2 matrix (`[0, Real.log 3]` →
   `y[2] = 1/4`, `y[3] = 3/4`, row 0 sentinel `y[0] = 99` untouched).
8. **Universal Negative Controls (`client_negative_controls_all`):**
   all 4 `#234` changed-block-size-bound refutations (quoted VectorAdd, parameterized
   VectorAdd, RowWiseSum, SoftmaxStable) and all 4 structural / mutated-AST refutations
   (`vectorSubKernel`, `fusedSiLUNoResidualKernel`, `fusedSwigluUnmaskedKernel`,
   `rowWiseSumWrongAxisKernel`), each proved for **every** `Projection P₂`.

Every client theorem passes `#axiomsClean` and `#guard_msgs in #print_trust_assumptions`
(`none`). -/

namespace VeriTile.Bench.Equiv.Examples.Client

open VeriTile.Triton
open VeriTile.Triton.TiledReduction
open VeriTile.Triton.TiledSoftmax
open VeriTile.TileLang
open VeriTile.Equiv
open VeriTile.Equiv.CrossFrontend
open VeriTile.Bench.Equiv.Examples.Elementwise
open VeriTile.Bench.Equiv.Examples.Reduce
open VeriTile.Bench.Equiv.Examples.Softmax
open VeriTile.Bench.Equiv.Examples.Negative
open VeriTile.Bench.TileLang.Examples.Elementwise
open VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.Bench.TileLang.Examples.Softmax

noncomputable section

/-! ## Pair 1: VectorAdd (Direct, Commuted, Quoted-Bound, Tiled) -/

/-- Concrete 4-element VectorAdd state (`pid = 0`):
`x = [10, 20, 30, 40]`, `y = [1, 2, 3, 4]`, `"sentinel"[0] = 99`. -/
def clientVAddState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real ((o + 1 : Nat) * 10 : ℝ)
      else if r = ⟨"y"⟩ then MemCell.real ((o + 1 : Nat) : ℝ)
      else if r = ⟨"sentinel"⟩ then MemCell.real 99
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

/-- Concrete CTA `pid = 1` state for tiled VectorAdd (`N = 8, BLOCK = 4`). -/
def clientVAddTiledState : BlockState :=
  { clientVAddState with pids := fun _ => 1, numPids := fun _ => 2 }

theorem client_pair1_vectorAdd_all_variants :
    CrossFrontendEquiv tritonProjection (tilelangVectorAddProjection 4 (by omega))
      (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel vectorAddKernel .triv clientVAddState ∧
    CrossFrontendEquiv tritonProjection (tilelangVectorAddProjection 4 (by omega))
      (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel vectorAddCommutedKernel .triv clientVAddState ∧
    CrossFrontendEquiv tritonProjection (tilelangBoundVAddProjection 4 (by omega))
      (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel (vectorAddBound 4) .triv clientVAddState ∧
    CrossFrontendEquiv tritonProjection (tilelangVectorAddTiledProjection 8 4 (by omega))
      (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel vectorAddTiledKernel .triv clientVAddTiledState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel .triv clientVAddState = some fT ∧
      (tilelangVectorAddFrontend 4).run vectorAddKernel .triv clientVAddState = some fL ∧
      fT.mem ⟨"out"⟩ 0 = MemCell.real 11 ∧
      fL.mem ⟨"out"⟩ 0 = MemCell.real 11 ∧
      fT.mem ⟨"out"⟩ 2 = MemCell.real 33 ∧
      fL.mem ⟨"out"⟩ 2 = MemCell.real 33 ∧
      fT.mem ⟨"out"⟩ 3 = MemCell.real 44 ∧
      fL.mem ⟨"out"⟩ 3 = MemCell.real 44 ∧
      fT.mem ⟨"sentinel"⟩ 0 = MemCell.real 99 ∧
      fL.mem ⟨"sentinel"⟩ 0 = MemCell.real 99) := by
  have h1 := vectorAdd_crossFrontend_equiv 4 (by omega) clientVAddState rfl
  have h2 := vectorAddCommuted_crossFrontend_equiv 4 (by omega) clientVAddState rfl
  have h3 := vectorAddBound_crossFrontend_equiv 4 (by omega) clientVAddState rfl
  have h4 := vectorAddTiled_crossFrontend_equiv 8 4 (by omega) clientVAddTiledState (by decide)
  refine ⟨h1, h2, h3, h4, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := h1
  have hadT := tritonProjection.adequate _ _ hT_low .triv clientVAddState
  have hadL := (tilelangVectorAddProjection 4 (by omega)).adequate _ _ hL_low .triv clientVAddState
  have hkL : kL = tilelangVectorAddAlg 4 := by
    simp [tilelangVectorAddProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangVectorAddAlg_execR .triv 4 clientVAddState
  rw [hfLA, hfL_run] at hadL
  simp only [Option.map_some, Option.some.injEq] at hadL
  have hkT : kT = (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel.toAlgKernel := by
    change (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel.toAlgorithm?.toOption = some kT at hT_low
    cases hAlg : (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel.toAlgorithm? with
    | error e => simp [hAlg, Except.toOption] at hT_low
    | ok a =>
      simp only [hAlg, Except.toOption, Option.some.injEq] at hT_low
      subst hT_low
      change a = match (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel.toAlgorithm? with
        | .ok k => k | .error _ => default
      rw [hAlg]
  subst hkT
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_addIO_execR 4 clientVAddState
  rw [hfTA, hfT_run] at hadT
  simp only [Option.map_some, Option.some.injEq] at hadT
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]
    simp [clientVAddState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  · rw [← hadL, hfLA_mem]
    simp [clientVAddState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  · rw [← hadT, hfTA_mem]
    simp [clientVAddState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  · rw [← hadL, hfLA_mem]
    simp [clientVAddState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  · rw [← hadT, hfTA_mem]
    simp [clientVAddState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  · rw [← hadL, hfLA_mem]
    simp [clientVAddState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  · rw [← hadT, hfTA_mem]; simp [clientVAddState]
  · rw [← hadL, hfLA_mem]; simp [clientVAddState]

/-! ## Pair 2: FusedSiLU -/

/-- Concrete 2-element FusedSiLU state (`pid = 0`):
`x = [2, 0]`, `gate = [1, 1]`, `residual = [3, 4]`, `"sentinel"[0] = 99`. -/
def clientSiLUState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real (if o = 0 then 2 else 0)
      else if r = ⟨"gate"⟩ then MemCell.real 1
      else if r = ⟨"residual"⟩ then MemCell.real (if o = 0 then 3 else 4)
      else if r = ⟨"sentinel"⟩ then MemCell.real 99
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

theorem client_pair2_fusedSiLU :
    CrossFrontendEquiv tritonProjection (tilelangFusedSiLUProjection 2 (by omega))
      (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 2).kernel fusedSiLUKernel .triv clientSiLUState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 2).kernel .triv clientSiLUState = some fT ∧
      (tilelangFusedSiLUFrontend 2).run fusedSiLUKernel .triv clientSiLUState = some fL ∧
      fT.mem ⟨"out"⟩ 0 = MemCell.real (3 + 2 * Real.sigmoid 2) ∧
      fL.mem ⟨"out"⟩ 0 = MemCell.real (3 + 2 * Real.sigmoid 2) ∧
      fT.mem ⟨"out"⟩ 1 = MemCell.real 4 ∧
      fL.mem ⟨"out"⟩ 1 = MemCell.real 4 ∧
      fT.mem ⟨"sentinel"⟩ 0 = MemCell.real 99 ∧
      fL.mem ⟨"sentinel"⟩ 0 = MemCell.real 99) := by
  have h1 := fusedSiLU_crossFrontend_equiv 2 (by omega) clientSiLUState rfl
  refine ⟨h1, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := h1
  have hadT := tritonProjection.adequate _ _ hT_low .triv clientSiLUState
  have hadL := (tilelangFusedSiLUProjection 2 (by omega)).adequate _ _ hL_low .triv clientSiLUState
  have hkL : kL = tilelangFusedSiLUAlg 2 := by
    simp [tilelangFusedSiLUProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangFusedSiLUAlg_execR .triv 2 clientSiLUState
  rw [hfLA, hfL_run] at hadL
  simp only [Option.map_some, Option.some.injEq] at hadL
  have hkT : kT = (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedMathKernel "x" "gate" "residual" "out" 2).toAlgKernel := by
    change (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 2).kernel.toAlgorithm?.toOption = some kT at hT_low
    rw [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO,
        VeriTile.Bench.Examples.FusedSiLUCorrect.fused_projection] at hT_low
    simp only [Except.toOption, Option.some.injEq] at hT_low
    exact hT_low.symm
  subst hkT
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_fusedSiLU_execR 2 clientSiLUState
  rw [hfTA, hfT_run] at hadT
  simp only [Option.map_some, Option.some.injEq] at hadT
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]
    simp [clientSiLUState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadL, hfLA_mem]
    simp [clientSiLUState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadT, hfTA_mem]
    simp [clientSiLUState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadL, hfLA_mem]
    simp [clientSiLUState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadT, hfTA_mem]; simp [clientSiLUState]
  · rw [← hadL, hfLA_mem]; simp [clientSiLUState]

/-! ## Pair 3: FusedSwiglu (with Masked Tail Preservation) -/

/-- Concrete 4-lane masked FusedSwiglu state (`n = 2, B = 4, pid = 0`):
`x = [0, 2, 9, 9]`, `y = [5, 3, 9, 9]`, initial `out = [0, 0, 77, 77]` (tail sentinels). -/
def clientSwigluState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real (if o = 0 then 0 else if o = 1 then 2 else 9)
      else if r = ⟨"y"⟩ then MemCell.real (if o = 0 then 5 else if o = 1 then 3 else 9)
      else if r = ⟨"out"⟩ then MemCell.real (if o < 2 then 0 else 77)
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

theorem client_pair3_fusedSwiglu_with_tail :
    CrossFrontendEquiv tritonProjection (tilelangFusedSwigluProjection 4 2 (by omega) (by omega))
      (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 2 4).kernel fusedSwigluKernel .triv clientSwigluState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 2 4).kernel .triv clientSwigluState = some fT ∧
      (tilelangFusedSwigluFrontend 4 2).run fusedSwigluKernel .triv clientSwigluState = some fL ∧
      fT.mem ⟨"out"⟩ 0 = MemCell.real 0 ∧
      fL.mem ⟨"out"⟩ 0 = MemCell.real 0 ∧
      fT.mem ⟨"out"⟩ 1 = MemCell.real (2 * Real.sigmoid 2 * 3) ∧
      fL.mem ⟨"out"⟩ 1 = MemCell.real (2 * Real.sigmoid 2 * 3) ∧
      fT.mem ⟨"out"⟩ 2 = MemCell.real 77 ∧
      fL.mem ⟨"out"⟩ 2 = MemCell.real 77 ∧
      fT.mem ⟨"out"⟩ 3 = MemCell.real 77 ∧
      fL.mem ⟨"out"⟩ 3 = MemCell.real 77) := by
  have htail : ∀ o : Nat, 2 ≤ o → o < 4 → ∃ v : ℝ, clientSwigluState.mem ⟨"out"⟩ o = MemCell.real v := by
    intro o hge _
    refine ⟨77, ?_⟩
    simp [clientSwigluState, show ¬ o ≤ 1 by omega]
  have h1 := fusedSwiglu_crossFrontend_equiv 2 4 (by omega) (by omega) clientSwigluState rfl htail
  refine ⟨h1, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := h1
  have hadT := tritonProjection.adequate _ _ hT_low .triv clientSwigluState
  have hadL := (tilelangFusedSwigluProjection 4 2 (by omega) (by omega)).adequate _ _ hL_low .triv clientSwigluState
  have hkL : kL = tilelangFusedSwigluAlg 4 2 := by
    simp [tilelangFusedSwigluProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangFusedSwigluAlg_execR .triv 4 2 clientSwigluState
  rw [hfLA, hfL_run] at hadL
  simp only [Option.map_some, Option.some.injEq] at hadL
  have hkT : kT = (VeriTile.Bench.Examples.FusedSwigluCorrect.swiglu_fused_math "x" "y" "out" 2 4).toAlgKernel := by
    change (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 2 4).kernel.toAlgorithm?.toOption = some kT at hT_low
    rw [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO,
        VeriTile.Bench.Examples.FusedSwigluCorrect.fused_projection] at hT_low
    simp only [Except.toOption, Option.some.injEq] at hT_low
    exact hT_low.symm
  subst hkT
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_fusedSwiglu_execR 2 4 clientSwigluState
  rw [hfTA, hfT_run] at hadT
  simp only [Option.map_some, Option.some.injEq] at hadT
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]
    simp [clientSwigluState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadL, hfLA_mem]
    simp [clientSwigluState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadT, hfTA_mem]
    simp [clientSwigluState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadL, hfLA_mem]
    simp [clientSwigluState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadT, hfTA_mem]; simp [clientSwigluState]
  · rw [← hadL, hfLA_mem]
    simp [clientSwigluState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  · rw [← hadT, hfTA_mem]; simp [clientSwigluState]
  · rw [← hadL, hfLA_mem]
    simp [clientSwigluState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]

/-! ## Pair 4: RowWiseSum (Forward, Reversed, Cross-Order) -/

/-- Concrete 2×4 row-sum witness on row `pid = 1`:
row 0 = `[1, 2, 3, 4]`, row 1 = `[5, 6, 7, 8]` (sum = 26), row 0 output sentinel `y[0] = 99`. -/
def clientRowSumState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real ((o + 1 : Nat) : ℝ)
      else if r = ⟨"y"⟩ ∧ o = 0 then MemCell.real 99
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 1
    undef := fun _ _ => 0
    numPids := fun _ => 2 }

theorem client_pair4_rowWiseSum_variants :
    let P := tilelangReduceProjection 2 4 4 (by omega) (by omega) (by omega) (by omega)
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel rowWiseSumKernel .triv clientRowSumState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.RowWiseSum.reversedIO 4 4).kernel rowWiseSumReversedKernel .triv clientRowSumState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel rowWiseSumReversedKernel .triv clientRowSumState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel .triv clientRowSumState = some fT ∧
      (tilelangReduceFrontend 2 4 4).run rowWiseSumKernel .triv clientRowSumState = some fL ∧
      fT.mem ⟨"y"⟩ 1 = MemCell.real 26 ∧
      fL.mem ⟨"y"⟩ 1 = MemCell.real 26 ∧
      fT.mem ⟨"y"⟩ 0 = MemCell.real 99 ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real 99) := by
  dsimp only
  have h1 := rowWiseSum_crossFrontend_equiv 2 4 4 (by omega) (by omega) (by omega) (by omega) clientRowSumState (by decide)
  have h2 := rowWiseSumReversed_crossFrontend_equiv 2 4 4 (by omega) (by omega) (by omega) (by omega) clientRowSumState (by decide)
  have h3 := rowWiseSum_vs_reversed_crossFrontend_equiv 2 4 4 (by omega) (by omega) (by omega) (by omega) clientRowSumState (by decide)
  refine ⟨h1, h2, h3, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := h1
  have hadT := tritonProjection.adequate _ _ hT_low .triv clientRowSumState
  have hadL := (tilelangReduceProjection 2 4 4 (by omega) (by omega) (by omega) (by omega)).adequate
    _ _ hL_low .triv clientRowSumState
  have hkL : kL = tilelangRowSumAlg 2 4 4 := by
    simp [tilelangReduceProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangRowSumAlg_execR_inBounds .triv 2 4 4 clientRowSumState (by decide)
  rw [hfLA, hfL_run] at hadL
  simp only [Option.map_some, Option.some.injEq] at hadL
  have hkT : kT = (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel.toAlgKernel := by
    change (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel.toAlgorithm?.toOption = some kT at hT_low
    cases hAlg : (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel.toAlgorithm? with
    | error e => simp [hAlg, Except.toOption] at hT_low
    | ok a =>
      simp only [hAlg, Except.toOption, Option.some.injEq] at hT_low
      subst hT_low
      change a = match (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel.toAlgorithm? with
        | .ok k => k | .error _ => default
      rw [hAlg]
  subst hkT
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_rowWiseSum_execR 4 4 clientRowSumState
  rw [hfTA, hfT_run] at hadT
  simp only [Option.map_some, Option.some.injEq] at hadT
  have hsum26 : tileSum (fun j : Fin 4 => clientRowSumState.readMem ⟨"x"⟩ (1 * 4 + j.val)) = 26 := by
    simp [tileSum, Fin.sum_univ_four, clientRowSumState,
      BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]; dsimp only; rw [if_pos ⟨rfl, rfl⟩]; exact congrArg MemCell.real hsum26
  · rw [← hadL, hfLA_mem]; dsimp only; rw [if_pos ⟨rfl, rfl⟩]; exact congrArg MemCell.real hsum26
  · rw [← hadT, hfTA_mem]; simp [clientRowSumState]
  · rw [← hadL, hfLA_mem]; simp [clientRowSumState]

/-! ## Pair 5: RowWiseMax (Standard & Inlined) -/

/-- Concrete 2×4 row-max witness on row `pid = 1`:
row 1 = `[5, 12, 7, 8]` (max = 12), row 0 output sentinel `y[0] = 99`. -/
def clientRowMaxState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then
        MemCell.real (if o = 5 then 12 else ((o + 1 : Nat) : ℝ))
      else if r = ⟨"y"⟩ ∧ o = 0 then MemCell.real 99
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 1
    undef := fun _ _ => 0
    numPids := fun _ => 2 }

theorem client_pair5_rowWiseMax_variants :
    let P := tilelangReduceProjection 2 4 4 (by omega) (by omega) (by omega) (by omega)
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 4 4).kernel rowWiseMaxKernel .triv clientRowMaxState ∧
    CrossFrontendEquiv tritonProjection P
      (VeriTile.Bench.Examples.RowWiseMax.inlinedIO 4 4).kernel rowWiseMaxInlinedKernel .triv clientRowMaxState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 4 4).kernel .triv clientRowMaxState = some fT ∧
      (tilelangReduceFrontend 2 4 4).run rowWiseMaxKernel .triv clientRowMaxState = some fL ∧
      fT.mem ⟨"y"⟩ 1 = MemCell.real 12 ∧
      fL.mem ⟨"y"⟩ 1 = MemCell.real 12 ∧
      fT.mem ⟨"y"⟩ 0 = MemCell.real 99 ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real 99) := by
  dsimp only
  have h1 := rowWiseMax_crossFrontend_equiv 2 4 4 (by omega) (by omega) (by omega) (by omega) clientRowMaxState (by decide)
  have h2 := rowWiseMaxInlined_crossFrontend_equiv 2 4 4 (by omega) (by omega) (by omega) (by omega) clientRowMaxState (by decide)
  refine ⟨h1, h2, ?_⟩
  obtain ⟨kT, kL, hT_low, hL_low, _, _, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, _⟩ := h1
  have hadT := tritonProjection.adequate _ _ hT_low .triv clientRowMaxState
  have hadL := (tilelangReduceProjection 2 4 4 (by omega) (by omega) (by omega) (by omega)).adequate
    _ _ hL_low .triv clientRowMaxState
  have hneSum : rowWiseMaxKernel ≠ rowWiseSumKernel := by
    intro h
    have := congrArg (fun p : Program => match p.definition with | .direct f => f.name | _ => .anonymous) h
    simp [rowWiseMaxKernel, rowWiseSumKernel] at this
  have hneRev : rowWiseMaxKernel ≠ rowWiseSumReversedKernel := by
    intro h
    have := congrArg (fun p : Program => match p.definition with | .direct f => f.name | _ => .anonymous) h
    simp [rowWiseMaxKernel, rowWiseSumReversedKernel] at this
  have hkL : kL = tilelangRowMaxAlg 2 4 4 := by
    simp [tilelangReduceProjection, hneSum, hneRev] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangRowMaxAlg_execR_inBounds .triv 2 4 4 (by omega) clientRowMaxState (by decide)
  rw [hfLA, hfL_run] at hadL
  simp only [Option.map_some, Option.some.injEq] at hadL
  have hkT : kT = (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 4 4).kernel.toAlgKernel := by
    change (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 4 4).kernel.toAlgorithm?.toOption = some kT at hT_low
    cases hAlg : (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 4 4).kernel.toAlgorithm? with
    | error e => simp [hAlg, Except.toOption] at hT_low
    | ok a =>
      simp only [hAlg, Except.toOption, Option.some.injEq] at hT_low
      subst hT_low
      change a = match (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 4 4).kernel.toAlgorithm? with
        | .ok k => k | .error _ => default
      rw [hAlg]
  subst hkT
  obtain ⟨fTA, hfTA, hfTA_mem⟩ := triton_rowWiseMax_execR 4 4 (by omega) clientRowMaxState
  rw [hfTA, hfT_run] at hadT
  simp only [Option.map_some, Option.some.injEq] at hadT
  have hmax12 : TiledReduction.tileMax (by omega : 0 < 4)
      (fun j : Fin 4 => clientRowMaxState.readMem ⟨"x"⟩ (1 * 4 + j.val)) = 12 := by
    apply le_antisymm
    · unfold TiledReduction.tileMax
      dsimp only
      refine Finset.sup'_le _ _ (fun j _ => ?_)
      fin_cases j <;>
        simp [clientRowMaxState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of] <;>
        norm_num
    · unfold TiledReduction.tileMax
      dsimp only
      have hle := Finset.le_sup' (f := fun j : Fin 4 => clientRowMaxState.readMem ⟨"x"⟩ (1 * 4 + j.val))
        (Finset.mem_univ (⟨1, by omega⟩ : Fin 4))
      simpa [clientRowMaxState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of] using hle
  refine ⟨fT, fL, hfT_run, hfL_run, ?_, ?_, ?_, ?_⟩
  · rw [← hadT, hfTA_mem]; dsimp only; rw [if_pos ⟨rfl, rfl⟩]; exact congrArg MemCell.real hmax12
  · rw [← hadL, hfLA_mem]; dsimp only; rw [if_pos ⟨rfl, rfl⟩]; exact congrArg MemCell.real hmax12
  · rw [← hadT, hfTA_mem]; simp [clientRowMaxState]
  · rw [← hadL, hfLA_mem]; simp [clientRowMaxState]

/-! ## Pairs 6 & 7: SoftmaxStable, NaiveSoftmax, BatchSoftmax, OnlineSoftmax -/

/-- Concrete 2×2 softmax witness on row `pid = 1`:
row 1 = `[0, Real.log 3]` (`exp = [1, 3]`, softmax = `[1/4, 3/4]`), row 0 sentinel `y[0] = 99`. -/
def clientSoftmaxState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real (if o = 3 then Real.log 3 else 0)
      else if r = ⟨"y"⟩ ∧ o = 0 then MemCell.real 99
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 1
    undef := fun _ _ => 0
    numPids := fun _ => 2 }

private theorem clientSoftmax_eval_0 :
    naiveSoftmaxMath (fun j : Fin 2 => clientSoftmaxState.readMem ⟨"x"⟩ (1 * 2 + j.val)) ⟨0, by omega⟩ =
      (1 / 4 : ℝ) := by
  have hlog : Real.exp (Real.log 3) = 3 := Real.exp_log (by norm_num)
  simp [naiveSoftmaxMath, Fin.sum_univ_two, clientSoftmaxState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of, hlog]
  norm_num

private theorem clientSoftmax_eval_1 :
    naiveSoftmaxMath (fun j : Fin 2 => clientSoftmaxState.readMem ⟨"x"⟩ (1 * 2 + j.val)) ⟨1, by omega⟩ =
      (3 / 4 : ℝ) := by
  have hlog : Real.exp (Real.log 3) = 3 := Real.exp_log (by norm_num)
  simp [naiveSoftmaxMath, Fin.sum_univ_two, clientSoftmaxState,
    BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of, hlog]
  norm_num

private theorem clientSoftmax_readback_of_equiv {fm : Form} {pT : ComputeKernel}
    (heq : CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection fm 2 2 (by omega) (by omega) (by omega))
      pT fm.source .triv clientSoftmaxState) :
    ∃ fT fL,
      tritonFrontend.run pT .triv clientSoftmaxState = some fT ∧
      (tilelangSoftmaxFrontend fm 2 2).run fm.source .triv clientSoftmaxState = some fL ∧
      fT.mem ⟨"y"⟩ 2 = MemCell.real (1 / 4 : ℝ) ∧
      fL.mem ⟨"y"⟩ 2 = MemCell.real (1 / 4 : ℝ) ∧
      fT.mem ⟨"y"⟩ 3 = MemCell.real (3 / 4 : ℝ) ∧
      fL.mem ⟨"y"⟩ 3 = MemCell.real (3 / 4 : ℝ) ∧
      fT.mem ⟨"y"⟩ 0 = MemCell.real 99 ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real 99 := by
  obtain ⟨kT, kL, hT_low, hL_low, _, hout, ⟨fT, hfT_run⟩, ⟨fL, hfL_run⟩, hobs⟩ := heq
  have hkL : kL = tilelangSoftmaxAlg 2 2 := by
    simp [tilelangSoftmaxProjection] at hL_low
    exact hL_low.symm
  subst hkL
  obtain ⟨fLA, hfLA, hfLA_mem⟩ := tilelangSoftmaxAlg_execR_inBounds .triv 2 2 clientSoftmaxState (by decide)
  have hadL := (tilelangSoftmaxProjection fm 2 2 (by omega) (by omega) (by omega)).adequate
    _ _ hL_low .triv clientSoftmaxState
  rw [hfLA, hfL_run] at hadL
  simp only [Option.map_some, Option.some.injEq] at hadL
  let obsL : Fin (tritonFrontend.outputs pT).length → Nat → MemCell :=
    fun j n => fLA.mem ((tritonFrontend.outputs pT).get j) n
  have hR : GridOutput .triv (tilelangSoftmaxAlg 2 2) .single clientSoftmaxState
      (fun m j n => m ((tritonFrontend.outputs pT).get j) n) obsL := by
    rw [ambientOutput, hfLA]
    exact ⟨fLA, rfl, rfl⟩
  have hL := (hobs obsL).mpr hR
  rw [ambientOutput] at hL
  obtain ⟨fTA, hfTA, hfTA_obs⟩ := hL
  have hadT := tritonProjection.adequate _ _ hT_low .triv clientSoftmaxState
  rw [hfTA, hfT_run] at hadT
  simp only [Option.map_some, Option.some.injEq] at hadT
  have hout_eq : tritonFrontend.outputs pT = [⟨"y"⟩] := hout
  have hi : 0 < (tritonFrontend.outputs pT).length := by rw [hout_eq]; exact Nat.zero_lt_one
  have hreg : (tritonFrontend.outputs pT).get ⟨0, hi⟩ = ⟨"y"⟩ := by simp [hout_eq]
  have hT_eq_L : ∀ o, fT.mem ⟨"y"⟩ o = fLA.mem ⟨"y"⟩ o := by
    intro o
    have hc := congrFun (congrFun hfTA_obs ⟨0, hi⟩) o
    dsimp only [obsL] at hc
    rw [hreg] at hc
    rw [← hadT, hc]
  have hL_2 : fLA.mem ⟨"y"⟩ 2 = MemCell.real (1 / 4 : ℝ) := by
    rw [hfLA_mem]
    simp only [clientSoftmaxState, Nat.one_mul, Nat.le_refl,
      show (2 : Nat) < 2 + 2 by omega, and_self, ↓reduceDIte]
    exact congrArg MemCell.real clientSoftmax_eval_0
  have hL_3 : fLA.mem ⟨"y"⟩ 3 = MemCell.real (3 / 4 : ℝ) := by
    rw [hfLA_mem]
    simp only [clientSoftmaxState, Nat.one_mul,
      show (2 : Nat) ≤ 3 by omega, show (3 : Nat) < 2 + 2 by omega, and_self, ↓reduceDIte]
    exact congrArg MemCell.real clientSoftmax_eval_1
  have hL_0 : fLA.mem ⟨"y"⟩ 0 = MemCell.real 99 := by
    rw [hfLA_mem]
    simp [clientSoftmaxState]
  refine ⟨fT, fL, hfT_run, hfL_run,
    (hT_eq_L 2).trans hL_2, by rw [← hadL]; exact hL_2,
    (hT_eq_L 3).trans hL_3, by rw [← hadL]; exact hL_3,
    (hT_eq_L 0).trans hL_0, by rw [← hadL]; exact hL_0⟩

theorem client_pair6_softmaxStable_and_naive :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .stable 2 2 (by omega) (by omega) (by omega))
      (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 2).kernel
      VeriTile.Bench.TileLang.Examples.Softmax.stableKernel .triv clientSoftmaxState ∧
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .naive 2 2 (by omega) (by omega) (by omega))
      (VeriTile.Bench.Examples.SoftmaxStableCorrect.naiveIO 2).kernel
      VeriTile.Bench.TileLang.Examples.Softmax.naiveKernel .triv clientSoftmaxState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 2).kernel .triv clientSoftmaxState = some fT ∧
      (tilelangSoftmaxFrontend .stable 2 2).run
        VeriTile.Bench.TileLang.Examples.Softmax.stableKernel .triv clientSoftmaxState = some fL ∧
      fT.mem ⟨"y"⟩ 2 = MemCell.real (1 / 4 : ℝ) ∧
      fL.mem ⟨"y"⟩ 2 = MemCell.real (1 / 4 : ℝ) ∧
      fT.mem ⟨"y"⟩ 3 = MemCell.real (3 / 4 : ℝ) ∧
      fL.mem ⟨"y"⟩ 3 = MemCell.real (3 / 4 : ℝ) ∧
      fT.mem ⟨"y"⟩ 0 = MemCell.real 99 ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real 99) := by
  have hS := softmaxStable_crossFrontend_equiv 2 2 (by omega) (by omega) (by omega) clientSoftmaxState (by decide)
  have hN := softmaxNaive_crossFrontend_equiv 2 2 (by omega) (by omega) (by omega) clientSoftmaxState (by decide)
  exact ⟨hS, hN, clientSoftmax_readback_of_equiv (fm := .stable) hS⟩

theorem client_pair7_onlineSoftmax_and_batch :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .batch 2 2 (by omega) (by omega) (by omega))
      (VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmaxIO 2).kernel
      VeriTile.Bench.TileLang.Examples.Softmax.batchKernel .triv clientSoftmaxState ∧
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .online 2 2 (by omega) (by omega) (by omega))
      (VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO 2).kernel
      VeriTile.Bench.TileLang.Examples.Softmax.onlineKernel .triv clientSoftmaxState ∧
    (∃ fT fL,
      tritonFrontend.run (VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO 2).kernel .triv clientSoftmaxState = some fT ∧
      (tilelangSoftmaxFrontend .online 2 2).run
        VeriTile.Bench.TileLang.Examples.Softmax.onlineKernel .triv clientSoftmaxState = some fL ∧
      fT.mem ⟨"y"⟩ 2 = MemCell.real (1 / 4 : ℝ) ∧
      fL.mem ⟨"y"⟩ 2 = MemCell.real (1 / 4 : ℝ) ∧
      fT.mem ⟨"y"⟩ 3 = MemCell.real (3 / 4 : ℝ) ∧
      fL.mem ⟨"y"⟩ 3 = MemCell.real (3 / 4 : ℝ) ∧
      fT.mem ⟨"y"⟩ 0 = MemCell.real 99 ∧
      fL.mem ⟨"y"⟩ 0 = MemCell.real 99) := by
  have hB := batchSoftmax_crossFrontend_equiv 2 2 (by omega) (by omega) (by omega) clientSoftmaxState (by decide)
  have hO := onlineSoftmax_crossFrontend_equiv 2 2 (by omega) (by omega) (by omega) clientSoftmaxState (by decide)
  exact ⟨hB, hO, clientSoftmax_readback_of_equiv (fm := .online) hO⟩

/-! ## All 8 Universal (`∀ P₂`) Negative Controls -/

theorem client_negative_controls_all :
    (∀ P₂ : Projection tilelangBoundVAddFrontend,
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel
          vectorAddChangedBlockBoundKernel .triv negVAddState) ∧
    (∀ P₂ : Projection (tilelangVectorAddFrontend 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel
          vectorAddKernel .triv negVAddState) ∧
    (∀ P₂ : Projection (tilelangReduceFrontend 1 4 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel
          rowWiseSumKernel .triv negReduceState) ∧
    (∀ P₂ : Projection (tilelangSoftmaxFrontend .stable 1 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel
          VeriTile.Bench.TileLang.Examples.Softmax.stableKernel .triv negSoftmaxState) ∧
    (∀ P₂ : Projection (tilelangVectorAddFrontend 1),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.VectorAdd.addIO 1).kernel
          vectorSubKernel .triv negVSubState) ∧
    (∀ P₂ : Projection (tilelangFusedSiLUFrontend 1),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 1).kernel
          fusedSiLUNoResidualKernel .triv negSiLUState) ∧
    (∀ P₂ : Projection (tilelangFusedSwigluFrontend 1 0),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 0 1).kernel
          fusedSwigluUnmaskedKernel .triv negSwigluState) ∧
    (∀ P₂ : Projection (tilelangReduceFrontend 1 4 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel
          rowWiseSumWrongAxisKernel .triv negReduceState) ∧
    (∀ P₂ : Projection (tilelangReduceFrontend 1 4 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel
          rowWiseSumDoubledStoreKernel .triv negReduceState) ∧
    (∀ P₂ : Projection (tilelangReduceFrontend 1 4 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 4 4).kernel
          rowWiseMaxDoubledStoreKernel .triv negReduceState) ∧
    (∀ P₂ : Projection (tilelangSoftmaxFrontend .stable 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel
          softmaxStableWrongNormKernel .triv negSoftmaxState) ∧
    (∀ P₂ : Projection (tilelangSoftmaxFrontend .online 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO 4).kernel
          onlineSoftmaxMissingRescaleKernel .triv negSoftmaxState) ∧
    (∀ P₂ : Projection (tilelangVectorAddTiledFrontend 4 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel
          vectorAddTiledSubKernel .triv negVAddState) :=
  ⟨neg_changed_block_size_bound_vectorAdd_quoted,
   neg_changed_block_size_bound_vectorAdd_param,
   neg_changed_block_size_bound_rowWiseSum,
   neg_changed_block_size_bound_softmax,
   neg_mutated_store_vectorSub_not_crossFrontend,
   neg_dropped_residual_fusedSiLU_not_crossFrontend,
   neg_unmasked_tail_fusedSwiglu_not_crossFrontend,
   neg_wrong_axis_rowWiseSum_not_crossFrontend,
   neg_pin_rejects_rowWiseSum_doubledStore.2.2.2,
   neg_pin_rejects_rowWiseMax_doubledStore.2.2.2,
   neg_pin_rejects_softmaxStable_wrongNorm.2.2.2,
   neg_pin_rejects_onlineSoftmax_missingRescale.2.2.2,
   neg_pin_rejects_vectorAddTiled_sub.2.2.2⟩

/-! ## Axiom and Trust-Assumption Audits -/

#axiomsClean client_pair1_vectorAdd_all_variants
#axiomsClean client_pair2_fusedSiLU
#axiomsClean client_pair3_fusedSwiglu_with_tail
#axiomsClean client_pair4_rowWiseSum_variants
#axiomsClean client_pair5_rowWiseMax_variants
#axiomsClean client_pair6_softmaxStable_and_naive
#axiomsClean client_pair7_onlineSoftmax_and_batch
#axiomsClean client_negative_controls_all

/--
info: Trust assumptions used by client_pair1_vectorAdd_all_variants:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair1_vectorAdd_all_variants

/--
info: Trust assumptions used by client_pair2_fusedSiLU:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair2_fusedSiLU

/--
info: Trust assumptions used by client_pair3_fusedSwiglu_with_tail:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair3_fusedSwiglu_with_tail

/--
info: Trust assumptions used by client_pair4_rowWiseSum_variants:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair4_rowWiseSum_variants

/--
info: Trust assumptions used by client_pair5_rowWiseMax_variants:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair5_rowWiseMax_variants

/--
info: Trust assumptions used by client_pair6_softmaxStable_and_naive:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair6_softmaxStable_and_naive

/--
info: Trust assumptions used by client_pair7_onlineSoftmax_and_batch:
  none
-/
#guard_msgs in
#print_trust_assumptions client_pair7_onlineSoftmax_and_batch

/--
info: Trust assumptions used by client_negative_controls_all:
  none
-/
#guard_msgs in
#print_trust_assumptions client_negative_controls_all

end
end VeriTile.Bench.Equiv.Examples.Client
