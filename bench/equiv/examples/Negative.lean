import bench.equiv.examples.Elementwise
import bench.equiv.examples.Reduce
import bench.equiv.examples.Softmax
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K-L.7 Negative Controls (`#234`): Changed Block Size Bound & Mutated AST Refutations

Every negative theorem in this module is proved **universally over every `Projection P₂`**
(`∀ P₂ : Projection F, ¬ CrossFrontendEquiv tritonProjection P₂ pT pL .triv s`):
no choice of lowering `P₂` can reconcile a Triton kernel with a semantically inequivalent
TileLang kernel, because `Projection.adequate` forces `P₂` to preserve the TileLang
interpreter's final memory state.

## Required `#234` Acceptance Negatives (Changed Block Size Bound)
1. `neg_changed_block_size_bound_vectorAdd_quoted`: a literal quoted `tilelang { ... }`
   kernel `vectorAddChangedBlockBoundKernel` with changed block size bound `2`
   (`with T.Kernel(2, threads=1)`) is NOT equivalent to Triton `(VectorAdd.addIO 4).kernel`
   (block size `4`) under `tilelangBoundVAddFrontend`: lane `2` stays untouched (`0`) on the
   TileLang side while Triton stores `30 + 3 = 33 ≠ 0`.
2. `neg_changed_block_size_bound_vectorAdd_param`: same quoted `vectorAddKernel` bound to
   block size `2` (`tilelangVectorAddFrontend 2`) vs Triton `(VectorAdd.addIO 4).kernel`.
3. `neg_changed_block_size_bound_rowWiseSum`: K-L.3 `rowWiseSumKernel` with changed block
   size bound `B = 2` (`tilelangReduceFrontend 1 4 2`) vs Triton `(RowWiseSum.rowWiseSumIO 4 4).kernel`:
   TileLang reduces 2 elements (`1 + 2 = 3`) while Triton reduces 4 elements (`1 + 2 + 3 + 4 = 10`).
4. `neg_changed_block_size_bound_softmax`: K-L.4 `Softmax.stableKernel` with changed block
   size bound `B = 2` (`tilelangSoftmaxFrontend .stable 1 2`) vs Triton
   `(SoftmaxStableCorrect.stableIO 4).kernel`: on an all-zero row, TileLang writes `1/2`
   while Triton writes `1/4`.

## Structural / Mutated-AST Negative Controls
5. `neg_mutated_store_vectorSub_not_crossFrontend`: mutating `Out[i] = x + y` to
   `Out[i] = x - y` (`vectorSubKernel`) disagrees at `out[0]` (`13 ≠ 7`).
6. `neg_dropped_residual_fusedSiLU_not_crossFrontend`: dropping `+ residual`
   (`fusedSiLUNoResidualKernel`) disagrees at `out[0]` (`5 ≠ 0`).
7. `neg_unmasked_tail_fusedSwiglu_not_crossFrontend`: dropping the `i < N` store guard
   (`fusedSwigluUnmaskedKernel`) corrupts inactive tail cell `out[0]` (`7 ≠ 0`).
8. `neg_wrong_axis_rowWiseSum_not_crossFrontend`: reducing over `dim=0`
   (`rowWiseSumWrongAxisKernel`) is rejected by `Reduce.runCTA` (`none`), while Triton
   succeeds. -/

namespace VeriTile.Bench.Equiv.Examples.Negative

open VeriTile.Triton
open VeriTile.Triton.TiledReduction
open VeriTile.Triton.TiledSoftmax
open VeriTile.TileLang
open VeriTile.Equiv
open VeriTile.Equiv.CrossFrontend
open VeriTile.Bench.Equiv.Examples.Elementwise
open VeriTile.Bench.Equiv.Examples.Reduce
open VeriTile.Bench.Equiv.Examples.Softmax
open VeriTile.Bench.TileLang.Examples.Elementwise
open VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.Bench.TileLang.Examples.Softmax

noncomputable section

/-! ## Section 1: Universal Refutation Lemmas -/

/-- Universal refutation when Triton lowers & executes to `fT`, TileLang's real frontend
produces memory `memL`, and the two disagree on a Triton-declared output cell. -/
theorem not_crossFrontend_of_output_ne
    {F₂ : FrontendSemantics Program} {pT : ComputeKernel} {pL : Program}
    {kT : AlgKernel} {s fT : BlockState} {memL : RegionName → Nat → MemCell} {i o : Nat}
    (hT_low : tritonProjection.lower pT = some kT)
    (hT_exec : execR .triv kT s = some fT)
    (hL_mem : (F₂.run pL .triv s).map BlockState.mem = some memL)
    (hi : i < (tritonFrontend.outputs pT).length)
    (hne : fT.mem ((tritonFrontend.outputs pT).get ⟨i, hi⟩) o ≠
           memL ((tritonFrontend.outputs pT).get ⟨i, hi⟩) o) :
    ∀ P₂ : Projection F₂, ¬ CrossFrontendEquiv tritonProjection P₂ pT pL .triv s := by
  intro P₂ ⟨k₁, k₂, hlow₁, hlow₂, _, _, _, _, hobs⟩
  rw [hT_low] at hlow₁
  cases hlow₁
  let obsT : Fin (tritonFrontend.outputs pT).length → Nat → MemCell :=
    fun j n => fT.mem ((tritonFrontend.outputs pT).get j) n
  have h1 : GridOutput .triv kT .single s
      (fun m j n => m ((tritonFrontend.outputs pT).get j) n) obsT := by
    rw [ambientOutput, hT_exec]
    exact ⟨fT, rfl, rfl⟩
  have h2 := (hobs obsT).mp h1
  rw [ambientOutput] at h2
  obtain ⟨f₂, hf₂, hobs₂⟩ := h2
  have had := P₂.adequate pL k₂ hlow₂ .triv s
  rw [hf₂] at had
  have hmem : f₂.mem = memL := by
    have hEq := had.trans hL_mem
    simpa only [Option.map_some, Option.some.injEq] using hEq
  have hcell := congrFun (congrFun hobs₂ ⟨i, hi⟩) o
  dsimp only [obsT] at hcell
  rw [hmem] at hcell
  exact hne hcell.symm

/-- Universal refutation when TileLang's real frontend rejects `pL` (`F₂.run pL .triv s = none`). -/
theorem not_crossFrontend_of_right_none
    {F₂ : FrontendSemantics Program} {pT : ComputeKernel} {pL : Program} {s : BlockState}
    (hL_none : F₂.run pL .triv s = none) :
    ∀ P₂ : Projection F₂, ¬ CrossFrontendEquiv tritonProjection P₂ pT pL .triv s := by
  intro P₂ ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩
  rw [hL_none] at hv
  cases hv

private theorem memCell_real_ne {a b : ℝ} (h : a ≠ b) :
    MemCell.real a ≠ MemCell.real b := by
  intro heq
  have := congrArg (fun c : MemCell => c.readAs .real) heq
  simp [MemCell.real, MemCell.of, MemCell.readAs] at this
  exact h (Option.some.inj this)

/-! ## Section 2: Required `#234` Acceptance Negatives (Changed Block Size Bound) -/

/-- Literal quoted TileLang VectorAdd kernel whose block size bound has been changed
from `4` to `2` (`with T.Kernel(2, threads=1)`). -/
def vectorAddChangedBlockBoundKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def vector_add(X, Y): {
    X: T.Tensor([2], T.float32);
    Y: T.Tensor([2], T.float32);
    Out = T.empty([2], T.float32);
    with T.Kernel(2, threads=1) as i: {
      x = X[i];
      y = Y[i];
      Out[i] = x + y
    };
    return Out
  }
}

theorem vectorAddChangedBlockBoundKernel_eq_bound :
    vectorAddChangedBlockBoundKernel = vectorAddBound 2 := rfl

/-- Concrete 4-element VectorAdd witness state:
`x = [10, 20, 30, 40]`, `y = [1, 2, 3, 4]`, initial `out = [0, 0, 0, 0]`, `pid = 0`. -/
def negVAddState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real ((o + 1 : Nat) * 10 : ℝ)
      else if r = ⟨"y"⟩ then MemCell.real ((o + 1 : Nat) : ℝ)
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

private theorem triton_addIO_lower_neg (B : Nat) (hB : B ≤ 2 ^ 31) :
    tritonProjection.lower (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel =
      some (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgKernel := by
  obtain ⟨k, _, hlow, _⟩ := vectorAdd_crossFrontend_equiv B hB negVAddState rfl
  have hdef : (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgorithm?.toOption = some k := hlow
  cases hAlg : (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgorithm? with
  | error e => simp [hAlg, Except.toOption] at hdef
  | ok a =>
    change (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgorithm?.toOption =
      some (match (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgorithm? with
        | .ok k => k | .error _ => default)
    rw [hAlg]
    rfl

private theorem triton_addIO_outputs (B : Nat) (hB : B ≤ 2 ^ 31) :
    tritonFrontend.outputs (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel = [⟨"out"⟩] := by
  obtain ⟨_, _, _, _, _, hout, _⟩ := vectorAdd_crossFrontend_equiv B hB negVAddState rfl
  exact hout

/-- **Required `#234` Acceptance Negative 1 (Changed Block Size Bound — Quoted AST):**
Changing the block size bound in the quoted TileLang AST from `4` to `2`
(`vectorAddChangedBlockBoundKernel`, with `with T.Kernel(2, threads=1)`) breaks cross-frontend
equivalence with Triton `(VectorAdd.addIO 4).kernel` for **every** `Projection P₂`.
At offset `2`, Triton writes `30 + 3 = 33` whereas TileLang leaves `out[2] = 0` untouched. -/
theorem neg_changed_block_size_bound_vectorAdd_quoted :
    ∀ P₂ : Projection tilelangBoundVAddFrontend,
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel
          vectorAddChangedBlockBoundKernel .triv negVAddState := by
  have hT_low := triton_addIO_lower_neg 4 (by omega)
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_addIO_execR 4 negVAddState
  have hL_low : (tilelangBoundVAddProjection 2 (by omega)).lower vectorAddChangedBlockBoundKernel =
      some (tilelangVectorAddAlg 2) := by
    rw [vectorAddChangedBlockBoundKernel_eq_bound]
    simp [tilelangBoundVAddProjection]
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangVectorAddAlg_execR .triv 2 negVAddState
  have hL_mem : (tilelangBoundVAddFrontend.run vectorAddChangedBlockBoundKernel .triv negVAddState).map
      BlockState.mem = some fL.mem := by
    have had := (tilelangBoundVAddProjection 2 (by omega)).adequate _ _ hL_low .triv negVAddState
    rw [hfL] at had
    exact had.symm
  have hout := triton_addIO_outputs 4 (by omega)
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  refine not_crossFrontend_of_output_ne (o := 2) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel).get ⟨0, hi⟩ =
      ⟨"out"⟩ := by
    simp [hout]
  rw [hreg, hfT_mem, hfL_mem]
  simp only [negVAddState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  have hne : ((2 + 1 : Nat) * 10 : ℝ) + ((2 + 1 : Nat) : ℝ) ≠ (0 : ℝ) := by norm_num
  simpa [MemCell.real, MemCell.of] using memCell_real_ne hne

/-- **Required `#234` Acceptance Negative 2 (Changed Block Size Bound — Parameterized AST):**
Binding the same quoted `vectorAddKernel` to a changed block size bound `2`
(`tilelangVectorAddFrontend 2`) instead of `4` is NOT equivalent to Triton
`(VectorAdd.addIO 4).kernel` for **every** `Projection P₂`. -/
theorem neg_changed_block_size_bound_vectorAdd_param :
    ∀ P₂ : Projection (tilelangVectorAddFrontend 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel
          vectorAddKernel .triv negVAddState := by
  have hT_low := triton_addIO_lower_neg 4 (by omega)
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_addIO_execR 4 negVAddState
  have hL_low : (tilelangVectorAddProjection 2 (by omega)).lower vectorAddKernel =
      some (tilelangVectorAddAlg 2) := by
    simp [tilelangVectorAddProjection]
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangVectorAddAlg_execR .triv 2 negVAddState
  have hL_mem : ((tilelangVectorAddFrontend 2).run vectorAddKernel .triv negVAddState).map
      BlockState.mem = some fL.mem := by
    have had := (tilelangVectorAddProjection 2 (by omega)).adequate _ _ hL_low .triv negVAddState
    rw [hfL] at had
    exact had.symm
  have hout := triton_addIO_outputs 4 (by omega)
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  refine not_crossFrontend_of_output_ne (o := 2) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel).get ⟨0, hi⟩ =
      ⟨"out"⟩ := by
    simp [hout]
  rw [hreg, hfT_mem, hfL_mem]
  simp only [negVAddState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  have hne : ((2 + 1 : Nat) * 10 : ℝ) + ((2 + 1 : Nat) : ℝ) ≠ (0 : ℝ) := by norm_num
  simpa [MemCell.real, MemCell.of] using memCell_real_ne hne

/-- Concrete 4-element row-reduction witness state:
`x = [1, 2, 3, 4]`, `y = [0]`, `pid = 0`. -/
def negReduceState : BlockState :=
  { mem := fun r o =>
      if r = ⟨"x"⟩ then MemCell.real ((o + 1 : Nat) : ℝ)
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

/-- **Required `#234` Acceptance Negative 3 (Changed Block Size Bound — RowWiseSum):**
Changing the TileLang reduction block size bound from `B = 4` to `B = 2`
(`tilelangReduceFrontend 1 4 2`) makes `rowWiseSumKernel` sum only `[1, 2] = 3` while
Triton `(RowWiseSum.rowWiseSumIO 4 4).kernel` sums `[1, 2, 3, 4] = 10` (`10 ≠ 3`),
refuting `CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_changed_block_size_bound_rowWiseSum :
    ∀ P₂ : Projection (tilelangReduceFrontend 1 4 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel
          rowWiseSumKernel .triv negReduceState := by
  obtain ⟨kT, _, hT_low, _, _, hout, _⟩ :=
    rowWiseSum_crossFrontend_equiv 1 4 4 (by omega) (by omega) (by omega) (by omega) negReduceState (by decide)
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
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_rowWiseSum_execR 4 4 negReduceState
  have hL_low : (tilelangReduceProjection 1 4 2 (by omega) (by omega) (by omega) (by omega)).lower
      rowWiseSumKernel = some (tilelangRowSumAlg 1 4 2) := by
    simp [tilelangReduceProjection]
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangRowSumAlg_execR_inBounds .triv 1 4 2 negReduceState (by decide)
  have hL_mem : ((tilelangReduceFrontend 1 4 2).run rowWiseSumKernel .triv negReduceState).map
      BlockState.mem = some fL.mem := by
    have had := (tilelangReduceProjection 1 4 2 (by omega) (by omega) (by omega) (by omega)).adequate
      _ _ hL_low .triv negReduceState
    rw [hfL] at had
    exact had.symm
  have hout' : tritonFrontend.outputs (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel =
      [⟨"y"⟩] := hout
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel).length := by
    rw [hout']; exact Nat.zero_lt_one
  refine not_crossFrontend_of_output_ne (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel).get ⟨0, hi⟩ =
      ⟨"y"⟩ := by
    simp [hout']
  rw [hreg, hfT_mem, hfL_mem]
  have hne : tileSum (fun j : Fin 4 => negReduceState.readMem ⟨"x"⟩ (0 * 4 + j.val)) ≠
      tileSum (fun j : Fin 2 => negReduceState.readMem ⟨"x"⟩ (0 * 4 + j.val)) := by
    simp [tileSum, Fin.sum_univ_four, Fin.sum_univ_two, negReduceState,
      BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
    norm_num
  simpa [negReduceState] using memCell_real_ne hne

/-- Concrete all-zero softmax witness state (`x = [0, 0, 0, 0]`, `pid = 0`). -/
def negSoftmaxState : BlockState :=
  { mem := fun _ _ => MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

/-- **Required `#234` Acceptance Negative 4 (Changed Block Size Bound — SoftmaxStable):**
Changing the TileLang softmax block size bound from `B = 4` to `B = 2`
(`tilelangSoftmaxFrontend .stable 1 2`) produces `y[0] = 1/2` while Triton
`(SoftmaxStableCorrect.stableIO 4).kernel` produces `y[0] = 1/4` (`1/4 ≠ 1/2`),
refuting `CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_changed_block_size_bound_softmax :
    ∀ P₂ : Projection (tilelangSoftmaxFrontend .stable 1 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel
          VeriTile.Bench.TileLang.Examples.Softmax.stableKernel .triv negSoftmaxState := by
  obtain ⟨kT, kL4, hT_low, hL4_low, _, hout, _, _, hobs4⟩ :=
    softmaxStable_crossFrontend_equiv 1 4 (by omega) (by omega) (by omega) negSoftmaxState (by decide)
  have hkL4 : kL4 = tilelangSoftmaxAlg 1 4 := by
    simp [tilelangSoftmaxProjection, Form.source] at hL4_low
    exact hL4_low.symm
  subst hkL4
  obtain ⟨fT4, hfT4, hfT4_mem⟩ := tilelangSoftmaxAlg_execR_inBounds .triv 1 4 negSoftmaxState (by decide)
  have hT_exec : ∃ fT, execR .triv kT negSoftmaxState = some fT ∧
      fT.mem ⟨"y"⟩ 0 = MemCell.real (1 / 4 : ℝ) := by
    let obsL : Fin (tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel).length →
        Nat → MemCell :=
      fun j n => fT4.mem ((tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel).get j) n
    have hR : GridOutput .triv (tilelangSoftmaxAlg 1 4) .single negSoftmaxState
        (fun m j n => m ((tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel).get j) n) obsL := by
      rw [ambientOutput, hfT4]
      exact ⟨fT4, rfl, rfl⟩
    have hL := (hobs4 obsL).mpr hR
    rw [ambientOutput] at hL
    obtain ⟨fT, hfT, hfT_obs⟩ := hL
    refine ⟨fT, hfT, ?_⟩
    have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel).length := by
      rw [hout]; exact Nat.zero_lt_one
    have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel).get ⟨0, hi⟩ =
        ⟨"y"⟩ := by
      have hout_eq : tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel =
          [⟨"y"⟩] := hout
      simp [hout_eq]
    have hcell := congrFun (congrFun hfT_obs ⟨0, hi⟩) 0
    dsimp only [obsL] at hcell
    rw [hreg] at hcell
    rw [hcell, hfT4_mem]
    simp only [negSoftmaxState, naiveSoftmaxMath, Fin.sum_univ_four,
      BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of, Nat.zero_mul,
      Nat.le_refl, Nat.zero_add, Nat.zero_lt_succ, and_self, ↓reduceDIte]
    congr 2
    norm_num
  obtain ⟨fT, hfT, hfT_y0⟩ := hT_exec
  have hL_low : (tilelangSoftmaxProjection .stable 1 2 (by omega) (by omega) (by omega)).lower
      VeriTile.Bench.TileLang.Examples.Softmax.stableKernel = some (tilelangSoftmaxAlg 1 2) := by
    simp [tilelangSoftmaxProjection, Form.source]
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangSoftmaxAlg_execR_inBounds .triv 1 2 negSoftmaxState (by decide)
  have hL_mem : ((tilelangSoftmaxFrontend .stable 1 2).run
      VeriTile.Bench.TileLang.Examples.Softmax.stableKernel .triv negSoftmaxState).map
      BlockState.mem = some fL.mem := by
    have had := (tilelangSoftmaxProjection .stable 1 2 (by omega) (by omega) (by omega)).adequate
      _ _ hL_low .triv negSoftmaxState
    rw [hfL] at had
    exact had.symm
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  refine not_crossFrontend_of_output_ne (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel).get ⟨0, hi⟩ =
      ⟨"y"⟩ := by
    have hout_eq : tritonFrontend.outputs (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel =
        [⟨"y"⟩] := hout
    simp [hout_eq]
  rw [hreg, hfT_y0, hfL_mem]
  have hfL_y0 : (if h : ({ name := "y" } : RegionName) = { name := "y" } ∧
      negSoftmaxState.pids 0 * 2 ≤ 0 ∧ 0 < negSoftmaxState.pids 0 * 2 + 2 then
      MemCell.real (naiveSoftmaxMath (fun j : Fin 2 => negSoftmaxState.readMem ⟨"x"⟩ (negSoftmaxState.pids 0 * 2 + j.val))
        ⟨0 - negSoftmaxState.pids 0 * 2, by omega⟩)
      else negSoftmaxState.mem ⟨"y"⟩ 0) = MemCell.real (1 / 2 : ℝ) := by
    simp only [negSoftmaxState, naiveSoftmaxMath, Fin.sum_univ_two,
      BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of, Nat.zero_mul,
      Nat.le_refl, Nat.zero_add, Nat.zero_lt_succ, and_self, ↓reduceDIte]
    congr 2
    norm_num
  dsimp only
  rw [hfL_y0]
  exact memCell_real_ne (by norm_num)

/-! ## Section 3: Structural / Mutated-AST Negative Controls -/

/-- Concrete 1-element witness state for `vectorSubKernel` (`x[0] = 10`, `y[0] = 3`). -/
def negVSubState : BlockState :=
  { mem := fun r _ =>
      if r = ⟨"x"⟩ then MemCell.real 10
      else if r = ⟨"y"⟩ then MemCell.real 3
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

/-- **Mutated Store Negative 5 (`vectorSubKernel`, `x - y` instead of `x + y`):**
Mutating the store expression in the quoted TileLang AST from `x + y` to `x - y` makes
TileLang write `10 - 3 = 7` while Triton writes `10 + 3 = 13`, refuting `CrossFrontendEquiv`
for **every** `Projection P₂`. -/
theorem neg_mutated_store_vectorSub_not_crossFrontend :
    ∀ P₂ : Projection (tilelangVectorAddFrontend 1),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.VectorAdd.addIO 1).kernel
          vectorSubKernel .triv negVSubState := by
  have hT_low := triton_addIO_lower_neg 1 (by omega)
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_addIO_execR 1 negVSubState
  let σ₀ := liftElemDist none 1 negVSubState
  have hYX : (`Y : Lean.Name).toString ≠ (`X : Lean.Name).toString := DSL.atomicName_toString_ne
  have hcta := vector_sub_cta .triv 1 (by omega) σ₀ (by simp [σ₀, liftElemDist, Dist.DistState.single])
    (fun _ => 10) (fun _ => 3) ⟨0, Nat.zero_lt_one⟩
    (by simp [σ₀, liftElemDist, addr, negVSubState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of])
    (by simp [σ₀, liftElemDist, addr, negVSubState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of, hYX])
  let σ₁ := σ₀.putCell (addr `Out 0) (Expr.storeCell .triv (.global 0) .fp32 .fp32 (some (10 - 3)))
  have hsched : runSchedule .triv (vectorSubBound 1) (List.finRange 1) σ₀ = .ok σ₁ := by
    have hfr : List.finRange 1 = [⟨0, Nat.zero_lt_one⟩] := rfl
    rw [hfr]
    simp only [runSchedule, hcta]
    rfl
  have hL_run : (tilelangVectorAddFrontend 1).run vectorSubKernel .triv negVSubState =
      some (projectElemDist negVSubState σ₁) := by
    change ((vectorSubKernel.bind [(`N, .integer 1)]).toOption.bind
      (fun bound => execBoundElemProgram bound none negVSubState)) = _
    rw [vectorSubKernel_bind]
    have hgrid : parseGrid1D (vectorSubBound 1) = some 1 := rfl
    simp only [Except.toOption, Option.bind, execBoundElemProgram, hgrid, Bind.bind]
    change (runSchedule .triv (vectorSubBound 1) (List.finRange 1) σ₀).toOption.bind
      (fun σ' => some (projectElemDist negVSubState σ')) = _
    rw [hsched]
    rfl
  have hL_mem : ((tilelangVectorAddFrontend 1).run vectorSubKernel .triv negVSubState).map
      BlockState.mem = some (projectElemDist negVSubState σ₁).mem := by
    rw [hL_run]; rfl
  have hout := triton_addIO_outputs 1 (by omega)
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.VectorAdd.addIO 1).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  refine not_crossFrontend_of_output_ne (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.VectorAdd.addIO 1).kernel).get ⟨0, hi⟩ =
      ⟨"out"⟩ := by
    simp [hout]
  rw [hreg, hfT_mem]
  have hTL_cell : (projectElemDist negVSubState σ₁).mem ⟨"out"⟩ 0 = MemCell.real (10 - 3 : ℝ) := by
    simp [projectElemDist, σ₁, addr, Dist.DistState.cell_putCell, Expr.storeCell,
      FloatDType.ofReal, FloatDType.storeValue,
      MemCell.eraseDType, MemCell.real, MemCell.of]
  rw [hTL_cell]
  simp only [negVSubState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  have hne : (10 : ℝ) + 3 ≠ 10 - 3 := by norm_num
  simpa [MemCell.real, MemCell.of] using memCell_real_ne hne

/-- Concrete 1-element witness state for `fusedSiLUNoResidualKernel`
(`x = 0, gate = 0, residual = 5`). -/
def negSiLUState : BlockState :=
  { mem := fun r _ =>
      if r = ⟨"residual"⟩ then MemCell.real 5
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

/-- **Dropped-Residual Negative 6 (`fusedSiLUNoResidualKernel`):**
Dropping `+ residual` in the quoted TileLang AST makes TileLang store `0` while Triton
stores `5 + 0 = 5`, refuting `CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_dropped_residual_fusedSiLU_not_crossFrontend :
    ∀ P₂ : Projection (tilelangFusedSiLUFrontend 1),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 1).kernel
          fusedSiLUNoResidualKernel .triv negSiLUState := by
  obtain ⟨kT, _, hT_low, _, _, hout, _⟩ :=
    fusedSiLU_crossFrontend_equiv 1 (by omega) negSiLUState rfl
  have hkT : kT = (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedMathKernel "x" "gate" "residual" "out" 1).toAlgKernel := by
    change (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 1).kernel.toAlgorithm?.toOption = some kT at hT_low
    rw [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO,
        VeriTile.Bench.Examples.FusedSiLUCorrect.fused_projection] at hT_low
    simp only [Except.toOption, Option.some.injEq] at hT_low
    exact hT_low.symm
  subst hkT
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_fusedSiLU_execR 1 negSiLUState
  let σ₀ := liftElemDist none 1 negSiLUState
  have hGX : (`Gate : Lean.Name).toString ≠ (`X : Lean.Name).toString := DSL.atomicName_toString_ne
  have hGY : (`Gate : Lean.Name).toString ≠ (`Y : Lean.Name).toString := DSL.atomicName_toString_ne
  have hRX : (`Residual : Lean.Name).toString ≠ (`X : Lean.Name).toString := DSL.atomicName_toString_ne
  have hRY : (`Residual : Lean.Name).toString ≠ (`Y : Lean.Name).toString := DSL.atomicName_toString_ne
  have hRG : (`Residual : Lean.Name).toString ≠ (`Gate : Lean.Name).toString := DSL.atomicName_toString_ne
  have hCX : (`Consts : Lean.Name).toString ≠ (`X : Lean.Name).toString := DSL.atomicName_toString_ne
  have hCY : (`Consts : Lean.Name).toString ≠ (`Y : Lean.Name).toString := DSL.atomicName_toString_ne
  have hCG : (`Consts : Lean.Name).toString ≠ (`Gate : Lean.Name).toString := DSL.atomicName_toString_ne
  have hCR : (`Consts : Lean.Name).toString ≠ (`Residual : Lean.Name).toString := DSL.atomicName_toString_ne
  have hcta := fused_silu_no_residual_cta .triv 1 (by omega) σ₀
    (by simp [σ₀, liftElemDist, Dist.DistState.single])
    (fun _ => 0) (fun _ => 0) (fun _ => 5) ⟨0, Nat.zero_lt_one⟩
    (by simp [σ₀, liftElemDist, addr, negSiLUState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of])
    (by simp [σ₀, liftElemDist, addr, negSiLUState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of, hGX, hGY])
    (by simp [σ₀, liftElemDist, addr, negSiLUState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of, hRX, hRY, hRG])
    (by simp [σ₀, liftElemDist, addr, hCX, hCY, hCG, hCR])
  let σ₁ := σ₀.putCell (addr `Out 0)
    (Expr.storeCell .triv (.global 0) .bf16 .fp32 (some ((0 * 0) * Real.sigmoid (0 * 0))))
  have hsched : runSchedule .triv (fusedSiLUNoResidualBound 1) (List.finRange 1) σ₀ = .ok σ₁ := by
    have hfr : List.finRange 1 = [⟨0, Nat.zero_lt_one⟩] := rfl
    rw [hfr]
    simp only [runSchedule, hcta]
    rfl
  have hL_run : (tilelangFusedSiLUFrontend 1).run fusedSiLUNoResidualKernel .triv negSiLUState =
      some (projectElemDist negSiLUState σ₁) := by
    change ((fusedSiLUNoResidualKernel.bind [(`N, .integer 1)]).toOption.bind
      (fun bound => execBoundElemProgram bound none negSiLUState)) = _
    rw [fusedSiLUNoResidualKernel_bind]
    have hgrid : parseGrid1D (fusedSiLUNoResidualBound 1) = some 1 := rfl
    simp only [Except.toOption, Option.bind, execBoundElemProgram, hgrid, Bind.bind]
    change (runSchedule .triv (fusedSiLUNoResidualBound 1) (List.finRange 1) σ₀).toOption.bind
      (fun σ' => some (projectElemDist negSiLUState σ')) = _
    rw [hsched]
    rfl
  have hL_mem : ((tilelangFusedSiLUFrontend 1).run fusedSiLUNoResidualKernel .triv negSiLUState).map
      BlockState.mem = some (projectElemDist negSiLUState σ₁).mem := by
    rw [hL_run]; rfl
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 1).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  refine not_crossFrontend_of_output_ne (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 1).kernel).get ⟨0, hi⟩ =
      ⟨"out"⟩ := by
    have hout_eq : tritonFrontend.outputs (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO 1).kernel =
        [⟨"out"⟩] := hout
    simp [hout_eq]
  rw [hreg, hfT_mem]
  have hTL_cell : (projectElemDist negSiLUState σ₁).mem ⟨"out"⟩ 0 = MemCell.real 0 := by
    simp [projectElemDist, σ₁, addr, Dist.DistState.cell_putCell, Expr.storeCell,
      FloatDType.ofReal, FloatDType.storeValue,
      MemCell.eraseDType, MemCell.real, MemCell.of]
  rw [hTL_cell]
  have hT_cell : fT.mem ⟨"out"⟩ 0 = MemCell.real 5 := by
    rw [hfT_mem]
    simp [negSiLUState, BlockState.readMem, MemCell.readAs, MemCell.real, MemCell.of]
  rw [← hfT_mem, hT_cell]
  exact memCell_real_ne (by norm_num)

/-- Concrete 1-element inactive-tail witness state for `fusedSwigluUnmaskedKernel`
(`B = 1, n = 0`, initial `out[0] = 7`). -/
def negSwigluState : BlockState :=
  { mem := fun r _ =>
      if r = ⟨"out"⟩ then MemCell.real 7
      else MemCell.real 0
    regs := fun _ _ _ => none
    pids := fun _ => 0
    undef := fun _ _ => 0
    numPids := fun _ => 1 }

private def silFrag0 : Dist.Addr :=
  ⟨.fragment ⟨0, [0]⟩, ⟨(`sil_bf16).toString⟩, 0⟩

/-- **Unmasked-Tail Negative 7 (`fusedSwigluUnmaskedKernel`):**
With `n = 0, B = 1` and initial `out[0] = 7`, Triton's masked store leaves inactive tail
cell `out[0] = 7` untouched, whereas `fusedSwigluUnmaskedKernel` overwrites `out[0] := 0`,
refuting `CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_unmasked_tail_fusedSwiglu_not_crossFrontend :
    ∀ P₂ : Projection (tilelangFusedSwigluFrontend 1 0),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 0 1).kernel
          fusedSwigluUnmaskedKernel .triv negSwigluState := by
  obtain ⟨kT, _, hT_low, _, _, hout, _⟩ :=
    fusedSwiglu_crossFrontend_equiv 0 1 (by omega) (by omega) negSwigluState rfl
      (fun o _ _ => ⟨7, by simp [negSwigluState]⟩)
  have hkT : kT = (VeriTile.Bench.Examples.FusedSwigluCorrect.swiglu_fused_math "x" "y" "out" 0 1).toAlgKernel := by
    change (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 0 1).kernel.toAlgorithm?.toOption = some kT at hT_low
    rw [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO,
        VeriTile.Bench.Examples.FusedSwigluCorrect.fused_projection] at hT_low
    simp only [Except.toOption, Option.some.injEq] at hT_low
    exact hT_low.symm
  subst hkT
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_fusedSwiglu_execR 0 1 negSwigluState
  let σ₀ := liftElemDist (some .bf16) 1 negSwigluState
  have hCX : (`Consts : Lean.Name).toString ≠ (`X : Lean.Name).toString := DSL.atomicName_toString_ne
  have hCY : (`Consts : Lean.Name).toString ≠ (`Y : Lean.Name).toString := DSL.atomicName_toString_ne
  have hCG : (`Consts : Lean.Name).toString ≠ (`Gate : Lean.Name).toString := DSL.atomicName_toString_ne
  have hCR : (`Consts : Lean.Name).toString ≠ (`Residual : Lean.Name).toString := DSL.atomicName_toString_ne
  have hcta := fused_swiglu_unmasked_cta_tail .triv 1 0 (by omega) (by omega) σ₀
    (by simp [σ₀, liftElemDist, Dist.DistState.single]) ⟨0, Nat.zero_lt_one⟩ (by omega)
    (by simp [σ₀, liftElemDist, addr, hCX, hCY, hCG, hCR])
  let σ₁ := (σ₀.putCell silFrag0 (.of .bf16 (some (RoundingModel.triv.round .bf16 0))))
    |>.putCell (addr `Out 0) (Expr.storeCell .triv (.global 0) .bf16 .fp32
      (some (RoundingModel.triv.round .fp32 (RoundingModel.triv.round .bf16 0) * 0)))
  have hsched : runSchedule .triv (fusedSwigluUnmaskedBound 1 0) (List.finRange 1) σ₀ = .ok σ₁ := by
    have hfr : List.finRange 1 = [⟨0, Nat.zero_lt_one⟩] := rfl
    rw [hfr]
    simp only [runSchedule, hcta]
    rfl
  have hL_run : (tilelangFusedSwigluFrontend 1 0).run fusedSwigluUnmaskedKernel .triv negSwigluState =
      some (projectElemDist negSwigluState σ₁) := by
    change ((fusedSwigluUnmaskedKernel.bind [(`M, .integer 1), (`N, .integer 0)]).toOption.bind
      (fun bound => execBoundElemProgram bound (some .bf16) negSwigluState)) = _
    rw [fusedSwigluUnmaskedKernel_bind]
    have hgrid : parseGrid1D (fusedSwigluUnmaskedBound 1 0) = some 1 := rfl
    simp only [Except.toOption, Option.bind, execBoundElemProgram, hgrid, Bind.bind]
    change (runSchedule .triv (fusedSwigluUnmaskedBound 1 0) (List.finRange 1) σ₀).toOption.bind
      (fun σ' => some (projectElemDist negSwigluState σ')) = _
    rw [hsched]
    rfl
  have hL_mem : ((tilelangFusedSwigluFrontend 1 0).run fusedSwigluUnmaskedKernel .triv negSwigluState).map
      BlockState.mem = some (projectElemDist negSwigluState σ₁).mem := by
    rw [hL_run]; rfl
  have hi : 0 < (tritonFrontend.outputs (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 0 1).kernel).length := by
    rw [hout]; exact Nat.zero_lt_one
  refine not_crossFrontend_of_output_ne (o := 0) hT_low hfT hL_mem hi ?_
  have hreg : (tritonFrontend.outputs (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 0 1).kernel).get ⟨0, hi⟩ =
      ⟨"out"⟩ := by
    have hout_eq : tritonFrontend.outputs (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO 0 1).kernel =
        [⟨"out"⟩] := hout
    simp [hout_eq]
  rw [hreg, hfT_mem]
  have hTL_cell : (projectElemDist negSwigluState σ₁).mem ⟨"out"⟩ 0 = MemCell.real 0 := by
    simp [projectElemDist, σ₁, addr, Dist.DistState.cell_putCell, Expr.storeCell,
      FloatDType.ofReal, FloatDType.storeValue, RoundingModel.triv_round,
      MemCell.eraseDType, MemCell.real, MemCell.of]
  rw [hTL_cell]
  have hT_cell : fT.mem ⟨"out"⟩ 0 = MemCell.real 7 := by
    rw [hfT_mem]
    simp [negSwigluState]
  rw [← hfT_mem, hT_cell]
  exact memCell_real_ne (by norm_num)

/-- **Wrong-Axis Negative 8 (`rowWiseSumWrongAxisKernel`, `dim=0`):**
Reducing over `dim=0` instead of `dim=1` causes `Reduce.runCTA` to return `none` via
`wrong_axis`, refuting `CrossFrontendEquiv` for **every** `Projection P₂`. -/
theorem neg_wrong_axis_rowWiseSum_not_crossFrontend :
    ∀ P₂ : Projection (tilelangReduceFrontend 1 4 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel
          rowWiseSumWrongAxisKernel .triv negReduceState := by
  have hv : VeriTile.Bench.TileLang.Examples.Reduce.Valid 1 4 4 (negReduceState.pids 0)
      (liftReduceDist negReduceState) :=
    ⟨by omega, by decide, by omega, by omega, by omega, by simp [liftReduceDist, Dist.DistState.single]⟩
  have hnone : (tilelangReduceFrontend 1 4 4).run rowWiseSumWrongAxisKernel .triv negReduceState = none := by
    change Option.map (projectReduceDist negReduceState)
      (VeriTile.Bench.TileLang.Examples.Reduce.runCTA rowWiseSumWrongAxisKernel 1 4 4
        (negReduceState.pids 0) (liftReduceDist negReduceState)) = none
    rw [wrong_axis hv (by omega)]
    rfl
  exact not_crossFrontend_of_right_none hnone

/-! ## Section 3b: Committed Pin-Failure Controls (`#2328` Option (b) / `#2309` `doubled_store_fails` pattern)

For every pin-guarded TileLang pair (K-L.3 `RowWiseSum`, K-L.3 `RowWiseMax`, K-L.4 `SoftmaxStable`,
K-L.4 `OnlineSoftmax`, and K-L.2 tiled `VectorAdd`), a mutated quotation that keeps admission
(`accepted = true`) and identical `tileOps` while mutating the store/expression fails to match the
pin (`F₂.run mutant .triv s = none`), refuting `CrossFrontendEquiv` for **every** `Projection P₂`. -/

/-- Mutated K-L.3 `RowWiseSum` quotation (`Out[i] = Acc[0] * 2.0`), preserving admission and `tileOps`. -/
def rowWiseSumDoubledStoreKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def row_wise_sum(X, M, N, B): {
    X: T.Tensor([M, N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      Acc = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_sum(Row, Acc, dim=1, clear=True);
      Out[i] = Acc[0] * 2.0
    };
    return Out
  }
}

/-- Mutated K-L.3 `RowWiseMax` quotation (`Out[i] = result * 2.0`), preserving admission and `tileOps`. -/
def rowWiseMaxDoubledStoreKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def row_wise_max(X, M, N, B): {
    X: T.Tensor([M, N], T.float32);
    Out = T.empty([M], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      Acc = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_max(Row, Acc, dim=1, clear=True);
      result = Acc[0];
      Out[i] = result * 2.0
    };
    return Out
  }
}

/-- Mutated K-L.4 `SoftmaxStable` quotation (`Out[i, j] = E[0, j] * Total[0]` instead of `/`),
preserving admission and `tileOps`. -/
def softmaxStableWrongNormKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def stable_softmax(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.bfloat16);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      E = T.alloc_fragment([1, B], T.float32);
      Total = T.alloc_fragment([1], T.float32);
      Peak = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_max(Row, Peak, dim=1, clear=True);
      for j in T.serial(B): {
        E[0, j] = T.exp2((Row[0, j] - Peak[0]) * Consts[0])
      };
      T.reduce_sum(E, Total, dim=1, clear=True);
      for j in T.serial(B): {
        Out[i, j] = E[0, j] * Total[0]
      }
    };
    return Out
  }
}

/-- Mutated K-L.4 `OnlineSoftmax` quotation (`Total[0] = Total[0] + term`, omitting `scale *`),
preserving admission and empty `tileOps`. -/
def onlineSoftmaxMissingRescaleKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def onlineSoftmaxKernel(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Peak = T.alloc_local([1], T.float32);
      Total = T.alloc_local([1], T.float32);
      Peak[0] = Consts[1];
      Total[0] = 0.0;
      for j in T.serial(B): {
        x = X[i, j];
        next_peak = T.if_then_else(Peak[0] < x, x, Peak[0]);
        scale = T.exp2((Peak[0] - next_peak) * Consts[0]);
        term = T.exp2((x - next_peak) * Consts[0]);
        Total[0] = Total[0] + term;
        Peak[0] = next_peak
      };
      for j in T.serial(B): {
        Out[i, j] = T.exp2((X[i, j] - Peak[0]) * Consts[0]) / Total[0]
      }
    };
    return Out
  }
}

/-- Mutated K-L.2 tiled `VectorAdd` quotation (`C_local[j] = A_shared[j] - B_shared[j]`),
preserving admission and `tileOps`. -/
def vectorAddTiledSubKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def vector_add_tiled(X, Y, N, BLOCK): {
    X: T.Tensor([N], T.float32);
    Y: T.Tensor([N], T.float32);
    Out = T.empty([N], T.float32);
    with T.Kernel(T.ceildiv(N, BLOCK), threads=128) as bx: {
      A_shared = T.alloc_shared([BLOCK], T.float32);
      B_shared = T.alloc_shared([BLOCK], T.float32);
      C_local = T.alloc_fragment([BLOCK], T.float32);
      C_shared = T.alloc_shared([BLOCK], T.float32);
      T.copy(X[bx * BLOCK:(bx + 1) * BLOCK], A_shared);
      T.copy(Y[bx * BLOCK:(bx + 1) * BLOCK], B_shared);
      for j in T.Parallel(BLOCK): {
        C_local[j] = A_shared[j] - B_shared[j]
      };
      T.copy(C_local, C_shared);
      T.copy(C_shared, Out[bx * BLOCK:(bx + 1) * BLOCK])
    };
    return Out
  }
}

/-- **Pin-Failure Control 9 (K-L.3 `RowWiseSum`):** mutating `Out[i] = Acc[0]` to `Acc[0] * 2.0`
while keeping the old pin causes `Reduce.runCTA` to return `none` and refutes `CrossFrontendEquiv`
for every `Projection P₂`. -/
theorem neg_pin_rejects_rowWiseSum_doubledStore :
    rowWiseSumDoubledStoreKernel.accepted = Bool.true ∧
    rowWiseSumDoubledStoreKernel.tileOps = rowWiseSumKernel.tileOps ∧
    (tilelangReduceFrontend 1 4 4).run rowWiseSumDoubledStoreKernel .triv negReduceState = none ∧
    (∀ P₂ : Projection (tilelangReduceFrontend 1 4 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.RowWiseSum.rowWiseSumIO 4 4).kernel
          rowWiseSumDoubledStoreKernel .triv negReduceState) := by
  have ha : rowWiseSumDoubledStoreKernel.accepted = Bool.true := by decide +kernel
  have hsum_a : rowWiseSumKernel.accepted = Bool.true := by decide +kernel
  have hto : rowWiseSumDoubledStoreKernel.tileOps = rowWiseSumKernel.tileOps := by
    unfold Program.tileOps
    rw [ha, hsum_a]
    simp [rowWiseSumDoubledStoreKernel, rowWiseSumKernel, Statement.tileOps, tileSignature?]
  have hd : direction rowWiseSumDoubledStoreKernel = some Bool.false := by decide +kernel
  have hbad : ¬ MatchesForm rowWiseSumDoubledStoreKernel Bool.false 1 4 4 := by
    rintro ⟨name, op, aliasResult, ax, h⟩
    let isDoubled : Except String Program → Bool := fun r =>
      match r with
      | .ok ⟨_, _, _, .direct f⟩ =>
        match (f.body[2]? : Option Statement) with
        | some (.kernel _ _ body) =>
          match body.getLast? with
          | some (.assign _ (.binary .mul _ _)) => Bool.true
          | _ => Bool.false
        | _ => Bool.false
      | _ => Bool.false
    cases aliasResult <;> exact (by decide : Bool.true ≠ Bool.false) (congrArg isDoubled h)
  have hrun : VeriTile.Bench.TileLang.Examples.Reduce.runCTA rowWiseSumDoubledStoreKernel 1 4 4
      (negReduceState.pids 0) (liftReduceDist negReduceState) = none := by
    simp [VeriTile.Bench.TileLang.Examples.Reduce.runCTA, hd, guard, hbad]
  have hnone : (tilelangReduceFrontend 1 4 4).run rowWiseSumDoubledStoreKernel .triv negReduceState = none := by
    change Option.map (projectReduceDist negReduceState)
      (VeriTile.Bench.TileLang.Examples.Reduce.runCTA rowWiseSumDoubledStoreKernel 1 4 4
        (negReduceState.pids 0) (liftReduceDist negReduceState)) = none
    rw [hrun]
    rfl
  exact ⟨ha, hto, hnone, not_crossFrontend_of_right_none hnone⟩

/-- **Pin-Failure Control 10 (K-L.3 `RowWiseMax`):** mutating `Out[i] = result` to `result * 2.0`
while keeping the old pin causes `Reduce.runCTA` to return `none` and refutes `CrossFrontendEquiv`
for every `Projection P₂`. -/
theorem neg_pin_rejects_rowWiseMax_doubledStore :
    rowWiseMaxDoubledStoreKernel.accepted = Bool.true ∧
    rowWiseMaxDoubledStoreKernel.tileOps = rowWiseMaxKernel.tileOps ∧
    (tilelangReduceFrontend 1 4 4).run rowWiseMaxDoubledStoreKernel .triv negReduceState = none ∧
    (∀ P₂ : Projection (tilelangReduceFrontend 1 4 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.RowWiseMax.rowWiseMaxIO 4 4).kernel
          rowWiseMaxDoubledStoreKernel .triv negReduceState) := by
  have ha : rowWiseMaxDoubledStoreKernel.accepted = Bool.true := by decide +kernel
  have hmax_a : rowWiseMaxKernel.accepted = Bool.true := by decide +kernel
  have hto : rowWiseMaxDoubledStoreKernel.tileOps = rowWiseMaxKernel.tileOps := by
    unfold Program.tileOps
    rw [ha, hmax_a]
    simp [rowWiseMaxDoubledStoreKernel, rowWiseMaxKernel, Statement.tileOps, tileSignature?]
  have hd : direction rowWiseMaxDoubledStoreKernel = some Bool.false := by decide +kernel
  have hbad : ¬ MatchesForm rowWiseMaxDoubledStoreKernel Bool.false 1 4 4 := by
    rintro ⟨name, op, aliasResult, ax, h⟩
    let isDoubled : Except String Program → Bool := fun r =>
      match r with
      | .ok ⟨_, _, _, .direct f⟩ =>
        match (f.body[2]? : Option Statement) with
        | some (.kernel _ _ body) =>
          match body.getLast? with
          | some (.assign _ (.binary .mul _ _)) => Bool.true
          | _ => Bool.false
        | _ => Bool.false
      | _ => Bool.false
    cases aliasResult <;> exact (by decide : Bool.true ≠ Bool.false) (congrArg isDoubled h)
  have hrun : VeriTile.Bench.TileLang.Examples.Reduce.runCTA rowWiseMaxDoubledStoreKernel 1 4 4
      (negReduceState.pids 0) (liftReduceDist negReduceState) = none := by
    simp [VeriTile.Bench.TileLang.Examples.Reduce.runCTA, hd, guard, hbad]
  have hnone : (tilelangReduceFrontend 1 4 4).run rowWiseMaxDoubledStoreKernel .triv negReduceState = none := by
    change Option.map (projectReduceDist negReduceState)
      (VeriTile.Bench.TileLang.Examples.Reduce.runCTA rowWiseMaxDoubledStoreKernel 1 4 4
        (negReduceState.pids 0) (liftReduceDist negReduceState)) = none
    rw [hrun]
    rfl
  exact ⟨ha, hto, hnone, not_crossFrontend_of_right_none hnone⟩

/-- **Pin-Failure Control 11 (K-L.4 `SoftmaxStable`):** mutating `Out[i, j] = E[0, j] / Total[0]`
to `*` while keeping the old pin causes `Softmax.runCTA` to return `none` and refutes
`CrossFrontendEquiv` for every `Projection P₂`. -/
theorem neg_pin_rejects_softmaxStable_wrongNorm :
    softmaxStableWrongNormKernel.accepted = Bool.true ∧
    softmaxStableWrongNormKernel.tileOps = VeriTile.Bench.TileLang.Examples.Softmax.stableKernel.tileOps ∧
    (tilelangSoftmaxFrontend .stable 1 4).run softmaxStableWrongNormKernel .triv negSoftmaxState = none ∧
    (∀ P₂ : Projection (tilelangSoftmaxFrontend .stable 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.SoftmaxStableCorrect.stableIO 4).kernel
          softmaxStableWrongNormKernel .triv negSoftmaxState) := by
  have ha : softmaxStableWrongNormKernel.accepted = Bool.true := by decide +kernel
  have hst_a : VeriTile.Bench.TileLang.Examples.Softmax.stableKernel.accepted = Bool.true := by decide +kernel
  have hto : softmaxStableWrongNormKernel.tileOps =
      VeriTile.Bench.TileLang.Examples.Softmax.stableKernel.tileOps := by
    unfold Program.tileOps
    rw [ha, hst_a]
    simp [softmaxStableWrongNormKernel, VeriTile.Bench.TileLang.Examples.Softmax.stableKernel,
      Statement.tileOps, tileSignature?]
  have hbad : softmaxStableWrongNormKernel.bind [(`M, .integer 1), (`B, .integer 4)] ≠
      .ok (VeriTile.Bench.TileLang.Examples.Softmax.Shape.bound .stable 1 4) := by
    intro h
    let isMulNorm : Except String Program → Bool := fun r =>
      match r with
      | .ok ⟨_, _, _, .direct f⟩ =>
        match (f.body[3]? : Option Statement) with
        | some (.kernel _ _ body) =>
          match body.getLast? with
          | some (.loop _ _ _ [.assign _ (.binary .mul _ _)]) => Bool.true
          | _ => Bool.false
        | _ => Bool.false
      | _ => Bool.false
    exact (by decide : Bool.true ≠ Bool.false) (congrArg isMulNorm h)
  have hrun : VeriTile.Bench.TileLang.Examples.Softmax.runCTA .stable .triv 1 4
      (negSoftmaxState.pids 0) (liftSoftmaxDist negSoftmaxState) softmaxStableWrongNormKernel = none := by
    simp [VeriTile.Bench.TileLang.Examples.Softmax.runCTA, guard, hbad]
  have hnone : (tilelangSoftmaxFrontend .stable 1 4).run softmaxStableWrongNormKernel .triv negSoftmaxState = none := by
    change Option.map (projectSoftmaxDist negSoftmaxState)
      (VeriTile.Bench.TileLang.Examples.Softmax.runCTA .stable .triv 1 4
        (negSoftmaxState.pids 0) (liftSoftmaxDist negSoftmaxState) softmaxStableWrongNormKernel) = none
    rw [hrun]
    rfl
  exact ⟨ha, hto, hnone, not_crossFrontend_of_right_none hnone⟩

/-- **Pin-Failure Control 12 (K-L.4 `OnlineSoftmax`):** mutating `Total[0] = scale * Total[0] + term`
to `Total[0] = Total[0] + term` while keeping the old pin causes `Softmax.runCTA` to return `none`
and refutes `CrossFrontendEquiv` for every `Projection P₂`. -/
theorem neg_pin_rejects_onlineSoftmax_missingRescale :
    onlineSoftmaxMissingRescaleKernel.accepted = Bool.true ∧
    onlineSoftmaxMissingRescaleKernel.tileOps = .ok [] ∧
    (tilelangSoftmaxFrontend .online 1 4).run onlineSoftmaxMissingRescaleKernel .triv negSoftmaxState = none ∧
    (∀ P₂ : Projection (tilelangSoftmaxFrontend .online 1 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.OnlineSoftmax.onlineSoftmaxIO 4).kernel
          onlineSoftmaxMissingRescaleKernel .triv negSoftmaxState) := by
  have ha : onlineSoftmaxMissingRescaleKernel.accepted = Bool.true := by decide +kernel
  have hto : onlineSoftmaxMissingRescaleKernel.tileOps = .ok [] := by
    unfold Program.tileOps
    rw [ha]
    simp [onlineSoftmaxMissingRescaleKernel, Statement.tileOps]
    rfl
  have hbad : onlineSoftmaxMissingRescaleKernel.bind [(`M, .integer 1), (`B, .integer 4)] ≠
      .ok (VeriTile.Bench.TileLang.Examples.Softmax.Shape.bound .online 1 4) := by
    intro h
    let scaled : Except String Program → Bool := fun r =>
      match r with
      | .ok ⟨_, _, _, .direct f⟩ =>
        match (f.body[3]? : Option Statement) with
        | some (.kernel _ _ body) =>
          match (body[4]? : Option Statement) with
          | some (.loop _ _ _ loopBody) =>
            match (loopBody[4]? : Option Statement) with
            | some (.assign _ (.binary .add (.binary .mul _ _) _)) => Bool.true
            | _ => Bool.false
          | _ => Bool.false
        | _ => Bool.false
      | _ => Bool.false
    exact Bool.false_ne_true (congrArg scaled h)
  have hrun : VeriTile.Bench.TileLang.Examples.Softmax.runCTA .online .triv 1 4
      (negSoftmaxState.pids 0) (liftSoftmaxDist negSoftmaxState) onlineSoftmaxMissingRescaleKernel = none := by
    simp [VeriTile.Bench.TileLang.Examples.Softmax.runCTA, guard, hbad]
  have hnone : (tilelangSoftmaxFrontend .online 1 4).run onlineSoftmaxMissingRescaleKernel .triv negSoftmaxState = none := by
    change Option.map (projectSoftmaxDist negSoftmaxState)
      (VeriTile.Bench.TileLang.Examples.Softmax.runCTA .online .triv 1 4
        (negSoftmaxState.pids 0) (liftSoftmaxDist negSoftmaxState) onlineSoftmaxMissingRescaleKernel) = none
    rw [hrun]
    rfl
  exact ⟨ha, hto, hnone, not_crossFrontend_of_right_none hnone⟩

/-- **Pin-Failure Control 13 (K-L.2 Tiled `VectorAdd`):** mutating `A_shared[j] + B_shared[j]`
to `A_shared[j] - B_shared[j]` while keeping the old pin causes `parseVectorAddTiled` to return
`none` and refutes `CrossFrontendEquiv` for every `Projection P₂`. -/
theorem neg_pin_rejects_vectorAddTiled_sub :
    vectorAddTiledSubKernel.accepted = Bool.true ∧
    vectorAddTiledSubKernel.tileOps = vectorAddTiledKernel.tileOps ∧
    (tilelangVectorAddTiledFrontend 4 4).run vectorAddTiledSubKernel .triv negVAddState = none ∧
    (∀ P₂ : Projection (tilelangVectorAddTiledFrontend 4 4),
      ¬ CrossFrontendEquiv tritonProjection P₂
          (VeriTile.Bench.Examples.VectorAdd.addIO 4).kernel
          vectorAddTiledSubKernel .triv negVAddState) := by
  have ha : vectorAddTiledSubKernel.accepted = Bool.true := by decide +kernel
  have ht_a : vectorAddTiledKernel.accepted = Bool.true := by decide +kernel
  have hto : vectorAddTiledSubKernel.tileOps = vectorAddTiledKernel.tileOps := by
    unfold Program.tileOps
    rw [ha, ht_a]
    simp [vectorAddTiledSubKernel, vectorAddTiledKernel, Statement.tileOps, tileSignature?]
  let hasSubLoop : Except String Program → Bool := fun r =>
    match r with
    | .ok ⟨_, _, _, .direct f⟩ =>
      match (f.body[3]? : Option Statement) with
      | some (.kernel _ _ body) =>
        body.any fun
          | .loop _ _ _ [.assign _ (.binary .sub _ _)] => Bool.true
          | _ => Bool.false
      | _ => Bool.false
    | _ => Bool.false
  have hne1 : vectorAddTiledSubKernel.bind [(`N, .integer 4), (`BLOCK, .integer 4)] ≠
      .ok (vectorAddTiledBound 4 4) := fun h =>
    (by decide : Bool.true ≠ Bool.false) (congrArg hasSubLoop h)
  have hne2 : vectorAddTiledSubKernel.bind [(`N, .integer 4), (`BLOCK, .integer 4)] ≠
      .ok (vectorAddTiledCommutedBound 4 4) := fun h =>
    (by decide : Bool.true ≠ Bool.false) (congrArg hasSubLoop h)
  have hparse : parseVectorAddTiled 4 4 vectorAddTiledSubKernel = none := by
    simp [parseVectorAddTiled, hne1, hne2]
  have hnone : (tilelangVectorAddTiledFrontend 4 4).run vectorAddTiledSubKernel .triv negVAddState = none := by
    simp [tilelangVectorAddTiledFrontend, hparse]
  exact ⟨ha, hto, hnone, not_crossFrontend_of_right_none hnone⟩

/-! ## Section 4: Axiom and Trust-Assumption Audits -/

#axiomsClean not_crossFrontend_of_output_ne
#axiomsClean not_crossFrontend_of_right_none
#axiomsClean neg_changed_block_size_bound_vectorAdd_quoted
#axiomsClean neg_changed_block_size_bound_vectorAdd_param
#axiomsClean neg_changed_block_size_bound_rowWiseSum
#axiomsClean neg_changed_block_size_bound_softmax
#axiomsClean neg_mutated_store_vectorSub_not_crossFrontend
#axiomsClean neg_dropped_residual_fusedSiLU_not_crossFrontend
#axiomsClean neg_unmasked_tail_fusedSwiglu_not_crossFrontend
#axiomsClean neg_wrong_axis_rowWiseSum_not_crossFrontend
#axiomsClean neg_pin_rejects_rowWiseSum_doubledStore
#axiomsClean neg_pin_rejects_rowWiseMax_doubledStore
#axiomsClean neg_pin_rejects_softmaxStable_wrongNorm
#axiomsClean neg_pin_rejects_onlineSoftmax_missingRescale
#axiomsClean neg_pin_rejects_vectorAddTiled_sub

#print_trust_assumptions neg_changed_block_size_bound_vectorAdd_quoted
#print_trust_assumptions neg_changed_block_size_bound_vectorAdd_param
#print_trust_assumptions neg_changed_block_size_bound_rowWiseSum
#print_trust_assumptions neg_changed_block_size_bound_softmax
#print_trust_assumptions neg_mutated_store_vectorSub_not_crossFrontend
#print_trust_assumptions neg_dropped_residual_fusedSiLU_not_crossFrontend
#print_trust_assumptions neg_unmasked_tail_fusedSwiglu_not_crossFrontend
#print_trust_assumptions neg_wrong_axis_rowWiseSum_not_crossFrontend
#print_trust_assumptions neg_pin_rejects_rowWiseSum_doubledStore
#print_trust_assumptions neg_pin_rejects_rowWiseMax_doubledStore
#print_trust_assumptions neg_pin_rejects_softmaxStable_wrongNorm
#print_trust_assumptions neg_pin_rejects_onlineSoftmax_missingRescale
#print_trust_assumptions neg_pin_rejects_vectorAddTiled_sub

end
end VeriTile.Bench.Equiv.Examples.Negative
