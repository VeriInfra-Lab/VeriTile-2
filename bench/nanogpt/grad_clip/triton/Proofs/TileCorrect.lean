import bench.nanogpt.grad_clip.Spec
import bench.nanogpt.grad_clip.triton.Kernels
import VeriTile.Triton
import VeriTile.Triton.Semantics.MaskedReduction

namespace VeriTile.Bench.NanoGPT.GradClip.TritonSource

open VeriTile.Triton
open scoped BigOperators

noncomputable section

attribute [local simp] ComputeKernel.eraseDType ComputeKernel.toAlgorithm?
  ComputeKernel.toAlgKernel ComputeKernel.fromKernelBody ComputeStmt.listToAlgorithm?
  ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm?
  Kernel.eraseDType Stmt.eraseDTypeList Stmt.eraseDType Op.eraseDType.eq_def
  MemAccess.eraseDType.eq_def MaskOpt.eraseDType.eq_def
  VeriTile.Triton.eraseDType NumericDType.eraseDType ComparableDType.eraseDType
  IntegralDType.eraseDType ComputeDType.eraseDType

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α)
    (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-- Mathematical views obtained by erasing the typed source kernels. -/
def reduceMath (x scratch : RegionName) (n block base : Nat) (square : Bool) :=
  (reduce_tile_kernel x scratch n block base square).eraseDType.toAlgKernel

def coefficientMath (total norm coeff : RegionName) (m : ℝ) :=
  (coefficient_kernel total norm coeff m).eraseDType.toAlgKernel

def scaleMath (grad coeff : RegionName) (n block : Nat) :=
  (scale_kernel grad coeff n block).eraseDType.toAlgKernel

theorem reduce_projection (x scratch : RegionName) (n block base : Nat) (square : Bool) :
    (reduce_tile_kernel x scratch n block base square).eraseDType.toAlgorithm? =
      .ok (reduceMath x scratch n block base square) := by
  cases square <;> simp [reduce_tile_kernel, reduceMath]

theorem coefficient_projection (total norm coeff : RegionName) (m : ℝ) :
    (coefficient_kernel total norm coeff m).eraseDType.toAlgorithm? =
      .ok (coefficientMath total norm coeff m) := by
  simp [coefficient_kernel, coefficientMath]

theorem scale_projection (grad coeff : RegionName) (n block : Nat) :
    (scale_kernel grad coeff n block).eraseDType.toAlgorithm? =
      .ok (scaleMath grad coeff n block) := by
  simp [scale_kernel, scaleMath]

def tileSum (input : Nat → ℝ) (n block pid : Nat) (square : Bool) : ℝ :=
  ∑ i : Fin block, if pid * block + i.val < n then
    if square then (input (pid * block + i.val)) ^ 2 else input (pid * block + i.val)
  else 0

theorem reduce_tile_mem (x scratch : RegionName) (n block base : Nat) (square : Bool)
    (s : BlockState) :
    ∃ t, exec (reduceMath x scratch n block base square) s = some t ∧
      t.mem scratch (base + s.pid) =
        MemCell.real (tileSum (s.readMem x) n block s.pid square) ∧
      ∀ r o, (r ≠ scratch ∨ o ≠ base + s.pid) → t.mem r o = s.mem r o := by
  cases square <;>
    simp [reduceMath, reduce_tile_kernel, exec, stepStmts, stepStmt, evalOp.eq_def,
      Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
      Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
      TileShape.insertAxisIndex, tileSum, BlockState.pid_eq]
  all_goals
    constructor
    · rw [BlockState.writeMem_mem]
      simp only [and_self, ↓reduceIte]
      congr 1
      apply MaskedReduction.unbotD_sum_guarded_eq
      intro i
      by_cases hi : s.pids 0 * block + i.val < n <;> norm_num [hi, pow_two]
    · intro r o hmiss
      rw [BlockState.writeMem_mem]
      rcases hmiss with h | h <;> simp [h]

/-- A reduction CTA writes the one assigned scratch cell. Its active lanes
contribute their values (or squares), and all inactive lanes contribute zero. -/
theorem reduce_tile_run (x scratch : RegionName) (n block base : Nat) (square : Bool)
    (s : BlockState) :
    ∃ t, exec (reduceMath x scratch n block base square) s = some t ∧
      t.readMem scratch (base + s.pid) = tileSum (s.readMem x) n block s.pid square ∧
      ∀ r o, (r ≠ scratch ∨ o ≠ base + s.pid) → t.mem r o = s.mem r o := by
  obtain ⟨t, hExec, hMem, hFrame⟩ := reduce_tile_mem x scratch n block base square s
  refine ⟨t, hExec, ?_, hFrame⟩
  simp [BlockState.readMem, hMem]

theorem coefficient_mem (total norm coeff : RegionName) (m : ℝ) (s : BlockState)
    (h : norm ≠ coeff) :
    ∃ t, exec (coefficientMath total norm coeff m) s = some t ∧
      t.mem norm 0 = MemCell.real (Real.sqrt (s.readMem total 0)) ∧
      t.mem coeff 0 = MemCell.real (coefficient m (Real.sqrt (s.readMem total 0))) ∧
      ∀ r o, (r ≠ norm ∨ o ≠ 0) → (r ≠ coeff ∨ o ≠ 0) → t.mem r o = s.mem r o := by
  simp [coefficientMath, coefficient_kernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.div,
    coefficient, epsilon, BlockState.readMem, BlockState.writeMem_mem, h]
  constructor
  · congr 1
    change WithBot.unbotD 0 (min ((1.0 : ℝ) : WithBot ℝ) ((m /
        (Real.sqrt (s.readMem total 0) + 1.0e-6) : ℝ) : WithBot ℝ)) =
      min 1 (m / (Real.sqrt (s.readMem total 0) + (1000000 : ℝ)⁻¹))
    have hmin (x y : ℝ) : WithBot.unbotD 0 (min (x : WithBot ℝ) y) = min x y := by
      rw [← WithBot.coe_min]
      rfl
    rw [hmin]
    norm_num
  · intro r o hnorm hcoeff
    have hn : ¬(r = norm ∧ o = 0) := hnorm.elim
      (fun h hit => h hit.1) (fun h hit => h hit.2)
    have hc : ¬(r = coeff ∧ o = 0) := hcoeff.elim
      (fun h hit => h hit.1) (fun h hit => h hit.2)
    simp [hn, hc]

/-- One scalar launch produces the pre-clip norm and a single coefficient. -/
theorem coefficient_run (total norm coeff : RegionName) (m : ℝ) (s : BlockState)
    (h : norm ≠ coeff) :
    ∃ t, exec (coefficientMath total norm coeff m) s = some t ∧
      t.readMem norm 0 = Real.sqrt (s.readMem total 0) ∧
      t.readMem coeff 0 = coefficient m (Real.sqrt (s.readMem total 0)) ∧
      ∀ r o, (r ≠ norm ∨ o ≠ 0) → (r ≠ coeff ∨ o ≠ 0) → t.mem r o = s.mem r o := by
  obtain ⟨t, hExec, hNorm, hCoeff, hFrame⟩ := coefficient_mem total norm coeff m s h
  refine ⟨t, hExec, ?_, ?_, hFrame⟩
  · simp [BlockState.readMem, hNorm]
  · simp [BlockState.readMem, hCoeff]

/-- The scale CTA reads the common coefficient and writes only live lanes. -/
private theorem masked_store_frame {α : Type} (indices : List α)
    (grad : RegionName) (offset : α → Nat) (value : α → ℝ)
    (active : α → Prop) [DecidablePred active] (s : BlockState) (r : RegionName) (o : Nat)
    (miss : r ≠ grad ∨ ∀ k ∈ indices, active k → o ≠ offset k) :
    (indices.foldl (fun acc k => if active k then acc.writeMem grad (offset k) (value k)
      else acc) s).mem r o = s.mem r o := by
  induction indices generalizing s with
  | nil => rfl
  | cons k tail ih =>
    have rest : r ≠ grad ∨ ∀ i ∈ tail, active i → o ≠ offset i :=
      miss.imp_right fun h i hi => h i (List.mem_cons_of_mem k hi)
    rw [List.foldl_cons]
    by_cases h : active k
    · rw [if_pos h, ih _ rest, BlockState.writeMem_mem]
      exact if_neg fun hit => miss.elim (fun hn => hn hit.1)
        (fun hn => hn k List.mem_cons_self h hit.2)
    · rw [if_neg h]
      exact ih _ rest

private theorem masked_store_hit {α : Type} (indices : List α)
    (grad : RegionName) (offset : α → Nat) (value : α → ℝ)
    (active : α → Prop) [DecidablePred active] (s : BlockState)
    (hinj : Function.Injective offset) {k : α} (hk : k ∈ indices) (hact : active k) :
    (indices.foldl (fun acc i => if active i then acc.writeMem grad (offset i) (value i)
      else acc) s).mem grad (offset k) = MemCell.real (value k) := by
  induction indices generalizing s with
  | nil => cases hk
  | cons a tail ih =>
    rw [List.foldl_cons]
    by_cases hkt : k ∈ tail
    · exact ih _ hkt
    · have hka : k = a := (List.mem_cons.mp hk).resolve_right hkt
      subst hka
      rw [if_pos hact]
      have hframe := masked_store_frame tail grad offset value active
        (s.writeMem grad (offset k) (value k)) grad (offset k)
        (Or.inr fun i hi _ heq => hkt (hinj heq ▸ hi))
      rw [hframe, BlockState.writeMem_mem]
      simp

theorem scale_tile_mem (grad coeff : RegionName) (n block : Nat) (s : BlockState) :
    ∃ t, exec (scaleMath grad coeff n block) s = some t ∧
      (∀ i : Fin block, s.pid * block + i.val < n →
        t.mem grad (s.pid * block + i.val) =
          MemCell.real (s.readMem coeff 0 * s.readMem grad (s.pid * block + i.val))) ∧
      ∀ r o, (r ≠ grad ∨ ∀ i : Fin block, s.pid * block + i.val < n →
        o ≠ s.pid * block + i.val) → t.mem r o = s.mem r o := by
  have hinj : Function.Injective (fun i : TileIndex [block] => s.pids 0 * block + i.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    obtain rfl : a = b := Fin.ext (Nat.add_left_cancel hab)
    rfl
  simp [scaleMath, scale_kernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    BlockState.pid_eq]
  refine ⟨fun i hi => ?_, fun r o hmiss => ?_⟩
  · rw [masked_store_hit _ _ _ _ _ _ hinj (TileShape.mem_allIndices [block] (i, PUnit.unit)) hi]
    simp [hi]
  · refine masked_store_frame _ _ _ _ _ _ _ _ ?_
    exact hmiss.imp_right fun h i _ => h i.1

theorem scale_tile_run (grad coeff : RegionName) (n block : Nat) (s : BlockState) :
    ∃ t, exec (scaleMath grad coeff n block) s = some t ∧
      (∀ i : Fin block, s.pid * block + i.val < n →
        t.readMem grad (s.pid * block + i.val) =
          s.readMem coeff 0 * s.readMem grad (s.pid * block + i.val)) ∧
      ∀ r o, (r ≠ grad ∨ ∀ i : Fin block, s.pid * block + i.val < n →
        o ≠ s.pid * block + i.val) → t.mem r o = s.mem r o := by
  obtain ⟨t, hExec, hMem, hFrame⟩ := scale_tile_mem grad coeff n block s
  refine ⟨t, hExec, fun i hi => ?_, hFrame⟩
  simp [BlockState.readMem, hMem i hi]

end

end VeriTile.Bench.NanoGPT.GradClip.TritonSource
