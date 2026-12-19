import VeriTile.TileLang.Ops.Reduce
import VeriTile.Triton.Math.Reduction
import Mathlib.Data.Fin.Rev

/-! Exact-real interpretation of the A5.5 ordered nonempty folds. -/
namespace VeriTile.Bench.TileLang.Examples.Reduce
open VeriTile.TileLang.Ops VeriTile.Triton.TiledReduction

noncomputable section

/-- Real inputs in increasing order of their fragment indices. -/
def values {B : Nat} (xs : Fin B → ℝ) : List (WithBot ℝ) :=
  (List.ofFn xs).map some

private theorem sum_acc (l : List ℝ) (x : ℝ) :
    (l.map some).foldl (fun a b => lift₂ ReduceKind.sum.op a (b.map ReduceKind.sum.pre))
      (some x : WithBot ℝ) = some (x + l.sum) := by
  induction l generalizing x with
  | nil => simp
  | cons y l ih =>
    change (l.map some).foldl _ (some (x + y) : WithBot ℝ) = _
    exact (ih (x + y)).trans (by rw [List.sum_cons, add_assoc])

/-- The signed fold starts with lane zero and visits all remaining lanes in order. -/
theorem sum_values {B : Nat} (h : 0 < B) (xs : Fin B → ℝ) :
    ReduceKind.sum.fold (values xs) = some (tileSum xs) := by
  rw [values, tileSum, ← Fin.sum_ofFn]
  have hn : List.ofFn xs ≠ [] := by
    intro e
    have := congrArg List.length e
    simp at this
    omega
  cases hxs : List.ofFn xs with
  | nil => exact (hn hxs).elim
  | cons x l => exact sum_acc l x

private theorem max_acc (l : List ℝ) (x : ℝ) :
    (l.map some).foldl (fun a b => lift₂ ReduceKind.max.op a (b.map ReduceKind.max.pre))
      (some x : WithBot ℝ) = some (l.foldl max x) := by
  induction l generalizing x with
  | nil => rfl
  | cons y l ih => exact ih (max x y)

private theorem max_acc_le (l : List ℝ) (x z : ℝ) :
    l.foldl max x ≤ z ↔ ∀ y ∈ x :: l, y ≤ z := by
  induction l generalizing x with
  | nil => simp
  | cons y l ih => simp [ih, and_assoc]

/-- Uses the nonempty maximum of RowWiseMax, without an artificial zero sentinel. -/
theorem max_values {B : Nat} (h : 0 < B) (xs : Fin B → ℝ) :
    ReduceKind.max.fold (values xs) = some (tileMax h xs) := by
  cases B with
  | zero => omega
  | succ b =>
    unfold values
    cases hxs : List.ofFn xs with
    | nil =>
      have := congrArg List.length hxs
      simp at this
    | cons x l =>
      refine (max_acc l x).trans ?_
      congr 1
      apply le_antisymm
      · rw [max_acc_le, ← hxs]
        intro y hy
        obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hy
        exact Finset.le_sup' xs (Finset.mem_univ i)
      · refine Finset.sup'_le Finset.univ_nonempty xs ?_
        intro i _
        exact (max_acc_le l x _).mp le_rfl _ (hxs ▸ List.mem_ofFn.mpr ⟨i, rfl⟩)

/-- Reversing the lanes preserves the real sum. No FP reassociation is used. -/
theorem reversed_sum_values {B : Nat} (h : 0 < B) (xs : Fin B → ℝ) :
    ReduceKind.sum.fold (values fun i => xs i.rev) = some (tileSum xs) := by
  rw [sum_values h]
  exact congrArg some (Equiv.sum_comp Fin.revPerm xs)

end
end VeriTile.Bench.TileLang.Examples.Reduce
