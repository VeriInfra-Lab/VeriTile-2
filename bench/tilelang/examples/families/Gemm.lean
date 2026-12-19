import bench.tilelang.examples.families.Arithmetic

/-! B1. Connect a padded tile of the strided product to the signed GEMM rule. -/
namespace VeriTile.Bench.TileLang.Examples.Families
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Dist
noncomputable section

private theorem dot_real (A B : Expr.Region) (s : DistState) (r c : Nat)
    (x y : Nat → ℝ) (k : Nat)
    (hx : ∀ i, i < k → s.cell (gemmA A false r i) = .of .fp32 (some (x i)))
    (hy : ∀ i, i < k → s.cell (gemmB B false i c) = .of .fp32 (some (y i))) :
    gemmDot A B false false k r c s =
      ((∑ i ∈ Finset.range k, x i * y i : ℝ) : WithBot ℝ) := by
  unfold gemmDot
  induction k with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton,
        Finset.sum_range_succ, WithBot.coe_add, ih (fun i hi => hx i (by omega))
          (fun i hi => hy i (by omega)), hx k (by omega), hy k (by omega)]
    rfl

private theorem padded_mul (p : Prop) [Decidable p] (x y : ℝ) :
    (if p then x else 0) * (if p then y else 0) = if p then x * y else 0 := by
  by_cases h : p <;> simp [h]

/-- One inner tile. Both shared-memory views hold zero off the valid K range.
The precondition is the real signed test on the operand regions, including
layout, allocation extent and separation. No successful execution is assumed. -/
theorem gemm_tile_step (A B C : Expr.Region) (a : Agent) (s : DistState)
    (r c tile k : Nat) (x y : Nat → ℝ)
    (ok : gemmAdmits supportConservative a A B C [32,32] [32,32] [32,32] false false = true)
    (dims : gemmDims? A B C false false = some (32,32,32)) (dtype : C.dtype = .fp32)
    (hr : r < 32) (hc : c < 32)
    (hx : ∀ i, i < 32 → s.cell (gemmA A false r i) =
      .of .fp32 (some (if tile * 32 + i < k then x (tile * 32 + i) else 0)))
    (hy : ∀ i, i < 32 → s.cell (gemmB B false i c) =
      .of .fp32 (some (if tile * 32 + i < k then y (tile * 32 + i) else 0)))
    (hz : s.cell (C.addrAt [r,c]) = .of .fp32 (some (tiledDot (fun i => x i * y i) k tile))) :
    ∃ t, (gemmContract supportConservative a A B C [32,32] [32,32] [32,32] false false false).run s =
      some t ∧ t.cell (C.addrAt [r,c]) = .of .fp32 (some (tiledDot (fun i => x i * y i) k (tile+1))) := by
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp
    ((gemmContract_run_isSome supportConservative a A B C [32,32] [32,32] [32,32]
      false false false s).trans ok)
  refine ⟨t, ht, ?_⟩
  rw [gemmContract_read ht dims hr hc, hz, dtype, dot_real A B s r c
    (fun j => if tile * 32 + j < k then x (tile * 32 + j) else 0)
    (fun j => if tile * 32 + j < k then y (tile * 32 + j) else 0) 32 hx hy]
  simp only [tiledDot, padded_mul]
  rfl

#axiomsClean gemm_tile_step
end
end VeriTile.Bench.TileLang.Examples.Families
