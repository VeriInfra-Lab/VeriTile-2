import VeriTile.Meta.StatementAudit
import bench.nanogpt.grad_clip.triton.RealCorrect

namespace VeriTile.Bench.NanoGPT.GradClip.Check

open TritonSource
open scoped BigOperators

noncomputable section

private abbrev singleton (x : ℝ) : Gradients (fun _ : Fin 1 => 1) := fun _ _ => x

private theorem singleton_norm (x : ℝ) (hx : 0 ≤ x) : globalNorm (singleton x) = x := by
  change Real.sqrt (∑ _t : Fin 1, ∑ _i : Fin 1, x ^ 2) = x
  simpa using Real.sqrt_sq hx

-- Check equality at the inclusive clamp boundary.
example : clipped (singleton (999999 / 1000000)) 1 = singleton (999999 / 1000000) := by
  apply unchanged_of_norm_add_epsilon_le
  rw [singleton_norm _ (by norm_num)]
  norm_num [epsilon]

-- A norm strictly below the maximum can still cause an actual nonzero
-- gradient element to shrink in the signed epsilon band.
example : globalNorm (singleton (1999999 / 2000000)) < 1 ∧
    clipped (singleton (1999999 / 2000000)) 1 0 0 < singleton (1999999 / 2000000) 0 0 := by
  have hpos : 0 ≤ (1999999 / 2000000 : ℝ) := by norm_num
  have hn := singleton_norm _ hpos
  constructor
  · rw [hn]
    norm_num
  · change coefficient 1 (globalNorm (singleton (1999999 / 2000000))) *
        (1999999 / 2000000) < (1999999 / 2000000)
    rw [hn]
    norm_num [coefficient, epsilon]

-- Zero maximum and no present gradients remain well defined.
example : globalNorm (clipped (singleton 7) 0) = 0 :=
  le_antisymm (clipped_norm_le _ le_rfl) (globalNorm_nonneg _)

example (g : Gradients (fun _ : Fin 0 => 0)) : globalNorm g = 0 :=
  globalNorm_empty g

private def heterogeneousWidths : Fin 3 → Nat :=
  fun t => if t.val = 0 then 1 else if t.val = 1 then 0 else 2

private def heterogeneous : Gradients heterogeneousWidths :=
  fun t i => if t.val = 0 then 3 else if i.val = 0 then 4 else 0

-- Two nonempty gradients contribute to one sqrt, with the empty slot skipped.
example : globalNorm heterogeneous = 5 := by
  unfold globalNorm
  have h0 : tensorSumSquares (heterogeneous 0) = 9 := by
    change (∑ _i : Fin 1, (3 : ℝ) ^ 2) = 9
    norm_num
  have h1 : tensorSumSquares (heterogeneous 1) = 0 := by
    change (∑ i : Fin 0, (if i.val = 0 then 4 else 0 : ℝ) ^ 2) = 0
    simp
  have h2 : tensorSumSquares (heterogeneous 2) = 16 := by
    change (∑ i : Fin 2, (if i.val = 0 then 4 else 0 : ℝ) ^ 2) = 16
    norm_num [Fin.sum_univ_succ]
  have h : sumSquares heterogeneous = 5 ^ 2 := by
    rw [sumSquares, Fin.sum_univ_three, h0, h1, h2]
    norm_num
  rw [h, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 5)]

#axiomsClean globalNorm_eq_normOfNorms
#axiomsClean unchanged_of_norm_add_epsilon_le
#axiomsClean clipped_norm_le
#axiomsClean reduce_projection
#axiomsClean coefficient_projection
#axiomsClean scale_projection
#axiomsClean clip_correct

end

end VeriTile.Bench.NanoGPT.GradClip.Check
