import bench.nanogpt.grad_clip.Spec
import Mathlib.Algebra.BigOperators.Fin
import VeriTile.Triton.Semantics.TiledIndexing

namespace VeriTile.Bench.NanoGPT.GradClip

open scoped BigOperators
open VeriTile.Triton.TiledLogSumExp

noncomputable section

/-- A tile has width 'extra + 1'. Ceiling division is zero for an empty input. -/
def tileCount (length extra : Nat) : Nat :=
  (length + extra) / (extra + 1)

/-- The logical values produced by one complete masked reduction grid. -/
def tileValues {length : Nat} (extra : Nat) (g : Fin length → ℝ) :
    Fin (tileCount length extra) → ℝ :=
  fun p => ∑ i : Fin (extra + 1),
    if h : p.val * (extra + 1) + i.val < length then g ⟨_, h⟩ else 0

theorem sum_tileValues {length : Nat} (extra : Nat) (g : Fin length → ℝ) :
    (∑ p, tileValues extra g p) = ∑ i, g i := by
  unfold tileValues tileCount
  rw [sum_exp_partition extra g]
  apply Finset.sum_congr rfl
  intro p _
  rw [validLanes, Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : p.val * (extra + 1) + i.val < length
  · simp [hi, blockIndex]
  · simp [hi]

theorem tileCount_lt {length extra : Nat} (hl : 1 < length) (he : 0 < extra) :
    tileCount length extra < length := by
  apply (Nat.div_lt_iff_lt_mul (Nat.succ_pos extra)).mpr
  change length + extra < length * (extra + 1)
  rw [Nat.mul_add, Nat.mul_one]
  have h := Nat.mul_le_mul_right extra (show 2 ≤ length by omega)
  rw [two_mul] at h
  omega

end

end VeriTile.Bench.NanoGPT.GradClip
