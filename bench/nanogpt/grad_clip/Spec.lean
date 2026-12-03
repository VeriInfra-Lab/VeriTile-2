import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The exact-real L2 contract shared by the nanoGPT gradient-clipping
backends. Each index denotes one present gradient, with its own logical
length. PyTorch v2.8.0 skips absent gradients, returns the pre-clip norm,
and multiplies every present gradient by the same clamped coefficient.

The finite real domain and nonnegative maximum are the mathematical
contract. Storage, launch order and floating-point rounding are backend
concerns. The nanoGPT caller separately disables clipping when its configured
limit is zero. -/

namespace VeriTile.Bench.NanoGPT.GradClip

open scoped BigOperators

noncomputable section

variable {count : Nat} {lengths : Fin count → Nat}

/-- Logical coordinates of the present tensors, independent of storage. -/
abbrev Gradients (lengths : Fin count → Nat) := (t : Fin count) → Fin (lengths t) → ℝ

def epsilon : ℝ := 1 / 1000000

theorem epsilon_pos : 0 < epsilon := by norm_num [epsilon]

/-- Squared L2 norm of one gradient, with zero for an empty tensor. -/
def tensorSumSquares {n : Nat} (g : Fin n → ℝ) : ℝ :=
  ∑ i, (g i) ^ 2

theorem tensorSumSquares_nonneg {n : Nat} (g : Fin n → ℝ) : 0 ≤ tensorSumSquares g :=
  Finset.sum_nonneg fun i _ => sq_nonneg (g i)

def sumSquares (g : Gradients lengths) : ℝ :=
  ∑ t, tensorSumSquares (g t)

theorem sumSquares_nonneg (g : Gradients lengths) : 0 ≤ sumSquares g :=
  Finset.sum_nonneg fun t _ => tensorSumSquares_nonneg (g t)

/-- The pre-clip norm returned by the operation. -/
def globalNorm (g : Gradients lengths) : ℝ :=
  Real.sqrt (sumSquares g)

theorem globalNorm_nonneg (g : Gradients lengths) : 0 ≤ globalNorm g :=
  Real.sqrt_nonneg _

/-- In exact real arithmetic, taking the L2 norm of the individual L2 norms
equals taking one L2 norm over all the entries. -/
theorem globalNorm_eq_normOfNorms (g : Gradients lengths) :
    globalNorm g = Real.sqrt (∑ t, (Real.sqrt (tensorSumSquares (g t))) ^ 2) := by
  simp only [globalNorm, sumSquares, Real.sq_sqrt (tensorSumSquares_nonneg _)]

@[simp] theorem globalNorm_empty {widths : Fin 0 → Nat} (g : Gradients widths) :
    globalNorm g = 0 := by
  simp [globalNorm, sumSquares]

/-- The clamp used by PyTorch v2.8.0 at norm type 2. -/
def coefficient (maxNorm norm : ℝ) : ℝ :=
  min 1 (maxNorm / (norm + epsilon))

def clipped (g : Gradients lengths) (maxNorm : ℝ) : Gradients lengths :=
  fun t i => coefficient maxNorm (globalNorm g) * g t i

theorem denominator_pos {norm : ℝ} (hn : 0 ≤ norm) : 0 < norm + epsilon :=
  add_pos_of_nonneg_of_pos hn epsilon_pos

theorem coefficient_eq_one_iff {maxNorm norm : ℝ} (hn : 0 ≤ norm) :
    coefficient maxNorm norm = 1 ↔ norm + epsilon ≤ maxNorm := by
  have h := denominator_pos hn
  constructor
  · intro hc
    have hr := min_le_right (1 : ℝ) (maxNorm / (norm + epsilon))
    change min 1 (maxNorm / (norm + epsilon)) = 1 at hc
    rw [hc] at hr
    simpa using (le_div_iff₀ h).mp hr
  · intro hm
    exact min_eq_left ((le_div_iff₀ h).mpr (by simpa using hm))

theorem coefficient_lt_one_of_lt {maxNorm norm : ℝ} (hn : 0 ≤ norm)
    (h : maxNorm < norm + epsilon) : coefficient maxNorm norm < 1 := by
  exact lt_of_le_of_lt (min_le_right _ _) ((div_lt_iff₀ (denominator_pos hn)).mpr (by simpa using h))

/-- Inclusive boundary at the actual clamp. -/
theorem unchanged_of_norm_add_epsilon_le (g : Gradients lengths) {maxNorm : ℝ}
    (h : globalNorm g + epsilon ≤ maxNorm) : clipped g maxNorm = g := by
  have hc := (coefficient_eq_one_iff (globalNorm_nonneg g)).mpr h
  funext t i
  simp only [clipped, hc, one_mul]

theorem globalNorm_scale (g : Gradients lengths) {c : ℝ} (hc : 0 ≤ c) :
    globalNorm (fun t i => c * g t i) = c * globalNorm g := by
  have hs : sumSquares (fun t i => c * g t i) = c ^ 2 * sumSquares g := by
    simp only [sumSquares, tensorSumSquares, mul_pow, Finset.mul_sum]
  simp only [globalNorm, hs, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]

/-- The global post-clip L2 bound for every nonnegative maximum. -/
theorem clipped_norm_le (g : Gradients lengths) {maxNorm : ℝ} (hm : 0 ≤ maxNorm) :
    globalNorm (clipped g maxNorm) ≤ maxNorm := by
  let norm := globalNorm g
  let c := coefficient maxNorm norm
  have hd := denominator_pos (globalNorm_nonneg g)
  have hc : 0 ≤ c := le_min zero_le_one (div_nonneg hm hd.le)
  have hlim : c * (norm + epsilon) ≤ maxNorm :=
    (le_div_iff₀ hd).mp (min_le_right _ _)
  change globalNorm (fun t i => c * g t i) ≤ maxNorm
  rw [globalNorm_scale g hc]
  exact (mul_le_mul_of_nonneg_left (le_add_of_nonneg_right epsilon_pos.le) hc).trans hlim

end

end VeriTile.Bench.NanoGPT.GradClip
