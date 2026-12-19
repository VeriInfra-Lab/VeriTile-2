import Mathlib.Analysis.Calculus.Deriv.Basic
import VeriTile.Triton.Random.DropoutFormula
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Shared exact-real deterministic specification for nanoGPT dropout with
`p > 0` (K-N.16, #213; reusable by future TileLang dropout #225).

The specification is parameterized over Triton's deterministic Philox4x32-10
uniform generator (`VeriTile.Triton.Random.randReal seed offset .bits32 10`),
using the inverted-dropout formula:
- Keep indicator: `m(p, seed, offset) = (randReal seed offset .bits32 10 > p)`
- Forward:  `out[i] = x[i] * m / (1 - p)`
- Backward: `dx[i]  = dy[i] * m / (1 - p)` using the exact same `seed` and
  `offset`, so forward and backward share the same keep mask and `backwardCell`
  equals the exact partial derivative of `forwardCell` with respect to `x`.

Explicit non-claims:
1. This specification does NOT claim equality with PyTorch's random stream
   (`torch.nn.Dropout` / CUDA Philox RNG state, offset convention, or
   threshold direction).
2. This specification makes NO probabilistic, distributional, or statistical
   claim (no claim about expectation, variance, independence, or uniformity of
   Philox outputs).
3. Claim boundary: exact real-arithmetic semantics; IEEE-754 floating-point
   rounding bounds are tracked separately. -/
namespace VeriTile.Bench.NanoGPT.Dropout

open VeriTile.Triton

/-- Exact-real keep predicate from Triton's deterministic Philox4x32-10 uniform
draw: lane `offset` is kept iff `randReal seed offset .bits32 10 > p`. -/
def keepProp (p : ℝ) (seed : Int) (offset : Nat) : Prop :=
  Random.randReal seed (offset : Int) .bits32 10 > p

/-- Boolean keep mask matching `tl.rand(seed, offsets) > p` in exact reals. -/
noncomputable def keepMask (p : ℝ) (seed : Int) (offset : Nat) : Bool := by
  classical
  exact decide (keepProp p seed offset)

/-- Computable rational keep mask for rational dropout probabilities `p : Rat`.
Coincides with `keepMask (p : ℝ)` via `keepMask_rat`. -/
def keepMaskRat (p : Rat) (seed : Int) (offset : Nat) : Bool :=
  decide (Random.randRat seed (offset : Int) .bits32 10 > p)

theorem keepMask_eq_true_iff (p : ℝ) (seed : Int) (offset : Nat) :
    keepMask p seed offset = true ↔ Random.randReal seed (offset : Int) .bits32 10 > p := by
  classical
  simp [keepMask, keepProp]

theorem keepMask_eq_false_iff (p : ℝ) (seed : Int) (offset : Nat) :
    keepMask p seed offset = false ↔ ¬ (Random.randReal seed (offset : Int) .bits32 10 > p) := by
  classical
  simp [keepMask, keepProp]

theorem keepMask_rat (p : Rat) (seed : Int) (offset : Nat) :
    keepMask (p : ℝ) seed offset = keepMaskRat p seed offset := by
  classical
  unfold keepMask keepProp keepMaskRat Random.randReal
  have hiff : ((Random.randRat seed (offset : Int) .bits32 10 : ℝ) > (p : ℝ)) ↔
      (Random.randRat seed (offset : Int) .bits32 10 > p) := by
    exact Rat.cast_lt
  by_cases h : Random.randRat seed (offset : Int) .bits32 10 > p
  · simp [h, hiff.mpr h]
  · simp [h, mt hiff.mp h]

/-- Forward dropout on a single cell: `x * m / (1 - p)` where
`m = keepMask p seed offset`. -/
noncomputable def forwardCell (p : ℝ) (seed : Int) (offset : Nat) (x : ℝ) : ℝ :=
  if keepMask p seed offset then x / (1 - p) else 0

/-- Vector forward dropout on length-`n` real slices using 0-based lane offsets. -/
noncomputable def forward {n : Nat} (p : ℝ) (seed : Int) (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  forwardCell p seed i.val (x i)

/-- Backward dropout on a single cell: `dy * m / (1 - p)` recomputing the exact
same keep mask `keepMask p seed offset` from the same `seed` and `offset`. -/
noncomputable def backwardCell (p : ℝ) (seed : Int) (offset : Nat) (dy : ℝ) : ℝ :=
  if keepMask p seed offset then dy / (1 - p) else 0

/-- Vector backward dropout on length-`n` real slices using the same 0-based
lane offsets as `forward`. -/
noncomputable def backward {n : Nat} (p : ℝ) (seed : Int) (dy : Fin n → ℝ) (i : Fin n) : ℝ :=
  backwardCell p seed i.val (dy i)

/-- Explicit forward keep mask alias for stating forward/backward mask identity. -/
noncomputable def forwardMask (p : ℝ) (seed : Int) (offset : Nat) : Bool :=
  keepMask p seed offset

/-- Explicit backward keep mask alias for stating forward/backward mask identity. -/
noncomputable def backwardMask (p : ℝ) (seed : Int) (offset : Nat) : Bool :=
  keepMask p seed offset

/-- `forwardCell` coincides with the library's `VeriTile.Triton.Random.seededDropoutExpected`. -/
theorem forwardCell_eq_seededDropoutExpected (input : Nat → ℝ) (p : ℝ)
    (seed : Int) (offset : Nat) :
    forwardCell p seed offset (input offset) =
      Random.seededDropoutExpected input p seed offset := by
  unfold forwardCell Random.seededDropoutExpected
  by_cases h : Random.randReal seed (offset : Int) .bits32 10 > p
  · rw [if_pos ((keepMask_eq_true_iff p seed offset).mpr h), if_pos h]
  · rw [if_neg (by rw [(keepMask_eq_false_iff p seed offset).mpr h]; decide), if_neg h]

/-- `backwardCell` coincides with `seededDropoutExpected` applied to the upstream
cotangent `dy` at the exact same `seed` and `offset`. -/
theorem backwardCell_eq_seededDropoutExpected (dy : Nat → ℝ) (p : ℝ)
    (seed : Int) (offset : Nat) :
    backwardCell p seed offset (dy offset) =
      Random.seededDropoutExpected dy p seed offset := by
  exact forwardCell_eq_seededDropoutExpected dy p seed offset

/-- Forward and backward use the exact same keep mask at every `(p, seed, offset)`,
and for `p < 1` and nonzero inputs `(x, dy)` they have identical nonzero support. -/
theorem forward_backward_same_mask (p : ℝ) (seed : Int) (offset : Nat) :
    forwardMask p seed offset = backwardMask p seed offset ∧
    (p < 1 → ∀ x dy : ℝ, x ≠ 0 → dy ≠ 0 →
      (forwardCell p seed offset x ≠ 0 ↔ backwardCell p seed offset dy ≠ 0)) := by
  refine ⟨rfl, fun hp x dy hx hdy => ?_⟩
  have hden : 1 - p ≠ 0 := sub_ne_zero.mpr (ne_of_gt hp)
  unfold forwardCell backwardCell
  cases h : keepMask p seed offset <;> simp [div_eq_zero_iff, hx, hdy, hden]

/-- Exact derivative of `forwardCell p seed offset` with respect to `x`. -/
theorem forwardCell_hasDerivAt (p : ℝ) (seed : Int) (offset : Nat) (x : ℝ) :
    HasDerivAt (forwardCell p seed offset) (if keepMask p seed offset then 1 / (1 - p) else 0) x := by
  unfold forwardCell
  cases h : keepMask p seed offset
  · simpa using hasDerivAt_const x (0 : ℝ)
  · simpa [one_div] using (hasDerivAt_id x).div_const (1 - p)

/-- `backwardCell` equals `dy * deriv (forwardCell p seed offset) x` for every
`x`, `dy`, `p`, `seed`, and `offset`. -/
theorem backwardCell_eq_deriv (p : ℝ) (seed : Int) (offset : Nat) (x dy : ℝ) :
    backwardCell p seed offset dy = dy * deriv (forwardCell p seed offset) x := by
  rw [(forwardCell_hasDerivAt p seed offset x).deriv]
  unfold backwardCell
  cases keepMask p seed offset
  · simp
  · simp [div_eq_mul_inv]

/-- At `p = 1`, every Philox draw lies strictly below `1`, so both forward and
backward cells vanish identically. -/
theorem forwardCell_p_one (seed : Int) (offset : Nat) (x : ℝ) :
    forwardCell 1 seed offset x = 0 := by
  have h := forwardCell_eq_seededDropoutExpected (fun _ => x) 1 seed offset
  rw [Random.seededDropoutExpected_real_p_one] at h
  exact h

theorem backwardCell_p_one (seed : Int) (offset : Nat) (dy : ℝ) :
    backwardCell 1 seed offset dy = 0 :=
  forwardCell_p_one seed offset dy

/-- Symbolic negative lemma: evaluating backward with a shifted offset
`offset + 1` strictly disagrees with `backwardCell p seed offset dy` whenever
the masks at `offset` and `offset + 1` differ, `p < 1`, and `dy ≠ 0`. -/
theorem shifted_offset_disagrees_of_mask_ne (p : ℝ) (hp : p < 1)
    (seed : Int) (offset : Nat) (dy : ℝ) (hdy : dy ≠ 0)
    (hne : keepMask p seed offset ≠ keepMask p seed (offset + 1)) :
    backwardCell p seed (offset + 1) dy ≠ backwardCell p seed offset dy := by
  have hden : 1 - p ≠ 0 := sub_ne_zero.mpr (ne_of_gt hp)
  have hdiv : dy / (1 - p) ≠ 0 := div_ne_zero hdy hden
  unfold backwardCell
  cases h0 : keepMask p seed offset <;> cases h1 : keepMask p seed (offset + 1)
  · exact absurd (h0.trans h1.symm) hne
  · simpa using hdiv
  · simpa using hdiv.symm
  · exact absurd (h0.trans h1.symm) hne

/-- Vector-level symbolic negative lemma for shifted backward offset `i + 1`. -/
theorem shifted_backward_disagrees_of_mask_ne {n : Nat} (p : ℝ) (hp : p < 1)
    (seed : Int) (dy : Fin n → ℝ) (i : Fin n) (hdy : dy i ≠ 0)
    (hne : keepMask p seed i.val ≠ keepMask p seed (i.val + 1)) :
    backwardCell p seed (i.val + 1) (dy i) ≠ backward p seed dy i :=
  shifted_offset_disagrees_of_mask_ne p hp seed i.val (dy i) hdy hne

#axiomsClean keepMask_rat
#axiomsClean forwardCell_eq_seededDropoutExpected
#axiomsClean backwardCell_eq_seededDropoutExpected
#axiomsClean forward_backward_same_mask
#axiomsClean forwardCell_hasDerivAt
#axiomsClean backwardCell_eq_deriv
#axiomsClean forwardCell_p_one
#axiomsClean backwardCell_p_one
#axiomsClean shifted_offset_disagrees_of_mask_ne
#axiomsClean shifted_backward_disagrees_of_mask_ne

#print_trust_assumptions forwardCell_eq_seededDropoutExpected
#print_trust_assumptions forward_backward_same_mask
#print_trust_assumptions backwardCell_eq_deriv
#print_trust_assumptions shifted_offset_disagrees_of_mask_ne

end VeriTile.Bench.NanoGPT.Dropout
