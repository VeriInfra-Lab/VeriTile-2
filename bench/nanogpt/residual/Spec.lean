import Mathlib.Data.Real.Basic
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Random.Values

/-! Shared real-arithmetic specification for nanoGPT residual addition and
dropout at `p = 0` (K-N.15, #212).

nanoGPT `3adf61e`:
- `model.py` L104–L105 (residuals in `Block.forward`):
    `x = x + self.attn(self.ln_1(x))`
    `x = x + self.mlp(self.ln_2(x))`
- `model.py` uses `nn.Dropout(config.dropout)` at four sites (`drop`, `attn_dropout`,
  `resid_dropout` in `CausalSelfAttention`, `dropout` in `MLP`), with `train.py` L55
  default `dropout = 0.0`.

PyTorch 2.8 `torch.nn.Dropout(p)` and the specification's dropout model:
- During training, zeroes each element independently with probability `p` (Bernoulli
  keep probability `1 - p`) and scales kept elements by `1 / (1 - p)`.
- During evaluation (`training = false`), computes the identity function.
- `bernoulliKeep p u := decide (p ≤ u)` is this specification's own keep rule (matching
  PyTorch's keep probability `1 - p`, where PyTorch compares against `1 - p`); only its
  `p = 0` behavior — keeping every uniform draw `u ∈ [0, 1)` with scale `1 / (1 - 0) = 1` —
  is relied on for the identity theorems, which prove `dropout` at `p = 0` is the identity
  for the spec model (not PyTorch's runtime).

Claim boundary: real-arithmetic semantics; IEEE-754 floating-point rounding bounds
are tracked separately (#1677–#1691). Dropout with `p > 0` is tracked separately
under K-N.16 (#213) and K-N.28 (#225). -/
namespace VeriTile.Bench.NanoGPT.Residual

open VeriTile.Triton

/-- nanoGPT `train.py` L55 default dropout probability (`dropout = 0.0`). -/
def trainDefaultDropoutP : ℝ := 0

/-- Pointwise residual addition on real scalars: `x + y`. -/
def residualAddScalar (x y : ℝ) : ℝ := x + y

/-- Vector residual addition on length-`n` real slices: `(x + y)_i = x_i + y_i`. -/
def residualAdd {n : Nat} (x y : Fin n → ℝ) (i : Fin n) : ℝ :=
  residualAddScalar (x i) (y i)

/-- Inverted dropout on one cell in training mode, relative to a Boolean keep mask:
kept lanes scale by `1 / (1 - p)` and dropped lanes become `0`. -/
noncomputable def dropoutTrainCell (p : ℝ) (keep : Bool) (x : ℝ) : ℝ :=
  if keep then x / (1 - p) else 0

/-- PyTorch `nn.Dropout(p)` on one cell in either `training` or `eval` mode. -/
noncomputable def dropoutCell (training : Bool) (p : ℝ) (keep : Bool) (x : ℝ) : ℝ :=
  if training then dropoutTrainCell p keep x else x

/-- Vector dropout on length-`n` real slices, relative to a per-lane keep mask. -/
noncomputable def dropout {n : Nat} (training : Bool) (p : ℝ) (keep : Fin n → Bool)
    (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  dropoutCell training p (keep i) (x i)

/-- Bernoulli keep indicator from a uniform draw `u ∈ [0, 1)`: keep iff `p ≤ u`.
This is the model's own keep rule (same Bernoulli distribution as PyTorch's `u < 1 - p`);
only its `p = 0` behavior — keeping every draw `u ≥ 0`, including every Philox
`Random.randReal` draw in `[0, 1)` — is relied on. -/
noncomputable def bernoulliKeep (p u : ℝ) : Bool :=
  decide (p ≤ u)

/-- Residual addition is commutative. -/
theorem residualAdd_comm {n : Nat} (x y : Fin n → ℝ) :
    residualAdd x y = residualAdd y x := by
  funext i
  exact add_comm (x i) (y i)

/-- Adding zero on the right preserves the residual stream. -/
theorem residualAdd_zero_right {n : Nat} (x : Fin n → ℝ) :
    residualAdd x (fun _ => 0) = x := by
  funext i
  simp [residualAdd, residualAddScalar]

/-- In evaluation mode (`training = false`), dropout is the identity for any `p` and mask. -/
theorem dropoutCell_eval (p : ℝ) (keep : Bool) (x : ℝ) :
    dropoutCell false p keep x = x := rfl

/-- In training mode at `p = 0`, a kept lane is returned unchanged (`x / (1 - 0) = x`). -/
theorem dropoutTrainCell_zero (x : ℝ) :
    dropoutTrainCell 0 true x = x := by
  simp [dropoutTrainCell]

/-- At `p = 0`, every non-negative draw `u ≥ 0` produces `bernoulliKeep 0 u = true`. -/
theorem bernoulliKeep_zero_of_nonneg {u : ℝ} (hu : 0 ≤ u) :
    bernoulliKeep 0 u = true := by
  simp [bernoulliKeep, hu]

/-- At `p = 0`, every deterministic Philox `Random.randReal` draw produces `keep = true`. -/
theorem bernoulliKeep_zero_rand (seed off : Int) (bw : Random.OffsetWidth) (rounds : Nat) :
    bernoulliKeep 0 (Random.randReal seed off bw rounds) = true :=
  bernoulliKeep_zero_of_nonneg (Random.randReal_range seed off bw rounds).1

/-- Cell-level identity: at `p = 0` (`trainDefaultDropoutP`), for any `training` flag and
any non-negative uniform draw `u ≥ 0`, dropout is the identity function `x ↦ x`. -/
theorem dropoutCell_zero_eq_id (training : Bool) {u : ℝ} (hu : 0 ≤ u) (x : ℝ) :
    dropoutCell training trainDefaultDropoutP (bernoulliKeep trainDefaultDropoutP u) x = x := by
  cases training
  · rfl
  · simp [dropoutCell, dropoutTrainCell, trainDefaultDropoutP, bernoulliKeep, hu]

/-- Vector-level identity: at `p = 0` (`trainDefaultDropoutP`, the nanoGPT `train.py`
default), for any `training` flag and any vector of uniform draws `u i ≥ 0`, dropout is
the identity on `Fin n → ℝ`. -/
theorem dropout_zero_eq_id {n : Nat} (training : Bool) (u : Fin n → ℝ)
    (hu : ∀ i : Fin n, 0 ≤ u i) (x : Fin n → ℝ) :
    dropout training trainDefaultDropoutP (fun i => bernoulliKeep trainDefaultDropoutP (u i)) x = x := by
  funext i
  exact dropoutCell_zero_eq_id training (hu i) (x i)

/-- Specialization of `dropout_zero_eq_id` to deterministic Philox `Random.randReal` draws. -/
theorem dropout_zero_rand_eq_id {n : Nat} (training : Bool) (seed : Int)
    (bw : Random.OffsetWidth) (rounds : Nat) (x : Fin n → ℝ) :
    dropout training trainDefaultDropoutP
      (fun i => bernoulliKeep trainDefaultDropoutP (Random.randReal seed i.val bw rounds)) x = x :=
  dropout_zero_eq_id training (fun i => Random.randReal seed i.val bw rounds)
    (fun i => (Random.randReal_range seed i.val bw rounds).1) x

/-- Composing residual addition with `train.py`'s default `dropout(p = 0)` on the sublayer
branch reduces identically to `residualAdd x y`. -/
theorem residualAdd_dropout_zero {n : Nat} (training : Bool) (u : Fin n → ℝ)
    (hu : ∀ i : Fin n, 0 ≤ u i) (x y : Fin n → ℝ) :
    residualAdd x
      (dropout training trainDefaultDropoutP (fun i => bernoulliKeep trainDefaultDropoutP (u i)) y) =
      residualAdd x y := by
  rw [dropout_zero_eq_id training u hu y]

/-! ### Negative controls -/

/-- Negative control 1: in training mode, a dropped lane (`keep = false`) on any nonzero
input `x ≠ 0` is NOT the identity (`0 ≠ x`), for every `p`. -/
theorem dropoutTrainCell_dropped_ne_id (p x : ℝ) (hx : x ≠ 0) :
    dropoutTrainCell p false x ≠ x := by
  simp [dropoutTrainCell, hx.symm]

/-- Negative control 2: in training mode with `0 < p < 1`, even a KEPT lane (`keep = true`)
on any nonzero input `x ≠ 0` is NOT the identity because inverted dropout scales by
`1 / (1 - p) ≠ 1`. -/
theorem dropoutTrainCell_pos_kept_ne_id {p x : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hx : x ≠ 0) :
    dropoutTrainCell p true x ≠ x := by
  simp only [dropoutTrainCell, ↓reduceIte]
  intro h
  have h1mp : 1 - p ≠ 0 := by linarith
  have hmul : x = x * (1 - p) := (div_eq_iff h1mp).mp h
  have hxp : x * p = 0 := by linarith
  rcases mul_eq_zero.mp hxp with rfl | hpz
  · exact hx rfl
  · linarith

/-- Negative control 3: with `0 < p < 1`, a draw `u < p` causes training-mode dropout to
drop a nonzero input and therefore disagree with the identity. -/
theorem dropoutCell_pos_ne_id {p u x : ℝ} (hu : u < p) (hx : x ≠ 0) :
    dropoutCell true p (bernoulliKeep p u) x ≠ x := by
  have hkeep : bernoulliKeep p u = false := by
    simp [bernoulliKeep, not_le.mpr hu]
  rw [dropoutCell, if_pos rfl, hkeep]
  exact dropoutTrainCell_dropped_ne_id p x hx

/-- Negative control 4: subtraction `x - y` does not satisfy `residualAddScalar x y`
whenever `y ≠ 0`. -/
theorem sub_ne_residualAddScalar {x y : ℝ} (hy : y ≠ 0) :
    x - y ≠ residualAddScalar x y := by
  unfold residualAddScalar
  intro h
  apply hy
  linarith

/-- Negative control 5: omitting the residual branch (`x` instead of `x + y`) disagrees
with `residualAddScalar x y` whenever `y ≠ 0`. -/
theorem drop_branch_ne_residualAddScalar {x y : ℝ} (hy : y ≠ 0) :
    x ≠ residualAddScalar x y := by
  unfold residualAddScalar
  intro h
  apply hy
  linarith

#axiomsClean residualAdd_comm
#axiomsClean residualAdd_zero_right
#axiomsClean dropoutCell_eval
#axiomsClean dropoutTrainCell_zero
#axiomsClean bernoulliKeep_zero_of_nonneg
#axiomsClean bernoulliKeep_zero_rand
#axiomsClean dropoutCell_zero_eq_id
#axiomsClean dropout_zero_eq_id
#axiomsClean dropout_zero_rand_eq_id
#axiomsClean residualAdd_dropout_zero
#axiomsClean dropoutTrainCell_dropped_ne_id
#axiomsClean dropoutTrainCell_pos_kept_ne_id
#axiomsClean dropoutCell_pos_ne_id
#axiomsClean sub_ne_residualAddScalar
#axiomsClean drop_branch_ne_residualAddScalar

end VeriTile.Bench.NanoGPT.Residual
