import Mathlib.Data.Real.Sqrt

/-! Real-valued AdamW for nanoGPT's parameter groups. The host supplies the
learning rate at this optimizer step. A positive step counts from one. -/
namespace VeriTile.NanoGPT.AdamW

structure Options where
  lr : ℝ
  beta1 : ℝ
  beta2 : ℝ
  eps : ℝ
  weightDecay : ℝ

structure Cell where
  parameter : ℝ
  first : ℝ
  second : ℝ
  deriving Inhabited

/-- nanoGPT puts matrices and higher-rank tensors in the decayed group. -/
def groupDecay (options : Options) (rank : Nat) : ℝ :=
  if 2 ≤ rank then options.weightDecay else 0

/-- One step of the documented AdamW algorithm. All entries in a tensor share
the same step number, learning rate and group. Bias correction uses both
moments after updating them from their previous, possibly nonzero, values. -/
noncomputable def update (options : Options) (step : Nat) (rank : Nat)
    (old : Cell) (gradient : ℝ) : Cell :=
  let m := options.beta1 * old.first + (1 - options.beta1) * gradient
  let v := options.beta2 * old.second + (1 - options.beta2) * gradient ^ 2
  let mHat := m / (1 - options.beta1 ^ step)
  let vHat := v / (1 - options.beta2 ^ step)
  ⟨old.parameter - options.lr * groupDecay options rank * old.parameter -
     options.lr * mHat / (Real.sqrt vHat + options.eps), m, v⟩

/-- An entire tensor step uses the per-tensor group and independent scalar updates.
The index type can describe any tensor shape. -/
noncomputable def tensorStep {ι : Type*} (options : Options) (step rank : Nat)
    (old : ι → Cell) (gradient : ι → ℝ) (i : ι) : Cell :=
  update options step rank (old i) (gradient i)

theorem no_decay (options : Options) {rank : Nat} (h : rank < 2)
    (step : Nat) (old : Cell) (g : ℝ) :
    update options step rank old g = update { options with weightDecay := 0 } step rank old g := by
  simp [update, groupDecay, Nat.not_le.mpr h]

/-- Holding the gradient and moments fixed isolates decoupled weight decay. -/
theorem matrix_vs_vector (options : Options) (step : Nat) (old : Cell) (g : ℝ) :
    (update options step 2 old g).parameter - (update options step 1 old g).parameter =
      -(options.lr * options.weightDecay * old.parameter) := by
  simp [update, groupDecay]
end VeriTile.NanoGPT.AdamW
