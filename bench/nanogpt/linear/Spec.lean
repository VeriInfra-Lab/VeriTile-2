import Mathlib.Data.Fintype.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic

/-! nanoGPT Linear uses PyTorch's output-by-input weight layout. Token rows
flatten the leading batch and sequence axes. Bias is optional in the forward
map; only a layer that owns a bias parameter requests its gradient.
See [kernel map, row 3](../../../documents/nanogpt/KernelMap.md#3-linear). -/
namespace VeriTile.NanoGPT.Linear

abbrev Matrix (rows cols : Nat) := Fin rows → Fin cols → ℝ

noncomputable def forward (x : Matrix rows inputs) (w : Matrix outputs inputs)
    (bias : Option (Fin outputs → ℝ)) (r : Fin rows) (o : Fin outputs) : ℝ :=
  (∑ k, x r k * w o k) + (bias.map (· o)).getD 0

noncomputable def gradX (dy : Matrix rows outputs) (w : Matrix outputs inputs)
    (r : Fin rows) (i : Fin inputs) : ℝ := ∑ o, dy r o * w o i

noncomputable def gradW (dy : Matrix rows outputs) (x : Matrix rows inputs)
    (o : Fin outputs) (i : Fin inputs) : ℝ := ∑ r, dy r o * x r i

noncomputable def gradB (dy : Matrix rows outputs) (o : Fin outputs) : ℝ := ∑ r, dy r o

end VeriTile.NanoGPT.Linear
