import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Fin

/-! Real specification of nanoGPT's token and position embedding (#199), from the
documented meaning of `nn.Embedding` ("a simple lookup table", PyTorch 2.8) and
nanoGPT `3adf61e` `model.py`: `x = wte(idx) + wpe(pos)` (L179) with
`wte.weight = lm_head.weight` (L138). This model uses none of `padding_idx`, `sparse`, `max_norm` or `scale_grad_by_freq`.

`N = B * T` tokens are flattened; token `n` sits at position `n % T`. Ids are
`Fin V` here; `IdsInRange` is the precondition under which raw `int64` ids from
memory denote them. Every named definition was approved by the user on 2026-12-04
(decision bz), recorded by #1151 on 2026-12-05. -/

namespace VeriTile.Bench.NanoGPT.Embedding.Spec

open scoped BigOperators

variable {N T V C : Nat}

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
The precondition on raw token ids: each lies in `[0, V)`.
The PyTorch implementation rejects out-of-range ids. This specification covers only in-range ids. -/
def IdsInRange (V : Nat) (raw : Fin N → ℤ) : Prop :=
  ∀ n, 0 ≤ raw n ∧ raw n < V

instance (V : Nat) (raw : Fin N → ℤ) : Decidable (IdsInRange V raw) := by
  unfold IdsInRange; infer_instance

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
The ids denoted by raw ids in range. -/
def ids (raw : Fin N → ℤ) (h : IdsInRange V raw) : Fin N → Fin V :=
  fun n => ⟨(raw n).toNat, by have := h n; omega⟩

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
Forward: `out[n, c] = wte[ids n, c] + wpe[n % T, c]`. -/
def forward (hT : 0 < T) (ids : Fin N → Fin V) (wte : Fin V → Fin C → ℝ)
    (wpe : Fin T → Fin C → ℝ) : Fin N → Fin C → ℝ :=
  fun n c => wte (ids n) c + wpe ⟨n % T, Nat.mod_lt _ hT⟩ c

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
Embedding contribution to the `wte` gradient: the scatter-add
of the output gradient rows, summed over repeated ids. -/
def wteGrad (ids : Fin N → Fin V) (dout : Fin N → Fin C → ℝ) : Fin V → Fin C → ℝ :=
  fun v c => ∑ n ∈ Finset.univ.filter (fun n => ids n = v), dout n c

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
The `wpe` gradient: the sum over the batch at each position. -/
def wpeGrad (dout : Fin N → Fin C → ℝ) : Fin T → Fin C → ℝ :=
  fun t c => ∑ n ∈ Finset.univ.filter (fun n : Fin N => n.val % T = t.val), dout n c

/-- SIGNED: approved by the user on 2026-12-04 (#199; decision bz), recorded by #1151
on 2026-12-05.
Tied weights: `wte.weight` is `lm_head.weight`, so its
gradient is the `lm_head` weight gradient plus the embedding contribution. -/
def wteGradTied (dLmHead : Fin V → Fin C → ℝ) (ids : Fin N → Fin V)
    (dout : Fin N → Fin C → ℝ) : Fin V → Fin C → ℝ :=
  fun v c => dLmHead v c + wteGrad ids dout v c

end VeriTile.Bench.NanoGPT.Embedding.Spec
