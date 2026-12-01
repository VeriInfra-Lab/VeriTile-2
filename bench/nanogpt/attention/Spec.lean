import VeriTile.Examples.FlashAttention1.Common.Spec

/-! Square, zero-dropout SDPA in nanoGPT's [B,H,T,D] view.
karpathy/nanoGPT@3adf61e154c3fe3fca428ad6bc3818b27a3b8291, model.py:56–70
supplies the transposes, causal flag, dropout setting and manual reference. -/
namespace VeriTile.Bench.NanoGPT.Attention
open VeriTile.Triton VeriTile.Examples

abbrev Tensor (B H T D : Nat) := TileIndex [B, H, T, D] → ℝ

noncomputable def defaultScale (D : Nat) : ℝ := 1 / Real.sqrt D

/-- Normalize over the keys admitted to each query row, independently per batch/head. -/
noncomputable def masked {B H T D : Nat} (allow : Fin T → Fin T → Prop)
    [DecidableRel allow] (q k v : Tensor B H T D) : Tensor B H T D :=
  fun (b, h, i, d, _) =>
    let weight := fun j : Fin T => if allow i j then
      Real.exp (defaultScale D * ∑ e : Fin D, q (b, h, i, e, ⟨⟩) * k (b, h, j, e, ⟨⟩)) else 0
    (∑ j : Fin T, weight j * v (b, h, j, d, ⟨⟩)) / (∑ j : Fin T, weight j)

/-- PyTorch SDPA with its default scale, is_causal=True, no extra mask, and dropout_p=0. -/
noncomputable def sdpa {B H T D : Nat} (q k v : Tensor B H T D) : Tensor B H T D :=
  masked (fun i j => j.val ≤ i.val) q k v

theorem sdpa_eq_fa1 {B H T D : Nat} (q k v : Tensor B H T D) :
    sdpa q k v = VeriTile.Examples.attentionReal4DCausal q k v (defaultScale D) := rfl

end VeriTile.Bench.NanoGPT.Attention
