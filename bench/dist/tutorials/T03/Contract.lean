import VeriTile.Dist.Spec.AllGather
import VeriTile.Dist.Exec
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T03
open VeriTile.Triton VeriTile.Dist

/-- The pinned host exchanges signed bytes. An input word ranges from -128 to
127; S7 sees its exact integral value as a real. -/
abbrev Byte := Fin 256
def signedByte (b : Byte) : Int := if b.val < 128 then b.val else (b.val : Int) - 256
def byteCell (b : Byte) : MemCell := .of .int (signedByte b)
def byteAt (rank offset : Nat) : Addr := ⟨.global rank,"buf",offset⟩
def signalAt (rank owner : Nat) : Addr := ⟨.global rank,"flag",owner⟩
noncomputable def tensor (x : Fin n → Fin width → Byte) : RankTensor n (Fin width × Unit) :=
  fun r i => signedByte (x r i.1)
def Inputs (x : Fin n → Fin width → Byte) (s : DistState) : Prop :=
  ∀ (r : Fin n) (i : Fin width), s.cell (byteAt r (r.val*width+i.val)) = byteCell (x r i)
/-- The same signed S7 allGather indexing used by T02, with the physical i8
transport of T03. -/
def Result (x : Fin n → Fin width → Byte) (s : DistState) : Prop :=
  ∀ (d r : Fin n) (i : Fin width), ((s.cell (byteAt d (r.val*width+i.val))).readAs .int).map (fun z => (z : ℝ)) =
    some (allGather (tensor x) d (finProdFinEquiv (r,i),()))
theorem result_of_cells (x : Fin n → Fin width → Byte) (s : DistState)
    (h : ∀ (d r : Fin n) (i : Fin width), s.cell (byteAt d (r.val*width+i.val)) = byteCell (x r i)) : Result x s := by
  intro d r i
  rw [h,allGather_apply]
  rfl
#axiomsClean result_of_cells
end VeriTile.Bench.T03
