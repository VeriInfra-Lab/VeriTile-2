import VeriTile.Staging.Dist.SpecLibSpec
import VeriTile.Meta.StatementAudit

/-! Each source sends its token to both ranks. Both weighted results return
to their source and the concrete two-leaf reduction adds them. -/
namespace VeriTile.Tests.FrozenMoE
open VeriTile.Dist
noncomputable section

private def route : MoERouting 2 1 :=
  ⟨fun _ _ => Finset.univ, fun _ _ d => if d = 0 then 2 else 3⟩
private def rows : MoERows 2 1 := fun _ p =>
  if h : p < 2 then some (⟨p,h⟩,0) else none
private theorem rowAt (d s : Fin 2) (p : Nat) (t : Fin 1) :
    rows d p = some (s,t) ↔ p = s.val := by
  rw [show t = 0 from Subsingleton.elim _ _]
  by_cases h : p < 2
  · simp [rows, h, Fin.ext_iff]
  · have ne : p ≠ s.val := by intro e; exact h (e ▸ s.isLt)
    simp [rows, h, ne]

private def tokens : RankTensor 2 (Fin 1 × Unit) := fun s _ => if s.val = 0 then 3 else 4
private def recv : RankTensor 2 (Nat × Unit) := fun _ i => if i.1 = 0 then 3 else 4
private def results : RankTensor 2 (Nat × Unit) := fun d i => route.weight 0 0 d * recv d i
private def back (s : Fin 2) : RankTensor 2 (Fin 1 × Unit) := fun d i =>
  route.weight s i.1 d * tokens s i
private def order (_ : Fin 2) (_ : Fin 1) : ReduceOrder (Fin 2) :=
  .add (.input 0) (.input 1)

private theorem dispatch : MoEDispatch route rows tokens recv := by
  refine ⟨⟨?_,?_⟩,?_⟩
  · intro s t d _
    exact ⟨s.val,(rowAt d s _ t).mpr rfl,fun p hp => (rowAt d s p t).mp hp⟩
  · intro d p s t _; simp [route]
  · intro d p s t hp j
    rw [(rowAt d s p t).mp hp]
    rfl

theorem twoDestinations : moeCombine order back 0 (0,()) = 15 ∧
    moeCombine order back 1 (0,()) = 20 := by
  have eqn := moeCombine_of_moeDispatch route rows order tokens recv results back dispatch
    (by intros; rfl) (by
      intro d p s t hp j
      rw [(rowAt d s p t).mp hp]
      rfl) (by intro s t d _; simp [route])
  rw [eqn]; norm_num [order, ReduceOrder.eval, route, tokens]

#axiomsClean twoDestinations
end
end VeriTile.Tests.FrozenMoE
