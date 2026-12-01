import VeriTile.Dist

namespace VeriTile.Tests.HBOrder
open VeriTile.Dist

/-- Delete only the increasing-index guard from the public direct-edge definition. -/
private def withoutIndexOrder (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
      RoundEdge l h p i j ∨
      (∃ a t, x.event? = some (a,.initiate t) ∧ y = .delivered a t i) ∨
      (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c,m) ∧
        ReadsFrom h i j c ∧ SyncEdge l.reach p a b) ∨ CountingEdge l h p i j)

/-- A singleton program occurrence supplies both endpoints to the unguarded
program-order clause. Only the genuine HB relation excludes the self edge. -/
theorem singletonDistinguishes (l : Launch P) (p : Addr) (a : Agent) :
    let h : History := [.segment a ∅ ∅]
    ¬ HB l h p 0 0 ∧ withoutIndexOrder l h p 0 0 := by
  exact ⟨HB.irrefl, _, _, rfl, rfl, Or.inl ⟨a, rfl, rfl⟩⟩

/-- Three occurrences by one agent give two real program-order edges. -/
theorem programOrderChain (l : Launch P) (p : Addr) (a : Agent) :
    let x := Occurrence.segment a ∅ ∅
    let h : History := [x, x, x]
    HB l h p 0 2 ∧ 0 < 2 ∧ 2 < h.length ∧ IsStrictOrder Nat (HB l h p) := by
  let x := Occurrence.segment a ∅ ∅
  let h : History := [x, x, x]
  have first : HB l h p 0 1 := .single ⟨x, x, rfl, rfl, by decide, Or.inl ⟨a, rfl, rfl⟩⟩
  have second : HB l h p 1 2 := .single ⟨x, x, rfl, rfl, by decide, Or.inl ⟨a, rfl, rfl⟩⟩
  exact ⟨first.trans second, (first.trans second).lt, second.lt_length, inferInstance⟩

#print axioms HB.lt
#print axioms HB.irrefl
#print axioms HB.trans
#print axioms HB.lt_length
#print axioms SyncEdge.hb_of_readsFrom
#print axioms CountingEdge.hb
#print axioms programOrderChain
#print axioms singletonDistinguishes

end VeriTile.Tests.HBOrder
