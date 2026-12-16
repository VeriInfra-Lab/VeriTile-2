import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWhole

/-! D1 (#1472). The compact copy destinations are disjoint across
sources, including when some intervening sources have zero rows. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open Layout

theorem compact_inj {p : Params} {d s t : Fin p.W} {i j k l : Nat}
    (hi : i < p.count s d) (hj : j < p.H) (hk : k < p.count t d) (hl : l < p.H)
    (eq : cell p.H (p.recvOffset d s) i j = cell p.H (p.recvOffset d t) k l) :
    s = t ∧ i = k ∧ j = l := by
  unfold cell at eq
  have row : p.recvOffset d s + i = p.recvOffset d t + k := by
    by_contra ne
    rcases lt_or_gt_of_ne ne with lt | gt
    · have bound := Nat.mul_le_mul_right p.H lt
      rw [Nat.succ_mul] at bound
      omega
    · have bound := Nat.mul_le_mul_right p.H gt
      rw [Nat.succ_mul] at bound
      omega
  have left := (p.findRecvSource_eq_some_iff d _ s i).mpr ⟨hi,rfl⟩
  have right := (p.findRecvSource_eq_some_iff d _ t k).mpr ⟨hk,row⟩
  obtain ⟨source,index⟩ := Prod.mk.inj (Option.some.inj (left.symm.trans right))
  rw [row] at eq
  exact ⟨source,index,Nat.add_left_cancel eq⟩

theorem compact_outside {p : Params} {d s : Fin p.W} {i j o : Nat}
    (hi : i < p.count s d) (hj : j < p.H) (end_le : p.totalRecv d * p.H ≤ o) :
    o ≠ cell p.H (p.recvOffset d s) i j := by
  have row : p.recvOffset d s + i + 1 ≤ p.totalRecv d :=
    (Nat.add_lt_add_left hi _).trans_le (p.recvOffset_add_le_totalRecv d s)
  have bound := Nat.mul_le_mul_right p.H row
  rw [Nat.succ_mul] at bound
  unfold cell
  omega

#axiomsClean compact_inj
/--
info: Trust assumptions used by compact_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions compact_inj

#axiomsClean compact_outside
/--
info: Trust assumptions used by compact_outside:
  none
-/
#guard_msgs in
#print_trust_assumptions compact_outside

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
