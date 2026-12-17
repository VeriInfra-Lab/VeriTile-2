import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFault

/-! #1472. Embed the projected positions back into the combined
history. Only the four explicit staging actions can be erased. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open Shadow (Twin)
open private hist_getElem?_append_cases from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

structure Index (W : Nat) (h k : History) where
  pos : Nat → Nat
  bound : ∀ i, i < k.length → pos i < h.length
  strict : ∀ i j, i < j → j < k.length → pos i < pos j
  forward : ∀ i x, k[i]? = some x → ∃ y, h[pos i]? = some y ∧ Twin y x
  back : ∀ j y, h[j]? = some y → ¬ Extra W y →
    ∃ i x, k[i]? = some x ∧ pos i = j ∧ Twin y x

variable {W : Nat} {h k : History} {x y : Occurrence}

private theorem keep_pos (e : Index W h k) (pair : Twin y x) :
    Nonempty (Index W (h ++ [y]) (k ++ [x])) := by
  refine ⟨⟨fun i => if i < k.length then e.pos i else h.length,?_,?_,?_,?_⟩⟩
  · intro i _
    simp only [List.length_append,List.length_singleton]
    split
    · exact Nat.lt_succ_of_lt (e.bound _ ‹_›)
    · exact Nat.lt_succ_self _
  · intro i j lt hj
    simp only [List.length_append,List.length_singleton] at hj
    simp only [if_pos (show i < k.length by omega)]
    split
    · exact e.strict i j lt ‹_›
    · exact e.bound i (by omega)
  · intro i a seen
    rcases hist_getElem?_append_cases seen with ⟨lt,earlier⟩ | ⟨rfl,rfl⟩
    · obtain ⟨b,hb,eq⟩ := e.forward _ _ earlier
      exact ⟨b,by simp only [if_pos lt,List.getElem?_append_left (e.bound _ lt),hb],eq⟩
    · exact ⟨y,by simp,pair⟩
  · intro j b seen req
    rcases hist_getElem?_append_cases seen with ⟨_,earlier⟩ | ⟨rfl,rfl⟩
    · obtain ⟨i,a,ha,eq,t⟩ := e.back _ _ earlier req
      have lt := (List.getElem?_eq_some_iff.mp ha).1
      exact ⟨i,a,by rw [List.getElem?_append_left lt,ha],by simp only [if_pos lt,eq],t⟩
    · exact ⟨k.length,x,by simp,by simp,pair⟩

private theorem skip_pos (e : Index W h k) (extra : Extra W y) :
    Nonempty (Index W (h ++ [y]) k) := by
  refine ⟨⟨e.pos,?_,e.strict,?_,?_⟩⟩
  · intro i lt
    simpa using Nat.lt_succ_of_lt (e.bound _ lt)
  · intro i a seen
    obtain ⟨b,hb,eq⟩ := e.forward _ _ seen
    exact ⟨b,by rw [List.getElem?_append_left (e.bound _ (List.getElem?_eq_some_iff.mp seen).1),hb],eq⟩
  · intro j b seen req
    rcases hist_getElem?_append_cases seen with ⟨_,earlier⟩ | ⟨_,rfl⟩
    · exact e.back _ _ earlier req
    · exact False.elim (req extra)

theorem Log.index (m : Log W h k) : Nonempty (Index W h k) := by
  induction m with
  | nil => exact ⟨⟨id,by simp,by simp,by simp,by simp⟩⟩
  | keep _ x ih => exact keep_pos ih.some (.same x)
  | deliver _ a t i j ih => exact keep_pos ih.some (.ticket a t i j)
  | stage _ _ _ extra ih => exact skip_pos ih.some extra

theorem Index.reflect {i j : Nat} (e : Index W h k) (hi : i < k.length)
    (lt : e.pos i < e.pos j) : i < j := by
  rcases lt_trichotomy i j with il | rfl | gt
  · exact il
  · exact (Nat.lt_irrefl _ lt).elim
  · exact (Nat.lt_asymm lt (e.strict j i gt hi)).elim

theorem Index.issue {i : Nat} {a : Agent} {x : Emission} (e : Index W h k)
    (seen : k[i]? = some (.issued a x)) : h[e.pos i]? = some (.issued a x) := by
  obtain ⟨_,hit,twin⟩ := e.forward _ _ seen
  cases twin
  exact hit


#axiomsClean keep_pos
/--
info: Trust assumptions used by keep_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions keep_pos

#axiomsClean skip_pos
/--
info: Trust assumptions used by skip_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions skip_pos

#axiomsClean Log.index
/--
info: Trust assumptions used by Log.index:
  none
-/
#guard_msgs in
#print_trust_assumptions Log.index

#axiomsClean Index.reflect
/--
info: Trust assumptions used by Index.reflect:
  none
-/
#guard_msgs in
#print_trust_assumptions Index.reflect

#axiomsClean Index.issue
/--
info: Trust assumptions used by Index.issue:
  none
-/
#guard_msgs in
#print_trust_assumptions Index.issue

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
