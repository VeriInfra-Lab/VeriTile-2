import bench.dist.moe.all_to_all_single_2d.Proofs.ReceivePositions
import bench.dist.moe.all_to_all_single_2d.Proofs.GridMidCausal
import bench.dist.moe.all_to_all_single_2d.Proofs.GridConflict

/-! #1472. Recover the delivery, counted wait and rendezvous in order
in the concrete history. Transfer uniqueness uses order, not ticket equality. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open HostBarrier (sendAgent)
open Grid (targets transfer)
variable {W : Nat} {h k : History}

private theorem delivery_pos (e : Index W h k) {i u : Nat} {a : Agent} {t : Transfer}
    (hit : h[i]? = some (.delivered a t u)) :
    ∃ j v, k[j]? = some (.delivered a t v) ∧ e.pos j = i := by
  obtain ⟨j,x,hj,eq,pair⟩ := e.back _ _ hit (by intro h; cases h)
  cases pair <;> exact ⟨j,_,hj,eq⟩

private theorem issued_pos (e : Index W h k) {i : Nat} {a : Agent} {x : Emission}
    (hit : k[i]? = some (.issued a x)) : h[e.pos i]? = some (.issued a x) := by
  obtain ⟨_,seen,pair⟩ := e.forward _ _ hit
  cases pair
  exact seen

theorem no_second_write (cap : p.FitsCapacity)
    (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s d i j : Fin p.W} {x y u v : Nat} (lt : x < y)
    (first : f.history[x]? = some (.delivered (sendAgent s i) (transfer p s i d) u))
    (next : f.history[y]? = some (.delivered (sendAgent s j) (transfer p s j d) v))
    (ti : d ∈ targets p.W sms i) (tj : d ∈ targets p.W sms j)
    (k : Nat) (hk : k < p.count s d * p.H) : False := by
  obtain ⟨_,g,reach,rel⟩ := project safe run
  obtain ⟨e⟩ := rel.log.index
  obtain ⟨a,_,ha,rfl⟩ := delivery_pos e first
  obtain ⟨b,_,hb,rfl⟩ := delivery_pos e next
  have ab : a < b := by
    rcases lt_trichotomy a b with h | rfl | h
    · exact h
    · exact False.elim (Nat.lt_irrefl _ lt)
    · exact False.elim (Nat.lt_asymm lt (e.strict b a h (List.getElem?_eq_some_iff.mp ha).1))
  exact Grid.no_second_write cap reach ab ha hb ti tj k hk

theorem delivery_before (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s d pid : Fin p.W} (active : pid.val < sms) {i start r : Nat}
    (delivery : f.history[i]? = some (.delivered (sendAgent s pid) (transfer p s pid d) start))
    (release : f.history[r]? = some (.issued (midProxyOf d)
      ⟨midProxyOf d,(midBook d).release,.noValue⟩)) :
    ∃ iw irv : Nat, i < iw ∧ iw < irv ∧ irv < r ∧
      f.history[iw]? = some (.issued (midProxyOf d) ⟨midProxyOf d,
        .wait (.delivered (sendAgent s pid)) .ge (targets p.W sms pid).length
          (.shmem .acquire), .noValue⟩) ∧
      f.history[irv]? = some (.issued (midProxyOf d)
        ⟨midProxyOf d, .wait midCounter .ge p.W (.shmem .acquire), .noValue⟩) := by
  obtain ⟨_,g,reach,rel⟩ := project safe run
  obtain ⟨e⟩ := rel.log.index
  obtain ⟨j,_,hit,rfl⟩ := delivery_pos e delivery
  obtain ⟨l,x,seen,rfl,pair⟩ := e.back _ _ release (by
    intro h
    generalize eq : Occurrence.issued _ _ = y at h
    cases h <;> simp [CurrentStreamOrder.Bookkeeping.acquire,CurrentStreamOrder.Bookkeeping.release] at eq)
  cases pair
  obtain ⟨iw,irv,h1,h2,wait,rv⟩ := Grid.mid_causal reach s d pid active l seen
  have h0 := Grid.delivery_lt reach hit wait
  exact ⟨e.pos iw,e.pos irv,e.strict _ _ h0 (List.getElem?_eq_some_iff.mp wait).1,
    e.strict _ _ h1 (List.getElem?_eq_some_iff.mp rv).1,
    e.strict _ _ h2 (List.getElem?_eq_some_iff.mp seen).1,issued_pos e wait,issued_pos e rv⟩


#axiomsClean delivery_pos
/--
info: Trust assumptions used by delivery_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_pos

#axiomsClean issued_pos
/--
info: Trust assumptions used by issued_pos:
  none
-/
#guard_msgs in
#print_trust_assumptions issued_pos

#axiomsClean no_second_write
/--
info: Trust assumptions used by no_second_write:
  none
-/
#guard_msgs in
#print_trust_assumptions no_second_write

#axiomsClean delivery_before
/--
info: Trust assumptions used by delivery_before:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_before

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
