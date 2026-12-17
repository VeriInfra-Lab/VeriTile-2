import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFrame

/-! #1472. At launch, every enabled sender still faces its local
acquire in the concrete execution. The projection uses the original grid entry. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem initial (fresh : ∀ r : Fin p.W, Flag init r 0) :
    Rel p (Grid.launch p sms w) ((Combined.launch p rows cols (Grid.launch p sms w)).initial init)
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) := by
  refine ⟨?_,?_,rfl,?_,.nil,?_⟩
  · intro q ns _
    exact (Staging.frame p (List.finRange p.W) init q (by
      rintro r _ ⟨_,_,rfl⟩
      exact ns rfl)).symm
  · exact fun r off bound => (Staging.staged p _ init r (List.mem_finRange r) bound).symm
  · simp [Launch.initial]
  intro a
  by_cases copy : ∃ r : Fin p.W, a = copyAgentOf r
  · obtain ⟨r,rfl⟩ := copy
    refine .inr (.inr ⟨r,rfl,?_,.inl ⟨?_,fresh r⟩⟩)
    · simp [Launch.initial,plug,decode_none (roleOf_copy r),roleOf_copy]
    · simp [Launch.initial,copy_start]
  have nc : ∀ r : Fin p.W, a ≠ copyAgentOf r := fun r eq => copy ⟨r,eq⟩
  by_cases sender : ∃ s i : Fin p.W, a = sendAgentOf s i
  · obtain ⟨s,i,rfl⟩ := sender
    cases e : (Grid.launch p sms w).start (sendAgentOf s i) with
    | none =>
      refine .inl ⟨nc,?_,?_⟩ <;>
        simp [Launch.initial,Combined.launch,prepend,plug,decode_none (roleOf_send s i),roleOf_send,e]
    | some q =>
      refine .inr (.inl ⟨s,i,q,rfl,e,?_,.inl ?_⟩) <;>
        simp [Launch.initial,Combined.launch,prepend,plug,decode_none (roleOf_send s i),roleOf_send,e]
  refine .inl ⟨nc,?_,fun s i eq => (sender ⟨s,i,eq⟩).elim⟩
  simp only [Launch.initial,Combined.launch,plug,prepend]
  cases dec : decode p.W a with
  | some _ => rfl
  | none =>
    rcases roleOf_cases (W := p.W) a with ⟨s,i,e⟩ | ⟨r,rfl⟩ | ⟨r,e⟩ | ⟨r,rfl⟩ | hn
    · exact (sender ⟨s,i,e⟩).elim
    · simp [roleOf_mid]
    · exact (nc r e).elim
    · simp [roleOf_trail]
    · simp [hn]

theorem complete (rel : Rel p (Grid.launch p sms w) f g) (done : Complete f) :
    Complete g := by
  constructor
  · intro a
    rcases rel.pc a with ⟨_,eq,_⟩ | ⟨_,_,_,_,_,_,early⟩ | ⟨_,_,off,_⟩
    · exact eq.symm.trans (done.1 a)
    · rcases early with e | e <;> rw [done.1] at e <;> contradiction
    · exact off
  · intro o ho
    have mem := List.mem_map_of_mem (f := packet) ho
    rw [← rel.pending] at mem
    obtain ⟨x,hx,eq⟩ := List.mem_map.mp mem
    have tr : x.transfer = o.transfer := congrArg (fun t => t.2.1) eq
    rw [← tr]
    exact done.2 x hx


#axiomsClean initial
/--
info: Trust assumptions used by initial:
  none
-/
#guard_msgs in
#print_trust_assumptions initial

#axiomsClean complete
/--
info: Trust assumptions used by complete:
  none
-/
#guard_msgs in
#print_trust_assumptions complete

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
