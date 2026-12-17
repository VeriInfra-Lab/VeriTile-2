import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowPost

/-! D1 #1472. Transfer and in-flight checks for distributed receivers.
The underlying grid determines the packet routes and the completion of
all physical senders at a mid-barrier release. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

/-- Projected packets use the same owner, route and completion. Their
global cell accesses do not depend on which receivers are still live. -/
theorem pending_ok
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (o : Outstanding) (ho : o ∈ f.pending) :
    ¬ PendingFault (plug p rows cols (Grid.launch p sms w)) f o := by
  have mem := List.mem_map_of_mem (f := packet) ho
  rw [rel.pending] at mem
  obtain ⟨x,hx,eq⟩ := List.mem_map.mp mem
  obtain ⟨s,i,d,own,_,route⟩ := Grid.pending_route reach x hx
  simp only [packet,Prod.mk.injEq] at eq
  unfold PendingFault
  rw [← eq.1, ← eq.2.1, own, route]
  rintro (denied | ⟨k,q,m,hit,dead⟩ | ⟨b,bound,_,absent⟩ | ⟨b,q,bound,word,_⟩)
  · exact denied (fun _ _ _ hit => (Grid.transfer_access hit).1)
  · apply dead
    rcases (Grid.transfer_access hit).2 with dst | src
    · obtain ⟨_,_,rfl⟩ := List.mem_map.mp dst
      trivial
    · obtain ⟨_,_,rfl⟩ := List.mem_map.mp src
      trivial
  · cases Option.some.inj bound
    contradiction
  · cases Option.some.inj bound
    contradiction

/-- Packet destinations cannot cover any rank's mid marker. -/
theorem clear_marker
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (r : Fin p.W) : ¬ InFlight f.trace (midMarker r) := by
  rw [Match.flight (x := f.toMachine) (y := g.toMachine) rel.log]
  exact Grid.marker_clear reach r

/-- The observed release in the projected history covers all senders.
After this point there is no in-flight cell in the receiver trace. -/
theorem clear_slot
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (d : Fin p.W)
    (hit : (midBook d).release ∈ agentEvents (midProxyOf d) g.history)
    (pos : 0 < sms) (q : Addr) : ¬ InFlight f.trace q := by
  rw [Match.flight (x := f.toMachine) (y := g.toMachine) rel.log]
  exact Grid.clear_of_empty reach (Grid.release_drained pos reach d hit) q

#axiomsClean pending_ok
/--
info: Trust assumptions used by pending_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_ok

#axiomsClean clear_marker
/--
info: Trust assumptions used by clear_marker:
  none
-/
#guard_msgs in
#print_trust_assumptions clear_marker

#axiomsClean clear_slot
/--
info: Trust assumptions used by clear_slot:
  none
-/
#guard_msgs in
#print_trust_assumptions clear_slot

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
