import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAll

/-! D1 #1472. Every mixed-prefix packet has a physical sender,
global data addresses and a delivery counter in the projected grid. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist Layout SingleCall
open Shadow (packet)
open private routed from bench.dist.moe.all_to_all_single_2d.Proofs.MixedDelivery

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

/-- The projected packet can have another initiation ticket. Its
owner and transfer suffice for all four pending-fault checks. -/
theorem pending_ok (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g) (o : Outstanding) (ho : o ∈ f.pending) :
    ¬ PendingFault (Combined.launch p rows cols (Grid.launch p sms w)) f o := by
  have mem := List.mem_map_of_mem (f := packet) ho
  rw [rel.pending] at mem
  obtain ⟨x,hx,eq⟩ := List.mem_map.mp mem
  obtain ⟨s,i,d,actor,route,_⟩ := routed safe reach x hx
  simp only [packet,Prod.mk.injEq] at eq
  unfold PendingFault
  rw [← eq.1,← eq.2.1,actor,route]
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

#axiomsClean pending_ok
/--
info: Trust assumptions used by pending_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_ok

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
