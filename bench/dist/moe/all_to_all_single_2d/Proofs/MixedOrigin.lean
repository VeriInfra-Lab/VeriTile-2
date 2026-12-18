import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFault
import bench.dist.moe.all_to_all_single_2d.Proofs.StageDeliveryOrigin

/-! #1472. Delivery tickets refer to the combined history, including
all earlier staging steps. The projection identifies the physical
sender, while the outstanding queue supplies the original ticket. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Shadow (packet)
open private routed from bench.dist.moe.all_to_all_single_2d.Proofs.MixedDelivery
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private hist_getElem?_append_left from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall
open private StagedPrefix.PendingTickets StagedPrefix.DeliveredTickets
  StagedPrefix.delivered_append StagedPrefix.fire_ticket
  from bench.dist.moe.all_to_all_single_2d.Proofs.StageDeliveryOrigin

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

private theorem delivered_tickets (safe : ∀ d s, Shape p d s rows cols)
    (fresh : ∀ r : Fin p.W, Flag init r 0)
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f) :
    StagedPrefix.DeliveredTickets p.W f.history := by
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  have go {s u ys} (more : Run l s ys u) {xs} (pre : Run l (l.initial init) xs s)
      (pend : StagedPrefix.PendingTickets s.history s.pending)
      (prior : StagedPrefix.DeliveredTickets p.W s.history) : StagedPrefix.DeliveredTickets p.W u.history := by
    induction more generalizing xs with
    | nil => exact prior
    | cons mv _ ih =>
      have next := ih (append_step pre mv)
      cases mv with
      | segment =>
        exact next (fun o ho => hist_getElem?_append_left (pend o ho))
          (StagedPrefix.delivered_append prior (fun _ _ _ h => by cases h))
      | fire atPC _ events =>
        obtain ⟨_,_,emit⟩ := Shadow.emitted pre atPC
        obtain ⟨actor,rfl⟩ := Combined.single_emit emit
        cases events with
        | cons _ _ _ event rest =>
          cases rest
          exact next (by simpa only [actor] using StagedPrefix.fire_ticket pend event)
            (StagedPrefix.delivered_append prior (fun _ _ _ h => by cases h))
      | @deliver left right o _ _ split =>
        apply next
        · intro x hx
          apply hist_getElem?_append_left
          apply pend
          rw [split]
          simp only [List.mem_append,List.mem_cons] at hx ⊢
          exact hx.imp_right Or.inr
        · apply StagedPrefix.delivered_append prior
          intro a t i eq
          cases eq
          have inside : o ∈ left ++ o :: right := List.mem_append_right _ (List.mem_cons_self ..)
          rw [← split] at inside
          obtain ⟨_,g,reach,rel⟩ := project safe fresh pre
          have mem := List.mem_map_of_mem (f := packet) inside
          rw [rel.pending] at mem
          obtain ⟨x,hx,same⟩ := List.mem_map.mp mem
          obtain ⟨src,pid,_,who,_⟩ := routed safe reach x hx
          simp only [packet,Prod.mk.injEq] at same
          exact ⟨src,pid,same.1.symm.trans who,pend o inside⟩
  exact go run (.nil _) (by simp [StagedPrefix.PendingTickets,Launch.initial])
    (by simp [StagedPrefix.DeliveredTickets,Launch.initial])

/-- The exact initiation precedes this delivery even if other
transfers have identical descriptors or empty footprints. -/
theorem delivery_origin (safe : ∀ d s, Shape p d s rows cols)
    (fresh : ∀ r : Fin p.W, Flag init r 0)
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s pid : Fin p.W} {t : Transfer} {issue delivery : Nat}
    (seen : f.history[delivery]? = some (.delivered (sendAgentOf s pid) t issue)) :
    issue < delivery ∧ f.history[issue]? = some (.issued (sendAgentOf s pid)
      ⟨sendAgentOf s pid,.initiate t,.noValue⟩) := by
  obtain ⟨_,_,_,earlier,atIssue⟩ := delivered_tickets safe fresh run _ _ _ _ seen
  exact ⟨earlier,atIssue⟩

#axiomsClean delivered_tickets
/--
info: Trust assumptions used by delivered_tickets:
  none
-/
#guard_msgs in
#print_trust_assumptions delivered_tickets

#axiomsClean delivery_origin
/--
info: Trust assumptions used by delivery_origin:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_origin

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
