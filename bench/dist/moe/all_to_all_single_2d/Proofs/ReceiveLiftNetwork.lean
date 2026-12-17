import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowPost

/-! D1 #1472. Lift a sender or proxy choice from the projected grid to
the receiver launch. Each launch uses its own history length for a put. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open private original idle from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection
open private bump from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowFire

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

/-- Pending arrivals check the owner and completion of each packet.
The blocking-put case cannot arise on a D1 grid route. -/
private theorem lift_ordered
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (x : Emission) (ok : ¬ PendingFence g.toMachine x) :
    ¬ PendingFence f.toMachine x := by
  have member (o : Outstanding) (ho : o ∈ f.pending) :
      ∃ a ∈ g.pending, a.owner = o.owner ∧ a.transfer = o.transfer := by
    have hit := List.mem_map_of_mem (f := packet) ho
    rw [rel.pending] at hit
    obtain ⟨a,ha,eq⟩ := List.mem_map.mp hit
    simp only [packet,Prod.mk.injEq] at eq
    exact ⟨a,ha,eq.1,eq.2.1⟩
  rintro (⟨o,ho,_,_,_,_,_,blocking,_⟩ | ⟨arrive,o,ho,own,bound⟩)
  · obtain ⟨a,ha,_,tr⟩ := member o ho
    obtain ⟨s,i,d,_,_,route⟩ := Grid.pending_route reach a ha
    rw [← tr,route] at blocking
    contradiction
  · obtain ⟨a,ha,owner,tr⟩ := member o ho
    exact ok (.inr ⟨arrive,a,ha,owner.trans own,tr.symm ▸ bound⟩)

private theorem lift_event {x : Emission} {m pending v}
    (rel : Rel p.W f g) (ok : Allowed x.event)
    (ev : Fire (Grid.launch p sms w) g.toMachine x m pending v) :
    ∃ n os, Fire (plug p rows cols (Grid.launch p sms w)) f.toMachine x n os v ∧
      Same n m ∧ os.map packet = pending.map packet := by
  have counts := rel.count (Grid.launch p sms w).initialCount
  cases ev with
  | load | store | update | fence => contradiction
  | wait a c cmp n mode old read enabled =>
    have val := (counts c ok).trans read
    exact ⟨_,_,.wait a c cmp n mode old val enabled,rel.same,rel.pending⟩
  | bump a b old read =>
    have val := fun add => (counts b.counter ok).trans (read add)
    exact ⟨_,_,.bump a b old val,bump rel.same _ _ _,rel.pending⟩
  | discardAdd a q n mode old read =>
    have val := (counts (.word q) ok).trans read
    exact ⟨_,_,.discardAdd a q n mode old val,rel.same.put _ _ _,rel.pending⟩
  | initiate a t size =>
    change t.nbi = true at ok
    refine ⟨_,_,.initiate a t size,rel.same,?_⟩
    simp only [List.map_cons,ok,if_true,rel.pending]
    rfl

/-- A projected sender or proxy can take its next segment or event
even when receiver steps have changed the output and history indices. -/
theorem lift_network {a : Agent} {z : Config PC}
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (ctrl : control p.W a = true)
    (st : step (Grid.launch p sms w) g (.agent a) z) :
    ∃ u, step (plug p rows cols (Grid.launch p sms w)) f (.agent a) u ∧ Rel p.W u z := by
  cases st with
  | @segment _ pc seg m atPC code own access success =>
    obtain ⟨id,next⟩ := idle (sms := sms) (w := w) ctrl pc f.mem g.mem
    have prog := (original (rows := rows) (cols := cols) (sms := sms) (w := w) ctrl).1
    rw [id] at code
    subst seg
    have eq : g.mem = m := Option.some.inj success
    subst m
    refine ⟨_,step.segment (seg := idleSeg a) (mem := f.mem)
      ((rel.pc _ ctrl).trans atPC) (by rw [prog,id]) rfl (fun _ h => by simp [idleSeg] at h) rfl,
      rel.same,rel.pending,rel.log.keep _,?_⟩
    intro b ok
    by_cases eq : b = a
    · subst b
      simp only [Function.update_self,prog,next]
    · simp only [Function.update_of_ne eq,rel.pc _ ok]
  | @fire _ h t k final vs pc own evs =>
    have waiting := (rel.pc _ ctrl).trans pc
    have ok := allowed reach ctrl pc
    obtain ⟨_,_,rfl,_⟩ := Grid.waiting_kind reach pc
    cases evs with
    | cons access free ord action rest =>
      cases rest
      obtain ⟨n,os,action',same,pending⟩ := lift_event (rows := rows) (cols := cols) rel ok action
      have available : ∀ u q mode, (u,q,mode) ∈ h.event.accesses → ¬ InFlight f.trace q :=
        fun u q mode hit flight =>
          free u q mode hit ((Match.flight (x := f.toMachine) (y := g.toMachine) rel.log q).mp flight)
      have grp := FireGroup.cons (l := plug p rows cols (Grid.launch p sms w)) (program := a)
        access available (lift_ordered reach rel h ord) action' (.nil _)
      refine ⟨_,step.fire waiting own grp,same,pending,rel.log.keep _,?_⟩
      intro b good
      by_cases eq : b = a
      · subst b
        simp only [Function.update_self]
      · simp only [Function.update_of_ne eq,rel.pc _ good]

#axiomsClean lift_ordered
/--
info: Trust assumptions used by lift_ordered:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_ordered

#axiomsClean lift_event
/--
info: Trust assumptions used by lift_event:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_event

#axiomsClean lift_network
/--
info: Trust assumptions used by lift_network:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_network

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
