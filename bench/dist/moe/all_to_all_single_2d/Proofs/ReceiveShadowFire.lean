import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveAllowed

/-! #1472. Network instructions in a receiver prefix also fire in the
projected grid. A new put receives the projected history's ticket. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open private bumpMem from VeriTile.Dist.Exec
open private Grid.singleton from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission

private theorem bump {m n : DistState} (same : Same m n) (w : CellWrites) (b : Bump)
    (v : Nat) : Same (bumpMem w m b v) (bumpMem w n b v) := by
  unfold bumpMem
  split
  · exact same.put _ _ _
  · exact same

private theorem event {x : Emission} {m pending v}
    (rel : Rel p.W f g) (ok : Allowed x.event)
    (ev : Fire (plug p rows cols (Grid.launch p sms w)) f.toMachine x m pending v) :
    ∃ n os, Fire (Grid.launch p sms w) g.toMachine x n os v ∧
      Same m n ∧ pending.map packet = os.map packet := by
  let l := Grid.launch p sms w
  have counts := rel.count l.initialCount
  cases ev with
  | load | store | update | fence => contradiction
  | wait a c cmp n mode old read enabled =>
    have val := (counts c ok).symm.trans read
    exact ⟨_,_,.wait a c cmp n mode old val enabled,rel.same,rel.pending⟩
  | bump a b old read =>
    have val := fun add => (counts b.counter ok).symm.trans (read add)
    exact ⟨_,_,.bump a b old val,bump rel.same _ _ _,rel.pending⟩
  | discardAdd a q n mode old read =>
    have val := (counts (.word q) ok).symm.trans read
    exact ⟨_,_,.discardAdd a q n mode old val,rel.same.put _ _ _,rel.pending⟩
  | initiate a t size =>
    change t.nbi = true at ok
    refine ⟨_,_,.initiate a t size,rel.same,?_⟩
    simp only [List.map_cons,ok,if_true,rel.pending]
    rfl

theorem fire {a h t k final vs} (reach : Run (Grid.launch p sms w)
    ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (ctrl : control p.W a = true)
    (pc : f.pc a = some (.waiting h t k)) (own : ∀ x ∈ h :: t, x.actor.within a)
    (evs : FireGroup (plug p rows cols (Grid.launch p sms w)) a f.toMachine (h :: t) final vs) :
    ∃ z, step (Grid.launch p sms w) g (.agent a) z ∧
      Rel p.W { final with pc := Function.update f.pc a (some (.ready (k vs))) } z := by
  have waiting := (rel.pc _ ctrl).symm.trans pc
  obtain ⟨i,m,emit⟩ := emitted reach waiting
  obtain ⟨_,rfl⟩ := Grid.singleton emit
  have ok := allowed reach ctrl waiting
  cases evs with
  | cons access free ord action rest =>
    cases rest
    obtain ⟨n,os,action',same,pending⟩ := event rel ok action
    have available : ∀ u q mode, (u,q,mode) ∈ h.event.accesses → ¬ InFlight g.trace q := fun u q mode hit flight =>
      free u q mode hit ((Match.flight (x := f.toMachine) (y := g.toMachine) rel.log q).mpr flight)
    have grp := FireGroup.cons (l := Grid.launch p sms w) (program := a) access available (ordered reach rel h ord)
      action' (.nil _)
    refine ⟨_,step.fire waiting own grp,same,pending,rel.log.keep _,?_⟩
    intro b good
    by_cases eq : b = a
    · subst b
      simp only [Function.update_self]
    · simp only [Function.update_of_ne eq,rel.pc _ good]


#axiomsClean bump
/--
info: Trust assumptions used by bump:
  none
-/
#guard_msgs in
#print_trust_assumptions bump

#axiomsClean event
/--
info: Trust assumptions used by event:
  none
-/
#guard_msgs in
#print_trust_assumptions event

#axiomsClean fire
/--
info: Trust assumptions used by fire:
  none
-/
#guard_msgs in
#print_trust_assumptions fire

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
