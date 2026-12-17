import bench.dist.moe.all_to_all_single_2d.Proofs.MixedSync
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFire

/-! #1472. After staging, lift an enabled receiver-launch event to
the combined program. Only middle marker words need to agree. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Shadow (packet)
open private Ordinary Normal queued from bench.dist.moe.all_to_all_single_2d.Proofs.MixedFire
open private bumpMem from VeriTile.Dist.Exec

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem lift_order (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs g)
    (syn : Sync p.W f g) (x : Emission) (ok : ¬ PendingFence g.toMachine x) :
    ¬ PendingFence f.toMachine x := by
  rintro (⟨o,ho,_,_,_,_,_,blocking,_⟩ | ⟨arrive,o,ho,own,bound⟩)
  · obtain ⟨_,z,base,shadow⟩ := Shadow.project safe reach
    have h := List.mem_map_of_mem (f := packet) ho
    rw [syn.pending,shadow.pending] at h
    obtain ⟨a,ha,eq⟩ := List.mem_map.mp h
    simp only [packet,Prod.mk.injEq] at eq
    obtain ⟨s,i,d,_,_,route⟩ := Grid.pending_route base a ha
    rw [← eq.2.1,route] at blocking
    contradiction
  · have h := List.mem_map_of_mem (f := packet) ho
    rw [syn.pending] at h
    obtain ⟨a,ha,eq⟩ := List.mem_map.mp h
    simp only [packet,Prod.mk.injEq] at eq
    exact ok (.inr ⟨arrive,a,ha,eq.1.trans own,eq.2.1.symm ▸ bound⟩)

private theorem lift_event {x : Emission} {m pending v}
    (syn : Sync p.W f g) (ok : Normal x.event) (data : x.data = .noValue)
    (ev : Fire (plug p rows cols (Grid.launch p sms w)) g.toMachine x m pending v) :
    ∃ n os, Fire (launch p rows cols (Grid.launch p sms w)) f.toMachine x n os v ∧
      Marked n m ∧ os.map packet = pending.map packet := by
  let initial := (Grid.launch p sms w).initialCount
  have counts (c : Counter) (good : Ordinary c) :
      f.count? initial c = g.count? initial c := by
    have eq := syn.log.counter (x := f.toMachine) (y := g.toMachine) initial c
      (fun q word => by rw [good q word]; decide)
    cases c with
    | word q => simp only [Machine.count?,syn.same q (good q rfl)]
    | _ => simp only [Machine.count?,eq]
  cases ev with
  | load | store | update | fence | discardAdd => contradiction
  | wait a c cmp n mode old read enabled =>
    exact ⟨_,_,.wait a c cmp n mode old ((counts c ok).trans read) enabled,syn.same,syn.pending⟩
  | bump a b old read =>
    have val := fun add => (counts b.counter ok).trans (read add)
    refine ⟨_,_,.bump a b old val,?_,syn.pending⟩
    unfold bumpMem
    split
    · exact syn.same.put _ _ _
    · exact syn.same
  | initiate a t size =>
    change t.nbi = true at ok
    refine ⟨_,_,.initiate a t size,syn.same,?_⟩
    simp only [List.map_cons,ok,if_true,syn.pending]
    rfl

/-- The synchronized launch fires the same group and remains
synchronized at the receiver launch's next cursor. -/
theorem lift_fire {a h t k final vs} (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (syn : Sync p.W f g) (pc : g.pc a = some (.waiting h t k))
    (own : ∀ x ∈ h :: t, x.actor.within a)
    (evs : FireGroup (plug p rows cols (Grid.launch p sms w)) a g.toMachine (h :: t) final vs) :
    ∃ u, step (launch p rows cols (Grid.launch p sms w)) f (.agent a) u ∧
      Sync p.W u {final with pc := Function.update g.pc a (some (.ready (k vs)))} := by
  have waiting := (congrFun syn.pc a).trans pc
  obtain ⟨_,data,rfl,ok⟩ := queued safe reach pc
  cases evs with
  | cons access free ord action rest =>
    cases rest
    obtain ⟨n,os,action',same,pending⟩ := lift_event syn ok data action
    have available : ∀ u q mode, (u,q,mode) ∈ h.event.accesses → ¬ InFlight f.trace q :=
      fun u q mode hit flight =>
        free u q mode hit ((Log.flight (x := f.toMachine) (y := g.toMachine) syn.log q).mp flight)
    have grp := FireGroup.cons (l := launch p rows cols (Grid.launch p sms w)) (program := a)
      access available (lift_order safe reach syn h ord) action' (.nil _)
    exact ⟨_,step.fire waiting own grp,same,pending,syn.log.keep _,by simp only [syn.pc]⟩

#axiomsClean lift_order
/--
info: Trust assumptions used by lift_order:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_order

#axiomsClean lift_event
/--
info: Trust assumptions used by lift_event:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_event

#axiomsClean lift_fire
/--
info: Trust assumptions used by lift_fire:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_fire

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
