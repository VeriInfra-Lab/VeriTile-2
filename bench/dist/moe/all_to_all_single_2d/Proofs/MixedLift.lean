import bench.dist.moe.all_to_all_single_2d.Proofs.MixedLiftDelivery
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedLiftWorker
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedLiftFire

/-! #1472. Replay a finite continuation of the pre-staged launch
after the sender and receiver cursors have synchronized. Agent choices
are preserved. A delivery may have a different initiation index. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open private idle_or_copy from bench.dist.moe.all_to_all_single_2d.Proofs.MixedOrdinary
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem lift_agent {a : Agent} {z : Config PC}
    (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (syn : Sync p.W f g)
    (st : step (plug p rows cols (Grid.launch p sms w)) g (.agent a) z) :
    ∃ u, step (launch p rows cols (Grid.launch p sms w)) f (.agent a) u ∧ Sync p.W u z := by
  cases st with
  | fire pc own group => exact lift_fire safe reach syn pc own group
  | @segment _ pc seg mem atPC code own access ok =>
    have other := (congrFun syn.pc a).trans atPC
    rcases idle_or_copy reach atPC f.mem with ⟨id,next⟩ | ⟨d,s,rfl,rfl⟩
    · obtain ⟨segEq,nextEq⟩ := Combined.same_program safe reach atPC
      rw [id] at code
      subst seg
      have data : g.mem = mem := Option.some.inj ok
      subst mem
      refine ⟨_,step.segment (seg := idleSeg a) (mem := f.mem) other
        (segEq.trans id).symm rfl (fun _ h => by simp [idleSeg] at h) rfl,
        syn.same,syn.pending,syn.log.keep _,?_⟩
      simp only [syn.pc,nextEq,next]
    · exact lift_worker safe syn atPC (.segment atPC code own access ok)

/-- Every finite extension from the synchronized receiver state admits
a corresponding combined run ending at synchronized cursors, packets
and middle markers. -/
theorem lift_run {ys : Schedule} {z : Config PC}
    (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (syn : Sync p.W f g) (path : Run (plug p rows cols (Grid.launch p sms w)) g ys z) :
    ∃ xs u, Run (launch p rows cols (Grid.launch p sms w)) f xs u ∧ Sync p.W u z := by
  induction path generalizing cs f with
  | nil => exact ⟨[],f,.nil _,syn⟩
  | @cons x v y c xs mv tail ih =>
    have after := chain reach (.cons mv (.nil _))
    cases c with
    | agent a =>
      obtain ⟨u,st,next⟩ := lift_agent safe reach syn mv
      obtain ⟨ts,z,rest,last⟩ := ih after next
      exact ⟨_,z,.cons st rest,last⟩
    | delivery j =>
      obtain ⟨i,u,st,next⟩ := lift_delivery safe reach syn mv
      obtain ⟨ts,z,rest,last⟩ := ih after next
      exact ⟨_,z,.cons st rest,last⟩

#axiomsClean lift_agent
/--
info: Trust assumptions used by lift_agent:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_agent

#axiomsClean lift_run
/--
info: Trust assumptions used by lift_run:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_run

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
