import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAll

/-! #1472. A disabled combined agent whose cursor matches the receiver
launch can only be waiting in a well-formed blocked group. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open private Normal queued count_eq ordered from bench.dist.moe.all_to_all_single_2d.Proofs.MixedFire
open private lift_agent from bench.dist.moe.all_to_all_single_2d.Proofs.MixedLift

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem blocked {a : Agent} {h : Emission} (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g) (ok : Normal h.event)
    (stuck : BlockedGroup (plug p rows cols (Grid.launch p sms w)) a g.toMachine [h]) :
    BlockedGroup (launch p rows cols (Grid.launch p sms w)) a f.toMachine [h] := by
  obtain ⟨pre,x,post,mid,vs,split,fired,stop⟩ := stuck
  have noPrefix : pre = [] := by
    have len := congrArg List.length split
    simp only [List.length_cons,List.length_nil,List.length_append] at len
    exact List.length_eq_zero_iff.mp (by omega)
  subst pre
  cases fired
  cases split
  obtain ⟨access,free,guard⟩ := stop
  refine ⟨[],_,[],_,[],rfl,.nil _,access,?_,?_⟩
  · intro k q mode hit flight
    exact free k q mode hit ((Log.flight (x := f.toMachine) (y := g.toMachine) rel.log q).mp flight)
  · rcases guard with fence | ⟨c,cmp,n,mode,actual,data,ev,read,off⟩
    · left
      by_contra clear
      exact ordered safe reach rel _ clear fence
    · rw [ev] at ok
      exact .inr ⟨c,cmp,n,mode,actual,data,ev,
        (count_eq rel (Grid.launch p sms w).initialCount c ok).trans read,off⟩

/-- The agent's own cursor suffices to replay a receiver-launch step.
Other agents may still be performing the staging protocol. -/
theorem ordinary_ok {a : Agent} {cur : Cursor PC} (pos : 0 < sms)
    (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (fresh : FreshMidMarkers p.W (Staging.ready p init))
    (rel : Rel p (Grid.launch p sms w) f g)
    (eq : f.pc a = g.pc a) (pc : f.pc a = some cur)
    (disabled : ¬ ∃ z, step (launch p rows cols (Grid.launch p sms w)) f (.agent a) z) :
    match cur with
    | .ready _ => False
    | .waiting h t _ => (∀ x ∈ h :: t, x.actor.within a) ∧
        BlockedGroup (launch p rows cols (Grid.launch p sms w)) a f.toMachine (h :: t) := by
  have atPC := eq.symm.trans pc
  have stopped : ¬ ∃ z, step (plug p rows cols (Grid.launch p sms w)) g (.agent a) z := by
    rintro ⟨z,st⟩
    have same : Marked f.mem g.mem := by
      intro q region
      exact rel.same q (by rw [region]; decide) (by rw [region]; decide)
    have syn : Sync p.W { f with pc := g.pc } g := ⟨same,rel.pending,rel.log,rfl⟩
    obtain ⟨u,mv,_⟩ := lift_agent safe reach syn st
    apply disabled
    cases mv with
    | segment ready code own access ok =>
      exact ⟨_,.segment (eq.trans ready) code own access ok⟩
    | fire wait own events =>
      exact ⟨_,.fire (eq.trans wait) own events⟩
  have good := Shadow.no_fault pos safe fresh reach
  cases cur with
  | ready i => exact good (.inl ⟨a,_,atPC,stopped,trivial⟩)
  | waiting h t k =>
    obtain ⟨_,_,rfl,ok⟩ := queued safe reach atPC
    have valid : (∀ x ∈ [h], x.actor.within a) ∧
        BlockedGroup (plug p rows cols (Grid.launch p sms w)) a g.toMachine [h] := by
      by_contra bad
      exact good (.inl ⟨a,_,atPC,stopped,bad⟩)
    exact ⟨valid.1,blocked safe reach rel ok valid.2⟩

#axiomsClean blocked
/--
info: Trust assumptions used by blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions blocked

#axiomsClean ordinary_ok
/--
info: Trust assumptions used by ordinary_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions ordinary_ok

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
