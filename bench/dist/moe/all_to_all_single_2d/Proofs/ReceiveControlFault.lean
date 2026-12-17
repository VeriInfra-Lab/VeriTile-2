import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveLiftNetwork

/-! D1 #1472. In a network cursor a missing transition can only be a
well-formed block. Receiver steps may change the output and shift tickets. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem lift_blocked {a : Agent} {h : Emission}
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (ok : Allowed h.event)
    (blocked : BlockedGroup (Grid.launch p sms w) a g.toMachine [h]) :
    BlockedGroup (plug p rows cols (Grid.launch p sms w)) a f.toMachine [h] := by
  obtain ⟨pre,x,post,mid,vs,split,fired,stuck⟩ := blocked
  have noPrefix : pre = [] := by
    have len := congrArg List.length split
    simp only [List.length_cons,List.length_nil,List.length_append] at len
    exact List.length_eq_zero_iff.mp (by omega)
  subst pre
  cases fired
  cases split
  obtain ⟨access,free,guard⟩ := stuck
  refine ⟨[],_,[],_,[],rfl,.nil _,access,?_,?_⟩
  · intro k q mode hit flight
    exact free k q mode hit ((Match.flight (x := f.toMachine) (y := g.toMachine) rel.log q).mp flight)
  · rcases guard with fence | ⟨c,cmp,n,mode,actual,data,ev,read,off⟩
    · left
      by_contra clear
      exact ordered reach rel _ clear fence
    · rw [ev] at ok
      exact .inr ⟨c,cmp,n,mode,actual,data,ev,
        (rel.count (Grid.launch p sms w).initialCount c ok).trans read,off⟩

/-- A disabled sender or proxy has a valid blocked group. The receiver
state need only be related to the reachable grid state. -/
theorem control_ok {a : Agent} {cur : Cursor PC} (pos : 0 < sms)
    (reach : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs g)
    (rel : Rel p.W f g) (fresh : FreshMidMarkers p.W init)
    (ctrl : control p.W a = true) (pc : f.pc a = some cur)
    (disabled : ¬ ∃ z, step (plug p rows cols (Grid.launch p sms w)) f (.agent a) z) :
    match cur with
    | .ready _ => False
    | .waiting h t _ => (∀ x ∈ h :: t, x.actor.within a) ∧
        BlockedGroup (plug p rows cols (Grid.launch p sms w)) a f.toMachine (h :: t) := by
  have atPC := (rel.pc a ctrl).symm.trans pc
  have stopped : ¬ ∃ z, step (Grid.launch p sms w) g (.agent a) z := by
    rintro ⟨z,st⟩
    obtain ⟨u,mv,_⟩ := lift_network (rows := rows) (cols := cols) reach rel ctrl st
    exact disabled ⟨u,mv⟩
  have good := Grid.no_fault pos reach fresh
  cases cur with
  | ready i => exact good (.inl ⟨a,_,atPC,stopped,trivial⟩)
  | waiting h t k =>
    obtain ⟨_,_,rfl,_⟩ := Grid.waiting_kind reach atPC
    have grid : (∀ x ∈ [h], x.actor.within a) ∧
        BlockedGroup (Grid.launch p sms w) a g.toMachine [h] := by
      by_contra bad
      exact good (.inl ⟨a,_,atPC,stopped,bad⟩)
    exact ⟨grid.1,lift_blocked reach rel (allowed reach ctrl atPC) grid.2⟩

#axiomsClean lift_blocked
/--
info: Trust assumptions used by lift_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_blocked

#axiomsClean control_ok
/--
info: Trust assumptions used by control_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions control_ok

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
