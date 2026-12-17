import bench.dist.moe.all_to_all_single_2d.Proofs.StageInvert

/-! D1 #1472. Every scheduler choice from a relocated reachable grid
state comes from a choice of the base grid. A delivery ticket in the
prefix cannot name a pending transfer. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall

open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
  {h : History} {f g : Config PC} {cs : Schedule}

theorem step_back {c} (pre : Markers h)
    (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f)
    (move : step (prepend p (Grid.launch p sms w)) (resume h f) c g) :
    ∃ d u, step (Grid.launch p sms w) f d u ∧ c = shiftChoice h.length d ∧ g = resume h u := by
  let base := Grid.launch p sms w
  cases move with
  | @segment a pc seg mem atPC code own access success =>
    obtain ⟨segEq,nextEq⟩ := same_program run (a := a) (pc := pc) atPC
    have back := step.segment (l := base) (s := f) (a := a) (pc := pc)
      (seg := seg) (mem := mem) atPC (code.trans segEq) own
      (fun q hit => ⟨(access q hit).1,mt (flight pre f.toMachine q).mpr (access q hit).2⟩) success
    refine ⟨_,_,back,rfl,?_⟩
    simp only [base,resume,extend,nextEq,List.map_append,List.map_singleton,shiftEvent,
      List.append_assoc]
  | @fire a x xs k final values atPC owned events =>
    obtain ⟨m,baseGroup,rfl⟩ := group_back (m := f.toMachine) pre events
    exact ⟨_,_,step.fire (s := f) atPC owned baseGroup,rfl,rfl⟩
  | @deliver left right o b old pending bound read ord disjoint access free =>
    change f.pending.map (shiftTicket h.length) = left ++ o :: right at pending
    obtain ⟨xs,ys,split,rfl,tail⟩ := List.map_eq_append_iff.mp pending
    obtain ⟨t,zs,rfl,rfl,rfl⟩ := List.map_eq_cons_iff.mp tail
    rw [← List.map_append] at ord free
    have back := step.deliver (l := base) (s := f)
      (pre := xs) (post := zs) (o := t) (b := b) (old := old)
      split bound (fun add => (counted pre f.toMachine base.initialCount b.counter).symm.trans (read add))
      (fun other ho => fence_back (m := f.toMachine) (h := h)
        (ord (shiftTicket h.length other) (List.mem_map_of_mem ho)))
      disjoint access (fun k q mode hit other ho =>
        free k q mode hit (shiftTicket h.length other) (List.mem_map_of_mem ho))
    refine ⟨_,_,back,rfl,?_⟩
    simp only [resume,extend,List.map_append,List.map_singleton,shiftEvent,List.append_assoc]
    rfl

theorem suffix_back {ys} (pre : Markers h)
    (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f)
    (suffix : Run (prepend p (Grid.launch p sms w)) (resume h f) ys g) :
    ∃ zs u, Run (Grid.launch p sms w) f zs u ∧
      ys = zs.map (shiftChoice h.length) ∧ g = resume h u := by
  induction ys generalizing cs f with
  | nil =>
    cases suffix
    exact ⟨_,_,.nil _,rfl,rfl⟩
  | cons c ys ih =>
    cases suffix with
    | cons move rest =>
      obtain ⟨d,v,one,rfl,rfl⟩ := step_back pre run move
      obtain ⟨zs,u,more,rfl,rfl⟩ := ih (chain run (.cons one (.nil _))) rest
      exact ⟨_,_,.cons one more,rfl,rfl⟩

theorem complete_back (done : Complete (resume h g)) : Complete g :=
  ⟨done.1,fun o ho => done.2 (shiftTicket h.length o) (List.mem_map_of_mem ho)⟩

#axiomsClean step_back
/--
info: Trust assumptions used by step_back:
  none
-/
#guard_msgs in
#print_trust_assumptions step_back

#axiomsClean suffix_back
/--
info: Trust assumptions used by suffix_back:
  none
-/
#guard_msgs in
#print_trust_assumptions suffix_back

#axiomsClean complete_back
/--
info: Trust assumptions used by complete_back:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_back

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
