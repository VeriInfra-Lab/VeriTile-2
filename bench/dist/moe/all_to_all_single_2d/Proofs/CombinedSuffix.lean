import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedLaunch
import bench.dist.moe.all_to_all_single_2d.Proofs.StageReplay

/-! D1 #1472. Replay a finite suffix after the staging cut, with one
compiled receiver per worker. The cut changes occurrence numbers but
keeps each reachable program's ready instruction and continuation. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {init : DistState}
  {h : History} {f g : Config PC} {cs : Schedule}

open private original from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection

/-- Workers retain their own programs. At a reachable control PC, the
grid projection excludes the staging-only instructions. -/
theorem same_program (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {a : Agent} {pc : PC} (atPC : f.pc a = some (.ready pc)) :
    ((launch p rows cols (Grid.launch p sms w)).program a).segment pc =
      ((plug p rows cols (Grid.launch p sms w)).program a).segment pc ∧
    ∀ σ, ((launch p rows cols (Grid.launch p sms w)).program a).next pc σ =
      ((plug p rows cols (Grid.launch p sms w)).program a).next pc σ := by
  rcases Shadow.active run atPC with ctrl | ⟨d,s,rfl⟩
  · obtain ⟨_,g,reach,rel⟩ := Shadow.project safe run
    obtain ⟨seg,next⟩ := StagedPrefix.same_program reach ((rel.pc _ ctrl).symm.trans atPC)
    rw [(original ctrl).1]
    cases eq : roleOf p.W a with
    | none => simp [Shadow.control,eq] at ctrl
    | some role =>
      have absent := decode_none eq
      cases role <;> simp [Shadow.control,eq] at ctrl <;>
        simp only [launch,absent,eq,seg,next,implies_true,and_self]
  · simp [launch,decode_worker,program_worker]

/-- A firing group consults the launch's cells, counters and visibility.
Replacing just the entry points and programs preserves all its checks. -/
theorem reprogram_group {l : Launch PC} (entry : Agent → Option PC)
    (code : Agent → AgentProgram PC) {a m xs u vs} (events : FireGroup l a m xs u vs) :
    FireGroup {l with start := entry, program := code} a m xs u vs := by
  induction events with
  | nil => exact .nil _
  | cons access free order action _ ih =>
    refine .cons access free order ?_ ih
    cases action with
    | load => exact .load _ _ _
    | store => exact .store _ _ _ _
    | update => exact .update _ _ _ _
    | fence => exact .fence _ _
    | wait a c cmp n mode old read ok => exact .wait a c cmp n mode old read ok
    | bump a b old read => exact .bump a b old read
    | discardAdd a q n mode old read => exact .discardAdd a q n mode old read
    | initiate a t sizes => exact .initiate a t sizes

theorem step_shift {c} (safe : ∀ d s, Shape p d s rows cols) (pre : Markers h)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (move : step (plug p rows cols (Grid.launch p sms w)) f c g) :
    step (launch p rows cols (Grid.launch p sms w))
      (resume h f) (shiftChoice h.length c) (resume h g) := by
  let base := plug p rows cols (Grid.launch p sms w)
  let staged := launch p rows cols (Grid.launch p sms w)
  cases move with
  | @segment a pc seg mem atPC code own access success =>
    obtain ⟨segEq,nextEq⟩ := Combined.same_program safe run atPC
    have lifted := step.segment (l := staged) (s := resume h f) (a := a) (pc := pc)
      (seg := seg) (mem := mem) atPC (code.trans segEq.symm) own
      (fun q hit => ⟨(access q hit).1,mt (flight pre f.toMachine q).mp (access q hit).2⟩) success
    simp only [staged,nextEq] at lifted
    simpa only [resume,extend,shiftChoice,List.map_append,List.map_singleton,shiftEvent,
      List.append_assoc] using lifted
  | @fire a x xs k final values atPC owned events =>
    exact step.fire atPC owned (reprogram_group (l := prepend p base) staged.start staged.program
      (group_shift (p := p) pre events))
  | @deliver left right o b old pending bound read ord disjoint access free =>
    have lifted := step.deliver (l := staged) (s := resume h f)
      (pre := left.map (shiftTicket h.length)) (post := right.map (shiftTicket h.length))
      (o := shiftTicket h.length o) (b := b) (old := old)
      (by simp only [resume,extend,pending,List.map_append,List.map_cons])
      bound (fun add => (StagedPrefix.counted pre f.toMachine base.initialCount b.counter).trans (read add))
      (by
        rw [← List.map_append]
        intro other ho
        obtain ⟨u,hu,rfl⟩ := List.mem_map.mp ho
        exact no_fence (ord u hu))
      disjoint access (by
        rw [← List.map_append]
        intro k q mode hit other ho
        obtain ⟨u,hu,rfl⟩ := List.mem_map.mp ho
        exact free k q mode hit u hu)
    simpa only [resume,extend,shiftChoice,List.map_append,List.map_singleton,shiftEvent,
      List.append_assoc] using lifted

theorem suffix_shift {ys} (safe : ∀ d s, Shape p d s rows cols) (pre : Markers h)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (suffix : Run (plug p rows cols (Grid.launch p sms w)) f ys g) :
    Run (launch p rows cols (Grid.launch p sms w)) (resume h f)
      (ys.map (shiftChoice h.length)) (resume h g) := by
  induction suffix generalizing cs with
  | nil => exact .nil _
  | cons move _ ih =>
    exact .cons (Combined.step_shift safe pre run move) (ih (chain run (.cons move (.nil _))))

#axiomsClean same_program
/--
info: Trust assumptions used by same_program:
  none
-/
#guard_msgs in
#print_trust_assumptions same_program

#axiomsClean reprogram_group
/--
info: Trust assumptions used by reprogram_group:
  none
-/
#guard_msgs in
#print_trust_assumptions reprogram_group

#axiomsClean step_shift
/--
info: Trust assumptions used by step_shift:
  none
-/
#guard_msgs in
#print_trust_assumptions step_shift

#axiomsClean suffix_shift
/--
info: Trust assumptions used by suffix_shift:
  none
-/
#guard_msgs in
#print_trust_assumptions suffix_shift

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
