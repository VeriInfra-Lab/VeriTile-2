import bench.dist.moe.all_to_all_single_2d.Proofs.StageFire
import bench.dist.moe.all_to_all_single_2d.Proofs.StageProgram

/-! D1 #1472. Transport every reachable grid suffix into the same history
as D1:177. Agent choices stay fixed. Delivery choices name the shifted
initiation occurrences. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {h : History} {p : Params} {l : Launch PC} {m : Machine}

open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
variable {sms : Nat} {w : CellWrites} {init : DistState} {f g : Config PC} {cs : Schedule}

theorem step_shift {c} (pre : Markers h)
    (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f)
    (move : step (Grid.launch p sms w) f c g) :
    step (prepend p (Grid.launch p sms w)) (resume h f) (shiftChoice h.length c) (resume h g) := by
  let base := Grid.launch p sms w
  let stagedLaunch := prepend p base
  cases move with
  | @segment a pc seg mem atPC code own access success =>
    obtain ⟨segEq,nextEq⟩ := same_program run atPC
    have lifted := step.segment (l := stagedLaunch) (s := resume h f) (a := a) (pc := pc)
      (seg := seg) (mem := mem) atPC (code.trans segEq.symm) own
      (fun q hit => ⟨(access q hit).1,mt (flight pre f.toMachine q).mp (access q hit).2⟩) success
    simp only [stagedLaunch,base,nextEq] at lifted
    simpa only [resume,extend,shiftChoice,List.map_append,List.map_singleton,shiftEvent,
      List.append_assoc] using lifted
  | @fire a x xs k final values atPC owned events =>
    exact step.fire atPC owned (group_shift pre events)
  | @deliver left right o b old pending bound read ord disjoint access free =>
    have lifted := step.deliver (l := stagedLaunch) (s := resume h f)
      (pre := left.map (shiftTicket h.length)) (post := right.map (shiftTicket h.length))
      (o := shiftTicket h.length o) (b := b) (old := old)
      (by simp only [resume,extend,pending,List.map_append,List.map_cons])
      bound (fun add => (counted pre f.toMachine base.initialCount b.counter).trans (read add))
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

theorem suffix_shift {ys} (pre : Markers h)
    (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial init) cs f)
    (suffix : Run (Grid.launch p sms w) f ys g) :
    Run (prepend p (Grid.launch p sms w)) (resume h f)
      (ys.map (shiftChoice h.length)) (resume h g) := by
  induction suffix generalizing cs with
  | nil => exact .nil _
  | cons move _ ih =>
    exact .cons (step_shift pre run move) (ih (chain run (.cons move (.nil _))))

theorem complete_shift (h : History) (done : Complete g) : Complete (resume h g) := by
  refine ⟨done.1,?_⟩
  intro o ho
  obtain ⟨u,hu,rfl⟩ := List.mem_map.mp ho
  exact done.2 u hu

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

#axiomsClean complete_shift
/--
info: Trust assumptions used by complete_shift:
  none
-/
#guard_msgs in
#print_trust_assumptions complete_shift

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
