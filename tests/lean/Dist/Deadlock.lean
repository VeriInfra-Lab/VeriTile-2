import VeriTile.Dist.FiniteRuns
import VeriTile.Staging.Dist.DeadlockEpoch
import tests.lean.Dist.Protocol.RingQueue
import tests.lean.dist.FetchAddObservation

/-! #1786, #275 and #276. A circular two-CTA wait and a parity wrap. -/

namespace VeriTile.Tests.Deadlock
open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (first second emptySegment notInFlight putCellWrites slotOf)

inductive PC where
  | start | send | done

def peer (a : Agent) := if a = first then second else first

def receive (a : Agent) : Emission :=
  ⟨a, .wait (.word (slotOf (peer a))) .ge 1 (.atomic .sys .acquire), .noValue⟩

def signal (a : Agent) : Emission :=
  ⟨a, .bump ⟨.word (slotOf a), .add, 1, .atomic .sys .release⟩, .noValue⟩

def cycle : Launch PC where
  program a := ⟨fun _ => emptySegment a, fun pc _ => match pc with
    | .start => .emitGroup (receive a) [] (fun _ => .send)
    | .send => .emitGroup (signal a) [] (fun _ => .done)
    | .done => .finish⟩
  start a := if a = first ∨ a = second then some .start else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := putCellWrites

def zero : DistState :=
  { DistState.single default with cell := fun _ => .of .nat 0 }

def enter (a : Agent) (s : Config PC) : Config PC :=
  { s with history := s.history ++ [.segment a ∅ ∅]
           pc := Function.update s.pc a (some (.waiting (receive a) [] (fun _ => .send))) }

def both := enter second (enter first (cycle.initial zero))

private theorem asleep (a : Agent) :
    BlockedGroup cycle a both.toMachine [receive a] := by
  refine ⟨[], receive a, [], both.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
  · intro k p m hit
    simp [receive, Event.accesses] at hit
    rcases hit with ⟨rfl, rfl, rfl⟩
    simp [AccessibleAt, Accessible, receive, slotOf, cycle]
  · intro k p m _
    exact notInFlight _ _ (by simp [Machine.trace, both, enter, Launch.initial, Occurrence.event?])
  · exact .inr ⟨_, .ge, 1, _, 0, rfl, rfl, rfl, by simp [Cmp.holds]⟩

/-- Both agents have a real release ADD after their threshold wait on the
other word. No delivery is outstanding when both waits are reached. -/
theorem circular_wait :
    Run cycle (cycle.initial zero) [.agent first, .agent second] both ∧
    Stuck cycle both ∧ ¬ Complete both ∧ ¬ CanCompleteFromEveryPrefix cycle zero := by
  have ne : second ≠ first := by decide
  have go (a : Agent) (s : Config PC) (pc : s.pc a = some (.ready .start)) :
      step cycle s (.agent a) (enter a s) :=
    .segment pc rfl rfl (by simp [cycle, emptySegment]) rfl
  have run : Run cycle (cycle.initial zero) [.agent first, .agent second] both :=
    .cons (go first _ (by simp [Launch.initial, cycle]))
      (.cons (go second _ (by simp [enter, ne, Launch.initial, cycle])) (.nil _))
  have live : both.pc second ≠ none := by simp [both, enter]
  have blocked : ∀ c g, ¬ step cycle both c g := by
    intro c g mv
    cases c with
    | agent a =>
      by_cases h : a = first ∨ a = second
      · apply step_not_enabled_of_blocked (k := fun _ => PC.send) _ (asleep a) ⟨_, mv⟩
        rcases h with rfl | rfl <;> simp [both, enter, Ne.symm ne]
      · push Not at h
        have idle : both.pc a = none := by simp [both, enter, h.1, h.2, Launch.initial, cycle]
        cases mv <;> simp_all
    | delivery _ => cases mv; simp_all [both, enter, Launch.initial]
  refine ⟨run, ⟨⟨_, live⟩, blocked⟩, fun done => live (done.1 _), ?_⟩
  intro progress
  obtain ⟨_, _, r, done⟩ := progress _ _ run
  cases r with
  | nil => exact live (done.1 _)
  | cons firstStep _ => exact blocked _ _ firstStep

open VeriTile.Dist.Protocol VeriTile.Dist.Protocol.RingQueue VeriTile.Dist.Protocol.Examples VeriTile.Tests.RingQueue

/-- Items 0, 3 and 6 reuse slot zero with bits 0, 1 and 0. Every prefix
admits a completion with item nine's payload in its destination. -/
theorem wrapped :
    [0, 3, 6].map (fun i : Fin 10 =>
      ((threeStage.slot i).val, threeStage.phase (threeStage.epoch i))) = [(0,0), (0,1), (0,0)] ∧
    ∀ cs f, Run ring (ring.initial threeStageInitial) cs f →
      ¬ Stuck ring f ∧ ∃ rest g, Run ring f rest g ∧ Complete g ∧
        (g.mem.cell (threeStage.address (.output ⟨9, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some 19 := by
  refine ⟨by decide, ?_⟩
  intro cs f run
  have init : threeStage.Initialized threeStageInitial := fun _ => ⟨rfl,rfl⟩
  have acc := threeStage_accessible (exampleEnv writes).symm
  have p : CanCompleteFromEveryPrefix ring threeStageInitial :=
    threeStage.realized_continues ring _ (launch_realizes _ _) acc init threeStage_reuse threeStage_bits
  obtain ⟨rest, g, suffix, done⟩ := p cs f run
  refine ⟨threeStage.never_stuck _ _ acc init threeStage_reuse threeStage_bits run,
    rest, g, suffix, done, ring_item_nine (cs ++ rest) g ?_ done⟩
  clear p
  generalize ring.initial threeStageInitial = start at run ⊢
  induction run with
  | nil => exact suffix
  | cons step _ ih => exact .cons step (ih suffix)

#axiomsClean asleep
#print_trust_assumptions asleep
#axiomsClean circular_wait
#print_trust_assumptions circular_wait
#axiomsClean wrapped
#print_trust_assumptions wrapped

/-- The threshold of an acquire EQ wait on the shared full word for slot zero. -/
def fullZeroBit : Event → Option Nat
  | .wait (.word p) .eq b (.atomic .cta .acquire) =>
      if p = threeStage.address (.full ⟨0, by decide⟩) then some b else none
  | _ => none

/-- Only a fired event of the consumer counts. Parking on a wait emits a segment. -/
def firedFullZero : Occurrence → Option Nat
  | .issued a x =>
      if a = threeStage.consumer ∧ x.actor = threeStage.consumer then fullZeroBit x.event else none
  | _ => none

private def plannedFullZero : Instr → Option Nat
  | .emit e _ => fullZeroBit e
  | .copy .. => none

private def Replay (s : Config (List Instr)) : Prop :=
  ∃ code, Proof.PcAt s threeStage.consumer code ∧
    s.history.filterMap firedFullZero ++ code.filterMap plannedFullZero = [0, 1, 0, 1]

private theorem otherGroup {a m es f vs} (other : a ≠ threeStage.consumer)
    (g : FireGroup ring a m es f vs) :
    f.history.filterMap firedFullZero = m.history.filterMap firedFullZero := by
  induction g with
  | nil => rfl
  | cons _ _ _ _ _ ih => rw [ih]; simp [firedFullZero, other]

private theorem replay_step {s f c} (i : Replay s) (st : step ring s c f) : Replay f := by
  obtain ⟨code, pc, count⟩ := i
  cases st with
  | @segment a u _ _ atPC =>
    refine ⟨code, ?_, by simpa [firedFullZero] using count⟩
    by_cases h : a = threeStage.consumer
    · subst h
      rcases pc with ready | wait
      · rw [atPC] at ready; cases ready
        exact Or.inr (by simp [ring, launch])
      · exact False.elim (Transfer.cursor_not_ready _ _ _ (wait.symm.trans atPC))
    · exact pc.frame (by simp [Ne.symm h])
  | @fire a hd tl k final values atPC _ g =>
    by_cases h : a = threeStage.consumer
    · subst a
      rcases pc with ready | wait
      · rw [atPC] at ready; cases ready
      rw [wait] at atPC
      rcases code with _ | ⟨⟨ev,data⟩ | ⟨src,dst⟩, rest⟩
      · cases atPC
      · cases atPC
        cases g with
        | cons _ _ _ _ tail =>
          cases tail
          refine ⟨rest, Or.inl (by simp), ?_⟩
          cases hbit : fullZeroBit ev <;>
            simpa [firedFullZero, plannedFullZero, hbit] using count
      · cases atPC
        cases g with
        | cons _ _ _ fire tail =>
          cases tail
          cases fire
          refine ⟨store dst (s.mem.cell src) :: rest, Or.inl (by simp), ?_⟩
          simpa [firedFullZero,plannedFullZero,fullZeroBit,store] using count
    · refine ⟨code, pc.frame (by simp [Ne.symm h]), ?_⟩
      change final.history.filterMap firedFullZero ++ _ = _
      rw [otherGroup h g]
      exact count
  | deliver =>
    exact ⟨code, pc.frame rfl, by simpa [firedFullZero] using count⟩

/-- In every completed schedule the consumer has fired four slot-zero
acquires, in the order dictated by items 0, 3, 6 and 9. -/
theorem completed_full_zero {cs f} (run : Run ring (ring.initial threeStageInitial) cs f)
    (done : Complete f) : f.history.filterMap firedFullZero = [0, 1, 0, 1] := by
  have go {s cs g} (r : Run ring s cs g) (i : Replay s) : Replay g := by
    induction r with
    | nil => exact i
    | cons st _ ih => exact ih (replay_step i st)
  have start : Replay (ring.initial threeStageInitial) :=
    ⟨(List.finRange 10).flatMap threeStage.consume, Or.inl rfl, by decide⟩
  obtain ⟨code, pc, count⟩ := go run start
  have none := done.1 threeStage.consumer
  rcases pc with ready | wait
  · rw [none] at ready; cases ready
  rw [none] at wait
  rcases code with _ | ⟨_ | _, _⟩
  · simpa using count
  · cases wait
  · cases wait

/-- The same complete run sees the wrap on slot zero and outputs item nine. -/
theorem wrapped_actual :
    ∃ cs f, Run ring (ring.initial threeStageInitial) cs f ∧ Complete f ∧
      f.history.filterMap firedFullZero = [0, 1, 0, 1] ∧
      (f.mem.cell (threeStage.address (.output ⟨9, by decide⟩ ⟨0, by decide⟩))).readAs .nat =
        some 19 := by
  obtain ⟨cs, f, run, done, value⟩ := (wrapped.2 [] _ (.nil _)).2
  exact ⟨cs, f, run, done, completed_full_zero run done, value⟩

#axiomsClean otherGroup
#print_trust_assumptions otherGroup
#axiomsClean replay_step
#print_trust_assumptions replay_step
#axiomsClean completed_full_zero
#print_trust_assumptions completed_full_zero
#axiomsClean wrapped_actual
#print_trust_assumptions wrapped_actual

/-- Every terminal prefix of this three-stage queue completes after the
slot-zero full-word acquires have fired for items 0, 3, 6 and 9. -/
theorem wrapTerminal {cs f} (run : Run ring (ring.initial threeStageInitial) cs f)
    (terminal : ∀ c g, ¬ step ring f c g) :
    Complete f ∧ f.history.filterMap firedFullZero = [0, 1, 0, 1] := by
  have progress : CanCompleteFromEveryPrefix ring threeStageInitial := by
    intro sched s preRun
    obtain ⟨_, rest, g, suffix, done, _⟩ := wrapped.2 sched s preRun
    exact ⟨rest, g, suffix, done⟩
  have done := progress.complete_of_no_step run terminal
  exact ⟨done, completed_full_zero run done⟩

/-- A reachable terminal state witnesses the premise and the final payload
on the same run as the four successful waits. -/
theorem wrapTerminal_reached :
    ∃ cs f, Run ring (ring.initial threeStageInitial) cs f ∧ (∀ c g, ¬ step ring f c g) ∧
      f.history.filterMap firedFullZero = [0, 1, 0, 1] ∧
      (f.mem.cell (threeStage.address (.output ⟨9, by decide⟩ ⟨0, by decide⟩))).readAs .nat =
        some 19 := by
  obtain ⟨cs, f, run, done, _, value⟩ := wrapped_actual
  have terminal : ∀ c g, ¬ step ring f c g := by
    intro c g move
    cases move with
    | segment atPC => simp [done.1] at atPC
    | fire atPC => simp [done.1] at atPC
    | deliver pending bound =>
      rw [done.2 _ (by rw [pending]; simp)] at bound
      contradiction
  exact ⟨cs, f, run, terminal, (wrapTerminal run terminal).2, value⟩

#axiomsClean wrapTerminal
#axiomsClean wrapTerminal_reached

/--
info: Trust assumptions used by wrapTerminal:
  none
-/
#guard_msgs in
#print_trust_assumptions wrapTerminal

/--
info: Trust assumptions used by wrapTerminal_reached:
  none
-/
#guard_msgs in
#print_trust_assumptions wrapTerminal_reached

end VeriTile.Tests.Deadlock
