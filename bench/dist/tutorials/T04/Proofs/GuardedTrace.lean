import bench.dist.tutorials.T04.Proofs.GuardedLaunch
import VeriTile.Dist.Roster

/-! # Barrier projections of arbitrary K6 runs (#1452)

Ignore non-barrier events and other actors. Every route's remaining
barrier script fits after the projected prefix of its own two barriers.
Only the CTA issues those barriers. The elected thread never does. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

namespace Guard
open GridCompleted.Params (arrive atPhase phaseOf)

def barrier : Counter → Bool
  | .phase .. | .rendezvous .. => Bool.true
  | _ => Bool.false

def mark : Event → Bool
  | .wait c .. => barrier c
  | x => (x.bump?.map (fun b => barrier b.counter)).getD Bool.false

def select (a : Agent) (x : Agent × Event) := decide (x.1 = a) && mark x.2
def slice (a : Agent) (tr : Trace) : Trace := tr.filter (select a)

theorem slice_append (a : Agent) (tr us : Trace) :
    slice a (tr ++ us) = slice a tr ++ slice a us := List.filter_append ..

private theorem mark_bump {x : Event} {b : Bump} (h : x.bump? = some b)
    (hb : b.counter.IsBarrier) : mark x = Bool.true := by
  have yes : barrier b.counter = Bool.true := by
    cases e : b.counter <;> rw [e] at hb <;> first | rfl | cases hb
  cases x <;> simp_all [mark, Event.bump?]

private theorem mark_wait {c : Counter} (hb : c.IsBarrier) (cmp n m) :
    mark (.wait c cmp n m) = Bool.true := by
  cases c <;> first | rfl | cases hb

private theorem arrivals_slice (a : Agent) (tr : Trace) {c : Counter} (h : c.IsBarrier) :
    Trace.arrivals (slice a tr) a c = Trace.arrivals tr a c := by
  simp only [Trace.arrivals, slice, List.countP_filter]
  congr 1
  funext x
  by_cases ok : x.1 = a ∧ x.2.bump?.map Bump.counter = some c
  · obtain ⟨b, hb, rfl⟩ := Option.map_eq_some_iff.mp ok.2
    simp [select, ok.1, mark_bump hb h]
  · simp only [decide_eq_false ok, Bool.false_and]

/-- Restore events erased from each projection. A prior wait witnessing
the second arrival remains a prior wait in the unfiltered prefix. -/
theorem of_slices {l : Launch PC} {tr : Trace} (each : ∀ a, RosterDiscipline l (slice a tr)) :
    RosterDiscipline l tr := by
  intro pre x post eq c hb
  have split (yes : mark x.2 = Bool.true) :
      slice x.1 tr = slice x.1 pre ++ x :: slice x.1 post := by
    simp [slice, eq, select, yes]
  constructor
  · intro b he hc
    subst c
    obtain ⟨members, m, roster, nd, init, mem, bump, after⟩ :=
      (each x.1 _ _ _ (split (mark_bump he hb)) _ hb).1 b he rfl
    rw [arrivals_slice _ _ hb] at after
    exact ⟨_, _, roster, nd, init, mem, bump, after.imp id fun ⟨m', hm⟩ =>
      ⟨m', (List.mem_filter.mp hm).1⟩⟩
  · intro cmp n m members hw hr
    have ok := (each x.1 _ _ _ (split (by rw [hw]; exact mark_wait hb _ _ _)) _ hb).2 cmp n m members hw hr
    rwa [arrivals_slice _ _ hb] at ok

def event (x : Emission) := (x.actor, x.event)
def script (q : Route 2) : Trace :=
  [event (arrive q), event (atPhase q 1), event (arrive q), event (atPhase q 2)]

theorem script_roster (c : Bool) (bank roundCount : Nat) (sizes : Nat → Nat → Nat)
    (reach : ShmemReach) (w : CellWrites) (q : Route 2) :
    RosterDiscipline (guardedLaunch c bank roundCount sizes reach w) (script q) := by
  apply RosterDiscipline.of_entries
  intro i hi ctr hb
  change i < 4 at hi
  interval_cases i
  all_goals constructor
  all_goals try (intro b e; cases e <;> intro hc <;> subst ctr)
  all_goals try (intro cmp n m members e; cases e <;> intro hr <;> cases hr)
  · exact ⟨[agentOf q], .atomic .cta .release, rfl, List.nodup_singleton _, rfl,
      List.mem_cons_self .., rfl, Or.inl rfl⟩
  · exact ⟨List.mem_cons_self .., rfl, by simp [script, event, arrive, atPhase, Trace.arrivals, Event.bump?],
      by simp [script, event, arrive, atPhase, Trace.arrivals, Event.bump?]⟩
  · refine ⟨[agentOf q], .atomic .cta .release, rfl, List.nodup_singleton _, rfl,
      List.mem_cons_self .., rfl, Or.inr ⟨.atomic .cta .acquire, ?_⟩⟩
    simp [script, event, arrive, atPhase, Trace.arrivals, Event.bump?]
  · exact ⟨List.mem_cons_self .., rfl, by simp [script, event, arrive, atPhase, Trace.arrivals, Event.bump?],
      by simp [script, event, arrive, atPhase, Trace.arrivals, Event.bump?]⟩

def Actor (a b : Agent) : Prop :=
  b = a ∨ ∃ q : Route 2, a = agentOf q ∧ b = GridSignals.elected q.1 q.2

structure Legal (a : Agent) (x : Emission) : Prop where
  actor : Actor a x.actor
  own : mark x.event = Bool.true → x.actor = a
  put : ∀ t, x.event = .initiate t → mark (.complete t) = Bool.false

theorem Legal.within {a : Agent} {x : Emission} (h : Legal a x) : x.actor.within a := by
  rcases h.actor with eq | ⟨q, e, f⟩
  · rw [eq]; cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  · rw [e, f]; rfl

theorem Legal.away {a : Agent} {x : Emission} (h : Legal a x) {b : Agent} (ne : b ≠ a) :
    slice b [event x] = [] := by
  cases m : mark x.event with
  | «false» => simp [slice, select, event, m]
  | «true» => simp [slice, select, event, m, h.own m, Ne.symm ne]

def Fits (q : Route 2) (tr : Trace) (R : List Emission) : Prop :=
  (∀ x ∈ R, Legal (agentOf q) x) ∧
    slice (agentOf q) tr ++ slice (agentOf q) (R.map event) = script q

theorem Fits.tail {q : Route 2} {tr : Trace} {x : Emission} {R : List Emission}
    (h : Fits q tr (x :: R)) : Fits q (tr ++ [event x]) R := by
  refine ⟨fun y hy => h.1 _ (List.mem_cons_of_mem _ hy), ?_⟩
  rw [slice_append, List.append_assoc, ← slice_append]
  exact h.2

theorem Fits.prefix_of {q : Route 2} {tr : Trace} {R : List Emission}
    (h : Fits q tr R) : slice (agentOf q) tr <+: script q := ⟨_, h.2⟩

theorem Fits.legal {q : Route 2} {tr : Trace} {x : Emission} {R : List Emission}
    (h : Fits q tr (x :: R)) : Legal (agentOf q) x := h.1 x (List.mem_cons_self ..)

theorem Fits.move {q : Route 2} {tr tr' : Trace} {R : List Emission}
    (h : Fits q tr R) (eq : slice (agentOf q) tr' = slice (agentOf q) tr) :
    Fits q tr' R := ⟨h.1, by rw [eq]; exact h.2⟩

theorem Fits.silent {q : Route 2} {tr : Trace} {x : Emission} {R : List Emission}
    (h : Fits q tr R) (legal : Legal (agentOf q) x) (hm : mark x.event = Bool.false) :
    Fits q tr (x :: R) := by
  refine ⟨?_, ?_⟩
  · intro y hy
    rcases List.mem_cons.mp hy with rfl | hy
    · exact legal
    · exact h.1 y hy
  · simpa [slice, select, event, hm] using h.2

theorem Fits.source (q : Route 2) (tr : Trace) (empty : slice (agentOf q) tr = [])
    (c : Bool) (bank count mst rows recv : Nat) :
    Fits q tr ((sourceEvents c q bank count mst rows recv).map (·.emission (agentOf q))) := by
  constructor
  · intro x hx
    cases c <;> simp only [sourceEvents, beforeSet, barrierEvents, Bool.false_eq_true, ite_false,
      ite_true, List.cons_append, List.nil_append, List.map_cons, List.map_nil, List.mem_cons,
      List.mem_nil_iff, or_false] at hx
    all_goals rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    all_goals
      constructor
      · first | exact Or.inl rfl | exact Or.inr ⟨q, rfl, rfl⟩
      · first | exact fun _ => rfl | intro h; cases h
      · intro t h; cases h <;> rfl
  · rw [empty, List.nil_append]
    cases c <;> simp [sourceEvents, beforeSet, barrierEvents, script, slice, select, ev, event,
      SiteEvent.emission, mark, Event.bump?, setEvent, eqEvent, atPhase, arrive, phaseOf, barrier,
      agentOf, args]

end Guard
#axiomsClean Guard.script_roster
#axiomsClean Guard.Fits.source
#print_trust_assumptions Guard.Fits.source

end
end VeriTile.Bench.T04.WholeLaunch
