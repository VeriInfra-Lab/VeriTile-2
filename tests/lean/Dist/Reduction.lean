import tests.lean.DistExploreTutorial01
import tests.lean.dist.CanonicalRefutations
import VeriTile.Dist.Eval.Counterexample

/-! #54. Concrete outcomes for the one-slot T01 hand transcription and
the two relaxed SETs. The fetch-add example refutes the staged memory postcondition transfer even
with fault freedom. None of these tests uses a canonical schedule theorem. -/

namespace VeriTile.Tests.Reduction
open VeriTile.Dist

section Tutorial
open DistExploreTutorial01

private def missing := { original .eq with consumerWaits := false }

-- Each event takes a segment and a fire, followed by one final segment per CTA.
private def turns (v : Variant) (a : Agent) : List Agent :=
  List.replicate (2 * (script v a).length + 1) a

private def actors (v : Variant) (early : Nat) :=
  let c := turns v consumer
  c.take early ++ turns v producer ++ c.drop early

private def output (f : Config PC) : Option Nat := (f.mem.cell (out 0)).readAs .nat

private theorem observed {v : Variant} {early value : Nat}
    (h : (Eval.replay (explorable v) (actors v early) ((launch v).initial (initial 1))).bind
        output = some value) :
    ∃ f, Run (launch v) ((launch v).initial (initial 1)) ((actors v early).map Choice.agent) f ∧
      Complete f ∧ output f = some value := by
  obtain ⟨f, hf, ho⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨run, done⟩ := Eval.replay_sound _ ((explorable v).within_initial _) hf
  exact ⟨f, run, done, ho⟩

set_option maxRecDepth 8192
set_option maxHeartbeats 4000000

/-- The real consumer wait fires after the producer. Scheduling it before the
producer's first step blocks on the second consumer choice. -/
theorem wait_control :
    (∃ f, Run (launch (original .eq)) ((launch (original .eq)).initial (initial 1))
        ((actors (original .eq) 0).map Choice.agent) f ∧ Complete f ∧ output f = some 10) ∧
    (let x := explorable (original .eq)
     let start := (launch (original .eq)).initial (initial 1)
     ∃ next, x.move start consumer = some next ∧ x.move next consumer = none) :=
  ⟨observed rfl, _, rfl, rfl⟩

/-- Removing just the consumer signal wait allows a load of the initial zero.
Both complete runs overwrite the output sentinel 99. Only the second starts
with the consumer's opening segment and load before production. -/
theorem missing_wait_changes_output :
    output ((launch missing).initial (initial 1)) = some 99 ∧
    ∃ f g, Run (launch missing) ((launch missing).initial (initial 1))
        ((actors missing 0).map Choice.agent) f ∧
      Run (launch missing) ((launch missing).initial (initial 1))
        ((actors missing 2).map Choice.agent) g ∧
      Complete f ∧ Complete g ∧ output f = some 10 ∧ output g = some 0 ∧ f.mem ≠ g.mem := by
  obtain ⟨f, rf, cf, vf⟩ := observed (v := missing) (early := 0) (value := 10) rfl
  obtain ⟨g, rg, cg, vg⟩ := observed (v := missing) (early := 2) (value := 0) rfl
  refine ⟨rfl, f, g, rf, rg, cf, cg, vf, vg, ?_⟩
  intro eq
  unfold output at vf vg
  rw [eq, vg] at vf
  contradiction

end Tutorial

section AtomicSets
open AtomicSetRuns

/-- Same two relaxed SETs and initial state for both orders. -/
theorem relaxed_sets :
    let w := FetchAddObservation.putCellWrites
    let s := DistState.single default
    DRF (launch w) s ∧ ¬ DetRaceFree (launch w) s ∧
      ∃ f g, Run (launch w) ((launch w).initial s) (choices first ++ choices second) f ∧
        Run (launch w) ((launch w).initial s) (choices second ++ choices first) g ∧
        Complete f ∧ Complete g ∧ f.mem.cell word = .of .nat 2 ∧
        g.mem.cell word = .of .nat 1 ∧ f.mem ≠ g.mem := by
  intro w s
  obtain ⟨drf, nd⟩ := sets_drf_not_det w s
  obtain ⟨f, g, rf, rg, cf, cg, _, _, vf, vg, ne⟩ := atomicSetSchedules w s
  exact ⟨drf, nd, f, g, rf, rg, cf, cg, vf, vg, fun h => ne (by rw [h])⟩

#axiomsClean wait_control
#axiomsClean missing_wait_changes_output
#axiomsClean relaxed_sets
#axiomsClean FetchAddObservation.fetchAdd_c3_fails_concrete
#print_trust_assumptions missing_wait_changes_output
#print_trust_assumptions relaxed_sets

end AtomicSets

section FetchAdd
open FetchAddObservation
open private bumpMem from VeriTile.Dist.Exec

private theorem count_readable {s f : Config PC} {cs}
    (run : Run (launch putCellWrites) s cs f) (inv : Inv s)
    (cnt : ∃ n, (s.mem.cell counter).readAs .nat = some n) :
    ∃ n, (f.mem.cell counter).readAs .nat = some n := by
  induction run with
  | nil => exact cnt
  | @cons s t f c cs mv tail ih =>
    refine ih (stepInv inv mv) ?_
    cases mv with
    | @segment a pc seg mem _ code _ _ ok =>
      rw [code] at ok
      change some s.mem = some mem at ok
      cases Option.some.inj ok
      exact cnt
    | @fire a h t k final values atPC _ events =>
      obtain ⟨rfl, shape⟩ := inv.waiting _ _ _ _ atPC
      cases events with
      | cons _ _ _ fire rest =>
        cases rest
        rcases shape with rfl | ⟨v, rfl⟩
        · cases fire
          simp [launch, bumpMem, putCellWrites]
        · cases fire
          simpa [launch, putCellWrites, DistState.cell_putCell_ne _ (slot_ne_counter a).symm] using cnt
    | deliver outstanding _ _ _ _ _ _ => simp [inv.pending] at outstanding

private theorem safe_add : Safe (launch putCellWrites) zeroState := by
  refine ⟨launchSound _, (launchDetRaceFree _ _).1, ?_⟩
  intro sched s run
  have inv := runInv run (initialInv _ _)
  have free (p) : ¬ InFlight s.trace p := by
    apply notInFlight
    intro x hx t
    obtain ⟨o, ho, eq⟩ := List.mem_filterMap.mp hx
    rcases inv.history o ho with ⟨a, rfl⟩ | ⟨a, _, rfl | ⟨v, rfl⟩⟩ <;>
      simp [segOcc, Occurrence.event?, addEvent, storeEvent] at eq
    all_goals subst x; simp
  rintro (⟨a, cursor, atPC, stuck, _⟩ | ⟨o, mem, _⟩)
  · apply stuck
    cases cursor with
    | ready pc => exact ⟨_, .segment atPC rfl rfl (by simp [launch, emptySegment]) rfl⟩
    | waiting h t k =>
      obtain ⟨rfl, shape⟩ := inv.waiting _ _ _ _ atPC
      rcases shape with rfl | ⟨v, rfl⟩
      · obtain ⟨old, seen⟩ := count_readable run (initialInv _ _) ⟨0, by simp [Launch.initial, zeroState]⟩
        refine ⟨_, .fire atPC (by simpa [addEvent] using own a)
          (.cons ?_ (fun _ p _ _ => free p) ?_ (.bump _ _ old (fun _ => seen)) (.nil _))⟩
        · intro i p m acc
          simp [addEvent, Event.accesses, Bump.accesses] at acc
          rcases acc with ⟨_, rfl, _⟩
          exact ⟨trivial, Or.inr rfl⟩
        · simp [PendingFence, inv.pending]
      · refine ⟨_, .fire atPC (by simpa [storeEvent] using own a)
          (.cons ?_ (fun _ p _ _ => free p) ?_ (.store _ _ _ _) (.nil _))⟩
        · intro i p m acc
          simp [storeEvent, Event.accesses] at acc
          rcases acc with ⟨_, rfl, _⟩
          exact ⟨trivial, Or.inr rfl⟩
        · simp [PendingFence, inv.pending]
  · simp [inv.pending] at mem

/-- The staged corollary fails even with Safe. The first CTA's slot holds
zero in the reference order and one in the other complete run. -/
theorem canonical_postcondition_fails :
    let l := launch putCellWrites
    let s := zeroState
    let spec := fun f : Config PC => f.mem.cell (slotOf first) = .of .nat 0
    Safe l s ∧ DetRaceFree l s ∧
      (∃ f, Run l (l.initial s) (turn first ++ turn second) f ∧ Complete f ∧ spec f) ∧
      (∃ g, Run l (l.initial s) (turn second ++ turn first) g ∧ Complete g ∧
        g.mem.cell (slotOf first) = .of .nat 1) ∧ ¬ ImplementsAll l s spec := by
  intro l s spec
  have zero : (s.cell counter).readAs .nat = some 0 := by simp [s, zeroState]
  have other := runSF putCellWrites s zero
  refine ⟨safe_add, launchDetRaceFree _ _,
    ⟨_, runFS putCellWrites s zero, completeFS _ _, cellFS _ _⟩,
    ⟨_, other, completeSF _ _, cellSF _ _⟩, ?_⟩
  intro all
  have wrong := all.2 _ _ other (completeSF _ _)
  unfold spec at wrong
  rw [cellSF] at wrong
  have eq := congrArg (fun c : VeriTile.Triton.MemCell => c.readAs .nat) wrong
  simp at eq

#axiomsClean canonical_postcondition_fails
#print_trust_assumptions canonical_postcondition_fails

end FetchAdd

/-! #54 option (b), for review only. No assertion of determinacy.
For a sound launch the only multi-event group is a CAS. Ignore its entire
result vector, as well as the result of every singleton update or word ADD.
We require independence for all continuations, even at unreachable PCs.
This concerns the returned value only. It does not constrain the cell
transformation itself or prohibit later loads of the same cell. -/
namespace UnobservedCandidate

def IgnoresRMW {P : Type} (l : Launch P) : Prop :=
  ∀ a pc s h t k, (l.program a).next pc s = .emitGroup h t k →
    (t ≠ [] ∨ (∃ p m, h.event = .access .update p m) ∨
      (∃ p n m, h.event = .bump ⟨.word p, .add, n, m⟩)) →
    ∀ xs ys, k xs = k ys

/-- UNSIGNED statement only. Even a constant exchange can be an acquire/release
update. Two such updates with different constants need not commute. -/
def Claim : Prop :=
  ∀ {P : Type} {l : Launch P} {s : DistState} {canonical sched : Schedule}
    {reference final : Config P}, SoundLaunch l → DetRaceFree l s → IgnoresRMW l →
    Run l (l.initial s) canonical reference → Complete reference →
    Run l (l.initial s) sched final → Complete final → final.mem = reference.mem

end UnobservedCandidate

end VeriTile.Tests.Reduction
