/- Negative example for S4.4 (#50): a program that always deadlocks satisfies
`ImplementsAll` for every specification, even `False`, but not `Completes`.
One CTA runs an empty segment and then waits for a word that nobody writes to
reach 1. The wait is a well-formed blocked group, so the stuck configuration
is not a `Fault`. The judgments are still the staged ones in
`VeriTile/Staging/Dist/JudgmentSpec.lean`; they move to the main target after
`HB`, `DataRace` and `DRF` (#49). -/
import VeriTile.Staging.Dist.JudgmentSpec
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.Judgment
open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (emptySegment emptySound own putCellWrites)

def actor : Agent := .cta ⟨0, [0]⟩

/-- A rendezvous counter that no agent bumps stays at 0 on every run. -/
def waitOf (a : Agent) : Emission := ⟨a, .wait (.rendezvous 0) .ge 1 (.atomic .sys .acquire), .noValue⟩

/-- `false` before the segment, `true` after the wait (never reached). -/
def launch (w : CellWrites) : Launch Bool where
  program a := ⟨fun _ => emptySegment a, fun finished _ =>
    if finished then .finish else .emitGroup (waitOf a) [] (fun _ => true)⟩
  start a := if a = actor then some false else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

def opened (w : CellWrites) (σ : DistState) : Config Bool :=
  { (launch w).initial σ with
    history := [.segment actor ∅ ∅]
    pc := Function.update ((launch w).initial σ).pc actor (some (.waiting (waitOf actor) [] (fun _ => true))) }

theorem openStep (w : CellWrites) (σ : DistState) :
    step (launch w) ((launch w).initial σ) (.agent actor) (opened w σ) :=
  .segment (pc := false) (by simp [Launch.initial, launch]) rfl rfl
    (by simp [launch, emptySegment]) rfl

/-- From the initial configuration the only move is the opening segment. -/
theorem initialStep {w : CellWrites} {σ : DistState} {c : Choice} {t : Config Bool}
    (move : step (launch w) ((launch w).initial σ) c t) : t = opened w σ := by
  cases move with
  | @segment a pc seg mem atPC code owner access success =>
    have ha : a = actor := by
      by_contra ne; simp [Launch.initial, launch, ne] at atPC
    subst ha
    simp [Launch.initial, launch] at atPC
    subst atPC code
    simp [launch, emptySegment] at success
    subst success
    simp [opened, launch, emptySegment, Launch.initial, Next.cursor]
  | @fire a _ _ _ _ _ atPC =>
    by_cases ha : a = actor <;> simp [Launch.initial, launch, ha] at atPC
  | deliver outstanding => simp [Launch.initial] at outstanding

theorem blocked (w : CellWrites) (σ : DistState) :
    BlockedGroup (launch w) actor (opened w σ).toMachine [waitOf actor] := by
  refine ⟨[], waitOf actor, [], (opened w σ).toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
  · intro k p m h
    simp [waitOf, Event.accesses] at h
  · intro k p m h
    simp [waitOf, Event.accesses] at h
  · exact .inr ⟨.rendezvous 0, .ge, 1, _, 0, rfl, rfl,
      by simp [Machine.count?, opened, Launch.initial, Machine.trace, Occurrence.event?,
        Counter.value, Launch.initialCount, launch], by simp [Cmp.holds]⟩

theorem openedStuck {w : CellWrites} {σ : DistState} {c : Choice} {t : Config Bool} :
    ¬ step (launch w) (opened w σ) c t := by
  intro move
  cases c with
  | agent a =>
    by_cases ha : a = actor
    · subst ha
      exact step_not_enabled_of_blocked (k := fun _ => true) (by simp [opened]) (blocked w σ) ⟨t, move⟩
    · cases move <;> simp_all [opened, Launch.initial, launch, Function.update]
  | delivery _ => cases move; simp_all [opened, Launch.initial]

/-- Every run, from every initial memory, ends in the initial configuration or the blocked one. -/
theorem reach {w : CellWrites} {σ : DistState} {sched : Schedule} {f : Config Bool}
    (run : Run (launch w) ((launch w).initial σ) sched f) :
    f = (launch w).initial σ ∨ f = opened w σ := by
  cases run with
  | nil => exact .inl rfl
  | cons first rest =>
    obtain rfl := initialStep first
    cases rest with
    | nil => exact .inr rfl
    | cons second _ => exact absurd second openedStuck

theorem history {w : CellWrites} {σ : DistState} {sched : Schedule} {f : Config Bool}
    (run : Run (launch w) ((launch w).initial σ) sched f) : ∀ x ∈ f.history, x = .segment actor ∅ ∅ := by
  rcases reach run with rfl | rfl <;> simp [opened, Launch.initial]

theorem neverComplete {w : CellWrites} {σ : DistState} {sched : Schedule} {f : Config Bool}
    (run : Run (launch w) ((launch w).initial σ) sched f) : ¬ Complete f := by
  rintro ⟨done, _⟩
  have := done actor
  rcases reach run with rfl | rfl <;> simp [opened, Launch.initial, launch] at this

theorem launchSound (w : CellWrites) : SoundLaunch (launch w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => emptySound a
  pidLength := by
    intro a c started isCta
    by_cases h : a = actor
    · subst h; cases isCta; rfl
    · simp [launch, h] at started
  groups := by
    intro a pc s h t k emitted
    cases pc <;> simp [launch] at emitted
    obtain ⟨rfl, rfl, _⟩ := emitted
    exact ⟨.inl rfl, by simpa [waitOf] using own a⟩
  nestedPath := by
    intro s sched f run x hx y hy a px py
    rw [history run x hx, history run y hy]
    exact .inl (own actor)
  uniqueThreadPath := by
    intro s sched f run x hx y hy c g t ox oy a b px py
    rw [history run x hx] at ox
    cases ox

theorem launchDRF (w : CellWrites) (σ : DistState) : DRF (launch w) σ := by
  rintro sched f run ⟨i, j, x, y, p, k, k', m, m', _, hx, _, ax, _⟩
  rw [history run x (List.mem_of_getElem? hx)] at ax
  cases k <;> cases m <;> simp [Occurrence.access] at ax

/-- The stuck wait is a blocked group, not a fault. -/
theorem launchSafe (w : CellWrites) (σ : DistState) : Safe (launch w) σ := by
  refine ⟨launchSound w, launchDRF w σ, ?_⟩
  rintro sched f run ⟨a, cursor, atPC, stuck, fault⟩
  rcases reach run with rfl | rfl
  · by_cases ha : a = actor
    · subst ha; exact stuck ⟨_, openStep w σ⟩
    · simp [Launch.initial, launch, ha] at atPC
  · by_cases ha : a = actor
    · subst ha
      simp [opened] at atPC
      subst atPC
      exact fault ⟨fun x hx => by simp at hx; subst hx; exact own actor, blocked w σ⟩
    · simp [opened, Launch.initial, launch, ha, Function.update] at atPC

/-- Acceptance (#50): the deadlocking program satisfies the universal judgment
for every specification, even `False`, and does not complete. -/
theorem deadlock (w : CellWrites) (σ : DistState) (spec : Config Bool → Prop) :
    ImplementsAll (launch w) σ spec ∧ ¬ Completes (launch w) σ :=
  ⟨⟨launchSafe w σ, fun _ _ run done => absurd done (neverComplete run)⟩,
    fun ⟨_, _, run, done, _⟩ => neverComplete run done⟩

/-- Mutation: the universal judgment does not imply completion, so
`implementsAll_completes_implementsOn` needs its separate `live` hypothesis. -/
theorem implementsAll_not_completes :
    ¬ ∀ {P : Type} (l : Launch P) (s : DistState) (spec : Config P → Prop),
      ImplementsAll l s spec → Completes l s := fun claim =>
  let σ := DistState.single default
  (deadlock putCellWrites σ (fun _ => False)).2
    (claim _ σ _ (deadlock putCellWrites σ (fun _ => False)).1)

#print axioms deadlock
#print axioms implementsAll_not_completes

end VeriTile.Tests.Judgment
