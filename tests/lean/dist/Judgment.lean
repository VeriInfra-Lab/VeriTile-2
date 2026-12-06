/- Negative examples for S4.4 (#50), against `VeriTile/Dist/Judgment.lean`.

1. A program that always deadlocks satisfies `ImplementsAll` for every
specification, even `False`, but not `Completes`. One CTA runs an empty segment
and then waits for a word that nobody writes to reach 1. The wait is a
well-formed blocked group, so the stuck configuration is not a `Fault`.

2. `SpinningLockStandIn`: a lock-free two-CTA update satisfies upstream's
existential `ImplementsOn` on one schedule, while its Dist launch races, so it
fails `DRF` and with it `ImplementsAll` for every specification. -/
import VeriTile.Dist.Judgment
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.Judgment
open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (emptySegment emptySound own putCellWrites notInFlight)
open VeriTile.Triton (MemCell)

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
  rosters := Launch.BarrierFree.rosters fun x ⟨_, pc, _, _, _, _, e, hx⟩ => by
    cases pc <;> simp only [launch, Bool.false_eq_true, if_false, if_true, reduceCtorEq] at e
    cases e
    simp only [List.mem_singleton] at hx; subst hx
    exact ⟨fun _ hb => by simp [waitOf, Event.bump?] at hb, fun _ _ _ _ _ _ => rfl,
      fun _ _ h => by simp [waitOf] at h⟩

theorem launchDRF (w : CellWrites) (σ : DistState) : DRF (launch w) σ := by
  rintro sched f run ⟨i, j, x, y, p, k, k', m, m', _, hx, _, ax, _⟩
  rw [history run x (List.mem_of_getElem? hx)] at ax
  cases k <;> cases m <;> simp [Occurrence.access] at ax

/-- The stuck wait is a blocked group, not a fault. -/
theorem launchSafe (w : CellWrites) (σ : DistState) : Safe (launch w) σ := by
  refine ⟨launchSound w, launchDRF w σ, ?_⟩
  rintro sched f run (⟨a, cursor, atPC, stuck, fault⟩ | bad)
  swap
  · obtain ⟨o, ho, -⟩ := bad
    refine Run.no_pending_of_noInitiate (fun a pc s h t k e x hx tr ev => ?_) run o ho
    cases pc <;> simp [launch] at e
    obtain ⟨rfl, rfl, _⟩ := e
    simp at hx; subst hx; simp [waitOf] at ev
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

/-! ## A stand-in for `spinning_lock_reduction`

This is a minimal in-repo stand-in, **not** the upstream kernel
`spinning_lock_reduction` (VeriTileBench), which this repository cannot import.
In that kernel a non-reducer CTA stores its partial and releases a lock
(`tl.atomic_xchg`); the reducer spins on the lock (`tl.atomic_cas`) before it
loads and adds the partial. The stand-in keeps only what the acceptance needs,
two CTAs combining partials through one cell, and drops the lock: CTA `i` adds
its partial `x[i]` to the output cell `C[0]` with an ordinary load and store,
`C[0] := C[0] + x[i]`.

- Upstream: the tape runs CTA 0's update, then CTA 1's. On that one schedule
  `C[0]` ends as `(C[0] + x[0]) + x[1]`, so the existential `ImplementsOn` holds.
- Dist: each CTA is one segment that reads `C[0]` and `x[i]` and writes `C[0]`.
  Nothing orders the two segments, so the schedule CTA 0, CTA 1 has a data race,
  `DRF` fails, and `ImplementsAll` fails for every specification. -/
namespace SpinningLockStandIn
open VeriTile.Triton.Concurrent (Backend Expr EventProgramIO Window run tape_runs)

/-- The update of CTA `i`, as upstream syntax: `C[0] := C[0] + x[i]`. -/
def update (i : Int) : VeriTile.Triton.Concurrent.Event := .store 0 0 (.add (.load 0 0) (.input 0 i))

/-- The one schedule upstream runs: CTA 0, then CTA 1. -/
def tape : List VeriTile.Triton.Concurrent.Event := [update 0, update 1]

/-- Port 0 is the initial `C[0]` (memory region 0), port 1 the partials `x[0], x[1]`. -/
def io (V : Type) : EventProgramIO Unit V V V where
  source := ()
  decoded := some (.tape tape)
  scalarInputs := [⟨.mem, {name := "C", region := 0, count := 1}⟩,
    ⟨.input, {name := "x", region := 0, count := 2}⟩]
  wordInputs := []
  scalarOutputs := [{name := "C", region := 0, count := 1}]
  wordOutputs := []
  encode := id
  observe := fun _ _ v => v

def formula (b : Backend V) (v : (io V).Inputs) : (io V).Outputs :=
  ⟨fun _ _ => b.add (b.add (v.scalars ⟨0, by simp [io]⟩ ⟨0, by simp [io]⟩) (v.scalars ⟨1, by simp [io]⟩ ⟨0, by simp [io]⟩))
    (v.scalars ⟨1, by simp [io]⟩ ⟨1, by simp [io]⟩), fun p => p.elim0⟩

/-- Acceptance (#50), existential side: upstream `ImplementsOn` holds on the one tape schedule. -/
theorem implementsOn (b : Backend V) : (io V).ImplementsOn b (fun _ => True) (formula b) := by
  intro v _ initial ⟨scalars, _⟩
  have c0 := scalars ⟨0, by simp [io]⟩ ⟨0, by simp [io]⟩ rfl
  have x0 := scalars ⟨1, by simp [io]⟩ ⟨0, by simp [io]⟩ rfl
  have x1 := scalars ⟨1, by simp [io]⟩ ⟨1, by simp [io]⟩ rfl
  simp [io, Window.address] at c0 x0 x1
  refine ⟨_, rfl, _, _, tape_runs b tape initial, ?_, ?_, ?_⟩
  · rintro bounds ⟨inputs, -⟩ e he
    have c := inputs _ (List.mem_cons_self ..) ⟨0, by simp⟩ rfl
    have x0 := inputs _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)) ⟨0, by simp⟩ rfl
    have x1 := inputs _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)) ⟨1, by simp⟩ rfl
    simp [Window.address] at c x0 x1
    simp [tape, update] at he
    rcases he with rfl | rfl <;> simp [VeriTile.Triton.Concurrent.Event.Safe, Expr.Safe, c, x0, x1]
  · refine ⟨fun port lane _ => ?_, fun port => port.elim0⟩
    fin_cases port; fin_cases lane
    simp [io, formula, tape, update, run, VeriTile.Triton.Concurrent.execute,
      VeriTile.Triton.Concurrent.update, Expr.eval, Window.address, c0, x0, x1]
  · refine ⟨rfl, fun region address unwritten => ?_, fun _ _ _ => rfl⟩
    have : ¬ (region = 0 ∧ address = 0) := fun ⟨r, a⟩ =>
      unwritten ⟨_, List.mem_cons_self .., ⟨0, by simp⟩, rfl, r, by simp [a, Window.address]⟩
    by_cases r : region = 0
    · have a : address ≠ 0 := fun a => this ⟨r, a⟩
      simp [tape, update, run, VeriTile.Triton.Concurrent.execute, VeriTile.Triton.Concurrent.update, r, a]
    · simp [tape, update, run, VeriTile.Triton.Concurrent.execute, VeriTile.Triton.Concurrent.update, r]

def cta (i : Nat) : Agent := .cta ⟨0, [i]⟩
def out : Addr := ⟨.global 0, "C", 0⟩
def part (i : Nat) : Addr := ⟨.global 0, "x", i⟩

/-- CTA `i`'s update as one ordinary segment; `add` plays upstream's `Backend.add`. -/
def segment (w : CellWrites) (add : MemCell → MemCell → MemCell) (i : Nat) : Segment where
  agent := cta i
  run σ := some (w.put σ out (add (σ.cell out) (σ.cell (part i))))
  reads _ := {out, part i}
  writes _ := {out}

def launch (w : CellWrites) (add : MemCell → MemCell → MemCell) : Launch Unit where
  program a := ⟨fun _ => segment w add (if a = cta 0 then 0 else 1), fun _ _ => .finish⟩
  start a := if a = cta 0 ∨ a = cta 1 then some () else none
  symm := fun _ => false
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

def occ (i : Nat) : Occurrence := .segment (cta i) {out, part i} {out}

theorem noEdge (w : CellWrites) (add) : ¬ DirectHB (launch w add) [occ 0, occ 1] out 0 1 := by
  rintro ⟨x, y, hx, hy, -, po | round | delivery | sync | count | m6 | quiet⟩
  all_goals
    obtain rfl : x = occ 0 := (Option.some.inj hx).symm
    obtain rfl : y = occ 1 := (Option.some.inj hy).symm
  · obtain ⟨a, h0, h1⟩ := po
    exact absurd ((Option.some.inj h0).trans (Option.some.inj h1).symm) (by decide)
  · obtain ⟨_, _, _, _, _, _, _, _, h, _⟩ := round
    cases h
  · obtain ⟨_, _, h, _⟩ := delivery
    cases h
  · obtain ⟨_, _, _, _, h, _⟩ := sync
    cases h
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, src, _⟩ := count
    cases src
  · obtain ⟨_, _, _, _, _, _, h, _⟩ := m6
    cases h
  · obtain ⟨_, _, _, h⟩ := quiet.delivered
    cases h

/-- The schedule CTA 0, CTA 1 runs both segments; their accesses to `C[0]` race. -/
theorem race (w : CellWrites) (add) (σ : DistState) :
    ∃ f, Run (launch w add) ((launch w add).initial σ) [.agent (cta 0), .agent (cta 1)] f ∧
      DataRace (launch w add) f.history := by
  have access : ∀ i, ∀ p ∈ ({out, part i} : Set Addr) ∪ {out},
      AccessibleAt (fun _ => false) (cta i) p := by
    intro i p hp
    simp only [Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
    rcases hp with (rfl | rfl) | rfl <;> exact ⟨trivial, .inl rfl⟩
  refine ⟨_, .cons (.segment (pc := ()) (by simp [launch, Launch.initial]) rfl rfl ?_ rfl)
    (.cons (.segment (pc := ()) ?_ rfl rfl ?_ rfl) (.nil _)), ?_⟩
  · intro p hp
    exact ⟨access 0 p (by simpa [launch, segment] using hp),
      notInFlight _ _ (by simp [Machine.trace, Launch.initial])⟩
  · simp [launch, Launch.initial, Function.update, cta]
  · intro p hp
    refine ⟨access 1 p (by simpa [launch, segment, cta] using hp),
      notInFlight _ _ (by simp [Machine.trace, Launch.initial, Occurrence.event?])⟩
  · refine ⟨0, 1, occ 0, occ 1, out, .store, .store, .plain, .plain, by decide,
      by simp [launch, segment, occ, Launch.initial], by simp [launch, segment, occ, cta, Launch.initial],
      by simp [occ, Occurrence.access], by simp [occ, Occurrence.access], .inl rfl,
      by simp [Mode.AtomicFor], fun hb => ?_⟩
    simp only [launch, segment, Launch.initial, cta] at hb ⊢
    cases hb with
    | single edge => exact noEdge w add edge
    | tail prev edge => exact absurd (HB.lt prev) (by have := HB.lt (.single edge); omega)

theorem notDRF (w : CellWrites) (add) (σ : DistState) : ¬ DRF (launch w add) σ := fun drf =>
  let ⟨_, run, racy⟩ := race w add σ
  drf _ _ run racy

/-- Acceptance (#50), universal side: no specification is implemented. -/
theorem notImplementsAll (w : CellWrites) (add) (σ : DistState) (spec : Config Unit → Prop) :
    ¬ ImplementsAll (launch w add) σ spec := fun h => notDRF w add σ h.1.2.1

#print axioms implementsOn
#print axioms race
#print axioms notImplementsAll

end SpinningLockStandIn

/-- The CTA really enters its wait. This nonempty prefix has no
continuation to a complete configuration. -/
theorem blockedPrefixCannotComplete (w : CellWrites) (s : DistState) :
    ¬ CanCompleteFromEveryPrefix (launch w) s := by
  intro extend
  obtain ⟨rest, g, run, done_⟩ := extend [.agent actor] (opened w s)
    (.cons (openStep w s) (.nil _))
  cases run with
  | nil =>
    have active := done_.1 actor
    simp [opened] at active
  | cons first _ => exact openedStuck first

#axiomsClean blockedPrefixCannotComplete

namespace PrefixChoice

private def writer : Agent := .cta ⟨0,[1]⟩
private def event (a : Agent) : Emission :=
  if a = actor then ⟨a,.wait (.rendezvous 0) .eq 0 (.atomic .sys .acquire),.noValue⟩
  else ⟨a,.bump ⟨.rendezvous 0,.set,1,.atomic .sys .release⟩,.noValue⟩
/-- Two CTAs compete to run the EQ-zero reader before the SET-one publisher. -/
def rendezvousLaunch : Launch Bool := {launch putCellWrites with
  start := fun a => if a = actor ∨ a = writer then some false else none
  program := fun a => ⟨fun _ => emptySegment a,fun done_ _ =>
    if done_ then .finish else .emitGroup (event a) [] (fun _ => true)⟩ }

private def stage (s : Config Bool) (a : Agent) (pc : Bool) : Config Bool :=
  { s with
    history := s.history ++ [.segment a ∅ ∅]
    pc := Function.update s.pc a (((rendezvousLaunch.program a).next pc s.mem).cursor)}
private def issue (s : Config Bool) (a : Agent) : Config Bool :=
  { s with
    history := s.history ++ [.issued a (event a)]
    pc := Function.update s.pc a (some (.ready true))}
private theorem stageStep (s : Config Bool) (a : Agent) (pc : Bool)
    (here : s.pc a = some (.ready pc)) : step rendezvousLaunch s (.agent a) (stage s a pc) :=
  step.segment (l := rendezvousLaunch) (pc := pc) here rfl rfl (by simp [rendezvousLaunch,emptySegment]) rfl
private theorem issueStep (s : Config Bool) (a : Agent)
    (here : s.pc a = some (.waiting (event a) [] (fun _ => true)))
    (clear_ : s.pending = []) (enabled : Fire rendezvousLaunch s.toMachine (event a) s.mem s.pending none) :
    step rendezvousLaunch s (.agent a) (issue s a) := by
  unfold issue
  refine step.fire (l := rendezvousLaunch) (k:=fun _ => true) (values := [none]) (final := ⟨s.mem,s.history ++ [Occurrence.issued a (event a)],s.pending⟩) here ?_ ?_
  · intro x h; obtain rfl : x = event a := List.mem_singleton.mp h
    by_cases ha : a = actor <;> simp [event,ha,own]
  · refine .cons ?_ ?_ ?_ enabled (.nil _)
    · intro k p m h; by_cases ha : a = actor <;> simp [event,ha,Event.accesses,Bump.accesses] at h
    · intro k p m h; by_cases ha : a = actor <;> simp [event,ha,Event.accesses,Bump.accesses] at h
    · rintro (⟨o,ho,_⟩ | ⟨_,o,ho,_⟩) <;> rw [clear_] at ho <;> cases ho

def rendezvousStart := rendezvousLaunch.initial (DistState.single default)
private def turn (s : Config Bool) (a : Agent) := stage (issue (stage s a false) a) a true
private def good := turn (turn rendezvousStart actor) writer
private def bad := stage (turn rendezvousStart writer) actor false

private theorem oneTurn (s : Config Bool) (a : Agent) (here : s.pc a = some (.ready false))
    (clear_ : s.pending = []) (enabled : Fire rendezvousLaunch (stage s a false).toMachine (event a) s.mem s.pending none) :
    Run rendezvousLaunch s [.agent a,.agent a,.agent a] (turn s a) :=
  .cons (stageStep s a false here)
    (.cons (issueStep _ a (by simp [stage,rendezvousLaunch,Next.cursor]) clear_ enabled)
      (.cons (stageStep _ a true (by simp [issue])) (.nil _)))

private theorem publish (s : Config Bool) :
    Fire rendezvousLaunch (stage s writer false).toMachine (event writer) s.mem s.pending none := by
  change Fire _ _ ⟨writer,.bump ⟨.rendezvous 0,.set,1,.atomic .sys .release⟩,.noValue⟩ _ _ _
  exact Fire.bump _ _ 0 (by intro h; contradiction)

private theorem append {l : Launch P} (h : Run l s cs t) (k : Run l t ds u) :
    Run l s (cs ++ ds) u := by
  induction h with
  | nil => exact k
  | cons st _ ih => exact .cons st (ih k)

private theorem goodRun :
    Run rendezvousLaunch rendezvousStart [.agent actor,.agent actor,.agent actor,.agent writer,.agent writer,.agent writer] good := by
  have first := oneTurn rendezvousStart actor (by simp [rendezvousStart,rendezvousLaunch,Launch.initial]) rfl
    (by change Fire _ _ ⟨actor,.wait (.rendezvous 0) .eq 0 (.atomic .sys .acquire),.noValue⟩ _ _ _
        exact Fire.wait _ _ _ _ _ 0 rfl rfl)
  have second := oneTurn (turn rendezvousStart actor) writer
    (by simp [turn,stage,issue,rendezvousLaunch,Launch.initial,Next.cursor,Function.update,rendezvousStart,writer,actor]) rfl (publish _)
  exact append first second

private theorem goodComplete : Complete good := by
  refine ⟨fun a => ?_,by simp [good,turn,stage,issue,rendezvousStart,Launch.initial]⟩
  by_cases ha : a = actor <;> by_cases hw : a = writer <;>
    simp_all [good,turn,stage,issue,rendezvousStart,rendezvousLaunch,Launch.initial,Next.cursor,Function.update,writer,actor]

private theorem noRace : ¬ DataRace rendezvousLaunch good.history := by
  rintro ⟨i,j,x,y,p,k,k',m,m',_,hx,_,ax,_⟩
  have mem := List.mem_of_getElem? hx
  change x ∈ [.segment actor ∅ ∅,.issued actor (event actor),.segment actor ∅ ∅,
    .segment writer ∅ ∅,.issued writer (event writer),.segment writer ∅ ∅] at mem
  simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with rfl|rfl|rfl|rfl|rfl|rfl <;> cases k <;> cases m <;>
    simp [Occurrence.access,event,actor,writer,Event.accesses,Bump.accesses] at ax

private theorem badRun : Run rendezvousLaunch rendezvousStart [.agent writer,.agent writer,.agent writer,.agent actor] bad := by
  have first := oneTurn rendezvousStart writer (by simp [rendezvousStart,rendezvousLaunch,Launch.initial]) rfl (publish _)
  have last := stageStep (turn rendezvousStart writer) actor false
    (by simp [turn,stage,issue,rendezvousLaunch,Launch.initial,Next.cursor,Function.update,rendezvousStart,writer,actor])
  exact append first (.cons last (.nil _))

private theorem stuck {t : Config Bool} {c : Choice} : ¬ step rendezvousLaunch bad c t := by
  intro move
  have waitPC : bad.pc actor = some (.waiting (event actor) [] (fun _ => true)) := by
    simp [bad,stage,rendezvousLaunch,Next.cursor]
  have nonePC (a : Agent) (ne : a ≠ actor) : bad.pc a = none := by
    by_cases hw : a = writer <;>
      simp_all [bad,turn,stage,issue,rendezvousStart,rendezvousLaunch,Launch.initial,Next.cursor,Function.update]
  cases c with
  | agent a =>
    by_cases ha : a = actor
    · subst a
      apply step_not_enabled_of_blocked waitPC _ ⟨t,move⟩
      refine ⟨[],event actor,[],bad.toMachine,[],rfl,.nil _,?_,?_,?_⟩
      · intro k p m h; simp [event,Event.accesses] at h
      · intro k p m h; simp [event,Event.accesses] at h
      · exact .inr ⟨.rendezvous 0,.eq,0,_,1,rfl,rfl,by rfl,by simp [Cmp.holds]⟩
    · cases move <;> simp_all
  | delivery _ => cases move; simp_all [bad,stage,turn,issue,rendezvousStart,Launch.initial]

/-- Both CTAs can finish with the EQ-zero reader first. Publishing one first
leaves that same reader permanently blocked at its actual rendezvous wait. -/
theorem completion_without_prefix_progress :
    Completes rendezvousLaunch rendezvousStart.mem ∧ ¬ CanCompleteFromEveryPrefix rendezvousLaunch rendezvousStart.mem := by
  constructor
  · exact ⟨_,_,goodRun,goodComplete,noRace⟩
  · intro progress
    obtain ⟨cs,f,run,done_⟩ := progress _ _ badRun
    cases run with
    | nil => have h := done_.1 actor; simp [bad,stage,rendezvousLaunch,Next.cursor] at h
    | cons first _ => exact stuck first

#axiomsClean completion_without_prefix_progress
private def out : Addr := ⟨.global 0,"result",0⟩
/-- One launched CTA stores a natural one into its owned result cell. -/
def storeLaunch : Launch Unit where
  start a := if a = actor then some () else none
  program a := ⟨fun _ => ⟨a,fun s => some (s.putCell out (.of .nat 1)),fun _ => ∅,fun _ => {out}⟩,
    fun _ _ => .finish⟩
  symm := fun _ => false
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := putCellWrites

def stored (s : DistState) : Config Unit :=
  { mem := s.putCell out (.of .nat 1)
    pc := Function.update (storeLaunch.initial s).pc actor none
    history := [.segment actor ∅ {out}] }

private theorem storedStep (s : DistState) :
    step storeLaunch (storeLaunch.initial s) (.agent actor) (stored s) := by
  have move := step.segment (l := storeLaunch) (s := storeLaunch.initial s) (a := actor)
    (pc:=()) (by simp [Launch.initial,storeLaunch]) rfl rfl
    (by intro p h
        have : p = out := by simpa [storeLaunch] using h
        subst p; exact ⟨⟨trivial,Or.inl rfl⟩,notInFlight _ _ (by simp [Machine.trace,Launch.initial])⟩)
    (by rfl)
  exact move

private theorem allStored {s : DistState} {c f} (st : step storeLaunch (storeLaunch.initial s) c f) :
    f = stored s := by
  cases st with
  | @segment a pc seg mem atPC code owner free success =>
    have ha : a = actor := by by_contra ne; simp [Launch.initial,storeLaunch,ne] at atPC
    cases pc; rw [code] at success ⊢; rw [ha] at success ⊢
    change some (s.putCell out (.of .nat 1)) = some mem at success
    obtain rfl := Option.some.inj success
    rfl
  | @fire a h t k m vs atPC =>
    by_cases ha : a = actor <;> simp [Launch.initial,storeLaunch,ha] at atPC
  | deliver out_ => simp [Launch.initial] at out_

private theorem storedDone (s : DistState) : Complete (stored s) :=
  ⟨fun a => by by_cases ha : a = actor <;> simp [stored,Launch.initial,storeLaunch,Function.update,ha],by simp [stored]⟩
private theorem storedStuck {s : DistState} {c f} : ¬ step storeLaunch (stored s) c f := by
  intro st; have dead := (storedDone s).1; cases st <;> simp_all [stored]

/-- A physical store has one enabled CTA. The empty prefix extends by
one step and its only nonempty prefix is complete, with the stored one. -/
theorem store_progress (s : DistState) :
    CanCompleteFromEveryPrefix storeLaunch s ∧
      Run storeLaunch (storeLaunch.initial s) [.agent actor] (stored s) ∧
      (stored s).mem.cell out = .of .nat 1 := by
  refine ⟨?_,.cons (storedStep s) (.nil _),s.cell_putCell _ _⟩
  intro cs f run
  cases run with
  | nil => exact ⟨_,_,.cons (storedStep s) (.nil _),storedDone s⟩
  | cons first tail =>
    obtain rfl := allStored first
    cases tail with
    | nil => exact ⟨_,_,.nil _,storedDone s⟩
    | cons impossible _ => exact False.elim (storedStuck impossible)

/-- The committed store fixture starts with physical zero and ends with one. -/
theorem zero_to_one :
    let σ := (DistState.single default).putCell out (.of .nat 0)
    CanCompleteFromEveryPrefix storeLaunch σ ∧
      Run storeLaunch (storeLaunch.initial σ) [.agent actor] (stored σ) ∧
      σ.cell out = .of .nat 0 ∧ (stored σ).mem.cell out = .of .nat 1 := by
  let σ := (DistState.single default).putCell out (.of .nat 0)
  obtain ⟨live,run,one⟩ := store_progress σ
  exact ⟨live,run,DistState.cell_putCell ..,one⟩

#axiomsClean store_progress
#axiomsClean zero_to_one
end PrefixChoice

end VeriTile.Tests.Judgment
