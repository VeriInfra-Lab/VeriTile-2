/- #818 regression: `step` and `SoundLaunch` check neither the roster nor the
phase of a barrier counter, although M2 says the scheduler checks both.

The launch has the two-member roster `[a, b]` on the NVSHMEM barrier counter
`.rendezvous 1`, with the events of `Shmem.Barrier.events`: an arrival is a
release `add 1`, and the round-`k` wait is `ge (k * 2)`. Member `b` runs the
barrier shape (arrive, wait). Member `a` is not barrier-shaped: it arrives
twice per round. On today's `step`, `a` passes its round-2 wait while `b` has
not arrived once, so two members of one roster are two rounds apart
(`lagTwoRounds`). Before #818 B every field of `SoundLaunch` held
(`sound_but_rosters`); the `rosters` field (R-b) now rejects the launch
(`not_sound`). -/
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.RosterPhaseLag
open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (emptySegment emptySound own)

def a : Agent := .cta ⟨0, [0]⟩
def b : Agent := .cta ⟨1, [0]⟩
def c : Counter := .rendezvous 1
def members : List Agent := [a, b]

def arriveE (x : Agent) : Emission := ⟨x, .bump ⟨c, .add, 1, .shmem .release⟩, .noValue⟩
def waitE (x : Agent) (k : Nat) : Emission :=
  ⟨x, .wait c .ge (k * members.length) (.shmem .acquire), .noValue⟩

/-- Not barrier-shaped: two arrivals per round, then the round's wait, for two rounds. -/
def doubleArrival (x : Agent) : AgentProgram Nat :=
  ⟨fun _ => emptySegment x, fun pc _ => match pc with
    | 0 => .emitGroup (arriveE x) [] (fun _ => 1)
    | 1 => .emitGroup (arriveE x) [] (fun _ => 2)
    | 2 => .emitGroup (waitE x 1) [] (fun _ => 3)
    | 3 => .emitGroup (arriveE x) [] (fun _ => 4)
    | 4 => .emitGroup (arriveE x) [] (fun _ => 5)
    | 5 => .emitGroup (waitE x 2) [] (fun _ => 6)
    | _ => .finish⟩

/-- The barrier shape: arrive, then wait, for two rounds. -/
def barrierShaped (x : Agent) : AgentProgram Nat :=
  ⟨fun _ => emptySegment x, fun pc _ => match pc with
    | 0 => .emitGroup (arriveE x) [] (fun _ => 1)
    | 1 => .emitGroup (waitE x 1) [] (fun _ => 2)
    | 2 => .emitGroup (arriveE x) [] (fun _ => 3)
    | 3 => .emitGroup (waitE x 2) [] (fun _ => 4)
    | _ => .finish⟩

def launch (w : CellWrites) : Launch Nat where
  program x := if x = a then doubleArrival x else barrierShaped x
  start x := if x = a ∨ x = b then some 0 else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster x := if x = c then some members else none
  cells := w

def seg (x : Agent) : Occurrence := .segment x ∅ ∅
def arrived (x : Agent) : Occurrence := .issued x (arriveE x)
def waited (x : Agent) (k : Nat) : Occurrence := .issued x (waitE x k)

/-- The history of `a` running alone through its round-2 wait. -/
def H : History :=
  [seg a, arrived a, seg a, arrived a, seg a, waited a 1,
   seg a, arrived a, seg a, arrived a, seg a, waited a 2]

/-- Arrivals of `x` on the barrier counter in a history. -/
def arrivals (h : History) (x : Agent) : Nat :=
  (h.filterMap Occurrence.event?).countP (fun e => decide (e = (x, (arriveE x).event)))

private theorem segStep {w : CellWrites} {s : Config Nat} {pc : Nat}
    (atPC : s.pc a = some (.ready pc)) :
    step (launch w) s (.agent a) { s with
      history := s.history ++ [seg a]
      pc := Function.update s.pc a (((doubleArrival a).next pc s.mem).cursor) } :=
  step.segment (seg := emptySegment a) (by simpa [launch] using atPC)
    (by simp [launch, doubleArrival]) rfl (by simp [emptySegment]) rfl

private theorem fireOne {w : CellWrites} {s : Config Nat} {x : Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Nat} {v : Option VeriTile.Triton.MemCell}
    (atPC : s.pc a = some (.waiting x [] k)) (owned : x.actor = a)
    (noAccess : x.event.accesses = []) (fence : ¬ PendingFence s.toMachine x)
    (fire : Fire (launch w) s.toMachine x s.mem s.pending v) :
    step (launch w) s (.agent a) { s with
      history := s.history ++ [.issued a x]
      pc := Function.update s.pc a (some (.ready (k [v]))) } := by
  have g : FireGroup (launch w) a s.toMachine [x]
      ⟨s.mem, s.history ++ [.issued a x], s.pending⟩ [v] :=
    .cons (fun _ _ _ mem => by simp [noAccess] at mem)
      (fun _ _ _ mem => by simp [noAccess] at mem) fence fire (.nil _)
  exact step.fire atPC (by simp [owned, Agent.within, a, Agent.cta?]) g

/-- The counter reads and thresholds of the run below. -/
local macro "count_simp" : tactic => `(tactic| simp [Machine.count?, Machine.trace, Counter.value, Occurrence.event?, Event.bump?, arriveE, waitE, seg, c, Launch.initialCount, launch, members, Launch.initial, SignalOp.apply, Cmp.holds])

set_option linter.unusedSimpArgs false in
/-- `a` running alone reaches `H`, with `b` still at its start. -/
theorem reachH (w : CellWrites) (σ : DistState) :
    ∃ sched final, Run (launch w) ((launch w).initial σ) sched final ∧
      final.history = H ∧ final.pc b = some (.ready 0) := by
  refine ⟨List.replicate 12 (.agent a), ?final, ?run, ?hist, ?idle⟩
  case run =>
    apply Run.cons (segStep (pc := 0) (by simp [Launch.initial, launch, a, b]))
    apply Run.cons (fireOne (x := arriveE a) (k := fun _ => 1)
        (by simp [Function.update, doubleArrival, Next.cursor]) rfl rfl
        (by simp [PendingFence, Launch.initial]) (.bump _ _ 0 (fun _ => by count_simp)))
    apply Run.cons (segStep (pc := 1) (by simp [Function.update]))
    apply Run.cons (fireOne (x := arriveE a) (k := fun _ => 2)
        (by simp [Function.update, doubleArrival, Next.cursor]) rfl rfl
        (by simp [PendingFence, Launch.initial]) (.bump _ _ 1 (fun _ => by count_simp)))
    apply Run.cons (segStep (pc := 2) (by simp [Function.update]))
    apply Run.cons (fireOne (x := waitE a 1) (k := fun _ => 3)
        (by simp [Function.update, doubleArrival, Next.cursor]) rfl rfl
        (by simp [PendingFence, Launch.initial]) (.wait _ _ _ _ _ 2 (by count_simp) (by count_simp)))
    apply Run.cons (segStep (pc := 3) (by simp [Function.update]))
    apply Run.cons (fireOne (x := arriveE a) (k := fun _ => 4)
        (by simp [Function.update, doubleArrival, Next.cursor]) rfl rfl
        (by simp [PendingFence, Launch.initial]) (.bump _ _ 2 (fun _ => by count_simp)))
    apply Run.cons (segStep (pc := 4) (by simp [Function.update]))
    apply Run.cons (fireOne (x := arriveE a) (k := fun _ => 5)
        (by simp [Function.update, doubleArrival, Next.cursor]) rfl rfl
        (by simp [PendingFence, Launch.initial]) (.bump _ _ 3 (fun _ => by count_simp)))
    apply Run.cons (segStep (pc := 5) (by simp [Function.update]))
    apply Run.cons (fireOne (x := waitE a 2) (k := fun _ => 6)
        (by simp [Function.update, doubleArrival, Next.cursor]) rfl rfl
        (by simp [PendingFence, Launch.initial]) (.wait _ _ _ _ _ 4 (by count_simp) (by count_simp)))
    exact .nil _
  case hist => rfl
  case idle => simp [Function.update, Launch.initial, launch, a, b]

/-- In `H`, `a` has passed its round-2 wait (threshold `2 * |roster|`) and `b`
has not arrived once. -/
theorem H_lag : waited a 2 ∈ H ∧ arrivals H b = 0 := ⟨by simp [H], by decide⟩

/-! ## The launch is a `SoundLaunch` -/

/-- Every group of every program is one emission whose actor is the program's agent. -/
private theorem emits {w : CellWrites} {x : Agent} {pc : Nat} {s : DistState} {h : Emission}
    {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Nat}
    (emitted : ((launch w).program x).next pc s = .emitGroup h t k) : t = [] ∧ h.actor = x := by
  by_cases hx : x = a
  · subst hx
    simp only [launch, if_true, doubleArrival] at emitted
    rcases pc with _|_|_|_|_|_|pc <;> simp at emitted <;>
      obtain ⟨rfl, rfl, _⟩ := emitted <;> exact ⟨rfl, rfl⟩
  · simp only [launch, hx, if_false, barrierShaped] at emitted
    rcases pc with _|_|_|_|pc <;> simp at emitted <;>
      obtain ⟨rfl, rfl, _⟩ := emitted <;> exact ⟨rfl, rfl⟩

private theorem fireGroup_history {l : Launch P} {p : Agent} {m final : Machine}
    {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l p m es final vs) : final.history = m.history ++ es.map (.issued p) := by
  induction g with
  | nil => simp
  | cons _ _ _ _ _ ih => simp [ih]

/-- Every program occurrence is owned by its program, and every pending group
is issued by its program's agent. -/
private def Inv (s : Config Nat) : Prop :=
  (∀ o ∈ s.history, ∀ x, o.program? = some x → o.owner = x) ∧
  ∀ x h t k, s.pc x = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = x

private theorem inv_step {w : CellWrites} {s u : Config Nat} {ch : Choice}
    (inv : Inv s) (move : step (launch w) s ch u) : Inv u := by
  obtain ⟨owners, actors⟩ := inv
  cases move with
  | @segment x pc seg mem atPC code owner _ _ =>
    refine ⟨fun o ho y py => ?_, fun y h t k atW e he => ?_⟩
    · simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact owners o ho y py
      · simp [Occurrence.program?] at py; simp [Occurrence.owner, py]
    · by_cases hy : y = x
      · subst hy
        simp only [Function.update_self] at atW
        cases next : ((launch w).program y).next pc s.mem with
        | finish => simp [next, Next.cursor] at atW
        | emitGroup h' t' k' =>
          simp [next, Next.cursor] at atW
          obtain ⟨rfl, rfl, rfl⟩ := atW
          obtain ⟨rfl, actor⟩ := emits next
          simp at he; subst he; exact actor
      · simp only [Function.update_of_ne hy] at atW
        exact actors y h t k atW e he
  | @fire x h t k final values atPC owned events =>
    refine ⟨fun o ho y py => ?_, fun y h' t' k' atW e he => ?_⟩
    · change o ∈ final.history at ho
      rw [fireGroup_history events] at ho
      simp only [List.mem_append, List.mem_map] at ho
      rcases ho with ho | ⟨e, he, rfl⟩
      · exact owners o ho y py
      · simp [Occurrence.program?] at py; subst py
        exact actors x h t k atPC e he
    · by_cases hy : y = x
      · subst hy; simp at atW
      · simp only [Function.update_of_ne hy] at atW
        exact actors y h' t' k' atW e he
  | deliver =>
    refine ⟨fun o ho y py => ?_, actors⟩
    simp only [List.mem_append, List.mem_singleton] at ho
    rcases ho with ho | rfl
    · exact owners o ho y py
    · simp [Occurrence.program?] at py

private theorem inv_run {w : CellWrites} {σ : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (launch w) ((launch w).initial σ) sched f) : Inv f := by
  have go : ∀ {s t : Config Nat} {cs}, Run (launch w) s cs t → Inv s → Inv t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv_step inv first)
  refine go run ⟨by simp [Launch.initial], fun x h t k atW => ?_⟩
  simp only [Launch.initial] at atW
  cases hs : (launch w).start x <;> simp [hs] at atW

/-- Every field of `SoundLaunch` other than `rosters` holds: before #818 B the
launch was a `SoundLaunch`. -/
theorem sound_but_rosters (w : CellWrites)
    (rosters : ∀ s sched f, Run (launch w) ((launch w).initial s) sched f →
      RosterDiscipline (launch w) f.trace) : SoundLaunch (launch w) where
  localNext := by
    intro x pc σ τ _ _
    by_cases hx : x = a <;> simp [launch, hx, doubleArrival, barrierShaped]
  footprints := by
    intro x pc
    by_cases hx : x = a <;> simp [launch, hx, doubleArrival, barrierShaped] <;> exact emptySound _
  pidLength := by
    intro x cta started isCta
    simp only [launch] at started
    by_cases hx : x = a
    · subst hx; cases isCta; rfl
    · by_cases hy : x = b
      · subst hy; cases isCta; rfl
      · simp [hx, hy] at started
  groups := by
    intro x pc s h t k emitted
    obtain ⟨rfl, actor⟩ := emits emitted
    exact ⟨.inl rfl, by simpa [actor] using own x⟩
  nestedPath := by
    intro s sched f run o ho o' ho' x po po'
    have owners := (inv_run run).1
    rw [owners o ho x po, owners o' ho' x po']
    exact .inl (own x)
  uniqueThreadPath := by
    intro s sched f run o ho o' ho' cta g t oo oo' x y po po'
    have owners := (inv_run run).1
    rw [owners o ho x po] at oo; rw [owners o' ho' y po'] at oo'
    rw [oo, oo']
  rosters := rosters

/-- R-b rejects the trace of `H`: the second arrival of `a` comes before its
round-1 wait. -/
theorem not_rosters (w : CellWrites) :
    ¬ RosterDiscipline (launch w) (H.filterMap Occurrence.event?) := by
  intro disc
  obtain ⟨members, m, r, -, -, -, -, after⟩ :=
    (disc [(a, (arriveE a).event)] (a, (arriveE a).event)
      [(a, (waitE a 1).event), (a, (arriveE a).event), (a, (arriveE a).event), (a, (waitE a 2).event)]
      rfl c trivial).1 ⟨c, .add, 1, .shmem .release⟩ rfl rfl
  simp only [launch, if_true, Option.some.injEq] at r
  subst r
  rcases after with h | ⟨m', h⟩ <;>
    simp [Trace.arrivals, arriveE, waitE, Event.bump?, c, members] at h

/-- #818 B: the witness launch is not a `SoundLaunch`. The state `σ` only
supplies the start of the rejected run. -/
theorem not_sound (w : CellWrites) (σ : DistState) : ¬ SoundLaunch (launch w) := by
  intro sound
  obtain ⟨sched, final, run, hist, -⟩ := reachH w σ
  have d := sound.rosters _ _ _ run
  simp only [Machine.trace, hist] at d
  exact not_rosters w d

/-- #818 regression. `step` still reaches a configuration in which one roster
member has passed its round-2 wait while another member of the same roster has
made no arrival and is still at its start. Before #818 B the launch was a
`SoundLaunch` (`sound_but_rosters`); the `rosters` field now rejects it. -/
theorem lagTwoRounds (w : CellWrites) (σ : DistState) :
    ¬ SoundLaunch (launch w) ∧ (launch w).roster c = some [a, b] ∧
    ∃ sched final, Run (launch w) ((launch w).initial σ) sched final ∧
      waited a 2 ∈ final.history ∧ arrivals final.history b = 0 ∧
      final.pc b = some (.ready 0) := by
  obtain ⟨sched, final, run, hist, idle⟩ := reachH w σ
  exact ⟨not_sound w σ, by simp [launch, members],
    sched, final, run, hist ▸ H_lag.1, hist ▸ H_lag.2, idle⟩

#axiomsClean sound_but_rosters
#axiomsClean not_sound
#axiomsClean lagTwoRounds

end VeriTile.Tests.RosterPhaseLag
