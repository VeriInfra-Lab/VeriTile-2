/- #818 regression: `step` checks neither the roster nor the phase of a barrier
counter, although M2 says the scheduler checks both, and #1044 does not change
`step`. The roster and phase checks exist only as the `SoundLaunch.rosters`
obligation (`RosterDiscipline`) and the already-signed `RoundEdge`.

The launch has the two-member roster `[a, b]` on the NVSHMEM barrier counter
`.rendezvous 1`, with the events of `Shmem.Barrier.events`: an arrival is a
release `add 1`, and the round-`k` wait is `ge (k * 2)`. Member `b` runs the
barrier shape (arrive, wait). Member `a` is not barrier-shaped: it arrives
twice per round. On today's `step`, `a` passes its round-2 wait while `b` has
not arrived once, so two members of one roster are two rounds apart
(`lagTwoRounds`). Before #818 B every field of `SoundLaunch` held
(`sound_but_rosters`); the `rosters` field (R-b) now rejects the launch
(`not_sound`). R-c on its own rejects `early`, whose members wait for a
one-member threshold (`early_not_sound`). -/
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Roster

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

private theorem inv_step {L : Launch Nat}
    (emitsL : ∀ {x pc s h t k}, (L.program x).next pc s = .emitGroup h t k → t = [] ∧ h.actor = x)
    {s u : Config Nat} {ch : Choice} (inv : Inv s) (move : step L s ch u) : Inv u := by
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
        cases next : (L.program y).next pc s.mem with
        | finish => simp [next, Next.cursor] at atW
        | emitGroup h' t' k' =>
          simp [next, Next.cursor] at atW
          obtain ⟨rfl, rfl, rfl⟩ := atW
          obtain ⟨rfl, actor⟩ := emitsL next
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

private theorem inv_run {L : Launch Nat}
    (emitsL : ∀ {x pc s h t k}, (L.program x).next pc s = .emitGroup h t k → t = [] ∧ h.actor = x)
    {σ : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run L (L.initial σ) sched f) : Inv f := by
  have go : ∀ {s t : Config Nat} {cs}, Run L s cs t → Inv s → Inv t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (inv_step emitsL inv first)
  refine go run ⟨by simp [Launch.initial], fun x h t k atW => ?_⟩
  simp only [Launch.initial] at atW
  cases hs : L.start x <;> simp [hs] at atW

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
    have owners := (inv_run emits run).1
    rw [owners o ho x po, owners o' ho' x po']
    exact .inl (own x)
  uniqueThreadPath := by
    intro s sched f run o ho o' ho' cta g t oo oo' x y po po'
    have owners := (inv_run emits run).1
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

/-! ## The positive instance: both members barrier-shaped

Both members run `barrierShaped`. The launch is a `SoundLaunch`, including the
`rosters` field (`goodSound`), and in a reachable run the round-1 wait of `a`
fires on a count of 2 after both arrivals; there `SoundLaunch.no_lag` gives the
other member its arrival (`good_no_lag`). -/

def good (w : CellWrites) : Launch Nat := { launch w with program := barrierShaped }

/-- The `j`-th emission of a barrier-shaped member. -/
def scriptE (x : Agent) : Nat → Emission
  | 0 => arriveE x
  | 1 => waitE x 1
  | 2 => arriveE x
  | _ => waitE x 2

def script (x : Agent) : Trace := [0, 1, 2, 3].map fun j => (x, (scriptE x j).event)

private theorem nextShape (x : Agent) (j : Nat) (σ : DistState) :
    (barrierShaped x).next j σ =
      if j < 4 then .emitGroup (scriptE x j) [] (fun _ => j + 1) else .finish := by
  rcases j with _|_|_|_|j <;> simp [barrierShaped, scriptE]

private theorem goodEmits {w : CellWrites} {x : Agent} {pc : Nat} {s : DistState} {h : Emission}
    {t : List Emission} {k : List (Option VeriTile.Triton.MemCell) → Nat}
    (emitted : ((good w).program x).next pc s = .emitGroup h t k) : t = [] ∧ h.actor = x := by
  simp only [good, nextShape] at emitted
  split_ifs at emitted with lt
  · obtain ⟨rfl, rfl, -⟩ := emitted
    refine ⟨rfl, ?_⟩
    rcases pc with _|_|_|_|pc <;> rfl

private def Member (x : Agent) : Prop := x = a ∨ x = b

/-- Each member's entries are a prefix of its script, and its cursor matches. -/
private def GInv (s : Config Nat) : Prop :=
  s.pending = [] ∧ ∀ x, ∃ j, s.trace.filter (fun y => decide (y.1 = x)) = (script x).take j ∧
    ((Member x ∧ (s.pc x = some (.ready j) ∧ j ≤ 4 ∨
        j < 4 ∧ s.pc x = some (.waiting (scriptE x j) [] fun _ => j + 1) ∨
        j = 4 ∧ s.pc x = none)) ∨
      (¬ Member x ∧ j = 0 ∧ s.pc x = none))

private theorem script_snoc (x : Agent) {j : Nat} (lt : j < 4) :
    (script x).take j ++ [(x, (scriptE x j).event)] = (script x).take (j + 1) := by
  rcases j with _|_|_|_|j
  all_goals first | rfl | omega

private theorem trace_append (m : Machine) (o : Occurrence) (mem : DistState) (p : List Outstanding) :
    Machine.trace ⟨mem, m.history ++ [o], p⟩ = m.trace ++ o.event?.toList := by
  simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
  cases o.event? <;> rfl

private theorem ginv_step {w : CellWrites} {s u : Config Nat} {ch : Choice}
    (inv : GInv s) (move : step (good w) s ch u) : GInv u := by
  obtain ⟨pend, each⟩ := inv
  cases move with
  | @segment y pc seg mem atPC code owner access success =>
    refine ⟨pend, fun x => ?_⟩
    obtain ⟨j, tr, shape⟩ := each x
    refine ⟨j, ?_, ?_⟩
    · simpa [Machine.trace, Occurrence.event?] using tr
    · by_cases hx : x = y
      · subst hx
        simp only [Function.update_self]
        rcases shape with ⟨mx, (⟨ready, le⟩ | ⟨_, waiting⟩ | ⟨_, done⟩)⟩ | ⟨_, _, none⟩
        · rw [atPC] at ready; cases ready
          refine .inl ⟨mx, ?_⟩
          simp only [good, nextShape]
          split_ifs with lt
          · exact .inr (.inl ⟨lt, rfl⟩)
          · exact .inr (.inr ⟨by omega, rfl⟩)
        · rw [atPC] at waiting; cases waiting
        · rw [atPC] at done; cases done
        · rw [atPC] at none; cases none
      · simpa [Function.update_of_ne hx] using shape
  | @fire y h t k final values atPC owned events =>
    obtain ⟨j, tr, shape⟩ := each y
    have hy : j < 4 ∧ h = scriptE y j ∧ t = [] ∧ k = fun _ => j + 1 := by
      rcases shape with ⟨_, (⟨ready, -⟩ | ⟨lt, waiting⟩ | ⟨_, done⟩)⟩ | ⟨_, _, none⟩
      · rw [atPC] at ready; cases ready
      · rw [atPC] at waiting; cases waiting; exact ⟨lt, rfl, rfl, rfl⟩
      · rw [atPC] at done; cases done
      · rw [atPC] at none; cases none
    obtain ⟨lt, rfl, rfl, rfl⟩ := hy
    -- a single bump or wait: the history gains one entry, nothing is pending
    obtain ⟨mem, hist, pend', -⟩ : ∃ mem, final.history = s.history ++ [.issued y (scriptE y j)] ∧
        final.pending = s.pending ∧ final.mem = mem := by
      cases events with
      | cons _ _ _ fire rest =>
        cases rest
        refine ⟨_, rfl, ?_, rfl⟩
        rcases j with _|_|_|_|j <;> (try omega) <;> cases fire <;> rfl
    have actor : (scriptE y j).actor = y := by rcases j with _|_|_|_|j <;> rfl
    have trF : final.trace = s.trace ++ [(y, (scriptE y j).event)] := by
      simp only [Machine.trace, hist, List.filterMap_append, List.filterMap_cons,
        List.filterMap_nil, Occurrence.event?, actor]
    refine ⟨pend'.trans pend, fun x => ?_⟩
    by_cases hx : x = y
    · subst hx
      refine ⟨j + 1, ?_, ?_⟩
      · show final.trace.filter _ = _
        rw [trF, List.filter_append, tr, ← script_snoc x lt]; simp
      · rcases shape with ⟨mx, -⟩ | ⟨_, rfl, none⟩
        · exact .inl ⟨mx, .inl ⟨by simp, by omega⟩⟩
        · rw [atPC] at none; cases none
    · obtain ⟨i, tri, shapei⟩ := each x
      refine ⟨i, ?_, ?_⟩
      · show final.trace.filter _ = _
        rw [trF, List.filter_append, tri]; simp [Ne.symm hx]
      · simpa [Function.update_of_ne hx] using shapei
  | @deliver pre post o =>
    rename_i outstanding _ _ _ _ _ _
    rw [pend] at outstanding; simp at outstanding

private theorem ginv_run {w : CellWrites} {σ : DistState} {sched : Schedule} {f : Config Nat}
    (run : Run (good w) ((good w).initial σ) sched f) : GInv f := by
  have go : ∀ {s t : Config Nat} {cs}, Run (good w) s cs t → GInv s → GInv t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (ginv_step inv first)
  refine go run ⟨rfl, fun x => ⟨0, by simp [Launch.initial, Machine.trace], ?_⟩⟩
  by_cases hx : Member x
  · exact .inl ⟨hx, .inl ⟨by rcases hx with rfl | rfl <;> simp [Launch.initial, good, launch], by omega⟩⟩
  · refine .inr ⟨hx, rfl, ?_⟩
    simp only [Member, not_or] at hx
    simp [Launch.initial, good, launch, hx.1, hx.2]

/-- R-a, R-b and R-c hold on the whole script of a member. -/
private theorem scriptOK (w : CellWrites) {x : Agent} (hx : Member x) :
    RosterDiscipline (good w) (script x) := by
  intro pre y post e d barrier
  have roster : (good w).roster d = if d = c then some members else none := rfl
  rcases pre with _ | ⟨p0, _ | ⟨p1, _ | ⟨p2, _ | ⟨p3, _ | ⟨p4, pre⟩⟩⟩⟩⟩ <;>
    simp only [script, List.map_cons, List.map_nil, List.nil_append, List.cons_append,
      List.cons.injEq, reduceCtorEq, and_false, false_and] at e <;>
    (repeat' (first | (obtain ⟨e1, e⟩ := e; subst e1) | subst e)) <;>
    (constructor
     · intro bm hb hc
       simp only [scriptE, arriveE, waitE, Event.bump?, Option.some.injEq, reduceCtorEq] at hb
       all_goals
         subst hb hc
         refine ⟨members, .shmem .release, by simp [roster], by decide, rfl, by simpa [members] using hx, rfl, ?_⟩
         simp [Trace.arrivals, scriptE, arriveE, waitE, Event.bump?, members, c]
     · intro cmp n m ms hw hr
       simp only [scriptE, arriveE, waitE, Event.wait.injEq, reduceCtorEq] at hw
       all_goals
         obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
         simp only [roster, if_true, Option.some.injEq] at hr
         subst hr
         refine ⟨by simpa [members] using hx, rfl, ?_, ?_⟩ <;>
           simp [Trace.arrivals, scriptE, arriveE, waitE, Event.bump?, members, c])

theorem goodSound (w : CellWrites) : SoundLaunch (good w) where
  localNext := fun _ _ _ _ _ _ => by simp [good, nextShape]
  footprints := fun x _ => by simpa [good, barrierShaped] using emptySound x
  pidLength := by
    intro x cta started isCta
    simp only [good, launch] at started
    by_cases hx : x = a
    · subst hx; cases isCta; rfl
    · by_cases hy : x = b
      · subst hy; cases isCta; rfl
      · simp [hx, hy] at started
  groups := by
    intro x pc s h t k emitted
    obtain ⟨rfl, actor⟩ := goodEmits emitted
    exact ⟨.inl rfl, by simpa [actor] using own x⟩
  nestedPath := by
    intro s sched f run o ho o' ho' x po po'
    have owners := (inv_run goodEmits run).1
    rw [owners o ho x po, owners o' ho' x po']
    exact .inl (own x)
  uniqueThreadPath := by
    intro s sched f run o ho o' ho' cta g t oo oo' x y po po'
    have owners := (inv_run goodEmits run).1
    rw [owners o ho x po] at oo; rw [owners o' ho' y po'] at oo'
    rw [oo, oo']
  rosters := by
    intro s sched f run
    obtain ⟨-, each⟩ := ginv_run run
    refine RosterDiscipline.of_actors fun x => ?_
    obtain ⟨j, tr, shape⟩ := each x
    rw [tr]
    rcases shape with ⟨mx, -⟩ | ⟨-, rfl, -⟩
    · exact (scriptOK w mx).of_prefix (List.take_prefix _ _)
    · intro pre y post e; simp at e

private theorem goodSeg {w : CellWrites} {s : Config Nat} {x : Agent} {pc : Nat}
    (atPC : s.pc x = some (.ready pc)) :
    step (good w) s (.agent x) { s with
      history := s.history ++ [seg x]
      pc := Function.update s.pc x (((barrierShaped x).next pc s.mem).cursor) } :=
  step.segment (seg := emptySegment x) atPC (by simp [good, barrierShaped]) rfl
    (by simp [emptySegment]) rfl

private theorem goodFire {w : CellWrites} {s : Config Nat} {x : Agent} {e : Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Nat} {v : Option VeriTile.Triton.MemCell}
    (atPC : s.pc x = some (.waiting e [] k)) (owned : e.actor = x)
    (noAccess : e.event.accesses = []) (fence : ¬ PendingFence s.toMachine e)
    (fire : Fire (good w) s.toMachine e s.mem s.pending v) :
    step (good w) s (.agent x) { s with
      history := s.history ++ [.issued x e]
      pc := Function.update s.pc x (some (.ready (k [v]))) } := by
  have g : FireGroup (good w) x s.toMachine [e]
      ⟨s.mem, s.history ++ [.issued x e], s.pending⟩ [v] :=
    .cons (fun _ _ _ mem => by simp [noAccess] at mem)
      (fun _ _ _ mem => by simp [noAccess] at mem) fence fire (.nil _)
  exact step.fire atPC (fun y hy => by simp at hy; subst hy; rw [owned]; exact own x) g

local macro "good_simp" : tactic => `(tactic| simp [Machine.count?, Machine.trace, Counter.value, Occurrence.event?, Event.bump?, arriveE, waitE, seg, c, Launch.initialCount, good, launch, members, Launch.initial, SignalOp.apply, Cmp.holds, Function.update, barrierShaped, Next.cursor, a, b, PendingFence])

set_option linter.unusedSimpArgs false in
/-- A reachable run of the good launch: both members arrive, then `a` passes its
round-1 wait (`ge 2`) on the count 2. -/
theorem goodRun (w : CellWrites) (σ : DistState) :
    ∃ sched final, Run (good w) ((good w).initial σ) sched final ∧
      final.trace = [(a, (arriveE a).event), (b, (arriveE b).event)] ++
        (a, (waitE a 1).event) :: [] := by
  refine ⟨[.agent a, .agent a, .agent b, .agent b, .agent a, .agent a], ?final, ?run, ?trace⟩
  case run =>
    apply Run.cons (goodSeg (x := a) (pc := 0) (by good_simp))
    apply Run.cons (goodFire (x := a) (e := arriveE a) (k := fun _ => 1) (by good_simp) rfl rfl
      (by good_simp) (.bump _ _ 0 (fun _ => by good_simp)))
    apply Run.cons (goodSeg (x := b) (pc := 0) (by good_simp))
    apply Run.cons (goodFire (x := b) (e := arriveE b) (k := fun _ => 1) (by good_simp) rfl rfl
      (by good_simp) (.bump _ _ 1 (fun _ => by good_simp)))
    apply Run.cons (goodSeg (x := a) (pc := 1) (by good_simp))
    apply Run.cons (goodFire (x := a) (e := waitE a 1) (k := fun _ => 2) (by good_simp) rfl rfl
      (by good_simp) (.wait _ _ _ _ _ 2 (by good_simp) (by good_simp)))
    exact .nil _
  case trace => rfl

/-- #818 B, non-vacuous: in a reachable run of a `SoundLaunch` the round-1 wait of
`a` fires, and `SoundLaunch.no_lag` gives every member at least one arrival. -/
theorem good_no_lag (w : CellWrites) (σ : DistState) :
    ∃ sched final pre post, Run (good w) ((good w).initial σ) sched final ∧
      final.trace = pre ++ (a, (waitE a 1).event) :: post ∧
      ∀ y ∈ members, 1 ≤ Trace.arrivals pre y c := by
  obtain ⟨sched, final, run, tr⟩ := goodRun w σ
  refine ⟨sched, final, _, _, run, tr, fun y hy => ?_⟩
  have lag := (goodSound w).no_lag run (c := c) trivial (members := members) rfl _ a .ge 2
    (.shmem .acquire) [] tr y hy
  have one : Trace.arrivals [(a, (arriveE a).event), (b, (arriveE b).event)] a c = 1 := by decide
  exact one ▸ lag

/-! ## R-c on its own

`early` keeps the roster `[a, b]` and the arrive-then-wait shape, but each member
waits `ge 1` for round 1: the threshold of a one-member roster. Membership, the
`ge` comparison and the preceding arrival all hold, so only R-c (the threshold
`k * |roster|`) rejects the reachable run in which `a` passes round 1 before `b`
arrives. -/

def earlyWaitE (x : Agent) : Emission := ⟨x, .wait c .ge 1 (.shmem .acquire), .noValue⟩

def earlyShaped (x : Agent) : AgentProgram Nat :=
  ⟨fun _ => emptySegment x, fun pc _ => match pc with
    | 0 => .emitGroup (arriveE x) [] (fun _ => 1)
    | 1 => .emitGroup (earlyWaitE x) [] (fun _ => 2)
    | _ => .finish⟩

def early (w : CellWrites) : Launch Nat := { launch w with program := earlyShaped }

private theorem earlySeg {w : CellWrites} {s : Config Nat} {x : Agent} {pc : Nat}
    (atPC : s.pc x = some (.ready pc)) :
    step (early w) s (.agent x) { s with
      history := s.history ++ [seg x]
      pc := Function.update s.pc x (((earlyShaped x).next pc s.mem).cursor) } :=
  step.segment (seg := emptySegment x) atPC (by simp [early, earlyShaped]) rfl
    (by simp [emptySegment]) rfl

private theorem earlyFire {w : CellWrites} {s : Config Nat} {x : Agent} {e : Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Nat} {v : Option VeriTile.Triton.MemCell}
    (atPC : s.pc x = some (.waiting e [] k)) (owned : e.actor = x)
    (noAccess : e.event.accesses = []) (fence : ¬ PendingFence s.toMachine e)
    (fire : Fire (early w) s.toMachine e s.mem s.pending v) :
    step (early w) s (.agent x) { s with
      history := s.history ++ [.issued x e]
      pc := Function.update s.pc x (some (.ready (k [v]))) } := by
  have g : FireGroup (early w) x s.toMachine [e]
      ⟨s.mem, s.history ++ [.issued x e], s.pending⟩ [v] :=
    .cons (fun _ _ _ mem => by simp [noAccess] at mem)
      (fun _ _ _ mem => by simp [noAccess] at mem) fence fire (.nil _)
  exact step.fire atPC (fun y hy => by simp at hy; subst hy; rw [owned]; exact own x) g

set_option linter.unusedSimpArgs false in
/-- `a` arrives and passes its `ge 1` wait on the count 1; `b` has not arrived. -/
theorem earlyRun (w : CellWrites) (σ : DistState) :
    ∃ sched final, Run (early w) ((early w).initial σ) sched final ∧
      final.trace = [(a, (arriveE a).event)] ++ (a, (earlyWaitE a).event) :: [] := by
  refine ⟨[.agent a, .agent a, .agent a, .agent a], ?final, ?run, ?trace⟩
  case run =>
    apply Run.cons (earlySeg (x := a) (pc := 0) ?_)
    apply Run.cons (earlyFire (x := a) (e := arriveE a) (k := fun _ => 1) ?_ rfl rfl ?_
      (.bump _ _ 0 (fun _ => ?_)))
    apply Run.cons (earlySeg (x := a) (pc := 1) ?_)
    apply Run.cons (earlyFire (x := a) (e := earlyWaitE a) (k := fun _ => 2) ?_ rfl rfl ?_
      (.wait _ _ _ _ _ 1 ?_ ?_))
    exact .nil _
    all_goals simp [Machine.count?, Machine.trace, Counter.value, Occurrence.event?,
      Event.bump?, arriveE, earlyWaitE, seg, c, Launch.initialCount, early, launch, members,
      Launch.initial, SignalOp.apply, Cmp.holds, Function.update, earlyShaped, Next.cursor, a, b,
      PendingFence]
  case trace => rfl

/-- At the wait of `a`, R-a and the `ge` and arrival conditions hold; only R-c fails. -/
theorem early_only_rc :
    a ∈ members ∧ 0 < Trace.arrivals [(a, (arriveE a).event)] a c ∧
      1 ≠ Trace.arrivals [(a, (arriveE a).event)] a c * members.length := by
  decide

/-- R-c rejects the trace of `earlyRun`. -/
theorem early_not_rosters (w : CellWrites) :
    ¬ RosterDiscipline (early w) [(a, (arriveE a).event), (a, (earlyWaitE a).event)] := by
  intro disc
  have h := (disc [(a, (arriveE a).event)] (a, (earlyWaitE a).event) [] rfl c trivial).2
    .ge 1 (.shmem .acquire) members rfl (by simp [early, launch])
  exact early_only_rc.2.2 h.2.2.2

/-- #818 B, R-c on its own: `early` is not a `SoundLaunch`. -/
theorem early_not_sound (w : CellWrites) (σ : DistState) : ¬ SoundLaunch (early w) := by
  intro sound
  obtain ⟨sched, final, run, tr⟩ := earlyRun w σ
  have d := sound.rosters _ _ _ run
  rw [tr] at d
  exact early_not_rosters w d

#axiomsClean sound_but_rosters
#axiomsClean not_sound
#axiomsClean lagTwoRounds
#axiomsClean goodSound
#axiomsClean good_no_lag
#axiomsClean early_not_sound

end VeriTile.Tests.RosterPhaseLag
