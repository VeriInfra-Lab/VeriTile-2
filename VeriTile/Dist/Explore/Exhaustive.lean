/- C-I2.1 (#140). Exhaustive explorer for small instances of the S4 execution (#48).

`Explorable.moves` lists the moves of a configuration of a `Launch` and `leaves` runs
them depth first. Both work on the signed `Config` and decide the premises of
`step.segment` and `step.fire`, so every listed move is a `step` (`moves_sound`) and
every reported schedule is a `Run` (`leaves_sound`). The moves interleave only where
`step` does: at a segment or at an event group of one agent.

Fragment: configurations without pending transfers, without an initiation in the
trace and without an initiation in a waiting group (`supported`). There every `step` is
listed (`moves_complete`), so a leaf that reports no move admits no `step`, and if no
leaf is `unsupported` or `cutoff`, every complete `Run` is a `complete` leaf
(`leaves_complete`). Delivery of transfers is outside this ticket: such a configuration
is reported as `unsupported`, not dropped. One optional reduction (`choose` with
`reduce`, marked `reduced` in the report) follows only the first invisible move; it is
sound, but that it keeps every final state is not proved (it would need
`step_comm_choices` / `step_diamond_choices`, proposed for #51 in PR #1326 and not merged). -/
import VeriTile.Dist.Exec
import Lean.Data.Json

namespace VeriTile.Dist.Explore
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open private bumpMem from VeriTile.Dist.Exec

variable {P : Type}

instance (c : Cmp) (v n : Nat) : Decidable (c.holds v n) := by
  cases c <;> simp only [Cmp.holds] <;> infer_instance

/-- What `step` needs beyond the launch: the agents that can hold a cursor, and the
exact footprint of every segment as a list. -/
structure Explorable (l : Launch P) where
  agents : List Agent
  starts : ∀ a, (l.start a).isSome → a ∈ agents
  footprint : Agent → P → DistState → List Addr
  footprint_iff : ∀ a pc σ p,
    p ∈ ((l.program a).segment pc).reads σ ∪ ((l.program a).segment pc).writes σ ↔
      p ∈ footprint a pc σ

def initiates : Event → Bool
  | .initiate _ => true
  | _ => false

/-- `Machine.count?` with the same body, computable. -/
def countC (l : Launch P) (s : Machine) : Counter → Option Nat
  | .word p => (s.mem.cell p).readAs .nat
  | c => some (Counter.value l.initialCount s.trace c)

theorem countC_eq (l : Launch P) (s : Machine) (c : Counter) :
    countC l s c = s.count? l.initialCount c := by
  cases c <;> rfl

/-- The memory and returned value of `Fire`, or none when no rule applies (a blocked
wait, wrong data, an initiation or a completion). -/
def fireC (l : Launch P) (s : Machine) (x : Emission) : Option (DistState × Option MemCell) :=
  match x.event, x.data with
  | .access .load p _, .noValue => some (s.mem, some (s.mem.cell p))
  | .access .store p _, .store v => some (l.cells.put s.mem p v, none)
  | .access .update p _, .update f =>
      some (l.cells.put s.mem p (f (s.mem.cell p)), some (s.mem.cell p))
  | .fence _, .noValue => some (s.mem, none)
  | .wait c cmp n _, .noValue =>
      match countC l s c with
      | some old => if cmp.holds old n then
          some (s.mem, match c with | .word _ => some (.of .nat old) | _ => none) else none
      | none => none
  | .bump b, .noValue =>
      if b.op = .add then
        match countC l s b.counter with
        | some old => some (bumpMem l.cells s.mem b old,
            match b.counter with | .word _ => some (.of .nat old) | _ => none)
        | none => none
      else some (bumpMem l.cells s.mem b 0, none)
  | .bump b, .discardAddResult =>
      match b with
      | ⟨.word p, .add, n, _⟩ =>
        match countC l s (.word p) with
        | some old => some (l.cells.put s.mem p (.of .nat (old + n)), none)
        | none => none
      | _ => none
  | _, _ => none

def accessibleB (l : Launch P) (x : Emission) : Bool :=
  x.event.accesses.all fun k => decide (AccessibleAt l.symm x.actor k.2.1)

/-- `FireGroup`, computed member by member. -/
def groupC (l : Launch P) (program : Agent) :
    Machine → List Emission → Option (Machine × List (Option MemCell))
  | s, [] => some (s, [])
  | s, x :: xs =>
    if accessibleB l x then
      match fireC l s x with
      | some (mem, v) => (groupC l program ⟨mem, s.history ++ [.issued program x], s.pending⟩ xs).map
          fun r => (r.1, v :: r.2)
      | none => none
    else none

namespace Explorable
variable {l : Launch P} (X : Explorable l)

/-- The move of agent `a`: its segment or its group. -/
def move (s : Config P) (a : Agent) : Option (Config P) :=
  match s.pc a with
  | some (.ready pc) =>
    let seg := (l.program a).segment pc
    if seg.agent = a ∧ (X.footprint a pc s.mem).all (fun p => decide (AccessibleAt l.symm a p)) then
      (seg.run s.mem).map fun mem =>
        { s with
          mem := mem
          history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc a (((l.program a).next pc s.mem).cursor) }
    else none
  | some (.waiting h t k) =>
    if (h :: t).all (fun x => decide (x.actor.within a)) then
      (groupC l a s.toMachine (h :: t)).map fun r =>
        { r.1 with pc := Function.update s.pc a (some (.ready (k r.2))) }
    else none
  | none => none

def moves (s : Config P) : List (Choice × Config P) :=
  X.agents.filterMap fun a => (X.move s a).map fun t => (.agent a, t)

/-- The fragment in which `moves` lists every `step`. -/
def supported (s : Config P) : Bool :=
  s.pending.isEmpty && s.trace.all (fun x => !initiates x.2) &&
    X.agents.all fun a => match s.pc a with
      | some (.waiting h t _) => (h :: t).all fun x => !initiates x.event
      | _ => true

def done (s : Config P) : Bool :=
  X.agents.all (fun a => (s.pc a).isNone) && s.pending.all (fun o => o.transfer.completion.isNone)

/-- A move that changes neither memory nor the trace's counters: a segment with an empty
footprint, or a group of fences only. -/
def invisible (s : Config P) (a : Agent) : Bool :=
  match s.pc a with
  | some (.ready pc) => (X.footprint a pc s.mem).isEmpty
  | some (.waiting h t _) => (h :: t).all fun x => match x.event with | .fence _ => true | _ => false
  | none => false

/-- The moves to follow. With `reduce`, the first invisible move alone when there is one:
a sublist of `moves`, empty exactly when `moves` is (so sound), but not proved to keep every
final state: that needs commuting the move with the other agents' steps
(`step_comm_choices` / `step_diamond_choices`, proposed for #51 in PR #1326 and not merged).
Without `reduce`, all moves. -/
def choose (reduce : Bool) (s : Config P) : List (Choice × Config P) :=
  if reduce then
    match (X.moves s).find? fun ct => match ct.1 with
      | .agent a => X.invisible s a
      | .delivery _ => false with
    | some ct => [ct]
    | none => X.moves s
  else X.moves s

end Explorable

inductive Status where
  | complete
  /-- No move and not complete: a blocked wait or a fault. -/
  | stuck
  | unsupported
  /-- The step budget ran out with moves left. -/
  | cutoff
  deriving DecidableEq, Repr

/-- The maximal schedules of at most `fuel` choices from `s` through the moves `choose`
follows (all moves without `reduce`), each with its end and status. -/
def leaves {l : Launch P} (X : Explorable l) (reduce : Bool) (fuel : Nat) (s : Config P) :
    List (Schedule × Config P × Status) :=
  if !X.supported s then [([], s, .unsupported)] else
  let ms := X.choose reduce s
  if ms.isEmpty then [([], s, if X.done s then .complete else .stuck)] else
  match fuel with
  | 0 => [([], s, .cutoff)]
  | n + 1 => ms.flatMap fun ct => (leaves X reduce n ct.2).map fun r => (ct.1 :: r.1, r.2)

/-! ## Soundness and completeness of the moves -/

section Proofs
variable {l : Launch P}

private theorem plain_trace {s : Machine} (noInit : ∀ x ∈ s.trace, initiates x.2 = false)
    (p : Addr) : ¬ InFlight s.trace p := by
  rintro ⟨t, pos, -⟩
  have : s.trace.countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx eq
    have := noInit x hx
    simp_all [initiates]
  simp [Transfer.pending, this] at pos

private theorem no_pending_fence {s : Machine} (empty : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  simp [PendingFence, PendingArrival, empty]

private theorem accessibleB_iff (x : Emission) :
    accessibleB l x = true ↔ x.event.AccessibleBy l.symm x.actor := by
  simp [accessibleB, Event.AccessibleBy]

theorem fireC_sound {s : Machine} {x : Emission} {m : DistState} {v : Option MemCell}
    (h : fireC l s x = some (m, v)) : Fire l s x m s.pending v := by
  obtain ⟨a, e, d⟩ := x
  cases e with
  | access k p mode =>
    cases k <;> cases d <;> simp [fireC] at h <;> obtain ⟨rfl, rfl⟩ := h
    · exact .load a p mode
    · exact .store a p mode _
    · exact .update a p mode _
  | fence mode => cases d <;> simp [fireC] at h; obtain ⟨rfl, rfl⟩ := h; exact .fence a mode
  | wait c cmp n mode =>
    cases d <;> simp only [fireC] at h <;> try contradiction
    split at h
    · rename_i old read
      split at h
      · rename_i holds
        cases h
        exact .wait a c cmp n mode old (by rw [← countC_eq]; exact read) holds
      · contradiction
    · contradiction
  | bump b =>
    cases d
    · simp only [fireC] at h
      split at h
      · rename_i add
        split at h
        · rename_i old read
          cases h
          have := Fire.bump (l := l) (s := s) a b old (fun _ => by rw [← countC_eq]; exact read)
          simpa [add] using this
        · contradiction
      · rename_i set
        cases h
        have := Fire.bump (l := l) (s := s) a b 0 (fun eq => absurd eq set)
        simpa [set] using this
    · simp only [fireC] at h
      split at h
      · rename_i p n mode
        split at h
        · rename_i old read
          cases h
          exact .discardAdd a p n mode old (by rw [← countC_eq]; exact read)
        · contradiction
      · contradiction
    all_goals simp [fireC] at h
  | initiate t => cases d <;> simp [fireC] at h
  | complete t => cases d <;> simp [fireC] at h

theorem fireC_complete {s : Machine} {x : Emission} {m : DistState} {pending v}
    (f : Fire l s x m pending v) (noInit : initiates x.event = false) :
    fireC l s x = some (m, v) ∧ pending = s.pending := by
  cases f with
  | load => simp [fireC]
  | store => simp [fireC]
  | update => simp [fireC]
  | fence => simp [fireC]
  | wait a c cmp n mode old read enabled =>
    rw [← countC_eq] at read
    cases c <;> simp_all [fireC]
  | bump a b old read =>
    simp only [← countC_eq] at read
    cases op : b.op
    · have : bumpMem l.cells s.mem b old = bumpMem l.cells s.mem b 0 := by
        cases hc : b.counter <;> simp [bumpMem, hc, op, SignalOp.apply]
      simp [fireC, op, this]
    · simp only [fireC, op, read op, if_true]
      split <;> simp_all
  | discardAdd a p n mode old read =>
    rw [← countC_eq] at read
    simp [fireC, read]
  | initiate => simp [initiates] at noInit

/-- The fragment invariant on a machine during a group. -/
private def Plain (s : Machine) : Prop :=
  s.pending = [] ∧ ∀ x ∈ s.trace, initiates x.2 = false

private theorem plain_issue {s : Machine} {a : Agent} {x : Emission} (m : DistState)
    (h : Plain s) (noInit : initiates x.event = false) :
    Plain ⟨m, s.history ++ [.issued a x], s.pending⟩ := by
  refine ⟨h.1, fun y hy => ?_⟩
  simp only [Machine.trace, List.filterMap_append, List.mem_append] at hy
  rcases hy with old | new
  · exact h.2 y old
  · simp [Occurrence.event?] at new; subst new; exact noInit

theorem groupC_sound {a : Agent} {s : Machine} {es : List Emission} {f : Machine}
    {vs : List (Option MemCell)} (plain : Plain s) (noInit : ∀ x ∈ es, initiates x.event = false)
    (h : groupC l a s es = some (f, vs)) : FireGroup l a s es f vs := by
  induction es generalizing s vs with
  | nil => simp [groupC] at h; obtain ⟨rfl, rfl⟩ := h; exact .nil _
  | cons x xs ih =>
    simp only [groupC] at h
    split at h
    · rename_i acc
      split at h
      · rename_i mem v fired
        obtain ⟨⟨f', vs'⟩, rest, eq⟩ := Option.map_eq_some_iff.mp h
        cases eq
        have nx := noInit x (List.mem_cons_self ..)
        exact .cons ((accessibleB_iff x).mp acc) (fun _ p _ _ => plain_trace plain.2 p)
          (no_pending_fence plain.1 x) (fireC_sound fired)
          (ih (plain_issue mem plain nx) (fun y hy => noInit y (List.mem_cons_of_mem _ hy)) rest)
      · contradiction
    · contradiction

theorem groupC_complete {a : Agent} {s : Machine} {es : List Emission} {f : Machine}
    {vs : List (Option MemCell)} (plain : Plain s) (noInit : ∀ x ∈ es, initiates x.event = false)
    (g : FireGroup l a s es f vs) : groupC l a s es = some (f, vs) := by
  induction g with
  | nil => rfl
  | @cons s x mem pending v xs final vs access _ _ fire rest ih =>
    have nx := noInit x (List.mem_cons_self ..)
    obtain ⟨fired, rfl⟩ := fireC_complete fire nx
    have acc := (accessibleB_iff x).mpr access
    simp [groupC, acc, fired,
      ih (plain_issue mem plain nx) (fun y hy => noInit y (List.mem_cons_of_mem _ hy))]

namespace Explorable
variable (X : Explorable l)

private theorem supported_plain {s : Config P} (h : X.supported s = true) :
    Plain s.toMachine ∧ ∀ a h t k, s.pc a = some (.waiting h t k) → a ∈ X.agents →
      ∀ x ∈ h :: t, initiates x.event = false := by
  simp only [supported, Bool.and_eq_true, List.isEmpty_iff, List.all_eq_true,
    Bool.not_eq_true'] at h
  obtain ⟨⟨empty, trace⟩, groups⟩ := h
  refine ⟨⟨empty, trace⟩, fun a h t k at_ mem x hx => ?_⟩
  have := groups a mem
  rw [at_] at this
  simpa using (List.all_eq_true.mp this) x hx

theorem move_sound {s t : Config P} {a : Agent} (sup : X.supported s = true) (mem : a ∈ X.agents)
    (h : X.move s a = some t) : step l s (.agent a) t := by
  obtain ⟨plain, groups⟩ := X.supported_plain sup
  unfold move at h
  split at h
  · rename_i pc atPC
    dsimp only at h
    split at h
    · rename_i ok
      obtain ⟨owner, fp⟩ := ok
      obtain ⟨m, run, rfl⟩ := Option.map_eq_some_iff.mp h
      refine step.segment atPC rfl owner (fun p hp => ⟨?_, plain_trace plain.2 p⟩) run
      have := (X.footprint_iff a pc s.mem p).mp hp
      simpa using (List.all_eq_true.mp fp) p this
    · contradiction
  · rename_i hd tl k atPC
    split at h
    · rename_i owned
      obtain ⟨⟨f, vs⟩, fired, rfl⟩ := Option.map_eq_some_iff.mp h
      exact step.fire atPC (fun x hx => by simpa using (List.all_eq_true.mp owned) x hx)
        (groupC_sound plain (groups a hd tl k atPC mem) fired)
    · contradiction
  · contradiction

theorem moves_sound {s t : Config P} {c : Choice} (sup : X.supported s = true)
    (h : (c, t) ∈ X.moves s) : step l s c t := by
  obtain ⟨a, mem, eq⟩ := List.mem_filterMap.mp h
  obtain ⟨u, mv, eq⟩ := Option.map_eq_some_iff.mp eq
  cases eq
  exact X.move_sound sup mem mv

theorem choose_sub {r : Bool} {s t : Config P} {c : Choice} (h : (c, t) ∈ X.choose r s) :
    (c, t) ∈ X.moves s := by
  unfold choose at h
  split at h
  · split at h
    · rename_i ct found
      simp only [List.mem_singleton] at h
      subst h
      exact List.mem_of_find?_eq_some found
    · exact h
  · exact h

theorem choose_isEmpty (r : Bool) (s : Config P) : (X.choose r s).isEmpty = (X.moves s).isEmpty := by
  unfold choose
  split
  · split
    · rename_i ct found
      have := List.mem_of_find?_eq_some found
      cases e : X.moves s with
      | nil => simp [e] at this
      | cons => rfl
    · rfl
  · rfl

theorem choose_false (s : Config P) : X.choose false s = X.moves s := by
  simp [choose]

/-- Every agent holding a cursor is listed. -/
def Within (s : Config P) : Prop := ∀ a, (s.pc a).isSome → a ∈ X.agents

theorem within_initial (σ : DistState) : X.Within (l.initial σ) := by
  intro a h
  exact X.starts a (by simpa [Launch.initial] using h)

theorem within_step {s t : Config P} {c : Choice} (w : X.Within s) (mv : step l s c t) :
    X.Within t := by
  intro b hb
  cases mv with
  | @segment a pc _ _ atPC _ _ _ _ =>
    by_cases e : b = a
    · subst e; exact w b (by simp [atPC])
    · exact w b (by simpa [Function.update_of_ne e] using hb)
  | @fire a _ _ _ _ _ atPC _ _ =>
    by_cases e : b = a
    · subst e; exact w b (by simp [atPC])
    · exact w b (by simpa [Function.update_of_ne e] using hb)
  | deliver => exact w b hb

theorem moves_complete {s t : Config P} {c : Choice} (sup : X.supported s = true)
    (w : X.Within s) (mv : step l s c t) : (c, t) ∈ X.moves s := by
  obtain ⟨plain, groups⟩ := X.supported_plain sup
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    have inA := w a (by simp [atPC])
    refine List.mem_filterMap.mpr ⟨a, inA, ?_⟩
    have fp : (X.footprint a pc s.mem).all (fun p => decide (AccessibleAt l.symm a p)) = true :=
      List.all_eq_true.mpr fun p hp => by
        simpa using (access p ((X.footprint_iff a pc s.mem p).mpr hp)).1
    simp [move, atPC, owner, fp, success]
  | @fire a h tl k final values atPC owned events =>
    have inA := w a (by simp [atPC])
    refine List.mem_filterMap.mpr ⟨a, inA, ?_⟩
    have own : (h :: tl).all (fun x => decide (x.actor.within a)) = true :=
      List.all_eq_true.mpr fun x hx => by simpa using owned x hx
    rw [show X.move s a = some { final with pc := Function.update s.pc a (some (.ready (k values))) } by
      simp only [move, atPC, own, if_true,
        groupC_complete plain (groups a h tl k atPC inA) events, Option.map_some]]
    rfl
  | deliver outstanding => simp [plain.1] at outstanding

/-- `done` decides `Complete` on configurations whose cursors are listed. -/
theorem done_iff {s : Config P} (w : X.Within s) : X.done s = true ↔ Complete s := by
  simp only [done, Bool.and_eq_true, List.all_eq_true, Option.isNone_iff_eq_none, Complete]
  constructor
  · rintro ⟨idle, drained⟩
    refine ⟨fun a => ?_, fun o ho => by simpa using drained o ho⟩
    by_contra busy
    exact busy (idle a (w a (Option.isSome_iff_ne_none.mpr busy)))
  · rintro ⟨idle, drained⟩
    exact ⟨fun a _ => idle a, fun o ho => by simpa using drained o ho⟩

end Explorable

private theorem leaves_unfold (X : Explorable l) (r : Bool) (n : Nat) (s : Config P) :
    leaves X r n s = if !X.supported s then [([], s, .unsupported)] else
      if (X.choose r s).isEmpty then [([], s, if X.done s then .complete else .stuck)] else
      match n with
      | 0 => [([], s, .cutoff)]
      | n + 1 => (X.choose r s).flatMap fun ct => (leaves X r n ct.2).map fun r => (ct.1 :: r.1, r.2) := by
  rw [leaves]

private theorem no_step_of_complete {s : Config P} {c : Choice} {t : Config P}
    (fin : Complete s) (empty : s.pending = []) : ¬ step l s c t := by
  intro mv
  cases mv with
  | segment atPC => simp [fin.1] at atPC
  | fire atPC => simp [fin.1] at atPC
  | deliver outstanding => simp [empty] at outstanding

private theorem leaf_here (X : Explorable l) {s : Config P} (w : X.Within s)
    (sup : X.supported s = true) (empty : (X.moves s).isEmpty = true) :
    let st := if X.done s then Status.complete else .stuck
    (st = .complete → Complete s) ∧ (st = .stuck → ¬ Complete s ∧ ∀ c t, ¬ step l s c t) := by
  intro st
  refine ⟨fun eq => ?_, fun eq => ⟨fun fin => ?_, fun c t mv => ?_⟩⟩
  · by_cases d : X.done s = true
    · exact (X.done_iff w).mp d
    · simp [st, d] at eq
  · simp [st, (X.done_iff w).mpr fin] at eq
  · have := X.moves_complete sup w mv
    simp_all

/-- Every leaf is a `Run` from `s`; a `complete` leaf ends `Complete`; a `stuck` leaf
is not `Complete` and admits no `step`. -/
theorem leaves_sound (X : Explorable l) {r : Bool} {n : Nat} {s : Config P} (w : X.Within s)
    {cs : Schedule} {f : Config P} {st : Status} (h : (cs, f, st) ∈ leaves X r n s) :
    Run l s cs f ∧ (st = .complete → Complete f) ∧
      (st = .stuck → ¬ Complete f ∧ ∀ c t, ¬ step l f c t) := by
  induction n generalizing s cs f st with
  | zero =>
    rw [leaves_unfold] at h
    by_cases sup : X.supported s = true
    · by_cases empty : (X.choose r s).isEmpty = true
      · simp [sup, empty] at h
        obtain ⟨h1, h2, h3⟩ := h
        subst h1 h2 h3
        exact ⟨.nil _, leaf_here X w sup (by rwa [X.choose_isEmpty] at empty)⟩
      · simp [sup, empty] at h; obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨.nil _, by simp, by simp⟩
    · simp [sup] at h; obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨.nil _, by simp, by simp⟩
  | succ n ih =>
    rw [leaves_unfold] at h
    by_cases sup : X.supported s = true
    · by_cases empty : (X.choose r s).isEmpty = true
      · simp [sup, empty] at h
        obtain ⟨h1, h2, h3⟩ := h
        subst h1 h2 h3
        exact ⟨.nil _, leaf_here X w sup (by rwa [X.choose_isEmpty] at empty)⟩
      · simp only [sup, empty, Bool.not_true, Bool.false_eq_true, if_false, List.mem_flatMap,
          List.mem_map] at h
        obtain ⟨⟨c, t⟩, mv, ⟨rest, f', st'⟩, inner, eq⟩ := h
        simp only [Prod.mk.injEq] at eq
        obtain ⟨rfl, rfl, rfl⟩ := eq
        have mv := X.moves_sound sup (X.choose_sub mv)
        obtain ⟨run, fin, stuck⟩ := ih (X.within_step w mv) inner
        exact ⟨.cons mv run, fin, stuck⟩
    · simp [sup] at h; obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨.nil _, by simp, by simp⟩

/-- If no leaf is `unsupported` or `cutoff`, every complete `Run` from `s` is a
`complete` leaf. -/
theorem leaves_complete (X : Explorable l) {n : Nat} {s : Config P} (w : X.Within s)
    (clean : ∀ r ∈ leaves X false n s, r.2.2 = .complete ∨ r.2.2 = .stuck)
    {cs : Schedule} {f : Config P} (run : Run l s cs f) (fin : Complete f) :
    (cs, f, .complete) ∈ leaves X false n s := by
  induction run generalizing n with
  | nil s =>
    have sup : X.supported s = true := by
      by_contra no
      have := clean ([], s, .unsupported) (by rw [leaves_unfold, Explorable.choose_false]; simp [no])
      simp at this
    have empty : (X.moves s).isEmpty = true := by
      rw [List.isEmpty_iff, List.eq_nil_iff_forall_not_mem]
      rintro ⟨c, t⟩ mem
      exact no_step_of_complete fin (by simp [Explorable.supported] at sup; exact sup.1.1)
        (X.moves_sound sup mem)
    rw [leaves_unfold, Explorable.choose_false]
    simp [sup, empty, (X.done_iff w).mpr fin]
  | @cons s t u c cs mv run ih =>
    have sup : X.supported s = true := by
      by_contra no
      have := clean ([], s, .unsupported) (by rw [leaves_unfold, Explorable.choose_false]; simp [no])
      simp at this
    have mem := X.moves_complete sup w mv
    have empty : (X.moves s).isEmpty = false := by
      cases e : X.moves s with
      | nil => simp [e] at mem
      | cons => rfl
    cases n with
    | zero =>
      have := clean ([], s, .cutoff) (by rw [leaves_unfold, Explorable.choose_false]; simp [sup, empty])
      simp at this
    | succ n =>
      have inner := ih (X.within_step w mv) (n := n) (fun r hr => clean (c :: r.1, r.2) (by
        rw [leaves_unfold, Explorable.choose_false]
        simp only [sup, empty, Bool.not_true, Bool.false_eq_true, if_false, List.mem_flatMap,
          List.mem_map]
        exact ⟨(c, t), mem, r, hr, rfl⟩)) fin
      rw [leaves_unfold, Explorable.choose_false]
      simp only [sup, empty, Bool.not_true, Bool.false_eq_true, if_false, List.mem_flatMap,
        List.mem_map]
      exact ⟨(c, t), mem, _, inner, rfl⟩

end Proofs

/-! ## Report -/

/-- A final state: the named cells read as natural numbers. -/
abbrev Observation := List (String × Option Nat)

def observe (obs : List (String × Addr)) (f : Config P) : Observation :=
  obs.map fun o => (o.1, (f.mem.cell o.2).readAs .nat)

structure Report where
  /-- Distinct final states of the complete schedules, in search order. -/
  finals : List Observation
  /-- One complete schedule for each final state. -/
  witnesses : List Schedule
  /-- Number of complete schedules. -/
  schedules : Nat
  /-- Maximal schedules that end with no move and not complete. -/
  deadlocks : List Schedule
  unsupported : Nat
  truncated : Bool
  /-- Built with the reduction: `finals` is sound but not proved complete. -/
  reduced : Bool

def explore {l : Launch P} (X : Explorable l) (σ : DistState) (obs : List (String × Addr))
    (fuel : Nat) (reduce := false) : Report :=
  let ls := leaves X reduce fuel (l.initial σ)
  let done := ls.filter (·.2.2 == .complete)
  let finals := (done.map fun r => observe obs r.2.1).eraseDups
  { finals
    witnesses := finals.filterMap fun o => (done.find? fun r => observe obs r.2.1 == o).map (·.1)
    schedules := done.length
    deadlocks := (ls.filter (·.2.2 == .stuck)).map (·.1)
    unsupported := (ls.filter (·.2.2 == .unsupported)).length
    truncated := ls.any (·.2.2 == .cutoff)
    reduced := reduce }

section Headline
variable {l : Launch P}

/-- Every reported final state is the observation of a complete `Run` from the launch. -/
theorem explore_sound (X : Explorable l) {σ : DistState} {obs : List (String × Addr)} {fuel : Nat}
    {reduce : Bool} {o : Observation} (h : o ∈ (explore X σ obs fuel reduce).finals) :
    ∃ cs f, Run l (l.initial σ) cs f ∧ Complete f ∧ observe obs f = o := by
  simp only [explore, List.mem_eraseDups, List.mem_map, List.mem_filter] at h
  obtain ⟨⟨cs, f, st⟩, ⟨leaf, done⟩, rfl⟩ := h
  have st_eq : st = .complete := by simpa using done
  obtain ⟨run, fin, -⟩ := leaves_sound X (X.within_initial σ) leaf
  exact ⟨cs, f, run, fin st_eq, rfl⟩

/-- Without the reduction, and with no truncation and no unsupported configuration, the
observation of every complete `Run` from the launch is a reported final state. -/
theorem explore_complete (X : Explorable l) {σ : DistState} {obs : List (String × Addr)}
    {fuel : Nat} (untruncated : (explore X σ obs fuel).truncated = false)
    (plain : (explore X σ obs fuel).unsupported = 0)
    {cs : Schedule} {f : Config P} (run : Run l (l.initial σ) cs f) (fin : Complete f) :
    observe obs f ∈ (explore X σ obs fuel).finals := by
  have clean : ∀ r ∈ leaves X false fuel (l.initial σ), r.2.2 = .complete ∨ r.2.2 = .stuck := by
    intro r hr
    simp only [explore, List.any_eq_false, beq_iff_eq] at untruncated
    simp only [explore, List.length_eq_zero_iff, List.filter_eq_nil_iff, beq_iff_eq] at plain
    obtain ⟨a, b, st⟩ := r
    cases st
    · exact .inl rfl
    · exact .inr rfl
    · exact absurd rfl (plain _ hr)
    · exact absurd rfl (untruncated _ hr)
  have leaf := leaves_complete X (X.within_initial σ) clean run fin
  simp only [explore, List.mem_eraseDups, List.mem_map, List.mem_filter]
  exact ⟨(cs, f, .complete), ⟨leaf, rfl⟩, rfl⟩

end Headline

/-! ## JSON export (#141, #143, #146) -/

def agentLabel : Agent → String
  | .rank r => s!"rank{r}"
  | .cta c => s!"r{c.rank}.cta{c.pid}"
  | .group c g => s!"r{c.rank}.cta{c.pid}.g{g}"
  | .thread c g t => s!"r{c.rank}.cta{c.pid}.g{g}.t{t}"

def choiceLabel : Choice → String
  | .agent a => agentLabel a
  | .delivery n => s!"delivery{n}"

open Lean in
def Report.toJson (r : Report) : Json :=
  let sched (cs : Schedule) := Lean.toJson (cs.map choiceLabel)
  Json.mkObj [
    ("finals", Json.arr (r.finals.map fun o => Json.mkObj (o.map fun x => (x.1, Lean.toJson x.2))).toArray),
    ("witnesses", Json.arr (r.witnesses.map sched).toArray),
    ("schedules", r.schedules),
    ("deadlocks", Json.arr (r.deadlocks.map sched).toArray),
    ("unsupported", r.unsupported),
    ("truncated", r.truncated),
    ("reduced", r.reduced)]

end VeriTile.Dist.Explore
