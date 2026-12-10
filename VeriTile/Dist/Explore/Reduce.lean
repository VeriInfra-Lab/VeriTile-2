/- C-I2.1 follow-up (#1337). The explorer's reduction keeps every final state of a launch
without transfers.

`Explorable.choose` with `reduce` follows only the first invisible move of a configuration:
an empty-footprint segment, or a group of fences only while no transfer is pending.
`explore_reduce_complete` proves that this loses no final state: if the reduced report is
not truncated, the observation of every complete `Run` from the launch is one of its `finals`.
Four premises on the launch
(`ReduceSound`): every segment is `Segment.FootprintSound` and every program is
`AgentProgram.NextLocal` (two fields of `SoundLaunch`), the launch writes cells with the
canonical `putCell` (a premise of the signed C1, `step_comm_canonical_reachable`), and no
group initiates a transfer (`noInitiation`).

Not proved for launches that initiate transfers (part 2 of #1337). There the position of a
fence in the history decides `PendingFence` and `FencedBefore` for transfers initiated before
and after it; firing a fence group first while a transfer was pending lost a final state
(review of #1406), so a fence group counts as invisible only while nothing is pending.

Proof outline. Without transfers (`TransferFree`: no pending transfer, no initiation) a
`step` is a move of `move0`, which is `move` without the `InFlight` and `PendingFence`
checks (`move_eq`, `mem_moves`), a function of the configuration that reads the history only
through the counter values of the trace, where fences count nothing. `Same` relates
configurations that agree on memory, cursors, pending transfers and the trace without
fences; `move_same` shows that `move0` respects it. An invisible move of agent `a` changes
only the context of `a`, its cursor and the history (`move_segment`, `move_fences`), and
commutes with a move of any other agent up to `Same` (`move_comm`). So a run that does not
start with the chosen move can do that move first (`chain_skip`, `chain_split`). An
induction over the reduced search (`reduced_search`) then shows that every complete run has
a complete leaf with the same memory.

The proof does not use the C1 theorems of #51 or the suffix simulation of #1333: those
cover pending transfers and fences that order deliveries, which do not occur here, and they
assume the whole `SoundLaunch`. The same five context lemmas as in
`VeriTile/Staging/Dist/StepComm.lean` are proved again below, as a `VeriTileDist` module
may not import a staging module. -/
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Judgment
import VeriTile.Dist.Slice

namespace VeriTile.Dist.Explore
open VeriTile.Dist
open VeriTile.Triton (MemCell BlockState)
open private bumpMem from VeriTile.Dist.Exec

variable {P : Type}

/-! ## Agent contexts -/

private theorem setView_numRanks (σ : DistState) (a : Agent) (b) :
    (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

private theorem setView_context_ne (σ : DistState) {a y : Agent} (h : y ≠ a) (b) :
    (σ.setView a b).context y = σ.context y := by
  rw [DistState.setView_eq_setSubView]; exact DistState.context_setSubView_ne σ h b

private theorem sameLocal_of_context {σ τ : DistState} {a : Agent}
    (h : σ.context a = τ.context a) : DistState.SameLocal a σ τ := by
  cases a with
  | rank => rfl
  | cta c =>
    show { σ.block c.rank c.pid with mem := (τ.block c.rank c.pid).mem } = τ.block c.rank c.pid
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _
  | group c g =>
    show { σ.subView (.group c g) with mem := (τ.subView (.group c g)).mem } = τ.subView (.group c g)
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _
  | thread c g t =>
    show { σ.subView (.thread c g t) with mem := (τ.subView (.thread c g t)).mem } =
      τ.subView (.thread c g t)
    apply BlockState.ext <;> intros <;> first
      | rfl
      | exact congrFun (congrFun (congrFun (congrArg AgentContext.regs h) _) _) _
      | exact congrFun (congrFun (congrArg AgentContext.undef h) _) _
      | exact congrFun (congrArg AgentContext.numPids h) _

private theorem context_ext {x y : AgentContext} (r : x.regs = y.regs) (u : x.undef = y.undef)
    (n : x.numPids = y.numPids) : x = y := by
  cases x; cases y; cases r; cases u; cases n; rfl

/-- A segment of a rank agent changes nothing (`setView` of a rank is the identity), so a
rank needs no case here. -/
private theorem context_of_sameLocal {σ τ : DistState} {a : Agent} (h : DistState.SameLocal a σ τ)
    (nr : ∀ r, a ≠ .rank r) : σ.context a = τ.context a := by
  have regs := congrArg (·.regs) h
  have undef := congrArg (·.undef) h
  have num := congrArg (·.numPids) h
  cases a with
  | rank r => exact absurd rfl (nr r)
  | cta c => exact context_ext regs undef num
  | group => exact context_ext regs undef num
  | thread => exact context_ext regs undef num

private theorem distState_ext {σ τ : DistState} (n : σ.numRanks = τ.numRanks)
    (c : ∀ q, σ.cell q = τ.cell q) (x : ∀ y, σ.context y = τ.context y) : σ = τ := by
  cases σ; cases τ
  simp only at n
  subst n
  congr
  · funext q; exact c q
  · funext y; exact x y

/-! ## Configurations that `move` cannot tell apart -/

/-- Not a fence. Fences change no counter (`Event.bump?` is none). -/
def nonFence (x : Agent × Event) : Bool :=
  match x.2 with
  | .fence _ => false
  | _ => true

theorem value_filter (init : Counter → Nat) (tr : Trace) (c : Counter) :
    Counter.value init (tr.filter nonFence) c = Counter.value init tr c := by
  unfold Counter.value
  generalize init c = v
  induction tr generalizing v with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨a, e⟩ := x
    cases e <;> simp only [List.filter_cons, nonFence, List.foldl_cons, if_true] <;> exact ih _

/-- Same memory, cursors and pending transfers, and the same trace up to fences. -/
structure Same (s t : Config P) : Prop where
  mem : s.mem = t.mem
  pc : s.pc = t.pc
  pending : s.pending = t.pending
  trace : s.trace.filter nonFence = t.trace.filter nonFence

theorem Same.refl (s : Config P) : Same s s := ⟨rfl, rfl, rfl, rfl⟩
theorem Same.symm {s t : Config P} (h : Same s t) : Same t s :=
  ⟨h.1.symm, h.2.symm, h.3.symm, h.4.symm⟩
theorem Same.trans {s t u : Config P} (h : Same s t) (h' : Same t u) : Same s u :=
  ⟨h.1.trans h'.1, h.2.trans h'.2, h.3.trans h'.3, h.4.trans h'.4⟩

private theorem trace_append (m : Machine) (L : List Occurrence) (mem pending) :
    (⟨mem, m.history ++ L, pending⟩ : Machine).trace = m.trace ++ L.filterMap Occurrence.event? := by
  simp [Machine.trace, List.filterMap_append]

private def Fences (es : List Emission) : Prop := ∀ x ∈ es, ∃ md, x.event = .fence md

private theorem fences_filter {a : Agent} {es : List Emission} (fences : Fences es) :
    ((es.map (Occurrence.issued a)).filterMap Occurrence.event?).filter nonFence = [] := by
  rw [List.filter_eq_nil_iff]
  intro y hy
  obtain ⟨o, ho, e⟩ := List.mem_filterMap.mp hy
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ho
  obtain ⟨md, ev⟩ := fences x hx
  simp only [Occurrence.event?, Option.some.injEq] at e
  subst e
  simp [nonFence, ev]

private theorem fences_of_all {es : List Emission}
    (h : es.all (fun x => match x.event with | .fence _ => true | _ => false) = true) :
    Fences es := by
  intro x hx
  have := List.all_eq_true.mp h x hx
  split at this
  · exact ⟨_, by assumption⟩
  · contradiction

section Moves
variable {l : Launch P}

/-- `groupC` without initiations, `InFlight` or `PendingFence`: the same on a machine
without pending transfers or initiations (`groupC_eq`). -/
def groupC0 (l : Launch P) (program : Agent) :
    Machine → List Emission → Option (Machine × List (Option MemCell))
  | s, [] => some (s, [])
  | s, x :: xs =>
    if accessibleB l x then
      match fireC l s x with
      | some (mem, v) => (groupC0 l program ⟨mem, s.history ++ [.issued program x], s.pending⟩ xs).map
          fun r => (r.1, v :: r.2)
      | none => none
    else none

/-- `fireC` on a machine with the same cells, other contexts and the same trace up to
fences: the same result with those contexts. -/
theorem fireC_ctx (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v) {m m' : Machine} (C : Agent → AgentContext)
    (memEq : m'.mem = { m.mem with context := C })
    (tr : m'.trace.filter nonFence = m.trace.filter nonFence)
    {x : Emission} {mem : DistState} {v : Option MemCell} (h : fireC l m x = some (mem, v)) :
    mem.context = m.mem.context ∧ mem.numRanks = m.mem.numRanks ∧
      fireC l m' x = some ({ mem with context := C }, v) := by
  have hc : ∀ c, countC l m' c = countC l m c := by
    intro c
    cases c <;> simp only [countC, memEq] <;>
      rw [← value_filter _ m'.trace, tr, value_filter]
  obtain ⟨a, e, d⟩ := x
  cases e with
  | access k p md =>
    cases k <;> cases d <;> simp only [fireC, Option.some.injEq, Prod.mk.injEq, reduceCtorEq] at h <;>
      obtain ⟨rfl, rfl⟩ := h <;> simp [fireC, memEq, canonical, DistState.putCell]
  | fence md =>
    cases d <;> simp only [fireC, Option.some.injEq, Prod.mk.injEq, reduceCtorEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [fireC, memEq]
  | wait c cmp n md =>
    cases d <;> simp only [fireC, reduceCtorEq] at h
    simp only [fireC, hc]
    split at h
    · split at h
      · cases h; simp_all
      · contradiction
    · contradiction
  | bump b =>
    cases d
    · simp only [fireC] at h ⊢
      rw [hc]
      split at h
      · rename_i add
        rw [if_pos add]
        split at h
        · cases h
          obtain ⟨c, op, n, md⟩ := b
          cases c <;> simp_all [bumpMem, DistState.putCell]
        · contradiction
      · rename_i set
        rw [if_neg set]
        cases h
        obtain ⟨c, op, n, md⟩ := b
        cases c <;> simp_all [bumpMem, DistState.putCell]
    · simp only [fireC] at h ⊢
      split at h
      · rw [hc]
        split at h
        · cases h; simp_all [DistState.putCell]
        · contradiction
      · contradiction
    all_goals simp [fireC] at h
  | initiate t => cases d <;> simp [fireC] at h
  | complete t => cases d <;> simp [fireC] at h

/-- `groupC0` on a machine with the same cells, other contexts and the same trace up to
fences: the same result with those contexts; and what a group changes. -/
theorem groupC_ctx (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v) {a : Agent} {es : List Emission} {m m' f : Machine}
    {vs : List (Option MemCell)} (C : Agent → AgentContext)
    (memEq : m'.mem = { m.mem with context := C })
    (tr : m'.trace.filter nonFence = m.trace.filter nonFence)
    (h : groupC0 l a m es = some (f, vs)) :
    f.mem.context = m.mem.context ∧ f.mem.numRanks = m.mem.numRanks ∧ f.pending = m.pending ∧
      f.history = m.history ++ es.map (.issued a) ∧
      groupC0 l a m' es = some (⟨{ f.mem with context := C }, m'.history ++ es.map (.issued a),
        m'.pending⟩, vs) := by
  induction es generalizing m m' f vs with
  | nil =>
    simp only [groupC0, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    obtain ⟨mem', h', p'⟩ := m'
    simp only at memEq
    subst memEq
    simp [groupC0]
  | cons x xs ih =>
    simp only [groupC0] at h
    split at h
    · rename_i acc
      split at h
      · rename_i mem v fired
        obtain ⟨⟨f', vs'⟩, rest, eq⟩ := Option.map_eq_some_iff.mp h
        simp only [Prod.mk.injEq] at eq
        obtain ⟨rfl, rfl⟩ := eq
        obtain ⟨ctx1, nr1, fired'⟩ := fireC_ctx canonical C memEq tr fired
        obtain ⟨c2, n2, p2, h2, g2⟩ := ih (m' := ⟨{ mem with context := C },
            m'.history ++ [.issued a x], m'.pending⟩) rfl
          (by rw [trace_append m' _ _ _, trace_append m _ _ _]; simp [List.filter_append, tr]) rest
        refine ⟨c2.trans ctx1, n2.trans nr1, p2, by simp [h2], ?_⟩
        simp [groupC0, acc, fired', g2]
      · contradiction
    · contradiction

/-- A group of fences fires in every machine and changes only the history. -/
theorem groupC_fences {a : Agent} {es : List Emission} (fences : Fences es) {m f : Machine}
    {vs : List (Option MemCell)} (h : groupC0 l a m es = some (f, vs)) (m' : Machine) :
    f = ⟨m.mem, m.history ++ es.map (.issued a), m.pending⟩ ∧
      groupC0 l a m' es = some (⟨m'.mem, m'.history ++ es.map (.issued a), m'.pending⟩, vs) := by
  induction es generalizing m m' f vs with
  | nil =>
    simp only [groupC0, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [groupC0]
  | cons x xs ih =>
    obtain ⟨md, ev⟩ := fences x List.mem_cons_self
    have rest_f : Fences xs := fun y hy => fences y (List.mem_cons_of_mem _ hy)
    obtain ⟨actor, e, d⟩ := x
    simp only at ev; subst ev
    have acc : ∀ y : Emission, y.event = .fence md → accessibleB l y = true := by
      intro y hy; simp [accessibleB, hy, Event.accesses]
    cases d <;> simp [groupC0, acc, fireC] at h
    obtain ⟨vs', rest, rfl⟩ := h
    obtain ⟨e1, e2⟩ := ih rest_f rest ⟨m'.mem, m'.history ++ [.issued a ⟨actor, .fence md, .noValue⟩],
      m'.pending⟩
    refine ⟨by simp [e1], ?_⟩
    simp [groupC0, acc, fireC, e2]

private theorem inFlightB_free {tr : Trace} (h : ∀ x ∈ tr, initiates x.2 = false) (p : Addr) :
    inFlightB tr p = false := by
  unfold inFlightB
  rw [List.any_eq_false]
  intro x hx
  have := h x hx
  obtain ⟨a, e⟩ := x
  cases e <;> simp_all [initiates]

private theorem pendingFenceB_nil {s : Machine} (h : s.pending = []) (x : Emission) :
    pendingFenceB s x = false := by
  unfold pendingFenceB
  rw [h]
  split <;> simp

private theorem fireT_free {s : Machine} {x : Emission} (hx : initiates x.event = false) :
    fireT l s x = (fireC l s x).map fun r => (r.1, s.pending, r.2) := by
  obtain ⟨a, e, d⟩ := x
  cases e <;> simp [initiates] at hx <;> cases d <;> rfl

/-- Without pending transfers and initiations, `groupC` is `groupC0`. -/
theorem groupC_eq {a : Agent} {es : List Emission} {m : Machine} (pend : m.pending = [])
    (tr : ∀ x ∈ m.trace, initiates x.2 = false) (noInit : ∀ x ∈ es, initiates x.event = false) :
    groupC l a m es = groupC0 l a m es := by
  induction es generalizing m with
  | nil => rfl
  | cons x xs ih =>
    have hx := noInit x List.mem_cons_self
    simp only [groupC, groupC0]
    rw [fireT_free hx]
    have c1 : (accessibleB l x && x.event.accesses.all (fun k => !inFlightB m.trace k.2.1) &&
        !pendingFenceB m x) = accessibleB l x := by
      simp [inFlightB_free tr, pendingFenceB_nil pend]
    rw [c1]
    split
    · cases hf : fireC l m x with
      | none => rfl
      | some r =>
        obtain ⟨mem, v⟩ := r
        simp only [Option.map_some]
        rw [ih (m := ⟨mem, m.history ++ [Occurrence.issued a x], m.pending⟩) pend ?_
          (fun y hy => noInit y (List.mem_cons_of_mem _ hy))]
        intro y hy
        rw [trace_append m [.issued a x] mem m.pending] at hy
        rcases List.mem_append.mp hy with old | new
        · exact tr y old
        · simp [Occurrence.event?] at new; subst new; exact hx
    · rfl

end Moves

/-- The premises of `explore_reduce_complete`: two fields of `SoundLaunch` and the canonical
cell writer of the signed C1 (`step_comm_canonical_reachable`). -/
structure ReduceSound (l : Launch P) : Prop where
  canonical : ∀ s p v, l.cells.put s p v = s.putCell p v
  footprints : ∀ a pc, ((l.program a).segment pc).FootprintSound
  localNext : ∀ a, (l.program a).NextLocal
  /-- No group initiates a transfer. -/
  noInitiation : ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
    ∀ x ∈ h :: t, initiates x.event = false

namespace Explorable
variable {l : Launch P} (X : Explorable l)

/-- `move` without the `InFlight` and `PendingFence` checks: the same on `TransferFree`
configurations (`move_eq`). -/
def move0 (s : Config P) (a : Agent) : Option (Config P) :=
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
      (groupC0 l a s.toMachine (h :: t)).map fun r =>
        { r.1 with pc := Function.update s.pc a (some (.ready (k r.2))) }
    else none
  | none => none

/-- No pending transfer, no initiation in the trace and none in a waiting group of a listed
agent. -/
def TransferFree (s : Config P) : Prop :=
  s.pending = [] ∧ (∀ x ∈ s.trace, initiates x.2 = false) ∧
    ∀ b ∈ X.agents, ∀ h t k, s.pc b = some (.waiting h t k) →
      ∀ x ∈ h :: t, initiates x.event = false

theorem move_eq {s : Config P} {a : Agent} (free : X.TransferFree s) (mem : a ∈ X.agents) :
    X.move s a = X.move0 s a := by
  obtain ⟨pend, tr, wt⟩ := free
  unfold move move0
  split
  · rename_i pc atS
    simp only [inFlightB_free tr, Bool.not_false, Bool.and_true, atS]
  · rename_i h t k atS
    rw [groupC_eq pend tr (wt a mem h t k atS)]
    simp only [atS]
  · rename_i atS
    simp only [atS]

theorem mem_moves {s t : Config P} {c : Choice} (free : X.TransferFree s) :
    (c, t) ∈ X.moves s ↔ ∃ a ∈ X.agents, c = .agent a ∧ X.move0 s a = some t := by
  simp only [moves, free.1, splits, List.filterMap_nil, List.append_nil, List.mem_filterMap,
    Option.map_eq_some_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨a, mem, u, mv, rfl, rfl⟩; exact ⟨a, mem, rfl, by rw [← X.move_eq free mem]; exact mv⟩
  · rintro ⟨a, mem, rfl, mv⟩; exact ⟨a, mem, t, by rw [X.move_eq free mem]; exact mv, rfl, rfl⟩

theorem free_initial (σ : DistState) : X.TransferFree (l.initial σ) := by
  refine ⟨rfl, fun x hx => ?_, fun b _ h t k e => ?_⟩
  · simp [Launch.initial, Machine.trace] at hx
  · simp [Launch.initial] at e

/-- A move of a listed agent keeps a configuration `TransferFree`. -/
theorem free_move (H : ReduceSound l) {s t : Config P} {a : Agent} (free : X.TransferFree s)
    (inA : a ∈ X.agents) (mv : X.move0 s a = some t) : X.TransferFree t := by
  obtain ⟨pend, tr, wt⟩ := free
  unfold move0 at mv
  split at mv
  · rename_i pc atS
    dsimp only at mv
    split at mv
    · obtain ⟨m, -, rfl⟩ := Option.map_eq_some_iff.mp mv
      refine ⟨pend, fun x hx => ?_, fun b hb h' t' k' e => ?_⟩
      · simp only [Machine.trace, List.filterMap_append, List.mem_append, List.filterMap_cons,
          Occurrence.event?, List.filterMap_nil, List.not_mem_nil, or_false] at hx
        exact tr x hx
      · by_cases ba : b = a
        · subst ba
          simp only [Function.update_self] at e
          cases nx : (l.program b).next pc s.mem with
          | finish => simp [nx, Next.cursor] at e
          | emitGroup h0 t0 k0 =>
            simp only [nx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at e
            obtain ⟨rfl, rfl, rfl⟩ := e
            exact H.noInitiation b pc s.mem _ _ _ nx
        · simp only [Function.update_of_ne ba] at e
          exact wt b hb h' t' k' e
    · contradiction
  · rename_i h tl k atS
    split at mv
    · obtain ⟨⟨f, vs⟩, fired, rfl⟩ := Option.map_eq_some_iff.mp mv
      obtain ⟨-, -, fp, fh, -⟩ :=
        groupC_ctx H.canonical s.mem.context (m := s.toMachine) (m' := s.toMachine) rfl rfl fired
      have ni := wt a inA h tl k atS
      refine ⟨fp.trans pend, fun x hx => ?_, fun b hb h' t' k' e => ?_⟩
      · simp only [Machine.trace, fh, List.filterMap_append, List.mem_append] at hx
        rcases hx with old | new
        · exact tr x old
        · obtain ⟨o, ho, e⟩ := List.mem_filterMap.mp new
          obtain ⟨y, hy, rfl⟩ := List.mem_map.mp ho
          simp [Occurrence.event?] at e
          subst e
          exact ni y hy
      · by_cases ba : b = a
        · subst ba; simp at e
        · simp only [Function.update_of_ne ba] at e
          exact wt b hb h' t' k' e
    · contradiction
  · contradiction

theorem move_none {s : Config P} {a : Agent} (h : s.pc a = none) : X.move0 s a = none := by
  simp [move0, h]

/-- What a move of `b` changes, and the same move on a configuration with the same cells,
cursor of `b`, context of `b`, pending transfers and trace up to fences. -/
theorem move_ctx (H : ReduceSound l) {s t sb : Config P} {b : Agent} (C : Agent → AgentContext)
    (pcEq : t.pc b = s.pc b) (memEq : t.mem = { s.mem with context := C })
    (cb : C b = s.mem.context b) (pend : t.pending = s.pending)
    (tr : t.trace.filter nonFence = s.trace.filter nonFence) (mv : X.move0 s b = some sb) :
    (sb.mem.numRanks = s.mem.numRanks ∧ (∀ y, y ≠ b → sb.mem.context y = s.mem.context y) ∧
      sb.pc = Function.update s.pc b (sb.pc b) ∧ sb.pending = s.pending) ∧
    ∃ tb L, X.move0 t b = some tb ∧
      tb.mem = { sb.mem with context := Function.update C b (sb.mem.context b) } ∧
      tb.pc = Function.update t.pc b (sb.pc b) ∧ tb.pending = sb.pending ∧
      sb.history = s.history ++ L ∧ tb.history = t.history ++ L := by
  unfold move0 at mv
  split at mv
  · rename_i pc atS
    dsimp only at mv
    split at mv
    · rename_i ok
      obtain ⟨m, run, rfl⟩ := Option.map_eq_some_iff.mp mv
      have fs := H.footprints b pc
      have cells : ∀ q, t.mem.cell q = s.mem.cell q := by intro q; rw [memEq]
      have loc : DistState.SameLocal ((l.program b).segment pc).agent s.mem t.mem := by
        rw [ok.1]; exact sameLocal_of_context (by rw [memEq]; exact cb.symm)
      obtain ⟨hr, hw, det⟩ := fs.reads_determine s.mem t.mem (fun p _ => (cells p).symm) loc
      obtain ⟨m', run', agreeW, same'⟩ := det m run
      obtain ⟨⟨B, e⟩, -⟩ := fs.confined _ _ run
      obtain ⟨⟨B', e'⟩, -⟩ := fs.confined _ _ run'
      rw [ok.1] at e e' same'
      have nextEq := H.localNext b pc s.mem t.mem (fun p _ => (cells p).symm) loc
      have fpT : (X.footprint b pc t.mem).all (fun p => decide (AccessibleAt l.symm b p)) = true := by
        refine List.all_eq_true.mpr fun p hp => List.all_eq_true.mp ok.2 p ?_
        have := (X.footprint_iff b pc t.mem p).mpr hp
        rw [hr, hw] at this
        exact (X.footprint_iff b pc s.mem p).mp this
      refine ⟨⟨?_, ?_, by simp, rfl⟩, { t with
          mem := m'
          history := t.history ++ [.segment b (((l.program b).segment pc).reads t.mem)
            (((l.program b).segment pc).writes t.mem)]
          pc := Function.update t.pc b (((l.program b).next pc t.mem).cursor) },
        [.segment b (((l.program b).segment pc).reads s.mem) (((l.program b).segment pc).writes s.mem)],
        ?_, ?_, by simp [nextEq], pend, rfl, by simp [hr, hw]⟩
      · show m.numRanks = _; rw [e]; exact setView_numRanks ..
      · intro y hy; show m.context y = _; rw [e]; exact setView_context_ne _ hy _
      · unfold move0; rw [pcEq, atS]; dsimp only; rw [if_pos ⟨ok.1, fpT⟩, run']; rfl
      · show m' = _
        apply distState_ext
        · show m'.numRanks = m.numRanks
          rw [e, e', setView_numRanks, setView_numRanks, memEq]
        · intro q
          show m'.cell q = m.cell q
          by_cases hq : q ∈ ((l.program b).segment pc).writes s.mem
          · exact (agreeW q hq).symm
          · rw [fs.frame _ _ run' q (by rw [hw]; exact hq), fs.frame _ _ run q hq]; exact cells q
        · intro y
          show m'.context y = Function.update C b (m.context b) y
          by_cases hy : y = b
          · subst hy
            rw [Function.update_self]
            by_cases nr : ∀ r, y ≠ .rank r
            · exact (context_of_sameLocal same' nr).symm
            · obtain ⟨r, rfl⟩ : ∃ r, y = .rank r := by simpa using nr
              rw [e, e']; show t.mem.context _ = s.mem.context _; rw [memEq]; exact cb
          · rw [Function.update_of_ne hy, e', setView_context_ne _ hy, memEq]
    · contradiction
  · rename_i h tl k atS
    split at mv
    · rename_i owned
      obtain ⟨⟨f, vs⟩, fired, rfl⟩ := Option.map_eq_some_iff.mp mv
      obtain ⟨fc, fn, fp, fh, g'⟩ :=
        groupC_ctx H.canonical C (m := s.toMachine) (m' := t.toMachine) memEq tr fired
      refine ⟨⟨fn, fun y _ => congrFun fc y, by simp, fp⟩, { t with
          mem := { f.mem with context := C }
          history := t.history ++ (h :: tl).map (.issued b)
          pc := Function.update t.pc b (some (.ready (k vs))) },
        (h :: tl).map (.issued b), ?_, ?_, by simp, by simp [fp, pend], fh, rfl⟩
      · unfold move0; rw [pcEq, atS]; dsimp only; rw [if_pos owned, g']; rfl
      · show { f.mem with context := C } = { f.mem with context := Function.update C b (f.mem.context b) }
        rw [fc, ← cb, Function.update_eq_self]
    · contradiction
  · contradiction

/-- `move` respects `Same`. -/
theorem move_same (H : ReduceSound l) {s t sb : Config P} {b : Agent} (same : Same s t)
    (mv : X.move0 s b = some sb) : ∃ tb, X.move0 t b = some tb ∧ Same sb tb := by
  obtain ⟨⟨-, fctx, fpc, -⟩, tb, L, mv', tmem, tpc, tpend, sh, th⟩ :=
    X.move_ctx H s.mem.context (t := t) (by rw [same.pc]) (by rw [← same.mem])
      rfl same.pending.symm same.trace.symm mv
  refine ⟨tb, mv', ⟨?_, ?_, tpend.symm, ?_⟩⟩
  · rw [tmem]
    have : Function.update s.mem.context b (sb.mem.context b) = sb.mem.context := by
      funext y
      by_cases hy : y = b
      · subst hy; simp
      · rw [Function.update_of_ne hy, fctx y hy]
    rw [this]
  · rw [tpc, fpc, same.pc]; simp
  · simp only [Machine.trace, sh, th, List.filterMap_append, List.filter_append]
    rw [show (s.history.filterMap Occurrence.event?).filter nonFence =
      (t.history.filterMap Occurrence.event?).filter nonFence from same.trace]

/-- The invisible move of a segment: it changes only the context of its agent, its cursor
and the history, and it is the same move in every configuration with the same cursor and
context of the agent. -/
theorem move_segment (H : ReduceSound l) {s t sa : Config P} {a : Agent} {pc : P}
    (atS : s.pc a = some (.ready pc)) (atT : t.pc a = some (.ready pc))
    (ctx : t.mem.context a = s.mem.context a) (empty : (X.footprint a pc s.mem).isEmpty = true)
    (mv : X.move0 s a = some sa) :
    (X.footprint a pc t.mem).isEmpty = true ∧
    ∃ (A : AgentContext) (occ : Occurrence) (cur : Option (Cursor P)), occ.event? = none ∧
      sa = { s with mem := { s.mem with context := Function.update s.mem.context a A },
                    history := s.history ++ [occ], pc := Function.update s.pc a cur } ∧
      X.move0 t a = some { t with
        mem := { t.mem with context := Function.update t.mem.context a A },
        history := t.history ++ [occ], pc := Function.update t.pc a cur } := by
  have fs := H.footprints a pc
  unfold move0 at mv
  rw [atS] at mv
  dsimp only at mv
  split at mv
  · rename_i ok
    obtain ⟨m, run, rfl⟩ := Option.map_eq_some_iff.mp mv
    have none_in : ∀ σ p, (X.footprint a pc σ).isEmpty = true →
        p ∉ ((l.program a).segment pc).reads σ ∪ ((l.program a).segment pc).writes σ := by
      intro σ p e h
      have := (X.footprint_iff a pc σ p).mp h
      rw [List.isEmpty_iff] at e; simp [e] at this
    have rS : ∀ p, p ∉ ((l.program a).segment pc).reads s.mem := fun p h => none_in _ p empty (.inl h)
    have wS : ∀ p, p ∉ ((l.program a).segment pc).writes s.mem :=
      fun p h => none_in _ p empty (.inr h)
    have loc : DistState.SameLocal ((l.program a).segment pc).agent s.mem t.mem := by
      rw [ok.1]; exact sameLocal_of_context ctx.symm
    obtain ⟨hr, hw, det⟩ := fs.reads_determine s.mem t.mem (fun p h => (rS p h).elim) loc
    obtain ⟨m', run', -, same'⟩ := det m run
    have shape : ∀ σ σ', ((l.program a).segment pc).run σ = some σ' →
        (∀ p, p ∉ ((l.program a).segment pc).writes σ) →
        σ' = { σ with context := Function.update σ.context a (σ'.context a) } := by
      intro σ σ' r nw
      obtain ⟨⟨B, e⟩, -⟩ := fs.confined σ σ' r
      rw [ok.1] at e
      apply distState_ext
      · rw [e]; exact setView_numRanks σ a B
      · intro q; exact fs.frame σ σ' r q (nw q)
      · intro y
        by_cases hy : y = a
        · subst hy; simp
        · show σ'.context y = Function.update σ.context a (σ'.context a) y
          rw [Function.update_of_ne hy, e]; exact setView_context_ne σ hy B
    have hm := shape _ _ run wS
    have hm' := shape _ _ run' (by rw [hw]; exact wS)
    have hA : m'.context a = m.context a := by
      rw [ok.1] at same'
      by_cases nr : ∀ r, a ≠ .rank r
      · exact (context_of_sameLocal same' nr).symm
      · obtain ⟨r, rfl⟩ : ∃ r, a = .rank r := by simpa using nr
        obtain ⟨⟨B, e⟩, -⟩ := fs.confined _ _ run
        obtain ⟨⟨B', e'⟩, -⟩ := fs.confined _ _ run'
        rw [ok.1] at e e'
        rw [e, e']; exact ctx
    have emptyT : (X.footprint a pc t.mem).isEmpty = true := by
      rw [List.isEmpty_iff, List.eq_nil_iff_forall_not_mem]
      intro p hp
      have := (X.footprint_iff a pc t.mem p).mpr hp
      rw [hr, hw] at this
      exact none_in _ p empty this
    have nextEq := H.localNext a pc s.mem t.mem (fun p h => (rS p h).elim) loc
    refine ⟨emptyT, m.context a,
      .segment a (((l.program a).segment pc).reads s.mem) (((l.program a).segment pc).writes s.mem),
      ((l.program a).next pc s.mem).cursor, rfl, ?_, ?_⟩
    · rw [← hm]
    · unfold move0; rw [atT]; dsimp only
      rw [if_pos ⟨ok.1, by rw [List.isEmpty_iff] at emptyT; simp [emptyT]⟩, run', Option.map_some]
      rw [hm', hA, hr, hw, nextEq]
  · contradiction

/-- The invisible move of a group of fences: it changes only its agent's cursor and the
history, and it is the same move in every configuration with the same cursor. -/
theorem move_fences {s sa : Config P} {a : Agent} {h : Emission} {tl k}
    (atS : s.pc a = some (.waiting h tl k)) (fences : Fences (h :: tl))
    (mv : X.move0 s a = some sa) : ∃ vs,
      sa = { s with history := s.history ++ (h :: tl).map (.issued a),
                    pc := Function.update s.pc a (some (.ready (k vs))) } ∧
      ∀ t : Config P, t.pc a = s.pc a → X.move0 t a = some { t with
        history := t.history ++ (h :: tl).map (.issued a),
        pc := Function.update t.pc a (some (.ready (k vs))) } := by
  unfold move0 at mv
  rw [atS] at mv
  dsimp only at mv
  split at mv
  · rename_i owned
    obtain ⟨⟨f, vs⟩, fired, rfl⟩ := Option.map_eq_some_iff.mp mv
    obtain ⟨rfl, -⟩ := groupC_fences fences fired s.toMachine
    refine ⟨vs, rfl, fun t pcT => ?_⟩
    unfold move0; rw [pcT, atS]; dsimp only
    rw [if_pos owned, (groupC_fences fences fired t.toMachine).2]
    rfl
  · contradiction

/-- C1 for an invisible move: it commutes with a move of any other agent, up to `Same`,
and stays invisible. -/
theorem move_comm (H : ReduceSound l) {s sa sb : Config P} {a b : Agent} (ne : a ≠ b)
    (inv : X.invisible s a = true) (ma : X.move0 s a = some sa) (mb : X.move0 s b = some sb) :
    ∃ u v, X.move0 sa b = some u ∧ X.move0 sb a = some v ∧ Same u v ∧ X.invisible sb a = true := by
  obtain ⟨⟨-, bctx, bpc, bpend⟩, -⟩ := X.move_ctx H s.mem.context (t := s) rfl rfl rfl rfl rfl mb
  have pcA : sb.pc a = s.pc a := by rw [bpc, Function.update_of_ne ne]
  unfold invisible at inv
  split at inv
  · rename_i pc atS
    obtain ⟨emptyB, A, occ, cur, occE, hsa, mva⟩ :=
      X.move_segment H atS (pcA.trans atS) (bctx a ne) inv ma
    subst hsa
    obtain ⟨-, u, L, mu, umem, upc, upend, sh, uh⟩ :=
      X.move_ctx H (Function.update s.mem.context a A) (t := { s with
          mem := { s.mem with context := Function.update s.mem.context a A },
          history := s.history ++ [occ], pc := Function.update s.pc a cur })
        (Function.update_of_ne (Ne.symm ne) _ _) rfl (Function.update_of_ne (Ne.symm ne) _ _) rfl
        (by simp [Machine.trace, List.filterMap_append, occE]) mb
    refine ⟨u, _, mu, mva, ⟨?_, ?_, upend, ?_⟩, ?_⟩
    · rw [umem]
      refine distState_ext ?_ ?_ ?_
      · rfl
      · intro _; rfl
      intro y
      show Function.update (Function.update s.mem.context a A) b (sb.mem.context b) y =
        Function.update sb.mem.context a A y
      by_cases ya : y = a
      · subst ya; simp [Function.update_of_ne ne]
      · by_cases yb : y = b
        · subst yb; simp [Function.update_of_ne ya]
        · simp [Function.update_of_ne ya, Function.update_of_ne yb, bctx y yb]
    · rw [upc, bpc]; dsimp only
      rw [Function.update_comm ne]; simp
    · simp only [Machine.trace, uh, sh, List.filterMap_append, List.append_assoc,
        List.filterMap_cons, occE, List.filterMap_nil]
      simp
    · unfold invisible; rw [pcA, atS]; exact emptyB
  · rename_i h tl k atS
    rw [Bool.and_eq_true] at inv
    obtain ⟨pe, inv⟩ := inv
    have fences := fences_of_all inv
    obtain ⟨vs, hsa, mva⟩ := X.move_fences atS fences ma
    subst hsa
    obtain ⟨-, u, L, mu, umem, upc, upend, sh, uh⟩ :=
      X.move_ctx H s.mem.context (t := { s with
          history := s.history ++ (h :: tl).map (.issued a),
          pc := Function.update s.pc a (some (.ready (k vs))) })
        (Function.update_of_ne (Ne.symm ne) _ _) rfl rfl rfl
        (by
          show ((s.history ++ (h :: tl).map (Occurrence.issued a)).filterMap Occurrence.event?).filter nonFence = _
          rw [List.filterMap_append, List.filter_append, fences_filter fences, List.append_nil]
          try rfl) mb
    refine ⟨u, _, mu, mva sb pcA, ⟨?_, ?_, upend, ?_⟩, ?_⟩
    · rw [umem]
      show _ = sb.mem
      have : Function.update s.mem.context b (sb.mem.context b) = sb.mem.context := by
        funext y
        by_cases hy : y = b
        · subst hy; simp
        · rw [Function.update_of_ne hy, bctx y hy]
      rw [this]
    · rw [upc, bpc]; dsimp only
      rw [Function.update_comm ne]; simp
    · simp only [Machine.trace, uh, sh, List.filterMap_append, List.append_assoc,
        List.filter_append, fences_filter fences]
      simp
    · unfold invisible; rw [pcA, atS]; simp only [bpend, pe, inv, Bool.and_self]
  · contradiction

end Explorable

/-! ## Runs of moves -/

/-- A run of `move`s of listed agents. -/
inductive MRun {l : Launch P} (X : Explorable l) : Config P → List Agent → Config P → Prop
  | nil (s : Config P) : MRun X s [] s
  | cons {s t u : Config P} {a : Agent} {as : List Agent} : a ∈ X.agents → X.move0 s a = some t →
      MRun X t as u → MRun X s (a :: as) u

theorem MRun.append {l : Launch P} {X : Explorable l} {s m f : Config P} {as bs : List Agent}
    (r1 : MRun X s as m) (r2 : MRun X m bs f) : MRun X s (as ++ bs) f := by
  induction r1 with
  | nil => exact r2
  | cons mem mv _ ih => exact .cons mem mv (ih r2)

namespace Explorable
variable {l : Launch P} (X : Explorable l)

theorem mrun_split {s f : Config P} {as bs : List Agent} (run : MRun X s (as ++ bs) f) :
    ∃ m, MRun X s as m ∧ MRun X m bs f := by
  induction as generalizing s with
  | nil => exact ⟨s, .nil s, run⟩
  | cons a as ih =>
    cases run with
    | cons mem mv rest =>
      obtain ⟨m, r1, r2⟩ := ih rest
      exact ⟨m, .cons mem mv r1, r2⟩

theorem mrun_same (H : ReduceSound l) {s t f : Config P} {as : List Agent} (same : Same s t)
    (run : MRun X s as f) : ∃ g, MRun X t as g ∧ Same f g := by
  induction run generalizing t with
  | nil => exact ⟨t, .nil t, same⟩
  | cons mem mv _ ih =>
    obtain ⟨t1, mv', s1⟩ := X.move_same H same mv
    obtain ⟨g, run', sg⟩ := ih s1
    exact ⟨g, .cons mem mv' run', sg⟩

/-- A run that does not move `a` can move `a` first. -/
theorem chain_skip (H : ReduceSound l) {s sa f : Config P} {a : Agent} {as : List Agent}
    (inv : X.invisible s a = true) (ma : X.move0 s a = some sa) (run : MRun X s as f)
    (notIn : a ∉ as) :
    ∃ fa g, X.move0 f a = some fa ∧ X.invisible f a = true ∧ MRun X sa as g ∧ Same g fa := by
  induction run generalizing sa with
  | nil s => exact ⟨sa, sa, ma, inv, .nil sa, Same.refl sa⟩
  | @cons s t u b bs mem mb rest ih =>
    have ne : a ≠ b := fun e => notIn (e ▸ List.mem_cons_self)
    obtain ⟨u1, v1, mu, mv, uv, inv1⟩ := X.move_comm H ne inv ma mb
    obtain ⟨fa, g, mf, invf, run', gfa⟩ :=
      ih inv1 mv (fun h => notIn (List.mem_cons_of_mem _ h))
    obtain ⟨g', run'', gg⟩ := X.mrun_same H uv.symm run'
    exact ⟨fa, g', mf, invf, .cons mem mu run'', gg.symm.trans gfa⟩

/-- A run that moves `a` can move `a` first and skip its first later move of `a`. -/
theorem chain_split (H : ReduceSound l) {s sa f : Config P} {a : Agent} {pre post : List Agent}
    (inv : X.invisible s a = true) (ma : X.move0 s a = some sa)
    (run : MRun X s (pre ++ a :: post) f) (notIn : a ∉ pre) :
    ∃ g, MRun X sa (pre ++ post) g ∧ Same g f := by
  obtain ⟨m, r1, r2⟩ := X.mrun_split run
  obtain ⟨ma', g1, mm, -, r1', same1⟩ := X.chain_skip H inv ma r1 notIn
  cases r2 with
  | cons _ mv rest =>
    rw [mm] at mv
    cases mv
    obtain ⟨g, r3, same3⟩ := X.mrun_same H same1.symm rest
    exact ⟨g, r1'.append r3, same3.symm⟩

private theorem split_first {a : Agent} {as : List Agent} (h : a ∈ as) :
    ∃ pre post, as = pre ++ a :: post ∧ a ∉ pre := by
  induction as with
  | nil => simp at h
  | cons x xs ih =>
    by_cases e : x = a
    · exact ⟨[], xs, by simp [e], by simp⟩
    · obtain ⟨pre, post, rfl, n⟩ := ih (by simpa [Ne.symm e] using h)
      exact ⟨x :: pre, post, rfl, by simp [Ne.symm e, n]⟩

theorem complete_same {s t : Config P} (h : Same s t) (fin : Complete s) : Complete t :=
  ⟨fun a => h.pc ▸ fin.1 a, fun o ho => fin.2 o (h.pending ▸ ho)⟩

/-! ## The reduced search -/

private theorem leaves_eq (r : Bool) (n : Nat) (s : Config P) :
    leaves X r n s =
      if (X.choose r s).isEmpty then [([], s, if X.done s then .complete else .stuck)] else
      match n with
      | 0 => [([], s, .cutoff)]
      | n + 1 => (X.choose r s).flatMap fun ct =>
          (leaves X r n ct.2).map fun r => (ct.1 :: r.1, r.2) := by
  rw [leaves.eq_def]; rfl

private theorem choose_true_cases (s : Config P) : X.choose true s = X.moves s ∨
    ∃ a sa, X.choose true s = [(.agent a, sa)] ∧ (.agent a, sa) ∈ X.moves s ∧
      X.invisible s a = true := by
  unfold choose
  rw [if_pos rfl]
  split
  · rename_i ct found
    right
    obtain ⟨c, t⟩ := ct
    have mem := List.mem_of_find?_eq_some found
    have pred := List.find?_some found
    cases c with
    | agent a => exact ⟨a, t, rfl, mem, pred⟩
    | delivery n => simp at pred
  · left; rfl

private theorem search_empty {s : Config P} (w : X.Within s) (free : X.TransferFree s)
    (empty : (X.choose true s).isEmpty = true) {m : Nat} :
    ∀ as f, MRun X s as f → Complete f →
      ∃ cs f', (cs, f', Status.complete) ∈ leaves X true m s ∧ f'.mem = f.mem := by
  have nil : ∀ as u, MRun X s as u → u = s := by
    intro as u run
    cases run with
    | nil => rfl
    | cons mem mv _ =>
      have : (Choice.agent _, _) ∈ X.moves s := (X.mem_moves free).mpr ⟨_, mem, rfl, mv⟩
      rw [X.choose_isEmpty, List.isEmpty_iff] at empty
      simp [empty] at this
  intro as f run fin
  obtain rfl := nil as f run
  refine ⟨[], f, ?_, rfl⟩
  rw [leaves_eq]
  simp [empty, (X.done_iff w).mpr fin]

/-- A searched `TransferFree` configuration with nothing truncated below it: every complete
configuration reachable by moves has a complete leaf with the same memory. -/
theorem reduced_search (H : ReduceSound l) (m : Nat) : ∀ s : Config P, X.Within s →
    X.TransferFree s → (∀ r ∈ leaves X true m s, r.2.2 = .complete ∨ r.2.2 = .stuck) →
    ∀ as f, MRun X s as f → Complete f →
      ∃ cs f', (cs, f', Status.complete) ∈ leaves X true m s ∧ f'.mem = f.mem := by
  induction m with
  | zero =>
    intro s w free clean
    by_cases empty : (X.choose true s).isEmpty = true
    · exact X.search_empty w free empty
    · have := clean ([], s, .cutoff) (by rw [leaves_eq]; simp [empty])
      simp at this
  | succ n ih =>
    intro s w free clean
    by_cases empty : (X.choose true s).isEmpty = true
    · exact X.search_empty w free empty
    have child : ∀ c t, (c, t) ∈ X.choose true s → X.Within t ∧ X.TransferFree t ∧
        ∀ r ∈ leaves X true n t, r.2.2 = .complete ∨ r.2.2 = .stuck := by
      intro c t mem
      obtain ⟨b, inA, -, mb⟩ := (X.mem_moves free).mp (X.choose_sub mem)
      refine ⟨X.within_step w (X.moves_sound (X.choose_sub mem)), X.free_move H free inA mb,
        fun r hr => clean (c :: r.1, r.2) ?_⟩
      rw [leaves_eq]
      simp only [empty, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map]
      exact ⟨(c, t), mem, r, hr, rfl⟩
    have lift : ∀ c t cs f, (c, t) ∈ X.choose true s → (cs, f, Status.complete) ∈ leaves X true n t →
        (c :: cs, f, Status.complete) ∈ leaves X true (n + 1) s := by
      intro c t cs f mem leaf
      rw [leaves_eq]
      simp only [empty, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map]
      exact ⟨(c, t), mem, _, leaf, rfl⟩
    rcases X.choose_true_cases s with ch | ⟨a, sa, ch, inM, inv⟩
    · have inC : ∀ b t, b ∈ X.agents → X.move0 s b = some t → (Choice.agent b, t) ∈ X.choose true s :=
        fun b t mem mv => by rw [ch]; exact (X.mem_moves free).mpr ⟨b, mem, rfl, mv⟩
      intro as f run fin
      cases run with
      | nil =>
        exfalso
        rw [X.choose_isEmpty] at empty
        obtain ⟨⟨c, t⟩, mem⟩ := List.exists_mem_of_ne_nil _ (by simpa [List.isEmpty_iff] using empty)
        obtain ⟨b, -, rfl, mv⟩ := (X.mem_moves free).mp mem
        rw [X.move_none (fin.1 b)] at mv
        cases mv
      | cons mem mv rest =>
        obtain ⟨wc, fc, cc⟩ := child _ _ (inC _ _ mem mv)
        obtain ⟨cs, f', leaf, eq⟩ := ih _ wc fc cc _ _ rest fin
        exact ⟨_, f', lift _ _ _ _ (inC _ _ mem mv) leaf, eq⟩
    · obtain ⟨a', -, e, ma⟩ := (X.mem_moves free).mp inM
      cases e
      have inC : (Choice.agent a, sa) ∈ X.choose true s := by rw [ch]; exact List.mem_singleton_self _
      obtain ⟨wA, fA, cleanA⟩ := child _ _ inC
      have IB := ih sa wA fA cleanA
      intro as f run fin
      by_cases hin : a ∈ as
      · obtain ⟨pre, post, rfl, npre⟩ := split_first hin
        obtain ⟨g, rg, sg⟩ := X.chain_split H inv ma run npre
        obtain ⟨cs, f', leaf, eq⟩ := IB _ _ rg (complete_same sg.symm fin)
        exact ⟨_, f', lift _ _ _ _ inC leaf, eq.trans sg.mem⟩
      · obtain ⟨fa, -, mf, -⟩ := X.chain_skip H inv ma run hin
        rw [X.move_none (fin.1 a)] at mf
        cases mf

/-- A run of `step`s from a listed `TransferFree` configuration is a run of moves. -/
theorem run_moves (H : ReduceSound l) {s t : Config P} {cs : Schedule} (w : X.Within s)
    (free : X.TransferFree s) (run : Run l s cs t) : ∃ as, MRun X s as t := by
  induction run with
  | nil s => exact ⟨[], .nil s⟩
  | @cons s t u c cs mv rest ih =>
    obtain ⟨b, mem, rfl, mb⟩ := (X.mem_moves free).mp (X.moves_complete w mv)
    obtain ⟨as, r⟩ := ih (X.within_step w mv) (X.free_move H free mem mb)
    exact ⟨b :: as, .cons mem mb r⟩

end Explorable

/-- With the reduction and no truncation, the observation of every complete `Run` from a
launch that meets `ReduceSound` is a reported final state. -/
theorem explore_reduce_complete {l : Launch P} (H : ReduceSound l) (X : Explorable l)
    {σ : DistState} {obs : List (String × Addr)} {fuel : Nat}
    (untruncated : (explore X σ obs fuel true).truncated = false)
    {cs : Schedule} {f : Config P} (run : Run l (l.initial σ) cs f) (fin : Complete f) :
    observe obs f ∈ (explore X σ obs fuel true).finals := by
  have clean : ∀ r ∈ leaves X true fuel (l.initial σ), r.2.2 = .complete ∨ r.2.2 = .stuck := by
    intro r hr
    simp only [explore, List.any_eq_false, beq_iff_eq] at untruncated
    obtain ⟨a, b, st⟩ := r
    cases st
    · exact .inl rfl
    · exact .inr rfl
    · exact absurd rfl (untruncated _ hr)
  obtain ⟨as, r⟩ := X.run_moves H (X.within_initial σ) (X.free_initial σ) run
  obtain ⟨cs', f', leaf, eq⟩ :=
    X.reduced_search H fuel _ (X.within_initial σ) (X.free_initial σ) clean _ _ r fin
  simp only [explore, List.mem_eraseDups, List.mem_map, List.mem_filter]
  exact ⟨(cs', f', .complete), ⟨leaf, rfl⟩, by simp [observe, eq]⟩

end VeriTile.Dist.Explore
