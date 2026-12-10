/- C-I2.1 follow-up (#1337). The explorer's reduction keeps every final state.

`Explorable.choose` with `reduce` follows only the first invisible move of a configuration:
an empty-footprint segment, or a group of fences only while no transfer is pending.
`explore_reduce_complete` proves that this loses no final state, deliveries included: if the
reduced report is not truncated, the observation of every complete `Run` from the launch is
one of its `finals`. Three premises on the launch (`ReduceSound`): every segment is
`Segment.FootprintSound` and every program is `AgentProgram.NextLocal` (two fields of
`SoundLaunch`), and the launch writes cells with the canonical `putCell` (a premise of the
signed C1, `step_comm_canonical_reachable`).

Proof outline. Let the reduced search fire the invisible move of `a` at `s`, and let a
complete run from `s` fire it later, or never. Replay the run's other moves and deliveries
from the reduced configuration (`lag_run`). The two sides then differ in the context and
cursor of `a` until the run fires the move of `a`, and always in positions of the history:
the invisible move's occurrences sit earlier on the reduced side, so its pending transfers
have other starts. `Lags` relates the machines: the same pending transfers up to their starts,
the same trace up to fences (`value_filter`: fences count nothing; `inFlightB_congr`), and every
shmem fence after a pending start or between two pending starts on the reduced side is one on
the run's side too. So the reduced side has no more `PendingFence` and `FencedBefore` than the
run (`pendingFenceB_lags`, `fencedBeforeB_lags`), and each move or delivery of the run is one of
the reduced side (`move_sim`, `deliver_sim`). An empty-footprint segment adds no fence; a fence
group fires only while nothing is pending, so it lies before every later start. That is where
the reduction needs F1 (#1401): fired while a transfer is pending, the fence would order that
transfer before later ones on the reduced side only (review of #1406). The run's own move of
`a` adds history on the run's side only, which `Lags` allows (`Lags.right`). An induction over
the reduced search (`reduced_search`) then gives a complete leaf with the same memory.

The proof does not use the C1 theorems of #51 or the suffix simulation of #1333, which
assume the whole `SoundLaunch` (whose run-level fields the explored tests do not discharge);
the invisible moves need only the commutation above. The context lemmas below also exist in
`VeriTile/Staging/Dist/StepComm.lean`; they are proved again here, as a `VeriTileDist` module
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

section Fire
variable {l : Launch P}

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

private theorem fireT_free {s : Machine} {x : Emission} (hx : initiates x.event = false) :
    fireT l s x = (fireC l s x).map fun r => (r.1, s.pending, r.2) := by
  obtain ⟨a, e, d⟩ := x
  cases e <;> simp [initiates] at hx <;> cases d <;> rfl


end Fire

/-- `Transfer.pending` ignores fences. -/
theorem pending_filter (t : Transfer) (tr : Trace) :
    t.pending (tr.filter nonFence) = t.pending tr := by
  unfold Transfer.pending
  rw [List.countP_filter, List.countP_filter]
  congr 1 <;> apply List.countP_congr <;> intro x _ <;> obtain ⟨a, e⟩ := x <;> cases e <;>
    simp [nonFence]

theorem inFlightB_congr {tr tr' : Trace} (h : tr.filter nonFence = tr'.filter nonFence)
    (p : Addr) : inFlightB tr p = inFlightB tr' p := by
  apply Bool.eq_iff_iff.mpr
  rw [inFlightB_iff, inFlightB_iff]
  constructor <;> rintro ⟨t, pos, mem⟩ <;> refine ⟨t, ?_, mem⟩
  · rw [← pending_filter, ← h, pending_filter]; exact pos
  · rw [← pending_filter, h, pending_filter]; exact pos

theorem mem_eq_of {σ τ : DistState} (c : τ.cell = σ.cell) (n : τ.numRanks = σ.numRanks) :
    τ = { σ with context := τ.context } := by
  cases σ; cases τ; simp_all

/-! ## Fence positions -/

/-- A shmem fence of `c` in `h` after position `lo`. -/
def FenceAfter (h : List Occurrence) (lo : Nat) (c : Agent) : Prop :=
  ∃ i, lo < i ∧ shmemFenceAt h i = some c

/-- A shmem fence of `c` in `h` strictly between positions `lo` and `hi`. -/
def FenceIn (h : List Occurrence) (lo hi : Nat) (c : Agent) : Prop :=
  ∃ i, lo < i ∧ i < hi ∧ shmemFenceAt h i = some c

theorem shmemFenceAt_lt {h : List Occurrence} {i : Nat} {c : Agent}
    (e : shmemFenceAt h i = some c) : i < h.length := by
  by_contra no
  simp [shmemFenceAt, List.getElem?_eq_none (Nat.le_of_not_lt no)] at e

theorem shmemFenceAt_append {h : List Occurrence} (L : List Occurrence) {i : Nat}
    (lt : i < h.length) : shmemFenceAt (h ++ L) i = shmemFenceAt h i := by
  unfold shmemFenceAt; rw [List.getElem?_append_left lt]

theorem shmemFenceAt_last (h h' : List Occurrence) (o : Occurrence) :
    shmemFenceAt (h ++ [o]) h.length = shmemFenceAt (h' ++ [o]) h'.length := by
  unfold shmemFenceAt; simp

/-- No occurrence of `L` is a shmem fence. -/
def NoShmemFence (L : List Occurrence) : Prop :=
  ∀ o ∈ L, ∀ a m, o.event? ≠ some (a, .fence (.shmem m))

theorem shmemFenceAt_append_none {h L : List Occurrence} (nf : NoShmemFence L) (i : Nat) :
    shmemFenceAt (h ++ L) i = shmemFenceAt h i := by
  by_cases lt : i < h.length
  · exact shmemFenceAt_append L lt
  · have ge := Nat.le_of_not_lt lt
    have noneH : ∀ a, shmemFenceAt h i ≠ some a := fun a e => lt (shmemFenceAt_lt e)
    have noneL : ∀ a, shmemFenceAt (h ++ L) i ≠ some a := by
      intro a e
      obtain ⟨m, ev⟩ := shmemFenceAt_eq.mp e
      rw [List.getElem?_append_right ge] at ev
      cases e' : L[i - h.length]? with
      | none => rw [e'] at ev; cases ev
      | some o => rw [e'] at ev; exact nf o (List.mem_of_getElem? e') a m ev
    cases e1 : shmemFenceAt (h ++ L) i with
    | none =>
      cases e2 : shmemFenceAt h i with
      | none => rfl
      | some a => exact absurd e2 (noneH a)
    | some a => exact absurd e1 (noneL a)

theorem quiet_noShmemFence {L : List Occurrence} (q : ∀ o ∈ L, o.event? = none) :
    NoShmemFence L := fun o ho a m e => by rw [q o ho] at e; cases e

theorem FenceAfter.append {h : List Occurrence} {lo : Nat} {c : Agent} (L : List Occurrence)
    (f : FenceAfter h lo c) : FenceAfter (h ++ L) lo c := by
  obtain ⟨i, lt, e⟩ := f
  exact ⟨i, lt, by rw [shmemFenceAt_append L (shmemFenceAt_lt e)]; exact e⟩

theorem FenceIn.append {h : List Occurrence} {lo hi : Nat} {c : Agent} (L : List Occurrence)
    (f : FenceIn h lo hi c) : FenceIn (h ++ L) lo hi c := by
  obtain ⟨i, lt, lt', e⟩ := f
  exact ⟨i, lt, lt', by rw [shmemFenceAt_append L (shmemFenceAt_lt e)]; exact e⟩

theorem fenceAfter_iff {h : List Occurrence} {lo : Nat} {c : Agent} :
    ((List.range h.length).any fun i => decide (lo < i) && shmemFenceAt h i == some c) = true ↔
      FenceAfter h lo c := by
  simp only [List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq,
    FenceAfter]
  exact ⟨fun ⟨i, _, lt, e⟩ => ⟨i, lt, e⟩, fun ⟨i, lt, e⟩ => ⟨i, shmemFenceAt_lt e, lt, e⟩⟩

theorem fenceIn_iff {h : List Occurrence} {lo hi : Nat} {x y : Agent} :
    ((List.range h.length).any fun i => decide (lo < i) && decide (i < hi) &&
      match shmemFenceAt h i with
      | some c => coversB c x && coversB c y
      | none => false) = true ↔
      ∃ c, FenceIn h lo hi c ∧ coversB c x = true ∧ coversB c y = true := by
  simp only [List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨i, -, ⟨lt, lt'⟩, m⟩
    split at m
    · rename_i c e
      simp only [Bool.and_eq_true] at m
      exact ⟨c, ⟨i, lt, lt', e⟩, m.1, m.2⟩
    · contradiction
  · rintro ⟨c, ⟨i, lt, lt', e⟩, cx, cy⟩
    exact ⟨i, shmemFenceAt_lt e, ⟨lt, lt'⟩, by rw [e]; simp [cx, cy]⟩

/-! ## The reduced side lags behind the run's -/

/-- A pending transfer of the run's side with its start on the reduced side. -/
def relabel (p : Outstanding × Nat) : Outstanding := { p.1 with start := p.2 }

/-- Every pending transfer starts inside the history. -/
def Started (s : Machine) : Prop := ∀ o ∈ s.pending, o.start < s.history.length

/-- `t` (the reduced side) has the pending transfers of `s` (the run's side), with the starts
`ps` pairs them with, the same trace up to fences, and no shmem fence after a pending start or
between two pending starts that `s` does not have too. -/
structure Lags (ps : List (Outstanding × Nat)) (t s : Machine) : Prop where
  trace : t.trace.filter nonFence = s.trace.filter nonFence
  tpend : t.pending = ps.map relabel
  spend : s.pending = ps.map Prod.fst
  tlt : ∀ p ∈ ps, p.2 < t.history.length
  slt : ∀ p ∈ ps, p.1.start < s.history.length
  after : ∀ p ∈ ps, ∀ c, FenceAfter t.history p.2 c → FenceAfter s.history p.1.start c
  between : ∀ p ∈ ps, ∀ q ∈ ps, ∀ c, FenceIn t.history p.2 q.2 c →
    FenceIn s.history p.1.start q.1.start c

theorem Lags.refl {s : Machine} (st : Started s) :
    Lags (s.pending.map fun o => (o, o.start)) s s where
  trace := rfl
  tpend := by rw [List.map_map]; exact (List.map_id _).symm
  spend := by rw [List.map_map]; exact (List.map_id _).symm
  tlt p hp := by obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hp; exact st o ho
  slt p hp := by obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hp; exact st o ho
  after p hp _ h := by obtain ⟨o, -, rfl⟩ := List.mem_map.mp hp; exact h
  between p hp q hq _ h := by
    obtain ⟨o, -, rfl⟩ := List.mem_map.mp hp
    obtain ⟨o', -, rfl⟩ := List.mem_map.mp hq
    exact h

/-- Both sides issue the same occurrence; `new` are the transfers it initiates, which start
at the current end of each history. -/
theorem Lags.issue {ps : List (Outstanding × Nat)} {t s : Machine} (lg : Lags ps t s)
    (o : Occurrence) (new : List Outstanding) (hnew : ∀ x ∈ new, x.start = s.history.length)
    (memT memS : DistState) :
    Lags (new.map (fun x => (x, t.history.length)) ++ ps)
      ⟨memT, t.history ++ [o], new.map (fun x => { x with start := t.history.length }) ++ t.pending⟩
      ⟨memS, s.history ++ [o], new ++ s.pending⟩ := by
  have cases_ : ∀ p ∈ new.map (fun x => (x, t.history.length)) ++ ps,
      (p.2 = t.history.length ∧ p.1.start = s.history.length) ∨ p ∈ ps := by
    intro p hp
    rcases List.mem_append.mp hp with h | h
    · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp h; exact .inl ⟨rfl, hnew x hx⟩
    · exact .inr h
  have last : ∀ i c, shmemFenceAt (t.history ++ [o]) i = some c →
      shmemFenceAt t.history i = some c ∨
        (i = t.history.length ∧ shmemFenceAt (s.history ++ [o]) s.history.length = some c) := by
    intro i c e
    have lt := shmemFenceAt_lt e
    simp only [List.length_append, List.length_singleton] at lt
    rcases Nat.lt_or_ge i t.history.length with h | h
    · left; rw [← shmemFenceAt_append [o] h]; exact e
    · right
      obtain rfl : i = t.history.length := by omega
      exact ⟨rfl, by rw [shmemFenceAt_last s.history t.history o]; exact e⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · show ((t.history ++ [o]).filterMap _).filter _ = ((s.history ++ [o]).filterMap _).filter _
    rw [List.filterMap_append, List.filterMap_append, List.filter_append, List.filter_append]
    exact congrArg (· ++ _) lg.trace
  · simp [lg.tpend, Function.comp_def, relabel]
  · simp [lg.spend, Function.comp_def]
  · intro p hp
    simp only [List.length_append, List.length_singleton]
    rcases cases_ p hp with ⟨e, -⟩ | h
    · omega
    · have := lg.tlt p h; omega
  · intro p hp
    simp only [List.length_append, List.length_singleton]
    rcases cases_ p hp with ⟨-, e⟩ | h
    · omega
    · have := lg.slt p h; omega
  · intro p hp c ⟨i, lt, e⟩
    rcases cases_ p hp with ⟨e1, -⟩ | h
    · have := shmemFenceAt_lt e
      simp only [List.length_append, List.length_singleton] at this
      omega
    · rcases last i c e with e' | ⟨rfl, e'⟩
      · exact (lg.after p h c ⟨i, lt, e'⟩).append [o]
      · exact ⟨_, lg.slt p h, e'⟩
  · intro p hp q hq c ⟨i, lt, lt', e⟩
    rcases cases_ q hq with ⟨eq1, eq2⟩ | hq'
    · rw [eq1] at lt'
      have e' : shmemFenceAt t.history i = some c := by rw [← shmemFenceAt_append [o] lt']; exact e
      rcases cases_ p hp with ⟨ep, -⟩ | hp'
      · omega
      · obtain ⟨j, lj, ej⟩ := lg.after p hp' c ⟨i, lt, e'⟩
        rw [eq2]
        exact ⟨j, lj, shmemFenceAt_lt ej, by rw [shmemFenceAt_append [o] (shmemFenceAt_lt ej)]; exact ej⟩
    · have qlt := lg.tlt q hq'
      have e' : shmemFenceAt t.history i = some c := by
        rw [← shmemFenceAt_append [o] (by omega)]; exact e
      rcases cases_ p hp with ⟨ep, -⟩ | hp'
      · omega
      · exact (lg.between p hp' q hq' c ⟨i, lt, lt', e'⟩).append [o]

/-- Both sides issue occurrences that initiate nothing. -/
theorem Lags.same {ps : List (Outstanding × Nat)} {t s : Machine} (lg : Lags ps t s)
    (o : Occurrence) (memT memS : DistState) :
    Lags ps ⟨memT, t.history ++ [o], t.pending⟩ ⟨memS, s.history ++ [o], s.pending⟩ := by
  simpa using lg.issue o [] (by simp) memT memS

/-- The reduced side alone adds occurrences that are no events (an empty-footprint segment). -/
theorem Lags.left {ps : List (Outstanding × Nat)} {t s : Machine} (lg : Lags ps t s)
    {L : List Occurrence} (quiet : ∀ o ∈ L, o.event? = none) (memT : DistState) :
    Lags ps ⟨memT, t.history ++ L, t.pending⟩ s := by
  have nf := quiet_noShmemFence quiet
  have fa : ∀ lo c, FenceAfter (t.history ++ L) lo c ↔ FenceAfter t.history lo c := by
    intro lo c; simp only [FenceAfter, shmemFenceAt_append_none nf]
  have fi : ∀ lo hi c, FenceIn (t.history ++ L) lo hi c ↔ FenceIn t.history lo hi c := by
    intro lo hi c; simp only [FenceIn, shmemFenceAt_append_none nf]
  refine ⟨?_, lg.tpend, lg.spend, fun p hp => ?_, lg.slt, fun p hp c h => lg.after p hp c
    ((fa _ _).mp h), fun p hp q hq c h => lg.between p hp q hq c ((fi _ _ _).mp h)⟩
  · show ((t.history ++ L).filterMap _).filter _ = _
    rw [List.filterMap_append, List.filterMap_eq_nil_iff.mpr (fun o ho => quiet o ho),
      List.append_nil]
    exact lg.trace
  · have := lg.tlt p hp; simp only [List.length_append]; omega

/-- The run's side alone adds occurrences whose events are fences (its own invisible move). -/
theorem Lags.right {ps : List (Outstanding × Nat)} {t s : Machine} (lg : Lags ps t s)
    {L : List Occurrence} (fl : (L.filterMap Occurrence.event?).filter nonFence = [])
    (memS : DistState) : Lags ps t ⟨memS, s.history ++ L, s.pending⟩ := by
  refine ⟨?_, lg.tpend, lg.spend, lg.tlt, fun p hp => ?_, fun p hp c h => (lg.after p hp c h).append L,
    fun p hp q hq c h => (lg.between p hp q hq c h).append L⟩
  · show _ = ((s.history ++ L).filterMap _).filter _
    rw [List.filterMap_append, List.filter_append, fl, List.append_nil]
    exact lg.trace
  · have := lg.slt p hp; simp only [List.length_append]; omega

/-- Both sides deliver the paired transfer `p`. -/
theorem Lags.deliver {pre post : List (Outstanding × Nat)} {p : Outstanding × Nat} {t s : Machine}
    (lg : Lags (pre ++ p :: post) t s) (memT memS : DistState) :
    Lags (pre ++ post)
      ⟨memT, t.history ++ [.delivered p.1.owner p.1.transfer p.2],
        pre.map relabel ++ post.map relabel⟩
      ⟨memS, s.history ++ [.delivered p.1.owner p.1.transfer p.1.start],
        pre.map Prod.fst ++ post.map Prod.fst⟩ := by
  have sub : ∀ q ∈ pre ++ post, q ∈ pre ++ p :: post := by
    intro q hq
    rcases List.mem_append.mp hq with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
  have nf : ∀ (n : Nat), NoShmemFence [.delivered p.1.owner p.1.transfer n] := by
    intro n o ho a m e
    simp only [List.mem_singleton] at ho
    subst ho
    simp [Occurrence.event?] at e
  refine ⟨?_, (List.map_append ..).symm, (List.map_append ..).symm, fun q hq => ?_, fun q hq => ?_,
    fun q hq c h => ?_, fun q hq r hr c h => ?_⟩
  · show ((t.history ++ _).filterMap _).filter _ = ((s.history ++ _).filterMap _).filter _
    rw [List.filterMap_append, List.filterMap_append, List.filter_append, List.filter_append]
    exact congrArg (· ++ _) lg.trace
  · have := lg.tlt q (sub q hq); simp only [List.length_append]; omega
  · have := lg.slt q (sub q hq); simp only [List.length_append]; omega
  · simp only [FenceAfter, shmemFenceAt_append_none (nf _)] at h ⊢
    exact lg.after q (sub q hq) c h
  · simp only [FenceIn, shmemFenceAt_append_none (nf _)] at h ⊢
    exact lg.between q (sub q hq) r (sub r hr) c h

section Lagging
variable {l : Launch P}

/-- The reduced side holds back a member of a group only if the run's side does. -/
theorem pendingFenceB_lags {ps : List (Outstanding × Nat)} {t s : Machine} (lg : Lags ps t s)
    {x : Emission} (h : pendingFenceB t x = true) : pendingFenceB s x = true := by
  unfold pendingFenceB at h ⊢
  rw [lg.tpend] at h
  rw [lg.spend]
  rw [Bool.or_eq_true] at h ⊢
  rcases h with h | h
  · left
    split at h
    · rename_i p _
      obtain ⟨old, mem, h⟩ := List.any_eq_true.mp h
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp mem
      simp only [Bool.and_eq_true] at h
      obtain ⟨⟨⟨nbi, cov⟩, fa⟩, dst⟩ := h
      refine List.any_eq_true.mpr ⟨q.1, List.mem_map_of_mem hq, ?_⟩
      simp only [Bool.and_eq_true]
      exact ⟨⟨⟨nbi, cov⟩, fenceAfter_iff.mpr (lg.after q hq _ (fenceAfter_iff.mp fa))⟩, dst⟩
    · contradiction
  · right
    simp only [Bool.and_eq_true, List.any_eq_true, List.mem_map] at h ⊢
    obtain ⟨arr, old, ⟨q, hq, rfl⟩, own⟩ := h
    exact ⟨arr, q.1, ⟨q, hq, rfl⟩, own⟩

/-- The reduced side orders two pending transfers only if the run's side does. -/
theorem fencedBeforeB_lags {ps : List (Outstanding × Nat)} {t s : Machine} (lg : Lags ps t s)
    {p q : Outstanding × Nat} (hp : p ∈ ps) (hq : q ∈ ps)
    (h : fencedBeforeB t (relabel p) (relabel q) = true) :
    fencedBeforeB s p.1 q.1 = true := by
  unfold fencedBeforeB at h ⊢
  simp only [Bool.and_eq_true] at h ⊢
  obtain ⟨⟨⟨n1, n2⟩, fi⟩, dst⟩ := h
  obtain ⟨c, f, c1, c2⟩ := fenceIn_iff.mp fi
  exact ⟨⟨⟨n1, n2⟩, fenceIn_iff.mpr ⟨c, lg.between p hp q hq c f, c1, c2⟩⟩, dst⟩

theorem countC_congr {m m' : Machine} (cells : m'.mem.cell = m.mem.cell)
    (tr : m'.trace.filter nonFence = m.trace.filter nonFence) (c : Counter) :
    countC l m' c = countC l m c := by
  have cells' : ∀ q, m'.mem.cell q = m.mem.cell q := fun q => congrFun cells q
  cases c <;> simp only [countC, cells'] <;> rw [← value_filter _ m'.trace, tr, value_filter]

/-- `fireT` on a lagging machine: the same result, its initiations starting at its own end. -/
theorem fireT_sim (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v) {mt ms : Machine}
    (C : Agent → AgentContext) (memEq : mt.mem = { ms.mem with context := C })
    (tr : mt.trace.filter nonFence = ms.trace.filter nonFence) {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option MemCell} (h : fireT l ms x = some (mem, pend, v)) :
    ∃ new : List Outstanding, (∀ y ∈ new, y.start = ms.history.length) ∧ pend = new ++ ms.pending ∧
      mem.context = ms.mem.context ∧ mem.numRanks = ms.mem.numRanks ∧
      fireT l mt x = some ({ mem with context := C },
        new.map (fun y => { y with start := mt.history.length }) ++ mt.pending, v) := by
  cases hi : initiates x.event
  · rw [fireT_free hi] at h
    rw [fireT_free hi]
    obtain ⟨⟨mem', v'⟩, fired, eq⟩ := Option.map_eq_some_iff.mp h
    simp only [Prod.mk.injEq] at eq
    obtain ⟨rfl, rfl, rfl⟩ := eq
    obtain ⟨c1, n1, fired'⟩ := fireC_ctx canonical C memEq tr fired
    exact ⟨[], by simp, by simp, c1, n1, by simp [fired']⟩
  · obtain ⟨a, e, d⟩ := x
    cases e <;> simp only [initiates, reduceCtorEq] at hi
    rename_i t
    cases d <;> simp only [fireT, fireC, Option.map_none, reduceCtorEq] at h
    split at h
    · rename_i sizes
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      refine ⟨[_], by simp, rfl, rfl, rfl, ?_⟩
      simp only [fireT, if_pos sizes, memEq]
      rfl
    · contradiction

/-- `groupC` on a lagging machine: the same result, with that machine's contexts. -/
theorem groupC_sim (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v) {a : Agent}
    {es : List Emission} {mt ms fs : Machine} {vs : List (Option MemCell)}
    {ps : List (Outstanding × Nat)} (C : Agent → AgentContext)
    (memEq : mt.mem = { ms.mem with context := C }) (lg : Lags ps mt ms)
    (h : groupC l a ms es = some (fs, vs)) :
    fs.mem.context = ms.mem.context ∧ fs.mem.numRanks = ms.mem.numRanks ∧
      ∃ ft ps', groupC l a mt es = some (ft, vs) ∧ ft.mem = { fs.mem with context := C } ∧
        Lags ps' ft fs := by
  induction es generalizing mt ms ps fs vs with
  | nil =>
    simp only [groupC, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨rfl, rfl, mt, ps, rfl, memEq, lg⟩
  | cons x xs ih =>
    simp only [groupC] at h
    split at h
    · rename_i cond
      split at h
      · rename_i mem pend v fired
        obtain ⟨⟨f', vs'⟩, rest, eq⟩ := Option.map_eq_some_iff.mp h
        simp only [Prod.mk.injEq] at eq
        obtain ⟨rfl, rfl⟩ := eq
        obtain ⟨new, hnew, rfl, ctx1, nr1, fired'⟩ := fireT_sim canonical C memEq lg.trace fired
        obtain ⟨c2, n2, ft, ps', g', ftm, lg'⟩ :=
          ih (mt := ⟨{ mem with context := C }, mt.history ++ [.issued a x],
            new.map (fun y => { y with start := mt.history.length }) ++ mt.pending⟩)
            rfl (lg.issue _ new hnew _ _) rest
        refine ⟨c2.trans ctx1, n2.trans nr1, ft, ps', ?_, ftm, lg'⟩
        have condT : (accessibleB l x && x.event.accesses.all (fun k => !inFlightB mt.trace k.2.1) &&
            !pendingFenceB mt x) = true := by
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at cond ⊢
          refine ⟨⟨cond.1.1, ?_⟩, ?_⟩
          · simpa only [inFlightB_congr lg.trace] using cond.1.2
          · cases e : pendingFenceB mt x
            · rfl
            · have := pendingFenceB_lags lg e; rw [cond.2] at this; contradiction
        simp [groupC, condT, fired', g']
      · contradiction
    · contradiction

theorem put_ctx (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v) (σ : DistState)
    (C : Agent → AgentContext) (p : Addr) (v : MemCell) :
    l.cells.put { σ with context := C } p v = { l.cells.put σ p v with context := C } ∧
      (l.cells.put σ p v).context = σ.context ∧ (l.cells.put σ p v).numRanks = σ.numRanks := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [canonical, DistState.putCell]

theorem deliverMemC_ctx (canonical : ∀ s p v, l.cells.put s p v = s.putCell p v) {mt ms : Machine}
    (C : Agent → AgentContext) (memEq : mt.mem = { ms.mem with context := C }) {o' o : Outstanding}
    (ho : o'.transfer = o.transfer) (hv : o'.values = o.values) (b : Bump) (old : Nat) :
    deliverMemC l.cells mt o' b old = { deliverMemC l.cells ms o b old with context := C } ∧
      (deliverMemC l.cells ms o b old).context = ms.mem.context ∧
      (deliverMemC l.cells ms o b old).numRanks = ms.mem.numRanks := by
  have fold : ∀ (L : List (Addr × MemCell)) (σ : DistState),
      L.foldl (fun acc pv => l.cells.put acc pv.1 pv.2) { σ with context := C } =
        { L.foldl (fun acc pv => l.cells.put acc pv.1 pv.2) σ with context := C } ∧
      (L.foldl (fun acc pv => l.cells.put acc pv.1 pv.2) σ).context = σ.context ∧
      (L.foldl (fun acc pv => l.cells.put acc pv.1 pv.2) σ).numRanks = σ.numRanks := by
    intro L
    induction L with
    | nil => intro σ; exact ⟨rfl, rfl, rfl⟩
    | cons pv L ih =>
      intro σ
      simp only [List.foldl_cons]
      obtain ⟨e1, e2, e3⟩ := put_ctx canonical σ C pv.1 pv.2
      obtain ⟨f1, f2, f3⟩ := ih (l.cells.put σ pv.1 pv.2)
      exact ⟨by rw [e1, f1], f2.trans e2, f3.trans e3⟩
  have bump : ∀ σ : DistState, bumpMem l.cells { σ with context := C } b old =
      { bumpMem l.cells σ b old with context := C } ∧ (bumpMem l.cells σ b old).context = σ.context ∧
      (bumpMem l.cells σ b old).numRanks = σ.numRanks := by
    intro σ
    cases hc : b.counter <;> simp only [bumpMem, hc] <;>
      first | exact put_ctx canonical σ C _ _ | simp
  let data := o.values.getD (o.transfer.src.map ms.mem.cell)
  have src : o'.values.getD (o'.transfer.src.map mt.mem.cell) = data := by
    rw [ho, hv, memEq]
  obtain ⟨f1, f2, f3⟩ := fold (o.transfer.dst.zip data) ms.mem
  obtain ⟨b1, b2, b3⟩ := bump ((o.transfer.dst.zip data).foldl (fun acc pv => l.cells.put acc pv.1 pv.2) ms.mem)
  refine ⟨?_, b2.trans f2, b3.trans f3⟩
  show bumpMem l.cells ((o'.transfer.dst.zip (o'.values.getD (o'.transfer.src.map mt.mem.cell))).foldl
    (fun acc pv => l.cells.put acc pv.1 pv.2) mt.mem) b old =
    { bumpMem l.cells ((o.transfer.dst.zip data).foldl (fun acc pv => l.cells.put acc pv.1 pv.2) ms.mem)
      b old with context := C }
  rw [src, ho, memEq, f1, b1]

end Lagging

/-- The premises of `explore_reduce_complete`: two fields of `SoundLaunch` and the canonical
cell writer of the signed C1 (`step_comm_canonical_reachable`). -/
structure ReduceSound (l : Launch P) : Prop where
  canonical : ∀ s p v, l.cells.put s p v = s.putCell p v
  footprints : ∀ a pc, ((l.program a).segment pc).FootprintSound
  localNext : ∀ a, (l.program a).NextLocal

/-- The reduced side `t` and the run's side `s`: the same cells, and the same contexts and
cursors outside `D` (the agent whose invisible move only `t` has done). -/
structure Sim (D : Agent → Prop) (t s : Config P) : Prop where
  cells : t.mem.cell = s.mem.cell
  ranks : t.mem.numRanks = s.mem.numRanks
  ctx : ∀ y, ¬ D y → t.mem.context y = s.mem.context y
  pc : ∀ y, ¬ D y → t.pc y = s.pc y
  lags : ∃ ps, Lags ps t.toMachine s.toMachine

namespace Explorable
variable {l : Launch P} (X : Explorable l)

/-- A move of an agent outside `D` on the run's side is one on the reduced side. -/
theorem move_sim (H : ReduceSound l) {D : Agent → Prop} {t s s1 : Config P} {b : Agent}
    (nb : ¬ D b) (sim : Sim D t s) (mv : X.move s b = some s1) :
    ∃ t1, X.move t b = some t1 ∧ Sim D t1 s1 ∧ ∀ y, y ≠ b →
      s1.pc y = s.pc y ∧ s1.mem.context y = s.mem.context y ∧
        t1.pc y = t.pc y ∧ t1.mem.context y = t.mem.context y := by
  obtain ⟨ps, lg⟩ := sim.lags
  have memEq := mem_eq_of sim.cells sim.ranks
  have pcEq := sim.pc b nb
  have cb := sim.ctx b nb
  unfold move at mv
  split at mv
  · rename_i pc atS
    dsimp only at mv
    split at mv
    · rename_i ok
      obtain ⟨m, run, rfl⟩ := Option.map_eq_some_iff.mp mv
      have fs := H.footprints b pc
      have cells : ∀ q, t.mem.cell q = s.mem.cell q := fun q => congrFun sim.cells q
      have loc : DistState.SameLocal ((l.program b).segment pc).agent s.mem t.mem := by
        rw [ok.1]; exact sameLocal_of_context cb.symm
      obtain ⟨hr, hw, det⟩ := fs.reads_determine s.mem t.mem (fun p _ => (cells p).symm) loc
      obtain ⟨m', run', agreeW, same'⟩ := det m run
      obtain ⟨⟨B, e⟩, -⟩ := fs.confined _ _ run
      obtain ⟨⟨B', e'⟩, -⟩ := fs.confined _ _ run'
      rw [ok.1] at e e' same'
      have nextEq := H.localNext b pc s.mem t.mem (fun p _ => (cells p).symm) loc
      have fpT : (X.footprint b pc t.mem).all
          (fun p => decide (AccessibleAt l.symm b p) && !inFlightB t.trace p) = true := by
        refine List.all_eq_true.mpr fun p hp => ?_
        have := (X.footprint_iff b pc t.mem p).mpr hp
        rw [hr, hw] at this
        rw [inFlightB_congr lg.trace]
        exact List.all_eq_true.mp ok.2 p ((X.footprint_iff b pc s.mem p).mp this)
      have ctxM : ∀ y, y ≠ b → m.context y = s.mem.context y := by
        intro y hy; rw [e]; exact setView_context_ne _ hy _
      have ctxM' : ∀ y, y ≠ b → m'.context y = t.mem.context y := by
        intro y hy; rw [e']; exact setView_context_ne _ hy _
      refine ⟨{ t with
          mem := m'
          history := t.history ++ [.segment b (((l.program b).segment pc).reads t.mem)
            (((l.program b).segment pc).writes t.mem)]
          pc := Function.update t.pc b (((l.program b).next pc t.mem).cursor) }, ?_,
        ⟨?_, ?_, ?_, ?_, ps, ?_⟩, ?_⟩
      · unfold move; rw [pcEq, atS]; dsimp only; rw [if_pos ⟨ok.1, fpT⟩, run']; rfl
      · funext q
        show m'.cell q = m.cell q
        by_cases hq : q ∈ ((l.program b).segment pc).writes s.mem
        · exact (agreeW q hq).symm
        · rw [fs.frame _ _ run' q (by rw [hw]; exact hq), fs.frame _ _ run q hq]; exact cells q
      · show m'.numRanks = m.numRanks
        rw [e, e', setView_numRanks, setView_numRanks]; exact sim.ranks
      · intro y hy
        show m'.context y = m.context y
        by_cases yb : y = b
        · subst yb
          by_cases nr : ∀ r, y ≠ .rank r
          · exact (context_of_sameLocal same' nr).symm
          · obtain ⟨r, rfl⟩ : ∃ r, y = .rank r := by simpa using nr
            rw [e, e']; exact sim.ctx _ hy
        · rw [ctxM y yb, ctxM' y yb]; exact sim.ctx y hy
      · intro y hy
        show Function.update t.pc b _ y = Function.update s.pc b _ y
        by_cases yb : y = b
        · subst yb; simp [nextEq]
        · simp only [Function.update_of_ne yb]; exact sim.pc y hy
      · rw [hr, hw]; exact lg.same _ _ _
      · intro y hy
        exact ⟨Function.update_of_ne hy _ _, ctxM y hy, Function.update_of_ne hy _ _, ctxM' y hy⟩
    · contradiction
  · rename_i h tl k atS
    split at mv
    · rename_i owned
      obtain ⟨⟨f, vs⟩, fired, rfl⟩ := Option.map_eq_some_iff.mp mv
      obtain ⟨fc, fn, ft, ps', g', ftm, lg'⟩ :=
        groupC_sim H.canonical t.mem.context (mt := t.toMachine) (ms := s.toMachine) memEq lg fired
      refine ⟨{ ft with pc := Function.update t.pc b (some (.ready (k vs))) }, ?_,
        ⟨?_, ?_, ?_, ?_, ps', lg'⟩, ?_⟩
      · unfold move; rw [pcEq, atS]; dsimp only; rw [if_pos owned, g']; rfl
      · show ft.mem.cell = f.mem.cell; rw [ftm]
      · show ft.mem.numRanks = f.mem.numRanks; rw [ftm]
      · intro y hy
        show ft.mem.context y = f.mem.context y
        rw [ftm, fc]; exact sim.ctx y hy
      · intro y hy
        show Function.update t.pc b _ y = Function.update s.pc b _ y
        by_cases yb : y = b
        · subst yb; simp
        · simp only [Function.update_of_ne yb]; exact sim.pc y hy
      · intro y hy
        refine ⟨Function.update_of_ne hy _ _, ?_, Function.update_of_ne hy _ _, ?_⟩
        · show f.mem.context y = _; rw [fc]
        · show ft.mem.context y = _; rw [ftm]
    · contradiction
  · contradiction

/-- A delivery on the run's side is one on the reduced side. -/
theorem deliver_sim (H : ReduceSound l) {D : Agent → Prop} {t s s1 : Config P}
    {pre post : List Outstanding} {o : Outstanding} (sim : Sim D t s)
    (split : s.pending = pre ++ o :: post) (dv : deliverC l s pre o post = some s1) :
    ∃ pre' o' post' t1, t.pending = pre' ++ o' :: post' ∧ deliverC l t pre' o' post' = some t1 ∧
      Sim D t1 s1 ∧ ∀ y, s1.pc y = s.pc y ∧ s1.mem.context y = s.mem.context y ∧
        t1.pc y = t.pc y ∧ t1.mem.context y = t.mem.context y := by
  obtain ⟨ps, lg⟩ := sim.lags
  have memEq := mem_eq_of sim.cells sim.ranks
  have sp := lg.spend
  rw [split] at sp
  obtain ⟨qs1, rest, rfl, e1, e2⟩ := List.map_eq_append_iff.mp sp.symm
  obtain ⟨p, qs2, rfl, rfl, rfl⟩ := List.map_eq_cons_iff.mp e2
  subst e1
  have tpend : t.pending = qs1.map relabel ++ relabel p :: qs2.map relabel := by
    rw [lg.tpend]; simp
  have memIn : ∀ q ∈ qs1 ++ qs2, q ∈ qs1 ++ p :: qs2 := by
    intro q hq
    rcases List.mem_append.mp hq with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
  unfold deliverC at dv
  split at dv
  · contradiction
  rename_i b bound
  have readEq : (if b.op = .add then countC l t.toMachine b.counter else some 0) =
      (if b.op = .add then countC l s.toMachine b.counter else some 0) := by
    rw [countC_congr sim.cells lg.trace]
  split at dv
  · contradiction
  rename_i old read
  split at dv
  · rename_i ok
    cases dv
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true'] at ok
    obtain ⟨⟨⟨ordered, clear⟩, access⟩, free⟩ := ok
    obtain ⟨d1, d2, d3⟩ := deliverMemC_ctx H.canonical (mt := t.toMachine) (ms := s.toMachine)
      t.mem.context memEq (o' := relabel p) (o := p.1) rfl rfl b old
    refine ⟨qs1.map relabel, relabel p, qs2.map relabel, { t with
        mem := deliverMemC l.cells t.toMachine (relabel p) b old
        pending := qs1.map relabel ++ qs2.map relabel
        history := t.history ++ [.delivered (relabel p).owner (relabel p).transfer (relabel p).start] },
      tpend, ?_, ⟨?_, ?_, ?_, ?_, qs1 ++ qs2, ?_⟩, ?_⟩
    · unfold deliverC
      have okT : ((qs1.map relabel ++ qs2.map relabel).all (fun prior => !fencedBeforeB t.toMachine prior (relabel p)) &&
          signalClear b (relabel p).transfer.dst &&
          accessibleB l ⟨(relabel p).owner, .complete (relabel p).transfer, .noValue⟩ &&
          (Event.complete (relabel p).transfer).accesses.all (fun k =>
            (qs1.map relabel ++ qs2.map relabel).all fun other => !other.transfer.dst.contains k.2.1)) = true := by
        simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true']
        refine ⟨⟨⟨fun prior hp => ?_, clear⟩, access⟩, fun k hk other ho => ?_⟩
        · rw [← List.map_append] at hp
          obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
          cases e : fencedBeforeB t.toMachine (relabel q) (relabel p)
          · rfl
          · have := fencedBeforeB_lags lg (memIn q hq) (List.mem_append_right _ List.mem_cons_self) e
            rw [ordered q.1 (by rw [← List.map_append]; exact List.mem_map_of_mem hq)] at this
            contradiction
        · rw [← List.map_append] at ho
          obtain ⟨q, hq, rfl⟩ := List.mem_map.mp ho
          exact free k hk q.1 (by rw [← List.map_append]; exact List.mem_map_of_mem hq)
      simp only [show (relabel p).transfer.completion = some b from bound, readEq, read]
      rw [if_pos okT]
    · simp only [d1]
    · simp only [d1]
    · intro y hy
      simp only [d1]
      rw [d2]; exact sim.ctx y hy
    · exact sim.pc
    · exact lg.deliver _ _
    · intro y
      exact ⟨rfl, by rw [d2], rfl, by simp only [d1]⟩
  · contradiction

theorem moves_cases {s t : Config P} {c : Choice} (h : (c, t) ∈ X.moves s) :
    (∃ b, c = .agent b ∧ X.move s b = some t) ∨
      ∃ pre o post, c = .delivery o.start ∧ s.pending = pre ++ o :: post ∧
        deliverC l s pre o post = some t := by
  rcases List.mem_append.mp h with h | h
  · obtain ⟨a, -, eq⟩ := List.mem_filterMap.mp h
    obtain ⟨u, mv, eq⟩ := Option.map_eq_some_iff.mp eq
    cases eq
    exact .inl ⟨a, rfl, mv⟩
  · obtain ⟨⟨pre, o, post⟩, split, eq⟩ := List.mem_filterMap.mp h
    obtain ⟨u, dv, eq⟩ := Option.map_eq_some_iff.mp eq
    cases eq
    exact .inr ⟨pre, o, post, rfl, mem_splits.mp split, dv⟩

/-- A step of the run's side other than a move of `D` is one of the reduced side. -/
theorem sim_step (H : ReduceSound l) {D : Agent → Prop} {t s s1 : Config P} {c : Choice}
    (w : X.Within s) (sim : Sim D t s) (mv : step l s c s1) (nd : ∀ b, c = .agent b → ¬ D b) :
    ∃ c' t1, step l t c' t1 ∧ Sim D t1 s1 ∧ ∀ y, c ≠ .agent y →
      s1.pc y = s.pc y ∧ s1.mem.context y = s.mem.context y ∧
        t1.pc y = t.pc y ∧ t1.mem.context y = t.mem.context y := by
  rcases X.moves_cases (X.moves_complete w mv) with ⟨b, rfl, mb⟩ | ⟨pre, o, post, rfl, split, dv⟩
  · obtain ⟨t1, mt, sim1, fr⟩ := X.move_sim H (nd b rfl) sim mb
    exact ⟨_, t1, X.move_sound mt, sim1, fun y hy => fr y (fun e => hy (by rw [e]))⟩
  · obtain ⟨pre', o', post', t1, split', dt, sim1, fr⟩ := deliver_sim H sim split dv
    exact ⟨_, t1, deliverC_sound split' dt, sim1, fun y _ => fr y⟩

/-- Synchronised sides reach configurations with the same memory, both complete. -/
theorem sync_run (H : ReduceSound l) {s f : Config P} {cs : Schedule} (run : Run l s cs f) :
    X.Within s → Complete f → ∀ t, Sim (fun _ => False) t s →
      ∃ cs' g, Run l t cs' g ∧ Complete g ∧ g.mem = f.mem := by
  induction run with
  | nil s =>
    intro _ fin t sim
    obtain ⟨ps, lg⟩ := sim.lags
    refine ⟨[], t, .nil t, ⟨fun a => (sim.pc a not_false).trans (fin.1 a), fun o ho => ?_⟩, ?_⟩
    · rw [lg.tpend] at ho
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp ho
      exact fin.2 p.1 (by rw [lg.spend]; exact List.mem_map_of_mem hp)
    · exact distState_ext sim.ranks (fun q => congrFun sim.cells q) (fun y => sim.ctx y not_false)
  | cons mv rest ih =>
    intro w fin t sim
    obtain ⟨c', t1, mt, sim1, -⟩ := X.sim_step H w sim mv (fun _ _ => not_false)
    obtain ⟨cs', g, rg, cg, eg⟩ := ih (X.within_step w mv) fin t1 sim1
    exact ⟨c' :: cs', g, .cons mt rg, cg, eg⟩

/-! ## The invisible move -/

/-- `u` after the invisible move of `a`: its context `A`, its cursor `cur`, history `L`. -/
def shift (a : Agent) (A : AgentContext) (L : List Occurrence) (cur : Option (Cursor P))
    (u : Config P) : Config P :=
  { u with
    mem := { u.mem with context := Function.update u.mem.context a A }
    history := u.history ++ L
    pc := Function.update u.pc a cur }

/-- A group of fences fires in every machine and changes only the history. -/
theorem groupC_fences {a : Agent} {es : List Emission} (fences : Fences es) {m f : Machine}
    {vs : List (Option MemCell)} (h : groupC l a m es = some (f, vs)) (m' : Machine) :
    f = ⟨m.mem, m.history ++ es.map (.issued a), m.pending⟩ ∧
      groupC l a m' es = some (⟨m'.mem, m'.history ++ es.map (.issued a), m'.pending⟩, vs) := by
  induction es generalizing m m' f vs with
  | nil =>
    simp only [groupC, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp [groupC]
  | cons x xs ih =>
    obtain ⟨md, ev⟩ := fences x List.mem_cons_self
    have rest_f : Fences xs := fun y hy => fences y (List.mem_cons_of_mem _ hy)
    obtain ⟨actor, e, d⟩ := x
    simp only at ev; subst ev
    have cond : ∀ n : Machine, (accessibleB l ⟨actor, .fence md, d⟩ &&
        (Event.fence md).accesses.all (fun k => !inFlightB n.trace k.2.1) &&
        !pendingFenceB n ⟨actor, .fence md, d⟩) = true := by
      intro n
      simp [accessibleB, Event.accesses, pendingFenceB, signalWord, isArrival]
    have ni : initiates (Emission.event ⟨actor, .fence md, d⟩) = false := rfl
    rw [groupC, if_pos (cond m), fireT_free ni] at h
    cases d <;> simp only [fireC, Option.map_none, Option.map_some, reduceCtorEq] at h
    obtain ⟨⟨f', vs'⟩, rest, eq⟩ := Option.map_eq_some_iff.mp h
    simp only [Prod.mk.injEq] at eq
    obtain ⟨rfl, rfl⟩ := eq
    obtain ⟨e1, e2⟩ := ih rest_f rest ⟨m'.mem, m'.history ++ [.issued a ⟨actor, .fence md, .noValue⟩],
      m'.pending⟩
    refine ⟨by simp [e1], ?_⟩
    simp [groupC, cond, fireT_free ni, fireC, e2]

/-- What an invisible move of `a` does: it changes the context of `a` to `A`, its cursor to
`cur`, and adds the history `L`, whose events are fences; `L` has no event, or nothing is
pending. It is the same move in every configuration with the same cursor and context of `a`. -/
theorem move_invisible (H : ReduceSound l) {s sa : Config P} {a : Agent}
    (inv : X.invisible s a = true) (ma : X.move s a = some sa) :
    ∃ (A : AgentContext) (L : List Occurrence) (cur : Option (Cursor P)),
      (L.filterMap Occurrence.event?).filter nonFence = [] ∧
      ((∀ o ∈ L, o.event? = none) ∨ s.pending = []) ∧
      ∀ u : Config P, u.pc a = s.pc a → u.mem.context a = s.mem.context a →
        X.move u a = some (shift a A L cur u) := by
  unfold invisible at inv
  split at inv
  · rename_i pc atS
    have fs := H.footprints a pc
    unfold move at ma
    rw [atS] at ma
    dsimp only at ma
    split at ma
    · rename_i ok
      obtain ⟨m, run, rfl⟩ := Option.map_eq_some_iff.mp ma
      have none_in : ∀ σ p, (X.footprint a pc σ).isEmpty = true →
          p ∉ ((l.program a).segment pc).reads σ ∪ ((l.program a).segment pc).writes σ := by
        intro σ p e h
        have := (X.footprint_iff a pc σ p).mp h
        rw [List.isEmpty_iff] at e; simp [e] at this
      have rS : ∀ p, p ∉ ((l.program a).segment pc).reads s.mem :=
        fun p h => none_in _ p inv (.inl h)
      refine ⟨m.context a,
        [.segment a (((l.program a).segment pc).reads s.mem) (((l.program a).segment pc).writes s.mem)],
        ((l.program a).next pc s.mem).cursor, by simp [Occurrence.event?],
        .inl (by simp [Occurrence.event?]), fun u atU ctx => ?_⟩
      unfold shift
      rw [atS] at atU
      have loc : DistState.SameLocal ((l.program a).segment pc).agent s.mem u.mem := by
        rw [ok.1]; exact sameLocal_of_context ctx.symm
      obtain ⟨hr, hw, det⟩ := fs.reads_determine s.mem u.mem (fun p h => (rS p h).elim) loc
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
      have hm' := shape _ _ run' (by rw [hw]; exact fun p h => none_in _ p inv (.inr h))
      have hA : m'.context a = m.context a := by
        rw [ok.1] at same'
        by_cases nr : ∀ r, a ≠ .rank r
        · exact (context_of_sameLocal same' nr).symm
        · obtain ⟨r, rfl⟩ : ∃ r, a = .rank r := by simpa using nr
          obtain ⟨⟨B, e⟩, -⟩ := fs.confined _ _ run
          obtain ⟨⟨B', e'⟩, -⟩ := fs.confined _ _ run'
          rw [ok.1] at e e'
          rw [e, e']; exact ctx
      have emptyU : (X.footprint a pc u.mem).isEmpty = true := by
        rw [List.isEmpty_iff, List.eq_nil_iff_forall_not_mem]
        intro p hp
        have := (X.footprint_iff a pc u.mem p).mpr hp
        rw [hr, hw] at this
        exact none_in _ p inv this
      have nextEq := H.localNext a pc s.mem u.mem (fun p h => (rS p h).elim) loc
      unfold move; rw [atU]; dsimp only
      rw [if_pos ⟨ok.1, by rw [List.isEmpty_iff] at emptyU; simp [emptyU]⟩, run', Option.map_some]
      rw [hm', hA, hr, hw, nextEq]
    · contradiction
  · rename_i h tl k atS
    rw [Bool.and_eq_true] at inv
    obtain ⟨pe, inv⟩ := inv
    have fences := fences_of_all inv
    unfold move at ma
    rw [atS] at ma
    dsimp only at ma
    split at ma
    · rename_i owned
      obtain ⟨⟨f, vs⟩, fired, rfl⟩ := Option.map_eq_some_iff.mp ma
      refine ⟨s.mem.context a, (h :: tl).map (.issued a), some (.ready (k vs)),
        fences_filter fences, .inr (List.isEmpty_iff.mp pe), fun u atU ctx => ?_⟩
      unfold move; rw [atU, atS]; dsimp only
      rw [if_pos owned, (groupC_fences fences fired u.toMachine).2, Option.map_some]
      unfold shift
      rw [← ctx, Function.update_eq_self]
      try rfl
    · contradiction
  · contradiction

theorem started_initial (σ : DistState) : Started (l.initial σ).toMachine := by
  intro o ho; simp [Launch.initial] at ho

theorem started_fire {a : Agent} {m f : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (g : FireGroup l a m es f vs) (st : Started m) : Started f := by
  induction g with
  | nil => exact st
  | cons _ _ _ fire _ ih =>
    apply ih
    intro o ho
    simp only [List.length_append, List.length_singleton]
    cases fire with
    | initiate a t sizes =>
      rcases List.mem_cons.mp ho with rfl | ho
      · simp
      · have := st o ho; omega
    | _ => have := st o ho; omega

theorem started_step {s t : Config P} {c : Choice} (mv : step l s c t) (st : Started s.toMachine) :
    Started t.toMachine := by
  cases mv with
  | segment =>
    intro o ho
    have := st o ho
    show o.start < (s.history ++ _).length
    simp only [List.length_append, List.length_singleton]; omega
  | fire _ _ events => exact started_fire events st
  | deliver outstanding =>
    intro o ho
    have := st o (by rw [outstanding]; rcases List.mem_append.mp ho with h | h <;> simp [h])
    show o.start < (s.history ++ _).length
    simp only [List.length_append, List.length_singleton]; omega

/-- A run from `s` that has not done the invisible move of `a` yet, replayed from `t`, which
has: both reach configurations with the same memory, both complete. -/
theorem lag_run (H : ReduceSound l) {a : Agent} {A : AgentContext} {L : List Occurrence}
    {cur : Option (Cursor P)} {pa : Option (Cursor P)} {ca : AgentContext} (busy : pa ≠ none)
    (fl : (L.filterMap Occurrence.event?).filter nonFence = [])
    (shape : ∀ u : Config P, u.pc a = pa → u.mem.context a = ca → X.move u a = some (shift a A L cur u))
    {s f : Config P} {cs : Schedule} (run : Run l s cs f) :
    X.Within s → Complete f → s.pc a = pa → s.mem.context a = ca → ∀ t, Sim (· = a) t s →
      t.pc a = cur → t.mem.context a = A → ∃ cs' g, Run l t cs' g ∧ Complete g ∧ g.mem = f.mem := by
  induction run with
  | nil s => intro _ fin pS _ _ _ _ _; exact (busy (pS.symm.trans (fin.1 a))).elim
  | @cons s s1 u c cs mv rest ih =>
    intro w fin pS cS t sim pT cT
    by_cases ca' : c = .agent a
    · subst ca'
      rcases X.moves_cases (X.moves_complete w mv) with ⟨b, eb, mb⟩ | ⟨_, _, _, e, -⟩
      · cases eb
        rw [shape s pS cS] at mb
        cases mb
        obtain ⟨ps, lg⟩ := sim.lags
        refine X.sync_run H rest (X.within_step w mv) fin t ⟨sim.cells, sim.ranks, ?_, ?_, ps,
          lg.right fl _⟩
        · intro y _
          show t.mem.context y = Function.update s.mem.context a A y
          by_cases ya : y = a
          · rw [ya, Function.update_self]; exact cT
          · rw [Function.update_of_ne ya]; exact sim.ctx y ya
        · intro y _
          show t.pc y = Function.update s.pc a cur y
          by_cases ya : y = a
          · rw [ya, Function.update_self]; exact pT
          · rw [Function.update_of_ne ya]; exact sim.pc y ya
      · cases e
    · obtain ⟨c', t1, mt, sim1, fr⟩ := X.sim_step H w sim mv (fun b e h => ca' (by rw [e, h]))
      obtain ⟨p1, c1, p2, c2⟩ := fr a ca'
      obtain ⟨cs', g, rg, cg, eg⟩ := ih (X.within_step w mv) fin (p1.trans pS) (c1.trans cS) t1 sim1
        (p2.trans pT) (c2.trans cT)
      exact ⟨c' :: cs', g, .cons mt rg, cg, eg⟩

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

private theorem search_empty {s : Config P} (w : X.Within s)
    (empty : (X.choose true s).isEmpty = true) {m : Nat} :
    ∀ cs f, Run l s cs f → Complete f →
      ∃ cs' f', (cs', f', Status.complete) ∈ leaves X true m s ∧ f'.mem = f.mem := by
  intro cs f run fin
  cases run with
  | cons mv _ =>
    have := X.moves_complete w mv
    rw [X.choose_isEmpty, List.isEmpty_iff] at empty
    simp [empty] at this
  | nil =>
    refine ⟨[], s, ?_, rfl⟩
    rw [leaves_eq]
    simp [empty, (X.done_iff w).mpr fin]

/-- A searched configuration with nothing truncated below it: every complete run from it has
a complete leaf with the same memory. -/
theorem reduced_search (H : ReduceSound l) (m : Nat) : ∀ s : Config P, X.Within s →
    Started s.toMachine → (∀ r ∈ leaves X true m s, r.2.2 = .complete ∨ r.2.2 = .stuck) →
    ∀ cs f, Run l s cs f → Complete f →
      ∃ cs' f', (cs', f', Status.complete) ∈ leaves X true m s ∧ f'.mem = f.mem := by
  induction m with
  | zero =>
    intro s w _ clean
    by_cases empty : (X.choose true s).isEmpty = true
    · exact X.search_empty w empty
    · have := clean ([], s, .cutoff) (by rw [leaves_eq]; simp [empty])
      simp at this
  | succ n ih =>
    intro s w st clean
    by_cases empty : (X.choose true s).isEmpty = true
    · exact X.search_empty w empty
    have child : ∀ c t, (c, t) ∈ X.choose true s → X.Within t ∧ Started t.toMachine ∧
        ∀ r ∈ leaves X true n t, r.2.2 = .complete ∨ r.2.2 = .stuck := by
      intro c t mem
      have mv := X.moves_sound (X.choose_sub mem)
      refine ⟨X.within_step w mv, started_step mv st, fun r hr => clean (c :: r.1, r.2) ?_⟩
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
    · intro cs f run fin
      cases run with
      | nil =>
        exfalso
        rw [X.choose_isEmpty] at empty
        obtain ⟨⟨c, t⟩, mem⟩ := List.exists_mem_of_ne_nil _ (by simpa [List.isEmpty_iff] using empty)
        rcases X.moves_cases mem with ⟨b, -, mv⟩ | ⟨pre, o, post, -, split, dv⟩
        · simp [move, fin.1 b] at mv
        · have := fin.2 o (by rw [split]; simp)
          simp [deliverC, this] at dv
      | cons mv rest =>
        have inC := X.moves_complete w mv
        rw [← ch] at inC
        obtain ⟨wc, sc, cc⟩ := child _ _ inC
        obtain ⟨cs', f', leaf, eq⟩ := ih _ wc sc cc _ _ rest fin
        exact ⟨_, f', lift _ _ _ _ inC leaf, eq⟩
    · have ma : X.move s a = some sa := by
        rcases X.moves_cases inM with ⟨b, eb, mb⟩ | ⟨_, _, _, e, -⟩
        · cases eb; exact mb
        · cases e
      have busy : s.pc a ≠ none := by intro e; simp [invisible, e] at inv
      obtain ⟨A, L, cur, fl, quiet, shape⟩ := X.move_invisible H inv ma
      have hsa : sa = shift a A L cur s := by
        rw [shape s rfl rfl] at ma; cases ma; rfl
      have inC : (Choice.agent a, sa) ∈ X.choose true s := by rw [ch]; exact List.mem_singleton_self _
      obtain ⟨wA, sA, cleanA⟩ := child _ _ inC
      have IB := ih sa wA sA cleanA
      intro cs f run fin
      have sim : Sim (· = a) sa s := by
        subst hsa
        refine ⟨rfl, rfl, fun y hy => Function.update_of_ne hy _ _,
          fun y hy => Function.update_of_ne hy _ _, ?_⟩
        rcases quiet with q | pe
        · exact ⟨_, (Lags.refl st).left q _⟩
        · refine ⟨[], ⟨?_, pe, pe, by simp, by simp, by simp, by simp⟩⟩
          show ((s.history ++ L).filterMap _).filter _ = _
          rw [List.filterMap_append, List.filter_append, fl, List.append_nil]
          try rfl
      obtain ⟨cs1, g, rg, cg, eg⟩ := X.lag_run H busy fl (fun u pU cU => shape u pU cU) run w fin rfl rfl
        sa sim (by rw [hsa]; simp [shift]) (by rw [hsa]; simp [shift])
      obtain ⟨cs', f', leaf, eq⟩ := IB _ _ rg cg
      exact ⟨_, f', lift _ _ _ _ inC leaf, eq.trans eg⟩

end Explorable

/-- With the reduction and no truncation, the observation of every complete `Run` from a
launch that meets `ReduceSound` is a reported final state, deliveries included. -/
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
  obtain ⟨cs', f', leaf, eq⟩ := X.reduced_search H fuel _ (X.within_initial σ)
    (Explorable.started_initial σ) clean _ _ run fin
  simp only [explore, List.mem_eraseDups, List.mem_map, List.mem_filter]
  exact ⟨(cs', f', .complete), ⟨leaf, rfl⟩, by simp [observe, eq]⟩

end VeriTile.Dist.Explore
