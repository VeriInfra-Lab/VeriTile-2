/- C-I2.1 (#140). Exhaustive explorer for small instances of the S4 execution (#48).

`Explorable.moves` lists the moves of a configuration of a `Launch` and `leaves` runs
them depth first. Both work on the signed `Config` and decide the premises of
`step.segment`, `step.fire` and `step.deliver` (#1338: initiations, `InFlight`,
`PendingFence` and `FencedBefore` included), so every listed move is a `step`
(`moves_sound`) and every reported schedule is a `Run` (`leaves_sound`). The moves
interleave only where `step` does: at a segment or an event group of one agent, or at the
delivery of one pending transfer.

Every `step` is listed (`moves_complete`), so a leaf that reports no move admits no
`step`, and if no leaf is `cutoff`, every complete `Run` is a `complete` leaf
(`leaves_complete`). One optional reduction (`choose` with
`reduce`, marked `reduced` in the report) follows only the first invisible move; it is
sound, and it keeps every final state of a launch that meets `ReduceSound`, which excludes
transfers (`explore_reduce_complete`, `VeriTile/Dist/Explore/Reduce.lean`, #1337).
With transfers it is not proved even for transfer-free fragments of a run: a shmem fence fired
early can create a `FencedBefore` between two deliveries, which is why a fence group counts as
invisible only while no transfer is pending (review of #1406; regression litmus in
`tests/lean/DistExplorePutSignal.lean`). -/
import VeriTile.Dist.Exec
import Lean.Data.Json

namespace VeriTile.Dist.Explore
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open private bumpMem deliverMemory from VeriTile.Dist.Exec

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

/-- `Fire`, including the initiation of a transfer. -/
def fireT (l : Launch P) (s : Machine) (x : Emission) :
    Option (DistState × List Outstanding × Option MemCell) :=
  match x.event, x.data with
  | .initiate t, .noValue =>
      if t.src.length = t.dst.length then
        some (s.mem, ⟨x.actor, t, s.history.length,
          if t.nbi then none else some (t.src.map s.mem.cell)⟩ :: s.pending, none)
      else none
  | _, _ => (fireC l s x).map fun r => (r.1, s.pending, r.2)

/-- `InFlight`, decided over the transfers initiated in the trace. -/
def inFlightB (tr : Trace) (p : Addr) : Bool :=
  tr.any fun x => match x.2 with
    | .initiate t => decide (0 < t.pending tr) && decide (p ∈ t.dst)
    | _ => false

/-- `FenceCovers`. -/
def coversB (caller issuer : Agent) : Bool :=
  decide (caller = issuer) || match caller, issuer with
    | .thread c _ _, .cta c' => decide (c' = c)
    | _, _ => false

/-- The actor of a shmem fence at position `i` of the history. -/
def shmemFenceAt (h : List Occurrence) (i : Nat) : Option Agent :=
  match h[i]? >>= Occurrence.event? with
  | some (a, .fence (.shmem _)) => some a
  | _ => none

/-- Both cells lie in device memory of one rank. -/
def sameGlobal (p q : Addr) : Bool :=
  match p.space, q.space with
  | .global r, .global r' => r == r'
  | _, _ => false

/-- The word of a shmem-mode bump. -/
def signalWord (x : Emission) : Option Addr :=
  match x.event with
  | .bump ⟨.word p, _, _, .shmem _⟩ => some p
  | _ => none

def isArrival (x : Emission) : Bool :=
  match x.event with
  | .bump ⟨.rendezvous _, .add, 1, .shmem _⟩ => true
  | _ => false

/-- `PendingFence`, with the fence positions bounded by the history. -/
def pendingFenceB (s : Machine) (x : Emission) : Bool :=
  (match signalWord x with
    | some p => s.pending.any fun old => !old.transfer.nbi && coversB x.actor old.owner &&
        (List.range s.history.length).any (fun i =>
          decide (old.start < i) && shmemFenceAt s.history i == some x.actor) &&
        old.transfer.dst.any (sameGlobal p)
    | none => false) ||
  (isArrival x && s.pending.any fun old => old.owner == x.actor && old.transfer.completion.isSome)

/-- `FencedBefore`, with the fence positions bounded by the history. -/
def fencedBeforeB (s : Machine) (x y : Outstanding) : Bool :=
  !x.transfer.nbi && !y.transfer.nbi &&
    (List.range s.history.length).any (fun i => decide (x.start < i) && decide (i < y.start) &&
      match shmemFenceAt s.history i with
      | some c => coversB c x.owner && coversB c y.owner
      | none => false) &&
    x.transfer.dst.any fun px => y.transfer.dst.any (sameGlobal px)

/-- `deliverMemory` with the same body, computable. -/
def deliverMemC (w : CellWrites) (s : Machine) (o : Outstanding) (b : Bump) (old : Nat) : DistState :=
  let data := o.values.getD (o.transfer.src.map s.mem.cell)
  let copied := (o.transfer.dst.zip data).foldl (fun acc (p,v) => w.put acc p v) s.mem
  bumpMem w copied b old

/-- The signal word of `b`, if any, is not among the cells `dst`. -/
def signalClear (b : Bump) (dst : List Addr) : Bool :=
  match b.counter with
  | .word p => !dst.contains p
  | _ => true

/-- The delivery of `o` from `s.pending = pre ++ o :: post`, deciding the premises of
`step.deliver`. A set bump does not read the counter, so its `old` is 0. -/
def deliverC (l : Launch P) (s : Config P) (pre : List Outstanding) (o : Outstanding)
    (post : List Outstanding) : Option (Config P) :=
  match o.transfer.completion with
  | none => none
  | some b =>
    match (if b.op = .add then countC l s.toMachine b.counter else some 0) with
    | none => none
    | some old =>
      if (pre ++ post).all (fun prior => !fencedBeforeB s.toMachine prior o) &&
          signalClear b o.transfer.dst &&
          accessibleB l ⟨o.owner, .complete o.transfer, .noValue⟩ &&
          (Event.complete o.transfer).accesses.all (fun k =>
            (pre ++ post).all fun other => !other.transfer.dst.contains k.2.1) then
        some { s with
          mem := deliverMemC l.cells s.toMachine o b old
          pending := pre ++ post
          history := s.history ++ [.delivered o.owner o.transfer o.start] }
      else none

/-- `FireGroup`, computed member by member. -/
def groupC (l : Launch P) (program : Agent) :
    Machine → List Emission → Option (Machine × List (Option MemCell))
  | s, [] => some (s, [])
  | s, x :: xs =>
    if accessibleB l x && x.event.accesses.all (fun k => !inFlightB s.trace k.2.1) &&
        !pendingFenceB s x then
      match fireT l s x with
      | some (mem, pending, v) =>
        (groupC l program ⟨mem, s.history ++ [.issued program x], pending⟩ xs).map
          fun r => (r.1, v :: r.2)
      | none => none
    else none

/-- Every way to pick one element of a list. -/
def splits {α : Type} : List α → List (List α × α × List α)
  | [] => []
  | x :: xs => ([], x, xs) :: (splits xs).map fun d => (x :: d.1, d.2.1, d.2.2)

namespace Explorable
variable {l : Launch P} (X : Explorable l)

/-- The move of agent `a`: its segment or its group. -/
def move (s : Config P) (a : Agent) : Option (Config P) :=
  match s.pc a with
  | some (.ready pc) =>
    let seg := (l.program a).segment pc
    if seg.agent = a ∧ (X.footprint a pc s.mem).all
        (fun p => decide (AccessibleAt l.symm a p) && !inFlightB s.trace p) then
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
  X.agents.filterMap (fun a => (X.move s a).map fun t => (.agent a, t)) ++
    (splits s.pending).filterMap fun d =>
      (deliverC l s d.1 d.2.1 d.2.2).map fun t => (.delivery d.2.1.start, t)

def done (s : Config P) : Bool :=
  X.agents.all (fun a => (s.pc a).isNone) && s.pending.all (fun o => o.transfer.completion.isNone)

/-- A move that changes neither memory nor the trace's counters: a segment with an empty
footprint, or a group of fences only while no transfer is pending. A shmem fence between the
initiations of two transfers orders their delivery (`FencedBefore`), so firing it early can
lose a final state (a thread's fence covers its CTA's puts). With no transfer pending, every
earlier transfer is delivered; that the fence then commutes is plausible but not proved. -/
def invisible (s : Config P) (a : Agent) : Bool :=
  match s.pc a with
  | some (.ready pc) => (X.footprint a pc s.mem).isEmpty
  | some (.waiting h t _) =>
    s.pending.isEmpty && (h :: t).all fun x => match x.event with | .fence _ => true | _ => false
  | none => false

/-- The moves to follow. With `reduce`, the first invisible move alone when there is one:
a sublist of `moves`, empty exactly when `moves` is (so sound); it keeps every final state
of a launch that meets `ReduceSound`, which excludes transfers (`explore_reduce_complete`,
#1337), and is not proved to with transfers.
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
  /-- The step budget ran out with moves left. -/
  | cutoff
  deriving DecidableEq, Repr

/-- The maximal schedules of at most `fuel` choices from `s` through the moves `choose`
follows (all moves without `reduce`), each with its end and status. -/
def leaves {l : Launch P} (X : Explorable l) (reduce : Bool) (fuel : Nat) (s : Config P) :
    List (Schedule × Config P × Status) :=
  let ms := X.choose reduce s
  if ms.isEmpty then [([], s, if X.done s then .complete else .stuck)] else
  match fuel with
  | 0 => [([], s, .cutoff)]
  | n + 1 => ms.flatMap fun ct => (leaves X reduce n ct.2).map fun r => (ct.1 :: r.1, r.2)

/-! ## Soundness and completeness of the moves -/

section Proofs
variable {l : Launch P}

theorem inFlightB_iff {tr : Trace} {p : Addr} : inFlightB tr p = true ↔ InFlight tr p := by
  constructor
  · intro h
    obtain ⟨⟨a, e⟩, -, hx⟩ := List.any_eq_true.mp h
    cases e <;> simp at hx
    exact ⟨_, hx.1, hx.2⟩
  · rintro ⟨t, pos, mem⟩
    obtain ⟨x, hx, eq⟩ := List.countP_pos_iff.mp
      (Nat.lt_of_lt_of_le pos (Nat.sub_le _ _) : 0 < tr.countP (fun x => x.2 = .initiate t))
    refine List.any_eq_true.mpr ⟨x, hx, ?_⟩
    simp only [decide_eq_true_eq] at eq
    simp [eq, pos, mem]

theorem coversB_iff {caller issuer : Agent} :
    coversB caller issuer = true ↔ FenceCovers caller issuer := by
  unfold coversB FenceCovers
  cases caller <;> cases issuer <;> simp

theorem shmemFenceAt_eq {h : List Occurrence} {i : Nat} {a : Agent} :
    shmemFenceAt h i = some a ↔ ∃ m, (h[i]? >>= Occurrence.event?) = some (a, .fence (.shmem m)) := by
  unfold shmemFenceAt
  split <;> simp_all

private theorem lt_of_event {h : List Occurrence} {i : Nat} {e : Agent × Event}
    (eq : (h[i]? >>= Occurrence.event?) = some e) : i < h.length := by
  by_contra no
  simp [List.getElem?_eq_none (Nat.le_of_not_lt no)] at eq

theorem sameGlobal_iff {p q : Addr} :
    sameGlobal p q = true ↔ ∃ r, p.space = .global r ∧ q.space = .global r := by
  obtain ⟨sp, _, _⟩ := p
  obtain ⟨sq, _, _⟩ := q
  cases sp <;> cases sq <;> simp [sameGlobal]
  exact eq_comm

theorem signalWord_eq {x : Emission} {p : Addr} : signalWord x = some p ↔
    ∃ b, x.event = .bump b ∧ b.counter = .word p ∧ ∃ order, b.mode = .shmem order := by
  unfold signalWord
  split
  · simp_all
  · rename_i hne
    simp only [reduceCtorEq, false_iff]
    rintro ⟨⟨c, op, n, mode⟩, eb, bc, o, bm⟩
    simp only at bc bm
    subst bc bm
    exact hne _ _ _ _ eb

theorem isArrival_iff {x : Emission} :
    isArrival x = true ↔ ∃ n o, x.event = .bump ⟨.rendezvous n, .add, 1, .shmem o⟩ := by
  unfold isArrival
  split <;> simp_all

theorem pendingFenceB_iff {s : Machine} {x : Emission} :
    pendingFenceB s x = true ↔ PendingFence s x := by
  unfold pendingFenceB PendingFence
  rw [Bool.or_eq_true]
  refine or_congr ⟨fun h => ?_, fun h => ?_⟩ ?_
  · split at h
    · rename_i p word
      obtain ⟨b, eb, bc, bm⟩ := signalWord_eq.mp word
      obtain ⟨old, mem, h⟩ := List.any_eq_true.mp h
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_true, List.mem_range,
        decide_eq_true_eq, beq_iff_eq] at h
      obtain ⟨⟨⟨nbi, cov⟩, i, -, lt, fence⟩, dst, dmem, same⟩ := h
      obtain ⟨m, ev⟩ := shmemFenceAt_eq.mp fence
      obtain ⟨r, pr, dr⟩ := sameGlobal_iff.mp same
      exact ⟨old, mem, i, m, b, p, r, nbi, coversB_iff.mp cov, lt, ev, eb, bc, bm, pr, dst, dmem, dr⟩
    · contradiction
  · obtain ⟨old, mem, i, m, b, p, r, nbi, cov, lt, ev, eb, bc, bm, pr, dst, dmem, dr⟩ := h
    rw [signalWord_eq.mpr ⟨b, eb, bc, bm⟩]
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_true, List.mem_range,
      decide_eq_true_eq, beq_iff_eq]
    exact ⟨old, mem, ⟨⟨nbi, coversB_iff.mpr cov⟩, i, lt_of_event ev, lt,
      shmemFenceAt_eq.mpr ⟨m, ev⟩⟩, dst, dmem, sameGlobal_iff.mpr ⟨r, pr, dr⟩⟩
  · simp [PendingArrival, isArrival_iff]

theorem fencedBeforeB_iff {s : Machine} {x y : Outstanding} :
    fencedBeforeB s x y = true ↔ FencedBefore s x y := by
  unfold fencedBeforeB FencedBefore
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_true, List.mem_range,
    decide_eq_true_eq, and_assoc]
  constructor
  · rintro ⟨nx, ny, ⟨i, -, lt1, lt2, h⟩, px, pxm, py, pym, same⟩
    split at h
    · rename_i c fence
      simp only [Bool.and_eq_true] at h
      obtain ⟨m, ev⟩ := shmemFenceAt_eq.mp fence
      obtain ⟨r, a1, a2⟩ := sameGlobal_iff.mp same
      exact ⟨nx, ny, ⟨c, i, m, coversB_iff.mp h.1, coversB_iff.mp h.2, lt1, lt2, ev⟩,
        px, pxm, py, pym, r, a1, a2⟩
    · contradiction
  · rintro ⟨nx, ny, ⟨c, i, m, cx, cy, lt1, lt2, ev⟩, px, pxm, py, pym, r, a1, a2⟩
    refine ⟨nx, ny, ⟨i, lt_of_event ev, lt1, lt2, ?_⟩, px, pxm, py, pym,
      sameGlobal_iff.mpr ⟨r, a1, a2⟩⟩
    rw [shmemFenceAt_eq.mpr ⟨m, ev⟩]
    simp [coversB_iff.mpr cx, coversB_iff.mpr cy]

theorem mem_splits {α : Type} {xs pre post : List α} {x : α} :
    (pre, x, post) ∈ splits xs ↔ xs = pre ++ x :: post := by
  induction xs generalizing pre with
  | nil => simp [splits]
  | cons y ys ih =>
    cases pre with
    | nil =>
      simp [splits]
      exact ⟨fun ⟨a, b⟩ => ⟨a.symm, b.symm⟩, fun ⟨a, b⟩ => ⟨a.symm, b.symm⟩⟩
    | cons z zs => simp [splits, ih, and_comm]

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

theorem fireT_sound {s : Machine} {x : Emission} {m : DistState} {pending : List Outstanding}
    {v : Option MemCell} (h : fireT l s x = some (m, pending, v)) : Fire l s x m pending v := by
  obtain ⟨a, e, d⟩ := x
  cases e
  case initiate t =>
    cases d <;> simp [fireT, fireC] at h
    obtain ⟨sizes, rfl, rfl, rfl⟩ := h
    exact .initiate a t sizes
  all_goals
    cases d <;> simp only [fireT] at h <;>
    obtain ⟨⟨m', v'⟩, fired, eq⟩ := Option.map_eq_some_iff.mp h <;>
    cases eq <;> exact fireC_sound fired

theorem fireT_complete {s : Machine} {x : Emission} {m : DistState} {pending : List Outstanding}
    {v : Option MemCell} (f : Fire l s x m pending v) : fireT l s x = some (m, pending, v) := by
  cases hx : initiates x.event
  · obtain ⟨fired, rfl⟩ := fireC_complete f hx
    obtain ⟨a, e, d⟩ := x
    cases e <;> simp [initiates] at hx <;> cases d <;> simp [fireT, fired]
  · cases f <;> simp [initiates] at hx
    simp_all [fireT]

theorem groupC_sound {a : Agent} {s : Machine} {es : List Emission} {f : Machine}
    {vs : List (Option MemCell)} (h : groupC l a s es = some (f, vs)) : FireGroup l a s es f vs := by
  induction es generalizing s vs with
  | nil => simp [groupC] at h; obtain ⟨rfl, rfl⟩ := h; exact .nil _
  | cons x xs ih =>
    simp only [groupC] at h
    split at h
    · rename_i cond
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true] at cond
      obtain ⟨⟨acc, avail⟩, nofence⟩ := cond
      split at h
      · rename_i mem pending v fired
        obtain ⟨⟨f', vs'⟩, rest, eq⟩ := Option.map_eq_some_iff.mp h
        cases eq
        exact .cons ((accessibleB_iff x).mp acc)
          (fun k p m hk e => by have := avail _ hk; simp [inFlightB_iff.mpr e] at this)
          (fun pf => by simp [pendingFenceB_iff.mpr pf] at nofence) (fireT_sound fired) (ih rest)
      · contradiction
    · contradiction

theorem groupC_complete {a : Agent} {s : Machine} {es : List Emission} {f : Machine}
    {vs : List (Option MemCell)} (g : FireGroup l a s es f vs) : groupC l a s es = some (f, vs) := by
  induction g with
  | nil => rfl
  | @cons s x mem pending v xs final vs access available ordered fire rest ih =>
    have cond : (accessibleB l x && x.event.accesses.all (fun k => !inFlightB s.trace k.2.1) &&
        !pendingFenceB s x) = true := by
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true]
      refine ⟨⟨(accessibleB_iff x).mpr access, fun ⟨k, p, m⟩ hk => ?_⟩, ?_⟩
      · cases e : inFlightB s.trace p
        · rfl
        · exact absurd (inFlightB_iff.mp e) (available k p m hk)
      · cases e : pendingFenceB s x
        · rfl
        · exact absurd (pendingFenceB_iff.mp e) ordered
    rw [groupC, if_pos cond, fireT_complete fire]
    simp [ih]

theorem signalClear_iff {b : Bump} {dst : List Addr} :
    signalClear b dst = true ↔ ∀ p, b.counter = .word p → p ∉ dst := by
  unfold signalClear
  split <;> simp_all

theorem bumpMem_set {w : CellWrites} {m : DistState} {b : Bump} (op : b.op = .set) (old : Nat) :
    bumpMem w m b old = bumpMem w m b 0 := by
  cases hc : b.counter <;> simp [bumpMem, hc, op, SignalOp.apply]

theorem deliverC_sound {s t : Config P} {pre post : List Outstanding} {o : Outstanding}
    (split : s.pending = pre ++ o :: post) (h : deliverC l s pre o post = some t) :
    step l s (.delivery o.start) t := by
  unfold deliverC at h
  split at h
  · contradiction
  · rename_i b bound
    split at h
    · contradiction
    · rename_i old read
      split at h
      · rename_i ok
        cases h
        simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true'] at ok
        obtain ⟨⟨⟨ordered, disjoint⟩, access⟩, free⟩ := ok
        refine step.deliver split bound (fun add => ?_) (fun prior hp f => ?_) (fun p eq => ?_)
          ((accessibleB_iff _).mp access) (fun k p m hk other ho => ?_)
        · simp only [add, if_true] at read; rw [← countC_eq]; exact read
        · have := ordered prior hp; rw [fencedBeforeB_iff.mpr f] at this; contradiction
        · exact signalClear_iff.mp disjoint p eq
        · simpa using free _ hk other ho
      · contradiction

theorem deliverC_complete {s : Config P} {pre post : List Outstanding} {o : Outstanding}
    {b : Bump} {old : Nat} (bound : o.transfer.completion = some b)
    (counter : b.op = .add → s.count? l.initialCount b.counter = some old)
    (ordered : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o)
    (disjointSignal : ∀ p, b.counter = .word p → p ∉ o.transfer.dst)
    (access : (Event.complete o.transfer).AccessibleBy l.symm o.owner)
    (free : ∀ k p m, (k,p,m) ∈ (Event.complete o.transfer).accesses →
      ∀ other ∈ pre ++ post, p ∉ other.transfer.dst) :
    deliverC l s pre o post = some { s with
      mem := deliverMemory l.cells s.toMachine o b old
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
  have read : (if b.op = .add then countC l s.toMachine b.counter else some 0) =
      some (if b.op = .add then old else 0) := by
    split
    · rename_i add; rw [countC_eq]; exact counter add
    · rfl
  have mem : deliverMemC l.cells s.toMachine o b (if b.op = .add then old else 0) =
      deliverMemory l.cells s.toMachine o b old := by
    split
    · rfl
    · rename_i set
      simp only [deliverMemC, deliverMemory]
      exact (bumpMem_set (by cases h : b.op <;> simp_all) old).symm
  unfold deliverC
  simp only [bound, read]
  split
  · rw [mem]
  · rename_i bad
    exfalso
    apply bad
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true']
    refine ⟨⟨⟨fun prior hp => ?_, ?_⟩, (accessibleB_iff _).mpr access⟩, fun ⟨k, p, m⟩ hk other ho => ?_⟩
    · cases e : fencedBeforeB s.toMachine prior o
      · rfl
      · exact absurd (fencedBeforeB_iff.mp e) (ordered prior hp)
    · exact signalClear_iff.mpr disjointSignal
    · simpa using free k p m hk other ho

namespace Explorable
variable (X : Explorable l)

theorem move_sound {s t : Config P} {a : Agent} (h : X.move s a = some t) :
    step l s (.agent a) t := by
  unfold move at h
  split at h
  · rename_i pc atPC
    dsimp only at h
    split at h
    · rename_i ok
      obtain ⟨owner, fp⟩ := ok
      obtain ⟨m, run, rfl⟩ := Option.map_eq_some_iff.mp h
      refine step.segment atPC rfl owner (fun p hp => ?_) run
      have := (List.all_eq_true.mp fp) p ((X.footprint_iff a pc s.mem p).mp hp)
      simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at this
      exact ⟨this.1, fun f => by simp [inFlightB_iff.mpr f] at this⟩
    · contradiction
  · rename_i hd tl k atPC
    split at h
    · rename_i owned
      obtain ⟨⟨f, vs⟩, fired, rfl⟩ := Option.map_eq_some_iff.mp h
      exact step.fire atPC (fun x hx => by simpa using (List.all_eq_true.mp owned) x hx)
        (groupC_sound fired)
    · contradiction
  · contradiction

theorem moves_sound {s t : Config P} {c : Choice} (h : (c, t) ∈ X.moves s) : step l s c t := by
  rcases List.mem_append.mp h with h | h
  · obtain ⟨a, -, eq⟩ := List.mem_filterMap.mp h
    obtain ⟨u, mv, eq⟩ := Option.map_eq_some_iff.mp eq
    cases eq
    exact X.move_sound mv
  · obtain ⟨⟨pre, o, post⟩, split, eq⟩ := List.mem_filterMap.mp h
    obtain ⟨u, dv, eq⟩ := Option.map_eq_some_iff.mp eq
    cases eq
    exact deliverC_sound (mem_splits.mp split) dv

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

theorem moves_complete {s t : Config P} {c : Choice} (w : X.Within s) (mv : step l s c t) :
    (c, t) ∈ X.moves s := by
  cases mv with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    have inA := w a (by simp [atPC])
    refine List.mem_append_left _ (List.mem_filterMap.mpr ⟨a, inA, ?_⟩)
    have fp : (X.footprint a pc s.mem).all
        (fun p => decide (AccessibleAt l.symm a p) && !inFlightB s.trace p) = true :=
      List.all_eq_true.mpr fun p hp => by
        obtain ⟨acc, nf⟩ := access p ((X.footprint_iff a pc s.mem p).mpr hp)
        cases e : inFlightB s.trace p
        · simpa using acc
        · exact absurd (inFlightB_iff.mp e) nf
    simp [move, atPC, owner, fp, success]
  | @fire a h tl k final values atPC owned events =>
    have inA := w a (by simp [atPC])
    refine List.mem_append_left _ (List.mem_filterMap.mpr ⟨a, inA, ?_⟩)
    have own : (h :: tl).all (fun x => decide (x.actor.within a)) = true :=
      List.all_eq_true.mpr fun x hx => by simpa using owned x hx
    rw [show X.move s a = some { final with pc := Function.update s.pc a (some (.ready (k values))) } by
      simp only [move, atPC, own, if_true, groupC_complete events, Option.map_some]]
    rfl
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    refine List.mem_append_right _ (List.mem_filterMap.mpr ⟨(pre, o, post),
      mem_splits.mpr outstanding, ?_⟩)
    rw [deliverC_complete bound counter ordered disjointSignal access free]
    rfl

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
    leaves X r n s =
      if (X.choose r s).isEmpty then [([], s, if X.done s then .complete else .stuck)] else
      match n with
      | 0 => [([], s, .cutoff)]
      | n + 1 => (X.choose r s).flatMap fun ct => (leaves X r n ct.2).map fun r => (ct.1 :: r.1, r.2) := by
  rw [leaves.eq_def]

private theorem no_step_of_complete {s : Config P} {c : Choice} {t : Config P}
    (fin : Complete s) : ¬ step l s c t := by
  intro mv
  cases mv with
  | segment atPC => simp [fin.1] at atPC
  | fire atPC => simp [fin.1] at atPC
  | deliver outstanding bound =>
    rw [fin.2 _ (by rw [outstanding]; simp)] at bound
    contradiction

private theorem leaf_here (X : Explorable l) {s : Config P} (w : X.Within s)
    (empty : (X.moves s).isEmpty = true) :
    let st := if X.done s then Status.complete else .stuck
    (st = .complete → Complete s) ∧ (st = .stuck → ¬ Complete s ∧ ∀ c t, ¬ step l s c t) := by
  intro st
  refine ⟨fun eq => ?_, fun eq => ⟨fun fin => ?_, fun c t mv => ?_⟩⟩
  · by_cases d : X.done s = true
    · exact (X.done_iff w).mp d
    · simp [st, d] at eq
  · simp [st, (X.done_iff w).mpr fin] at eq
  · have := X.moves_complete w mv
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
    by_cases empty : (X.choose r s).isEmpty = true
    · simp [empty] at h
      obtain ⟨h1, h2, h3⟩ := h
      subst h1 h2 h3
      exact ⟨.nil _, leaf_here X w (by rwa [X.choose_isEmpty] at empty)⟩
    · simp [empty] at h; obtain ⟨rfl, rfl, rfl⟩ := h; exact ⟨.nil _, by simp, by simp⟩
  | succ n ih =>
    rw [leaves_unfold] at h
    by_cases empty : (X.choose r s).isEmpty = true
    · simp [empty] at h
      obtain ⟨h1, h2, h3⟩ := h
      subst h1 h2 h3
      exact ⟨.nil _, leaf_here X w (by rwa [X.choose_isEmpty] at empty)⟩
    · simp only [empty, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map] at h
      obtain ⟨⟨c, t⟩, mv, ⟨rest, f', st'⟩, inner, eq⟩ := h
      simp only [Prod.mk.injEq] at eq
      obtain ⟨rfl, rfl, rfl⟩ := eq
      have mv := X.moves_sound (X.choose_sub mv)
      obtain ⟨run, fin, stuck⟩ := ih (X.within_step w mv) inner
      exact ⟨.cons mv run, fin, stuck⟩

/-- If no leaf is `cutoff`, every complete `Run` from `s` is a `complete` leaf. -/
theorem leaves_complete (X : Explorable l) {n : Nat} {s : Config P} (w : X.Within s)
    (clean : ∀ r ∈ leaves X false n s, r.2.2 = .complete ∨ r.2.2 = .stuck)
    {cs : Schedule} {f : Config P} (run : Run l s cs f) (fin : Complete f) :
    (cs, f, .complete) ∈ leaves X false n s := by
  induction run generalizing n with
  | nil s =>
    have empty : (X.moves s).isEmpty = true := by
      rw [List.isEmpty_iff, List.eq_nil_iff_forall_not_mem]
      rintro ⟨c, t⟩ mem
      exact no_step_of_complete fin (X.moves_sound mem)
    rw [leaves_unfold, Explorable.choose_false]
    simp [empty, (X.done_iff w).mpr fin]
  | @cons s t u c cs mv run ih =>
    have mem := X.moves_complete w mv
    have empty : (X.moves s).isEmpty = false := by
      cases e : X.moves s with
      | nil => simp [e] at mem
      | cons => rfl
    cases n with
    | zero =>
      have := clean ([], s, .cutoff) (by rw [leaves_unfold, Explorable.choose_false]; simp [empty])
      simp at this
    | succ n =>
      have inner := ih (X.within_step w mv) (n := n) (fun r hr => clean (c :: r.1, r.2) (by
        rw [leaves_unfold, Explorable.choose_false]
        simp only [empty, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map]
        exact ⟨(c, t), mem, r, hr, rfl⟩)) fin
      rw [leaves_unfold, Explorable.choose_false]
      simp only [empty, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map]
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
  truncated : Bool
  /-- Built with the reduction: `finals` is sound, and complete when the launch meets
  `ReduceSound` (`explore_reduce_complete`); not proved complete with transfers. -/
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

/-- Without the reduction and with no truncation, the observation of every complete `Run` from the launch is a reported final state. -/
theorem explore_complete (X : Explorable l) {σ : DistState} {obs : List (String × Addr)}
    {fuel : Nat} (untruncated : (explore X σ obs fuel).truncated = false)
    {cs : Schedule} {f : Config P} (run : Run l (l.initial σ) cs f) (fin : Complete f) :
    observe obs f ∈ (explore X σ obs fuel).finals := by
  have clean : ∀ r ∈ leaves X false fuel (l.initial σ), r.2.2 = .complete ∨ r.2.2 = .stuck := by
    intro r hr
    simp only [explore, List.any_eq_false, beq_iff_eq] at untruncated
    obtain ⟨a, b, st⟩ := r
    cases st
    · exact .inl rfl
    · exact .inr rfl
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
    ("truncated", r.truncated),
    ("reduced", r.reduced)]

end VeriTile.Dist.Explore
