/- S8.3 (#277). TileLang and TileScale litmus entries formalized and proved in
VeriTile.Dist (`documents/dist/LitmusTileLang.md`).

All 20 entries (10 TileLang `TL-01`..`TL-10` and 10 TileScale `TS-01`..`TS-10`)
are modeled as executable `Dist.Launch` event cuts. TileScale front-end
admission (`T.ld`, `T.st`, `T.wait_*`, #1606) is owner-deferred, so the
TileScale entries use hand-written `Dist.Launch` encodings aligned with
`VeriTile.TileLang.Scale.Mem` and `VeriTile.TileLang.Scale.Comm`, matching
K-M.16 (#195).

For every DRF row we prove closed, zero-premise theorems establishing:
- `DRF (launch t) (init t)` (over all reachable prefixes),
- `Completes (launch t) (init t)` (non-vacuity),
- universal final-state agreement on all complete runs, and
- unreachability of forbidden stale / overwritten / lost-update outcomes.

For every UB / race row we prove closed, zero-premise theorems establishing:
- `¬ DRF (launch t) (init t)` via a concrete reachable `DataRace`, and
- reachable stale / overwritten / lost-update witnesses where applicable.

For D2 row `TS-03` we prove both readings: DRF + `42` under `.global` and
`¬ DRF` (`DataRace`) under `.ownRank`.

Lowering-alignment theorems connect TileLang synchronization events to
`VeriTile.Dist.Primitive.TileLangSync` (carrying `Assumption.tilelang_barrier_phase_reading`,
A19) and TileScale events to `VeriTile.TileLang.Scale.Mem` / `Scale.Comm`. -/
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Event.TileLangSync
import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.Dist.LitmusTileLang
open VeriTile.Dist VeriTile.Dist.Explore VeriTile.Dist.Primitive
open VeriTile.Triton (MemCell)
open VeriTile.TileLang.Scale
open private bumpMem deliverMemory from VeriTile.Dist.Exec

/-! ## 1. Cut Framework (`Launch`, `Explorable`, `ReduceSound`) -/

abbrev PC := Nat × Nat
abbrev Op := Agent → PC → Next PC

def readNatCell (v : MemCell) : Nat := (v.readAs .nat).getD 999

def issue (e : Event) (d : Nat → AccessValue := fun _ => .noValue)
    (keepVal : Bool := Bool.false) : Op := fun a pc =>
  .emitGroup ⟨a, e, d pc.2⟩ [] fun vs =>
    (pc.1 + 1, if keepVal then pc.2 else match vs with | some v :: _ => readNatCell v | _ => pc.2)

def put (p : Addr) (n : Nat) (m : Mode := .plain) : Op :=
  issue (.access .store p m) (fun _ => .store (.of .nat n)) Bool.true

def save (p : Addr) (f : Nat → Nat := id) : Op :=
  issue (.access .store p .plain) (fun v => .store (.of .nat (f v))) Bool.true

def load (p : Addr) (m : Mode := .plain) : Op :=
  issue (.access .load p m)

def poll (p : Addr) (m : Mode) (cmp : Cmp := .eq) (n := 1) : Op :=
  issue (.wait (.word p) cmp n m) (fun _ => .noValue) Bool.true

def bumpWord (p : Addr) (m : Mode) (op : SignalOp := .set) (amt := 1) : Op :=
  issue (.bump ⟨.word p, op, amt, m⟩) (fun _ => .noValue) Bool.true

def atomicAdd (p : Addr) (delta : Nat) (m : Mode) : Op :=
  issue (.access .update p m) (fun _ => .update fun old => .of .nat (readNatCell old + delta)) Bool.true

def arrive (c : Counter) (m : Mode) : Op :=
  issue (.bump ⟨c, .add, 1, m⟩) (fun _ => .noValue) Bool.true

def leave (c : Counter) (m : Mode) (n : Nat) : Op :=
  issue (.wait c .ge n m) (fun _ => .noValue) Bool.true

def transfer (s d : Addr) (nbi : Bool) (completion : Bump) : Op :=
  issue (.initiate ⟨[s], [d], nbi, some completion⟩) (fun _ => .noValue) Bool.true

def quietOp (a : Agent) (n := 1) : Op :=
  issue (.wait (.delivered a) .ge n (.shmem .acquire)) (fun _ => .noValue) Bool.true

def readOut (p dst : Addr) : List Op := [load p, save dst]

structure Cut where
  scripts : List (Agent × List Op)
  rosters : List (Counter × List Agent) := []
  reach : ShmemReach := .ownRank
  initial : List (Addr × Nat) := []

def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

def launch (t : Cut) : Launch PC where
  program a := {
    segment := fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    next := fun pc _ => match ((t.scripts.lookup a).getD [])[pc.1]? with
      | some e => e a pc
      | none => .finish }
  start a := if a ∈ t.scripts.map Prod.fst then some (0, 0) else none
  symm _ := Bool.true
  reach := t.reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := t.rosters.lookup c
  cells := writes

def explorer (t : Cut) : Explorable (launch t) where
  agents := t.scripts.map Prod.fst
  starts a h := by
    by_contra ne
    simp [launch, ne] at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [launch]

def init (t : Cut) : DistState :=
  t.initial.foldl (fun state (p, n) => DistState.putCell state p (.of .nat n))
    (DistState.single default)

theorem cut_reduction (t : Cut) : ReduceSound (launch t) where
  canonical _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    constructor
    · intro s _ run; cases run; intro _ _; rfl
    · intro s _ run; cases run
      exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro s u _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨u, rfl, fun _ h => h.elim, same⟩
  localNext _ _ _ _ _ _ := rfl

/-! ## 2. General Exhaustive Prefix & Witness Checkers -/

/-- Every `.segment` occurrence in `h` has empty read and write sets. -/
def EmptySegs (h : History) : Prop :=
  ∀ x ∈ h, ∀ a r w, x = .segment a r w → r = ∅ ∧ w = ∅

theorem emptySegs_step (t : Cut) {s u : Config PC} {c : Choice}
    (hs : EmptySegs s.history) (mv : step (launch t) s c u) : EmptySegs u.history := by
  cases mv with
  | @segment a pc seg mem atPC hseg =>
    intro x hx a' r w hxeq
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hs x hx a' r w hxeq
    · subst hseg
      simp only [launch, Occurrence.segment.injEq] at hxeq
      exact ⟨hxeq.2.1.symm, hxeq.2.2.symm⟩
  | @fire a h tl k final vs atPC owned fg =>
    intro x hx a' r w hxeq
    have go : ∀ {m f : Machine} {xs : List Emission} {vs' : List (Option MemCell)},
        FireGroup (launch t) a m xs f vs' → EmptySegs m.history → EmptySegs f.history := by
      intro m f xs vs' fg' hm
      induction fg' with
      | nil => exact hm
      | cons _ _ _ _ _ ih =>
        apply ih
        intro y hy a'' r' w' hyeq
        simp only [List.mem_append, List.mem_singleton] at hy
        rcases hy with hy | rfl
        · exact hm y hy a'' r' w' hyeq
        · cases hyeq
    exact go fg hs x hx a' r w hxeq
  | @deliver =>
    intro x hx a' r w hxeq
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hs x hx a' r w hxeq
    · cases hxeq

theorem emptySegs_run (t : Cut) {σ : DistState} {cs : Schedule} {f : Config PC}
    (run : Run (launch t) ((launch t).initial σ) cs f) : EmptySegs f.history := by
  have go : ∀ {s u : Config PC} {cs' : Schedule},
      Run (launch t) s cs' u → EmptySegs s.history → EmptySegs u.history := by
    intro s u cs' r
    induction r with
    | nil _ => exact id
    | cons mv _ ih => intro hs; exact ih (emptySegs_step t hs mv)
  exact go run (by intro x hx; simp [Launch.initial] at hx)

/-- Computable list of memory accesses of an occurrence under `EmptySegs`. -/
def occAccesses : Occurrence → List (AccessKind × Addr × Mode)
  | .segment .. => []
  | .issued _ e => e.event.accesses
  | .delivered _ tr _ => (Event.complete tr).accesses

theorem occAccesses_iff {h : History} (he : EmptySegs h) {x : Occurrence} (hx : x ∈ h)
    {p : Addr} {k : AccessKind} {m : Mode} :
    x.access p k m ↔ (k, p, m) ∈ occAccesses x := by
  cases x with
  | segment a r w =>
    obtain ⟨hr, hw⟩ := he _ hx a r w rfl
    subst hr; subst hw
    cases k <;> cases m <;> simp [Occurrence.access, occAccesses]
  | issued _ e => simp [Occurrence.access, occAccesses]
  | delivered _ tr _ => simp [Occurrence.access, occAccesses]

theorem occAccesses_sound {x : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (hm : (k, p, m) ∈ occAccesses x) : x.access p k m := by
  cases x with
  | segment => simp [occAccesses] at hm
  | issued _ e => simpa [Occurrence.access, occAccesses] using hm
  | delivered _ tr _ => simpa [Occurrence.access, occAccesses] using hm

/-- Check a boolean predicate on EVERY reachable configuration (including prefixes). -/
def checkAllRuns {P : Type} {l : Launch P} (X : Explorable l) (pred : Config P → Bool) :
    Nat → Config P → Bool
  | 0, s => pred s && (X.moves s).isEmpty
  | n + 1, s => pred s && (X.moves s).all fun (_, t) => checkAllRuns X pred n t

theorem checkAllRuns_sound {P : Type} {l : Launch P} (X : Explorable l) {pred : Config P → Bool}
    {n : Nat} {s : Config P} (w : X.Within s) (h : checkAllRuns X pred n s = Bool.true)
    {cs : Schedule} {f : Config P} (run : Run l s cs f) : pred f = Bool.true := by
  induction run generalizing n with
  | nil s =>
    cases n <;> simp [checkAllRuns] at h <;> exact h.1
  | @cons s t u c cs mv run ih =>
    have mem := X.moves_complete w mv
    cases n with
    | zero =>
      simp [checkAllRuns, List.isEmpty_iff] at h
      simp [h.2] at mem
    | succ n =>
      simp only [checkAllRuns, Bool.and_eq_true, List.all_eq_true] at h
      exact ih (X.within_step w mv) (h.2 (c, t) mem)

def choiceEq : Choice → Choice → Bool
  | .agent a, .agent b => a == b
  | .delivery m, .delivery n => m == n
  | _, _ => Bool.false

theorem choiceEq_eq {c1 c2 : Choice} (h : choiceEq c1 c2 = Bool.true) : c1 = c2 := by
  cases c1 <;> cases c2 <;> simp [choiceEq] at h <;> subst h <;> rfl

/-- Deterministic replay of an explicit witness schedule. -/
def execSched {P : Type} {l : Launch P} (X : Explorable l) :
    Schedule → Config P → Option (Config P)
  | [], s => some s
  | c :: cs, s =>
    match (X.moves s).find? (fun m => choiceEq m.1 c) with
    | some (_, t) => execSched X cs t
    | none => none

theorem execSched_sound {P : Type} {l : Launch P} (X : Explorable l)
    {cs : Schedule} {s f : Config P} (h : execSched X cs s = some f) :
    Run l s cs f := by
  induction cs generalizing s with
  | nil => simp [execSched] at h; subst h; exact .nil _
  | cons c cs ih =>
    simp only [execSched] at h
    cases hf : (X.moves s).find? (fun m => choiceEq m.1 c) with
    | none => simp [hf] at h
    | some mt =>
      rcases mt with ⟨c', t⟩
      simp only [hf] at h
      have hmem := List.mem_of_find?_eq_some hf
      have hpred := List.find?_some hf
      have hceq : c' = c := choiceEq_eq hpred
      subst hceq
      exact .cons (X.moves_sound hmem) (ih h)

/-- Depth-first search for a reachable configuration satisfying `pred`. -/
def findRun {P : Type} {l : Launch P} (X : Explorable l) (pred : Config P → Bool) :
    Nat → Config P → Option (Schedule × Config P)
  | 0, s => if pred s then some ([], s) else none
  | n + 1, s =>
    if pred s then some ([], s)
    else (X.moves s).findSome? fun (c, t) =>
      (findRun X pred n t).map fun (cs, f) => (c :: cs, f)

theorem findRun_sound {P : Type} {l : Launch P} (X : Explorable l) {pred : Config P → Bool}
    {n : Nat} {s : Config P} {cs : Schedule} {f : Config P}
    (h : findRun X pred n s = some (cs, f)) :
    Run l s cs f ∧ pred f = Bool.true := by
  induction n generalizing s cs f with
  | zero =>
    simp only [findRun] at h
    split at h
    · cases h; exact ⟨.nil _, ‹_›⟩
    · cases h
  | succ n ih =>
    simp only [findRun] at h
    split at h
    · cases h; exact ⟨.nil _, ‹_›⟩
    · obtain ⟨⟨c, t⟩, hmem, hsome⟩ := List.exists_of_findSome?_eq_some h
      cases e : findRun X pred n t with
      | none => simp [e] at hsome
      | some cf =>
        simp [e] at hsome
        obtain ⟨rfl, rfl⟩ := hsome
        obtain ⟨run, hp⟩ := ih e
        exact ⟨.cons (X.moves_sound hmem) run, hp⟩

theorem exists_run_of_findRun {P : Type} {l : Launch P} (X : Explorable l)
    {pred : Config P → Bool} {n : Nat} {s : Config P}
    (h : (findRun X pred n s).isSome = Bool.true) :
    ∃ cs f, Run l s cs f ∧ pred f = Bool.true := by
  cases e : findRun X pred n s with
  | none => simp [e] at h
  | some cf => exact ⟨cf.1, cf.2, findRun_sound X e⟩

/-! ## 3. Computable Sound Under-Approximation and Over-Approximation of `HB` -/

def atomicForB (a b : Agent) : Mode → Mode → Bool
  | .atomic s _, .atomic s' _ => decide (s.covers a b) && decide (s'.covers a b)
  | .shmem _, .shmem _ => Bool.true
  | _, _ => Bool.false

theorem atomicForB_iff (a b : Agent) (m m' : Mode) :
    atomicForB a b m m' = Bool.true ↔ Mode.AtomicFor a b m m' := by
  cases m <;> cases m' <;> simp [atomicForB, Mode.AtomicFor]

def modePairsB (reach : ShmemReach) (p : Addr) (a b : Agent) : Mode → Mode → Bool
  | .atomic s o, .atomic s' o' =>
      o.releases && o'.acquires && decide (s.covers a b) && decide (s'.covers a b)
  | .shmem o, .shmem o' =>
      o.releases && o'.acquires && (reach == .global || p.space == .global b.rankOf)
  | _, _ => Bool.false

theorem modePairsB_iff (reach : ShmemReach) (p : Addr) (a b : Agent) (m m' : Mode) :
    modePairsB reach p a b m m' = Bool.true ↔ Mode.Pairs reach p a b m m' := by
  cases m <;> cases m' <;>
    simp [modePairsB, Mode.Pairs, Bool.and_eq_true, Bool.or_eq_true, and_assoc]

def isBarrierB : Counter → Bool
  | .phase .. | .rendezvous .. => Bool.true
  | _ => Bool.false

theorem isBarrierB_iff (c : Counter) : isBarrierB c = Bool.true ↔ c.IsBarrier := by
  cases c <;> simp [isBarrierB, Counter.IsBarrier]

def extendsReleaseB (c : Counter) (x : Occurrence) : Bool :=
  match c with
  | .word q =>
    (occAccesses x).all fun (k, p, m) =>
      if p == q && k.writes then
        k == .update && match m with | .atomic .. => Bool.true | _ => Bool.false
      else Bool.true
  | _ =>
    match x.event? with
    | none => Bool.true
    | some e =>
      match e.2.bump? with
      | none => Bool.true
      | some b =>
        if b.counter == c then
          b.op == .add && match b.mode with | .atomic .. => Bool.true | _ => Bool.false
        else Bool.true

theorem extendsReleaseB_sound {h : History} (he : EmptySegs h) {c : Counter} {x : Occurrence}
    (hx : x ∈ h) (hb : extendsReleaseB c x = Bool.true) : x.extendsRelease c := by
  cases c with
  | word q =>
    intro k m hacc hw
    have hmem := (occAccesses_iff he hx).mp hacc
    simp only [extendsReleaseB, List.all_eq_true] at hb
    have h1 := hb (k, q, m) hmem
    simp only [beq_self_eq_true, hw, Bool.and_self, ↓reduceIte, Bool.and_eq_true,
      beq_iff_eq] at h1
    refine ⟨h1.1, ?_⟩
    cases m <;> simp at h1
    exact ⟨_, _, rfl⟩
  | phase _ _ | rendezvous _ | delivered _ =>
    intro e hev b hbm hceq
    rw [Option.mem_def] at hbm
    simp only [extendsReleaseB, hev, hbm, hceq, beq_self_eq_true, ↓reduceIte,
      Bool.and_eq_true, beq_iff_eq] at hb
    refine ⟨hb.1, ?_⟩
    cases hm : b.mode <;> simp [hm] at hb
    exact ⟨_, _, rfl⟩

def onlyAddsToB (c : Counter) (x : Occurrence) : Bool :=
  match x with
  | .segment .. => Bool.true
  | .issued _ e =>
    match e.event with
    | .access k q _ => if c == .word q then !k.writes else Bool.true
    | .bump b => if b.counter == c then b.op == .add && b.mode != .plain else Bool.true
    | .complete tr =>
      (match tr.completion with
       | none => Bool.true
       | some b => if b.counter == c then b.op == .add && b.mode != .plain else Bool.true) &&
      tr.dst.all fun q => c != .word q
    | _ => Bool.true
  | .delivered _ tr _ =>
    (match tr.completion with
     | none => Bool.true
     | some b => if b.counter == c then b.op == .add && b.mode != .plain else Bool.true) &&
    tr.dst.all fun q => c != .word q

theorem onlyAddsToB_sound {h : History} (he : EmptySegs h) {c : Counter} {x : Occurrence}
    (hx : x ∈ h) (hb : onlyAddsToB c x = Bool.true) : x.onlyAddsTo c := by
  cases x with
  | segment a r w =>
    obtain ⟨_, hw⟩ := he _ hx a r w rfl
    subst hw
    intro q _; simp
  | issued _ e =>
    simp only [Occurrence.onlyAddsTo]
    cases ev : e.event with
    | access k q m =>
      intro hceq
      simp only [onlyAddsToB, ev, hceq, beq_self_eq_true, ↓reduceIte, Bool.not_eq_true'] at hb
      exact hb
    | bump b =>
      intro hceq
      simp only [onlyAddsToB, ev, hceq, beq_self_eq_true, ↓reduceIte, Bool.and_eq_true,
        beq_iff_eq, bne_iff_ne] at hb
      exact hb
    | complete tr =>
      simp only [Event.onlyAddsTo]
      simp only [onlyAddsToB, ev, Bool.and_eq_true, List.all_eq_true, bne_iff_ne] at hb
      refine ⟨?_, fun q hq => hb.2 q hq⟩
      intro b hbm hceq
      rw [Option.mem_def] at hbm
      have h1 := hb.1
      rw [hbm] at h1
      simp only [hceq, beq_self_eq_true, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at h1
      exact h1
    | fence _ | wait _ _ _ _ | initiate _ => trivial
  | delivered _ tr _ =>
    simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo]
    simp only [onlyAddsToB, Bool.and_eq_true, List.all_eq_true, bne_iff_ne] at hb
    refine ⟨?_, fun q hq => hb.2 q hq⟩
    intro b hbm hceq
    rw [Option.mem_def] at hbm
    have h1 := hb.1
    rw [hbm] at h1
    simp only [hceq, beq_self_eq_true, ↓reduceIte, Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at h1
    exact h1

def countingUnder (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  if !(i < j) then Bool.false
  else match h[i]? >>= Occurrence.event?, h[j]? >>= Occurrence.event? with
  | some (a, ev), some (b, .wait c cmp _ m') =>
    match ev.bump? with
    | some ⟨c', .add, _, m⟩ =>
      c' == c && (cmp == .ge || cmp == .eq || cmp == .gt) && !isBarrierB c &&
      modePairsB t.reach p a b m m' &&
      (List.range h.length).all fun k =>
        if i < k && k < j then
          match h[k]? with | some x => onlyAddsToB c x | none => Bool.true
        else Bool.true
    | _ => Bool.false
  | _, _ => Bool.false

theorem countingUnder_sound (t : Cut) {h : History} (he : EmptySegs h) {p : Addr} {i j : Nat}
    (hc : countingUnder t h p i j = Bool.true) : CountingEdge (launch t) h p i j := by
  unfold countingUnder at hc
  split at hc
  · cases hc
  · rename_i hlt; simp only [Bool.not_eq_true', decide_eq_false_iff_not, not_not] at hlt
    cases hi : (h[i]? >>= Occurrence.event?) with
    | none => simp [hi] at hc
    | some ae =>
      cases hj : (h[j]? >>= Occurrence.event?) with
      | none => simp [hi, hj] at hc
      | some be =>
        rcases ae with ⟨a, ev⟩; rcases be with ⟨b, ev'⟩
        cases ev' with
        | wait c cmp n m' =>
          cases hb : ev.bump? with
          | none => simp [hi, hj, hb] at hc
          | some bm =>
            rcases bm with ⟨c', op, amt, m⟩
            cases op with
            | set => simp [hi, hj, hb] at hc
            | add =>
              simp only [hi, hj, hb, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq,
                Bool.not_eq_true', List.all_eq_true] at hc
              obtain ⟨⟨⟨⟨rfl, hcmp⟩, hnbar⟩, hpairs⟩, hmid⟩ := hc
              refine ⟨a, ev, b, c', amt, m, cmp, n, m', hlt, hi, hb, hj, ?_, ?_, ?_, ?_⟩
              · rcases hcmp with (rfl | rfl) | rfl <;> simp
              · intro hbar; exact Bool.false_ne_true (hnbar.symm.trans ((isBarrierB_iff c').mpr hbar))
              · intro k x hik hkj hkx
                have hklt : k < h.length := (List.getElem?_eq_some_iff.mp hkx).1
                have hm := hmid k (List.mem_range.mpr hklt)
                simp only [hik, hkj, decide_true, hkx] at hm
                exact onlyAddsToB_sound he (List.mem_of_getElem? hkx) hm
              · exact (modePairsB_iff t.reach p a b m m').mp hpairs
        | access _ _ _ | fence _ | bump _ | initiate _ | complete _ => simp [hi, hj] at hc

def readsFromSyncUnder (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  if !(i < j) then Bool.false
  else match h[i]? >>= Occurrence.event?, h[j]? >>= Occurrence.event? with
  | some ae, some be =>
    match ae.2.releaseOf?, be.2.acquireOf? with
    | some (c, m), some (c', m') =>
      c == c' && !isBarrierB c && modePairsB t.reach p ae.1 be.1 m m' &&
      (List.range h.length).all fun k =>
        if i < k && k < j then
          match h[k]? with | some x => extendsReleaseB c x | none => Bool.true
        else Bool.true
    | _, _ => Bool.false
  | _, _ => Bool.false

theorem readsFromSyncUnder_sound (t : Cut) {h : History} (he : EmptySegs h) {p : Addr} {i j : Nat}
    (hr : readsFromSyncUnder t h p i j = Bool.true) :
    ∃ ae be c m, (h[i]? >>= Occurrence.event?) = some ae ∧
      (h[j]? >>= Occurrence.event?) = some be ∧
      ae.2.releaseOf? = some (c, m) ∧ ReadsFrom h i j c ∧ SyncEdge (launch t).reach p ae be := by
  unfold readsFromSyncUnder at hr
  split at hr
  · cases hr
  · rename_i hlt; simp only [Bool.not_eq_true', decide_eq_false_iff_not, not_not] at hlt
    cases hi : (h[i]? >>= Occurrence.event?) with
    | none => simp [hi] at hr
    | some ae =>
      cases hj : (h[j]? >>= Occurrence.event?) with
      | none => simp [hi, hj] at hr
      | some be =>
        cases hrel : ae.2.releaseOf? with
        | none => simp [hi, hj, hrel] at hr
        | some cm =>
          cases hacq : be.2.acquireOf? with
          | none => simp [hi, hj, hrel, hacq] at hr
          | some cm' =>
            rcases cm with ⟨c, m⟩; rcases cm' with ⟨c', m'⟩
            simp only [hi, hj, hrel, hacq, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true',
              List.all_eq_true] at hr
            obtain ⟨⟨⟨hcc, hnbar⟩, hpairs⟩, hmid⟩ := hr
            subst hcc
            refine ⟨ae, be, c, m, rfl, rfl, hrel, ⟨hlt, ?_, ?_⟩,
              ⟨c, m, m', hrel, hacq, (modePairsB_iff t.reach p ae.1 be.1 m m').mp hpairs⟩⟩
            · intro k x hik hkj hkx
              have hklt : k < h.length := (List.getElem?_eq_some_iff.mp hkx).1
              have hm := hmid k (List.mem_range.mpr hklt)
              simp only [hik, hkj, decide_true, hkx] at hm
              exact extendsReleaseB_sound he (List.mem_of_getElem? hkx) hm
            · intro hbar; exact Bool.false_ne_true (hnbar.symm.trans ((isBarrierB_iff c).mpr hbar))

def quietUnder (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  match h[i]?, h[j]? >>= Occurrence.event? with
  | some (.delivered a tr _), some (o, _) =>
    tr.dst.contains p &&
    (match tr.completion with | some c => c.counter == .delivered a | none => Bool.false) &&
    (t.reach == .global || p.space == .global o.rankOf) &&
    (List.range h.length).any fun q =>
      (List.range h.length).any fun r =>
        i < q && q < r && r < j &&
        countingUnder { t with reach := .global } h p i q &&
        (match h[q]? >>= Occurrence.program?, h[r]? >>= Occurrence.program? with
         | some b1, some b2 => b1 == b2 && b1.rankOf == a.rankOf
         | _, _ => Bool.false) &&
        readsFromSyncUnder t h p r j
  | _, _ => Bool.false

theorem quietUnder_sound (t : Cut) {h : History} (he : EmptySegs h) {p : Addr} {i j : Nat}
    (hq : quietUnder t h p i j = Bool.true) : QuietCompletionEdge (launch t) h p i j := by
  unfold quietUnder at hq
  cases hi : h[i]? with
  | none => simp [hi] at hq
  | some xi =>
    cases xi with
    | segment _ _ _ | issued _ _ => simp [hi] at hq
    | delivered a tr s =>
      cases hj : (h[j]? >>= Occurrence.event?) with
      | none => simp [hi, hj] at hq
      | some oe =>
        rcases oe with ⟨o, e⟩
        simp only [hi, hj, Bool.and_eq_true, List.contains_iff_mem, List.any_eq_true,
          Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hq
        obtain ⟨⟨⟨hp, hcomp⟩, hreach⟩, q, _, r, _, hqr⟩ := hq
        obtain ⟨⟨⟨⟨⟨_, hqr_lt⟩, _⟩, hcnt⟩, hprog⟩, hrfs⟩ := hqr
        have hcomp' : ∃ c ∈ tr.completion, c.counter = .delivered a := by
          cases hc : tr.completion with
          | none => simp [hc] at hcomp
          | some c => simp [hc] at hcomp; exact ⟨c, rfl, hcomp⟩
        have hprog' : ∃ b, (h[q]? >>= Occurrence.program?) = some b ∧
            (h[r]? >>= Occurrence.program?) = some b ∧ b.rankOf = a.rankOf := by
          cases hpq : (h[q]? >>= Occurrence.program?) with
          | none => simp [hpq] at hprog
          | some b1 =>
            cases hpr : (h[r]? >>= Occurrence.program?) with
            | none => simp [hpq, hpr] at hprog
            | some b2 =>
              simp [hpq, hpr] at hprog
              obtain ⟨rfl, hbr⟩ := hprog
              exact ⟨b1, rfl, rfl, hbr⟩
        obtain ⟨b, hpq, hpr, hbrank⟩ := hprog'
        have hcnt' : CountingEdge { launch t with reach := .global } h p i q :=
          countingUnder_sound { t with reach := .global } he hcnt
        obtain ⟨rel, oe', c, m, hrelAt, hj', hrelOf, hrf, hsync⟩ := readsFromSyncUnder_sound t he hrfs
        rw [hj] at hj'; cases hj'
        exact ⟨a, tr, s, q, r, b, o, e, hi, hp, hcomp', hcnt', hqr_lt, hpq, hpr, hbrank, hj,
          hreach, .inr ⟨rel, c, m, hrelAt, hrelOf, hrf, hsync⟩⟩

def directHBUnder (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  if !(i < j) then Bool.false
  else match h[i]?, h[j]? with
  | some x, some y =>
    (match x.program?, y.program? with | some a, some b => a == b | _, _ => Bool.false) ||
    readsFromSyncUnder t h p i j ||
    countingUnder t h p i j ||
    quietUnder t h p i j
  | _, _ => Bool.false

theorem directHBUnder_sound (t : Cut) {h : History} (he : EmptySegs h) {p : Addr} {i j : Nat}
    (hd : directHBUnder t h p i j = Bool.true) : DirectHB (launch t) h p i j := by
  unfold directHBUnder at hd
  split at hd
  · cases hd
  · rename_i hlt; simp only [Bool.not_eq_true', decide_eq_false_iff_not, not_not] at hlt
    cases hi : h[i]? with
    | none => simp [hi] at hd
    | some x =>
      cases hj : h[j]? with
      | none => simp [hi, hj] at hd
      | some y =>
        simp only [hi, hj, Bool.or_eq_true] at hd
        refine ⟨x, y, hi, hj, hlt, ?_⟩
        rcases hd with ((hpo | hrfs) | hcnt) | hq
        · left
          cases hpx : x.program? with
          | none => simp [hpx] at hpo
          | some a =>
            cases hpy : y.program? with
            | none => simp [hpx, hpy] at hpo
            | some b =>
              simp [hpx, hpy] at hpo
              subst hpo
              exact ⟨a, rfl, rfl⟩
        · obtain ⟨ae, be, c, m, hae, hbe, hrel, hrf, hsync⟩ := readsFromSyncUnder_sound t he hrfs
          simp [hi] at hae; simp [hj] at hbe
          exact .inr (.inr (.inr (.inl ⟨ae, be, c, m, hae, hbe, hrel, hrf, hsync⟩)))
        · exact .inr (.inr (.inr (.inr (.inl (countingUnder_sound t he hcnt)))))
        · exact .inr (.inr (.inr (.inr (.inr (.inr (quietUnder_sound t he hq))))))

def reachUnder (t : Cut) (h : History) (p : Addr) : Nat → List Nat → List Nat
  | 0, acc => acc
  | fuel + 1, acc =>
    let next := (List.range h.length).filter fun v =>
      !(acc.contains v) && acc.any fun u => u < v && directHBUnder t h p u v
    if next.isEmpty then acc else reachUnder t h p fuel (acc ++ next)

theorem reachUnder_sound (t : Cut) {h : History} (he : EmptySegs h) {p : Addr} {i : Nat}
    (fuel : Nat) (acc : List Nat) (hacc : ∀ u ∈ acc, u = i ∨ HB (launch t) h p i u) :
    ∀ v ∈ reachUnder t h p fuel acc, v = i ∨ HB (launch t) h p i v := by
  induction fuel generalizing acc with
  | zero => exact hacc
  | succ fuel ih =>
    unfold reachUnder
    dsimp only
    split
    · exact hacc
    · apply ih
      intro v hv
      simp only [List.mem_append, List.mem_filter, List.mem_range, Bool.and_eq_true,
        List.any_eq_true] at hv
      rcases hv with hv | ⟨_, _, u, hu, _, hdir⟩
      · exact hacc v hv
      · have hd := directHBUnder_sound t he hdir
        rcases hacc u hu with rfl | hbu
        · exact .inr (.single hd)
        · exact .inr (hbu.tail hd)

def orderedUnder (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  i < j && (reachUnder t h p h.length [i]).contains j

theorem orderedUnder_sound (t : Cut) {h : History} (he : EmptySegs h) {p : Addr} {i j : Nat}
    (ho : orderedUnder t h p i j = Bool.true) : HB (launch t) h p i j := by
  simp only [orderedUnder, Bool.and_eq_true, decide_eq_true_eq, List.contains_iff_mem] at ho
  have hv := reachUnder_sound t he (i := i) h.length [i] (by simp) j ho.2
  rcases hv with rfl | hb
  · exact absurd ho.1 (Nat.lt_irrefl _)
  · exact hb

def raceFreeHistoryB (t : Cut) (h : History) : Bool :=
  (List.range h.length).all fun i =>
    (List.range h.length).all fun j =>
      if !(i < j) then Bool.true
      else match h[i]?, h[j]? with
      | some x, some y =>
        (occAccesses x).all fun (k, p, m) =>
          (occAccesses y).all fun (k', p', m') =>
            if p == p' && (k.writes || k'.writes) && !atomicForB x.owner y.owner m m' then
              orderedUnder t h p i j
            else Bool.true
      | _, _ => Bool.true

theorem raceFreeHistoryB_sound (t : Cut) {h : History} (he : EmptySegs h)
    (hrf : raceFreeHistoryB t h = Bool.true) : ¬ DataRace (launch t) h := by
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hxi, hyj, haccx, haccy, hw, hna, hnhb⟩
  have hi : i < h.length := (List.getElem?_eq_some_iff.mp hxi).1
  have hj : j < h.length := (List.getElem?_eq_some_iff.mp hyj).1
  simp only [raceFreeHistoryB, List.all_eq_true, List.mem_range] at hrf
  have h1 := hrf i hi j hj
  simp only [hlt, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hxi, hyj,
    List.all_eq_true] at h1
  have hmx := (occAccesses_iff he (List.mem_of_getElem? hxi)).mp haccx
  have hmy := (occAccesses_iff he (List.mem_of_getElem? hyj)).mp haccy
  have h2 := h1 (k, p, m) hmx (k', p, m') hmy
  have hwB : (k.writes || k'.writes) = Bool.true := by rcases hw with h | h <;> simp [h]
  have hnaB : atomicForB x.owner y.owner m m' = Bool.false := by
    by_cases e : atomicForB x.owner y.owner m m' = Bool.true
    · exact absurd ((atomicForB_iff _ _ _ _).mp e) hna
    · exact Bool.eq_false_iff.mpr e
  simp only [beq_self_eq_true, hwB, hnaB, Bool.not_false, Bool.and_self, ↓reduceIte] at h2
  exact hnhb (orderedUnder_sound t he h2)

theorem drf_of_checkAllRuns (t : Cut) (fuel : Nat)
    (h : checkAllRuns (explorer t) (fun f => raceFreeHistoryB t f.history) fuel
      ((launch t).initial (init t)) = Bool.true) :
    DRF (launch t) (init t) := by
  intro sched final run
  have hrf := checkAllRuns_sound (explorer t) ((explorer t).within_initial (init t)) h run
  exact raceFreeHistoryB_sound t (emptySegs_run t run) hrf

/-! ### Over-approximation of `DirectHB` for proving `¬ HB` and `DataRace` -/

def roundOver (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  match h[i]? >>= Occurrence.event?, h[j]? >>= Occurrence.event? with
  | some (a, .bump ⟨c, .add, 1, m⟩), some (b, .wait c' .ge _ m') =>
    c == c' && isBarrierB c && (t.rosters.lookup c).isSome && modePairsB t.reach p a b m m'
  | _, _ => Bool.false

theorem roundOver_complete (t : Cut) {h : History} {p : Addr} {i j : Nat}
    (hr : RoundEdge (launch t) h p i j) : roundOver t h p i j = Bool.true := by
  obtain ⟨c, a, b, m, m', members, k, hbar, hros, _, _, _, _, _, _, hi, hj, _, _, hpairs⟩ := hr
  unfold roundOver
  rw [hi, hj]
  have hbarB : isBarrierB c = Bool.true := by cases c <;> simp_all [isBarrierB]
  have hrosB : (t.rosters.lookup c).isSome = Bool.true := by simp [launch] at hros; simp [hros]
  simp [hbarB, hrosB, (modePairsB_iff t.reach p a b m m').mpr hpairs]

def syncOrCountOver (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  match h[i]? >>= Occurrence.event?, h[j]? >>= Occurrence.event? with
  | some ae, some be =>
    (match ae.2.releaseOf?, be.2.acquireOf? with
     | some (c, m), some (c', m') =>
       c == c' && !isBarrierB c && modePairsB t.reach p ae.1 be.1 m m'
     | _, _ => Bool.false) ||
    (match ae.2.bump?, be.2 with
     | some ⟨c, .add, _, m⟩, .wait c' cmp _ m' =>
       c == c' && (cmp == .ge || cmp == .eq || cmp == .gt) && !isBarrierB c &&
       modePairsB t.reach p ae.1 be.1 m m'
     | _, _ => Bool.false)
  | _, _ => Bool.false

def barrierCompOver (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  match h[i]? with
  | some (.delivered a _ s) =>
    (List.range h.length).any fun r =>
      s < r && roundOver t h p r j &&
      match h[r]? >>= Occurrence.event? with
      | some (a', .bump ⟨.rendezvous _, .add, 1, .shmem _⟩) => a' == a
      | _ => Bool.false
  | _ => Bool.false

def quietOver (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  match h[i]?, h[j]? >>= Occurrence.event? with
  | some (.delivered a tr _), some (o, _) =>
    tr.dst.contains p &&
    (match tr.completion with | some c => c.counter == .delivered a | none => Bool.false) &&
    (t.reach == .global || p.space == .global o.rankOf) &&
    (List.range h.length).any fun q =>
      i < q && q < j &&
      match h[q]? >>= Occurrence.event?, h[q]? >>= Occurrence.program? with
      | some (_, .wait (.delivered a') _ _ _), some b => a' == a && b.rankOf == a.rankOf
      | _, _ => Bool.false
  | _, _ => Bool.false

def directHBOver (t : Cut) (h : History) (p : Addr) (i j : Nat) : Bool :=
  if !(i < j) then Bool.false
  else match h[i]?, h[j]? with
  | some x, some y =>
    (match x.program?, y.program? with | some a, some b => a == b | _, _ => Bool.false) ||
    roundOver t h p i j ||
    (match x.event?, y with
     | some (a, .initiate tr), .delivered a' tr' i' => a == a' && tr == tr' && i == i'
     | _, _ => Bool.false) ||
    syncOrCountOver t h p i j ||
    barrierCompOver t h p i j ||
    quietOver t h p i j
  | _, _ => Bool.false

theorem directHBOver_complete (t : Cut) {h : History} {p : Addr} {i j : Nat}
    (hd : DirectHB (launch t) h p i j) : directHBOver t h p i j = Bool.true := by
  obtain ⟨x, y, hi, hj, hlt, body⟩ := hd
  unfold directHBOver
  simp only [hlt, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hi, hj,
    Bool.or_eq_true]
  rcases body with hpo | hround | hinit | hsync | hcnt | hm6 | hquiet
  · left; left; left; left; left
    obtain ⟨a, hpx, hpy⟩ := hpo
    simp [hpx, hpy]
  · left; left; left; left; right
    exact roundOver_complete t hround
  · left; left; left; right
    obtain ⟨a, tr, hex, rfl⟩ := hinit
    simp [hex]
  · left; left; right
    obtain ⟨ae, be, c, m, hex, hey, hrel, ⟨_, _, hnbar⟩, ⟨c', mr, ma, hrel', hacq, hpairs⟩⟩ := hsync
    rw [hrel] at hrel'; cases hrel'
    unfold syncOrCountOver
    rw [hi, hj]
    dsimp only [Bind.bind, Option.bind]
    simp only [hex, hey, hrel, hacq, beq_self_eq_true, Bool.or_eq_true]
    left
    have hnbarB : isBarrierB c = Bool.false := by
      by_cases e : isBarrierB c = Bool.true
      · exact absurd ((isBarrierB_iff c).mp e) hnbar
      · exact Bool.eq_false_iff.mpr e
    simp [hnbarB, (modePairsB_iff t.reach p ae.1 be.1 m ma).mpr hpairs]
  · left; left; right
    obtain ⟨a, ev, b, c, amt, m, cmp, n, m', _, hxi, hbm, hyj, hcmp, hnbar, _, hpairs⟩ := hcnt
    unfold syncOrCountOver
    rw [hxi, hyj]
    simp only [Bool.or_eq_true]
    right
    rw [hbm]
    have hnbarB : isBarrierB c = Bool.false := by
      by_cases e : isBarrierB c = Bool.true
      · exact absurd ((isBarrierB_iff c).mp e) hnbar
      · exact Bool.eq_false_iff.mpr e
    have hcmpB : (cmp == .ge || cmp == .eq || cmp == .gt) = Bool.true := by
      rcases hcmp with rfl | rfl | rfl <;> rfl
    simp [hnbarB, hcmpB, (modePairsB_iff t.reach p a b m m').mpr hpairs]
  · left; right
    obtain ⟨a, tr, s, r, n, o, hat, hslt, harr, hround⟩ := hm6
    unfold barrierCompOver
    rw [hat]
    simp only [List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq]
    obtain ⟨xr, hxr, _⟩ := Option.bind_eq_some_iff.mp harr
    refine ⟨r, (List.getElem?_eq_some_iff.mp hxr).1, ⟨hslt, roundOver_complete t hround⟩, ?_⟩
    rw [harr]; simp
  · right
    obtain ⟨a, tr, s, q, r, b, o, e, hat, hp, ⟨cb, hcb, hcbEq⟩, hcnt, hqr, hqprog, _, hbrank, hje,
      hreach, hpub⟩ := hquiet
    unfold quietOver
    rw [hat, hje]
    simp only [Bool.and_eq_true, List.contains_iff_mem, List.any_eq_true, List.mem_range,
      Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq]
    have hltqj : q < j := by
      have hrj : r < j := by
        rcases hpub with ⟨_, _, _, _, _, _, _, _, _, lt, _⟩ | ⟨_, _, _, _, _, ⟨lt, _⟩, _⟩ <;> exact lt
      omega
    obtain ⟨_, _, _, _, _, _, _, _, _, hltiq, hsrc, hbm, hwait, _⟩ := hcnt
    rw [hat] at hsrc; simp [Occurrence.event?] at hsrc; obtain ⟨rfl, rfl⟩ := hsrc
    simp only [Event.bump?] at hbm; rw [Option.mem_def] at hcb; rw [hcb] at hbm; cases hbm
    simp only at hcbEq; rw [hcbEq] at hwait
    obtain ⟨yq, hyq, _⟩ := Option.bind_eq_some_iff.mp hwait
    refine ⟨⟨⟨hp, ?_⟩, hreach⟩, q, (List.getElem?_eq_some_iff.mp hyq).1, ⟨hltiq, hltqj⟩, ?_⟩
    · rw [hcb]; simp [hcbEq]
    · rw [hwait, hqprog]; simp [hbrank]

def reachOver (t : Cut) (h : History) (p : Addr) : Nat → List Nat → List Nat
  | 0, acc => acc
  | fuel + 1, acc =>
    let next := (List.range h.length).filter fun v =>
      !(acc.contains v) && acc.any fun u => u < v && directHBOver t h p u v
    if next.isEmpty then acc else reachOver t h p fuel (acc ++ next)

def isClosedOver (t : Cut) (h : History) (p : Addr) (S : List Nat) : Bool :=
  S.all fun u => (List.range h.length).all fun v =>
    !(u < v && directHBOver t h p u v) || S.contains v

theorem not_hb_of_cut {l : Launch PC} {h : History} {p : Addr} {S : Nat → Prop} {i j : Nat}
    (hi : S i) (hj : ¬ S j) (closed : ∀ u v, S u → DirectHB l h p u v → S v) :
    ¬ HB l h p i j := by
  intro hb
  have hSj : S j := by
    clear hj
    unfold HB at hb
    induction hb with
    | single e => exact closed _ _ hi e
    | tail _ e ih => exact closed _ _ ih e
  exact hj hSj

theorem not_hb_of_closedOver (t : Cut) (h : History) (p : Addr) (S : List Nat) (i j : Nat)
    (hi : S.contains i = Bool.true) (hj : S.contains j = Bool.false)
    (hcl : isClosedOver t h p S = Bool.true) : ¬ HB (launch t) h p i j := by
  apply not_hb_of_cut (S := fun u => S.contains u = Bool.true) hi (by dsimp only; rw [hj]; decide)
  intro u v hu edge
  have hvlt : v < h.length := by
    obtain ⟨_, _, _, hy, _, _⟩ := edge
    exact (List.getElem?_eq_some_iff.mp hy).1
  have hlt : u < v := edge.choose_spec.choose_spec.2.2.1
  have hov := directHBOver_complete t edge
  simp only [isClosedOver, List.all_eq_true, List.mem_range, Bool.or_eq_true,
    Bool.not_eq_true'] at hcl
  have h1 := hcl u (List.contains_iff_mem.mp hu) v hvlt
  simp [hlt, hov] at h1
  exact List.contains_iff_mem.mpr h1

def hasRaceB (t : Cut) (h : History) : Bool :=
  (List.range h.length).any fun i =>
    (List.range h.length).any fun j =>
      i < j &&
      match h[i]?, h[j]? with
      | some x, some y =>
        (occAccesses x).any fun (k, p, m) =>
          (occAccesses y).any fun (k', p', m') =>
            p == p' && (k.writes || k'.writes) && !atomicForB x.owner y.owner m m' &&
            let S := reachOver t h p h.length [i]
            S.contains i && !S.contains j && isClosedOver t h p S
      | _, _ => Bool.false

theorem hasRaceB_sound (t : Cut) {h : History} (hr : hasRaceB t h = Bool.true) :
    DataRace (launch t) h := by
  simp only [hasRaceB, List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at hr
  obtain ⟨i, _, j, _, hlt, hxy⟩ := hr
  cases hi : h[i]? with
  | none => simp [hi] at hxy
  | some x =>
    cases hj : h[j]? with
    | none => simp [hi, hj] at hxy
    | some y =>
      simp only [hi, hj, List.any_eq_true, Bool.and_eq_true, beq_iff_eq, Bool.or_eq_true,
        Bool.not_eq_true'] at hxy
      obtain ⟨⟨k, p, m⟩, hmx, ⟨k', p', m'⟩, hmy, hrest⟩ := hxy
      obtain ⟨⟨⟨rfl, hw⟩, hna⟩, ⟨hSi, hSj⟩, hcl⟩ := hrest
      refine ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, occAccesses_sound hmx,
        occAccesses_sound hmy, hw, ?_, not_hb_of_closedOver t h p _ i j hSi hSj hcl⟩
      intro ha
      exact Bool.false_ne_true (hna.symm.trans ((atomicForB_iff _ _ _ _).mpr ha))

theorem not_drf_of_findRun (t : Cut) (fuel : Nat)
    (h : (findRun (explorer t) (fun f => hasRaceB t f.history) fuel
      ((launch t).initial (init t))).isSome = Bool.true) :
    (∃ sched final, Run (launch t) ((launch t).initial (init t)) sched final ∧
      DataRace (launch t) final.history) ∧ ¬ DRF (launch t) (init t) := by
  obtain ⟨sched, final, run, hr⟩ := exists_run_of_findRun (explorer t) h
  have dr := hasRaceB_sound t hr
  exact ⟨⟨sched, final, run, dr⟩, fun drf => drf sched final run dr⟩

theorem not_drf_of_sched (t : Cut) (cs : Schedule)
    (h : ((execSched (explorer t) cs ((launch t).initial (init t))).map (fun f => hasRaceB t f.history)) = some Bool.true) :
    (∃ sched final, Run (launch t) ((launch t).initial (init t)) sched final ∧
      DataRace (launch t) final.history) ∧ ¬ DRF (launch t) (init t) := by
  cases he : execSched (explorer t) cs ((launch t).initial (init t)) with
  | none => simp [he] at h
  | some final =>
    simp only [he, Option.map_some, Option.some.injEq] at h
    have run := execSched_sound (explorer t) he
    have dr := hasRaceB_sound t h
    exact ⟨⟨cs, final, run, dr⟩, fun drf => drf cs final run dr⟩

theorem completes_of_sched (t : Cut) (cs : Schedule) (hdrf : DRF (launch t) (init t))
    (h : ((execSched (explorer t) cs ((launch t).initial (init t))).map (fun f => (explorer t).done f)) = some Bool.true) :
    Completes (launch t) (init t) := by
  cases he : execSched (explorer t) cs ((launch t).initial (init t)) with
  | none => simp [he] at h
  | some final =>
    simp only [he, Option.map_some, Option.some.injEq] at h
    have run := execSched_sound (explorer t) he
    have hw : (explorer t).Within final := by
      have go : ∀ {s u : Config PC} {cs' : Schedule},
          Run (launch t) s cs' u → (explorer t).Within s → (explorer t).Within u := by
        intro s u cs' r
        induction r with
        | nil _ => exact id
        | cons mv _ ih => intro ws; exact ih ((explorer t).within_step ws mv)
      exact go run ((explorer t).within_initial (init t))
    exact ⟨cs, final, run, ((explorer t).done_iff hw).mp h, hdrf cs final run⟩

theorem reachable_final_of_sched (t : Cut) (cs : Schedule) (pred : Config PC → Bool)
    (h : ((execSched (explorer t) cs ((launch t).initial (init t))).map (fun f => (explorer t).done f && pred f)) = some Bool.true) :
    ∃ sched final, Run (launch t) ((launch t).initial (init t)) sched final ∧
      Complete final ∧ pred final = Bool.true := by
  cases he : execSched (explorer t) cs ((launch t).initial (init t)) with
  | none => simp [he] at h
  | some final =>
    simp only [he, Option.map_some, Option.some.injEq, Bool.and_eq_true] at h
    have run := execSched_sound (explorer t) he
    have hw : (explorer t).Within final := by
      have go : ∀ {s u : Config PC} {cs' : Schedule},
          Run (launch t) s cs' u → (explorer t).Within s → (explorer t).Within u := by
        intro s u cs' r
        induction r with
        | nil _ => exact id
        | cons mv _ ih => intro ws; exact ih ((explorer t).within_step ws mv)
      exact go run ((explorer t).within_initial (init t))
    exact ⟨cs, final, run, ((explorer t).done_iff hw).mp h.1, h.2⟩

/-! ### Helpers for final-state observation & completion proofs -/

theorem final_of_reduced (t : Cut) (obs : List (String × Addr)) (fuel : Nat)
    (expected : Observation)
    (hrep : (explore (explorer t) (init t) obs fuel Bool.true).truncated = Bool.false ∧
            (explore (explorer t) (init t) obs fuel Bool.true).finals = [expected])
    {cs : Schedule} {f : Config PC}
    (run : Run (launch t) ((launch t).initial (init t)) cs f) (fin : Complete f) :
    observe obs f = expected := by
  have h := explore_reduce_complete (cut_reduction t) (explorer t) hrep.1 run fin
  rw [hrep.2] at h
  simpa using h

theorem completes_of_findRun (t : Cut) (fuel : Nat) (hdrf : DRF (launch t) (init t))
    (h : (findRun (explorer t) (fun f => (explorer t).done f) fuel
      ((launch t).initial (init t))).isSome = Bool.true) :
    Completes (launch t) (init t) := by
  obtain ⟨sched, final, run, hdone⟩ := exists_run_of_findRun (explorer t) h
  have hw : (explorer t).Within final := by
    have go : ∀ {s u : Config PC} {cs : Schedule},
        Run (launch t) s cs u → (explorer t).Within s → (explorer t).Within u := by
      intro s u cs r
      induction r with
      | nil _ => exact id
      | cons mv _ ih => intro ws; exact ih ((explorer t).within_step ws mv)
    exact go run ((explorer t).within_initial (init t))
  exact ⟨sched, final, run, ((explorer t).done_iff hw).mp hdone, hdrf sched final run⟩

theorem reachable_final_of_findRun (t : Cut) (fuel : Nat) (pred : Config PC → Bool)
    (h : (findRun (explorer t) (fun f => (explorer t).done f && pred f) fuel
      ((launch t).initial (init t))).isSome = Bool.true) :
    ∃ sched final, Run (launch t) ((launch t).initial (init t)) sched final ∧
      Complete final ∧ pred final = Bool.true := by
  obtain ⟨sched, final, run, hp⟩ := exists_run_of_findRun (explorer t) h
  simp only [Bool.and_eq_true] at hp
  have hw : (explorer t).Within final := by
    have go : ∀ {s u : Config PC} {cs : Schedule},
        Run (launch t) s cs u → (explorer t).Within s → (explorer t).Within u := by
      intro s u cs r
      induction r with
      | nil _ => exact id
      | cons mv _ ih => intro ws; exact ih ((explorer t).within_step ws mv)
    exact go run ((explorer t).within_initial (init t))
  exact ⟨sched, final, run, ((explorer t).done_iff hw).mp hp.1, hp.2⟩

/-! ## 4. Structural Script Invariant for Barrier & Pipeline DRF (`TL-04`, `TL-10`, `TS-04`) -/

/-- Events issued by agent `a` in `h`, paired with their history indices. -/
def issuedByIdx (a : Agent) (h : History) : List (Nat × Event) :=
  (h.zipIdx).filterMap fun (occ, idx) =>
    match occ with
    | .issued p e => if p == a then some (idx, e.event) else none
    | _ => none

theorem issuedByIdx_append (a : Agent) (h1 h2 : History) :
    issuedByIdx a (h1 ++ h2) =
      issuedByIdx a h1 ++
      (h2.zipIdx h1.length).filterMap fun (occ, idx) =>
        match occ with
        | .issued p e => if p == a then some (idx, e.event) else none
        | _ => none := by
  simp [issuedByIdx, List.zipIdx_append, List.filterMap_append]

theorem issuedByIdx_append_seg (a b : Agent) (r w : Set Addr) (h : History) :
    issuedByIdx a (h ++ [.segment b r w]) = issuedByIdx a h := by
  simp [issuedByIdx_append]

theorem issuedByIdx_append_issued (a p : Agent) (e : Emission) (h : History) :
    issuedByIdx a (h ++ [.issued p e]) =
      if p = a then issuedByIdx a h ++ [(h.length, e.event)] else issuedByIdx a h := by
  by_cases hp : p = a
  · subst hp; simp [issuedByIdx_append]
  · simp [issuedByIdx_append, hp]

theorem issuedByIdx_mem_at {a : Agent} {h : History} {idx : Nat} {ev : Event}
    (hm : (idx, ev) ∈ issuedByIdx a h) :
    ∃ e : Emission, h[idx]? = some (.issued a e) ∧ e.event = ev := by
  simp only [issuedByIdx, List.mem_filterMap, List.mem_zipIdx_iff_getElem?] at hm
  obtain ⟨⟨occ, k⟩, hget, hfilt⟩ := hm
  cases occ with
  | segment _ _ _ | delivered _ _ _ => simp at hfilt
  | issued p e =>
    by_cases hp : p = a
    · subst hp
      simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hfilt
      obtain ⟨rfl, rfl⟩ := hfilt
      exact ⟨e, by simpa using hget, rfl⟩
    · have hne : (p == a) = Bool.false := beq_false_of_ne hp
      simp [hne] at hfilt

theorem issuedByIdx_at_mem {a : Agent} {h : History} {i : Nat} {e : Emission}
    (hi : h[i]? = some (.issued a e)) : (i, e.event) ∈ issuedByIdx a h := by
  simp only [issuedByIdx, List.mem_filterMap]
  refine ⟨(.issued a e, i), ?_, by simp⟩
  rw [List.mem_zipIdx_iff_getElem?]
  simpa using hi

private theorem zipIdx_snd_lt {α : Type} (l : List α) (s : Nat) {p q : Nat} {x y : α × Nat}
    (hpq : p < q) (hx : (l.zipIdx s)[p]? = some x) (hy : (l.zipIdx s)[q]? = some y) : x.2 < y.2 := by
  induction l generalizing s p q with
  | nil => simp at hx
  | cons hd tl ih =>
    cases p with
    | zero =>
      cases q with
      | zero => omega
      | succ q =>
        simp only [List.zipIdx_cons, List.getElem?_cons_zero, Option.some.injEq] at hx
        simp only [List.zipIdx_cons, List.getElem?_cons_succ] at hy
        subst hx
        have hmem := List.mem_of_getElem? hy
        have hge : ∀ (l' : List α) (k : Nat) (z : α × Nat), z ∈ l'.zipIdx k → k ≤ z.2 := by
          intro l'; induction l' with
          | nil => intro _ _ hm; cases hm
          | cons _ ts ih' =>
            intro k z hm
            simp only [List.zipIdx_cons, List.mem_cons] at hm
            rcases hm with rfl | hm
            · exact Nat.le_refl _
            · exact Nat.le_trans (Nat.le_succ _) (ih' (k + 1) z hm)
        have := hge tl (s + 1) y hmem
        omega
    | succ p =>
      cases q with
      | zero => omega
      | succ q =>
        simp only [List.zipIdx_cons, List.getElem?_cons_succ] at hx hy
        exact ih (s + 1) (by omega) hx hy

theorem issuedByIdx_sorted {a : Agent} {h : History} {i j : Nat} {e1 e2 : Event}
    {k1 k2 : Nat} (hlt : k1 < k2)
    (h1 : (issuedByIdx a h)[k1]? = some (i, e1))
    (h2 : (issuedByIdx a h)[k2]? = some (j, e2)) : i < j := by
  have go : ∀ (l : List (Occurrence × Nat)),
      (∀ (p q : Nat) (x y : Occurrence × Nat), p < q → l[p]? = some x → l[q]? = some y → x.2 < y.2) →
      ∀ (k1 k2 : Nat) (i j : Nat) (e1 e2 : Event), k1 < k2 →
        (l.filterMap fun (occ, idx) =>
          match occ with | .issued p e => if p == a then some (idx, e.event) else none | _ => none)[k1]? = some (i, e1) →
        (l.filterMap fun (occ, idx) =>
          match occ with | .issued p e => if p == a then some (idx, e.event) else none | _ => none)[k2]? = some (j, e2) →
        i < j := by
    intro l
    induction l with
    | nil => intro _ _ _ _ _ _ _ _ h1; simp at h1
    | cons hd tl ih =>
      intro hord k1 k2 i j e1 e2 hlt h1 h2
      have htl : ∀ (p q : Nat) (x y : Occurrence × Nat), p < q → tl[p]? = some x → tl[q]? = some y → x.2 < y.2 :=
        fun p q x y hpq hx hy => hord (p + 1) (q + 1) x y (by omega) hx hy
      rcases hd with ⟨occ, idx0⟩
      cases occ with
      | segment _ _ _ | delivered _ _ _ =>
        simp only [List.filterMap_cons] at h1 h2
        exact ih htl k1 k2 i j e1 e2 hlt h1 h2
      | issued p e =>
        by_cases hp : p = a
        · subst hp
          simp only [List.filterMap_cons, beq_self_eq_true, ↓reduceIte] at h1 h2
          cases k1 with
          | zero =>
            cases k2 with
            | zero => omega
            | succ k2 =>
              simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at h1
              obtain ⟨rfl, rfl⟩ := h1
              simp only [List.getElem?_cons_succ] at h2
              have hmem := List.mem_of_getElem? h2
              simp only [List.mem_filterMap] at hmem
              obtain ⟨⟨occ', idx'⟩, htlmem, hfilt'⟩ := hmem
              obtain ⟨q, hq⟩ := List.mem_iff_getElem?.mp htlmem
              cases occ' with
              | segment _ _ _ | delivered _ _ _ => simp at hfilt'
              | issued p' e' =>
                by_cases hp' : p' = p
                · subst hp'
                  simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hfilt'
                  obtain ⟨rfl, _⟩ := hfilt'
                  exact hord 0 (q + 1) _ _ (by omega) rfl hq
                · have hne' : (p' == p) = Bool.false := beq_false_of_ne hp'
                  simp [hne'] at hfilt'
          | succ k1 =>
            cases k2 with
            | zero => omega
            | succ k2 =>
              simp only [List.getElem?_cons_succ] at h1 h2
              exact ih htl k1 k2 i j e1 e2 (by omega) h1 h2
        · have hne : (p == a) = Bool.false := beq_false_of_ne hp
          simp only [List.filterMap_cons, hne, Bool.false_eq_true, ↓reduceIte] at h1 h2
          exact ih htl k1 k2 i j e1 e2 hlt h1 h2
  exact go h.zipIdx (fun p q x y hpq hx hy => zipIdx_snd_lt h 0 hpq hx hy) k1 k2 i j e1 e2 hlt h1 h2

/-- Count of `.add 1` bumps on counter `c` in `h`. -/
def addCount (c : Counter) (h : History) : Nat :=
  (h.filterMap Occurrence.event?).countP fun ae =>
    match ae.2.bump? with
    | some b => b.counter == c && b.op == .add && b.amount == 1
    | none => Bool.false

theorem addCount_append_seg (c : Counter) (a : Agent) (r w : Set Addr) (h : History) :
    addCount c (h ++ [.segment a r w]) = addCount c h := by
  simp [addCount, Occurrence.event?]

theorem addCount_append_issued (c : Counter) (a : Agent) (e : Emission) (h : History) :
    addCount c (h ++ [.issued a e]) = addCount c h +
      (match e.event.bump? with
       | some b => if b.counter == c && b.op == .add && b.amount == 1 then 1 else 0
       | none => 0) := by
  simp only [addCount, List.filterMap_append, List.filterMap_cons, Occurrence.event?,
    List.filterMap_nil, List.countP_append, List.countP_singleton]
  cases e.event.bump? with
  | none => simp
  | some b => by_cases hcond : (b.counter == c && b.op == .add && b.amount == 1) = Bool.true <;> simp [hcond]

/-- A transfer-free cut specification: each agent executes a fixed sequence of events,
and tracked monotone add-1 counters (`tracked`) start at 0 and are only written by `add 1`. -/
structure FixedEvents (t : Cut) where
  events : Agent → List Event
  tracked : List Counter
  trackedInitZero : ∀ p, Counter.word p ∈ tracked → (init t).cell p = .of .nat 0
  trackedOnlyAdd1 : ∀ a ev, ev ∈ events a → ∀ c ∈ tracked,
    (∀ b, ev.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1) ∧
    (∀ p k m, c = .word p → (k, p, m) ∈ ev.accesses → k.writes = Bool.true →
      ∃ m', ev = .bump ⟨.word p, .add, 1, m'⟩)
  matchScript : ∀ a pc σ,
    match (launch t).program a |>.next pc σ with
    | .finish => pc.1 ≥ (events a).length
    | .emitGroup h tl k =>
      tl = [] ∧ h.actor = a ∧
      (events a)[pc.1]? = some h.event ∧
      (∀ vs, (k vs).1 = pc.1 + 1) ∧
      (∀ tr, h.event ≠ .initiate tr)

/-- Operational invariant for any `FixedEvents` cut. -/
structure FixedInv (t : Cut) (fe : FixedEvents t) (s : Config PC) : Prop where
  noPending : s.pending = []
  emptySegs : EmptySegs s.history
  noDelivered : ∀ x ∈ s.history, ∀ a tr k, x ≠ .delivered a tr k
  actorsMatch : ∀ x ∈ s.history, ∀ a e, x = .issued a e → e.actor = a
  trackedVal : ∀ c ∈ fe.tracked,
    match c with
    | .word p => s.mem.cell p = .of .nat (addCount c s.history)
    | _ => Counter.value 0 s.trace c = addCount c s.history
  waitBounds : ∀ j a c cmp n m, c ∈ fe.tracked →
    (s.history[j]? >>= Occurrence.event?) = some (a, .wait c cmp n m) →
    cmp.holds (addCount c (s.history.take j)) n
  pcs : ∀ a,
    (s.pc a = none → (issuedByIdx a s.history).map Prod.snd = fe.events a ∨
      (launch t).start a = none ∧ issuedByIdx a s.history = []) ∧
    (∀ pc, s.pc a = some (.ready pc) →
      (issuedByIdx a s.history).map Prod.snd = (fe.events a).take pc.1 ∧ pc.1 ≤ (fe.events a).length) ∧
    (∀ h tl k, s.pc a = some (.waiting h tl k) →
      ∃ n, n < (fe.events a).length ∧ tl = [] ∧ h.actor = a ∧
        (fe.events a)[n]? = some h.event ∧ (∀ vs, (k vs).1 = n + 1) ∧
        (∀ tr, h.event ≠ .initiate tr) ∧
        (issuedByIdx a s.history).map Prod.snd = (fe.events a).take n)

theorem fixedInv_initial (t : Cut) (fe : FixedEvents t) :
    FixedInv t fe ((launch t).initial (init t)) where
  noPending := rfl
  emptySegs := by intro x hx; simp [Launch.initial] at hx
  noDelivered := by intro x hx; simp [Launch.initial] at hx
  actorsMatch := by intro x hx; simp [Launch.initial] at hx
  trackedVal c hc := by
    cases c with
    | word p => exact fe.trackedInitZero p hc
    | phase _ _ | rendezvous _ | delivered _ => rfl
  waitBounds j _ _ _ _ _ _ hj := by simp [Launch.initial] at hj
  pcs a := by
    cases hs : (launch t).start a with
    | none => simp [Launch.initial, hs, issuedByIdx]
    | some pc =>
      have hpc : pc.1 = 0 := by
        simp only [launch] at hs
        split at hs <;> simp at hs
        subst hs; rfl
      simp [Launch.initial, hs, hpc, issuedByIdx]

private theorem counter_value_append_one (initC : Counter → Nat) (tr : Trace) (ae : Agent × Event)
    (c : Counter) :
    Counter.value initC (tr ++ [ae]) c =
      match ae.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value initC tr c) b.amount
                  else Counter.value initC tr c
      | none => Counter.value initC tr c := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

theorem fixedInv_step (t : Cut) (fe : FixedEvents t) {s u : Config PC} {c : Choice}
    (inv : FixedInv t fe s) (mv : step (launch t) s c u) : FixedInv t fe u := by
  cases mv with
  | @segment a pc seg mem atPC hseg _ _ hrun =>
    have hmem : mem = s.mem := by
      subst hseg; simp [launch] at hrun; exact hrun.symm
    subst hmem
    refine ⟨inv.noPending, emptySegs_step t inv.emptySegs (.segment atPC hseg ‹_› ‹_› hrun), ?_, ?_, ?_, ?_, fun b => ?_⟩
    · intro x hx a' tr k hxeq
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.noDelivered x hx a' tr k hxeq
      · cases hxeq
    · intro x hx a' e hxeq
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.actorsMatch x hx a' e hxeq
      · cases hxeq
    · intro ctr hctr
      have hv := inv.trackedVal ctr hctr
      cases ctr with
      | word p => simpa [addCount_append_seg] using hv
      | phase _ _ | rendezvous _ | delivered _ =>
        simpa [Machine.trace, List.filterMap_append, Occurrence.event?, addCount_append_seg] using hv
    · intro j a' ctr cmp n m hctr hj
      by_cases hlt : j < s.history.length
      · rw [List.getElem?_append_left hlt] at hj
        rw [List.take_append_of_le_length (Nat.le_of_lt hlt)]
        exact inv.waitBounds j a' ctr cmp n m hctr hj
      · have hge : s.history.length ≤ j := Nat.le_of_not_lt hlt
        rw [List.getElem?_append_right hge] at hj
        cases hdiff : j - s.history.length with
        | zero => simp [hdiff, Occurrence.event?] at hj
        | succ k => simp [hdiff] at hj
    · have hpre := (inv.pcs a).2.1 pc atPC
      have hmatch := fe.matchScript a pc s.mem
      by_cases hb : b = a
      · subst hb
        simp only [Function.update_self, issuedByIdx_append_seg]
        cases hnx : ((launch t).program b).next pc s.mem with
        | finish =>
          rw [hnx] at hmatch
          have heq : pc.1 = (fe.events b).length := Nat.le_antisymm hpre.2 hmatch
          simp only [Next.cursor]
          refine ⟨fun _ => .inl (by simpa [heq] using hpre.1), by simp, by simp⟩
        | emitGroup h tl k =>
          rw [hnx] at hmatch
          obtain ⟨rfl, hact, hget, hk, hnoinit⟩ := hmatch
          have hlt : pc.1 < (fe.events b).length := (List.getElem?_eq_some_iff.mp hget).1
          simp only [Next.cursor]
          refine ⟨by simp, by simp, fun h' tl' k' heq => ?_⟩
          simp only [Option.some.injEq, Cursor.waiting.injEq] at heq
          obtain ⟨rfl, rfl, rfl⟩ := heq
          exact ⟨pc.1, hlt, rfl, hact, hget, hk, hnoinit, hpre.1⟩
      · simp only [Function.update_of_ne hb, issuedByIdx_append_seg]
        exact inv.pcs b
  | @fire a h tl k final vs atPC owned fg =>
    obtain ⟨n, hlt, rfl, hact, hget, hk, hnoinit, hpre⟩ := (inv.pcs a).2.2 h tl k atPC
    have hevMem : h.event ∈ fe.events a := List.mem_of_getElem? hget
    cases fg with
    | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
      cases rest
      have hpend : pending = [] := by
        cases fire with
        | initiate => exact absurd rfl (hnoinit _)
        | _ => exact inv.noPending
      refine ⟨hpend, emptySegs_step t inv.emptySegs (.fire atPC owned (.cons ‹_› ‹_› ‹_› fire (.nil _))), ?_, ?_, ?_, ?_, fun b => ?_⟩
      · intro x hx a' tr k' hxeq
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.noDelivered x hx a' tr k' hxeq
        · cases hxeq
      · intro x hx a' e hxeq
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.actorsMatch x hx a' e hxeq
        · cases hxeq; exact hact
      · intro ctr hctr
        have hv := inv.trackedVal ctr hctr
        have htrOnly := fe.trackedOnlyAdd1 a h.event hevMem ctr hctr
        rw [addCount_append_issued]
        cases ctr with
        | word p =>
          cases fire with
          | load => simpa [Event.bump?] using hv
          | fence => simpa [Event.bump?] using hv
          | wait => simpa [Event.bump?] using hv
          | initiate => exact absurd rfl (hnoinit _)
          | store a' q m v =>
            by_cases hpq : q = p
            · subst hpq
              have := htrOnly.2 q .store m rfl (by simp [Event.accesses]) rfl
              obtain ⟨_, bad⟩ := this; cases bad
            · simpa [launch, writes, DistState.cell_putCell_ne _ (Ne.symm hpq), Event.bump?] using hv
          | update a' q m f =>
            by_cases hpq : q = p
            · subst hpq
              have := htrOnly.2 q .update m rfl (by simp [Event.accesses]) rfl
              obtain ⟨_, bad⟩ := this; cases bad
            · simpa [launch, writes, DistState.cell_putCell_ne _ (Ne.symm hpq), Event.bump?] using hv
          | bump a' b old hread =>
            by_cases hbc : b.counter = .word p
            · obtain ⟨hop, hamt⟩ := htrOnly.1 b rfl hbc
              have hcnt : s.toMachine.count? (launch t).initialCount b.counter = some old := hread hop
              rw [hbc] at hcnt
              simp only [Machine.count?, hv, MemCell.readAs_of_same, Option.some.injEq] at hcnt
              subst hcnt
              cases b with
              | mk bc bop bamt bm =>
                simp only at hbc hop hamt; subst hbc; subst hop; subst hamt
                simp [Event.bump?, bumpMem, SignalOp.apply, launch, writes, DistState.cell_putCell]
            · have hdiff : ∀ q, b.counter = .word q → q ≠ p := fun q hq heq => hbc (hq.trans (by rw [heq]))
              have hneB : (b.counter == .word p) = Bool.false := beq_false_of_ne hbc
              simp only [Event.bump?, hneB, Bool.false_and]
              cases hc' : b.counter with
              | word q =>
                simpa [bumpMem, hc', launch, writes, DistState.cell_putCell_ne _ (Ne.symm (hdiff q hc'))] using hv
              | phase _ _ | rendezvous _ | delivered _ => simpa [bumpMem, hc'] using hv
          | discardAdd a' q amt m old hread =>
            by_cases hpq : q = p
            · subst hpq
              obtain ⟨_, hamt⟩ := htrOnly.1 ⟨.word q, .add, amt, m⟩ rfl rfl
              subst hamt
              simp only [Machine.count?, hv, MemCell.readAs_of_same, Option.some.injEq] at hread
              subst hread
              simp [Event.bump?, launch, writes, DistState.cell_putCell]
            · have hneB : (Counter.word q == .word p) = Bool.false := beq_false_of_ne (by simp [hpq])
              simpa [launch, writes, DistState.cell_putCell_ne _ (Ne.symm hpq), Event.bump?, hneB] using hv
        | phase _ _ | rendezvous _ | delivered _ =>
          have htr : Machine.trace ⟨mem, s.history ++ [.issued a h], pending⟩ = s.trace ++ [(h.actor, h.event)] := by
            simp [Machine.trace, Occurrence.event?]
          have stepNonWord : ∀ (c0 : Counter),
              (∀ b, h.event.bump? = some b → b.counter = c0 → b.op = .add ∧ b.amount = 1) →
              Counter.value 0 s.trace c0 = addCount c0 s.history →
              Counter.value 0 (s.trace ++ [(h.actor, h.event)]) c0 =
                addCount c0 s.history +
                  match h.event.bump? with
                  | some b => if b.counter == c0 && b.op == .add && b.amount == 1 then 1 else 0
                  | none => 0 := by
            intro c0 honly hv0
            rw [counter_value_append_one, hv0]
            cases hbm : h.event.bump? with
            | none => simp
            | some b =>
              dsimp only
              by_cases hbc : b.counter = c0
              · obtain ⟨hop, hamt⟩ := honly b hbm hbc
                rw [hbc, hop, hamt]
                simp [SignalOp.apply]
              · simp [hbc]
          rw [htr]
          exact stepNonWord _ htrOnly.1 hv
      · intro j a' ctr cmp m_n m hctr hj
        by_cases hlt' : j < s.history.length
        · rw [List.getElem?_append_left hlt'] at hj
          rw [List.take_append_of_le_length (Nat.le_of_lt hlt')]
          exact inv.waitBounds j a' ctr cmp m_n m hctr hj
        · have hge : s.history.length ≤ j := Nat.le_of_not_lt hlt'
          rw [List.getElem?_append_right hge] at hj
          cases hdiff : j - s.history.length with
          | succ _ => simp [hdiff] at hj
          | zero =>
            have hjeq : j = s.history.length := by omega
            subst hjeq
            simp only [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
            simp only [Nat.sub_self, List.getElem?_cons_zero] at hj
            dsimp only [Bind.bind, Option.bind, Occurrence.event?] at hj
            simp only [Option.some.injEq, Prod.mk.injEq] at hj
            obtain ⟨_, heveq⟩ := hj
            cases fire with
            | wait a_w cw cmp_w nw mw old hread henab =>
              simp only [Event.wait.injEq] at heveq
              obtain ⟨rfl, rfl, rfl, rfl⟩ := heveq
              have hv := inv.trackedVal cw hctr
              cases cw with
              | word p =>
                simp only [Machine.count?, hv, MemCell.readAs_of_same, Option.some.injEq] at hread
                subst hread; exact henab
              | phase _ _ | rendezvous _ | delivered _ =>
                have hinit0 : (launch t).initialCount = 0 := by funext c'; cases c' <;> rfl
                simp only [Machine.count?, hinit0, Option.some.injEq] at hread
                rw [hv] at hread
                subst hread; exact henab
            | load | store | update | fence | bump | discardAdd | initiate => cases heveq
      · rw [issuedByIdx_append_issued]
        by_cases hb : b = a
        · subst hb
          simp only [Function.update_self, ↓reduceIte, List.map_append, List.map_singleton]
          have htake : (fe.events b).take (n + 1) = (fe.events b).take n ++ [h.event] :=
            List.take_succ_eq_append_getElem (by omega) |>.trans (by
              have : (fe.events b)[n] = h.event := by
                rw [List.getElem?_eq_getElem hlt] at hget; exact Option.some.inj hget
              rw [this])
          refine ⟨by simp, fun pc heq => ?_, by simp⟩
          simp only [Option.some.injEq, Cursor.ready.injEq] at heq
          subst heq
          rw [hk, htake, hpre]
          exact ⟨rfl, by omega⟩
        · have hne : a ≠ b := Ne.symm hb
          simp only [Function.update_of_ne hb, hne, ↓reduceIte]
          exact inv.pcs b
  | @deliver pre post o b old hout _ _ _ _ _ _ => simp [inv.noPending] at hout

theorem fixedInv_run (t : Cut) (fe : FixedEvents t) {cs : Schedule} {f : Config PC}
    (run : Run (launch t) ((launch t).initial (init t)) cs f) : FixedInv t fe f := by
  have go : ∀ {s u : Config PC} {cs' : Schedule},
      Run (launch t) s cs' u → FixedInv t fe s → FixedInv t fe u := by
    intro s u cs' r
    induction r with
    | nil _ => exact id
    | cons mv _ ih => intro hi; exact ih (fixedInv_step t fe hi mv)
  exact go run (fixedInv_initial t fe)

/-- Every agent's `issuedByIdx` event list is a prefix of `fe.events a`. -/
theorem FixedInv.prefix_events {t : Cut} {fe : FixedEvents t} {f : Config PC}
    (inv : FixedInv t fe f) (a : Agent) :
    ∃ n ≤ (fe.events a).length, (issuedByIdx a f.history).map Prod.snd = (fe.events a).take n := by
  cases hpc : f.pc a with
  | none =>
    rcases (inv.pcs a).1 hpc with hfull | ⟨_, hemp⟩
    · exact ⟨(fe.events a).length, Nat.le_refl _, by simpa using hfull⟩
    · exact ⟨0, Nat.zero_le _, by simp [hemp]⟩
  | some cur =>
    cases cur with
    | ready pc =>
      obtain ⟨h1, h2⟩ := (inv.pcs a).2.1 pc hpc
      exact ⟨pc.1, h2, h1⟩
    | waiting h tl k =>
      obtain ⟨n, hlt, _, _, _, _, _, htake⟩ := (inv.pcs a).2.2 h tl k hpc
      exact ⟨n, Nat.le_of_lt hlt, htake⟩

/-- Every occurrence in `f.history` that accesses a cell is `.issued a e` for some script step `k`. -/
theorem FixedInv.access_step {t : Cut} {fe : FixedEvents t} {f : Config PC}
    (inv : FixedInv t fe f) {i : Nat} {x : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (hi : f.history[i]? = some x) (hacc : x.access p k m) :
    ∃ (a : Agent) (e : Emission) (stepIdx : Nat), x = .issued a e ∧ e.actor = a ∧
      (issuedByIdx a f.history)[stepIdx]? = some (i, e.event) ∧
      (fe.events a)[stepIdx]? = some e.event ∧ (k, p, m) ∈ e.event.accesses := by
  cases x with
  | segment a r w =>
    obtain ⟨hr, hw⟩ := inv.emptySegs _ (List.mem_of_getElem? hi) a r w rfl
    subst hr; subst hw
    cases k <;> cases m <;> simp [Occurrence.access] at hacc
  | delivered a tr s => exact absurd rfl (inv.noDelivered _ (List.mem_of_getElem? hi) a tr s)
  | issued a e =>
    have hact := inv.actorsMatch _ (List.mem_of_getElem? hi) a e rfl
    have hmem := issuedByIdx_at_mem hi
    obtain ⟨stepIdx, hstep⟩ := List.mem_iff_getElem?.mp hmem
    obtain ⟨n, hle, hpref⟩ := inv.prefix_events a
    have hmap : ((issuedByIdx a f.history).map Prod.snd)[stepIdx]? = some e.event := by
      simp [List.getElem?_map, hstep]
    rw [hpref] at hmap
    have hlt : stepIdx < n := by
      have hb := (List.getElem?_eq_some_iff.mp hmap).1
      simp at hb; omega
    rw [List.getElem?_take_of_lt hlt] at hmap
    exact ⟨a, e, stepIdx, rfl, hact, hstep, hmap, hacc⟩

/-- Program-order edge inside `FixedInv`: if agent `a` reached step `k2` at index `j` and `k1 < k2`,
then step `k1` occurred at some index `i < j`, with `HB` from `i` to `j`. -/
theorem FixedInv.earlier_step {t : Cut} {fe : FixedEvents t} {f : Config PC}
    (inv : FixedInv t fe f) {a : Agent} {k1 k2 j : Nat} {e2 : Event}
    (hlt : k1 < k2) (h2 : (issuedByIdx a f.history)[k2]? = some (j, e2)) :
    ∃ i e1, (issuedByIdx a f.history)[k1]? = some (i, e1) ∧
      (fe.events a)[k1]? = some e1 ∧ i < j ∧
      (∀ p, HB (launch t) f.history p i j) := by
  have hk2lt : k2 < (issuedByIdx a f.history).length := (List.getElem?_eq_some_iff.mp h2).1
  have hk1lt : k1 < (issuedByIdx a f.history).length := Nat.lt_trans hlt hk2lt
  obtain ⟨⟨i, e1⟩, h1⟩ : ∃ x, (issuedByIdx a f.history)[k1]? = some x :=
    ⟨(issuedByIdx a f.history)[k1], List.getElem?_eq_getElem hk1lt⟩
  have hij : i < j := issuedByIdx_sorted hlt h1 h2
  obtain ⟨em1, hi, _⟩ := issuedByIdx_mem_at (List.mem_of_getElem? h1)
  obtain ⟨em2, hj, _⟩ := issuedByIdx_mem_at (List.mem_of_getElem? h2)
  obtain ⟨n, _, hpref⟩ := inv.prefix_events a
  have hmap : ((issuedByIdx a f.history).map Prod.snd)[k1]? = some e1 := by
    simp [List.getElem?_map, h1]
  rw [hpref] at hmap
  have hltN : k1 < n := by
    have hb := (List.getElem?_eq_some_iff.mp hmap).1; simp at hb; omega
  rw [List.getElem?_take_of_lt hltN] at hmap
  exact ⟨i, e1, h1, hmap, hij, fun p => .single ⟨.issued a em1, .issued a em2, hi, hj, hij,
    .inl ⟨a, rfl, rfl⟩⟩⟩

/-- Program-order edge between two steps of the same agent in `FixedInv`. -/
theorem FixedInv.po_of_lt {t : Cut} {fe : FixedEvents t} {f : Config PC}
    (_inv : FixedInv t fe f) {a : Agent} {i j : Nat} {e1 e2 : Event}
    (hlt : i < j)
    (h1 : (i, e1) ∈ issuedByIdx a f.history)
    (h2 : (j, e2) ∈ issuedByIdx a f.history) (p : Addr) :
    HB (launch t) f.history p i j := by
  obtain ⟨em1, hi, _⟩ := issuedByIdx_mem_at h1
  obtain ⟨em2, hj, _⟩ := issuedByIdx_mem_at h2
  exact .single ⟨.issued a em1, .issued a em2, hi, hj, hlt, .inl ⟨a, rfl, rfl⟩⟩

/-- Uniqueness of history index per `(agent, stepIdx)` in `issuedByIdx`. -/
theorem issuedByIdx_idx_inj {a : Agent} {h : History} {k1 k2 i : Nat} {e1 e2 : Event}
    (h1 : (issuedByIdx a h)[k1]? = some (i, e1))
    (h2 : (issuedByIdx a h)[k2]? = some (i, e2)) : k1 = k2 := by
  by_contra hne
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · exact Nat.lt_irrefl i (issuedByIdx_sorted hlt h1 h2)
  · exact Nat.lt_irrefl i (issuedByIdx_sorted hgt h2 h1)

/-- `addCount c (h.take j)` bounded by the count of add-1 bumps among active agents' prefixes. -/
theorem addCount_take_eq_countP {h : History} {c : Counter} {j : Nat} :
    addCount c (h.take j) =
      ((h.take j).filterMap Occurrence.event?).countP fun ae =>
        match ae.2.bump? with
        | some b => b.counter == c && b.op == .add && b.amount == 1
        | none => Bool.false := rfl

/-- Extract an add-1 bump on `c` strictly before `j` whenever `addCount c (h.take j) ≥ 1`. -/
theorem exists_bump_before_of_addCount_pos {h : History} {c : Counter} {j : Nat}
    (hpos : 0 < addCount c (h.take j)) :
    ∃ k x a ev b, k < j ∧ h[k]? = some x ∧ x.event? = some (a, ev) ∧
      ev.bump? = some b ∧ b.counter = c ∧ b.op = .add ∧ b.amount = 1 := by
  rw [addCount_take_eq_countP, List.countP_pos_iff] at hpos
  obtain ⟨⟨a, ev⟩, hmem, hpred⟩ := hpos
  simp only [List.mem_filterMap] at hmem
  obtain ⟨x, hxmem, hxev⟩ := hmem
  obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hxmem
  have hlt : k < (h.take j).length := (List.getElem?_eq_some_iff.mp hk).1
  have hkj : k < j := by simp at hlt; omega
  rw [List.getElem?_take_of_lt hkj] at hk
  cases hbm : ev.bump? with
  | none => simp [hbm] at hpred
  | some b =>
    simp only [hbm, Bool.and_eq_true, beq_iff_eq] at hpred
    exact ⟨k, x, a, ev, b, hkj, hk, hxev, hbm, hpred.1.1, hpred.1.2, hpred.2⟩

/-- Extract TWO distinct add-1 bumps on `c` strictly before `j` when `2 ≤ addCount c (h.take j)`. -/
theorem exists_two_bumps_before {h : History} {c : Counter} {j : Nat}
    (h2 : 2 ≤ addCount c (h.take j)) :
    ∃ k1 k2 x1 x2 a1 a2 ev1 ev2 b1 b2, k1 < k2 ∧ k2 < j ∧
      h[k1]? = some x1 ∧ x1.event? = some (a1, ev1) ∧ ev1.bump? = some b1 ∧
      b1.counter = c ∧ b1.op = .add ∧ b1.amount = 1 ∧
      h[k2]? = some x2 ∧ x2.event? = some (a2, ev2) ∧ ev2.bump? = some b2 ∧
      b2.counter = c ∧ b2.op = .add ∧ b2.amount = 1 := by
  let P : Occurrence → Bool := fun x =>
    match x.event? with
    | some (_, ev) => match ev.bump? with
      | some b => b.counter == c && b.op == .add && b.amount == 1
      | none => Bool.false
    | none => Bool.false
  have hcount : ∀ l : History,
      (l.filterMap Occurrence.event?).countP (fun ae =>
        match ae.2.bump? with
        | some b => b.counter == c && b.op == .add && b.amount == 1
        | none => Bool.false) = l.countP P := by
    intro l
    induction l with
    | nil => rfl
    | cons x xs ih =>
      cases hx : x.event? with
      | none => simp [hx, P, ih]
      | some ae =>
        rcases ae with ⟨a, ev⟩
        simp only [List.filterMap_cons, hx, List.countP_cons, P, ih]
  rw [addCount_take_eq_countP, hcount] at h2
  have hlen : 2 ≤ ((h.take j).zipIdx.filter fun xi => P xi.1).length := by
    have : ∀ (l : History) (s : Nat), ((l.zipIdx s).filter fun xi => P xi.1).length = l.countP P := by
      intro l; induction l with
      | nil => intro _; rfl
      | cons x xs ih =>
        intro s
        simp only [List.zipIdx_cons, List.filter_cons, List.countP_cons]
        cases hp : P x <;> simp [ih]
    rw [this (h.take j) 0]; exact h2
  let ys := (h.take j).zipIdx.filter fun xi => P xi.1
  have h0lt : 0 < ys.length := by change 0 < ((h.take j).zipIdx.filter fun xi => P xi.1).length; omega
  have h1lt : 1 < ys.length := by change 1 < ((h.take j).zipIdx.filter fun xi => P xi.1).length; omega
  obtain ⟨⟨x1, k1⟩, hy0⟩ : ∃ v, ys[0]? = some v := ⟨ys[0], List.getElem?_eq_getElem h0lt⟩
  obtain ⟨⟨x2, k2⟩, hy1⟩ : ∃ v, ys[1]? = some v := ⟨ys[1], List.getElem?_eq_getElem h1lt⟩
  have hk1lt2 : k1 < k2 := by
    have go : ∀ (l : List (Occurrence × Nat)),
        (∀ (p q : Nat) (x y : Occurrence × Nat), p < q → l[p]? = some x → l[q]? = some y → x.2 < y.2) →
        ∀ (p q : Nat) (x y : Occurrence × Nat), p < q → (l.filter fun xi => P xi.1)[p]? = some x →
          (l.filter fun xi => P xi.1)[q]? = some y → x.2 < y.2 := by
      intro l
      induction l with
      | nil => intro _ _ _ _ _ _ h; simp at h
      | cons hd tl ih =>
        intro hord p q x y hpq hx hy
        have htl : ∀ (p q : Nat) (x y : Occurrence × Nat), p < q → tl[p]? = some x → tl[q]? = some y → x.2 < y.2 :=
          fun p q x y hpq hx hy => hord (p + 1) (q + 1) x y (by omega) hx hy
        simp only [List.filter_cons] at hx hy
        by_cases hp : P hd.1 = Bool.true
        · simp only [hp, ↓reduceIte] at hx hy
          cases p with
          | zero =>
            cases q with
            | zero => omega
            | succ q =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at hx; subst hx
              simp only [List.getElem?_cons_succ] at hy
              have hmem := (List.mem_filter.mp (List.mem_of_getElem? hy)).1
              obtain ⟨r, hr⟩ := List.mem_iff_getElem?.mp hmem
              exact hord 0 (r + 1) _ _ (by omega) rfl hr
          | succ p =>
            cases q with
            | zero => omega
            | succ q =>
              simp only [List.getElem?_cons_succ] at hx hy
              exact ih htl p q x y (by omega) hx hy
        · simp only [hp, Bool.false_eq_true, ↓reduceIte] at hx hy
          exact ih htl p q x y hpq hx hy
    exact go (h.take j).zipIdx (fun p q x y hpq hx hy => zipIdx_snd_lt (h.take j) 0 hpq hx hy)
      0 1 (x1, k1) (x2, k2) (by decide) hy0 hy1
  have hm1 := List.mem_filter.mp (List.mem_of_getElem? hy0)
  have hm2 := List.mem_filter.mp (List.mem_of_getElem? hy1)
  have hg1 := List.mem_zipIdx_iff_getElem?.mp hm1.1
  have hg2 := List.mem_zipIdx_iff_getElem?.mp hm2.1
  have hk2j : k2 < j := by
    have := (List.getElem?_eq_some_iff.mp hg2).1; simp at this; omega
  have hk1j : k1 < j := Nat.lt_trans hk1lt2 hk2j
  simp only [List.getElem?_take_of_lt hk1j] at hg1
  simp only [List.getElem?_take_of_lt hk2j] at hg2
  have hp1 := hm1.2; have hp2 := hm2.2
  simp only [P] at hp1 hp2
  cases he1 : x1.event? with
  | none => simp [he1] at hp1
  | some ae1 =>
    cases he2 : x2.event? with
    | none => simp [he2] at hp2
    | some ae2 =>
      rcases ae1 with ⟨a1, ev1⟩; rcases ae2 with ⟨a2, ev2⟩
      simp only [he1] at hp1; simp only [he2] at hp2
      cases hb1 : ev1.bump? with
      | none => simp [hb1] at hp1
      | some b1 =>
        cases hb2 : ev2.bump? with
        | none => simp [hb2] at hp2
        | some b2 =>
          simp only [hb1, Bool.and_eq_true, beq_iff_eq] at hp1
          simp only [hb2, Bool.and_eq_true, beq_iff_eq] at hp2
          exact ⟨k1, k2, x1, x2, a1, a2, ev1, ev2, b1, b2, hk1lt2, hk2j,
            hg1, he1, hb1, hp1.1.1, hp1.1.2, hp1.2,
            hg2, he2, hb2, hp2.1.1, hp2.1.2, hp2.2⟩

private theorem countP_eq_issued_aux (c : Counter) (mRel : Mode) (l : History) (who : Agent)
    (hnd : ∀ x ∈ l, ∀ a' tr k', x ≠ .delivered a' tr k')
    (hact : ∀ x ∈ l, ∀ a' e', x = .issued a' e' → e'.actor = a') :
    (l.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, mRel⟩)) =
    ((issuedByIdx who l).map Prod.snd).countP
      (fun ev => decide (ev.bump? = some ⟨c, .add, 1, mRel⟩)) := by
  have hmap : ∀ (s : Nat) (l' : History),
      (l'.zipIdx s |>.filterMap fun (occ, idx) =>
        match occ with | .issued p e => if p == who then some (idx, e.event) else none | _ => none).map Prod.snd =
      l'.filterMap fun occ =>
        match occ with | .issued p e => if p == who then some e.event else none | _ => none := by
    intro s l'
    induction l' generalizing s with
    | nil => rfl
    | cons hd tl ih =>
      cases hd with
      | segment _ _ _ | delivered _ _ _ => simpa [List.zipIdx_cons] using ih (s + 1)
      | issued p e =>
        by_cases hp : p = who
        · subst hp
          simp only [List.zipIdx_cons, List.filterMap_cons, beq_self_eq_true, ↓reduceIte,
            List.map_cons, ih (s + 1)]
        · have hneB : (p == who) = Bool.false := beq_false_of_ne hp
          simp only [List.zipIdx_cons, List.filterMap_cons, hneB, Bool.false_eq_true,
            ↓reduceIte, ih (s + 1)]
  unfold issuedByIdx
  rw [hmap 0 l]
  induction l with
  | nil => rfl
  | cons hd tl ih =>
    have hnd' : ∀ x ∈ tl, ∀ a' tr k', x ≠ .delivered a' tr k' :=
      fun x hx => hnd x (List.mem_cons_of_mem _ hx)
    have hact' : ∀ x ∈ tl, ∀ a' e', x = .issued a' e' → e'.actor = a' :=
      fun x hx => hact x (List.mem_cons_of_mem _ hx)
    have hih := ih hnd' hact'
    cases hd with
    | segment _ _ _ =>
      rw [List.filterMap_cons, List.filterMap_cons]
      exact hih
    | delivered a' tr k' => exact absurd rfl (hnd _ (List.mem_cons_self ..) a' tr k')
    | issued p e =>
      have hpe := hact _ (List.mem_cons_self ..) p e rfl
      rw [List.filterMap_cons, List.filterMap_cons]
      dsimp only [Occurrence.event?]
      rw [hpe]
      by_cases hp : p = who
      · subst hp
        simp only [beq_self_eq_true, ↓reduceIte, List.countP_cons, true_and, hih]
      · have hneB : (p == who) = Bool.false := beq_false_of_ne hp
        simp only [hneB, Bool.false_eq_true, ↓reduceIte, List.countP_cons, hp, false_and,
          decide_false, Nat.add_zero, hih]

/-- Generic `RoundEdge` builder for a 2-member single-round barrier in `FixedInv`. -/
theorem two_member_roundEdge {t : Cut} {fe : FixedEvents t} {f : Config PC}
    (inv : FixedInv t fe f) {c : Counter} {a0 a1 a b : Agent} {mRel mAcq : Mode} {p : Addr}
    {i j : Nat}
    (hbar : c.IsBarrier)
    (hcTracked : c ∈ fe.tracked)
    (hne : a0 ≠ a1)
    (hros : (launch t).roster c = some [a0, a1])
    (ha : a = a0 ∨ a = a1) (hb : b = a0 ∨ b = a1)
    (onlyTwo : ∀ ag ev, ev ∈ fe.events ag → ∀ bm, ev.bump? = some bm → bm.counter = c →
      (ag = a0 ∨ ag = a1) ∧ ev = .bump ⟨c, .add, 1, mRel⟩)
    (atMostOnce : ∀ ag, ag = a0 ∨ ag = a1 →
      ((fe.events ag).countP fun ev => decide (ev.bump? = some ⟨c, .add, 1, mRel⟩)) = 1)
    (hi : (f.history[i]? >>= Occurrence.event?) = some (a, .bump ⟨c, .add, 1, mRel⟩))
    (hj : (f.history[j]? >>= Occurrence.event?) = some (b, .wait c .ge 2 mAcq))
    (hpairs : Mode.Pairs (launch t).reach p a b mRel mAcq) :
    RoundEdge (launch t) f.history p i j := by
  have h2 : 2 ≤ addCount c (f.history.take j) := inv.waitBounds j b c .ge 2 mAcq hcTracked hj
  obtain ⟨k1, k2, x1, x2, ag1, ag2, ev1, ev2, b1, b2, hk12, hk2j,
    hg1, he1, hbm1, hbc1, _, _, hg2, he2, hbm2, hbc2, _, _⟩ := exists_two_bumps_before h2
  have classify : ∀ (k : Nat) (x : Occurrence) (ag : Agent) (ev : Event) (bm : Bump),
      f.history[k]? = some x → x.event? = some (ag, ev) →
      ev.bump? = some bm → bm.counter = c →
      (ag = a0 ∨ ag = a1) ∧ ev = .bump ⟨c, .add, 1, mRel⟩ ∧
      ∃ (em : Emission) (stepIdx : Nat), x = .issued ag em ∧ (issuedByIdx ag f.history)[stepIdx]? = some (k, ev) := by
    intro k x ag ev bm hgk hxe hbm hbc
    cases x with
    | segment => simp [Occurrence.event?] at hxe
    | delivered a' tr s => exact absurd rfl (inv.noDelivered _ (List.mem_of_getElem? hgk) a' tr s)
    | issued p' em =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxe
      have hact := inv.actorsMatch _ (List.mem_of_getElem? hgk) p' em rfl
      rw [hact] at hxe
      obtain ⟨hpa, hevE⟩ := hxe
      subst hpa; subst hevE
      have hmem := issuedByIdx_at_mem hgk
      obtain ⟨stepIdx, hstep⟩ := List.mem_iff_getElem?.mp hmem
      obtain ⟨n, _, hpref⟩ := inv.prefix_events p'
      have hmap : ((issuedByIdx p' f.history).map Prod.snd)[stepIdx]? = some em.event := by
        simp [List.getElem?_map, hstep]
      rw [hpref] at hmap
      have hevIn : em.event ∈ fe.events p' := List.mem_of_mem_take (List.mem_of_getElem? hmap)
      obtain ⟨hag, heveq⟩ := onlyTwo p' em.event hevIn bm hbm hbc
      exact ⟨hag, heveq, em, stepIdx, rfl, hstep⟩
  have uniqueBump : ∀ (ag : Agent), ag = a0 ∨ ag = a1 →
      ∀ (k k' : Nat) (x x' : Occurrence) (em em' : Emission) (s s' : Nat),
      f.history[k]? = some x → x = .issued ag em → em.event = .bump ⟨c, .add, 1, mRel⟩ →
      (issuedByIdx ag f.history)[s]? = some (k, em.event) →
      f.history[k']? = some x' → x' = .issued ag em' → em'.event = .bump ⟨c, .add, 1, mRel⟩ →
      (issuedByIdx ag f.history)[s']? = some (k', em'.event) → k = k' := by
    intro ag hag k k' x x' em em' s s' _ _ he1' hs1 _ _ he2' hs2
    obtain ⟨n, _, hpref⟩ := inv.prefix_events ag
    have hsEq : s = s' := by
      by_contra hne_s
      have hcnt : 2 ≤ ((issuedByIdx ag f.history).map Prod.snd).countP
          (fun ev => decide (ev.bump? = some ⟨c, .add, 1, mRel⟩)) := by
        have hlt_or : s < s' ∨ s' < s := Nat.lt_or_gt_of_ne hne_s
        have hge2 : ∀ (l : List Event) (p : Event → Bool) (u v : Nat) (x y : Event),
            u < v → l[u]? = some x → l[v]? = some y → p x = Bool.true → p y = Bool.true → 2 ≤ l.countP p := by
          intro l p
          induction l with
          | nil => intro _ _ _ _ _ h; simp at h
          | cons hd tl ih =>
            intro u v x y huv hu hv hpx hpy
            cases u with
            | zero =>
              cases v with
              | zero => omega
              | succ v =>
                simp only [List.getElem?_cons_zero, Option.some.injEq] at hu; subst hu
                simp only [List.getElem?_cons_succ] at hv
                have hpos : 0 < tl.countP p := List.countP_pos_iff.mpr ⟨y, List.mem_of_getElem? hv, hpy⟩
                rw [List.countP_cons_of_pos hpx]; omega
            | succ u =>
              cases v with
              | zero => omega
              | succ v =>
                simp only [List.getElem?_cons_succ] at hu hv
                have := ih u v x y (by omega) hu hv hpx hpy
                simp only [List.countP_cons]; omega
        rcases hlt_or with hlt | hgt
        · exact hge2 _ _ s s' em.event em'.event hlt
            (by simp [List.getElem?_map, hs1]) (by simp [List.getElem?_map, hs2])
            (by simp [he1', Event.bump?]) (by simp [he2', Event.bump?])
        · exact hge2 _ _ s' s em'.event em.event hgt
            (by simp [List.getElem?_map, hs2]) (by simp [List.getElem?_map, hs1])
            (by simp [he2', Event.bump?]) (by simp [he1', Event.bump?])
      rw [hpref] at hcnt
      have hleTake : ∀ (l : List Event) (p : Event → Bool) (m : Nat),
          (l.take m).countP p ≤ l.countP p := by
        intro l p m
        conv_rhs => rw [← List.take_append_drop m l]
        rw [List.countP_append]; omega
      have := Nat.le_trans hcnt (hleTake (fe.events ag) _ n)
      rw [atMostOnce ag hag] at this
      omega
    subst hsEq
    rw [hs1] at hs2
    exact (Prod.mk.inj (Option.some.inj hs2)).1
  obtain ⟨hag1, hev1, em1, s1, rfl, hs1⟩ := classify k1 x1 ag1 ev1 b1 hg1 he1 hbm1 hbc1
  obtain ⟨hag2, hev2, em2, s2, rfl, hs2⟩ := classify k2 x2 ag2 ev2 b2 hg2 he2 hbm2 hbc2
  have hem1 : em1.event = ev1 := by
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he1; exact he1.2
  have hem2 : em2.event = ev2 := by
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he2; exact he2.2
  have hagNe : ag1 ≠ ag2 := by
    intro heq; subst heq
    have := uniqueBump ag1 hag1 k1 k2 _ _ em1 em2 s1 s2 hg1 rfl (hem1.trans hev1)
      (by simpa [hem1] using hs1) hg2 rfl (hem2.trans hev2) (by simpa [hem2] using hs2)
    omega
  obtain ⟨xi, hxi, hxei⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨hagi, hevi, emi, si, rfl, hsi⟩ := classify i xi a _ ⟨c, .add, 1, mRel⟩ hxi hxei rfl rfl
  have hemi : emi.event = .bump ⟨c, .add, 1, mRel⟩ := by
    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxei; exact hxei.2
  have hiEq : i = k1 ∨ i = k2 := by
    rcases hag1 with h1 | h1 <;> rcases hag2 with h2 | h2
    · exact absurd (h1.trans h2.symm) hagNe
    · rcases ha with ha0 | ha1
      · refine .inl (uniqueBump a0 (.inl rfl) i k1 _ _ emi em1 si s1
          (by simpa [ha0] using hxi) rfl hemi (by simpa [ha0, hemi] using hsi)
          (by simpa [h1] using hg1) rfl (hem1.trans hev1) (by simpa [h1, hem1] using hs1))
      · refine .inr (uniqueBump a1 (.inr rfl) i k2 _ _ emi em2 si s2
          (by simpa [ha1] using hxi) rfl hemi (by simpa [ha1, hemi] using hsi)
          (by simpa [h2] using hg2) rfl (hem2.trans hev2) (by simpa [h2, hem2] using hs2))
    · rcases ha with ha0 | ha1
      · refine .inr (uniqueBump a0 (.inl rfl) i k2 _ _ emi em2 si s2
          (by simpa [ha0] using hxi) rfl hemi (by simpa [ha0, hemi] using hsi)
          (by simpa [h2] using hg2) rfl (hem2.trans hev2) (by simpa [h2, hem2] using hs2))
      · refine .inl (uniqueBump a1 (.inr rfl) i k1 _ _ emi em1 si s1
          (by simpa [ha1] using hxi) rfl hemi (by simpa [ha1, hemi] using hsi)
          (by simpa [h1] using hg1) rfl (hem1.trans hev1) (by simpa [h1, hem1] using hs1))
    · exact absurd (h1.trans h2.symm) hagNe
  have hij : i < j := by rcases hiEq with rfl | rfl <;> omega
  have hleTake : ∀ (l : List Event) (q : Event → Bool) (m : Nat),
      (l.take m).countP q ≤ l.countP q := by
    intro l q m
    conv_rhs => rw [← List.take_append_drop m l]
    rw [List.countP_append]; omega
  have arrivals_le_one : ∀ (n : Nat) (who : Agent), who = a0 ∨ who = a1 →
      ((f.history.take n).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, mRel⟩)) ≤ 1 := by
    intro n who hwho
    rw [countP_eq_issued_aux c mRel (f.history.take n) who
      (fun x hx => inv.noDelivered x (List.mem_of_mem_take hx))
      (fun x hx => inv.actorsMatch x (List.mem_of_mem_take hx))]
    have hle1 : ((issuedByIdx who (f.history.take n)).map Prod.snd).countP
        (fun ev => decide (ev.bump? = some ⟨c, .add, 1, mRel⟩)) ≤
        ((issuedByIdx who f.history).map Prod.snd).countP
        (fun ev => decide (ev.bump? = some ⟨c, .add, 1, mRel⟩)) := by
      conv_rhs => rw [← List.take_append_drop n f.history]
      rw [issuedByIdx_append, List.map_append, List.countP_append]; omega
    obtain ⟨m, _, hpref⟩ := inv.prefix_events who
    rw [hpref] at hle1
    have h2' := Nat.le_trans hle1 (hleTake (fe.events who) _ m)
    rw [atMostOnce who hwho] at h2'
    exact h2'
  have arrivals_pos_of_at : ∀ (n k : Nat) (who : Agent) (x : Occurrence),
      k < n → f.history[k]? = some x → x.event? = some (who, .bump ⟨c, .add, 1, mRel⟩) →
      1 ≤ ((f.history.take n).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, mRel⟩)) := by
    intro n k who x hkn hgk hxe
    have hmem : (who, Event.bump ⟨c, .add, 1, mRel⟩) ∈ (f.history.take n).filterMap Occurrence.event? := by
      rw [List.mem_filterMap]
      refine ⟨x, ?_, hxe⟩
      have hkt : (f.history.take n)[k]? = some x := by rw [List.getElem?_take_of_lt hkn]; exact hgk
      exact List.mem_of_getElem? hkt
    exact List.countP_pos_iff.mpr ⟨_, hmem, by simp [Event.bump?]⟩
  refine ⟨c, a, b, mRel, mAcq, [a0, a1], 1, hbar, hros, by simp [hne],
    by rcases ha with rfl | rfl <;> simp, by rcases hb with rfl | rfl <;> simp,
    by cases c <;> rfl, by decide, hij,
    hi, hj, ?_, ?_, hpairs⟩
  · intro x hx ae hxe bm hbm hbc
    obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hx
    have hlt : k < j := by have := (List.getElem?_eq_some_iff.mp hk).1; simp at this; omega
    rw [List.getElem?_take_of_lt hlt] at hk
    obtain ⟨hag, hev, _⟩ := classify k x ae.1 ae.2 bm hk hxe hbm hbc
    exact ⟨by rcases hag with rfl | rfl <;> simp, hev⟩
  · refine ⟨?_, ?_⟩
    · have hle := arrivals_le_one (i + 1) a ha
      have hge := arrivals_pos_of_at (i + 1) i a _ (Nat.lt_succ_self i) hxi hxei
      exact Nat.le_antisymm hle hge
    · intro who hwho
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
      rcases hag1 with h1 | h1 <;> rcases hag2 with h2 | h2
      · exact absurd (h1.trans h2.symm) hagNe
      · rcases hwho with hw0 | hw1
        · rw [hw0]; exact arrivals_pos_of_at j k1 a0 _ (Nat.lt_trans hk12 hk2j) hg1 (by simpa [h1, hev1] using he1)
        · rw [hw1]; exact arrivals_pos_of_at j k2 a1 _ hk2j hg2 (by simpa [h2, hev2] using he2)
      · rcases hwho with hw0 | hw1
        · rw [hw0]; exact arrivals_pos_of_at j k2 a0 _ hk2j hg2 (by simpa [h2, hev2] using he2)
        · rw [hw1]; exact arrivals_pos_of_at j k1 a1 _ (Nat.lt_trans hk12 hk2j) hg1 (by simpa [h1, hev1] using he1)
      · exact absurd (h1.trans h2.symm) hagNe

/-! ## 5. Shared Addresses, Agents, and Modes -/

def cta0 (r : Nat) (i := 0) : Cta := ⟨r, [i]⟩
def lane (r : Nat) (g := 0) (tid := 0) : Agent := .thread (cta0 r) g tid
def role (r : Nat) (g : Nat) : Agent := .group (cta0 r) g
def ctaAg (r : Nat) (i := 0) : Agent := .cta (cta0 r i)

def gAddr (r : Nat) (name : String) (off := 0) : Addr := ⟨.global r, ⟨name⟩, off⟩
def sAddr (name : String) (off := 0) : Addr := ⟨.shared (cta0 0), ⟨name⟩, off⟩
def bAddr (off : Nat) : Addr := ⟨.barrier (cta0 0), ⟨"mbars"⟩, off⟩

def ctaRel : Mode := .atomic .cta .release
def ctaAcq : Mode := .atomic .cta .acquire
def gpuRelx : Mode := .atomic .gpu .relaxed
def sysRel : Mode := .atomic .sys .release
def sysAcq : Mode := .atomic .sys .acquire
def sysRelx : Mode := .atomic .sys .relaxed
def sysAcqRel : Mode := .atomic .sys .acqRel
def shRel : Mode := .shmem .release
def shAcq : Mode := .shmem .acquire

/-! ## 6. TileLang Litmus Entries (`TL-01` to `TL-10`) -/

/-! ### TL-01: Warp-specialized TMA load handover via `mbarrier` (PASS, R(A19)) -/

def tl01A : Addr := gAddr 0 "A" 0
def tl01Smem : Addr := sAddr "smem" 0
def tl01Bar : Addr := bAddr 0
def tl01Out : Addr := gAddr 0 "out" 0
def tl01TmaBump : Bump := ⟨.word tl01Bar, .add, 64, ctaRel⟩

def tl01Cut : Cut where
  scripts := [
    (role 0 1, [transfer tl01A tl01Smem Bool.true tl01TmaBump]),
    (lane 0 1 128, [bumpWord tl01Bar ctaRel .add 1]),
    (lane 0 0 0, [poll tl01Bar ctaAcq .ge 65] ++ readOut tl01Smem tl01Out)
  ]
  initial := [(tl01A, 42), (tl01Smem, 0), (tl01Bar, 0), (tl01Out, 0)]

private def tl01Tr : Transfer := ⟨[tl01A], [tl01Smem], Bool.true, some tl01TmaBump⟩
private def tl01Bump1 : Bump := ⟨.word tl01Bar, .add, 1, ctaRel⟩

private structure TL01Inv (s : Config PC) : Prop where
  barVal : ∃ d b : Bool,
    (d = Bool.true ↔ ∃ (i : Nat) (st : Nat), s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)) ∧
    (b = Bool.true ↔ ∃ (i : Nat) (e : Emission), s.history[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1) ∧
    s.mem.cell tl01Bar = .of .nat ((if d then 64 else 0) + (if b then 1 else 0))
  delivUnique : ∀ (i j s1 s2 : Nat),
    s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr s1) →
    s.history[j]? = some (Occurrence.delivered (role 0 1) tl01Tr s2) → i = j
  pendShape : s.pending = [] ∨
    (∃ (st : Nat), s.pending = [⟨role 0 1, tl01Tr, st, none⟩] ∧
      ¬ ∃ (i st' : Nat), s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st'))
  rolePC :
    (∃ (v : Nat), s.pc (role 0 1) = some (.ready (0, v)) ∧ s.pending = [] ∧
      ¬ ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)) ∨
    (∃ k, s.pc (role 0 1) = some (.waiting ⟨role 0 1, .initiate tl01Tr, .noValue⟩ [] k) ∧
      (∀ vs, (k vs).1 = 1) ∧ s.pending = [] ∧
      ¬ ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)) ∨
    (∃ (n v : Nat), 1 ≤ n ∧ s.pc (role 0 1) = some (.ready (n, v))) ∨
    s.pc (role 0 1) = none
  bumpPC :
    (∃ (v : Nat), s.pc (lane 0 1 128) = some (.ready (0, v)) ∧
      ¬ ∃ (i : Nat) (e : Emission), s.history[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1) ∨
    (∃ k, s.pc (lane 0 1 128) = some (.waiting ⟨lane 0 1 128, .bump tl01Bump1, .noValue⟩ [] k) ∧
      (∀ vs, (k vs).1 = 1) ∧
      ¬ ∃ (i : Nat) (e : Emission), s.history[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1) ∨
    (∃ (n v : Nat), 1 ≤ n ∧ s.pc (lane 0 1 128) = some (.ready (n, v))) ∨
    s.pc (lane 0 1 128) = none
  consPC :
    (∃ (v : Nat), s.pc (lane 0 0 0) = some (.ready (0, v))) ∨
    (∃ k, s.pc (lane 0 0 0) = some (.waiting ⟨lane 0 0 0, .wait (.word tl01Bar) .ge 65 ctaAcq, .noValue⟩ [] k) ∧
      ∀ vs, (k vs).1 = 1) ∨
    ((∃ (w : Nat) (ew : Emission), s.history[w]? = some (Occurrence.issued (lane 0 0 0) ew) ∧ ew.actor = lane 0 0 0 ∧
        ew.event = Event.wait (.word tl01Bar) .ge 65 ctaAcq) ∧
      ((∃ (v : Nat), s.pc (lane 0 0 0) = some (.ready (1, v))) ∨
       (∃ k, s.pc (lane 0 0 0) = some (.waiting ⟨lane 0 0 0, .access .load tl01Smem .plain, .noValue⟩ [] k) ∧
         ∀ vs, (k vs).1 = 2) ∨
       (∃ (v : Nat), s.pc (lane 0 0 0) = some (.ready (2, v))) ∨
       (∃ d k, s.pc (lane 0 0 0) = some (.waiting ⟨lane 0 0 0, .access .store tl01Out .plain, d⟩ [] k) ∧
         ∀ vs, (k vs).1 = 3) ∨
       (∃ (n v : Nat), 3 ≤ n ∧ s.pc (lane 0 0 0) = some (.ready (n, v))) ∨
       s.pc (lane 0 0 0) = none))
  otherPC : ∀ a, a ≠ role 0 1 → a ≠ lane 0 1 128 → a ≠ lane 0 0 0 → s.pc a = none
  occShape : ∀ x ∈ s.history,
    (∃ a, x = .segment a ∅ ∅) ∨
    (∃ e, x = .issued (role 0 1) e ∧ e.actor = role 0 1 ∧ e.event = .initiate tl01Tr) ∨
    (∃ st, x = .delivered (role 0 1) tl01Tr st) ∨
    (∃ e, x = .issued (lane 0 1 128) e ∧ e.actor = lane 0 1 128 ∧ e.event = .bump tl01Bump1) ∨
    (∃ e, x = .issued (lane 0 0 0) e ∧ e.actor = lane 0 0 0 ∧
      (e.event = .wait (.word tl01Bar) .ge 65 ctaAcq ∨
       e.event = .access .load tl01Smem .plain ∨
       e.event = .access .store tl01Out .plain))
  waitDeliv : ∀ (w : Nat) (e : Emission), s.history[w]? = some (Occurrence.issued (lane 0 0 0) e) →
    e.event = Event.wait (.word tl01Bar) .ge 65 ctaAcq →
    ∃ (i st : Nat), i < w ∧ s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)
  loadWait : ∀ (j : Nat) (e : Emission), s.history[j]? = some (Occurrence.issued (lane 0 0 0) e) →
    e.event = Event.access .load tl01Smem .plain →
    ∃ (w : Nat) (ew : Emission), w < j ∧ s.history[w]? = some (Occurrence.issued (lane 0 0 0) ew) ∧ ew.actor = lane 0 0 0 ∧
      ew.event = Event.wait (.word tl01Bar) .ge 65 ctaAcq

private theorem list_getElem?_append_old {α : Type} {l : List α} {x : α} {i : Nat} {v : α}
    (h : l[i]? = some v) : (l ++ [x])[i]? = some v := by
  have hlt := (List.getElem?_eq_some_iff.mp h).1
  rw [List.getElem?_append_left hlt]; exact h

private theorem list_getElem?_append_cases {α : Type} {l : List α} {x : α} {i : Nat} {v : α}
    (h : (l ++ [x])[i]? = some v) :
    (i < l.length ∧ l[i]? = some v) ∨ (i = l.length ∧ v = x) := by
  by_cases hlt : i < l.length
  · rw [List.getElem?_append_left hlt] at h; exact .inl ⟨hlt, h⟩
  · have hge : l.length ≤ i := Nat.le_of_not_lt hlt
    rw [List.getElem?_append_right hge] at h
    cases hd : i - l.length with
    | zero =>
      simp only [hd, List.getElem?_cons_zero, Option.some.injEq] at h
      exact .inr ⟨by omega, h.symm⟩
    | succ _ => simp [hd] at h

private theorem tl01Inv_init : TL01Inv ((launch tl01Cut).initial (init tl01Cut)) := by
  refine ⟨⟨Bool.false, Bool.false, by simp [Launch.initial], by simp [Launch.initial], rfl⟩,
    by simp [Launch.initial], .inl rfl, ?_, ?_, ?_, ?_, by simp [Launch.initial],
    by simp [Launch.initial], by simp [Launch.initial]⟩
  · left; exact ⟨0, rfl, rfl, by simp [Launch.initial]⟩
  · left; exact ⟨0, rfl, by simp [Launch.initial]⟩
  · left; exact ⟨0, rfl⟩
  · intro a h1 h2 h3
    simp [Launch.initial, launch, tl01Cut, h1, h2, h3]

private theorem tl01Inv_step {s u : Config PC} {c : Choice}
    (inv : TL01Inv s) (mv : step (launch tl01Cut) s c u) : TL01Inv u := by
  have hne01 : role 0 1 ≠ lane 0 1 128 := by decide
  have hne02 : role 0 1 ≠ lane 0 0 0 := by decide
  have hne12 : lane 0 1 128 ≠ lane 0 0 0 := by decide
  cases mv with
  | @segment a pc seg mem atPC hseg _ _ hrun =>
    have hmem : mem = s.mem := by subst hseg; simp [launch] at hrun; exact hrun.symm
    subst hmem
    have hnoD : ∀ {P : Prop}, (¬ ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)) →
        ¬ ∃ (i st : Nat), (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[i]? =
          some (Occurrence.delivered (role 0 1) tl01Tr st) := by
      intro _ hno ⟨i, st, hi⟩
      rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
      · exact hno ⟨i, st, hi'⟩
      · cases hbad
    have hnoB : (¬ ∃ (i : Nat) (e : Emission), s.history[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1) →
        ¬ ∃ (i : Nat) (e : Emission), (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[i]? =
          some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1 := by
      intro hno ⟨i, e, hi, he⟩
      rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
      · exact hno ⟨i, e, hi', he⟩
      · cases hbad
    have hbar : ∃ d b : Bool,
        (d = Bool.true ↔ ∃ (i st : Nat), (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)) ∧
        (b = Bool.true ↔ ∃ (i : Nat) (e : Emission), (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1) ∧
        s.mem.cell tl01Bar = .of .nat ((if d then 64 else 0) + (if b then 1 else 0)) := by
      obtain ⟨d, b, hd, hb, hcell⟩ := inv.barVal
      refine ⟨d, b, ?_, ?_, hcell⟩
      · constructor
        · intro h; obtain ⟨i, st, hi⟩ := hd.mp h; exact ⟨i, st, list_getElem?_append_old hi⟩
        · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hb'⟩
          · exact hd.mpr ⟨i, st, hi'⟩
          · cases hb'
      · constructor
        · intro h; obtain ⟨i, e, hi, he⟩ := hb.mp h; exact ⟨i, e, list_getElem?_append_old hi, he⟩
        · intro ⟨i, e, hi, he⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hb'⟩
          · exact hb.mpr ⟨i, e, hi', he⟩
          · cases hb'
    have huniq : ∀ (i j s1 s2 : Nat),
        (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[i]? = some (Occurrence.delivered (role 0 1) tl01Tr s1) →
        (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[j]? = some (Occurrence.delivered (role 0 1) tl01Tr s2) → i = j := by
      intro i j s1 s2 hi hj
      rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
      · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · exact inv.delivUnique i j s1 s2 hi' hj'
        · cases hbad
      · cases hbad
    have hpend : s.pending = [] ∨
        (∃ (st : Nat), s.pending = [⟨role 0 1, tl01Tr, st, none⟩] ∧
          ¬ ∃ (i st' : Nat), (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[i]? =
            some (Occurrence.delivered (role 0 1) tl01Tr st')) := by
      rcases inv.pendShape with h | ⟨st, hp, hnd⟩
      · exact .inl h
      · exact .inr ⟨st, hp, hnoD (P := True) hnd⟩
    have hocc : ∀ x ∈ s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)],
        (∃ a', x = .segment a' ∅ ∅) ∨
        (∃ e, x = .issued (role 0 1) e ∧ e.actor = role 0 1 ∧ e.event = .initiate tl01Tr) ∨
        (∃ st, x = .delivered (role 0 1) tl01Tr st) ∨
        (∃ e, x = .issued (lane 0 1 128) e ∧ e.actor = lane 0 1 128 ∧ e.event = .bump tl01Bump1) ∨
        (∃ e, x = .issued (lane 0 0 0) e ∧ e.actor = lane 0 0 0 ∧
          (e.event = .wait (.word tl01Bar) .ge 65 ctaAcq ∨
           e.event = .access .load tl01Smem .plain ∨
           e.event = .access .store tl01Out .plain)) := by
      intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.occShape x hx
      · left; exact ⟨a, by subst hseg; rfl⟩
    have hwd : ∀ (w : Nat) (e : Emission), (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[w]? = some (Occurrence.issued (lane 0 0 0) e) →
        e.event = Event.wait (.word tl01Bar) .ge 65 ctaAcq →
        ∃ (i st : Nat), i < w ∧ (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st) := by
      intro w e hw he
      rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
      · obtain ⟨i, st, hiw, hi⟩ := inv.waitDeliv w e hw' he
        exact ⟨i, st, hiw, list_getElem?_append_old hi⟩
      · cases hbad
    have hlw : ∀ (j : Nat) (e : Emission), (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[j]? = some (Occurrence.issued (lane 0 0 0) e) →
        e.event = Event.access .load tl01Smem .plain →
        ∃ (w : Nat) (ew : Emission), w < j ∧ (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[w]? = some (Occurrence.issued (lane 0 0 0) ew) ∧
          ew.actor = lane 0 0 0 ∧ ew.event = Event.wait (.word tl01Bar) .ge 65 ctaAcq := by
      intro j e hj he
      rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
      · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadWait j e hj' he
        exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
      · cases hbad
    by_cases ha0 : a = role 0 1
    · subst ha0
      refine ⟨hbar, huniq, hpend, ?_, ?_, ?_, ?_, hocc, hwd, hlw⟩
      · simp only [Function.update_self]
        rcases inv.rolePC with ⟨v, hp, hpe, hnd⟩ | ⟨k, hp, _, _, _⟩ | ⟨n, v, hn, hp⟩ | hp
        · rw [hp] at atPC; cases atPC
          right; left
          refine ⟨fun _ => (1, v), ?_, fun _ => rfl, hpe, hnoD (P := True) hnd⟩
          rfl
        · rw [hp] at atPC; cases atPC
        · rw [hp] at atPC; cases atPC
          right; right; right
          have hlu : tl01Cut.scripts.lookup (role 0 1) = some [transfer tl01A tl01Smem Bool.true tl01TmaBump] := rfl
          have hge1 : [transfer tl01A tl01Smem Bool.true tl01TmaBump][n]? = none :=
            List.getElem?_eq_none (by simp; omega)
          simp [launch, hlu, hge1, Next.cursor]
        · rw [hp] at atPC; cases atPC
      · simp only [Function.update_of_ne hne01.symm]
        rcases inv.bumpPC with ⟨v, hp, hnb⟩ | ⟨k, hp, hk, hnb⟩ | ⟨n, v, hn, hp⟩ | hp
        · exact .inl ⟨v, hp, hnoB hnb⟩
        · exact .inr (.inl ⟨k, hp, hk, hnoB hnb⟩)
        · exact .inr (.inr (.inl ⟨n, v, hn, hp⟩))
        · exact .inr (.inr (.inr hp))
      · simp only [Function.update_of_ne hne02.symm]
        rcases inv.consPC with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hrest⟩
        · exact .inl h0
        · exact .inr (.inl h1)
        · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hrest⟩)
      · intro a' h1 h2 h3; simp only [Function.update_of_ne h1]; exact inv.otherPC a' h1 h2 h3
    · by_cases ha1 : a = lane 0 1 128
      · subst ha1
        refine ⟨hbar, huniq, hpend, ?_, ?_, ?_, ?_, hocc, hwd, hlw⟩
        · simp only [Function.update_of_ne hne01]
          rcases inv.rolePC with ⟨v, hp, hpe, hnd⟩ | ⟨k, hp, hk, hpe, hnd⟩ | ⟨n, v, hn, hp⟩ | hp
          · exact .inl ⟨v, hp, hpe, hnoD (P := True) hnd⟩
          · exact .inr (.inl ⟨k, hp, hk, hpe, hnoD (P := True) hnd⟩)
          · exact .inr (.inr (.inl ⟨n, v, hn, hp⟩))
          · exact .inr (.inr (.inr hp))
        · simp only [Function.update_self]
          rcases inv.bumpPC with ⟨v, hp, hnb⟩ | ⟨k, hp, _, _⟩ | ⟨n, v, hn, hp⟩ | hp
          · rw [hp] at atPC; cases atPC
            right; left
            exact ⟨_, rfl, fun _ => rfl, hnoB hnb⟩
          · rw [hp] at atPC; cases atPC
          · rw [hp] at atPC; cases atPC
            right; right; right
            have hlu : tl01Cut.scripts.lookup (lane 0 1 128) = some [bumpWord tl01Bar ctaRel .add 1] := rfl
            have hge1 : [bumpWord tl01Bar ctaRel .add 1][n]? = none :=
              List.getElem?_eq_none (by simp; omega)
            simp [launch, hlu, hge1, Next.cursor]
          · rw [hp] at atPC; cases atPC
        · simp only [Function.update_of_ne hne12.symm]
          rcases inv.consPC with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hrest⟩
          · exact .inl h0
          · exact .inr (.inl h1)
          · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hrest⟩)
        · intro a' h1 h2 h3; simp only [Function.update_of_ne h2]; exact inv.otherPC a' h1 h2 h3
      · by_cases ha2 : a = lane 0 0 0
        · subst ha2
          refine ⟨hbar, huniq, hpend, ?_, ?_, ?_, ?_, hocc, hwd, hlw⟩
          · simp only [Function.update_of_ne hne02]
            rcases inv.rolePC with ⟨v, hp, hpe, hnd⟩ | ⟨k, hp, hk, hpe, hnd⟩ | ⟨n, v, hn, hp⟩ | hp
            · exact .inl ⟨v, hp, hpe, hnoD (P := True) hnd⟩
            · exact .inr (.inl ⟨k, hp, hk, hpe, hnoD (P := True) hnd⟩)
            · exact .inr (.inr (.inl ⟨n, v, hn, hp⟩))
            · exact .inr (.inr (.inr hp))
          · simp only [Function.update_of_ne hne12]
            rcases inv.bumpPC with ⟨v, hp, hnb⟩ | ⟨k, hp, hk, hnb⟩ | ⟨n, v, hn, hp⟩ | hp
            · exact .inl ⟨v, hp, hnoB hnb⟩
            · exact .inr (.inl ⟨k, hp, hk, hnoB hnb⟩)
            · exact .inr (.inr (.inl ⟨n, v, hn, hp⟩))
            · exact .inr (.inr (.inr hp))
          · simp only [Function.update_self]
            have hlu : tl01Cut.scripts.lookup (lane 0 0 0) =
                some ([poll tl01Bar ctaAcq .ge 65] ++ readOut tl01Smem tl01Out) := rfl
            rcases inv.consPC with ⟨v, hp⟩ | ⟨k, hp, _⟩ | ⟨⟨w, ew, hw, ha', he'⟩, hrest⟩
            · rw [hp] at atPC; cases atPC
              right; left; exact ⟨_, rfl, fun _ => rfl⟩
            · rw [hp] at atPC; cases atPC
            · right; right; refine ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, ?_⟩
              rcases hrest with ⟨v, hp⟩ | ⟨k, hp, _⟩ | ⟨v, hp⟩ | ⟨d, k, hp, _⟩ | ⟨n, v, hn, hp⟩ | hp
              · rw [hp] at atPC; cases atPC
                right; left; exact ⟨_, rfl, fun _ => rfl⟩
              · rw [hp] at atPC; cases atPC
              · rw [hp] at atPC; cases atPC
                right; right; right; left; exact ⟨_, _, rfl, fun _ => rfl⟩
              · rw [hp] at atPC; cases atPC
              · rw [hp] at atPC; cases atPC
                right; right; right; right; right
                have hge3 : ([poll tl01Bar ctaAcq .ge 65] ++ readOut tl01Smem tl01Out)[n]? = none :=
                  List.getElem?_eq_none (by simp [readOut]; omega)
                simp only [launch, hlu, Option.getD_some, hge3, Next.cursor]
              · rw [hp] at atPC; cases atPC
          · intro a' h1 h2 h3; simp only [Function.update_of_ne h3]; exact inv.otherPC a' h1 h2 h3
        · rw [inv.otherPC a ha0 ha1 ha2] at atPC; cases atPC
  | @fire a h tl k final vs atPC owned fg =>
    by_cases ha0 : a = role 0 1
    · subst ha0
      rcases inv.rolePC with ⟨v, hp, _, _⟩ | ⟨k0, hp, hk0, hpe, hnd⟩ | ⟨n, v, _, hp⟩ | hp
      · rw [hp] at atPC; cases atPC
      · rw [hp] at atPC; cases atPC
        cases fg with
        | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
          cases rest
          cases fire with
          | initiate a' tr hsz =>
            have hnoD' : ¬ ∃ (i st : Nat), (s.history ++ [.issued (role 0 1) ⟨role 0 1, .initiate tl01Tr, .noValue⟩])[i]? =
                some (Occurrence.delivered (role 0 1) tl01Tr st) := by
              rintro ⟨i, st, hi⟩
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · exact hnd ⟨i, st, hi'⟩
              · cases hbad
            have hnoB' : (¬ ∃ (i : Nat) (e : Emission), s.history[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1) →
                ¬ ∃ (i : Nat) (e : Emission), (s.history ++ [.issued (role 0 1) ⟨role 0 1, .initiate tl01Tr, .noValue⟩])[i]? =
                  some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1 := by
              intro hno ⟨i, e, hi, he⟩
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · exact hno ⟨i, e, hi', he⟩
              · cases hbad
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · obtain ⟨d, b, hd, hb, hcell⟩ := inv.barVal
              refine ⟨d, b, ?_, ?_, hcell⟩
              · constructor
                · intro h'; obtain ⟨i, st, hi⟩ := hd.mp h'; exact ⟨i, st, list_getElem?_append_old hi⟩
                · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                  · exact hd.mpr ⟨i, st, hi'⟩
                  · cases hbad
              · constructor
                · intro h'; obtain ⟨i, e, hi, he⟩ := hb.mp h'; exact ⟨i, e, list_getElem?_append_old hi, he⟩
                · intro ⟨i, e, hi, he⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                  · exact hb.mpr ⟨i, e, hi', he⟩
                  · cases hbad
            · intro i j s1 s2 hi hj
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.delivUnique i j s1 s2 hi' hj'
                · cases hbad
              · cases hbad
            · right; exact ⟨s.history.length, by simp [hpe, tl01Tr], hnoD'⟩
            · right; right; left
              refine ⟨(k [none]).1, (k [none]).2, by rw [hk0], by simp⟩
            · simp only [Function.update_of_ne hne01.symm]
              rcases inv.bumpPC with ⟨v, hp', hnb⟩ | ⟨k', hp', hk', hnb⟩ | ⟨n, v, hn, hp'⟩ | hp'
              · exact .inl ⟨v, hp', hnoB' hnb⟩
              · exact .inr (.inl ⟨k', hp', hk', hnoB' hnb⟩)
              · exact .inr (.inr (.inl ⟨n, v, hn, hp'⟩))
              · exact .inr (.inr (.inr hp'))
            · simp only [Function.update_of_ne hne02.symm]
              rcases inv.consPC with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hrest⟩
              · exact .inl h0
              · exact .inr (.inl h1)
              · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hrest⟩)
            · intro a'' h1 h2 h3; simp only [Function.update_of_ne h1]; exact inv.otherPC a'' h1 h2 h3
            · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.occShape x hx
              · right; left; exact ⟨_, rfl, rfl, rfl⟩
            · intro w e hw he
              rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hiw, hi⟩ := inv.waitDeliv w e hw' he
                exact ⟨i, st, hiw, list_getElem?_append_old hi⟩
              · cases hbad
            · intro j e hj he
              rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadWait j e hj' he
                exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
              · cases hbad
      · rw [hp] at atPC; cases atPC
      · rw [hp] at atPC; cases atPC
    · by_cases ha1 : a = lane 0 1 128
      · subst ha1
        rcases inv.bumpPC with ⟨v, hp, _⟩ | ⟨k0, hp, hk0, hnb⟩ | ⟨n, v, _, hp⟩ | hp
        · rw [hp] at atPC; cases atPC
        · rw [hp] at atPC; cases atPC
          cases fg with
          | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
            cases rest
            cases fire with
            | bump a' b0 old hread =>
              have hnoD' : (¬ ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)) →
                  ¬ ∃ (i st : Nat), (s.history ++ [.issued (lane 0 1 128) ⟨lane 0 1 128, .bump tl01Bump1, .noValue⟩])[i]? =
                    some (Occurrence.delivered (role 0 1) tl01Tr st) := by
                intro hno ⟨i, st, hi⟩
                rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · exact hno ⟨i, st, hi'⟩
                · cases hbad
              refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · obtain ⟨d, b, hd, hb, hcell⟩ := inv.barVal
                have hbf : b = Bool.false := by
                  by_cases hbt : b = Bool.true
                  · exact (hnb (hb.mp hbt)).elim
                  · exact Bool.eq_false_iff.mpr hbt
                subst hbf
                have hold : old = (if d then 64 else 0) := by
                  have hr := hread rfl
                  dsimp only [tl01Bump1, Machine.count?] at hr
                  rw [hcell, MemCell.readAs_of_same] at hr
                  simp only [Option.some.injEq] at hr
                  by_cases hdt : d = Bool.true
                  · subst hdt; simp at hr ⊢; exact hr.symm
                  · have hdf : d = Bool.false := Bool.eq_false_iff.mpr hdt
                    subst hdf; simp at hr ⊢; exact hr.symm
                refine ⟨d, Bool.true, ?_, ?_, ?_⟩
                · constructor
                  · intro h'; obtain ⟨i, st, hi⟩ := hd.mp h'; exact ⟨i, st, list_getElem?_append_old hi⟩
                  · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                    · exact hd.mpr ⟨i, st, hi'⟩
                    · cases hbad
                · constructor
                  · intro _
                    exact ⟨s.history.length, ⟨lane 0 1 128, .bump tl01Bump1, .noValue⟩, by simp, rfl⟩
                  · intro _; rfl
                · by_cases hdt : d = Bool.true <;>
                    simp [hdt, bumpMem, tl01Bump1, launch, writes, DistState.cell_putCell, SignalOp.apply, hold]
              · intro i j s1 s2 hi hj
                rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                  · exact inv.delivUnique i j s1 s2 hi' hj'
                  · cases hbad
                · cases hbad
              · rcases inv.pendShape with h | ⟨st, hp', hnd⟩
                · exact .inl h
                · exact .inr ⟨st, hp', hnoD' hnd⟩
              · simp only [Function.update_of_ne hne01]
                rcases inv.rolePC with ⟨v, hp', hpe, hnd⟩ | ⟨k', hp', hk', hpe, hnd⟩ | ⟨n, v, hn, hp'⟩ | hp'
                · exact .inl ⟨v, hp', hpe, hnoD' hnd⟩
                · exact .inr (.inl ⟨k', hp', hk', hpe, hnoD' hnd⟩)
                · exact .inr (.inr (.inl ⟨n, v, hn, hp'⟩))
                · exact .inr (.inr (.inr hp'))
              · right; right; left
                simp only [Function.update_self]
                exact ⟨_, _, by rw [hk0], rfl⟩
              · simp only [Function.update_of_ne hne12.symm]
                rcases inv.consPC with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hrest⟩
                · exact .inl h0
                · exact .inr (.inl h1)
                · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hrest⟩)
              · intro a'' h1 h2 h3; simp only [Function.update_of_ne h2]; exact inv.otherPC a'' h1 h2 h3
              · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.occShape x hx
                · right; right; right; left; exact ⟨_, rfl, rfl, rfl⟩
              · intro w e hw he
                rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
                · obtain ⟨i, st, hiw, hi⟩ := inv.waitDeliv w e hw' he
                  exact ⟨i, st, hiw, list_getElem?_append_old hi⟩
                · cases hbad
              · intro j e hj he
                rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadWait j e hj' he
                  exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
                · cases hbad
        · rw [hp] at atPC; cases atPC
        · rw [hp] at atPC; cases atPC
      · by_cases ha2 : a = lane 0 0 0
        · subst ha2
          have common : ∀ (em : Emission) (mem' : DistState),
              em.actor = lane 0 0 0 →
              mem'.cell tl01Bar = s.mem.cell tl01Bar →
              (em.event = .wait (.word tl01Bar) .ge 65 ctaAcq ∨
               em.event = .access .load tl01Smem .plain ∨
               em.event = .access .store tl01Out .plain) →
              (em.event = .wait (.word tl01Bar) .ge 65 ctaAcq →
                ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)) →
              (em.event = .access .load tl01Smem .plain →
                ∃ (w : Nat) (ew : Emission), s.history[w]? = some (Occurrence.issued (lane 0 0 0) ew) ∧ ew.actor = lane 0 0 0 ∧
                  ew.event = Event.wait (.word tl01Bar) .ge 65 ctaAcq) →
              ∀ (pc' : Option (Cursor PC)),
              ((∃ (v : Nat), pc' = some (.ready (0, v))) ∨
               (∃ k', pc' = some (.waiting ⟨lane 0 0 0, .wait (.word tl01Bar) .ge 65 ctaAcq, .noValue⟩ [] k') ∧
                 ∀ vs, (k' vs).1 = 1) ∨
               ((∃ (w : Nat) (ew : Emission), (s.history ++ [.issued (lane 0 0 0) em])[w]? = some (Occurrence.issued (lane 0 0 0) ew) ∧ ew.actor = lane 0 0 0 ∧
                   ew.event = Event.wait (.word tl01Bar) .ge 65 ctaAcq) ∧
                 ((∃ (v : Nat), pc' = some (.ready (1, v))) ∨
                  (∃ k', pc' = some (.waiting ⟨lane 0 0 0, .access .load tl01Smem .plain, .noValue⟩ [] k') ∧
                    ∀ vs, (k' vs).1 = 2) ∨
                  (∃ (v : Nat), pc' = some (.ready (2, v))) ∨
                  (∃ d k', pc' = some (.waiting ⟨lane 0 0 0, .access .store tl01Out .plain, d⟩ [] k') ∧
                    ∀ vs, (k' vs).1 = 3) ∨
                  (∃ (n v : Nat), 3 ≤ n ∧ pc' = some (.ready (n, v))) ∨
                  pc' = none))) →
              TL01Inv { mem := mem', history := s.history ++ [.issued (lane 0 0 0) em], pending := s.pending,
                        pc := Function.update s.pc (lane 0 0 0) pc' } := by
            intro em mem' hact hcellEq hevShape hwdNew hlwNew pc' hpc'
            have hnoD' : (¬ ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st)) →
                ¬ ∃ (i st : Nat), (s.history ++ [.issued (lane 0 0 0) em])[i]? = some (Occurrence.delivered (role 0 1) tl01Tr st) := by
              intro hno ⟨i, st, hi⟩
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · exact hno ⟨i, st, hi'⟩
              · cases hbad
            have hnoB' : (¬ ∃ (i : Nat) (e : Emission), s.history[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1) →
                ¬ ∃ (i : Nat) (e : Emission), (s.history ++ [.issued (lane 0 0 0) em])[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1 := by
              intro hno ⟨i, e, hi, he⟩
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · exact hno ⟨i, e, hi', he⟩
              · cases hbad
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · obtain ⟨d, b, hd, hb, hcell⟩ := inv.barVal
              refine ⟨d, b, ?_, ?_, hcellEq.trans hcell⟩
              · constructor
                · intro h'; obtain ⟨i, st, hi⟩ := hd.mp h'; exact ⟨i, st, list_getElem?_append_old hi⟩
                · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                  · exact hd.mpr ⟨i, st, hi'⟩
                  · cases hbad
              · constructor
                · intro h'; obtain ⟨i, e, hi, he⟩ := hb.mp h'; exact ⟨i, e, list_getElem?_append_old hi, he⟩
                · intro ⟨i, e, hi, he⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
                  · exact hb.mpr ⟨i, e, hi', he⟩
                  · cases hbad
            · intro i j s1 s2 hi hj
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
              · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · exact inv.delivUnique i j s1 s2 hi' hj'
                · cases hbad
              · cases hbad
            · rcases inv.pendShape with h | ⟨st, hp', hnd⟩
              · exact .inl h
              · exact .inr ⟨st, hp', hnoD' hnd⟩
            · simp only [Function.update_of_ne hne02]
              rcases inv.rolePC with ⟨v, hp', hpe, hnd⟩ | ⟨k', hp', hk', hpe, hnd⟩ | ⟨n, v, hn, hp'⟩ | hp'
              · exact .inl ⟨v, hp', hpe, hnoD' hnd⟩
              · exact .inr (.inl ⟨k', hp', hk', hpe, hnoD' hnd⟩)
              · exact .inr (.inr (.inl ⟨n, v, hn, hp'⟩))
              · exact .inr (.inr (.inr hp'))
            · simp only [Function.update_of_ne hne12]
              rcases inv.bumpPC with ⟨v, hp', hnb⟩ | ⟨k', hp', hk', hnb⟩ | ⟨n, v, hn, hp'⟩ | hp'
              · exact .inl ⟨v, hp', hnoB' hnb⟩
              · exact .inr (.inl ⟨k', hp', hk', hnoB' hnb⟩)
              · exact .inr (.inr (.inl ⟨n, v, hn, hp'⟩))
              · exact .inr (.inr (.inr hp'))
            · simpa [Function.update_self] using hpc'
            · intro a'' h1 h2 h3; simp only [Function.update_of_ne h3]; exact inv.otherPC a'' h1 h2 h3
            · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.occShape x hx
              · right; right; right; right; exact ⟨em, rfl, hact, hevShape⟩
            · intro w e hw he
              rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨rfl, hEq⟩
              · obtain ⟨i, st, hiw, hi⟩ := inv.waitDeliv w e hw' he
                exact ⟨i, st, hiw, list_getElem?_append_old hi⟩
              · cases hEq
                obtain ⟨i, st, hi⟩ := hwdNew he
                exact ⟨i, st, (List.getElem?_eq_some_iff.mp hi).1, list_getElem?_append_old hi⟩
            · intro j e hj he
              rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, hEq⟩
              · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadWait j e hj' he
                exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
              · cases hEq
                obtain ⟨w, ew, hw, ha', he'⟩ := hlwNew he
                exact ⟨w, ew, (List.getElem?_eq_some_iff.mp hw).1, list_getElem?_append_old hw, ha', he'⟩
          rcases inv.consPC with ⟨v, hp⟩ | ⟨k0, hp, hk0⟩ | ⟨hWaitEx, hrest⟩
          · rw [hp] at atPC; cases atPC
          · rw [hp] at atPC; cases atPC
            cases fg with
            | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
              cases rest
              cases fire with
              | wait a' cw cmp nw mw old hread henab =>
                apply common _ s.mem rfl rfl (.inl rfl)
                · intro _
                  obtain ⟨d, b, hd, _, hcell⟩ := inv.barVal
                  simp only [Machine.count?, hcell, MemCell.readAs_of_same, Option.some.injEq] at hread
                  by_cases hdt : d = Bool.true
                  · exact hd.mp hdt
                  · have hdf : d = Bool.false := Bool.eq_false_iff.mpr hdt
                    subst hdf
                    by_cases hbt : b = Bool.true
                    · subst hbt; simp at hread; subst hread; simp [Cmp.holds] at henab
                    · have hbf : b = Bool.false := Bool.eq_false_iff.mpr hbt
                      subst hbf; simp at hread; subst hread; simp [Cmp.holds] at henab
                · intro hbad; cases hbad
                · right; right
                  refine ⟨⟨s.history.length, ⟨lane 0 0 0, .wait (.word tl01Bar) .ge 65 ctaAcq, .noValue⟩, by simp, rfl, rfl⟩,
                    .inl ⟨(k [some (.of .nat old)]).2, by
                      have := hk0 [some (.of .nat old)]
                      rcases hk' : k [some (.of .nat old)] with ⟨fst, snd⟩
                      simp [hk'] at this; subst this; rfl⟩⟩
          · rcases hrest with ⟨v, hp⟩ | ⟨k0, hp, hk0⟩ | ⟨v, hp⟩ | ⟨d0, k0, hp, hk0⟩ | ⟨n, v, _, hp⟩ | hp
            · rw [hp] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC
              cases fg with
              | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
                cases rest
                cases fire with
                | load =>
                  obtain ⟨w, ew, hw, ha', he'⟩ := hWaitEx
                  apply common _ s.mem rfl rfl (.inr (.inl rfl))
                  · intro hbad; cases hbad
                  · intro _; exact ⟨w, ew, hw, ha', he'⟩
                  · right; right
                    refine ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩,
                      .inr (.inr (.inl ⟨(k [some (s.mem.cell tl01Smem)]).2, by
                        have := hk0 [some (s.mem.cell tl01Smem)]
                        rcases hk' : k [some (s.mem.cell tl01Smem)] with ⟨fst, snd⟩
                        simp [hk'] at this; subst this; rfl⟩))⟩
            · rw [hp] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC
              cases fg with
              | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
                cases rest
                cases fire with
                | store a' q m val =>
                  obtain ⟨w, ew, hw, ha', he'⟩ := hWaitEx
                  have hneBO : tl01Out ≠ tl01Bar := by decide
                  apply common _ (writes.put s.mem tl01Out val) rfl
                    (DistState.cell_putCell_ne _ hneBO.symm val) (.inr (.inr rfl))
                  · intro hbad; cases hbad
                  · intro hbad; cases hbad
                  · right; right
                    refine ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩,
                      .inr (.inr (.inr (.inr (.inl ⟨(k [none]).1, (k [none]).2, by rw [hk0], rfl⟩))))⟩
            · rw [hp] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC
        · rw [inv.otherPC a ha0 ha1 ha2] at atPC; cases atPC
  | @deliver pre post o b0 old hout hbound hcnt _ _ _ _ =>
    rcases inv.pendShape with hnil | ⟨st, hpend1, hnd⟩
    · simp [hnil] at hout
    · rw [hpend1] at hout
      obtain ⟨rfl, rfl, rfl⟩ : pre = [] ∧ o = ⟨role 0 1, tl01Tr, st, none⟩ ∧ post = [] := by
        cases pre with
        | nil => simp at hout; exact ⟨rfl, hout.1.symm, hout.2⟩
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hout
          have := congrArg List.length hout.2; simp at this
      simp only [tl01Tr, Option.some.injEq] at hbound; subst hbound
      have hnoB' : (¬ ∃ (i : Nat) (e : Emission), s.history[i]? = some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1) →
          ¬ ∃ (i : Nat) (e : Emission), (s.history ++ [.delivered (role 0 1) tl01Tr st])[i]? =
            some (Occurrence.issued (lane 0 1 128) e) ∧ e.event = Event.bump tl01Bump1 := by
        intro hno ⟨i, e, hi, he⟩
        rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
        · exact hno ⟨i, e, hi', he⟩
        · cases hbad
      refine ⟨?_, ?_, .inl rfl, ?_, ?_, ?_, inv.otherPC, ?_, ?_, ?_⟩
      · obtain ⟨d, b, hd, hb, hcell⟩ := inv.barVal
        have hdf : d = Bool.false := by
          by_cases hdt : d = Bool.true
          · exact (hnd (hd.mp hdt)).elim
          · exact Bool.eq_false_iff.mpr hdt
        subst hdf
        have hold : old = (if b then 1 else 0) := by
          have hr := hcnt rfl
          dsimp only [tl01TmaBump, Machine.count?] at hr
          rw [hcell, MemCell.readAs_of_same] at hr
          simp only [Option.some.injEq] at hr
          by_cases hbt : b = Bool.true
          · subst hbt; simp at hr ⊢; exact hr.symm
          · have hbf : b = Bool.false := Bool.eq_false_iff.mpr hbt
            subst hbf; simp at hr ⊢; exact hr.symm
        refine ⟨Bool.true, b, ?_, ?_, ?_⟩
        · constructor
          · intro _; exact ⟨s.history.length, st, by simp⟩
          · intro _; rfl
        · constructor
          · intro h'; obtain ⟨i, e, hi, he⟩ := hb.mp h'; exact ⟨i, e, list_getElem?_append_old hi, he⟩
          · intro ⟨i, e, hi, he⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · exact hb.mpr ⟨i, e, hi', he⟩
            · cases hbad
        · by_cases hbt : b = Bool.true <;>
            simp [hbt, deliverMemory, bumpMem, tl01Tr, tl01TmaBump, launch, writes,
              DistState.cell_putCell, SignalOp.apply, hold]
      · intro i j s1 s2 hi hj
        rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, _⟩
        · exact (hnd ⟨i, s1, hi'⟩).elim
        · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
          · exact (hnd ⟨j, s2, hj'⟩).elim
          · rfl
      · rcases inv.rolePC with ⟨v, _, hpe, _⟩ | ⟨k, _, _, hpe, _⟩ | ⟨n, v, hn, hp⟩ | hp
        · rw [hpend1] at hpe; cases hpe
        · rw [hpend1] at hpe; cases hpe
        · exact .inr (.inr (.inl ⟨n, v, hn, hp⟩))
        · exact .inr (.inr (.inr hp))
      · rcases inv.bumpPC with ⟨v, hp, hnb⟩ | ⟨k, hp, hk, hnb⟩ | ⟨n, v, hn, hp⟩ | hp
        · exact .inl ⟨v, hp, hnoB' hnb⟩
        · exact .inr (.inl ⟨k, hp, hk, hnoB' hnb⟩)
        · exact .inr (.inr (.inl ⟨n, v, hn, hp⟩))
        · exact .inr (.inr (.inr hp))
      · rcases inv.consPC with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hrest⟩
        · exact .inl h0
        · exact .inr (.inl h1)
        · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hrest⟩)
      · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.occShape x hx
        · right; right; left; exact ⟨st, rfl⟩
      · intro w e hw he
        rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, st', hiw, hi⟩ := inv.waitDeliv w e hw' he
          exact ⟨i, st', hiw, list_getElem?_append_old hi⟩
        · cases hbad
      · intro j e hj he
        rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadWait j e hj' he
          exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
        · cases hbad

private theorem tl01Inv_run {cs : Schedule} {f : Config PC}
    (run : Run (launch tl01Cut) ((launch tl01Cut).initial (init tl01Cut)) cs f) : TL01Inv f := by
  have go : ∀ {s u : Config PC} {cs' : Schedule},
      Run (launch tl01Cut) s cs' u → TL01Inv s → TL01Inv u := by
    intro s u cs' r
    induction r with
    | nil _ => exact id
    | cons mv _ ih => intro hi; exact ih (tl01Inv_step hi mv)
  exact go run tl01Inv_init

theorem tl01_drf : DRF (launch tl01Cut) (init tl01Cut) := by
  intro sched final run
  have inv := tl01Inv_run run
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, haccx, haccy, hw, hna, hnhb⟩
  have honlyBar : ∀ (u : Nat) (z : Occurrence), final.history[u]? = some z → z.onlyAddsTo (.word tl01Bar) := by
    intro u z hzu
    rcases inv.occShape z (List.mem_of_getElem? hzu) with ⟨a, rfl⟩ | ⟨e, rfl, _, he⟩ | ⟨st, rfl⟩ |
        ⟨e, rfl, _, he⟩ | ⟨e, rfl, _, he⟩
    · intro q _; simp
    · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo]
    · simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, tl01Tr, tl01TmaBump]
      refine ⟨fun b hb hbc => by simp at hb; subst hb; exact ⟨rfl, by decide⟩,
        fun q hq => by simp at hq; subst hq; decide⟩
    · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo, tl01Bump1, ctaRel]
    · rcases he with he | he | he
      · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo]
      · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo, AccessKind.writes]
      · simp only [Occurrence.onlyAddsTo, he, Event.onlyAddsTo]
        intro hbad; exact absurd hbad (by decide)
  have hsx := inv.occShape x (List.mem_of_getElem? hxi)
  have hsy := inv.occShape y (List.mem_of_getElem? hyj)
  have noSeg : ∀ a, ¬ Occurrence.access p (.segment a ∅ ∅) k m := by
    intro a h; cases k <;> cases m <;> simp [Occurrence.access] at h
  have noSeg' : ∀ a, ¬ Occurrence.access p (.segment a ∅ ∅) k' m' := by
    intro a h; cases k' <;> cases m' <;> simp [Occurrence.access] at h
  rcases hsx with ⟨a, rfl⟩ | ⟨ex, rfl, hactx, hex⟩ | ⟨stx, rfl⟩ | ⟨ex, rfl, hactx, hex⟩ | ⟨ex, rfl, hactx, hex⟩
  · exact noSeg a haccx
  · simp [Occurrence.access, hex, Event.accesses, tl01Tr] at haccx
  · -- x = delivered (role 0 1) tl01Tr stx: accesses (load tl01A plain), (store tl01Smem plain), (update tl01Bar ctaRel)
    simp [Occurrence.access, Event.accesses, tl01Tr, tl01TmaBump, Bump.accesses] at haccx
    rcases hsy with ⟨a, rfl⟩ | ⟨ey, rfl, _, hey⟩ | ⟨sty, rfl⟩ | ⟨ey, rfl, hacty, hey⟩ | ⟨ey, rfl, hacty, hey⟩
    · exact noSeg' a haccy
    · simp [Occurrence.access, hey, Event.accesses, tl01Tr] at haccy
    · have := inv.delivUnique i j stx sty hxi hyj; omega
    · simp only [Occurrence.access, hey, Event.accesses, tl01Bump1, Bump.accesses, List.mem_cons,
        List.not_mem_nil, or_false, Prod.mk.injEq] at haccy
      obtain ⟨rfl, rfl, rfl⟩ := haccy
      rcases haccx with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, _, rfl⟩
      · exact absurd hp (by decide)
      · exact absurd hp (by decide)
      · exact absurd (show Mode.AtomicFor (role 0 1) (lane 0 1 128) ctaRel ctaRel from ⟨by decide, by decide⟩)
          (by simpa [Occurrence.owner, hacty] using hna)
    · rcases hey with hey | hey | hey
      · simp only [Occurrence.access, hey, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccy
        obtain ⟨rfl, rfl, rfl⟩ := haccy
        rcases haccx with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, _, rfl⟩
        · exact absurd hp (by decide)
        · exact absurd hp (by decide)
        · exact absurd (show Mode.AtomicFor (role 0 1) (lane 0 0 0) ctaRel ctaAcq from ⟨by decide, by decide⟩)
            (by simpa [Occurrence.owner, hacty] using hna)
      · simp only [Occurrence.access, hey, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccy
        obtain ⟨rfl, rfl, rfl⟩ := haccy
        obtain ⟨w, ew, hwj, hgw, hactw, hew⟩ := inv.loadWait j ey hyj hey
        obtain ⟨i', st', hiw, hgi'⟩ := inv.waitDeliv w ew hgw hew
        have hii' : i = i' := inv.delivUnique i i' stx st' hxi hgi'
        subst hii'
        have hcnt : HB (launch tl01Cut) final.history tl01Smem i w := by
          apply CountingEdge.hb
          refine ⟨role 0 1, .complete tl01Tr, lane 0 0 0, .word tl01Bar, 64, ctaRel, .ge, 65, ctaAcq,
            hiw, ?_, rfl, ?_, .inl rfl, by simp [Counter.IsBarrier], fun u z _ _ hzu => honlyBar u z hzu,
            ⟨rfl, rfl, by decide, by decide⟩⟩
          · simp [hxi, Occurrence.event?]
          · simp [hgw, Occurrence.event?, hactw, hew]
        have hpo : HB (launch tl01Cut) final.history tl01Smem w j :=
          .single ⟨.issued (lane 0 0 0) ew, .issued (lane 0 0 0) ey, hgw, hyj, hwj,
            .inl ⟨lane 0 0 0, rfl, rfl⟩⟩
        exact hnhb (hcnt.trans hpo)
      · simp only [Occurrence.access, hey, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccy
        obtain ⟨rfl, rfl, rfl⟩ := haccy
        rcases haccx with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
  · -- x = bump tl01Bump1 on tl01Bar with ctaRel
    simp only [Occurrence.access, hex, Event.accesses, tl01Bump1, Bump.accesses, List.mem_cons,
      List.not_mem_nil, or_false, Prod.mk.injEq] at haccx
    obtain ⟨rfl, rfl, rfl⟩ := haccx
    rcases hsy with ⟨a, rfl⟩ | ⟨ey, rfl, _, hey⟩ | ⟨sty, rfl⟩ | ⟨ey, rfl, _, _⟩ | ⟨ey, rfl, hacty, hey⟩
    · exact noSeg' a haccy
    · simp [Occurrence.access, hey, Event.accesses, tl01Tr] at haccy
    · simp [Occurrence.access, Event.accesses, tl01Tr, tl01TmaBump, Bump.accesses] at haccy
      rcases haccy with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, _, rfl⟩
      · exact absurd hp (by decide)
      · exact absurd hp (by decide)
      · exact absurd (show Mode.AtomicFor (lane 0 1 128) (role 0 1) ctaRel ctaRel from ⟨by decide, by decide⟩)
          (by simpa [Occurrence.owner, hactx] using hna)
    · exact hnhb (.single ⟨.issued (lane 0 1 128) ex, .issued (lane 0 1 128) ey, hxi, hyj, hij,
        .inl ⟨lane 0 1 128, rfl, rfl⟩⟩)
    · rcases hey with hey | hey | hey
      · simp only [Occurrence.access, hey, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccy
        obtain ⟨_, _, rfl⟩ := haccy
        exact absurd (show Mode.AtomicFor (lane 0 1 128) (lane 0 0 0) ctaRel ctaAcq from ⟨by decide, by decide⟩)
          (by simpa [Occurrence.owner, hactx, hacty] using hna)
      · simp only [Occurrence.access, hey, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccy
        exact absurd haccy.2.1 (by decide)
      · simp only [Occurrence.access, hey, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccy
        exact absurd haccy.2.1 (by decide)
  · -- x = lane 0 0 0 (wait | load | store)
    rcases hsy with ⟨a, rfl⟩ | ⟨ey, rfl, _, hey⟩ | ⟨sty, rfl⟩ | ⟨ey, rfl, hacty, hey⟩ | ⟨ey, rfl, _, _⟩
    · exact noSeg' a haccy
    · simp [Occurrence.access, hey, Event.accesses, tl01Tr] at haccy
    · -- y = delivered (role 0 1) tl01Tr sty; only wait (atomic) or load (impossible since load > wait > deliv) can share addr
      simp [Occurrence.access, Event.accesses, tl01Tr, tl01TmaBump, Bump.accesses] at haccy
      rcases hex with hex | hex | hex
      · simp only [Occurrence.access, hex, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccx
        obtain ⟨rfl, rfl, rfl⟩ := haccx
        rcases haccy with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, _, rfl⟩
        · exact absurd hp (by decide)
        · exact absurd hp (by decide)
        · exact absurd (show Mode.AtomicFor (lane 0 0 0) (role 0 1) ctaAcq ctaRel from ⟨by decide, by decide⟩)
            (by simpa [Occurrence.owner, hactx] using hna)
      · simp only [Occurrence.access, hex, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccx
        obtain ⟨rfl, rfl, rfl⟩ := haccx
        obtain ⟨w, ew, hwi, hgw, _, hew⟩ := inv.loadWait i ex hxi hex
        obtain ⟨j', st', hjw, hgj'⟩ := inv.waitDeliv w ew hgw hew
        have hjj' : j = j' := inv.delivUnique j j' sty st' hyj hgj'
        omega
      · simp only [Occurrence.access, hex, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccx
        obtain ⟨rfl, rfl, rfl⟩ := haccx
        rcases haccy with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
    · -- y = lane 0 1 128 bump on tl01Bar
      simp only [Occurrence.access, hey, Event.accesses, tl01Bump1, Bump.accesses, List.mem_cons,
        List.not_mem_nil, or_false, Prod.mk.injEq] at haccy
      obtain ⟨rfl, rfl, rfl⟩ := haccy
      rcases hex with hex | hex | hex
      · simp only [Occurrence.access, hex, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccx
        obtain ⟨_, _, rfl⟩ := haccx
        exact absurd (show Mode.AtomicFor (lane 0 0 0) (lane 0 1 128) ctaAcq ctaRel from ⟨by decide, by decide⟩)
          (by simpa [Occurrence.owner, hactx, hacty] using hna)
      · simp only [Occurrence.access, hex, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccx
        exact absurd haccx.2.1 (by decide)
      · simp only [Occurrence.access, hex, Event.accesses, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at haccx
        exact absurd haccx.2.1 (by decide)
    · -- both lane 0 0 0 → PO
      exact hnhb (.single ⟨.issued (lane 0 0 0) ex, .issued (lane 0 0 0) ey, hxi, hyj, hij,
        .inl ⟨lane 0 0 0, rfl, rfl⟩⟩)

theorem tl01_completes : Completes (launch tl01Cut) (init tl01Cut) :=
  completes_of_findRun tl01Cut 20 tl01_drf (by decide +kernel)

theorem tl01_report :
    (explore (explorer tl01Cut) (init tl01Cut) [("out", tl01Out)] 20 Bool.true).truncated = Bool.false ∧
    (explore (explorer tl01Cut) (init tl01Cut) [("out", tl01Out)] 20 Bool.true).finals =
      [[("out", some 42)]] := by decide +kernel

theorem tl01_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch tl01Cut) ((launch tl01Cut).initial (init tl01Cut)) cs f) (fin : Complete f) :
    (f.mem.cell tl01Out).readAs .nat = some 42 := by
  have h := final_of_reduced tl01Cut [("out", tl01Out)] 20 [("out", some 42)] tl01_report run fin
  simpa [observe] using h

theorem tl01_no_stale :
    ¬ ∃ cs f, Run (launch tl01Cut) ((launch tl01Cut).initial (init tl01Cut)) cs f ∧
      Complete f ∧ (f.mem.cell tl01Out).readAs .nat = some 0 := by
  rintro ⟨cs, f, run, fin, h0⟩
  have h42 := tl01_outcome run fin
  rw [h42] at h0; cases h0

/-! ### TL-02: Warp-specialized handover with missing consumer `mbarrier_wait_parity` (FAIL, Q) -/

def tl02Cut : Cut where
  scripts := [
    (lane 0 1 128, [put tl01Smem 42, bumpWord tl01Bar ctaRel .add 1]),
    (lane 0 0 0, readOut tl01Smem tl01Out)
  ]
  initial := [(tl01Smem, 0), (tl01Bar, 0), (tl01Out, 0)]

theorem tl02_not_drf :
    (∃ sched final, Run (launch tl02Cut) ((launch tl02Cut).initial (init tl02Cut)) sched final ∧
      DataRace (launch tl02Cut) final.history) ∧ ¬ DRF (launch tl02Cut) (init tl02Cut) :=
  not_drf_of_findRun tl02Cut 16 (by decide +kernel)

theorem tl02_stale_reachable :
    ∃ sched final, Run (launch tl02Cut) ((launch tl02Cut).initial (init tl02Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tl01Out).readAs .nat = some 0 := by
  obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun tl02Cut 16
    (fun f => (f.mem.cell tl01Out).readAs .nat == some 0) (by decide +kernel)
  exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩

/-! ### TL-03: Warp-specialized handover with missing producer `mbarrier_arrive` (FAIL, R(A19)) -/

def tl03Cut : Cut where
  scripts := [
    (lane 0 1 128, [put tl01Smem 42]),
    (lane 0 1 129, [bumpWord tl01Bar ctaRel .add 1]),
    (lane 0 0 0, [poll tl01Bar ctaAcq .ge 1] ++ readOut tl01Smem tl01Out)
  ]
  initial := [(tl01Smem, 0), (tl01Bar, 0), (tl01Out, 0)]

theorem tl03_not_drf :
    (∃ sched final, Run (launch tl03Cut) ((launch tl03Cut).initial (init tl03Cut)) sched final ∧
      DataRace (launch tl03Cut) final.history) ∧ ¬ DRF (launch tl03Cut) (init tl03Cut) :=
  not_drf_of_findRun tl03Cut 20 (by decide +kernel)

theorem tl03_stale_reachable :
    ∃ sched final, Run (launch tl03Cut) ((launch tl03Cut).initial (init tl03Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tl01Out).readAs .nat = some 0 := by
  obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun tl03Cut 20
    (fun f => (f.mem.cell tl01Out).readAs .nat == some 0) (by decide +kernel)
  exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩

/-! ### TL-04: `T.Pipelined` 2-stage double-buffered handover across 3 iterations (PASS, R(A19)) -/

def tl04Smem0 : Addr := sAddr "smem" 0
def tl04Smem1 : Addr := sAddr "smem" 1
def tl04Full0 : Addr := bAddr 0
def tl04Full1 : Addr := bAddr 1
def tl04Empty0 : Addr := bAddr 2
def tl04Out0 : Addr := gAddr 0 "out" 0
def tl04Out1 : Addr := gAddr 0 "out" 1
def tl04Out2 : Addr := gAddr 0 "out" 2
def tl04Prod : Agent := lane 0 1 128
def tl04Cons : Agent := lane 0 0 0

def tl04Cut : Cut where
  scripts := [
    (tl04Prod, [
      put tl04Smem0 11, bumpWord tl04Full0 ctaRel .add 1,
      put tl04Smem1 22, bumpWord tl04Full1 ctaRel .add 1,
      poll tl04Empty0 ctaAcq .ge 1,
      put tl04Smem0 33, bumpWord tl04Full0 ctaRel .add 1
    ]),
    (tl04Cons, [
      poll tl04Full0 ctaAcq .ge 1, load tl04Smem0, save tl04Out0, bumpWord tl04Empty0 ctaRel .add 1,
      poll tl04Full1 ctaAcq .ge 1, load tl04Smem1, save tl04Out1,
      poll tl04Full0 ctaAcq .ge 2, load tl04Smem0, save tl04Out2
    ])
  ]
  initial := [(tl04Smem0, 0), (tl04Smem1, 0), (tl04Full0, 0), (tl04Full1, 0), (tl04Empty0, 0),
              (tl04Out0, 0), (tl04Out1, 0), (tl04Out2, 0)]

private def tl04ProdEvents : List Event := [
  .access .store tl04Smem0 .plain, .bump ⟨.word tl04Full0, .add, 1, ctaRel⟩,
  .access .store tl04Smem1 .plain, .bump ⟨.word tl04Full1, .add, 1, ctaRel⟩,
  .wait (.word tl04Empty0) .ge 1 ctaAcq,
  .access .store tl04Smem0 .plain, .bump ⟨.word tl04Full0, .add, 1, ctaRel⟩
]

private def tl04ConsEvents : List Event := [
  .wait (.word tl04Full0) .ge 1 ctaAcq, .access .load tl04Smem0 .plain,
  .access .store tl04Out0 .plain, .bump ⟨.word tl04Empty0, .add, 1, ctaRel⟩,
  .wait (.word tl04Full1) .ge 1 ctaAcq, .access .load tl04Smem1 .plain,
  .access .store tl04Out1 .plain,
  .wait (.word tl04Full0) .ge 2 ctaAcq, .access .load tl04Smem0 .plain,
  .access .store tl04Out2 .plain
]

private def tl04FE : FixedEvents tl04Cut where
  events a := if a = tl04Prod then tl04ProdEvents else if a = tl04Cons then tl04ConsEvents else []
  tracked := [.word tl04Full0, .word tl04Full1, .word tl04Empty0]
  trackedInitZero p hp := by
    simp only [List.mem_cons, List.not_mem_nil, or_false, Counter.word.injEq] at hp
    rcases hp with rfl | rfl | rfl <;> rfl
  trackedOnlyAdd1 a ev hev c hc := by
    by_cases hp : a = tl04Prod
    · subst hp
      simp only [↓reduceIte, tl04ProdEvents, List.mem_cons, List.not_mem_nil, or_false] at hev
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hev with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        rcases hc with rfl | rfl | rfl <;>
        refine ⟨fun b hbm hbc => ?_, fun p k m hceq hacc hwr => ?_⟩ <;>
        (try simp [Event.bump?] at hbm; try subst hbm) <;>
        (try simp [Event.accesses, Bump.accesses] at hacc; try obtain ⟨rfl, rfl, rfl⟩ := hacc) <;>
        simp [AccessKind.writes, tl04Smem0, tl04Smem1, tl04Full0, tl04Full1, tl04Empty0, sAddr, bAddr] at *
    · by_cases hco : a = tl04Cons
      · subst hco
        simp only [hp, ↓reduceIte, tl04ConsEvents, List.mem_cons, List.not_mem_nil, or_false] at hev
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
        rcases hev with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          rcases hc with rfl | rfl | rfl <;>
          refine ⟨fun b hbm hbc => ?_, fun p k m hceq hacc hwr => ?_⟩ <;>
          (try simp [Event.bump?] at hbm; try subst hbm) <;>
          (try simp [Event.accesses, Bump.accesses] at hacc; try obtain ⟨rfl, rfl, rfl⟩ := hacc) <;>
          simp [AccessKind.writes, tl04Full0, tl04Full1, tl04Empty0, tl04Out0, tl04Out1,
            tl04Out2, bAddr, gAddr] at *
      · simp [hp, hco] at hev
  matchScript a pc σ := by
    by_cases hp : a = tl04Prod
    · subst hp
      have hlu : tl04Cut.scripts.lookup tl04Prod = some [
          put tl04Smem0 11, bumpWord tl04Full0 ctaRel .add 1,
          put tl04Smem1 22, bumpWord tl04Full1 ctaRel .add 1,
          poll tl04Empty0 ctaAcq .ge 1,
          put tl04Smem0 33, bumpWord tl04Full0 ctaRel .add 1] := rfl
      simp only [launch, hlu, Option.getD_some, ↓reduceIte, tl04ProdEvents]
      rcases pc with ⟨n, v⟩
      match n with
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 => simp [put, bumpWord, poll, issue]
      | n + 7 => simp
    · by_cases hco : a = tl04Cons
      · subst hco
        have hlu : tl04Cut.scripts.lookup tl04Cons = some [
            poll tl04Full0 ctaAcq .ge 1, load tl04Smem0, save tl04Out0, bumpWord tl04Empty0 ctaRel .add 1,
            poll tl04Full1 ctaAcq .ge 1, load tl04Smem1, save tl04Out1,
            poll tl04Full0 ctaAcq .ge 2, load tl04Smem0, save tl04Out2] := rfl
        simp only [launch, hlu, Option.getD_some, hp, ↓reduceIte, tl04ConsEvents]
        rcases pc with ⟨n, v⟩
        match n with
        | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 => simp [poll, load, save, bumpWord, issue]
        | n + 10 => simp
      · have hlu : tl04Cut.scripts.lookup a = none := by
          simp [tl04Cut, List.lookup, beq_false_of_ne hp, beq_false_of_ne hco]
        simp [launch, hlu, hp, hco]

private theorem tl04_onlyAddsTo {f : Config PC} (inv : FixedInv tl04Cut tl04FE f)
    {c : Counter} (hc : c ∈ tl04FE.tracked) (k : Nat) (x : Occurrence) (hk : f.history[k]? = some x) :
    x.onlyAddsTo c := by
  cases x with
  | segment a r w =>
    obtain ⟨_, hw⟩ := inv.emptySegs _ (List.mem_of_getElem? hk) a r w rfl
    subst hw; intro q _; simp
  | delivered a tr s => exact absurd rfl (inv.noDelivered _ (List.mem_of_getElem? hk) a tr s)
  | issued a e =>
    have hmem := issuedByIdx_at_mem hk
    obtain ⟨idx, hidx⟩ := List.mem_iff_getElem?.mp hmem
    obtain ⟨n, _, hpref⟩ := inv.prefix_events a
    have hmap : ((issuedByIdx a f.history).map Prod.snd)[idx]? = some e.event := by
      simp [List.getElem?_map, hidx]
    rw [hpref] at hmap
    have hevIn : e.event ∈ tl04FE.events a := List.mem_of_mem_take (List.mem_of_getElem? hmap)
    have htr := tl04FE.trackedOnlyAdd1 a e.event hevIn c hc
    cases ev : e.event with
    | access ka q m =>
      simp only [Occurrence.onlyAddsTo, ev, Event.onlyAddsTo]
      intro hceq
      by_cases hwr : ka.writes = Bool.true
      · have ⟨m', bad⟩ := htr.2 q ka m hceq (by simp [ev, Event.accesses]) hwr
        rw [ev] at bad; cases bad
      · exact Bool.eq_false_iff.mpr hwr
    | bump b =>
      simp only [Occurrence.onlyAddsTo, ev, Event.onlyAddsTo]
      intro hceq
      obtain ⟨hop, _⟩ := htr.1 b (by simp [ev, Event.bump?]) hceq
      refine ⟨hop, ?_⟩
      -- Every bump in tl04FE uses ctaRel ≠ .plain
      by_cases hp : a = tl04Prod
      · subst hp
        simp only [tl04FE, ↓reduceIte, tl04ProdEvents, List.mem_cons, List.not_mem_nil, or_false] at hevIn
        rcases hevIn with h | h | h | h | h | h | h <;> rw [h] at ev <;> cases ev <;> decide
      · by_cases hco : a = tl04Cons
        · subst hco
          simp only [tl04FE, hp, ↓reduceIte, tl04ConsEvents, List.mem_cons, List.not_mem_nil, or_false] at hevIn
          (rcases hevIn with h | h | h | h | h | h | h | h | h | h <;> rw [h] at ev <;> cases ev); decide
        · simp [tl04FE, hp, hco] at hevIn
    | fence _ | wait _ _ _ _ | initiate _ =>
      simp [Occurrence.onlyAddsTo, ev, Event.onlyAddsTo]
    | complete _ =>
      by_cases hp : a = tl04Prod
      · subst hp; simp only [tl04FE, ↓reduceIte, tl04ProdEvents, List.mem_cons, List.not_mem_nil, or_false] at hevIn
        rcases hevIn with h | h | h | h | h | h | h <;> rw [h] at ev <;> cases ev
      · by_cases hco : a = tl04Cons
        · subst hco; simp only [tl04FE, hp, ↓reduceIte, tl04ConsEvents, List.mem_cons, List.not_mem_nil, or_false] at hevIn
          rcases hevIn with h | h | h | h | h | h | h | h | h | h <;> rw [h] at ev <;> cases ev
        · simp [tl04FE, hp, hco] at hevIn

private theorem tl04_counting_hb {f : Config PC} (inv : FixedInv tl04Cut tl04FE f)
    {bAddrW p : Addr} {a b : Agent} {n i j : Nat}
    (hc : Counter.word bAddrW ∈ tl04FE.tracked)
    (hlt : i < j)
    (hi : (f.history[i]? >>= Occurrence.event?) = some (a, .bump ⟨.word bAddrW, .add, 1, ctaRel⟩))
    (hj : (f.history[j]? >>= Occurrence.event?) = some (b, .wait (.word bAddrW) .ge n ctaAcq))
    (hcov : Scope.cta.covers a b) :
    HB (launch tl04Cut) f.history p i j := by
  apply CountingEdge.hb
  refine ⟨a, .bump ⟨.word bAddrW, .add, 1, ctaRel⟩, b, .word bAddrW, 1, ctaRel, .ge, n, ctaAcq,
    hlt, hi, rfl, hj, .inl rfl, by simp [Counter.IsBarrier], ?_, ?_⟩
  · intro k x _ _ hkx
    exact tl04_onlyAddsTo inv hc k x hkx
  · exact ⟨rfl, rfl, hcov, hcov⟩

theorem tl04_drf : DRF (launch tl04Cut) (init tl04Cut) := by
  intro sched final run
  have inv := fixedInv_run tl04Cut tl04FE run
  have hcovPC : Scope.cta.covers tl04Prod tl04Cons := by decide
  have hcovCP : Scope.cta.covers tl04Cons tl04Prod := by decide
  have hPCne : tl04Prod ≠ tl04Cons := by decide
  -- Helper: given bump at index k in f.history, identify its agent and stepIdx
  have classifyBump : ∀ (k : Nat) (x : Occurrence) (ag : Agent) (ev : Event) (bm : Bump),
      final.history[k]? = some x → x.event? = some (ag, ev) →
      ev.bump? = some bm →
      ∃ (stepIdx : Nat) (em : Emission), x = .issued ag em ∧ (issuedByIdx ag final.history)[stepIdx]? = some (k, ev) ∧
        (tl04FE.events ag)[stepIdx]? = some ev := by
    intro k x ag ev bm hgk hxe _
    cases x with
    | segment => simp [Occurrence.event?] at hxe
    | delivered a' tr s => exact absurd rfl (inv.noDelivered _ (List.mem_of_getElem? hgk) a' tr s)
    | issued p' em =>
      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxe
      have hact := inv.actorsMatch _ (List.mem_of_getElem? hgk) p' em rfl
      rw [hact] at hxe; obtain ⟨hpa, hevE⟩ := hxe; subst hpa; subst hevE
      obtain ⟨stepIdx, hstep⟩ := List.mem_iff_getElem?.mp (issuedByIdx_at_mem hgk)
      obtain ⟨n, _, hpref⟩ := inv.prefix_events p'
      have hmap : ((issuedByIdx p' final.history).map Prod.snd)[stepIdx]? = some em.event := by
        simp [List.getElem?_map, hstep]
      rw [hpref] at hmap
      have hlt : stepIdx < n := by have := (List.getElem?_eq_some_iff.mp hmap).1; simp at this; omega
      rw [List.getElem?_take_of_lt hlt] at hmap
      exact ⟨stepIdx, em, rfl, hstep, hmap⟩
  -- Key causal bridge lemmas on `final.history`:
  -- (A) If Cons reaches step 0 (`wait full0 ge 1`) at `w0`, then Prod step 1 (`bump full0`) occurred at `b0 < w0` with HB.
  have full0_1 : ∀ w0, (issuedByIdx tl04Cons final.history)[0]? = some (w0, .wait (.word tl04Full0) .ge 1 ctaAcq) →
      ∀ p, ∃ b0, (issuedByIdx tl04Prod final.history)[1]? = some (b0, .bump ⟨.word tl04Full0, .add, 1, ctaRel⟩) ∧
        HB (launch tl04Cut) final.history p b0 w0 := by
    intro w0 hw0 p
    obtain ⟨emW, hgw0, hevW⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hw0)
    have hactW := inv.actorsMatch _ (List.mem_of_getElem? hgw0) _ _ rfl
    have hevAtW : (final.history[w0]? >>= Occurrence.event?) = some (tl04Cons, .wait (.word tl04Full0) .ge 1 ctaAcq) := by
      simp [hgw0, Occurrence.event?, hactW, hevW]
    have hpos : 0 < addCount (.word tl04Full0) (final.history.take w0) :=
      inv.waitBounds w0 tl04Cons (.word tl04Full0) .ge 1 ctaAcq (by simp [tl04FE]) hevAtW
    obtain ⟨kb, xb, agb, evb, bm, hkbw, hgkb, hxeb, hbmb, hbc, _, _⟩ :=
      exists_bump_before_of_addCount_pos hpos
    obtain ⟨sb, emb, rfl, hstepb, hfeB⟩ := classifyBump kb xb agb evb bm hgkb hxeb hbmb
    by_cases hP : agb = tl04Prod
    · subst hP
      have hsb : sb = 1 ∨ sb = 6 := by
        simp only [tl04FE, ↓reduceIte, tl04ProdEvents] at hfeB
        match sb with
        | 0 | 2 | 3 | 4 | 5 => simp at hfeB; subst hfeB; simp [Event.bump?] at hbmb; try (subst hbmb; simp [tl04Full0, tl04Full1, bAddr] at hbc)
        | 1 => exact .inl rfl
        | 6 => exact .inr rfl
        | sb + 7 => simp at hfeB
      rcases hsb with rfl | rfl
      · simp only [tl04FE, ↓reduceIte, tl04ProdEvents, List.getElem?_cons_succ, List.getElem?_cons_zero,
          Option.some.injEq] at hfeB; subst hfeB
        exact ⟨kb, hstepb, tl04_counting_hb inv (by simp [tl04FE]) hkbw
          (by simp [hgkb, hxeb]) hevAtW hcovPC⟩
      · simp only [tl04FE, ↓reduceIte, tl04ProdEvents, List.getElem?_cons_succ, List.getElem?_cons_zero,
          Option.some.injEq] at hfeB; subst hfeB
        obtain ⟨b0, e0, hb0, hfe0, hb0lt, hpo0⟩ := inv.earlier_step (k1 := 1) (by decide) hstepb
        simp only [tl04FE, ↓reduceIte, tl04ProdEvents, List.getElem?_cons_succ, List.getElem?_cons_zero,
          Option.some.injEq] at hfe0; subst hfe0
        exact ⟨b0, hb0, (hpo0 p).trans (tl04_counting_hb inv (by simp [tl04FE]) hkbw
          (by simp [hgkb, hxeb]) hevAtW hcovPC)⟩
    · by_cases hC : agb = tl04Cons
      · subst hC
        simp only [tl04FE, hP, ↓reduceIte, tl04ConsEvents] at hfeB
        match sb with
        | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 =>
          simp at hfeB; subst hfeB; simp [Event.bump?] at hbmb; try (subst hbmb; simp [tl04Full0, tl04Empty0, bAddr] at hbc)
        | sb + 10 => simp at hfeB
      · simp [tl04FE, hP, hC] at hfeB
  -- (B) If Prod reaches step 4 (`wait empty0 ge 1`) at `we`, then Cons step 3 (`bump empty0`) occurred at `be < we` with HB.
  have empty0_1 : ∀ we, (issuedByIdx tl04Prod final.history)[4]? = some (we, .wait (.word tl04Empty0) .ge 1 ctaAcq) →
      ∀ p, ∃ be, (issuedByIdx tl04Cons final.history)[3]? = some (be, .bump ⟨.word tl04Empty0, .add, 1, ctaRel⟩) ∧
        HB (launch tl04Cut) final.history p be we := by
    intro we hwe p
    obtain ⟨emW, hgwe, hevW⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hwe)
    have hactW := inv.actorsMatch _ (List.mem_of_getElem? hgwe) _ _ rfl
    have hevAtW : (final.history[we]? >>= Occurrence.event?) = some (tl04Prod, .wait (.word tl04Empty0) .ge 1 ctaAcq) := by
      simp [hgwe, Occurrence.event?, hactW, hevW]
    have hpos : 0 < addCount (.word tl04Empty0) (final.history.take we) :=
      inv.waitBounds we tl04Prod (.word tl04Empty0) .ge 1 ctaAcq (by simp [tl04FE]) hevAtW
    obtain ⟨kb, xb, agb, evb, bm, hkbw, hgkb, hxeb, hbmb, hbc, _, _⟩ :=
      exists_bump_before_of_addCount_pos hpos
    obtain ⟨sb, emb, rfl, hstepb, hfeB⟩ := classifyBump kb xb agb evb bm hgkb hxeb hbmb
    by_cases hP : agb = tl04Prod
    · subst hP
      simp only [tl04FE, ↓reduceIte, tl04ProdEvents] at hfeB
      match sb with
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 =>
        simp at hfeB; subst hfeB; simp [Event.bump?] at hbmb; try (subst hbmb; simp [tl04Full0, tl04Full1, tl04Empty0, bAddr] at hbc)
      | sb + 7 => simp at hfeB
    · by_cases hC : agb = tl04Cons
      · subst hC
        have hsb : sb = 3 := by
          simp only [tl04FE, hP, ↓reduceIte, tl04ConsEvents] at hfeB
          match sb with
          | 0 | 1 | 2 | 4 | 5 | 6 | 7 | 8 | 9 =>
            simp at hfeB; subst hfeB; simp [Event.bump?] at hbmb
          | 3 => rfl
          | sb + 10 => simp at hfeB
        subst hsb
        simp only [tl04FE, hP, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_succ,
          List.getElem?_cons_zero, Option.some.injEq] at hfeB; subst hfeB
        exact ⟨kb, hstepb, tl04_counting_hb inv (by simp [tl04FE]) hkbw
          (by simp [hgkb, hxeb]) hevAtW hcovCP⟩
      · simp [tl04FE, hP, hC] at hfeB
  -- (C) If Cons reaches step 4 (`wait full1 ge 1`) at `wf1`, then Prod step 3 (`bump full1`) occurred at `bf1 < wf1` with HB.
  have full1_1 : ∀ wf1, (issuedByIdx tl04Cons final.history)[4]? = some (wf1, .wait (.word tl04Full1) .ge 1 ctaAcq) →
      ∀ p, ∃ bf1, (issuedByIdx tl04Prod final.history)[3]? = some (bf1, .bump ⟨.word tl04Full1, .add, 1, ctaRel⟩) ∧
        HB (launch tl04Cut) final.history p bf1 wf1 := by
    intro wf1 hwf1 p
    obtain ⟨emW, hgwf, hevW⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hwf1)
    have hactW := inv.actorsMatch _ (List.mem_of_getElem? hgwf) _ _ rfl
    have hevAtW : (final.history[wf1]? >>= Occurrence.event?) = some (tl04Cons, .wait (.word tl04Full1) .ge 1 ctaAcq) := by
      simp [hgwf, Occurrence.event?, hactW, hevW]
    have hpos : 0 < addCount (.word tl04Full1) (final.history.take wf1) :=
      inv.waitBounds wf1 tl04Cons (.word tl04Full1) .ge 1 ctaAcq (by simp [tl04FE]) hevAtW
    obtain ⟨kb, xb, agb, evb, bm, hkbw, hgkb, hxeb, hbmb, hbc, _, _⟩ :=
      exists_bump_before_of_addCount_pos hpos
    obtain ⟨sb, emb, rfl, hstepb, hfeB⟩ := classifyBump kb xb agb evb bm hgkb hxeb hbmb
    by_cases hP : agb = tl04Prod
    · subst hP
      have hsb : sb = 3 := by
        simp only [tl04FE, ↓reduceIte, tl04ProdEvents] at hfeB
        match sb with
        | 0 | 1 | 2 | 4 | 5 | 6 =>
          simp at hfeB; subst hfeB; simp [Event.bump?] at hbmb; try (subst hbmb; simp [tl04Full0, tl04Full1, bAddr] at hbc)
        | 3 => rfl
        | sb + 7 => simp at hfeB
      subst hsb
      simp only [tl04FE, ↓reduceIte, tl04ProdEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfeB; subst hfeB
      exact ⟨kb, hstepb, tl04_counting_hb inv (by simp [tl04FE]) hkbw
        (by simp [hgkb, hxeb]) hevAtW hcovPC⟩
    · by_cases hC : agb = tl04Cons
      · subst hC
        simp only [tl04FE, hP, ↓reduceIte, tl04ConsEvents] at hfeB
        match sb with
        | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 =>
          simp at hfeB; subst hfeB; simp [Event.bump?] at hbmb; try (subst hbmb; simp [tl04Full1, tl04Empty0, bAddr] at hbc)
        | sb + 10 => simp at hfeB
      · simp [tl04FE, hP, hC] at hfeB
  -- (D) If Cons reaches step 7 (`wait full0 ge 2`) at `w2`, then Prod step 6 (`bump full0`) occurred at `b2 < w2` with HB.
  have full0_2 : ∀ w2, (issuedByIdx tl04Cons final.history)[7]? = some (w2, .wait (.word tl04Full0) .ge 2 ctaAcq) →
      ∀ p, ∃ b2, (issuedByIdx tl04Prod final.history)[6]? = some (b2, .bump ⟨.word tl04Full0, .add, 1, ctaRel⟩) ∧
        HB (launch tl04Cut) final.history p b2 w2 := by
    intro w2 hw2 p
    obtain ⟨emW, hgw2, hevW⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hw2)
    have hactW := inv.actorsMatch _ (List.mem_of_getElem? hgw2) _ _ rfl
    have hevAtW : (final.history[w2]? >>= Occurrence.event?) = some (tl04Cons, .wait (.word tl04Full0) .ge 2 ctaAcq) := by
      simp [hgw2, Occurrence.event?, hactW, hevW]
    have h2 : 2 ≤ addCount (.word tl04Full0) (final.history.take w2) :=
      inv.waitBounds w2 tl04Cons (.word tl04Full0) .ge 2 ctaAcq (by simp [tl04FE]) hevAtW
    obtain ⟨k1, k2, x1, x2, ag1, ag2, ev1, ev2, b1, b2, hk12, hk2w,
      hg1, he1, hbm1, hbc1, _, _, hg2, he2, hbm2, hbc2, _, _⟩ := exists_two_bumps_before h2
    obtain ⟨s1, _, rfl, hst1, hfe1⟩ := classifyBump k1 x1 ag1 ev1 b1 hg1 he1 hbm1
    obtain ⟨s2, _, rfl, hst2, hfe2⟩ := classifyBump k2 x2 ag2 ev2 b2 hg2 he2 hbm2
    have onlyP16 : ∀ ag s ev bm, (tl04FE.events ag)[s]? = some ev → ev.bump? = some bm →
        bm.counter = .word tl04Full0 → ag = tl04Prod ∧ (s = 1 ∨ s = 6) ∧ ev = .bump ⟨.word tl04Full0, .add, 1, ctaRel⟩ := by
      intro ag s ev bm hfe hbm hbc
      by_cases hP : ag = tl04Prod
      · subst hP
        simp only [tl04FE, ↓reduceIte, tl04ProdEvents] at hfe
        match s with
        | 0 | 2 | 3 | 4 | 5 => simp at hfe; subst hfe; simp [Event.bump?] at hbm; try (subst hbm; simp [tl04Full0, tl04Full1, bAddr] at hbc)
        | 1 => simp at hfe; exact ⟨rfl, .inl rfl, hfe.symm⟩
        | 6 => simp at hfe; exact ⟨rfl, .inr rfl, hfe.symm⟩
        | s + 7 => simp at hfe
      · by_cases hC : ag = tl04Cons
        · subst hC
          simp only [tl04FE, hP, ↓reduceIte, tl04ConsEvents] at hfe
          match s with
          | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 =>
            simp at hfe; subst hfe; simp [Event.bump?] at hbm; try (subst hbm; simp [tl04Full0, tl04Empty0, bAddr] at hbc)
          | s + 10 => simp at hfe
        · simp [tl04FE, hP, hC] at hfe
    obtain ⟨rfl, hs1, rfl⟩ := onlyP16 ag1 s1 ev1 b1 hfe1 hbm1 hbc1
    obtain ⟨rfl, hs2, rfl⟩ := onlyP16 ag2 s2 ev2 b2 hfe2 hbm2 hbc2
    rcases hs1 with rfl | rfl <;> rcases hs2 with rfl | rfl
    · rw [hst1] at hst2; cases hst2; omega
    · exact ⟨k2, hst2, tl04_counting_hb inv (by simp [tl04FE]) hk2w (by simp [hg2, he2]) hevAtW hcovPC⟩
    · have := issuedByIdx_sorted (by decide : 1 < 6) hst2 hst1; omega
    · rw [hst1] at hst2; cases hst2; omega
  -- Now refute any DataRace by case analysis on the two accessing steps.
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, haccx, haccy, hw, hna, hnhb⟩
  obtain ⟨ax, ex, sx, rfl, hactx, hstx, hfex, hmemx⟩ := inv.access_step hxi haccx
  obtain ⟨ay, ey, sy, rfl, hacty, hsty, hfey, hmemy⟩ := inv.access_step hyj haccy
  by_cases hsame : ax = ay
  · subst hsame
    exact hnhb (inv.po_of_lt hij (List.mem_of_getElem? hstx) (List.mem_of_getElem? hsty) p)
  -- Different agents: one is Prod and the other is Cons.
  have onlyPC : ∀ (a : Agent) (s : Nat) (ev : Event), (tl04FE.events a)[s]? = some ev → a = tl04Prod ∨ a = tl04Cons := by
    intro a s ev hfe
    by_cases hP : a = tl04Prod
    · exact .inl hP
    · by_cases hC : a = tl04Cons
      · exact .inr hC
      · simp [tl04FE, hP, hC] at hfe
  have hax := onlyPC ax sx ex.event hfex
  have hay := onlyPC ay sy ey.event hfey
  -- Helper for extracting step equality
  have hStepUniq : ∀ {ag : Agent} {s i1 i2 : Nat} {e1 e2 : Event},
      (issuedByIdx ag final.history)[s]? = some (i1, e1) →
      (issuedByIdx ag final.history)[s]? = some (i2, e2) → i1 = i2 := by
    intro ag s i1 i2 e1 e2 h1 h2; rw [h1] at h2; cases h2; rfl
  rcases hax with rfl | rfl <;> rcases hay with rfl | rfl
  · exact absurd rfl hsame
  · -- ax = Prod, ay = Cons, i < j
    simp only [tl04FE, ↓reduceIte, tl04ProdEvents] at hfex
    simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents] at hfey
    match sx, sy with
    | 0, 1 =>
      -- Prod writes smem0 (ko=0) → bump full0 → wait full0 ge 1 → Cons loads smem0 (ko=0)
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨w0, ew0, hw0, hfew0, _, hpow⟩ := inv.earlier_step (k1 := 0) (by decide) hsty
      simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_zero,
        Option.some.injEq] at hfew0; subst hfew0
      obtain ⟨b0, hb0, hcb⟩ := full0_1 w0 hw0 tl04Smem0
      obtain ⟨i0, ei0, hi0, hfei0, _, hpoi⟩ := inv.earlier_step (k1 := 0) (by decide) hb0
      have hiEq := hStepUniq hstx hi0; subst hiEq
      exact hnhb (((hpoi tl04Smem0).trans hcb).trans (hpow tl04Smem0))
    | 0, 8 =>
      -- Prod writes smem0 (ko=0) → ... → Prod bump full0 (step 6) → wait full0 ge 2 → Cons loads smem0 (ko=2)
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨w2, ew2, hw2, hfew2, _, hpow⟩ := inv.earlier_step (k1 := 7) (by decide) hsty
      simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfew2; subst hfew2
      obtain ⟨b2, hb2, hcb⟩ := full0_2 w2 hw2 tl04Smem0
      obtain ⟨i0, _, hi0, _, _, hpoi⟩ := inv.earlier_step (k1 := 0) (by decide) hb2
      have hiEq := hStepUniq hstx hi0; subst hiEq
      exact hnhb (((hpoi tl04Smem0).trans hcb).trans (hpow tl04Smem0))
    | 5, 1 =>
      -- Impossible: Prod step 5 (`put smem0 33`) happens AFTER Cons step 1 (`load smem0`), contradicting i < j!
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨we, ewe, hwe, hfewe, _, hpowe⟩ := inv.earlier_step (k1 := 4) (by decide) hstx
      simp only [tl04FE, ↓reduceIte, tl04ProdEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfewe; subst hfewe
      obtain ⟨be, hbe, hcbe⟩ := empty0_1 we hwe tl04Smem0
      obtain ⟨j0, _, hj0, _, _, hpoj⟩ := inv.earlier_step (k1 := 1) (by decide) hbe
      have hjEq := hStepUniq hsty hj0; subst hjEq
      have hji : j < i := (((hpoj tl04Smem0).trans hcbe).trans (hpowe tl04Smem0)).lt
      omega
    | 5, 8 =>
      -- Prod step 5 (`put smem0 33`) → bump full0 (step 6) → wait full0 ge 2 → Cons step 8 (`load smem0`)
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨w2, ew2, hw2, hfew2, _, hpow⟩ := inv.earlier_step (k1 := 7) (by decide) hsty
      simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfew2; subst hfew2
      obtain ⟨b2, hb2, hcb⟩ := full0_2 w2 hw2 tl04Smem0
      obtain ⟨i5, _, hi5, _, _, hpoi⟩ := inv.earlier_step (k1 := 5) (by decide) hb2
      have hiEq := hStepUniq hstx hi5; subst hiEq
      exact hnhb (((hpoi tl04Smem0).trans hcb).trans (hpow tl04Smem0))
    | 2, 5 =>
      -- Prod step 2 (`put smem1 22`) → bump full1 (step 3) → wait full1 ge 1 → Cons step 5 (`load smem1`)
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨wf1, ewf1, hwf1, hfewf, _, hpow⟩ := inv.earlier_step (k1 := 4) (by decide) hsty
      simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfewf; subst hfewf
      obtain ⟨bf1, hbf1, hcb⟩ := full1_1 wf1 hwf1 tl04Smem1
      obtain ⟨i2, _, hi2, _, _, hpoi⟩ := inv.earlier_step (k1 := 2) (by decide) hbf1
      have hiEq := hStepUniq hstx hi2; subst hiEq
      exact hnhb (((hpoi tl04Smem1).trans hcb).trans (hpow tl04Smem1))
    | 1, 0 | 1, 7 | 6, 0 | 6, 7 | 3, 4 | 4, 3 =>
      -- Barrier word accesses: both are `.atomic .cta _`, so `Mode.AtomicFor` holds!
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses, Bump.accesses] at hmemx hmemy
      obtain ⟨_, _, rfl⟩ := hmemx; obtain ⟨_, _, rfl⟩ := hmemy
      simp only [Occurrence.owner, hactx, hacty, Mode.AtomicFor, ctaRel, ctaAcq] at hna
      exact hna ⟨hcovPC, hcovPC⟩
    | 0, 0 | 0, 2 | 0, 3 | 0, 4 | 0, 5 | 0, 6 | 0, 7 | 0, 9
    | 1, 1 | 1, 2 | 1, 3 | 1, 4 | 1, 5 | 1, 6 | 1, 8 | 1, 9
    | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4 | 2, 6 | 2, 7 | 2, 8 | 2, 9
    | 3, 0 | 3, 1 | 3, 2 | 3, 3 | 3, 5 | 3, 6 | 3, 7 | 3, 8 | 3, 9
    | 4, 0 | 4, 1 | 4, 2 | 4, 4 | 4, 5 | 4, 6 | 4, 7 | 4, 8 | 4, 9
    | 5, 0 | 5, 2 | 5, 3 | 5, 4 | 5, 5 | 5, 6 | 5, 7 | 5, 9
    | 6, 1 | 6, 2 | 6, 3 | 6, 4 | 6, 5 | 6, 6 | 6, 8 | 6, 9 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses, Bump.accesses] at hmemx hmemy
      obtain ⟨_, rfl, _⟩ := hmemx; obtain ⟨_, hp, _⟩ := hmemy
      simp [tl04Smem0, tl04Smem1, tl04Full0, tl04Full1, tl04Empty0, tl04Out0, tl04Out1, tl04Out2,
        sAddr, bAddr, gAddr] at hp
    | _ + 7, _ | _, _ + 10 => simp at hfex hfey
  · -- ax = Cons, ay = Prod, i < j
    simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents] at hfex
    simp only [tl04FE, ↓reduceIte, tl04ProdEvents] at hfey
    match sx, sy with
    | 1, 5 =>
      -- Cons step 1 (`load smem0`) → bump empty0 (step 3) → wait empty0 ge 1 (step 4) → Prod step 5 (`put smem0 33`)
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨we, ewe, hwe, hfewe, _, hpowe⟩ := inv.earlier_step (k1 := 4) (by decide) hsty
      simp only [tl04FE, ↓reduceIte, tl04ProdEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfewe; subst hfewe
      obtain ⟨be, hbe, hcbe⟩ := empty0_1 we hwe tl04Smem0
      obtain ⟨i1, _, hi1, _, _, hpoi⟩ := inv.earlier_step (k1 := 1) (by decide) hbe
      have hiEq := hStepUniq hstx hi1; subst hiEq
      exact hnhb (((hpoi tl04Smem0).trans hcbe).trans (hpowe tl04Smem0))
    | 1, 0 =>
      -- Impossible: Prod step 0 < Cons step 1
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨w0, ew0, hw0, hfew0, _, hpow⟩ := inv.earlier_step (k1 := 0) (by decide) hstx
      simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_zero,
        Option.some.injEq] at hfew0; subst hfew0
      obtain ⟨b0, hb0, hcb⟩ := full0_1 w0 hw0 tl04Smem0
      obtain ⟨j0, _, hj0, _, _, hpoj⟩ := inv.earlier_step (k1 := 0) (by decide) hb0
      have hjEq := hStepUniq hsty hj0; subst hjEq
      have hji : j < i := (((hpoj tl04Smem0).trans hcb).trans (hpow tl04Smem0)).lt
      omega
    | 8, 0 =>
      -- Impossible: Prod step 0 < Cons step 8
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨w2, ew2, hw2, hfew2, _, hpow⟩ := inv.earlier_step (k1 := 7) (by decide) hstx
      simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfew2; subst hfew2
      obtain ⟨b2, hb2, hcb⟩ := full0_2 w2 hw2 tl04Smem0
      obtain ⟨j0, _, hj0, _, _, hpoj⟩ := inv.earlier_step (k1 := 0) (by decide) hb2
      have hjEq := hStepUniq hsty hj0; subst hjEq
      have hji : j < i := (((hpoj tl04Smem0).trans hcb).trans (hpow tl04Smem0)).lt
      omega
    | 8, 5 =>
      -- Impossible: Prod step 5 < Cons step 8
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨w2, ew2, hw2, hfew2, _, hpow⟩ := inv.earlier_step (k1 := 7) (by decide) hstx
      simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfew2; subst hfew2
      obtain ⟨b2, hb2, hcb⟩ := full0_2 w2 hw2 tl04Smem0
      obtain ⟨j5, _, hj5, _, _, hpoj⟩ := inv.earlier_step (k1 := 5) (by decide) hb2
      have hjEq := hStepUniq hsty hj5; subst hjEq
      have hji : j < i := (((hpoj tl04Smem0).trans hcb).trans (hpow tl04Smem0)).lt
      omega
    | 5, 2 =>
      -- Impossible: Prod step 2 < Cons step 5
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨wf1, ewf1, hwf1, hfewf, _, hpow⟩ := inv.earlier_step (k1 := 4) (by decide) hstx
      simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfewf; subst hfewf
      obtain ⟨bf1, hbf1, hcb⟩ := full1_1 wf1 hwf1 tl04Smem1
      obtain ⟨j2, _, hj2, _, _, hpoj⟩ := inv.earlier_step (k1 := 2) (by decide) hbf1
      have hjEq := hStepUniq hsty hj2; subst hjEq
      have hji : j < i := (((hpoj tl04Smem1).trans hcb).trans (hpow tl04Smem1)).lt
      omega
    | 0, 1 | 7, 1 | 0, 6 | 7, 6 | 4, 3 | 3, 4 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses, Bump.accesses] at hmemx hmemy
      obtain ⟨_, _, rfl⟩ := hmemx; obtain ⟨_, _, rfl⟩ := hmemy
      simp only [Occurrence.owner, hactx, hacty, Mode.AtomicFor, ctaRel, ctaAcq] at hna
      exact hna ⟨hcovCP, hcovCP⟩
    | 0, 0 | 0, 2 | 0, 3 | 0, 4 | 0, 5
    | 1, 1 | 1, 2 | 1, 3 | 1, 4 | 1, 6
    | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4 | 2, 5 | 2, 6
    | 3, 0 | 3, 1 | 3, 2 | 3, 3 | 3, 5 | 3, 6
    | 4, 0 | 4, 1 | 4, 2 | 4, 4 | 4, 5 | 4, 6
    | 5, 0 | 5, 1 | 5, 3 | 5, 4 | 5, 5 | 5, 6
    | 6, 0 | 6, 1 | 6, 2 | 6, 3 | 6, 4 | 6, 5 | 6, 6
    | 7, 0 | 7, 2 | 7, 3 | 7, 4 | 7, 5
    | 8, 1 | 8, 2 | 8, 3 | 8, 4 | 8, 6
    | 9, 0 | 9, 1 | 9, 2 | 9, 3 | 9, 4 | 9, 5 | 9, 6 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses, Bump.accesses] at hmemx hmemy
      obtain ⟨_, rfl, _⟩ := hmemx; obtain ⟨_, hp, _⟩ := hmemy
      simp [tl04Smem0, tl04Smem1, tl04Full0, tl04Full1, tl04Empty0, tl04Out0, tl04Out1, tl04Out2,
        sAddr, bAddr, gAddr] at hp
    | _ + 10, _ | _, _ + 7 => simp at hfex hfey
  · exact absurd rfl hsame

private def tl04CompleteSched : Schedule :=
  List.replicate 8 (.agent tl04Prod) ++ List.replicate 8 (.agent tl04Cons) ++
  List.replicate 7 (.agent tl04Prod) ++ List.replicate 13 (.agent tl04Cons)

theorem tl04_completes : Completes (launch tl04Cut) (init tl04Cut) :=
  completes_of_sched tl04Cut tl04CompleteSched tl04_drf (by decide +kernel)

def tl04Obs : List (String × Addr) := [("out0", tl04Out0), ("out1", tl04Out1), ("out2", tl04Out2)]

private def tl04PN (s : Config PC) : Nat := (issuedByIdx tl04Prod s.history).length
private def tl04CN (s : Config PC) : Nat := (issuedByIdx tl04Cons s.history).length

private structure TL04ValInv (s : Config PC) : Prop where
  full0Val : s.mem.cell tl04Full0 = .of .nat (if 7 ≤ tl04PN s then 2 else if 2 ≤ tl04PN s then 1 else 0)
  full1Val : s.mem.cell tl04Full1 = .of .nat (if 4 ≤ tl04PN s then 1 else 0)
  empty0Val : s.mem.cell tl04Empty0 = .of .nat (if 4 ≤ tl04CN s then 1 else 0)
  smem0_1 : 1 ≤ tl04PN s → tl04PN s < 6 → s.mem.cell tl04Smem0 = .of .nat 11
  smem0_2 : 6 ≤ tl04PN s → s.mem.cell tl04Smem0 = .of .nat 33
  smem1_1 : 3 ≤ tl04PN s → s.mem.cell tl04Smem1 = .of .nat 22
  prodWait0 : ∀ h tl k, tl04PN s = 0 → s.pc tl04Prod = some (.waiting h tl k) → h.data = .store (.of .nat 11)
  prodWait2 : ∀ h tl k, tl04PN s = 2 → s.pc tl04Prod = some (.waiting h tl k) → h.data = .store (.of .nat 22)
  prodWait5 : ∀ h tl k, tl04PN s = 5 → s.pc tl04Prod = some (.waiting h tl k) → h.data = .store (.of .nat 33)
  consWait1 : ∀ h tl k, tl04CN s = 1 → s.pc tl04Cons = some (.waiting h tl k) →
    ∀ v, k [some v] = (2, readNatCell v)
  consWait5 : ∀ h tl k, tl04CN s = 5 → s.pc tl04Cons = some (.waiting h tl k) →
    ∀ v, k [some v] = (6, readNatCell v)
  consWait8 : ∀ h tl k, tl04CN s = 8 → s.pc tl04Cons = some (.waiting h tl k) →
    ∀ v, k [some v] = (9, readNatCell v)
  reg2 : ∀ v, s.pc tl04Cons = some (.ready (2, v)) → v = 11
  wait2 : ∀ h tl k, tl04CN s = 2 → s.pc tl04Cons = some (.waiting h tl k) → h.data = .store (.of .nat 11)
  reg6 : ∀ v, s.pc tl04Cons = some (.ready (6, v)) → v = 22
  wait6 : ∀ h tl k, tl04CN s = 6 → s.pc tl04Cons = some (.waiting h tl k) → h.data = .store (.of .nat 22)
  reg9 : ∀ v, s.pc tl04Cons = some (.ready (9, v)) → v = 33
  wait9 : ∀ h tl k, tl04CN s = 9 → s.pc tl04Cons = some (.waiting h tl k) → h.data = .store (.of .nat 33)
  out0 : 3 ≤ tl04CN s → s.mem.cell tl04Out0 = .of .nat 11
  out1 : 7 ≤ tl04CN s → s.mem.cell tl04Out1 = .of .nat 22
  out2 : 10 ≤ tl04CN s → s.mem.cell tl04Out2 = .of .nat 33
  ord1 : 1 ≤ tl04CN s → 2 ≤ tl04PN s
  ord2 : 5 ≤ tl04PN s → 4 ≤ tl04CN s
  ord3 : 5 ≤ tl04CN s → 4 ≤ tl04PN s
  ord4 : 8 ≤ tl04CN s → 7 ≤ tl04PN s

private theorem tl04ValInv_init : TL04ValInv ((launch tl04Cut).initial (init tl04Cut)) := by
  refine ⟨rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [tl04PN, tl04CN, Launch.initial, issuedByIdx, launch, tl04Cut]

private theorem tl04_len_of_take {a : Agent} {h : History} {n : Nat}
    (hlt : n ≤ (tl04FE.events a).length)
    (htake : (issuedByIdx a h).map Prod.snd = (tl04FE.events a).take n) :
    (issuedByIdx a h).length = n := by
  have := congrArg List.length htake
  simp [List.length_take, Nat.min_eq_left hlt] at this
  exact this

private theorem tl04ValInv_step_seg {s : Config PC} {a : Agent} {pc : PC} {seg : Segment} {mem : DistState}
    (finv : FixedInv tl04Cut tl04FE s) (vinv : TL04ValInv s)
    (atPC : s.pc a = some (.ready pc))
    (hseg : seg = ((launch tl04Cut).program a).segment pc)
    (hrun : seg.run s.mem = mem) :
    TL04ValInv
      ⟨⟨mem, s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩,
        Function.update s.pc a (((launch tl04Cut).program a).next pc mem).cursor⟩ := by
  have hmem : mem = s.mem := by subst hseg; simp [launch] at hrun; exact hrun.symm
  subst hmem
  let u' : Config PC :=
    ⟨⟨s.mem, s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩,
      Function.update s.pc a (((launch tl04Cut).program a).next pc s.mem).cursor⟩
  change TL04ValInv u'
  have hPN : tl04PN u' = tl04PN s := by simp [u', tl04PN, issuedByIdx_append_seg]
  have hCN : tl04CN u' = tl04CN s := by simp [u', tl04CN, issuedByIdx_append_seg]
  have hluP : tl04Cut.scripts.lookup tl04Prod = some [
      put tl04Smem0 11, bumpWord tl04Full0 ctaRel .add 1,
      put tl04Smem1 22, bumpWord tl04Full1 ctaRel .add 1,
      poll tl04Empty0 ctaAcq .ge 1,
      put tl04Smem0 33, bumpWord tl04Full0 ctaRel .add 1] := rfl
  have hluC : tl04Cut.scripts.lookup tl04Cons = some [
      poll tl04Full0 ctaAcq .ge 1, load tl04Smem0, save tl04Out0, bumpWord tl04Empty0 ctaRel .add 1,
      poll tl04Full1 ctaAcq .ge 1, load tl04Smem1, save tl04Out1,
      poll tl04Full0 ctaAcq .ge 2, load tl04Smem0, save tl04Out2] := rfl
  have hpcLen := (finv.pcs a).2.1 pc atPC
  refine ⟨by simpa [hPN] using vinv.full0Val, by simpa [hPN] using vinv.full1Val,
    by simpa [hCN] using vinv.empty0Val,
    fun h1 h2 => vinv.smem0_1 (hPN ▸ h1) (hPN ▸ h2),
    fun h1 => vinv.smem0_2 (hPN ▸ h1),
    fun h1 => vinv.smem1_1 (hPN ▸ h1),
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    fun h1 => vinv.out0 (hCN ▸ h1), fun h1 => vinv.out1 (hCN ▸ h1), fun h1 => vinv.out2 (hCN ▸ h1),
    fun h1 => hPN ▸ vinv.ord1 (hCN ▸ h1), fun h1 => hCN ▸ vinv.ord2 (hPN ▸ h1),
    fun h1 => hPN ▸ vinv.ord3 (hCN ▸ h1), fun h1 => hPN ▸ vinv.ord4 (hCN ▸ h1)⟩
  · intro h tl k hlen hpc
    by_cases ha : a = tl04Prod
    · subst ha
      have hpEq : pc.1 = 0 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hPN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      simp only [u', Function.update_self, launch, hluP, Option.getD_some, put, Next.cursor] at hpc
      obtain ⟨rfl, _, _⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.prodWait0 h tl k (hPN ▸ hlen) hpc
  · intro h tl k hlen hpc
    by_cases ha : a = tl04Prod
    · subst ha
      have hpEq : pc.1 = 2 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hPN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      simp only [u', Function.update_self, launch, hluP, Option.getD_some, put, Next.cursor] at hpc
      obtain ⟨rfl, _, _⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.prodWait2 h tl k (hPN ▸ hlen) hpc
  · intro h tl k hlen hpc
    by_cases ha : a = tl04Prod
    · subst ha
      have hpEq : pc.1 = 5 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hPN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      simp only [u', Function.update_self, launch, hluP, Option.getD_some, put, Next.cursor] at hpc
      obtain ⟨rfl, _, _⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.prodWait5 h tl k (hPN ▸ hlen) hpc
  · intro h tl k hlen hpc v
    by_cases ha : a = tl04Cons
    · subst ha
      have hpEq : pc.1 = 1 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hCN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      simp only [u', Function.update_self, launch, hluC, Option.getD_some, load, Next.cursor] at hpc
      obtain ⟨_, _, rfl⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.consWait1 h tl k (hCN ▸ hlen) hpc v
  · intro h tl k hlen hpc v
    by_cases ha : a = tl04Cons
    · subst ha
      have hpEq : pc.1 = 5 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hCN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      simp only [u', Function.update_self, launch, hluC, Option.getD_some, load, Next.cursor] at hpc
      obtain ⟨_, _, rfl⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.consWait5 h tl k (hCN ▸ hlen) hpc v
  · intro h tl k hlen hpc v
    by_cases ha : a = tl04Cons
    · subst ha
      have hpEq : pc.1 = 8 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hCN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      simp only [u', Function.update_self, launch, hluC, Option.getD_some, load, Next.cursor] at hpc
      obtain ⟨_, _, rfl⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.consWait8 h tl k (hCN ▸ hlen) hpc v
  · intro v hpc
    by_cases ha : a = tl04Cons
    · subst ha
      simp only [u', Function.update_self, launch, hluC, Option.getD_some] at hpc
      rcases pc with ⟨n, rv⟩
      match n with
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 => simp [poll, load, save, bumpWord, issue, Next.cursor] at hpc
      | _ + 10 => simp [Next.cursor] at hpc
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc; exact vinv.reg2 v hpc
  · intro h tl k hlen hpc
    by_cases ha : a = tl04Cons
    · subst ha
      have hpEq : pc.1 = 2 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hCN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      have hrv := vinv.reg2 rv atPC; subst hrv
      simp only [u', Function.update_self, launch, hluC, Option.getD_some, save, Next.cursor] at hpc
      obtain ⟨rfl, _, _⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.wait2 h tl k (hCN ▸ hlen) hpc
  · intro v hpc
    by_cases ha : a = tl04Cons
    · subst ha
      simp only [u', Function.update_self, launch, hluC, Option.getD_some] at hpc
      rcases pc with ⟨n, rv⟩
      match n with
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 => simp [poll, load, save, bumpWord, issue, Next.cursor] at hpc
      | _ + 10 => simp [Next.cursor] at hpc
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc; exact vinv.reg6 v hpc
  · intro h tl k hlen hpc
    by_cases ha : a = tl04Cons
    · subst ha
      have hpEq : pc.1 = 6 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hCN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      have hrv := vinv.reg6 rv atPC; subst hrv
      simp only [u', Function.update_self, launch, hluC, Option.getD_some, save, Next.cursor] at hpc
      obtain ⟨rfl, _, _⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.wait6 h tl k (hCN ▸ hlen) hpc
  · intro v hpc
    by_cases ha : a = tl04Cons
    · subst ha
      simp only [u', Function.update_self, launch, hluC, Option.getD_some] at hpc
      rcases pc with ⟨n, rv⟩
      match n with
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 => simp [poll, load, save, bumpWord, issue, Next.cursor] at hpc
      | _ + 10 => simp [Next.cursor] at hpc
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc; exact vinv.reg9 v hpc
  · intro h tl k hlen hpc
    by_cases ha : a = tl04Cons
    · subst ha
      have hpEq : pc.1 = 9 := by
        have := tl04_len_of_take hpcLen.2 hpcLen.1
        rw [hCN] at hlen; exact this.symm.trans hlen
      rcases pc with ⟨n, rv⟩; simp at hpEq; subst hpEq
      have hrv := vinv.reg9 rv atPC; subst hrv
      simp only [u', Function.update_self, launch, hluC, Option.getD_some, save, Next.cursor] at hpc
      obtain ⟨rfl, _, _⟩ := hpc; rfl
    · simp only [u', Function.update_of_ne (Ne.symm ha)] at hpc
      exact vinv.wait9 h tl k (hCN ▸ hlen) hpc

private theorem tl04ValInv_step_prod {s : Config PC} {h : Emission} {k : List (Option MemCell) → PC}
    {mem : DistState} {pending : List Outstanding} {v : Option MemCell} {n : Nat}
    (vinv : TL04ValInv s) (atPC : s.pc tl04Prod = some (.waiting h [] k))
    (hlt : n < (tl04FE.events tl04Prod).length) (hget : (tl04FE.events tl04Prod)[n]? = some h.event)
    (hpre : (issuedByIdx tl04Prod s.history).map Prod.snd = (tl04FE.events tl04Prod).take n)
    (fire : Fire (launch tl04Cut) s.toMachine h mem pending v) :
    TL04ValInv
      ⟨⟨mem, s.history ++ [.issued tl04Prod h], pending⟩,
        Function.update s.pc tl04Prod (some (.ready (k [v])))⟩ := by
  have hPCne : tl04Prod ≠ tl04Cons := by decide
  have hPN0 : tl04PN s = n := tl04_len_of_take (Nat.le_of_lt hlt) hpre
  let u' : Config PC :=
    ⟨⟨mem, s.history ++ [.issued tl04Prod h], pending⟩,
      Function.update s.pc tl04Prod (some (.ready (k [v])))⟩
  change TL04ValInv u'
  have hPN1 : tl04PN u' = n + 1 := by simp [u', tl04PN, issuedByIdx_append_issued, ← hPN0]
  have hCN1 : tl04CN u' = tl04CN s := by simp [u', tl04CN, issuedByIdx_append_issued, hPCne]
  simp only [tl04FE, ↓reduceIte, tl04ProdEvents] at hget hlt
  have keepCons : (∀ v', u'.pc tl04Cons = some (.ready (2, v')) → v' = 11) ∧
      (∀ h' tl' k', tl04CN u' = 2 → u'.pc tl04Cons = some (.waiting h' tl' k') → h'.data = .store (.of .nat 11)) ∧
      (∀ v', u'.pc tl04Cons = some (.ready (6, v')) → v' = 22) ∧
      (∀ h' tl' k', tl04CN u' = 6 → u'.pc tl04Cons = some (.waiting h' tl' k') → h'.data = .store (.of .nat 22)) ∧
      (∀ v', u'.pc tl04Cons = some (.ready (9, v')) → v' = 33) ∧
      (∀ h' tl' k', tl04CN u' = 9 → u'.pc tl04Cons = some (.waiting h' tl' k') → h'.data = .store (.of .nat 33)) ∧
      (∀ h' tl' k', tl04CN u' = 1 → u'.pc tl04Cons = some (.waiting h' tl' k') → ∀ v', k' [some v'] = (2, readNatCell v')) ∧
      (∀ h' tl' k', tl04CN u' = 5 → u'.pc tl04Cons = some (.waiting h' tl' k') → ∀ v', k' [some v'] = (6, readNatCell v')) ∧
      (∀ h' tl' k', tl04CN u' = 8 → u'.pc tl04Cons = some (.waiting h' tl' k') → ∀ v', k' [some v'] = (9, readNatCell v')) := by
    simp only [u', hCN1, Function.update_of_ne hPCne.symm]
    exact ⟨vinv.reg2, vinv.wait2, vinv.reg6, vinv.wait6, vinv.reg9, vinv.wait9,
      vinv.consWait1, vinv.consWait5, vinv.consWait8⟩
  have noProdW : ∀ h' tl' k', u'.pc tl04Prod = some (.waiting h' tl' k') → False := by
    intro h' tl' k' hpc; simp [u'] at hpc
  match n with
        | 0 =>
          have hd := vinv.prodWait0 h [] k hPN0 atPC
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
          cases fire with
          | store a' q m val =>
            simp only [Event.access.injEq] at hget; obtain ⟨_, rfl, _⟩ := hget
            simp only [AccessValue.store.injEq] at hd; subst hd
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
              fun _ _ _ _ hp => (noProdW _ _ _ hp).elim, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
              keepCons.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.2,
              keepCons.1, keepCons.2.1, keepCons.2.2.1, keepCons.2.2.2.1, keepCons.2.2.2.2.1, keepCons.2.2.2.2.2.1,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · have := vinv.full0Val; rw [hPN0] at this
              simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full0 ≠ tl04Smem0)] using this
            · have := vinv.full1Val; rw [hPN0] at this
              simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Smem0)] using this
            · simpa [hCN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Smem0)] using vinv.empty0Val
            · intro _ _; simp [u', launch, writes, DistState.cell_putCell]
            · intro h; rw [hPN1] at h; omega
            · intro h; rw [hPN1] at h; omega
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Smem0)] using vinv.out0 (hCN1 ▸ h)
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out1 ≠ tl04Smem0)] using vinv.out1 (hCN1 ▸ h)
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out2 ≠ tl04Smem0)] using vinv.out2 (hCN1 ▸ h)
            · intro h; have := vinv.ord1 (hCN1 ▸ h); omega
            · intro h; rw [hPN1] at h; omega
            · intro h; have := vinv.ord3 (hCN1 ▸ h); omega
            · intro h; have := vinv.ord4 (hCN1 ▸ h); omega
          | load | update | fence | wait | bump | discardAdd | initiate => simp at hget
        | 1 =>
          simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
          have hmem : mem = (launch tl04Cut).cells.put s.mem tl04Full0 (.of .nat 1) := by
            cases fire with
            | bump a' b old hread =>
              simp only [Event.bump.injEq] at hget; subst hget
              have hf0 := vinv.full0Val; rw [hPN0] at hf0
              have hold : old = 0 := by have hr := hread rfl; simp [Machine.count?, hf0] at hr; exact hr.symm
              simp [bumpMem, SignalOp.apply, hold]
            | discardAdd a' q amt m old hread =>
              simp only [Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hget
              obtain ⟨rfl, _, rfl, _⟩ := hget
              have hf0 := vinv.full0Val; rw [hPN0] at hf0
              have hold : old = 0 := by simp [Machine.count?, hf0] at hread; exact hread.symm
              simp [hold]
            | load | store | update | fence | wait | initiate => simp at hget
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
            fun _ _ _ _ hp => (noProdW _ _ _ hp).elim, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
            keepCons.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.2,
            keepCons.1, keepCons.2.1, keepCons.2.2.1, keepCons.2.2.2.1, keepCons.2.2.2.2.1, keepCons.2.2.2.2.2.1,
            ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · rw [hPN1]; simp [u', hmem, launch, writes, DistState.cell_putCell]
          · have := vinv.full1Val; rw [hPN0] at this; rw [hPN1]
            simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Full0)] using this
          · rw [hCN1]; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Full0)] using vinv.empty0Val
          · intro _ _; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Full0)] using vinv.smem0_1 (by omega) (by omega)
          · intro h; rw [hPN1] at h; omega
          · intro h; rw [hPN1] at h; omega
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Full0)] using vinv.out0 (hCN1 ▸ h)
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out1 ≠ tl04Full0)] using vinv.out1 (hCN1 ▸ h)
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out2 ≠ tl04Full0)] using vinv.out2 (hCN1 ▸ h)
          · intro _; rw [hPN1]
          · intro h; rw [hPN1] at h; omega
          · intro h; have := vinv.ord3 (hCN1 ▸ h); omega
          · intro h; have := vinv.ord4 (hCN1 ▸ h); omega
        | 2 =>
          have hd := vinv.prodWait2 h [] k hPN0 atPC
          simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
          cases fire with
          | store a' q m val =>
            simp only [Event.access.injEq] at hget; obtain ⟨_, rfl, _⟩ := hget
            simp only [AccessValue.store.injEq] at hd; subst hd
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
              fun _ _ _ _ hp => (noProdW _ _ _ hp).elim, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
              keepCons.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.2,
              keepCons.1, keepCons.2.1, keepCons.2.2.1, keepCons.2.2.2.1, keepCons.2.2.2.2.1, keepCons.2.2.2.2.2.1,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · have := vinv.full0Val; rw [hPN0] at this
              simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full0 ≠ tl04Smem1)] using this
            · have := vinv.full1Val; rw [hPN0] at this
              simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Smem1)] using this
            · simpa [hCN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Smem1)] using vinv.empty0Val
            · intro _ _; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Smem1)] using vinv.smem0_1 (by omega) (by omega)
            · intro h; rw [hPN1] at h; omega
            · intro _; simp [u', launch, writes, DistState.cell_putCell]
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Smem1)] using vinv.out0 (hCN1 ▸ h)
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out1 ≠ tl04Smem1)] using vinv.out1 (hCN1 ▸ h)
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out2 ≠ tl04Smem1)] using vinv.out2 (hCN1 ▸ h)
            · intro _; rw [hPN1]; omega
            · intro h; rw [hPN1] at h; omega
            · intro h; have := vinv.ord3 (hCN1 ▸ h); omega
            · intro h; have := vinv.ord4 (hCN1 ▸ h); omega
          | load | update | fence | wait | bump | discardAdd | initiate => simp at hget
        | 3 =>
          simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
          have hmem : mem = (launch tl04Cut).cells.put s.mem tl04Full1 (.of .nat 1) := by
            cases fire with
            | bump a' b old hread =>
              simp only [Event.bump.injEq] at hget; subst hget
              have hf1 := vinv.full1Val; rw [hPN0] at hf1
              have hold : old = 0 := by have hr := hread rfl; simp [Machine.count?, hf1] at hr; exact hr.symm
              simp [bumpMem, SignalOp.apply, hold]
            | discardAdd a' q amt m old hread =>
              simp only [Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hget
              obtain ⟨rfl, _, rfl, _⟩ := hget
              have hf1 := vinv.full1Val; rw [hPN0] at hf1
              have hold : old = 0 := by simp [Machine.count?, hf1] at hread; exact hread.symm
              simp [hold]
            | load | store | update | fence | wait | initiate => simp at hget
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
            fun _ _ _ _ hp => (noProdW _ _ _ hp).elim, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
            keepCons.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.2,
            keepCons.1, keepCons.2.1, keepCons.2.2.1, keepCons.2.2.2.1, keepCons.2.2.2.2.1, keepCons.2.2.2.2.2.1,
            ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · have := vinv.full0Val; rw [hPN0] at this; rw [hPN1]
            simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full0 ≠ tl04Full1)] using this
          · rw [hPN1]; simp [u', hmem, launch, writes, DistState.cell_putCell]
          · rw [hCN1]; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Full1)] using vinv.empty0Val
          · intro _ _; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Full1)] using vinv.smem0_1 (by omega) (by omega)
          · intro h; rw [hPN1] at h; omega
          · intro _; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem1 ≠ tl04Full1)] using vinv.smem1_1 (by omega)
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Full1)] using vinv.out0 (hCN1 ▸ h)
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out1 ≠ tl04Full1)] using vinv.out1 (hCN1 ▸ h)
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out2 ≠ tl04Full1)] using vinv.out2 (hCN1 ▸ h)
          · intro _; rw [hPN1]; omega
          · intro h; rw [hPN1] at h; omega
          · intro _; rw [hPN1]
          · intro h; have := vinv.ord4 (hCN1 ▸ h); omega
        | 4 =>
          simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
          cases fire with
          | wait a' cw cmp nw mw old hread henab =>
            simp only [Event.wait.injEq] at hget; obtain ⟨rfl, rfl, rfl, rfl⟩ := hget
            have he0 := vinv.empty0Val
            simp [Machine.count?, he0] at hread
            have hCN4 : 4 ≤ tl04CN s := by
              by_cases h4 : 4 ≤ tl04CN s
              · exact h4
              · simp [h4] at hread; subst hread; simp [Cmp.holds] at henab
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
              fun _ _ _ _ hp => (noProdW _ _ _ hp).elim, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
              keepCons.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.2,
              keepCons.1, keepCons.2.1, keepCons.2.2.1, keepCons.2.2.2.1, keepCons.2.2.2.2.1, keepCons.2.2.2.2.2.1,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · have := vinv.full0Val; rw [hPN0] at this; simpa [hPN1] using this
            · have := vinv.full1Val; rw [hPN0] at this; simpa [hPN1] using this
            · simpa [hCN1] using vinv.empty0Val
            · intro _ _; exact vinv.smem0_1 (by omega) (by omega)
            · intro h; rw [hPN1] at h; omega
            · intro _; exact vinv.smem1_1 (by omega)
            · intro h; exact vinv.out0 (hCN1 ▸ h)
            · intro h; exact vinv.out1 (hCN1 ▸ h)
            · intro h; exact vinv.out2 (hCN1 ▸ h)
            · intro _; rw [hPN1]; omega
            · intro _; rw [hCN1]; exact hCN4
            · intro _; rw [hPN1]; omega
            · intro h; have := vinv.ord4 (hCN1 ▸ h); omega
          | load | store | update | fence | bump | discardAdd | initiate => simp at hget
        | 5 =>
          have hd := vinv.prodWait5 h [] k hPN0 atPC
          simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
          cases fire with
          | store a' q m val =>
            simp only [Event.access.injEq] at hget; obtain ⟨_, rfl, _⟩ := hget
            simp only [AccessValue.store.injEq] at hd; subst hd
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
              fun _ _ _ _ hp => (noProdW _ _ _ hp).elim, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
              keepCons.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.2,
              keepCons.1, keepCons.2.1, keepCons.2.2.1, keepCons.2.2.2.1, keepCons.2.2.2.2.1, keepCons.2.2.2.2.2.1,
              ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · have := vinv.full0Val; rw [hPN0] at this
              simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full0 ≠ tl04Smem0)] using this
            · have := vinv.full1Val; rw [hPN0] at this
              simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Smem0)] using this
            · simpa [hCN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Smem0)] using vinv.empty0Val
            · intro _ h; rw [hPN1] at h; omega
            · intro _; simp [u', launch, writes, DistState.cell_putCell]
            · intro _; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem1 ≠ tl04Smem0)] using vinv.smem1_1 (by omega)
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Smem0)] using vinv.out0 (hCN1 ▸ h)
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out1 ≠ tl04Smem0)] using vinv.out1 (hCN1 ▸ h)
            · intro h; simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out2 ≠ tl04Smem0)] using vinv.out2 (hCN1 ▸ h)
            · intro _; rw [hPN1]; omega
            · intro _; rw [hCN1]; exact vinv.ord2 (by omega)
            · intro _; rw [hPN1]; omega
            · intro h; have := vinv.ord4 (hCN1 ▸ h); omega
          | load | update | fence | wait | bump | discardAdd | initiate => simp at hget
        | 6 =>
          simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
          have hmem : mem = (launch tl04Cut).cells.put s.mem tl04Full0 (.of .nat 2) := by
            cases fire with
            | bump a' b old hread =>
              simp only [Event.bump.injEq] at hget; subst hget
              have hf0 := vinv.full0Val; rw [hPN0] at hf0
              have hold : old = 1 := by have hr := hread rfl; simp [Machine.count?, hf0] at hr; exact hr.symm
              simp [bumpMem, SignalOp.apply, hold]
            | discardAdd a' q amt m old hread =>
              simp only [Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hget
              obtain ⟨rfl, _, rfl, _⟩ := hget
              have hf0 := vinv.full0Val; rw [hPN0] at hf0
              have hold : old = 1 := by simp [Machine.count?, hf0] at hread; exact hread.symm
              simp [hold]
            | load | store | update | fence | wait | initiate => simp at hget
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
            fun _ _ _ _ hp => (noProdW _ _ _ hp).elim, fun _ _ _ _ hp => (noProdW _ _ _ hp).elim,
            keepCons.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.1, keepCons.2.2.2.2.2.2.2.2,
            keepCons.1, keepCons.2.1, keepCons.2.2.1, keepCons.2.2.2.1, keepCons.2.2.2.2.1, keepCons.2.2.2.2.2.1,
            ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · rw [hPN1]; simp [u', hmem, launch, writes, DistState.cell_putCell]
          · have := vinv.full1Val; rw [hPN0] at this; rw [hPN1]
            simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Full0)] using this
          · rw [hCN1]; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Full0)] using vinv.empty0Val
          · intro _ h; rw [hPN1] at h; omega
          · intro _; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Full0)] using vinv.smem0_2 (by omega)
          · intro _; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem1 ≠ tl04Full0)] using vinv.smem1_1 (by omega)
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Full0)] using vinv.out0 (hCN1 ▸ h)
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out1 ≠ tl04Full0)] using vinv.out1 (hCN1 ▸ h)
          · intro h; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out2 ≠ tl04Full0)] using vinv.out2 (hCN1 ▸ h)
          · intro _; rw [hPN1]; omega
          · intro _; rw [hCN1]; exact vinv.ord2 (by omega)
          · intro _; rw [hPN1]; omega
          · intro _; rw [hPN1]
        | _ + 7 => simp at hget

private theorem tl04ValInv_step_cons {s : Config PC} {h : Emission} {k : List (Option MemCell) → PC}
    {mem : DistState} {pending : List Outstanding} {v : Option MemCell} {n : Nat}
    (vinv : TL04ValInv s) (atPC : s.pc tl04Cons = some (.waiting h [] k))
    (hlt : n < (tl04FE.events tl04Cons).length) (hget : (tl04FE.events tl04Cons)[n]? = some h.event)
    (hk : ∀ vs, (k vs).1 = n + 1)
    (hpre : (issuedByIdx tl04Cons s.history).map Prod.snd = (tl04FE.events tl04Cons).take n)
    (fire : Fire (launch tl04Cut) s.toMachine h mem pending v) :
    TL04ValInv
      ⟨⟨mem, s.history ++ [.issued tl04Cons h], pending⟩,
        Function.update s.pc tl04Cons (some (.ready (k [v])))⟩ := by
  have hPCne : tl04Prod ≠ tl04Cons := by decide
  have hCN0 : tl04CN s = n := tl04_len_of_take (Nat.le_of_lt hlt) hpre
  let u' : Config PC :=
    ⟨⟨mem, s.history ++ [.issued tl04Cons h], pending⟩,
      Function.update s.pc tl04Cons (some (.ready (k [v])))⟩
  change TL04ValInv u'
  have hCN1 : tl04CN u' = n + 1 := by simp [u', tl04CN, issuedByIdx_append_issued, ← hCN0]
  have hPN1 : tl04PN u' = tl04PN s := by simp [u', tl04PN, issuedByIdx_append_issued, hPCne.symm]
  simp only [tl04FE, hPCne.symm, ↓reduceIte, tl04ConsEvents] at hget hlt
  have keepProd :
      (∀ h' tl' k', tl04PN u' = 0 → u'.pc tl04Prod = some (.waiting h' tl' k') → h'.data = .store (.of .nat 11)) ∧
      (∀ h' tl' k', tl04PN u' = 2 → u'.pc tl04Prod = some (.waiting h' tl' k') → h'.data = .store (.of .nat 22)) ∧
      (∀ h' tl' k', tl04PN u' = 5 → u'.pc tl04Prod = some (.waiting h' tl' k') → h'.data = .store (.of .nat 33)) := by
    simp only [u', hPN1, Function.update_of_ne hPCne]
    exact ⟨vinv.prodWait0, vinv.prodWait2, vinv.prodWait5⟩
  have noConsW : ∀ h' tl' k', u'.pc tl04Cons = some (.waiting h' tl' k') → False := by
    intro h' tl' k' hpc; simp [u'] at hpc
  have noReg : ∀ (m : Nat), m ≠ n + 1 → ∀ v', u'.pc tl04Cons = some (.ready (m, v')) → False := by
    intro m hm v' hpc
    simp only [u', Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hpc
    have := hk [v]; rw [hpc] at this; exact hm this
  match n with
          | 0 =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | wait a' cw cmp nw mw old hread henab =>
              simp only [Event.wait.injEq] at hget; obtain ⟨rfl, rfl, rfl, rfl⟩ := hget
              have hf0 := vinv.full0Val
              simp [Machine.count?, hf0] at hread
              have hPN2 : 2 ≤ tl04PN s := by
                by_cases h2 : 2 ≤ tl04PN s
                · exact h2
                · have h7 : ¬ (7 ≤ tl04PN s) := by omega
                  simp [h7, h2] at hread; subst hread; simp [Cmp.holds] at henab
              refine ⟨by simpa [hPN1] using vinv.full0Val, by simpa [hPN1] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this; simpa [hCN1] using this,
                fun h1 h2 => vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => vinv.smem0_2 (hPN1 ▸ h1), fun h1 => vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega,
                fun _ => hPN1 ▸ hPN2, fun h => by have := vinv.ord2 (hPN1 ▸ h); omega,
                fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega⟩
            | load | store | update | fence | bump | discardAdd | initiate => simp at hget
          | 1 =>
            have hk1 := vinv.consWait1 h [] k hCN0 atPC
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | load a' q m =>
              simp only [Event.access.injEq] at hget; obtain ⟨_, hq, _⟩ := hget; subst hq
              have hPN2 : 2 ≤ tl04PN s := vinv.ord1 (by omega)
              have hPN5 : tl04PN s < 5 := by
                by_contra h5; have := vinv.ord2 (by omega); omega
              have hsm : s.mem.cell tl04Smem0 = .of .nat 11 := vinv.smem0_1 (by omega) (by omega)
              refine ⟨by simpa [hPN1] using vinv.full0Val, by simpa [hPN1] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this; simpa [hCN1] using this,
                fun h1 h2 => vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => vinv.smem0_2 (hPN1 ▸ h1), fun h1 => vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                ?_, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega,
                fun _ => hPN1 ▸ hPN2, fun h => by have := vinv.ord2 (hPN1 ▸ h); omega,
                fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega⟩
              intro v' hpc
              simp only [u', Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hpc
              have heq := hk1 (s.mem.cell tl04Smem0)
              rw [heq, hsm] at hpc
              simp [readNatCell] at hpc; exact hpc.symm
            | store | update | fence | wait | bump | discardAdd | initiate => simp at hget
          | 2 =>
            have hd := vinv.wait2 h [] k hCN0 atPC
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | store a' q m val =>
              simp only [Event.access.injEq] at hget; obtain ⟨_, rfl, _⟩ := hget
              simp only [AccessValue.store.injEq] at hd; subst hd
              refine ⟨by simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full0 ≠ tl04Out0)] using vinv.full0Val,
                by simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Out0)] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this
                   simpa [hCN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Out0)] using this,
                fun h1 h2 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Out0)] using vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Out0)] using vinv.smem0_2 (hPN1 ▸ h1),
                fun h1 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem1 ≠ tl04Out0)] using vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ => by simp [u', launch, writes, DistState.cell_putCell],
                fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega,
                fun _ => hPN1 ▸ vinv.ord1 (by omega), fun h => by have := vinv.ord2 (hPN1 ▸ h); omega,
                fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega⟩
            | load | update | fence | wait | bump | discardAdd | initiate => simp at hget
          | 3 =>
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            have hmem : mem = (launch tl04Cut).cells.put s.mem tl04Empty0 (.of .nat 1) := by
              cases fire with
              | bump a' b old hread =>
                simp only [Event.bump.injEq] at hget; subst hget
                have he0 := vinv.empty0Val; rw [hCN0] at he0
                have hold : old = 0 := by have hr := hread rfl; simp [Machine.count?, he0] at hr; exact hr.symm
                simp [bumpMem, SignalOp.apply, hold]
              | discardAdd a' q amt m old hread =>
                simp only [Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hget
                obtain ⟨rfl, _, rfl, _⟩ := hget
                have he0 := vinv.empty0Val; rw [hCN0] at he0
                have hold : old = 0 := by simp [Machine.count?, he0] at hread; exact hread.symm
                simp [hold]
              | load | store | update | fence | wait | initiate => simp at hget
            exact ⟨by rw [hPN1]; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full0 ≠ tl04Empty0)] using vinv.full0Val,
              by rw [hPN1]; simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Empty0)] using vinv.full1Val,
              by rw [hCN1]; simp [u', hmem, launch, writes, DistState.cell_putCell],
              fun h1 h2 => by simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Empty0)] using vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
              fun h1 => by simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Empty0)] using vinv.smem0_2 (hPN1 ▸ h1),
              fun h1 => by simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem1 ≠ tl04Empty0)] using vinv.smem1_1 (hPN1 ▸ h1),
              keepProd.1, keepProd.2.1, keepProd.2.2,
              fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
              fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
              fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
              fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
              fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
              fun _ => by simpa [u', hmem, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Empty0)] using vinv.out0 (by omega),
              fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega,
              fun _ => hPN1 ▸ vinv.ord1 (by omega), fun _ => by rw [hCN1],
              fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega⟩
          | 4 =>
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | wait a' cw cmp nw mw old hread henab =>
              simp only [Event.wait.injEq] at hget; obtain ⟨rfl, rfl, rfl, rfl⟩ := hget
              have hf1 := vinv.full1Val
              simp [Machine.count?, hf1] at hread
              have hPN4 : 4 ≤ tl04PN s := by
                by_cases h4 : 4 ≤ tl04PN s
                · exact h4
                · simp [h4] at hread; subst hread; simp [Cmp.holds] at henab
              refine ⟨by simpa [hPN1] using vinv.full0Val, by simpa [hPN1] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this; simpa [hCN1] using this,
                fun h1 h2 => vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => vinv.smem0_2 (hPN1 ▸ h1), fun h1 => vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ => vinv.out0 (by omega), fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega,
                fun _ => hPN1 ▸ vinv.ord1 (by omega), fun _ => by rw [hCN1]; omega,
                fun _ => hPN1 ▸ hPN4, fun h => by rw [hCN1] at h; omega⟩
            | load | store | update | fence | bump | discardAdd | initiate => simp at hget
          | 5 =>
            have hk5 := vinv.consWait5 h [] k hCN0 atPC
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | load a' q m =>
              simp only [Event.access.injEq] at hget; obtain ⟨_, hq, _⟩ := hget; subst hq
              have hPN4 : 4 ≤ tl04PN s := vinv.ord3 (by omega)
              have hsm : s.mem.cell tl04Smem1 = .of .nat 22 := vinv.smem1_1 (by omega)
              refine ⟨by simpa [hPN1] using vinv.full0Val, by simpa [hPN1] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this; simpa [hCN1] using this,
                fun h1 h2 => vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => vinv.smem0_2 (hPN1 ▸ h1), fun h1 => vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                ?_, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ => vinv.out0 (by omega), fun h => by rw [hCN1] at h; omega, fun h => by rw [hCN1] at h; omega,
                fun _ => hPN1 ▸ vinv.ord1 (by omega), fun _ => by rw [hCN1]; omega,
                fun _ => hPN1 ▸ hPN4, fun h => by rw [hCN1] at h; omega⟩
              intro v' hpc
              simp only [u', Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hpc
              have heq := hk5 (s.mem.cell tl04Smem1)
              rw [heq, hsm] at hpc
              simp [readNatCell] at hpc; exact hpc.symm
            | store | update | fence | wait | bump | discardAdd | initiate => simp at hget
          | 6 =>
            have hd := vinv.wait6 h [] k hCN0 atPC
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | store a' q m val =>
              simp only [Event.access.injEq] at hget; obtain ⟨_, rfl, _⟩ := hget
              simp only [AccessValue.store.injEq] at hd; subst hd
              refine ⟨by simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full0 ≠ tl04Out1)] using vinv.full0Val,
                by simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Out1)] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this
                   simpa [hCN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Out1)] using this,
                fun h1 h2 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Out1)] using vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Out1)] using vinv.smem0_2 (hPN1 ▸ h1),
                fun h1 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem1 ≠ tl04Out1)] using vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Out1)] using vinv.out0 (by omega),
                fun _ => by simp [u', launch, writes, DistState.cell_putCell],
                fun h => by rw [hCN1] at h; omega,
                fun _ => hPN1 ▸ vinv.ord1 (by omega), fun _ => by rw [hCN1]; omega,
                fun _ => hPN1 ▸ vinv.ord3 (by omega), fun h => by rw [hCN1] at h; omega⟩
            | load | update | fence | wait | bump | discardAdd | initiate => simp at hget
          | 7 =>
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | wait a' cw cmp nw mw old hread henab =>
              simp only [Event.wait.injEq] at hget; obtain ⟨rfl, rfl, rfl, rfl⟩ := hget
              have hf0 := vinv.full0Val
              simp [Machine.count?, hf0] at hread
              have hPN7 : 7 ≤ tl04PN s := by
                by_cases h7 : 7 ≤ tl04PN s
                · exact h7
                · by_cases h2 : 2 ≤ tl04PN s <;> simp [h7, h2] at hread <;> subst hread <;> simp [Cmp.holds] at henab
              refine ⟨by simpa [hPN1] using vinv.full0Val, by simpa [hPN1] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this; simpa [hCN1] using this,
                fun h1 h2 => vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => vinv.smem0_2 (hPN1 ▸ h1), fun h1 => vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ => vinv.out0 (by omega), fun _ => vinv.out1 (by omega), fun h => by rw [hCN1] at h; omega,
                fun _ => hPN1 ▸ vinv.ord1 (by omega), fun _ => by rw [hCN1]; omega,
                fun _ => hPN1 ▸ vinv.ord3 (by omega), fun _ => hPN1 ▸ hPN7⟩
            | load | store | update | fence | bump | discardAdd | initiate => simp at hget
          | 8 =>
            have hk8 := vinv.consWait8 h [] k hCN0 atPC
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | load a' q m =>
              simp only [Event.access.injEq] at hget; obtain ⟨_, hq, _⟩ := hget; subst hq
              have hPN7 : 7 ≤ tl04PN s := vinv.ord4 (by omega)
              have hsm : s.mem.cell tl04Smem0 = .of .nat 33 := vinv.smem0_2 (by omega)
              refine ⟨by simpa [hPN1] using vinv.full0Val, by simpa [hPN1] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this; simpa [hCN1] using this,
                fun h1 h2 => vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => vinv.smem0_2 (hPN1 ▸ h1), fun h1 => vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                ?_, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ => vinv.out0 (by omega), fun _ => vinv.out1 (by omega), fun h => by rw [hCN1] at h; omega,
                fun _ => hPN1 ▸ vinv.ord1 (by omega), fun _ => by rw [hCN1]; omega,
                fun _ => hPN1 ▸ vinv.ord3 (by omega), fun _ => hPN1 ▸ hPN7⟩
              intro v' hpc
              simp only [u', Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hpc
              have heq := hk8 (s.mem.cell tl04Smem0)
              rw [heq, hsm] at hpc
              simp [readNatCell] at hpc; exact hpc.symm
            | store | update | fence | wait | bump | discardAdd | initiate => simp at hget
          | 9 =>
            have hd := vinv.wait9 h [] k hCN0 atPC
            simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hget
            cases fire with
            | store a' q m val =>
              simp only [Event.access.injEq] at hget; obtain ⟨_, rfl, _⟩ := hget
              simp only [AccessValue.store.injEq] at hd; subst hd
              refine ⟨by simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full0 ≠ tl04Out2)] using vinv.full0Val,
                by simpa [hPN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Full1 ≠ tl04Out2)] using vinv.full1Val,
                by have := vinv.empty0Val; rw [hCN0] at this
                   simpa [hCN1, launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Empty0 ≠ tl04Out2)] using this,
                fun h1 h2 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Out2)] using vinv.smem0_1 (hPN1 ▸ h1) (hPN1 ▸ h2),
                fun h1 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem0 ≠ tl04Out2)] using vinv.smem0_2 (hPN1 ▸ h1),
                fun h1 => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Smem1 ≠ tl04Out2)] using vinv.smem1_1 (hPN1 ▸ h1),
                keepProd.1, keepProd.2.1, keepProd.2.2,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 2 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 6 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ hp => (noReg 9 (by decide) _ hp).elim, fun _ _ _ _ hp => (noConsW _ _ _ hp).elim,
                fun _ => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out0 ≠ tl04Out2)] using vinv.out0 (by omega),
                fun _ => by simpa [launch, writes, DistState.cell_putCell_ne _ (by decide : tl04Out1 ≠ tl04Out2)] using vinv.out1 (by omega),
                fun _ => by simp [u', launch, writes, DistState.cell_putCell],
                fun _ => hPN1 ▸ vinv.ord1 (by omega), fun _ => by rw [hCN1]; omega,
                fun _ => hPN1 ▸ vinv.ord3 (by omega), fun _ => hPN1 ▸ vinv.ord4 (by omega)⟩
            | load | update | fence | wait | bump | discardAdd | initiate => simp at hget
          | _ + 10 => simp at hget

private theorem tl04ValInv_step {s u : Config PC} {c : Choice}
    (finv : FixedInv tl04Cut tl04FE s) (vinv : TL04ValInv s)
    (mv : step (launch tl04Cut) s c u) : TL04ValInv u := by
  cases mv with
  | @segment a pc seg mem atPC hseg _ _ hrun =>
    exact tl04ValInv_step_seg finv vinv atPC hseg hrun
  | @fire a h tl k final vs atPC owned fg =>
    obtain ⟨n, hlt, rfl, hact, hget, hk, hnoinit, hpre⟩ := (finv.pcs a).2.2 h tl k atPC
    cases fg with
    | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
      cases rest
      by_cases haP : a = tl04Prod
      · subst haP; exact tl04ValInv_step_prod vinv atPC hlt hget hpre fire
      · by_cases haC : a = tl04Cons
        · subst haC; exact tl04ValInv_step_cons vinv atPC hlt hget hk hpre fire
        · simp [tl04FE, haP, haC] at hget
  | @deliver pre post o b old hout _ _ _ _ _ _ => simp [finv.noPending] at hout

theorem tl04_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch tl04Cut) ((launch tl04Cut).initial (init tl04Cut)) cs f) (fin : Complete f) :
    observe tl04Obs f = [("out0", some 11), ("out1", some 22), ("out2", some 33)] := by
  have finv := fixedInv_run tl04Cut tl04FE run
  have vinv : TL04ValInv f := by
    have go : ∀ {s u : Config PC} {cs' : Schedule},
        Run (launch tl04Cut) s cs' u → FixedInv tl04Cut tl04FE s → TL04ValInv s → TL04ValInv u := by
      intro s u cs' r
      induction r with
      | nil _ => intro _ hv; exact hv
      | cons mv _ ih => intro hf hv; exact ih (fixedInv_step tl04Cut tl04FE hf mv) (tl04ValInv_step hf hv mv)
    exact go run (fixedInv_initial tl04Cut tl04FE) tl04ValInv_init
  have hpcC : f.pc tl04Cons = none := fin.1 tl04Cons
  have hCN10 : tl04CN f = 10 := by
    rcases (finv.pcs tl04Cons).1 hpcC with hfull | ⟨hstart, _⟩
    · exact tl04_len_of_take (Nat.le_refl _) (by simpa using hfull)
    · simp [launch, tl04Cut] at hstart
  simp only [observe, tl04Obs, List.map_cons, List.map_nil]
  rw [vinv.out0 (by omega), vinv.out1 (by omega), vinv.out2 (by omega)]
  rfl

theorem tl04_no_overwrite :
    ¬ ∃ cs f, Run (launch tl04Cut) ((launch tl04Cut).initial (init tl04Cut)) cs f ∧
      Complete f ∧ (f.mem.cell tl04Out0).readAs .nat = some 33 := by
  rintro ⟨cs, f, run, fin, h33⟩
  have h := tl04_outcome run fin
  simp [observe, tl04Obs] at h
  rw [h.1] at h33; cases h33

/-! ### TL-05: `T.Pipelined` stage reuse without `empty` barrier wait (FAIL, R(A19)) -/

def tl05Cut : Cut where
  scripts := [
    (tl04Prod, [
      put tl04Smem0 11, bumpWord tl04Full0 ctaRel .add 1,
      put tl04Smem1 22, bumpWord tl04Full1 ctaRel .add 1,
      put tl04Smem0 33, bumpWord tl04Full0 ctaRel .add 1
    ]),
    (tl04Cons, [
      poll tl04Full0 ctaAcq .ge 1, load tl04Smem0, save tl04Out0,
      poll tl04Full1 ctaAcq .ge 1, load tl04Smem1, save tl04Out1,
      poll tl04Full0 ctaAcq .ge 2, load tl04Smem0, save tl04Out2
    ])
  ]
  initial := [(tl04Smem0, 0), (tl04Smem1, 0), (tl04Full0, 0), (tl04Full1, 0),
              (tl04Out0, 0), (tl04Out1, 0), (tl04Out2, 0)]

private def tl05RaceSched : Schedule :=
  List.replicate 10 (.agent tl04Prod) ++ List.replicate 4 (.agent tl04Cons)

private def tl05OverwriteSched : Schedule :=
  List.replicate 13 (.agent tl04Prod) ++ List.replicate 19 (.agent tl04Cons)

theorem tl05_not_drf :
    (∃ sched final, Run (launch tl05Cut) ((launch tl05Cut).initial (init tl05Cut)) sched final ∧
      DataRace (launch tl05Cut) final.history) ∧ ¬ DRF (launch tl05Cut) (init tl05Cut) :=
  not_drf_of_sched tl05Cut tl05RaceSched (by decide +kernel)

theorem tl05_overwrite_reachable :
    ∃ sched final, Run (launch tl05Cut) ((launch tl05Cut).initial (init tl05Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tl04Out0).readAs .nat = some 33 := by
  obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_sched tl05Cut tl05OverwriteSched
    (fun f => (f.mem.cell tl04Out0).readAs .nat == some 33) (by decide +kernel)
  exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩

/-! ### TL-06: `T.Parallel` disjoint-lane non-interference (PASS, Q) -/

def tl06A0 : Addr := gAddr 0 "A" 0
def tl06A1 : Addr := gAddr 0 "A" 1
def tl06B0 : Addr := gAddr 0 "B" 0
def tl06B1 : Addr := gAddr 0 "B" 1

def tl06Cut : Cut where
  scripts := [
    (lane 0 0 0, [load tl06A0, save tl06B0 (· + 1)]),
    (lane 0 0 1, [load tl06A1, save tl06B1 (· + 1)])
  ]
  initial := [(tl06A0, 10), (tl06A1, 20), (tl06B0, 0), (tl06B1, 0)]

private def tl06E0 : List Event := [.access .load tl06A0 .plain, .access .store tl06B0 .plain]
private def tl06E1 : List Event := [.access .load tl06A1 .plain, .access .store tl06B1 .plain]

private def tl06FE : FixedEvents tl06Cut where
  events a := if a = lane 0 0 0 then tl06E0 else if a = lane 0 0 1 then tl06E1 else []
  tracked := []
  trackedInitZero _ hp := by cases hp
  trackedOnlyAdd1 _ _ _ _ hc := by cases hc
  matchScript a pc σ := by
    by_cases h0 : a = lane 0 0 0
    · subst h0
      have hlu : tl06Cut.scripts.lookup (lane 0 0 0) = some [load tl06A0, save tl06B0 (· + 1)] := rfl
      simp only [launch, hlu, Option.getD_some, ↓reduceIte, tl06E0]
      rcases pc with ⟨n, v⟩
      match n with | 0 | 1 => simp [load, save, issue] | n + 2 => simp
    · by_cases h1 : a = lane 0 0 1
      · subst h1
        have hlu : tl06Cut.scripts.lookup (lane 0 0 1) = some [load tl06A1, save tl06B1 (· + 1)] := rfl
        simp only [launch, hlu, Option.getD_some, h0, ↓reduceIte, tl06E1]
        rcases pc with ⟨n, v⟩
        match n with | 0 | 1 => simp [load, save, issue] | n + 2 => simp
      · have hlu : tl06Cut.scripts.lookup a = none := by simp [tl06Cut, List.lookup, beq_false_of_ne h0, beq_false_of_ne h1]
        simp [launch, hlu, h0, h1]

theorem tl06_drf : DRF (launch tl06Cut) (init tl06Cut) := by
  intro sched final run
  have inv := fixedInv_run tl06Cut tl06FE run
  have hne : lane 0 0 0 ≠ lane 0 0 1 := by decide
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, haccx, haccy, _, _, hnhb⟩
  obtain ⟨ax, ex, sx, rfl, _, hstx, hfex, hmemx⟩ := inv.access_step hxi haccx
  obtain ⟨ay, ey, sy, rfl, _, hsty, hfey, hmemy⟩ := inv.access_step hyj haccy
  by_cases hsame : ax = ay
  · subst hsame; exact hnhb (inv.po_of_lt hij (List.mem_of_getElem? hstx) (List.mem_of_getElem? hsty) p)
  have only01 : ∀ (a : Agent) (s : Nat) (ev : Event), (tl06FE.events a)[s]? = some ev → a = lane 0 0 0 ∨ a = lane 0 0 1 := by
    intro a s ev hfe
    by_cases h0 : a = lane 0 0 0
    · exact .inl h0
    · by_cases h1 : a = lane 0 0 1
      · exact .inr h1
      · simp [tl06FE, h0, h1] at hfe
  rcases only01 ax sx ex.event hfex with rfl | rfl <;>
    rcases only01 ay sy ey.event hfey with rfl | rfl
  · exact absurd rfl hsame
  · simp only [tl06FE, ↓reduceIte, tl06E0] at hfex
    simp only [tl06FE, hne.symm, ↓reduceIte, tl06E1] at hfey
    match sx, sy with
    | 0, 0 | 0, 1 | 1, 0 | 1, 1 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy
      obtain ⟨_, rfl, _⟩ := hmemx; obtain ⟨_, hp, _⟩ := hmemy
      simp [tl06A0, tl06A1, tl06B0, tl06B1, gAddr] at hp
    | _ + 2, _ | _, _ + 2 => simp at hfex hfey
  · simp only [tl06FE, hne.symm, ↓reduceIte, tl06E1] at hfex
    simp only [tl06FE, ↓reduceIte, tl06E0] at hfey
    match sx, sy with
    | 0, 0 | 0, 1 | 1, 0 | 1, 1 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy
      obtain ⟨_, rfl, _⟩ := hmemx; obtain ⟨_, hp, _⟩ := hmemy
      simp [tl06A0, tl06A1, tl06B0, tl06B1, gAddr] at hp
    | _ + 2, _ | _, _ + 2 => simp at hfex hfey
  · exact absurd rfl hsame

theorem tl06_completes : Completes (launch tl06Cut) (init tl06Cut) :=
  completes_of_findRun tl06Cut 16 tl06_drf (by decide +kernel)

def tl06Obs : List (String × Addr) := [("B0", tl06B0), ("B1", tl06B1)]

theorem tl06_report :
    (explore (explorer tl06Cut) (init tl06Cut) tl06Obs 16 Bool.true).truncated = Bool.false ∧
    (explore (explorer tl06Cut) (init tl06Cut) tl06Obs 16 Bool.true).finals =
      [[("B0", some 11), ("B1", some 21)]] := by decide +kernel

theorem tl06_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch tl06Cut) ((launch tl06Cut).initial (init tl06Cut)) cs f) (fin : Complete f) :
    observe tl06Obs f = [("B0", some 11), ("B1", some 21)] :=
  final_of_reduced tl06Cut tl06Obs 16 _ tl06_report run fin

/-! ### TL-07: `T.Parallel` aliased-lane conflicting writes (FAIL, Q) -/

def tl07C0 : Addr := gAddr 0 "C" 0

def tl07Cut : Cut where
  scripts := [
    (lane 0 0 0, [put tl07C0 10]),
    (lane 0 0 1, [put tl07C0 20])
  ]
  initial := [(tl07C0, 0)]

theorem tl07_not_drf :
    (∃ sched final, Run (launch tl07Cut) ((launch tl07Cut).initial (init tl07Cut)) sched final ∧
      DataRace (launch tl07Cut) final.history) ∧ ¬ DRF (launch tl07Cut) (init tl07Cut) :=
  not_drf_of_findRun tl07Cut 10 (by decide +kernel)

theorem tl07_both_values_reachable :
    (∃ sched final, Run (launch tl07Cut) ((launch tl07Cut).initial (init tl07Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tl07C0).readAs .nat = some 10) ∧
    (∃ sched final, Run (launch tl07Cut) ((launch tl07Cut).initial (init tl07Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tl07C0).readAs .nat = some 20) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun tl07Cut 10
      (fun f => (f.mem.cell tl07C0).readAs .nat == some 10) (by decide +kernel)
    exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩
  · obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun tl07Cut 10
      (fun f => (f.mem.cell tl07C0).readAs .nat == some 20) (by decide +kernel)
    exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩

/-! ### TL-08: `T.atomic_add` cross-CTA accumulation (PASS, Q) -/

def tl08Acc : Addr := gAddr 0 "acc" 0

def tl08Cut : Cut where
  scripts := [
    (ctaAg 0 0, [atomicAdd tl08Acc 3 gpuRelx]),
    (ctaAg 0 1, [atomicAdd tl08Acc 7 gpuRelx])
  ]
  initial := [(tl08Acc, 2)]

theorem tl08_drf : DRF (launch tl08Cut) (init tl08Cut) :=
  drf_of_checkAllRuns tl08Cut 12 (by decide +kernel)

theorem tl08_completes : Completes (launch tl08Cut) (init tl08Cut) :=
  completes_of_findRun tl08Cut 12 tl08_drf (by decide +kernel)

theorem tl08_report :
    (explore (explorer tl08Cut) (init tl08Cut) [("acc", tl08Acc)] 12 Bool.true).truncated = Bool.false ∧
    (explore (explorer tl08Cut) (init tl08Cut) [("acc", tl08Acc)] 12 Bool.true).finals =
      [[("acc", some 12)]] := by decide +kernel

theorem tl08_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch tl08Cut) ((launch tl08Cut).initial (init tl08Cut)) cs f) (fin : Complete f) :
    (f.mem.cell tl08Acc).readAs .nat = some 12 := by
  have h := final_of_reduced tl08Cut [("acc", tl08Acc)] 12 [("acc", some 12)] tl08_report run fin
  simpa [observe] using h

theorem tl08_no_lost_update :
    ¬ ∃ cs f, Run (launch tl08Cut) ((launch tl08Cut).initial (init tl08Cut)) cs f ∧
      Complete f ∧ ((f.mem.cell tl08Acc).readAs .nat = some 5 ∨ (f.mem.cell tl08Acc).readAs .nat = some 9) := by
  rintro ⟨cs, f, run, fin, hbad⟩
  have h12 := tl08_outcome run fin
  rcases hbad with h5 | h9 <;> rw [h12] at * <;> cases ‹_›

/-! ### TL-09: Plain non-atomic read-modify-write accumulation (FAIL, Q) -/

def tl09Cut : Cut where
  scripts := [
    (ctaAg 0 0, [load tl08Acc, save tl08Acc (· + 3)]),
    (ctaAg 0 1, [load tl08Acc, save tl08Acc (· + 7)])
  ]
  initial := [(tl08Acc, 2)]

theorem tl09_not_drf :
    (∃ sched final, Run (launch tl09Cut) ((launch tl09Cut).initial (init tl09Cut)) sched final ∧
      DataRace (launch tl09Cut) final.history) ∧ ¬ DRF (launch tl09Cut) (init tl09Cut) :=
  not_drf_of_findRun tl09Cut 16 (by decide +kernel)

theorem tl09_lost_update_reachable :
    (∃ sched final, Run (launch tl09Cut) ((launch tl09Cut).initial (init tl09Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tl08Acc).readAs .nat = some 5) ∧
    (∃ sched final, Run (launch tl09Cut) ((launch tl09Cut).initial (init tl09Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tl08Acc).readAs .nat = some 9) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun tl09Cut 16
      (fun f => (f.mem.cell tl08Acc).readAs .nat == some 5) (by decide +kernel)
    exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩
  · obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun tl09Cut 16
      (fun f => (f.mem.cell tl08Acc).readAs .nat == some 9) (by decide +kernel)
    exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩

/-! ### TL-10: `T.sync_threads()` block-level shared-memory visibility (PASS, R(D8)) -/

def tl10Phase : Counter := .phase (cta0 0) 2
def tl10L0 : Agent := lane 0 0 0
def tl10L1 : Agent := lane 0 0 1

def tl10Cut : Cut where
  scripts := [
    (tl10L0, [put tl01Smem 42, arrive tl10Phase ctaRel, leave tl10Phase ctaAcq 2]),
    (tl10L1, [arrive tl10Phase ctaRel, leave tl10Phase ctaAcq 2] ++ readOut tl01Smem tl01Out)
  ]
  rosters := [(tl10Phase, [tl10L0, tl10L1])]
  initial := [(tl01Smem, 0), (tl01Out, 0)]

private def tl10E0 : List Event :=
  [.access .store tl01Smem .plain, .bump ⟨tl10Phase, .add, 1, ctaRel⟩, .wait tl10Phase .ge 2 ctaAcq]

private def tl10E1 : List Event :=
  [.bump ⟨tl10Phase, .add, 1, ctaRel⟩, .wait tl10Phase .ge 2 ctaAcq,
   .access .load tl01Smem .plain, .access .store tl01Out .plain]

private def tl10FE : FixedEvents tl10Cut where
  events a := if a = tl10L0 then tl10E0 else if a = tl10L1 then tl10E1 else []
  tracked := [tl10Phase]
  trackedInitZero p hp := by simp [tl10Phase] at hp
  trackedOnlyAdd1 a ev hev c hc := by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc; subst hc
    by_cases h0 : a = tl10L0
    · subst h0
      simp only [↓reduceIte, tl10E0, List.mem_cons, List.not_mem_nil, or_false] at hev
      rcases hev with rfl | rfl | rfl <;>
        refine ⟨fun b hbm _ => by simp [Event.bump?] at hbm; try (subst hbm; exact ⟨rfl, rfl⟩),
          fun _ _ _ hceq _ _ => by simp [tl10Phase] at hceq⟩
    · by_cases h1 : a = tl10L1
      · subst h1
        simp only [h0, ↓reduceIte, tl10E1, List.mem_cons, List.not_mem_nil, or_false] at hev
        rcases hev with rfl | rfl | rfl | rfl <;>
          refine ⟨fun b hbm _ => by simp [Event.bump?] at hbm; try (subst hbm; exact ⟨rfl, rfl⟩),
            fun _ _ _ hceq _ _ => by simp [tl10Phase] at hceq⟩
      · simp [h0, h1] at hev
  matchScript a pc σ := by
    by_cases h0 : a = tl10L0
    · subst h0
      have hlu : tl10Cut.scripts.lookup tl10L0 =
          some [put tl01Smem 42, arrive tl10Phase ctaRel, leave tl10Phase ctaAcq 2] := rfl
      simp only [launch, hlu, Option.getD_some, ↓reduceIte, tl10E0]
      rcases pc with ⟨n, v⟩
      match n with | 0 | 1 | 2 => simp [put, arrive, leave, issue] | n + 3 => simp
    · by_cases h1 : a = tl10L1
      · subst h1
        have hlu : tl10Cut.scripts.lookup tl10L1 =
            some ([arrive tl10Phase ctaRel, leave tl10Phase ctaAcq 2] ++ readOut tl01Smem tl01Out) := rfl
        simp only [launch, hlu, Option.getD_some, h0, ↓reduceIte, tl10E1]
        rcases pc with ⟨n, v⟩
        match n with | 0 | 1 | 2 | 3 => simp [arrive, leave, readOut, load, save, issue] | n + 4 => simp [readOut]
      · have hlu : tl10Cut.scripts.lookup a = none := by simp [tl10Cut, List.lookup, beq_false_of_ne h0, beq_false_of_ne h1]
        simp [launch, hlu, h0, h1]

theorem tl10_drf : DRF (launch tl10Cut) (init tl10Cut) := by
  intro sched final run
  have inv := fixedInv_run tl10Cut tl10FE run
  have hne : tl10L0 ≠ tl10L1 := by decide
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, haccx, haccy, hw, hna, hnhb⟩
  obtain ⟨ax, ex, sx, rfl, hactx, hstx, hfex, hmemx⟩ := inv.access_step hxi haccx
  obtain ⟨ay, ey, sy, rfl, hacty, hsty, hfey, hmemy⟩ := inv.access_step hyj haccy
  by_cases hsame : ax = ay
  · subst hsame; exact hnhb (inv.po_of_lt hij (List.mem_of_getElem? hstx) (List.mem_of_getElem? hsty) p)
  have only01 : ∀ (a : Agent) (s : Nat) (ev : Event), (tl10FE.events a)[s]? = some ev → a = tl10L0 ∨ a = tl10L1 := by
    intro a s ev hfe
    by_cases h0 : a = tl10L0
    · exact .inl h0
    · by_cases h1 : a = tl10L1
      · exact .inr h1
      · simp [tl10FE, h0, h1] at hfe
  -- Only cross-agent cell accessed is `tl01Smem`: L0 step 0 (store) vs L1 step 2 (load).
  have hRound : ∀ (jW : Nat), (issuedByIdx tl10L1 final.history)[1]? = some (jW, .wait tl10Phase .ge 2 ctaAcq) →
      ∃ iA, (issuedByIdx tl10L0 final.history)[1]? = some (iA, .bump ⟨tl10Phase, .add, 1, ctaRel⟩) ∧
        HB (launch tl10Cut) final.history tl01Smem iA jW := by
    intro jW hjW
    obtain ⟨emW, hgjW, hevW⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hjW)
    have hactW := inv.actorsMatch _ (List.mem_of_getElem? hgjW) _ _ rfl
    have hevAtW : (final.history[jW]? >>= Occurrence.event?) = some (tl10L1, .wait tl10Phase .ge 2 ctaAcq) := by
      simp [hgjW, Occurrence.event?, hactW, hevW]
    have h2 : 2 ≤ addCount tl10Phase (final.history.take jW) :=
      inv.waitBounds jW tl10L1 tl10Phase .ge 2 ctaAcq (by simp [tl10FE]) hevAtW
    obtain ⟨k1, k2, x1, x2, ag1, ag2, ev1, ev2, b1, b2, hk12, hk2j,
      hg1, he1, hbm1, hbc1, _, _, hg2, he2, hbm2, hbc2, _, _⟩ := exists_two_bumps_before h2
    -- Extract L0's arrival among k1, k2
    have hOnly : ∀ ag ev, ev ∈ tl10FE.events ag → ∀ bm, ev.bump? = some bm → bm.counter = tl10Phase →
        (ag = tl10L0 ∨ ag = tl10L1) ∧ ev = .bump ⟨tl10Phase, .add, 1, ctaRel⟩ := by
      intro ag ev hev bm hbm hbc
      by_cases h0 : ag = tl10L0
      · subst h0; simp only [tl10FE, ↓reduceIte, tl10E0, List.mem_cons, List.not_mem_nil, or_false] at hev
        rcases hev with rfl | rfl | rfl <;> simp [Event.bump?] at hbm; exact ⟨.inl rfl, rfl⟩
      · by_cases h1 : ag = tl10L1
        · subst h1; simp only [tl10FE, h0, ↓reduceIte, tl10E1, List.mem_cons, List.not_mem_nil, or_false] at hev
          rcases hev with rfl | rfl | rfl | rfl <;> simp [Event.bump?] at hbm; exact ⟨.inr rfl, rfl⟩
        · simp [tl10FE, h0, h1] at hev
    have hOnce : ∀ ag, ag = tl10L0 ∨ ag = tl10L1 →
        ((tl10FE.events ag).countP fun ev => decide (ev.bump? = some ⟨tl10Phase, .add, 1, ctaRel⟩)) = 1 := by
      intro ag hag; rcases hag with rfl | rfl <;> decide
    have mkR : ∀ iA, (final.history[iA]? >>= Occurrence.event?) = some (tl10L0, .bump ⟨tl10Phase, .add, 1, ctaRel⟩) →
        HB (launch tl10Cut) final.history tl01Smem iA jW := by
      intro iA hiA
      have hr := two_member_roundEdge inv (c := tl10Phase) (a0 := tl10L0) (a1 := tl10L1)
        (a := tl10L0) (b := tl10L1) (mRel := ctaRel) (mAcq := ctaAcq) (p := tl01Smem)
        trivial (by simp [tl10FE]) hne (by rfl) (.inl rfl) (.inr rfl) hOnly hOnce hiA hevAtW
        ⟨rfl, rfl, by decide, by decide⟩
      have ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, hlt, hi', hj', _⟩ := hr
      obtain ⟨xi', hxi', _⟩ := Option.bind_eq_some_iff.mp hi'
      obtain ⟨xj', hxj', _⟩ := Option.bind_eq_some_iff.mp hj'
      exact .single ⟨xi', xj', hxi', hxj', hlt, .inr (.inl hr)⟩
    have findL0 : ∀ (k : Nat) (x : Occurrence) (ag : Agent) (ev : Event) (bm : Bump),
        final.history[k]? = some x → x.event? = some (ag, ev) →
        ev.bump? = some bm → bm.counter = tl10Phase →
        (ag = tl10L0 → (issuedByIdx tl10L0 final.history)[1]? = some (k, .bump ⟨tl10Phase, .add, 1, ctaRel⟩)) ∧
        (ag = tl10L1 → (issuedByIdx tl10L1 final.history)[0]? = some (k, .bump ⟨tl10Phase, .add, 1, ctaRel⟩)) ∧
        (ag = tl10L0 ∨ ag = tl10L1) ∧ ev = .bump ⟨tl10Phase, .add, 1, ctaRel⟩ := by
      intro k x ag ev bm hgk hxe hbm hbc
      cases x with
      | segment => simp [Occurrence.event?] at hxe
      | delivered a' tr s => exact absurd rfl (inv.noDelivered _ (List.mem_of_getElem? hgk) a' tr s)
      | issued p' em =>
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxe
        have hact := inv.actorsMatch _ (List.mem_of_getElem? hgk) p' em rfl
        rw [hact] at hxe; obtain ⟨hpa, hevE⟩ := hxe; subst hpa; subst hevE
        obtain ⟨s, hs⟩ := List.mem_iff_getElem?.mp (issuedByIdx_at_mem hgk)
        obtain ⟨n, _, hpref⟩ := inv.prefix_events p'
        have hmap : ((issuedByIdx p' final.history).map Prod.snd)[s]? = some em.event := by
          simp [List.getElem?_map, hs]
        rw [hpref] at hmap
        have hlt : s < n := by have := (List.getElem?_eq_some_iff.mp hmap).1; simp at this; omega
        rw [List.getElem?_take_of_lt hlt] at hmap
        obtain ⟨hag, heveq⟩ := hOnly p' em.event (List.mem_of_getElem? hmap) bm hbm hbc
        refine ⟨fun h0 => ?_, fun h1 => ?_, hag, heveq⟩
        · subst h0; simp only [tl10FE, ↓reduceIte, tl10E0] at hmap
          match s with
          | 0 | 2 => simp at hmap; rw [heveq] at hmap; cases hmap
          | 1 => simpa [heveq] using hs
          | s + 3 => simp at hmap
        · subst h1; simp only [tl10FE, hne.symm, ↓reduceIte, tl10E1] at hmap
          match s with
          | 1 | 2 | 3 => simp at hmap; rw [heveq] at hmap; cases hmap
          | 0 => simpa [heveq] using hs
          | s + 4 => simp at hmap
    obtain ⟨f10, f11, hag1, hev1⟩ := findL0 k1 x1 ag1 ev1 b1 hg1 he1 hbm1 hbc1
    obtain ⟨f20, f21, hag2, hev2⟩ := findL0 k2 x2 ag2 ev2 b2 hg2 he2 hbm2 hbc2
    rcases hag1 with rfl | rfl <;> rcases hag2 with rfl | rfl
    · have h1 := f10 rfl; have h2 := f20 rfl; rw [h1] at h2; cases h2; omega
    · exact ⟨k1, f10 rfl, mkR k1 (by simp [hg1, he1, hev1])⟩
    · exact ⟨k2, f20 rfl, mkR k2 (by simp [hg2, he2, hev2])⟩
    · have h1 := f11 rfl; have h2 := f21 rfl; rw [h1] at h2; cases h2; omega
  rcases only01 ax sx ex.event hfex with rfl | rfl <;>
    rcases only01 ay sy ey.event hfey with rfl | rfl
  · exact absurd rfl hsame
  · -- L0 vs L1: only common cell is tl01Smem (sx = 0, sy = 2)
    simp only [tl10FE, ↓reduceIte, tl10E0] at hfex
    simp only [tl10FE, hne.symm, ↓reduceIte, tl10E1] at hfey
    match sx, sy with
    | 0, 2 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨jW, ejW, hjW, hfejW, _, hpow⟩ := inv.earlier_step (k1 := 1) (by decide) hsty
      simp only [tl10FE, hne.symm, ↓reduceIte, tl10E1, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfejW; subst hfejW
      obtain ⟨iA, hiA, hrb⟩ := hRound jW hjW
      obtain ⟨i0, _, hi0, _, _, hpoi⟩ := inv.earlier_step (k1 := 0) (by decide) hiA
      rw [hstx] at hi0; cases hi0
      exact hnhb (((hpoi tl01Smem).trans hrb).trans (hpow tl01Smem))
    | 0, 0 | 0, 1 | 0, 3 | 1, 0 | 1, 1 | 1, 2 | 1, 3 | 2, 0 | 2, 1 | 2, 2 | 2, 3 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses, Bump.accesses, tl10Phase] at hmemx hmemy
      try (obtain ⟨_, rfl, _⟩ := hmemx; obtain ⟨_, hp, _⟩ := hmemy; simp [tl01Smem, tl01Out, sAddr, gAddr] at hp)
    | _ + 3, _ | _, _ + 4 => simp at hfex hfey
  · -- L1 vs L0: impossible (L0 step 0 < L1 step 2)
    simp only [tl10FE, hne.symm, ↓reduceIte, tl10E1] at hfex
    simp only [tl10FE, ↓reduceIte, tl10E0] at hfey
    match sx, sy with
    | 2, 0 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨jW, ejW, hjW, hfejW, _, hpow⟩ := inv.earlier_step (k1 := 1) (by decide) hstx
      simp only [tl10FE, hne.symm, ↓reduceIte, tl10E1, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfejW; subst hfejW
      obtain ⟨iA, hiA, hrb⟩ := hRound jW hjW
      obtain ⟨i0, _, hi0, _, _, hpoi⟩ := inv.earlier_step (k1 := 0) (by decide) hiA
      rw [hsty] at hi0; cases hi0
      have hji : j < i := (((hpoi tl01Smem).trans hrb).trans (hpow tl01Smem)).lt
      omega
    | 0, 0 | 0, 1 | 0, 2 | 1, 0 | 1, 1 | 1, 2 | 2, 1 | 2, 2 | 3, 0 | 3, 1 | 3, 2 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses, Bump.accesses, tl10Phase] at hmemx hmemy
      try (obtain ⟨_, rfl, _⟩ := hmemx; obtain ⟨_, hp, _⟩ := hmemy; simp [tl01Smem, tl01Out, sAddr, gAddr] at hp)
    | _ + 4, _ | _, _ + 3 => simp at hfex hfey
  · exact absurd rfl hsame

theorem tl10_completes : Completes (launch tl10Cut) (init tl10Cut) :=
  completes_of_findRun tl10Cut 20 tl10_drf (by decide +kernel)

theorem tl10_report :
    (explore (explorer tl10Cut) (init tl10Cut) [("out", tl01Out)] 20 Bool.true).truncated = Bool.false ∧
    (explore (explorer tl10Cut) (init tl10Cut) [("out", tl01Out)] 20 Bool.true).finals =
      [[("out", some 42)]] := by decide +kernel

theorem tl10_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch tl10Cut) ((launch tl10Cut).initial (init tl10Cut)) cs f) (fin : Complete f) :
    (f.mem.cell tl01Out).readAs .nat = some 42 := by
  have h := final_of_reduced tl10Cut [("out", tl01Out)] 20 [("out", some 42)] tl10_report run fin
  simpa [observe] using h

theorem tl10_no_stale :
    ¬ ∃ cs f, Run (launch tl10Cut) ((launch tl10Cut).initial (init tl10Cut)) cs f ∧
      Complete f ∧ (f.mem.cell tl01Out).readAs .nat = some 0 := by
  rintro ⟨cs, f, run, fin, h0⟩
  have h42 := tl10_outcome run fin
  rw [h42] at h0; cases h0

/-! ## 7. TileScale Litmus Entries (`TS-01` to `TS-10`, Hand-Written per #195 / #1606) -/

/-! ### Generic 2-agent sys release/acquire flag-MP DRF helper (`TS-01`, `TS-07`) -/

private structure FlagMPInv (t : Cut) (fe : FixedEvents t) (a0 a1 : Agent) (flag : Addr)
    (kRel kWait : Nat) (s : Config PC) : Prop where
  flagZeroOrRel : s.mem.cell flag = .of .nat 0 ∨
    ∃ (i : Nat), (issuedByIdx a0 s.history)[kRel]? = some (i, .access .store flag sysRel)
  waitHasRel : ∀ (w : Nat),
    (issuedByIdx a1 s.history)[kWait]? = some (w, .wait (.word flag) .eq 1 sysAcq) →
    ∃ (i : Nat), i < w ∧ (issuedByIdx a0 s.history)[kRel]? = some (i, .access .store flag sysRel)

private theorem flag_mp_drf (t : Cut) (fe : FixedEvents t) (a0 a1 : Agent) (flag : Addr)
    (kRel kWait : Nat) (hne : a0 ≠ a1)
    (hInit0 : (init t).cell flag = .of .nat 0)
    (hOnlyAgents : ∀ a, a ≠ a0 → a ≠ a1 → fe.events a = [])
    (hWaitAt : (fe.events a1)[kWait]? = some (.wait (.word flag) .eq 1 sysAcq))
    (hFlagWriter : ∀ a s ev, (fe.events a)[s]? = some ev →
      ∀ k m, (k, flag, m) ∈ ev.accesses → k.writes = Bool.true →
      a = a0 ∧ s = kRel ∧ ev = .access .store flag sysRel)
    (hFlagAccessAtomic : ∀ (a : Agent) (s : Nat) (ev : Event), (fe.events a)[s]? = some ev →
      ∀ (k : AccessKind) (m : Mode), (k, flag, m) ∈ ev.accesses → ∃ o, m = .atomic .sys o)
    (hSharedOrdered : ∀ s0 s1 e0 e1 p k0 k1 m0 m1,
      (fe.events a0)[s0]? = some e0 → (fe.events a1)[s1]? = some e1 →
      (k0, p, m0) ∈ e0.accesses → (k1, p, m1) ∈ e1.accesses →
      p ≠ flag → s0 < kRel ∧ kWait < s1) :
    DRF (launch t) (init t) := by
  have invInit : FlagMPInv t fe a0 a1 flag kRel kWait ((launch t).initial (init t)) :=
    ⟨.inl hInit0, by simp [Launch.initial, issuedByIdx]⟩
  have invStep : ∀ {s u : Config PC} {c : Choice},
      FixedInv t fe s → FlagMPInv t fe a0 a1 flag kRel kWait s →
      step (launch t) s c u → FlagMPInv t fe a0 a1 flag kRel kWait u := by
    intro s u c finv minv mv
    cases mv with
    | @segment a pc seg mem atPC hseg _ _ hrun =>
      have hmem : mem = s.mem := by subst hseg; simp [launch] at hrun; exact hrun.symm
      subst hmem
      refine ⟨?_, ?_⟩
      · simpa [issuedByIdx_append_seg] using minv.flagZeroOrRel
      · simpa [issuedByIdx_append_seg] using minv.waitHasRel
    | @fire a h tl k final vs atPC owned fg =>
      obtain ⟨n, hlt, rfl, hact, hget, hk, hnoinit, hpre⟩ := (finv.pcs a).2.2 h tl k atPC
      cases fg with
      | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
        cases rest
        have hlen : (issuedByIdx a s.history).length = n := by
          have := congrArg List.length hpre
          simp [List.length_take, Nat.min_eq_left (Nat.le_of_lt hlt)] at this; exact this
        have hLiftRel : (∃ (i : Nat), (issuedByIdx a0 s.history)[kRel]? = some (i, .access .store flag sysRel)) →
            ∃ (i : Nat), (issuedByIdx a0 (s.history ++ [.issued a h]))[kRel]? = some (i, .access .store flag sysRel) := by
          intro ⟨i, hi⟩
          rw [issuedByIdx_append_issued]
          by_cases ha : a = a0
          · subst ha; simp only [↓reduceIte]; exact ⟨i, list_getElem?_append_old hi⟩
          · simp only [ha, ↓reduceIte]; exact ⟨i, hi⟩
        refine ⟨?_, ?_⟩
        · rcases minv.flagZeroOrRel with h0 | hrel
          · cases fire with
            | load | fence | wait => left; exact h0
            | initiate => exact absurd rfl (hnoinit _)
            | store a' q m val =>
              by_cases hqf : q = flag
              · subst hqf
                obtain ⟨rfl, rfl, hev⟩ := hFlagWriter a n _ hget .store m (by simp [Event.accesses]) rfl
                simp only [Event.access.injEq] at hev; obtain ⟨_, _, rfl⟩ := hev
                right
                rw [issuedByIdx_append_issued]; simp only [↓reduceIte]
                exact ⟨s.history.length, by rw [List.getElem?_append_right (Nat.le_of_eq hlen), hlen, Nat.sub_self]; rfl⟩
              · left; simpa [launch, writes, DistState.cell_putCell_ne _ (Ne.symm hqf)] using h0
            | update a' q m f =>
              by_cases hqf : q = flag
              · subst hqf
                obtain ⟨_, _, bad⟩ := hFlagWriter a n _ hget .update m (by simp [Event.accesses]) rfl
                cases bad
              · left; simpa [launch, writes, DistState.cell_putCell_ne _ (Ne.symm hqf)] using h0
            | bump a' b old hread =>
              cases hbc : b.counter with
              | word q =>
                by_cases hqf : q = flag
                · subst hqf
                  obtain ⟨_, _, bad⟩ := hFlagWriter a n _ hget b.op.kind b.mode
                    (by simp [Event.accesses, Bump.accesses, hbc]) (by cases b.op <;> rfl)
                  cases bad
                · left; simpa [bumpMem, hbc, launch, writes, DistState.cell_putCell_ne _ (Ne.symm hqf)] using h0
              | phase _ _ | rendezvous _ | delivered _ => left; simpa [bumpMem, hbc] using h0
            | discardAdd a' q amt m old hread =>
              by_cases hqf : q = flag
              · subst hqf
                obtain ⟨_, _, bad⟩ := hFlagWriter a n _ hget .update m
                  (by simp [Event.accesses, Bump.accesses, SignalOp.kind]) rfl
                cases bad
              · left; simpa [launch, writes, DistState.cell_putCell_ne _ (Ne.symm hqf)] using h0
          · exact .inr (hLiftRel hrel)
        · intro w hw
          rw [issuedByIdx_append_issued] at hw
          by_cases ha1 : a = a1
          · subst ha1; simp only [↓reduceIte] at hw
            rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨hkw, hpair⟩
            · obtain ⟨i, hiw, hi⟩ := minv.waitHasRel w hw'
              rw [issuedByIdx_append_issued]; simp only [hne.symm, ↓reduceIte]
              exact ⟨i, hiw, hi⟩
            · simp only [Prod.mk.injEq] at hpair
              obtain ⟨rfl, hevW⟩ := hpair
              cases fire with
              | wait a' cw cmp nw mw old hread henab =>
                simp only [Event.wait.injEq] at hevW; obtain ⟨rfl, rfl, rfl, rfl⟩ := hevW
                rcases minv.flagZeroOrRel with h0 | ⟨i, hi⟩
                · simp [Machine.count?, h0, MemCell.readAs_of_same] at hread
                  subst hread; simp [Cmp.holds] at henab
                · obtain ⟨em, hgi, _⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hi)
                  have hilt : i < s.history.length := (List.getElem?_eq_some_iff.mp hgi).1
                  rw [issuedByIdx_append_issued]; simp only [hne.symm, ↓reduceIte]
                  exact ⟨i, hilt, hi⟩
              | load | store | update | fence | bump | discardAdd | initiate => cases hevW
          · simp only [ha1, ↓reduceIte] at hw
            obtain ⟨i, hiw, hi⟩ := minv.waitHasRel w hw
            obtain ⟨i', hi'⟩ := hLiftRel ⟨i, hi⟩
            have heq : i = i' := by
              rw [issuedByIdx_append_issued] at hi'
              by_cases ha0 : a = a0
              · subst ha0; simp only [↓reduceIte] at hi'
                rw [list_getElem?_append_old hi] at hi'; cases hi'; rfl
              · simp only [ha0, ↓reduceIte] at hi'; rw [hi] at hi'; cases hi'; rfl
            subst heq; exact ⟨i, hiw, hi'⟩
    | @deliver pre post o b old hout _ _ _ _ _ _ => simp [finv.noPending] at hout
  intro sched final run
  have finv := fixedInv_run t fe run
  have minv : FlagMPInv t fe a0 a1 flag kRel kWait final := by
    have go : ∀ {s u : Config PC} {cs' : Schedule},
        Run (launch t) s cs' u → FixedInv t fe s → FlagMPInv t fe a0 a1 flag kRel kWait s →
        FlagMPInv t fe a0 a1 flag kRel kWait u := by
      intro s u cs' r
      induction r with
      | nil _ => intro _ hm; exact hm
      | cons mv _ ih => intro hf hm; exact ih (fixedInv_step t fe hf mv) (invStep hf hm mv)
    exact go run (fixedInv_initial t fe) invInit
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, haccx, haccy, hw, hna, hnhb⟩
  obtain ⟨ax, ex, sx, rfl, hactx, hstx, hfex, hmemx⟩ := finv.access_step hxi haccx
  obtain ⟨ay, ey, sy, rfl, hacty, hsty, hfey, hmemy⟩ := finv.access_step hyj haccy
  by_cases hsame : ax = ay
  · subst hsame; exact hnhb (finv.po_of_lt hij (List.mem_of_getElem? hstx) (List.mem_of_getElem? hsty) p)
  have only01 : ∀ (a : Agent) (s : Nat) (ev : Event), (fe.events a)[s]? = some ev → a = a0 ∨ a = a1 := by
    intro a s ev hfe
    by_cases h0 : a = a0
    · exact .inl h0
    · by_cases h1 : a = a1
      · exact .inr h1
      · rw [hOnlyAgents a h0 h1] at hfe; simp at hfe
  by_cases hpf : p = flag
  · subst hpf
    obtain ⟨ox, rfl⟩ := hFlagAccessAtomic ax sx ex.event hfex k m hmemx
    obtain ⟨oy, rfl⟩ := hFlagAccessAtomic ay sy ey.event hfey k' m' hmemy
    exact absurd (show Mode.AtomicFor _ _ (.atomic .sys ox) (.atomic .sys oy) from ⟨trivial, trivial⟩)
      (by simpa [Occurrence.owner, hactx, hacty] using hna)
  · have hSync : ∀ w, (issuedByIdx a1 final.history)[kWait]? = some (w, .wait (.word flag) .eq 1 sysAcq) →
        ∃ iR, (issuedByIdx a0 final.history)[kRel]? = some (iR, .access .store flag sysRel) ∧
          HB (launch t) final.history p iR w := by
      intro w hw'
      obtain ⟨iR, hiRw, hiR⟩ := minv.waitHasRel w hw'
      obtain ⟨emR, hgiR, hevR⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hiR)
      obtain ⟨emW, hgw, hevW⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hw')
      have hactR := finv.actorsMatch _ (List.mem_of_getElem? hgiR) _ _ rfl
      have hactW := finv.actorsMatch _ (List.mem_of_getElem? hgw) _ _ rfl
      refine ⟨iR, hiR, ?_⟩
      apply SyncEdge.hb_of_readsFrom (c := .word flag) (m := sysRel)
        (rel := (a0, .access .store flag sysRel)) (acq := (a1, .wait (.word flag) .eq 1 sysAcq))
      · exact ⟨.word flag, sysRel, sysAcq, rfl, rfl, ⟨rfl, rfl, trivial, trivial⟩⟩
      · simp [hgiR, Occurrence.event?, hactR, hevR]
      · simp [hgw, Occurrence.event?, hactW, hevW]
      · rfl
      · refine ⟨hiRw, ?_, by simp [Counter.IsBarrier]⟩
        intro u z hiRu _ hzu ka ma haccZ hwrZ
        obtain ⟨az, ez, sz, rfl, _, hstz, hfez, hmemz⟩ := finv.access_step hzu haccZ
        obtain ⟨rfl, rfl, hevz⟩ := hFlagWriter az sz ez.event hfez ka ma hmemz hwrZ
        rw [hiR] at hstz; have := (Prod.mk.inj (Option.some.inj hstz)).1; omega
    rcases only01 ax sx ex.event hfex with rfl | rfl <;>
      rcases only01 ay sy ey.event hfey with rfl | rfl
    · exact absurd rfl hsame
    · obtain ⟨hs0, hs1⟩ := hSharedOrdered sx sy ex.event ey.event p k k' m m' hfex hfey hmemx hmemy hpf
      obtain ⟨w, ew, hw', hfew, _, hpow⟩ := finv.earlier_step hs1 hsty
      rw [hWaitAt] at hfew; cases hfew
      obtain ⟨iR, hiR, hsync⟩ := hSync w hw'
      obtain ⟨i0, _, hi0, _, _, hpoi⟩ := finv.earlier_step hs0 hiR
      rw [hstx] at hi0; cases hi0
      exact hnhb (((hpoi p).trans hsync).trans (hpow p))
    · obtain ⟨hs0, hs1⟩ := hSharedOrdered sy sx ey.event ex.event p k' k m' m hfey hfex hmemy hmemx hpf
      obtain ⟨w, ew, hw', hfew, _, hpow⟩ := finv.earlier_step hs1 hstx
      rw [hWaitAt] at hfew; cases hfew
      obtain ⟨iR, hiR, hsync⟩ := hSync w hw'
      obtain ⟨j0, _, hj0, _, _, hpoj⟩ := finv.earlier_step hs0 hiR
      rw [hsty] at hj0; cases hj0
      have hji : j < i := (((hpoj p).trans hsync).trans (hpow p)).lt
      omega
    · exact absurd rfl hsame

/-! ### TS-01: `T.put_block` + `T.st(sys, release)` + `T.wait_eq(sys, acquire)` (PASS, R(A1 c, A8)) -/

def tsSrc0 : Addr := gAddr 0 "src" 0
def tsBuf0 : Addr := gAddr 0 "buf" 0
def tsBuf1 : Addr := gAddr 1 "buf" 0
def tsFlag1 : Addr := gAddr 1 "flag" 0
def tsSig2 : Addr := gAddr 2 "sig" 0
def tsOut0 : Addr := gAddr 0 "out" 0
def tsOut1 : Addr := gAddr 1 "out" 0
def tsOut2 : Addr := gAddr 2 "out" 0
def tsAcc1 : Addr := gAddr 1 "acc" 0

def ts01Cut : Cut where
  scripts := [
    (ctaAg 0, [load tsSrc0, save tsBuf1, put tsFlag1 1 sysRel]),
    (ctaAg 1, [poll tsFlag1 sysAcq .eq 1] ++ readOut tsBuf1 tsOut1)
  ]
  initial := [(tsSrc0, 42), (tsBuf1, 0), (tsFlag1, 0), (tsOut1, 0)]

private def ts01E0 : List Event :=
  [.access .load tsSrc0 .plain, .access .store tsBuf1 .plain, .access .store tsFlag1 sysRel]
private def ts01E1 : List Event :=
  [.wait (.word tsFlag1) .eq 1 sysAcq, .access .load tsBuf1 .plain, .access .store tsOut1 .plain]

private def ts01FE : FixedEvents ts01Cut where
  events a := if a = ctaAg 0 then ts01E0 else if a = ctaAg 1 then ts01E1 else []
  tracked := []
  trackedInitZero _ hp := by cases hp
  trackedOnlyAdd1 _ _ _ _ hc := by cases hc
  matchScript a pc σ := by
    by_cases h0 : a = ctaAg 0
    · subst h0
      have hlu : ts01Cut.scripts.lookup (ctaAg 0) = some [load tsSrc0, save tsBuf1, put tsFlag1 1 sysRel] := rfl
      simp only [launch, hlu, Option.getD_some, ↓reduceIte, ts01E0]
      rcases pc with ⟨n, v⟩
      match n with | 0 | 1 | 2 => simp [load, save, put, issue] | n + 3 => simp
    · by_cases h1 : a = ctaAg 1
      · subst h1
        have hlu : ts01Cut.scripts.lookup (ctaAg 1) =
            some ([poll tsFlag1 sysAcq .eq 1] ++ readOut tsBuf1 tsOut1) := rfl
        simp only [launch, hlu, Option.getD_some, h0, ↓reduceIte, ts01E1]
        rcases pc with ⟨n, v⟩
        match n with | 0 | 1 | 2 => simp [poll, readOut, load, save, issue] | n + 3 => simp [readOut]
      · have hlu : ts01Cut.scripts.lookup a = none := by simp [ts01Cut, List.lookup, beq_false_of_ne h0, beq_false_of_ne h1]
        simp [launch, hlu, h0, h1]

theorem ts01_drf : DRF (launch ts01Cut) (init ts01Cut) := by
  have hne : ctaAg 0 ≠ ctaAg 1 := by decide
  refine flag_mp_drf ts01Cut ts01FE (ctaAg 0) (ctaAg 1) tsFlag1 2 0 hne rfl
    (fun a h0 h1 => by simp [ts01FE, h0, h1]) (by simp [ts01FE, hne.symm, ts01E1]) ?_ ?_ ?_
  · intro a s ev hfe k m hmem hwr
    by_cases h0 : a = ctaAg 0
    · subst h0; simp only [ts01FE, ↓reduceIte, ts01E0] at hfe
      match s with
      | 0 | 1 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, hp, _⟩ := hmem; exact absurd hp (by decide)
      | 2 => simp at hfe; exact ⟨rfl, rfl, hfe.symm⟩
      | _ + 3 => simp at hfe
    · by_cases h1 : a = ctaAg 1
      · subst h1; simp only [ts01FE, h0, ↓reduceIte, ts01E1] at hfe
        match s with
        | 0 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨rfl, _, _⟩ := hmem; simp [AccessKind.writes] at hwr
        | 1 | 2 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, hp, _⟩ := hmem; exact absurd hp (by decide)
        | _ + 3 => simp at hfe
      · simp [ts01FE, h0, h1] at hfe
  · intro a s ev hfe k m hmem
    by_cases h0 : a = ctaAg 0
    · subst h0; simp only [ts01FE, ↓reduceIte, ts01E0] at hfe
      match s with
      | 0 | 1 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, hp, _⟩ := hmem; exact absurd hp (by decide)
      | 2 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, _, rfl⟩ := hmem; exact ⟨.release, rfl⟩
      | _ + 3 => simp at hfe
    · by_cases h1 : a = ctaAg 1
      · subst h1; simp only [ts01FE, h0, ↓reduceIte, ts01E1] at hfe
        match s with
        | 0 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, _, rfl⟩ := hmem; exact ⟨.acquire, rfl⟩
        | 1 | 2 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, hp, _⟩ := hmem; exact absurd hp (by decide)
        | _ + 3 => simp at hfe
      · simp [ts01FE, h0, h1] at hfe
  · intro s0 s1 e0 e1 p k0 k1 m0 m1 h0 h1 hm0 hm1 hpf
    simp only [ts01FE, ↓reduceIte, ts01E0] at h0
    simp only [ts01FE, hne.symm, ↓reduceIte, ts01E1] at h1
    match s0, s1 with
    | 1, 1 => exact ⟨by decide, by decide⟩
    | 0, 0 | 0, 1 | 0, 2 | 1, 0 | 1, 2 | 2, 0 | 2, 1 | 2, 2 =>
      simp at h0 h1; rw [← h0] at hm0; rw [← h1] at hm1
      simp [Event.accesses] at hm0 hm1
      obtain ⟨_, rfl, _⟩ := hm0; obtain ⟨_, hp, _⟩ := hm1
      first | exact absurd rfl hpf | exact absurd hp (by decide)
    | _ + 3, _ | _, _ + 3 => simp at h0 h1

theorem ts01_completes : Completes (launch ts01Cut) (init ts01Cut) :=
  completes_of_findRun ts01Cut 20 ts01_drf (by decide +kernel)

theorem ts01_report :
    (explore (explorer ts01Cut) (init ts01Cut) [("out", tsOut1)] 20 Bool.true).truncated = Bool.false ∧
    (explore (explorer ts01Cut) (init ts01Cut) [("out", tsOut1)] 20 Bool.true).finals =
      [[("out", some 42)]] := by decide +kernel

theorem ts01_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch ts01Cut) ((launch ts01Cut).initial (init ts01Cut)) cs f) (fin : Complete f) :
    (f.mem.cell tsOut1).readAs .nat = some 42 := by
  have h := final_of_reduced ts01Cut [("out", tsOut1)] 20 [("out", some 42)] ts01_report run fin
  simpa [observe] using h

theorem ts01_no_stale :
    ¬ ∃ cs f, Run (launch ts01Cut) ((launch ts01Cut).initial (init ts01Cut)) cs f ∧
      Complete f ∧ (f.mem.cell tsOut1).readAs .nat = some 0 := by
  rintro ⟨cs, f, run, fin, h0⟩
  have h42 := ts01_outcome run fin
  rw [h42] at h0; cases h0

/-! ### TS-02: `T.put_block` with missing `T.wait_eq` (FAIL, Q) -/

def ts02Cut : Cut where
  scripts := [
    (ctaAg 0, [load tsSrc0, save tsBuf1, put tsFlag1 1 sysRel]),
    (ctaAg 1, readOut tsBuf1 tsOut1)
  ]
  initial := [(tsSrc0, 42), (tsBuf1, 0), (tsFlag1, 0), (tsOut1, 0)]

theorem ts02_not_drf :
    (∃ sched final, Run (launch ts02Cut) ((launch ts02Cut).initial (init ts02Cut)) sched final ∧
      DataRace (launch ts02Cut) final.history) ∧ ¬ DRF (launch ts02Cut) (init ts02Cut) :=
  not_drf_of_findRun ts02Cut 16 (by decide +kernel)

theorem ts02_stale_reachable :
    ∃ sched final, Run (launch ts02Cut) ((launch ts02Cut).initial (init ts02Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tsOut1).readAs .nat = some 0 := by
  obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun ts02Cut 16
    (fun f => (f.mem.cell tsOut1).readAs .nat == some 0) (by decide +kernel)
  exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩

/-! ### TS-03: `T.get_block` after `put`/`quiet`/signal on a third rank (D2: `.global` vs `.ownRank`) -/

def ts03Count : Bump := ⟨.delivered (ctaAg 0), .add, 1, shRel⟩

def ts03Cut (reach : ShmemReach) : Cut where
  scripts := [
    (ctaAg 0, [transfer tsSrc0 tsBuf1 Bool.true ts03Count, quietOp (ctaAg 0), bumpWord tsSig2 shRel .set 1]),
    (ctaAg 2, [poll tsSig2 shAcq .eq 1] ++ readOut tsBuf1 tsOut2)
  ]
  reach := reach
  initial := [(tsSrc0, 42), (tsBuf1, 0), (tsSig2, 0), (tsOut2, 0)]

private def ts03Tr : Transfer := ⟨[tsSrc0], [tsBuf1], Bool.true, some ts03Count⟩
private def ts03SigBump : Bump := ⟨.word tsSig2, .set, 1, shRel⟩

private structure TS03Inv (s : Config PC) : Prop where
  delivCnt : ∃ d : Bool,
    (d = Bool.true ↔ ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st)) ∧
    Counter.value 0 s.trace (.delivered (ctaAg 0)) = if d then 1 else 0
  delivUnique : ∀ (i j s1 s2 : Nat),
    s.history[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr s1) →
    s.history[j]? = some (Occurrence.delivered (ctaAg 0) ts03Tr s2) → i = j
  sigVal : s.mem.cell tsSig2 = .of .nat 0 ∨
    ∃ (r : Nat) (er : Emission), s.history[r]? = some (Occurrence.issued (ctaAg 0) er) ∧
      er.actor = ctaAg 0 ∧ er.event = Event.bump ts03SigBump
  sigUnique : ∀ (i j : Nat) (e1 e2 : Emission),
    s.history[i]? = some (Occurrence.issued (ctaAg 0) e1) → e1.event = Event.bump ts03SigBump →
    s.history[j]? = some (Occurrence.issued (ctaAg 0) e2) → e2.event = Event.bump ts03SigBump → i = j
  pendShape : s.pending = [] ∨
    (∃ (st : Nat), s.pending = [⟨ctaAg 0, ts03Tr, st, none⟩] ∧
      ¬ ∃ (i st' : Nat), s.history[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st'))
  pc0 :
    ((∃ (v : Nat), s.pc (ctaAg 0) = some (.ready (0, v))) ∨
     (∃ k, s.pc (ctaAg 0) = some (.waiting ⟨ctaAg 0, .initiate ts03Tr, .noValue⟩ [] k) ∧ ∀ vs, (k vs).1 = 1)) ∧
      s.pending = [] ∧ ¬ (∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st)) ∧
      ¬ (∃ (r : Nat) (er : Emission), s.history[r]? = some (Occurrence.issued (ctaAg 0) er) ∧ er.event = Event.bump ts03SigBump) ∨
    ((∃ (v : Nat), s.pc (ctaAg 0) = some (.ready (1, v))) ∨
     (∃ k, s.pc (ctaAg 0) = some (.waiting ⟨ctaAg 0, .wait (.delivered (ctaAg 0)) .ge 1 shAcq, .noValue⟩ [] k) ∧ ∀ vs, (k vs).1 = 2)) ∧
      ¬ (∃ (r : Nat) (er : Emission), s.history[r]? = some (Occurrence.issued (ctaAg 0) er) ∧ er.event = Event.bump ts03SigBump) ∨
    ((∃ (q : Nat) (eq : Emission), s.history[q]? = some (Occurrence.issued (ctaAg 0) eq) ∧ eq.actor = ctaAg 0 ∧
        eq.event = Event.wait (.delivered (ctaAg 0)) .ge 1 shAcq) ∧
      (((∃ (v : Nat), s.pc (ctaAg 0) = some (.ready (2, v))) ∨
        (∃ k, s.pc (ctaAg 0) = some (.waiting ⟨ctaAg 0, .bump ts03SigBump, .noValue⟩ [] k) ∧ ∀ vs, (k vs).1 = 3)) ∧
         ¬ (∃ (r : Nat) (er : Emission), s.history[r]? = some (Occurrence.issued (ctaAg 0) er) ∧ er.event = Event.bump ts03SigBump) ∨
       (∃ (n v : Nat), 3 ≤ n ∧ s.pc (ctaAg 0) = some (.ready (n, v))) ∨
       s.pc (ctaAg 0) = none))
  pc2 :
    (∃ (v : Nat), s.pc (ctaAg 2) = some (.ready (0, v))) ∨
    (∃ k, s.pc (ctaAg 2) = some (.waiting ⟨ctaAg 2, .wait (.word tsSig2) .eq 1 shAcq, .noValue⟩ [] k) ∧ ∀ vs, (k vs).1 = 1) ∨
    ((∃ (w : Nat) (ew : Emission), s.history[w]? = some (Occurrence.issued (ctaAg 2) ew) ∧ ew.actor = ctaAg 2 ∧
        ew.event = Event.wait (.word tsSig2) .eq 1 shAcq) ∧
      ((∃ (v : Nat), s.pc (ctaAg 2) = some (.ready (1, v))) ∨
       (∃ k, s.pc (ctaAg 2) = some (.waiting ⟨ctaAg 2, .access .load tsBuf1 .plain, .noValue⟩ [] k) ∧ ∀ vs, (k vs).1 = 2) ∨
       (∃ (v : Nat), s.pc (ctaAg 2) = some (.ready (2, v))) ∨
       (∃ d k, s.pc (ctaAg 2) = some (.waiting ⟨ctaAg 2, .access .store tsOut2 .plain, d⟩ [] k) ∧ ∀ vs, (k vs).1 = 3) ∨
       (∃ (n v : Nat), 3 ≤ n ∧ s.pc (ctaAg 2) = some (.ready (n, v))) ∨
       s.pc (ctaAg 2) = none))
  otherPC : ∀ a, a ≠ ctaAg 0 → a ≠ ctaAg 2 → s.pc a = none
  occShape : ∀ x ∈ s.history,
    (∃ a, x = .segment a ∅ ∅) ∨
    (∃ st, x = .delivered (ctaAg 0) ts03Tr st) ∨
    (∃ e, x = .issued (ctaAg 0) e ∧ e.actor = ctaAg 0 ∧
      (e.event = .initiate ts03Tr ∨
       e.event = .wait (.delivered (ctaAg 0)) .ge 1 shAcq ∨
       e.event = .bump ts03SigBump)) ∨
    (∃ e, x = .issued (ctaAg 2) e ∧ e.actor = ctaAg 2 ∧
      (e.event = .wait (.word tsSig2) .eq 1 shAcq ∨
       e.event = .access .load tsBuf1 .plain ∨
       e.event = .access .store tsOut2 .plain))
  quietAfterDeliv : ∀ (q : Nat) (eq : Emission),
    s.history[q]? = some (Occurrence.issued (ctaAg 0) eq) →
    eq.event = Event.wait (.delivered (ctaAg 0)) .ge 1 shAcq →
    ∃ (i st : Nat), i < q ∧ s.history[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st)
  sigAfterQuiet : ∀ (r : Nat) (er : Emission),
    s.history[r]? = some (Occurrence.issued (ctaAg 0) er) →
    er.event = Event.bump ts03SigBump →
    ∃ (q : Nat) (eq : Emission), q < r ∧ s.history[q]? = some (Occurrence.issued (ctaAg 0) eq) ∧
      eq.actor = ctaAg 0 ∧ eq.event = Event.wait (.delivered (ctaAg 0)) .ge 1 shAcq
  waitAfterSig : ∀ (w : Nat) (ew : Emission),
    s.history[w]? = some (Occurrence.issued (ctaAg 2) ew) →
    ew.event = Event.wait (.word tsSig2) .eq 1 shAcq →
    ∃ (r : Nat) (er : Emission), r < w ∧ s.history[r]? = some (Occurrence.issued (ctaAg 0) er) ∧
      er.actor = ctaAg 0 ∧ er.event = Event.bump ts03SigBump
  loadAfterWait : ∀ (j : Nat) (ej : Emission),
    s.history[j]? = some (Occurrence.issued (ctaAg 2) ej) →
    ej.event = Event.access .load tsBuf1 .plain →
    ∃ (w : Nat) (ew : Emission), w < j ∧ s.history[w]? = some (Occurrence.issued (ctaAg 2) ew) ∧
      ew.actor = ctaAg 2 ∧ ew.event = Event.wait (.word tsSig2) .eq 1 shAcq

private theorem ts03Inv_init : TS03Inv ((launch (ts03Cut .global)).initial (init (ts03Cut .global))) := by
  refine ⟨⟨Bool.false, by simp [Launch.initial], rfl⟩, by simp [Launch.initial], .inl rfl,
    by simp [Launch.initial], .inl rfl, ?_, ?_, ?_, by simp [Launch.initial],
    by simp [Launch.initial], by simp [Launch.initial], by simp [Launch.initial], by simp [Launch.initial]⟩
  · left; exact ⟨.inl ⟨0, rfl⟩, rfl, by simp [Launch.initial], by simp [Launch.initial]⟩
  · left; exact ⟨0, rfl⟩
  · intro a h0 h2; simp [Launch.initial, launch, ts03Cut, h0, h2]

private theorem ts03Inv_step {s u : Config PC} {c : Choice}
    (inv : TS03Inv s) (mv : step (launch (ts03Cut .global)) s c u) : TS03Inv u := by
  have hne02 : ctaAg 0 ≠ ctaAg 2 := by decide
  have hlu0 : (ts03Cut .global).scripts.lookup (ctaAg 0) =
      some [transfer tsSrc0 tsBuf1 Bool.true ts03Count, quietOp (ctaAg 0), bumpWord tsSig2 shRel .set 1] := rfl
  have hlu2 : (ts03Cut .global).scripts.lookup (ctaAg 2) =
      some ([poll tsSig2 shAcq .eq 1] ++ readOut tsBuf1 tsOut2) := rfl
  have liftDeliv : ∀ (occ : Occurrence), (∀ st, occ ≠ .delivered (ctaAg 0) ts03Tr st) →
      (¬ ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st)) →
      ¬ ∃ (i st : Nat), (s.history ++ [occ])[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st) := by
    intro occ hne hno ⟨i, st, hi⟩
    rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
    · exact hno ⟨i, st, hi'⟩
    · exact hne st rfl
  have liftSig : ∀ (occ : Occurrence), (∀ e, occ = .issued (ctaAg 0) e → e.event ≠ .bump ts03SigBump) →
      (¬ ∃ (r : Nat) (er : Emission), s.history[r]? = some (Occurrence.issued (ctaAg 0) er) ∧ er.event = Event.bump ts03SigBump) →
      ¬ ∃ (r : Nat) (er : Emission), (s.history ++ [occ])[r]? = some (Occurrence.issued (ctaAg 0) er) ∧ er.event = Event.bump ts03SigBump := by
    intro occ hne hno ⟨r, er, hr, he⟩
    rcases list_getElem?_append_cases hr with ⟨_, hr'⟩ | ⟨_, rfl⟩
    · exact hno ⟨r, er, hr', he⟩
    · exact hne er rfl he
  cases mv with
  | @segment a pc seg mem atPC hseg _ _ hrun =>
    have hmem : mem = s.mem := by subst hseg; simp [launch] at hrun; exact hrun.symm
    subst hmem
    let occ : Occurrence := .segment a (seg.reads s.mem) (seg.writes s.mem)
    have hnd : ∀ st, occ ≠ .delivered (ctaAg 0) ts03Tr st := fun _ h => by simp [occ] at h
    have hns : ∀ e, occ = .issued (ctaAg 0) e → e.event ≠ .bump ts03SigBump := fun _ h => by simp [occ] at h
    have hdel : ∃ d : Bool,
        (d = Bool.true ↔ ∃ (i st : Nat), (s.history ++ [occ])[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st)) ∧
        Counter.value 0 ((s.history ++ [occ]).filterMap Occurrence.event?) (.delivered (ctaAg 0)) = if d then 1 else 0 := by
      obtain ⟨d, hd, hcv⟩ := inv.delivCnt
      refine ⟨d, ?_, by simpa [Machine.trace, occ, List.filterMap_append, Occurrence.event?] using hcv⟩
      constructor
      · intro h; obtain ⟨i, st, hi⟩ := hd.mp h; exact ⟨i, st, list_getElem?_append_old hi⟩
      · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
        · exact hd.mpr ⟨i, st, hi'⟩
        · exact (hnd st heq.symm).elim
    have hdu : ∀ (i j s1 s2 : Nat),
        (s.history ++ [occ])[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr s1) →
        (s.history ++ [occ])[j]? = some (Occurrence.delivered (ctaAg 0) ts03Tr s2) → i = j := by
      intro i j s1 s2 hi hj
      rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
      · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
        · exact inv.delivUnique i j s1 s2 hi' hj'
        · exact (hnd s2 heq.symm).elim
      · exact (hnd s1 heq.symm).elim
    have hsv : s.mem.cell tsSig2 = .of .nat 0 ∨
        ∃ (r : Nat) (er : Emission), (s.history ++ [occ])[r]? = some (Occurrence.issued (ctaAg 0) er) ∧
          er.actor = ctaAg 0 ∧ er.event = Event.bump ts03SigBump := by
      rcases inv.sigVal with h0 | ⟨r, er, hr, ha', he'⟩
      · exact .inl h0
      · exact .inr ⟨r, er, list_getElem?_append_old hr, ha', he'⟩
    have hsu : ∀ (i j : Nat) (e1 e2 : Emission),
        (s.history ++ [occ])[i]? = some (Occurrence.issued (ctaAg 0) e1) → e1.event = Event.bump ts03SigBump →
        (s.history ++ [occ])[j]? = some (Occurrence.issued (ctaAg 0) e2) → e2.event = Event.bump ts03SigBump → i = j := by
      intro i j e1 e2 hi he1 hj he2
      rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
      · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
        · exact inv.sigUnique i j e1 e2 hi' he1 hj' he2
        · exact (hns e2 heq.symm he2).elim
      · exact (hns e1 heq.symm he1).elim
    have hps : s.pending = [] ∨
        (∃ (st : Nat), s.pending = [⟨ctaAg 0, ts03Tr, st, none⟩] ∧
          ¬ ∃ (i st' : Nat), (s.history ++ [occ])[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st')) := by
      rcases inv.pendShape with h | ⟨st, hp, hnd'⟩
      · exact .inl h
      · exact .inr ⟨st, hp, liftDeliv occ hnd hnd'⟩
    have hocc : ∀ x ∈ s.history ++ [occ],
        (∃ a', x = .segment a' ∅ ∅) ∨ (∃ st, x = .delivered (ctaAg 0) ts03Tr st) ∨
        (∃ e, x = .issued (ctaAg 0) e ∧ e.actor = ctaAg 0 ∧
          (e.event = .initiate ts03Tr ∨ e.event = .wait (.delivered (ctaAg 0)) .ge 1 shAcq ∨ e.event = .bump ts03SigBump)) ∨
        (∃ e, x = .issued (ctaAg 2) e ∧ e.actor = ctaAg 2 ∧
          (e.event = .wait (.word tsSig2) .eq 1 shAcq ∨ e.event = .access .load tsBuf1 .plain ∨ e.event = .access .store tsOut2 .plain)) := by
      intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.occShape x hx
      · left; exact ⟨a, by subst hseg; rfl⟩
    have hqd : ∀ (q : Nat) (eq : Emission), (s.history ++ [occ])[q]? = some (Occurrence.issued (ctaAg 0) eq) →
        eq.event = Event.wait (.delivered (ctaAg 0)) .ge 1 shAcq →
        ∃ (i st : Nat), i < q ∧ (s.history ++ [occ])[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st) := by
      intro q eq hq heq
      rcases list_getElem?_append_cases hq with ⟨_, hq'⟩ | ⟨_, hbad⟩
      · obtain ⟨i, st, hiq, hi⟩ := inv.quietAfterDeliv q eq hq' heq; exact ⟨i, st, hiq, list_getElem?_append_old hi⟩
      · simp [occ] at hbad
    have hsq : ∀ (r : Nat) (er : Emission), (s.history ++ [occ])[r]? = some (Occurrence.issued (ctaAg 0) er) →
        er.event = Event.bump ts03SigBump →
        ∃ (q : Nat) (eq : Emission), q < r ∧ (s.history ++ [occ])[q]? = some (Occurrence.issued (ctaAg 0) eq) ∧
          eq.actor = ctaAg 0 ∧ eq.event = Event.wait (.delivered (ctaAg 0)) .ge 1 shAcq := by
      intro r er hr her
      rcases list_getElem?_append_cases hr with ⟨_, hr'⟩ | ⟨_, hbad⟩
      · obtain ⟨q, eq, hqr, hq, ha', he'⟩ := inv.sigAfterQuiet r er hr' her; exact ⟨q, eq, hqr, list_getElem?_append_old hq, ha', he'⟩
      · simp [occ] at hbad
    have hws : ∀ (w : Nat) (ew : Emission), (s.history ++ [occ])[w]? = some (Occurrence.issued (ctaAg 2) ew) →
        ew.event = Event.wait (.word tsSig2) .eq 1 shAcq →
        ∃ (r : Nat) (er : Emission), r < w ∧ (s.history ++ [occ])[r]? = some (Occurrence.issued (ctaAg 0) er) ∧
          er.actor = ctaAg 0 ∧ er.event = Event.bump ts03SigBump := by
      intro w ew hw hew
      rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
      · obtain ⟨r, er, hrw, hr, ha', he'⟩ := inv.waitAfterSig w ew hw' hew; exact ⟨r, er, hrw, list_getElem?_append_old hr, ha', he'⟩
      · simp [occ] at hbad
    have hlw : ∀ (j : Nat) (ej : Emission), (s.history ++ [occ])[j]? = some (Occurrence.issued (ctaAg 2) ej) →
        ej.event = Event.access .load tsBuf1 .plain →
        ∃ (w : Nat) (ew : Emission), w < j ∧ (s.history ++ [occ])[w]? = some (Occurrence.issued (ctaAg 2) ew) ∧
          ew.actor = ctaAg 2 ∧ ew.event = Event.wait (.word tsSig2) .eq 1 shAcq := by
      intro j ej hj hej
      rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
      · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadAfterWait j ej hj' hej; exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
      · simp [occ] at hbad
    by_cases ha0 : a = ctaAg 0
    · subst ha0
      refine ⟨hdel, hdu, hsv, hsu, hps, ?_, ?_, ?_, hocc, hqd, hsq, hws, hlw⟩
      · simp only [Function.update_self]
        rcases inv.pc0 with ⟨⟨v, hp⟩ | ⟨k, hp, _⟩, hpe, hnd', hns'⟩ | ⟨⟨v, hp⟩ | ⟨k, hp, _⟩, hns'⟩ | ⟨⟨q, eq, hq, ha', he'⟩, hrest⟩
        · rw [hp] at atPC; cases atPC
          left; exact ⟨.inr ⟨_, rfl, fun _ => rfl⟩, hpe, liftDeliv occ hnd hnd', liftSig occ hns hns'⟩
        · rw [hp] at atPC; cases atPC
        · rw [hp] at atPC; cases atPC
          right; left; exact ⟨.inr ⟨_, rfl, fun _ => rfl⟩, liftSig occ hns hns'⟩
        · rw [hp] at atPC; cases atPC
        · right; right; refine ⟨⟨q, eq, list_getElem?_append_old hq, ha', he'⟩, ?_⟩
          rcases hrest with ⟨⟨v, hp⟩ | ⟨k, hp, _⟩, hns'⟩ | ⟨n, v, hn, hp⟩ | hp
          · rw [hp] at atPC; cases atPC
            left; exact ⟨.inr ⟨_, rfl, fun _ => rfl⟩, liftSig occ hns hns'⟩
          · rw [hp] at atPC; cases atPC
          · rw [hp] at atPC; cases atPC
            right; right
            have hge3 : [transfer tsSrc0 tsBuf1 Bool.true ts03Count, quietOp (ctaAg 0), bumpWord tsSig2 shRel .set 1][n]? = none :=
              List.getElem?_eq_none (by simp; omega)
            simp only [launch, hlu0, Option.getD_some, hge3, Next.cursor]
          · rw [hp] at atPC; cases atPC
      · simp only [Function.update_of_ne hne02.symm]
        rcases inv.pc2 with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hr⟩
        · exact .inl h0
        · exact .inr (.inl h1)
        · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hr⟩)
      · intro a' h0 h2; simp only [Function.update_of_ne h0]; exact inv.otherPC a' h0 h2
    · by_cases ha2 : a = ctaAg 2
      · subst ha2
        refine ⟨hdel, hdu, hsv, hsu, hps, ?_, ?_, ?_, hocc, hqd, hsq, hws, hlw⟩
        · simp only [Function.update_of_ne hne02]
          rcases inv.pc0 with ⟨h0, hpe, hnd', hns'⟩ | ⟨h1, hns'⟩ | ⟨⟨q, eq, hq, ha', he'⟩, hrest⟩
          · exact .inl ⟨h0, hpe, liftDeliv occ hnd hnd', liftSig occ hns hns'⟩
          · exact .inr (.inl ⟨h1, liftSig occ hns hns'⟩)
          · refine .inr (.inr ⟨⟨q, eq, list_getElem?_append_old hq, ha', he'⟩, ?_⟩)
            rcases hrest with ⟨h2, hns'⟩ | h3 | h4
            · exact .inl ⟨h2, liftSig occ hns hns'⟩
            · exact .inr (.inl h3)
            · exact .inr (.inr h4)
        · simp only [Function.update_self]
          rcases inv.pc2 with ⟨v, hp⟩ | ⟨k, hp, _⟩ | ⟨⟨w, ew, hw, ha', he'⟩, hrest⟩
          · rw [hp] at atPC; cases atPC
            right; left; exact ⟨_, rfl, fun _ => rfl⟩
          · rw [hp] at atPC; cases atPC
          · right; right; refine ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, ?_⟩
            rcases hrest with ⟨v, hp⟩ | ⟨k, hp, _⟩ | ⟨v, hp⟩ | ⟨d, k, hp, _⟩ | ⟨n, v, hn, hp⟩ | hp
            · rw [hp] at atPC; cases atPC; right; left; exact ⟨_, rfl, fun _ => rfl⟩
            · rw [hp] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC; right; right; right; left; exact ⟨_, _, rfl, fun _ => rfl⟩
            · rw [hp] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC
              right; right; right; right; right
              have hge3 : ([poll tsSig2 shAcq .eq 1] ++ readOut tsBuf1 tsOut2)[n]? = none :=
                List.getElem?_eq_none (by simp [readOut]; omega)
              simp only [launch, hlu2, Option.getD_some, hge3, Next.cursor]
            · rw [hp] at atPC; cases atPC
        · intro a' h0 h2; simp only [Function.update_of_ne h2]; exact inv.otherPC a' h0 h2
      · rw [inv.otherPC a ha0 ha2] at atPC; cases atPC
  | @fire a h tl k final vs atPC owned fg =>
    have htlNil : tl = [] := by
      by_cases ha0 : a = ctaAg 0
      · subst ha0
        rcases inv.pc0 with ⟨⟨_, hp⟩ | ⟨_, hp, _⟩, _, _, _⟩ | ⟨⟨_, hp⟩ | ⟨_, hp, _⟩, _⟩ | ⟨_, ⟨⟨_, hp⟩ | ⟨_, hp, _⟩, _⟩ | ⟨_, _, _, hp⟩ | hp⟩ <;>
          (rw [hp] at atPC; cases atPC; try rfl)
      · by_cases ha2 : a = ctaAg 2
        · subst ha2
          rcases inv.pc2 with ⟨_, hp⟩ | ⟨_, hp, _⟩ | ⟨_, ⟨_, hp⟩ | ⟨_, hp, _⟩ | ⟨_, hp⟩ | ⟨_, _, hp, _⟩ | ⟨_, _, _, hp⟩ | hp⟩ <;>
            (rw [hp] at atPC; cases atPC; try rfl)
        · rw [inv.otherPC a ha0 ha2] at atPC; cases atPC
    subst htlNil
    cases fg with
    | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
      cases rest
      by_cases ha0 : a = ctaAg 0
      · subst ha0
        rcases inv.pc0 with ⟨⟨v0, hp⟩ | ⟨k0, hp, hk0⟩, hpe, hnd', hns'⟩ | ⟨⟨v0, hp⟩ | ⟨k0, hp, hk0⟩, hns'⟩ | ⟨hQEx, hrest⟩
        · rw [hp] at atPC; cases atPC
        · rw [hp] at atPC; cases atPC
          cases fire with
          | initiate a' tr hsz =>
            let occ : Occurrence := .issued (ctaAg 0) ⟨ctaAg 0, .initiate ts03Tr, .noValue⟩
            have hnd : ∀ st, occ ≠ .delivered (ctaAg 0) ts03Tr st := fun _ h => by simp [occ] at h
            have hns : ∀ e, occ = .issued (ctaAg 0) e → e.event ≠ .bump ts03SigBump := fun e h => by simp [occ] at h; rw [← h]; intro bad; cases bad
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · obtain ⟨d, hd, hcv⟩ := inv.delivCnt
              refine ⟨d, ?_, ?_⟩
              · constructor
                · intro h'; obtain ⟨i, st, hi⟩ := hd.mp h'; exact ⟨i, st, list_getElem?_append_old hi⟩
                · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
                  · exact hd.mpr ⟨i, st, hi'⟩
                  · cases heq
              · have htr : ∀ ps, Machine.trace ⟨s.mem, s.history ++ [occ], ps⟩ = s.trace ++ [(ctaAg 0, .initiate ts03Tr)] := by
                  intro ps; simp [Machine.trace, occ, Occurrence.event?]
                rw [htr, counter_value_append_one]; simpa [Event.bump?] using hcv
            · intro i j s1 s2 hi hj
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
                · exact inv.delivUnique i j s1 s2 hi' hj'
                · cases heq
              · cases heq
            · rcases inv.sigVal with h0 | ⟨r, er, hr, ha', he'⟩
              · exact .inl h0
              · exact .inr ⟨r, er, list_getElem?_append_old hr, ha', he'⟩
            · intro i j e1 e2 hi he1 hj he2
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
                · exact inv.sigUnique i j e1 e2 hi' he1 hj' he2
                · exact (hns e2 heq.symm he2).elim
              · exact (hns e1 heq.symm he1).elim
            · right; exact ⟨s.history.length, by simp [hpe, ts03Tr], liftDeliv occ hnd hnd'⟩
            · right; left
              refine ⟨.inl ⟨(k [none]).2, ?_⟩, liftSig occ hns hns'⟩
              simp only [Function.update_self]; have := hk0 [none]; rcases hk' : k [none] with ⟨fst, snd⟩
              simp [hk'] at this; subst this; rfl
            · simp only [Function.update_of_ne hne02.symm]
              rcases inv.pc2 with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hr⟩
              · exact .inl h0
              · exact .inr (.inl h1)
              · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hr⟩)
            · intro a'' h0 h2; simp only [Function.update_of_ne h0]; exact inv.otherPC a'' h0 h2
            · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.occShape x hx
              · right; right; left; exact ⟨_, rfl, rfl, .inl rfl⟩
            · intro q eq hq heq
              rcases list_getElem?_append_cases hq with ⟨_, hq'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hiq, hi⟩ := inv.quietAfterDeliv q eq hq' heq; exact ⟨i, st, hiq, list_getElem?_append_old hi⟩
              · cases hbad; cases heq
            · intro r er hr her
              rcases list_getElem?_append_cases hr with ⟨_, hr'⟩ | ⟨_, hbad⟩
              · obtain ⟨q, eq, hqr, hq, ha', he'⟩ := inv.sigAfterQuiet r er hr' her; exact ⟨q, eq, hqr, list_getElem?_append_old hq, ha', he'⟩
              · cases hbad; cases her
            · intro w ew hw hew
              rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
              · obtain ⟨r, er, hrw, hr, ha', he'⟩ := inv.waitAfterSig w ew hw' hew; exact ⟨r, er, hrw, list_getElem?_append_old hr, ha', he'⟩
              · cases hbad
            · intro j ej hj hej
              rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadAfterWait j ej hj' hej; exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
              · cases hbad
        · rw [hp] at atPC; cases atPC
        · rw [hp] at atPC; cases atPC
          cases fire with
          | wait a' cw cmp nw mw old hread henab =>
            let occ : Occurrence := .issued (ctaAg 0) ⟨ctaAg 0, .wait (.delivered (ctaAg 0)) .ge 1 shAcq, .noValue⟩
            have hnd : ∀ st, occ ≠ .delivered (ctaAg 0) ts03Tr st := fun _ h => by simp [occ] at h
            have hns : ∀ e, occ = .issued (ctaAg 0) e → e.event ≠ .bump ts03SigBump := fun e h => by simp [occ] at h; rw [← h]; intro bad; cases bad
            have hDelEx : ∃ (i st : Nat), s.history[i]? = some (Occurrence.delivered (ctaAg 0) ts03Tr st) := by
              obtain ⟨d, hd, hcv⟩ := inv.delivCnt
              have hinit0 : (launch (ts03Cut .global)).initialCount = 0 := by funext c'; cases c' <;> rfl
              simp only [Machine.count?, hinit0, Option.some.injEq] at hread
              rw [hcv] at hread
              by_cases hdt : d = Bool.true
              · exact hd.mp hdt
              · have hdf : d = Bool.false := Bool.eq_false_iff.mpr hdt
                subst hdf; simp at hread; subst hread; simp [Cmp.holds] at henab
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · obtain ⟨d, hd, hcv⟩ := inv.delivCnt
              refine ⟨d, ?_, ?_⟩
              · constructor
                · intro h'; obtain ⟨i, st, hi⟩ := hd.mp h'; exact ⟨i, st, list_getElem?_append_old hi⟩
                · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
                  · exact hd.mpr ⟨i, st, hi'⟩
                  · cases heq
              · have htr : Machine.trace ⟨s.mem, s.history ++ [occ], s.pending⟩ = s.trace ++ [(ctaAg 0, .wait (.delivered (ctaAg 0)) .ge 1 shAcq)] := by
                  simp [Machine.trace, occ, Occurrence.event?]
                rw [htr, counter_value_append_one]; simpa [Event.bump?] using hcv
            · intro i j s1 s2 hi hj
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
                · exact inv.delivUnique i j s1 s2 hi' hj'
                · cases heq
              · cases heq
            · rcases inv.sigVal with h0 | ⟨r, er, hr, ha', he'⟩
              · exact .inl h0
              · exact .inr ⟨r, er, list_getElem?_append_old hr, ha', he'⟩
            · intro i j e1 e2 hi he1 hj he2
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
                · exact inv.sigUnique i j e1 e2 hi' he1 hj' he2
                · exact (hns e2 heq.symm he2).elim
              · exact (hns e1 heq.symm he1).elim
            · rcases inv.pendShape with h | ⟨st, hp', hnd'⟩
              · exact .inl h
              · exact .inr ⟨st, hp', liftDeliv occ hnd hnd'⟩
            · right; right
              refine ⟨⟨s.history.length, ⟨ctaAg 0, .wait (.delivered (ctaAg 0)) .ge 1 shAcq, .noValue⟩, by simp, rfl, rfl⟩,
                .inl ⟨.inl ⟨(k [none]).2, ?_⟩, liftSig occ hns hns'⟩⟩
              simp only [Function.update_self]; have := hk0 [none]; rcases hk' : k [none] with ⟨fst, snd⟩
              simp [hk'] at this; subst this; rfl
            · simp only [Function.update_of_ne hne02.symm]
              rcases inv.pc2 with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hr⟩
              · exact .inl h0
              · exact .inr (.inl h1)
              · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hr⟩)
            · intro a'' h0 h2; simp only [Function.update_of_ne h0]; exact inv.otherPC a'' h0 h2
            · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.occShape x hx
              · right; right; left; exact ⟨_, rfl, rfl, .inr (.inl rfl)⟩
            · intro q eq hq heq
              rcases list_getElem?_append_cases hq with ⟨_, hq'⟩ | ⟨rfl, hEq⟩
              · obtain ⟨i, st, hiq, hi⟩ := inv.quietAfterDeliv q eq hq' heq; exact ⟨i, st, hiq, list_getElem?_append_old hi⟩
              · obtain ⟨i, st, hi⟩ := hDelEx
                exact ⟨i, st, (List.getElem?_eq_some_iff.mp hi).1, list_getElem?_append_old hi⟩
            · intro r er hr her
              rcases list_getElem?_append_cases hr with ⟨_, hr'⟩ | ⟨_, hbad⟩
              · obtain ⟨q, eq, hqr, hq, ha', he'⟩ := inv.sigAfterQuiet r er hr' her; exact ⟨q, eq, hqr, list_getElem?_append_old hq, ha', he'⟩
              · cases hbad; cases her
            · intro w ew hw hew
              rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
              · obtain ⟨r, er, hrw, hr, ha', he'⟩ := inv.waitAfterSig w ew hw' hew; exact ⟨r, er, hrw, list_getElem?_append_old hr, ha', he'⟩
              · cases hbad
            · intro j ej hj hej
              rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadAfterWait j ej hj' hej; exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
              · cases hbad
        · rcases hrest with ⟨⟨v0, hp⟩ | ⟨k0, hp, hk0⟩, hns'⟩ | ⟨n, v0, _, hp⟩ | hp
          · rw [hp] at atPC; cases atPC
          · rw [hp] at atPC; cases atPC
            cases fire with
            | bump a' b0 old hread =>
              let occ : Occurrence := .issued (ctaAg 0) ⟨ctaAg 0, .bump ts03SigBump, .noValue⟩
              have hnd : ∀ st, occ ≠ .delivered (ctaAg 0) ts03Tr st := fun _ h => by simp [occ] at h
              obtain ⟨q0, eq0, hq0, ha0', he0'⟩ := hQEx
              refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · obtain ⟨d, hd, hcv⟩ := inv.delivCnt
                refine ⟨d, ?_, ?_⟩
                · constructor
                  · intro h'; obtain ⟨i, st, hi⟩ := hd.mp h'; exact ⟨i, st, list_getElem?_append_old hi⟩
                  · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
                    · exact hd.mpr ⟨i, st, hi'⟩
                    · cases heq
                · have htr : ∀ m, Machine.trace ⟨m, s.history ++ [occ], s.pending⟩ = s.trace ++ [(ctaAg 0, .bump ts03SigBump)] := by
                    intro m; simp [Machine.trace, occ, Occurrence.event?]
                  rw [htr, counter_value_append_one]; simpa [Event.bump?, ts03SigBump] using hcv
              · intro i j s1 s2 hi hj
                rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
                · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
                  · exact inv.delivUnique i j s1 s2 hi' hj'
                  · cases heq
                · cases heq
              · right; exact ⟨s.history.length, ⟨ctaAg 0, .bump ts03SigBump, .noValue⟩, by simp, rfl, rfl⟩
              · intro i j e1 e2 hi he1 hj he2
                rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, _⟩
                · exact (hns' ⟨i, e1, hi', he1⟩).elim
                · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
                  · exact (hns' ⟨j, e2, hj', he2⟩).elim
                  · rfl
              · rcases inv.pendShape with h | ⟨st, hp', hnd'⟩
                · exact .inl h
                · exact .inr ⟨st, hp', liftDeliv occ hnd hnd'⟩
              · right; right
                refine ⟨⟨q0, eq0, list_getElem?_append_old hq0, ha0', he0'⟩, .inr (.inl ?_)⟩
                simp only [Function.update_self]; exact ⟨_, _, by rw [hk0], rfl⟩
              · simp only [Function.update_of_ne hne02.symm]
                rcases inv.pc2 with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hr⟩
                · exact .inl h0
                · exact .inr (.inl h1)
                · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hr⟩)
              · intro a'' h0 h2; simp only [Function.update_of_ne h0]; exact inv.otherPC a'' h0 h2
              · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.occShape x hx
                · right; right; left; exact ⟨_, rfl, rfl, .inr (.inr rfl)⟩
              · intro q eq hq heq
                rcases list_getElem?_append_cases hq with ⟨_, hq'⟩ | ⟨_, hbad⟩
                · obtain ⟨i, st, hiq, hi⟩ := inv.quietAfterDeliv q eq hq' heq; exact ⟨i, st, hiq, list_getElem?_append_old hi⟩
                · cases hbad; cases heq
              · intro r er hr her
                rcases list_getElem?_append_cases hr with ⟨_, hr'⟩ | ⟨rfl, _⟩
                · obtain ⟨q, eq, hqr, hq, ha', he'⟩ := inv.sigAfterQuiet r er hr' her; exact ⟨q, eq, hqr, list_getElem?_append_old hq, ha', he'⟩
                · exact ⟨q0, eq0, (List.getElem?_eq_some_iff.mp hq0).1, list_getElem?_append_old hq0, ha0', he0'⟩
              · intro w ew hw hew
                rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
                · obtain ⟨r, er, hrw, hr, ha', he'⟩ := inv.waitAfterSig w ew hw' hew; exact ⟨r, er, hrw, list_getElem?_append_old hr, ha', he'⟩
                · cases hbad
              · intro j ej hj hej
                rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
                · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadAfterWait j ej hj' hej; exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
                · cases hbad
          · rw [hp] at atPC; cases atPC
          · rw [hp] at atPC; cases atPC
      · by_cases ha2 : a = ctaAg 2
        · subst ha2
          have common2 : ∀ (em : Emission) (mem' : DistState),
              em.actor = ctaAg 2 →
              mem'.cell tsSig2 = s.mem.cell tsSig2 →
              em.event.bump? = none →
              (em.event = .wait (.word tsSig2) .eq 1 shAcq ∨
               em.event = .access .load tsBuf1 .plain ∨
               em.event = .access .store tsOut2 .plain) →
              (em.event = .wait (.word tsSig2) .eq 1 shAcq →
                ∃ (r : Nat) (er : Emission), s.history[r]? = some (Occurrence.issued (ctaAg 0) er) ∧
                  er.actor = ctaAg 0 ∧ er.event = Event.bump ts03SigBump) →
              (em.event = .access .load tsBuf1 .plain →
                ∃ (w : Nat) (ew : Emission), s.history[w]? = some (Occurrence.issued (ctaAg 2) ew) ∧
                  ew.actor = ctaAg 2 ∧ ew.event = Event.wait (.word tsSig2) .eq 1 shAcq) →
              ∀ (pc' : Option (Cursor PC)),
              ((∃ (v : Nat), pc' = some (.ready (0, v))) ∨
               (∃ k', pc' = some (.waiting ⟨ctaAg 2, .wait (.word tsSig2) .eq 1 shAcq, .noValue⟩ [] k') ∧ ∀ vs, (k' vs).1 = 1) ∨
               ((∃ (w : Nat) (ew : Emission), (s.history ++ [.issued (ctaAg 2) em])[w]? = some (Occurrence.issued (ctaAg 2) ew) ∧
                   ew.actor = ctaAg 2 ∧ ew.event = Event.wait (.word tsSig2) .eq 1 shAcq) ∧
                 ((∃ (v : Nat), pc' = some (.ready (1, v))) ∨
                  (∃ k', pc' = some (.waiting ⟨ctaAg 2, .access .load tsBuf1 .plain, .noValue⟩ [] k') ∧ ∀ vs, (k' vs).1 = 2) ∨
                  (∃ (v : Nat), pc' = some (.ready (2, v))) ∨
                  (∃ d k', pc' = some (.waiting ⟨ctaAg 2, .access .store tsOut2 .plain, d⟩ [] k') ∧ ∀ vs, (k' vs).1 = 3) ∨
                  (∃ (n v : Nat), 3 ≤ n ∧ pc' = some (.ready (n, v))) ∨
                  pc' = none))) →
              TS03Inv { mem := mem', history := s.history ++ [.issued (ctaAg 2) em], pending := s.pending,
                        pc := Function.update s.pc (ctaAg 2) pc' } := by
            intro em mem' hact hcellEq hnobump hevSh hwsNew hlwNew pc' hpc'
            let occ : Occurrence := .issued (ctaAg 2) em
            have hnd : ∀ st, occ ≠ .delivered (ctaAg 0) ts03Tr st := fun _ h => by simp [occ] at h
            have hns : ∀ e, occ = .issued (ctaAg 0) e → e.event ≠ .bump ts03SigBump := fun _ h => by simp [occ] at h; exact (ha0 h.1).elim
            refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · obtain ⟨d, hd, hcv⟩ := inv.delivCnt
              refine ⟨d, ?_, ?_⟩
              · constructor
                · intro h'; obtain ⟨i, st, hi⟩ := hd.mp h'; exact ⟨i, st, list_getElem?_append_old hi⟩
                · intro ⟨i, st, hi⟩; rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
                  · exact hd.mpr ⟨i, st, hi'⟩
                  · cases heq
              · have htr : Machine.trace ⟨mem', s.history ++ [occ], s.pending⟩ = s.trace ++ [(em.actor, em.event)] := by
                  simp [Machine.trace, occ, Occurrence.event?]
                rw [htr, counter_value_append_one]; simpa [hnobump] using hcv
            · intro i j s1 s2 hi hj
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
                · exact inv.delivUnique i j s1 s2 hi' hj'
                · cases heq
              · cases heq
            · rcases inv.sigVal with h0 | ⟨r, er, hr, ha', he'⟩
              · exact .inl (hcellEq.trans h0)
              · exact .inr ⟨r, er, list_getElem?_append_old hr, ha', he'⟩
            · intro i j e1 e2 hi he1 hj he2
              rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
                · exact inv.sigUnique i j e1 e2 hi' he1 hj' he2
                · exact (hns e2 heq.symm he2).elim
              · exact (hns e1 heq.symm he1).elim
            · rcases inv.pendShape with h | ⟨st, hp', hnd'⟩
              · exact .inl h
              · exact .inr ⟨st, hp', liftDeliv occ hnd hnd'⟩
            · simp only [Function.update_of_ne hne02]
              rcases inv.pc0 with ⟨h0, hpe, hnd', hns'⟩ | ⟨h1, hns'⟩ | ⟨⟨q, eq, hq, ha', he'⟩, hrest⟩
              · exact .inl ⟨h0, hpe, liftDeliv occ hnd hnd', liftSig occ hns hns'⟩
              · exact .inr (.inl ⟨h1, liftSig occ hns hns'⟩)
              · refine .inr (.inr ⟨⟨q, eq, list_getElem?_append_old hq, ha', he'⟩, ?_⟩)
                rcases hrest with ⟨h2, hns'⟩ | h3 | h4
                · exact .inl ⟨h2, liftSig occ hns hns'⟩
                · exact .inr (.inl h3)
                · exact .inr (.inr h4)
            · simpa [Function.update_self] using hpc'
            · intro a'' h0 h2; simp only [Function.update_of_ne h2]; exact inv.otherPC a'' h0 h2
            · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.occShape x hx
              · right; right; right; exact ⟨em, rfl, hact, hevSh⟩
            · intro q eq hq heq
              rcases list_getElem?_append_cases hq with ⟨_, hq'⟩ | ⟨_, hbad⟩
              · obtain ⟨i, st, hiq, hi⟩ := inv.quietAfterDeliv q eq hq' heq; exact ⟨i, st, hiq, list_getElem?_append_old hi⟩
              · cases hbad
            · intro r er hr her
              rcases list_getElem?_append_cases hr with ⟨_, hr'⟩ | ⟨_, hbad⟩
              · obtain ⟨q, eq, hqr, hq, ha', he'⟩ := inv.sigAfterQuiet r er hr' her; exact ⟨q, eq, hqr, list_getElem?_append_old hq, ha', he'⟩
              · cases hbad
            · intro w ew hw hew
              rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨rfl, hEq⟩
              · obtain ⟨r, er, hrw, hr, ha', he'⟩ := inv.waitAfterSig w ew hw' hew; exact ⟨r, er, hrw, list_getElem?_append_old hr, ha', he'⟩
              · cases hEq
                obtain ⟨r, er, hr, ha', he'⟩ := hwsNew hew
                exact ⟨r, er, (List.getElem?_eq_some_iff.mp hr).1, list_getElem?_append_old hr, ha', he'⟩
            · intro j ej hj hej
              rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, hEq⟩
              · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadAfterWait j ej hj' hej; exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
              · cases hEq
                obtain ⟨w, ew, hw, ha', he'⟩ := hlwNew hej
                exact ⟨w, ew, (List.getElem?_eq_some_iff.mp hw).1, list_getElem?_append_old hw, ha', he'⟩
          rcases inv.pc2 with ⟨v0, hp⟩ | ⟨k0, hp, hk0⟩ | ⟨hWEx, hrest⟩
          · rw [hp] at atPC; cases atPC
          · rw [hp] at atPC; cases atPC
            cases fire with
            | wait a' cw cmp nw mw old hread henab =>
              apply common2 _ s.mem rfl rfl rfl (.inl rfl)
              · intro _
                rcases inv.sigVal with h0 | hsig
                · dsimp only [Machine.count?] at hread; rw [h0, MemCell.readAs_of_same] at hread
                  simp only [Option.some.injEq] at hread; subst hread; simp [Cmp.holds] at henab
                · exact hsig
              · intro bad; cases bad
              · right; right
                refine ⟨⟨s.history.length, ⟨ctaAg 2, .wait (.word tsSig2) .eq 1 shAcq, .noValue⟩, by simp, rfl, rfl⟩,
                  .inl ⟨(k [some (.of .nat old)]).2, by
                    have := hk0 [some (.of .nat old)]; rcases hk' : k [some (.of .nat old)] with ⟨fst, snd⟩
                    simp [hk'] at this; subst this; rfl⟩⟩
          · rcases hrest with ⟨v0, hp⟩ | ⟨k0, hp, hk0⟩ | ⟨v0, hp⟩ | ⟨d0, k0, hp, hk0⟩ | ⟨n, v0, _, hp⟩ | hp
            · rw [hp] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC
              cases fire with
              | load =>
                obtain ⟨w, ew, hw, ha', he'⟩ := hWEx
                apply common2 _ s.mem rfl rfl rfl (.inr (.inl rfl))
                · intro bad; cases bad
                · intro _; exact ⟨w, ew, hw, ha', he'⟩
                · right; right
                  refine ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩,
                    .inr (.inr (.inl ⟨(k [some (s.mem.cell tsBuf1)]).2, by
                      have := hk0 [some (s.mem.cell tsBuf1)]; rcases hk' : k [some (s.mem.cell tsBuf1)] with ⟨fst, snd⟩
                      simp [hk'] at this; subst this; rfl⟩))⟩
            · rw [hp] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC
              cases fire with
              | store a' q m val =>
                obtain ⟨w, ew, hw, ha', he'⟩ := hWEx
                have hneSO : tsSig2 ≠ tsOut2 := by decide
                apply common2 _ (writes.put s.mem tsOut2 val) rfl
                  (DistState.cell_putCell_ne _ hneSO val) rfl (.inr (.inr rfl))
                · intro bad; cases bad
                · intro bad; cases bad
                · right; right
                  refine ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩,
                    .inr (.inr (.inr (.inr (.inl ⟨(k [none]).1, (k [none]).2, by rw [hk0], rfl⟩))))⟩
            · rw [hp] at atPC; cases atPC
            · rw [hp] at atPC; cases atPC
        · rw [inv.otherPC a ha0 ha2] at atPC; cases atPC
  | @deliver pre post o b0 old hout hbound hcnt _ _ _ _ =>
    rcases inv.pendShape with hnil | ⟨st, hpend1, hnd'⟩
    · simp [hnil] at hout
    · rw [hpend1] at hout
      obtain ⟨rfl, rfl, rfl⟩ : pre = [] ∧ o = ⟨ctaAg 0, ts03Tr, st, none⟩ ∧ post = [] := by
        cases pre with
        | nil => simp at hout; exact ⟨rfl, hout.1.symm, hout.2⟩
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hout
          have := congrArg List.length hout.2; simp at this
      simp only [ts03Tr, Option.some.injEq] at hbound; subst hbound
      let occ : Occurrence := .delivered (ctaAg 0) ts03Tr st
      have hns : ∀ e, occ = .issued (ctaAg 0) e → e.event ≠ .bump ts03SigBump := fun _ h => by simp [occ] at h
      have hneBS : tsSig2 ≠ tsBuf1 := by decide
      have hcellEq : (deliverMemory writes s.toMachine ⟨ctaAg 0, ts03Tr, st, none⟩ ts03Count old).cell tsSig2 = s.mem.cell tsSig2 := by
        simp [deliverMemory, bumpMem, ts03Tr, ts03Count, writes, DistState.cell_putCell_ne _ hneBS]
      refine ⟨?_, ?_, ?_, ?_, .inl rfl, ?_, ?_, inv.otherPC, ?_, ?_, ?_, ?_, ?_⟩
      · obtain ⟨d, hd, hcv⟩ := inv.delivCnt
        have hdf : d = Bool.false := by
          by_cases hdt : d = Bool.true
          · exact (hnd' (hd.mp hdt)).elim
          · exact Bool.eq_false_iff.mpr hdt
        subst hdf
        refine ⟨Bool.true, ⟨fun _ => ⟨s.history.length, st, by simp⟩, fun _ => rfl⟩, ?_⟩
        have htr : ∀ m ps, Machine.trace ⟨m, s.history ++ [occ], ps⟩ = s.trace ++ [(ctaAg 0, .complete ts03Tr)] := by
          intro m ps; simp [Machine.trace, occ, Occurrence.event?]
        dsimp only [Config.toMachine]
        change Counter.value 0 (Machine.trace ⟨_, s.history ++ [occ], _⟩) _ = _
        rw [htr, counter_value_append_one]
        simp [Event.bump?, ts03Tr, ts03Count, SignalOp.apply, hcv]
      · intro i j s1 s2 hi hj
        rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, _⟩
        · exact (hnd' ⟨i, s1, hi'⟩).elim
        · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
          · exact (hnd' ⟨j, s2, hj'⟩).elim
          · rfl
      · rcases inv.sigVal with h0 | ⟨r, er, hr, ha', he'⟩
        · exact .inl (hcellEq.trans h0)
        · exact .inr ⟨r, er, list_getElem?_append_old hr, ha', he'⟩
      · intro i j e1 e2 hi he1 hj he2
        rcases list_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
        · rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heq⟩
          · exact inv.sigUnique i j e1 e2 hi' he1 hj' he2
          · cases heq
        · cases heq
      · rcases inv.pc0 with ⟨_, hpe, _, _⟩ | ⟨h1, hns'⟩ | ⟨⟨q, eq, hq, ha', he'⟩, hrest⟩
        · rw [hpend1] at hpe; cases hpe
        · exact .inr (.inl ⟨h1, liftSig occ hns hns'⟩)
        · refine .inr (.inr ⟨⟨q, eq, list_getElem?_append_old hq, ha', he'⟩, ?_⟩)
          rcases hrest with ⟨h2, hns'⟩ | h3 | h4
          · exact .inl ⟨h2, liftSig occ hns hns'⟩
          · exact .inr (.inl h3)
          · exact .inr (.inr h4)
      · rcases inv.pc2 with h0 | h1 | ⟨⟨w, ew, hw, ha', he'⟩, hr⟩
        · exact .inl h0
        · exact .inr (.inl h1)
        · exact .inr (.inr ⟨⟨w, ew, list_getElem?_append_old hw, ha', he'⟩, hr⟩)
      · intro x hx; simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.occShape x hx
        · right; left; exact ⟨st, rfl⟩
      · intro q eq hq heq
        rcases list_getElem?_append_cases hq with ⟨_, hq'⟩ | ⟨_, hbad⟩
        · obtain ⟨i, st', hiq, hi⟩ := inv.quietAfterDeliv q eq hq' heq; exact ⟨i, st', hiq, list_getElem?_append_old hi⟩
        · cases hbad
      · intro r er hr her
        rcases list_getElem?_append_cases hr with ⟨_, hr'⟩ | ⟨_, hbad⟩
        · obtain ⟨q, eq, hqr, hq, ha', he'⟩ := inv.sigAfterQuiet r er hr' her; exact ⟨q, eq, hqr, list_getElem?_append_old hq, ha', he'⟩
        · cases hbad
      · intro w ew hw hew
        rcases list_getElem?_append_cases hw with ⟨_, hw'⟩ | ⟨_, hbad⟩
        · obtain ⟨r, er, hrw, hr, ha', he'⟩ := inv.waitAfterSig w ew hw' hew; exact ⟨r, er, hrw, list_getElem?_append_old hr, ha', he'⟩
        · cases hbad
      · intro j ej hj hej
        rcases list_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
        · obtain ⟨w, ew, hwj, hw, ha', he'⟩ := inv.loadAfterWait j ej hj' hej; exact ⟨w, ew, hwj, list_getElem?_append_old hw, ha', he'⟩
        · cases hbad

theorem ts03_global_drf : DRF (launch (ts03Cut .global)) (init (ts03Cut .global)) := by
  intro sched final run
  have inv : TS03Inv final := by
    have go : ∀ {s u : Config PC} {cs' : Schedule},
        Run (launch (ts03Cut .global)) s cs' u → TS03Inv s → TS03Inv u := by
      intro s u cs' r
      induction r with
      | nil _ => exact id
      | cons mv _ ih => intro hi; exact ih (ts03Inv_step hi mv)
    exact go run ts03Inv_init
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, haccx, haccy, hw, hna, hnhb⟩
  have honlyDel : ∀ (u : Nat) (z : Occurrence), final.history[u]? = some z → z.onlyAddsTo (.delivered (ctaAg 0)) := by
    intro u z hzu
    rcases inv.occShape z (List.mem_of_getElem? hzu) with ⟨a, rfl⟩ | ⟨st, rfl⟩ | ⟨e, rfl, _, he⟩ | ⟨e, rfl, _, he⟩
    · intro q hq; cases hq
    · simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, ts03Tr, ts03Count]
      refine ⟨fun b hb _ => by simp at hb; subst hb; exact ⟨rfl, by decide⟩, fun q _ hbad => by cases hbad⟩
    · rcases he with he | he | he
      · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo]
      · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo]
      · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo, ts03SigBump]
    · rcases he with he | he | he
      · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo]
      · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo]
      · simp [Occurrence.onlyAddsTo, he, Event.onlyAddsTo]
  have noSeg : ∀ a, ¬ Occurrence.access p (.segment a ∅ ∅) k m := fun a h => by cases k <;> cases m <;> simp [Occurrence.access] at h
  have noSeg' : ∀ a, ¬ Occurrence.access p (.segment a ∅ ∅) k' m' := fun a h => by cases k' <;> cases m' <;> simp [Occurrence.access] at h
  rcases inv.occShape x (List.mem_of_getElem? hxi) with ⟨a, rfl⟩ | ⟨stx, rfl⟩ | ⟨ex, rfl, hactx, hex⟩ | ⟨ex, rfl, hactx, hex⟩
  · exact noSeg a haccx
  · -- x = delivered (ctaAg 0) ts03Tr stx: accesses (load tsSrc0 plain), (store tsBuf1 plain)
    simp [Occurrence.access, Event.accesses, ts03Tr, ts03Count, Bump.accesses] at haccx
    rcases inv.occShape y (List.mem_of_getElem? hyj) with ⟨a, rfl⟩ | ⟨sty, rfl⟩ | ⟨ey, rfl, _, hey⟩ | ⟨ey, rfl, hacty, hey⟩
    · exact noSeg' a haccy
    · have := inv.delivUnique i j stx sty hxi hyj; omega
    · rcases hey with hey | hey | hey
      · simp [Occurrence.access, hey, Event.accesses, ts03Tr] at haccy
      · simp [Occurrence.access, hey, Event.accesses] at haccy
      · simp [Occurrence.access, hey, Event.accesses, ts03SigBump, Bump.accesses] at haccy
        obtain ⟨_, rfl, _⟩ := haccy
        rcases haccx with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
    · rcases hey with hey | hey | hey
      · simp [Occurrence.access, hey, Event.accesses] at haccy
        obtain ⟨_, rfl, _⟩ := haccy
        rcases haccx with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
      · simp [Occurrence.access, hey, Event.accesses] at haccy
        obtain ⟨rfl, rfl, rfl⟩ := haccy
        obtain ⟨w, ew, hwj, hgw, hactw, hew⟩ := inv.loadAfterWait j ey hyj hey
        obtain ⟨r, er, hrw, hgr, hactr, her⟩ := inv.waitAfterSig w ew hgw hew
        obtain ⟨q, eq, hqr, hgq, hactq, heq⟩ := inv.sigAfterQuiet r er hgr her
        obtain ⟨i', st', hiq, hgi'⟩ := inv.quietAfterDeliv q eq hgq heq
        have hii' : i = i' := inv.delivUnique i i' stx st' hxi hgi'
        subst hii'
        have h1 : HB (launch (ts03Cut .global)) final.history tsBuf1 i q := by
          apply CountingEdge.hb
          refine ⟨ctaAg 0, .complete ts03Tr, ctaAg 0, .delivered (ctaAg 0), 1, shRel, .ge, 1, shAcq,
            hiq, by simp [hxi, Occurrence.event?], rfl, by simp [hgq, Occurrence.event?, hactq, heq],
            .inl rfl, by simp [Counter.IsBarrier], fun u z _ _ hzu => honlyDel u z hzu,
            ⟨rfl, rfl, .inl rfl⟩⟩
        have h2 : HB (launch (ts03Cut .global)) final.history tsBuf1 q r :=
          .single ⟨.issued (ctaAg 0) eq, .issued (ctaAg 0) er, hgq, hgr, hqr, .inl ⟨ctaAg 0, rfl, rfl⟩⟩
        have h3 : HB (launch (ts03Cut .global)) final.history tsBuf1 r w := by
          apply SyncEdge.hb_of_readsFrom (c := .word tsSig2) (m := shRel)
            (rel := (ctaAg 0, .bump ts03SigBump)) (acq := (ctaAg 2, .wait (.word tsSig2) .eq 1 shAcq))
          · exact ⟨.word tsSig2, shRel, shAcq, rfl, rfl, ⟨rfl, rfl, .inl rfl⟩⟩
          · simp [hgr, Occurrence.event?, hactr, her]
          · simp [hgw, Occurrence.event?, hactw, hew]
          · rfl
          · refine ⟨hrw, ?_, by simp [Counter.IsBarrier]⟩
            intro u z hru _ hzu ka ma haccZ hwrZ
            rcases inv.occShape z (List.mem_of_getElem? hzu) with ⟨a, rfl⟩ | ⟨stz, rfl⟩ | ⟨ez, rfl, _, hez⟩ | ⟨ez, rfl, _, hez⟩
            · cases ka <;> cases ma <;> simp [Occurrence.access] at haccZ
            · simp [Occurrence.access, Event.accesses, ts03Tr, ts03Count, Bump.accesses] at haccZ
              rcases haccZ with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
            · rcases hez with hez | hez | hez
              · simp [Occurrence.access, hez, Event.accesses, ts03Tr] at haccZ
              · simp [Occurrence.access, hez, Event.accesses] at haccZ
              · have := inv.sigUnique r u er ez hgr her hzu hez; omega
            · rcases hez with hez | hez | hez
              · simp [Occurrence.access, hez, Event.accesses] at haccZ; obtain ⟨rfl, _, _⟩ := haccZ; simp [AccessKind.writes] at hwrZ
              · simp [Occurrence.access, hez, Event.accesses] at haccZ; exact absurd haccZ.2.1 (by decide)
              · simp [Occurrence.access, hez, Event.accesses] at haccZ; exact absurd haccZ.2.1 (by decide)
        have h4 : HB (launch (ts03Cut .global)) final.history tsBuf1 w j :=
          .single ⟨.issued (ctaAg 2) ew, .issued (ctaAg 2) ey, hgw, hyj, hwj, .inl ⟨ctaAg 2, rfl, rfl⟩⟩
        exact hnhb (((h1.trans h2).trans h3).trans h4)
      · simp [Occurrence.access, hey, Event.accesses] at haccy
        obtain ⟨_, rfl, _⟩ := haccy
        rcases haccx with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
  · -- x = issued (ctaAg 0) (initiate | wait | bump tsSig2)
    rcases hex with hex | hex | hex
    · simp [Occurrence.access, hex, Event.accesses, ts03Tr] at haccx
    · simp [Occurrence.access, hex, Event.accesses] at haccx
    · simp [Occurrence.access, hex, Event.accesses, ts03SigBump, Bump.accesses] at haccx
      obtain ⟨_, rfl, rfl⟩ := haccx
      rcases inv.occShape y (List.mem_of_getElem? hyj) with ⟨a, rfl⟩ | ⟨sty, rfl⟩ | ⟨ey, rfl, _, _⟩ | ⟨ey, rfl, hacty, hey⟩
      · exact noSeg' a haccy
      · simp [Occurrence.access, Event.accesses, ts03Tr, ts03Count, Bump.accesses] at haccy
        rcases haccy with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
      · exact hnhb (.single ⟨.issued (ctaAg 0) ex, .issued (ctaAg 0) ey, hxi, hyj, hij, .inl ⟨ctaAg 0, rfl, rfl⟩⟩)
      · rcases hey with hey | hey | hey
        · simp [Occurrence.access, hey, Event.accesses] at haccy
          obtain ⟨_, _, rfl⟩ := haccy
          simp only [Mode.AtomicFor, shRel, shAcq] at hna
          exact hna trivial
        · simp [Occurrence.access, hey, Event.accesses] at haccy; exact absurd haccy.2.1 (by decide)
        · simp [Occurrence.access, hey, Event.accesses] at haccy; exact absurd haccy.2.1 (by decide)
  · -- x = issued (ctaAg 2) (wait tsSig2 | load tsBuf1 | store tsOut2)
    rcases inv.occShape y (List.mem_of_getElem? hyj) with ⟨a, rfl⟩ | ⟨sty, rfl⟩ | ⟨ey, rfl, hacty, hey⟩ | ⟨ey, rfl, _, _⟩
    · exact noSeg' a haccy
    · simp [Occurrence.access, Event.accesses, ts03Tr, ts03Count, Bump.accesses] at haccy
      rcases hex with hex | hex | hex
      · simp [Occurrence.access, hex, Event.accesses] at haccx
        obtain ⟨_, rfl, _⟩ := haccx
        rcases haccy with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
      · simp [Occurrence.access, hex, Event.accesses] at haccx
        obtain ⟨_, rfl, _⟩ := haccx
        obtain ⟨w, ew, hwi, hgw, _, hew⟩ := inv.loadAfterWait i ex hxi hex
        obtain ⟨r, er, hrw, hgr, _, her⟩ := inv.waitAfterSig w ew hgw hew
        obtain ⟨q, eq, hqr, hgq, _, heq⟩ := inv.sigAfterQuiet r er hgr her
        obtain ⟨j', st', hjq, hgj'⟩ := inv.quietAfterDeliv q eq hgq heq
        have hjj' : j = j' := inv.delivUnique j j' sty st' hyj hgj'
        omega
      · simp [Occurrence.access, hex, Event.accesses] at haccx
        obtain ⟨_, rfl, _⟩ := haccx
        rcases haccy with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ <;> exact absurd hp (by decide)
    · rcases hey with hey | hey | hey
      · simp [Occurrence.access, hey, Event.accesses, ts03Tr] at haccy
      · simp [Occurrence.access, hey, Event.accesses] at haccy
      · simp [Occurrence.access, hey, Event.accesses, ts03SigBump, Bump.accesses] at haccy
        obtain ⟨_, rfl, rfl⟩ := haccy
        rcases hex with hex | hex | hex
        · simp [Occurrence.access, hex, Event.accesses] at haccx
          obtain ⟨_, _, rfl⟩ := haccx
          simp only [Mode.AtomicFor, shRel, shAcq] at hna
          exact hna trivial
        · simp [Occurrence.access, hex, Event.accesses] at haccx; exact absurd haccx.2.1 (by decide)
        · simp [Occurrence.access, hex, Event.accesses] at haccx; exact absurd haccx.2.1 (by decide)
    · exact hnhb (.single ⟨.issued (ctaAg 2) ex, .issued (ctaAg 2) ey, hxi, hyj, hij, .inl ⟨ctaAg 2, rfl, rfl⟩⟩)

theorem ts03_global_completes : Completes (launch (ts03Cut .global)) (init (ts03Cut .global)) :=
  completes_of_findRun (ts03Cut .global) 20 ts03_global_drf (by decide +kernel)

theorem ts03_global_report :
    (explore (explorer (ts03Cut .global)) (init (ts03Cut .global)) [("out", tsOut2)] 20 Bool.true).truncated = Bool.false ∧
    (explore (explorer (ts03Cut .global)) (init (ts03Cut .global)) [("out", tsOut2)] 20 Bool.true).finals =
      [[("out", some 42)]] := by decide +kernel

theorem ts03_global_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch (ts03Cut .global)) ((launch (ts03Cut .global)).initial (init (ts03Cut .global))) cs f)
    (fin : Complete f) :
    (f.mem.cell tsOut2).readAs .nat = some 42 := by
  have h := final_of_reduced (ts03Cut .global) [("out", tsOut2)] 20 [("out", some 42)] ts03_global_report run fin
  simpa [observe] using h

theorem ts03_global_no_stale :
    ¬ ∃ cs f, Run (launch (ts03Cut .global)) ((launch (ts03Cut .global)).initial (init (ts03Cut .global))) cs f ∧
      Complete f ∧ (f.mem.cell tsOut2).readAs .nat = some 0 := by
  rintro ⟨cs, f, run, fin, h0⟩
  have h42 := ts03_global_outcome run fin
  rw [h42] at h0; cases h0

theorem ts03_ownRank_not_drf :
    (∃ sched final, Run (launch (ts03Cut .ownRank)) ((launch (ts03Cut .ownRank)).initial (init (ts03Cut .ownRank))) sched final ∧
      DataRace (launch (ts03Cut .ownRank)) final.history) ∧
    ¬ DRF (launch (ts03Cut .ownRank)) (init (ts03Cut .ownRank)) :=
  not_drf_of_findRun (ts03Cut .ownRank) 20 (by decide +kernel)

/-! ### TS-04: Symmetric `barrier_all` ordering remote writes across two ranks (PASS, Q) -/

def ts04Rendez : Counter := .rendezvous 0

def ts04Cut (reach : ShmemReach) : Cut where
  scripts := [
    (ctaAg 0, [put tsBuf1 42, arrive ts04Rendez shRel, leave ts04Rendez shAcq 2] ++ readOut tsBuf0 tsOut0),
    (ctaAg 1, [put tsBuf0 77, arrive ts04Rendez shRel, leave ts04Rendez shAcq 2] ++ readOut tsBuf1 tsOut1)
  ]
  rosters := [(ts04Rendez, [ctaAg 0, ctaAg 1])]
  reach := reach
  initial := [(tsBuf0, 0), (tsBuf1, 0), (tsOut0, 0), (tsOut1, 0)]

private def ts04E0 : List Event :=
  [.access .store tsBuf1 .plain, .bump ⟨ts04Rendez, .add, 1, shRel⟩, .wait ts04Rendez .ge 2 shAcq,
   .access .load tsBuf0 .plain, .access .store tsOut0 .plain]

private def ts04E1 : List Event :=
  [.access .store tsBuf0 .plain, .bump ⟨ts04Rendez, .add, 1, shRel⟩, .wait ts04Rendez .ge 2 shAcq,
   .access .load tsBuf1 .plain, .access .store tsOut1 .plain]

private def ts04FE (reach : ShmemReach) : FixedEvents (ts04Cut reach) where
  events a := if a = ctaAg 0 then ts04E0 else if a = ctaAg 1 then ts04E1 else []
  tracked := [ts04Rendez]
  trackedInitZero p hp := by simp [ts04Rendez] at hp
  trackedOnlyAdd1 a ev hev c hc := by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc; subst hc
    by_cases h0 : a = ctaAg 0
    · subst h0
      simp only [↓reduceIte, ts04E0, List.mem_cons, List.not_mem_nil, or_false] at hev
      rcases hev with rfl | rfl | rfl | rfl | rfl <;>
        refine ⟨fun b hbm _ => by simp [Event.bump?] at hbm; try (subst hbm; exact ⟨rfl, rfl⟩),
          fun _ _ _ hceq _ _ => by simp [ts04Rendez] at hceq⟩
    · by_cases h1 : a = ctaAg 1
      · subst h1
        simp only [h0, ↓reduceIte, ts04E1, List.mem_cons, List.not_mem_nil, or_false] at hev
        rcases hev with rfl | rfl | rfl | rfl | rfl <;>
          refine ⟨fun b hbm _ => by simp [Event.bump?] at hbm; try (subst hbm; exact ⟨rfl, rfl⟩),
            fun _ _ _ hceq _ _ => by simp [ts04Rendez] at hceq⟩
      · simp [h0, h1] at hev
  matchScript a pc σ := by
    by_cases h0 : a = ctaAg 0
    · subst h0
      have hlu : (ts04Cut reach).scripts.lookup (ctaAg 0) =
          some ([put tsBuf1 42, arrive ts04Rendez shRel, leave ts04Rendez shAcq 2] ++ readOut tsBuf0 tsOut0) := rfl
      simp only [launch, hlu, Option.getD_some, ↓reduceIte, ts04E0]
      rcases pc with ⟨n, v⟩
      match n with | 0 | 1 | 2 | 3 | 4 => simp [put, arrive, leave, readOut, load, save, issue] | n + 5 => simp [readOut]
    · by_cases h1 : a = ctaAg 1
      · subst h1
        have hlu : (ts04Cut reach).scripts.lookup (ctaAg 1) =
            some ([put tsBuf0 77, arrive ts04Rendez shRel, leave ts04Rendez shAcq 2] ++ readOut tsBuf1 tsOut1) := rfl
        simp only [launch, hlu, Option.getD_some, h0, ↓reduceIte, ts04E1]
        rcases pc with ⟨n, v⟩
        match n with | 0 | 1 | 2 | 3 | 4 => simp [put, arrive, leave, readOut, load, save, issue] | n + 5 => simp [readOut]
      · have hlu : (ts04Cut reach).scripts.lookup a = none := by simp [ts04Cut, List.lookup, beq_false_of_ne h0, beq_false_of_ne h1]
        simp [launch, hlu, h0, h1]

theorem ts04_drf_any (reach : ShmemReach) : DRF (launch (ts04Cut reach)) (init (ts04Cut reach)) := by
  intro sched final run
  have inv := fixedInv_run (ts04Cut reach) (ts04FE reach) run
  have hne : ctaAg 0 ≠ ctaAg 1 := by decide
  have hOnly : ∀ ag ev, ev ∈ (ts04FE reach).events ag → ∀ bm, ev.bump? = some bm → bm.counter = ts04Rendez →
      (ag = ctaAg 0 ∨ ag = ctaAg 1) ∧ ev = .bump ⟨ts04Rendez, .add, 1, shRel⟩ := by
    intro ag ev hev bm hbm hbc
    by_cases h0 : ag = ctaAg 0
    · subst h0; simp only [ts04FE, ↓reduceIte, ts04E0, List.mem_cons, List.not_mem_nil, or_false] at hev
      rcases hev with rfl | rfl | rfl | rfl | rfl <;> simp [Event.bump?] at hbm; exact ⟨.inl rfl, rfl⟩
    · by_cases h1 : ag = ctaAg 1
      · subst h1; simp only [ts04FE, h0, ↓reduceIte, ts04E1, List.mem_cons, List.not_mem_nil, or_false] at hev
        rcases hev with rfl | rfl | rfl | rfl | rfl <;> simp [Event.bump?] at hbm; exact ⟨.inr rfl, rfl⟩
      · simp [ts04FE, h0, h1] at hev
  have hOnce : ∀ ag, ag = ctaAg 0 ∨ ag = ctaAg 1 →
      (((ts04FE reach).events ag).countP fun ev => decide (ev.bump? = some ⟨ts04Rendez, .add, 1, shRel⟩)) = 1 := by
    intro ag hag; rcases hag with rfl | rfl <;> (simp only [ts04FE]; decide)
  have hRound : ∀ (src dst : Agent) (p : Addr) (jW : Nat),
      (src = ctaAg 0 ∨ src = ctaAg 1) → (dst = ctaAg 0 ∨ dst = ctaAg 1) →
      p.space = .global dst.rankOf →
      (issuedByIdx dst final.history)[2]? = some (jW, .wait ts04Rendez .ge 2 shAcq) →
      ∃ iA, (issuedByIdx src final.history)[1]? = some (iA, .bump ⟨ts04Rendez, .add, 1, shRel⟩) ∧
        HB (launch (ts04Cut reach)) final.history p iA jW := by
    intro src dst p jW hsrc hdst hsp hjW
    obtain ⟨emW, hgjW, hevW⟩ := issuedByIdx_mem_at (List.mem_of_getElem? hjW)
    have hactW := inv.actorsMatch _ (List.mem_of_getElem? hgjW) _ _ rfl
    have hevAtW : (final.history[jW]? >>= Occurrence.event?) = some (dst, .wait ts04Rendez .ge 2 shAcq) := by
      simp [hgjW, Occurrence.event?, hactW, hevW]
    have h2 : 2 ≤ addCount ts04Rendez (final.history.take jW) :=
      inv.waitBounds jW dst ts04Rendez .ge 2 shAcq (by simp [ts04FE]) hevAtW
    obtain ⟨k1, k2, x1, x2, ag1, ag2, ev1, ev2, b1, b2, hk12, hk2j,
      hg1, he1, hbm1, hbc1, _, _, hg2, he2, hbm2, hbc2, _, _⟩ := exists_two_bumps_before h2
    have classify1 : ∀ (k : Nat) (x : Occurrence) (ag : Agent) (ev : Event) (bm : Bump),
        final.history[k]? = some x → x.event? = some (ag, ev) →
        ev.bump? = some bm → bm.counter = ts04Rendez →
        (ag = ctaAg 0 ∨ ag = ctaAg 1) ∧ ev = .bump ⟨ts04Rendez, .add, 1, shRel⟩ ∧
        (issuedByIdx ag final.history)[1]? = some (k, .bump ⟨ts04Rendez, .add, 1, shRel⟩) := by
      intro k x ag ev bm hgk hxe hbm hbc
      cases x with
      | segment => simp [Occurrence.event?] at hxe
      | delivered a' tr s => exact absurd rfl (inv.noDelivered _ (List.mem_of_getElem? hgk) a' tr s)
      | issued p' em =>
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxe
        have hact := inv.actorsMatch _ (List.mem_of_getElem? hgk) p' em rfl
        rw [hact] at hxe; obtain ⟨hpa, hevE⟩ := hxe; subst hpa; subst hevE
        obtain ⟨s, hs⟩ := List.mem_iff_getElem?.mp (issuedByIdx_at_mem hgk)
        obtain ⟨n, _, hpref⟩ := inv.prefix_events p'
        have hmap : ((issuedByIdx p' final.history).map Prod.snd)[s]? = some em.event := by
          simp [List.getElem?_map, hs]
        rw [hpref] at hmap
        have hlt : s < n := by have := (List.getElem?_eq_some_iff.mp hmap).1; simp at this; omega
        rw [List.getElem?_take_of_lt hlt] at hmap
        obtain ⟨hag, heveq⟩ := hOnly p' em.event (List.mem_of_getElem? hmap) bm hbm hbc
        refine ⟨hag, heveq, ?_⟩
        rcases hag with rfl | rfl
        · simp only [ts04FE, ↓reduceIte, ts04E0] at hmap
          match s with
          | 0 | 2 | 3 | 4 => simp at hmap; rw [heveq] at hmap; cases hmap
          | 1 => simpa [heveq] using hs
          | s + 5 => simp at hmap
        · simp only [ts04FE, hne.symm, ↓reduceIte, ts04E1] at hmap
          match s with
          | 0 | 2 | 3 | 4 => simp at hmap; rw [heveq] at hmap; cases hmap
          | 1 => simpa [heveq] using hs
          | s + 5 => simp at hmap
    obtain ⟨hag1, hev1, hs1⟩ := classify1 k1 x1 ag1 ev1 b1 hg1 he1 hbm1 hbc1
    obtain ⟨hag2, hev2, hs2⟩ := classify1 k2 x2 ag2 ev2 b2 hg2 he2 hbm2 hbc2
    have mkR : ∀ iA, (final.history[iA]? >>= Occurrence.event?) = some (src, .bump ⟨ts04Rendez, .add, 1, shRel⟩) →
        HB (launch (ts04Cut reach)) final.history p iA jW := by
      intro iA hiA
      have hr := two_member_roundEdge inv (c := ts04Rendez) (a0 := ctaAg 0) (a1 := ctaAg 1)
        (a := src) (b := dst) (mRel := shRel) (mAcq := shAcq) (p := p)
        trivial (by simp [ts04FE]) hne (by rfl) hsrc hdst hOnly hOnce hiA hevAtW
        ⟨rfl, rfl, .inr hsp⟩
      have ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, hlt, hi', hj', _⟩ := hr
      obtain ⟨xi', hxi', _⟩ := Option.bind_eq_some_iff.mp hi'
      obtain ⟨xj', hxj', _⟩ := Option.bind_eq_some_iff.mp hj'
      exact .single ⟨xi', xj', hxi', hxj', hlt, .inr (.inl hr)⟩
    rcases hag1 with rfl | rfl <;> rcases hag2 with rfl | rfl
    · rw [hs1] at hs2; cases hs2; omega
    · rcases hsrc with rfl | rfl
      · exact ⟨k1, hs1, mkR k1 (by simp [hg1, he1, hev1])⟩
      · exact ⟨k2, hs2, mkR k2 (by simp [hg2, he2, hev2])⟩
    · rcases hsrc with rfl | rfl
      · exact ⟨k2, hs2, mkR k2 (by simp [hg2, he2, hev2])⟩
      · exact ⟨k1, hs1, mkR k1 (by simp [hg1, he1, hev1])⟩
    · rw [hs1] at hs2; cases hs2; omega
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, haccx, haccy, hw, hna, hnhb⟩
  obtain ⟨ax, ex, sx, rfl, hactx, hstx, hfex, hmemx⟩ := inv.access_step hxi haccx
  obtain ⟨ay, ey, sy, rfl, hacty, hsty, hfey, hmemy⟩ := inv.access_step hyj haccy
  by_cases hsame : ax = ay
  · subst hsame; exact hnhb (inv.po_of_lt hij (List.mem_of_getElem? hstx) (List.mem_of_getElem? hsty) p)
  have only01 : ∀ (a : Agent) (s : Nat) (ev : Event), ((ts04FE reach).events a)[s]? = some ev → a = ctaAg 0 ∨ a = ctaAg 1 := by
    intro a s ev hfe
    by_cases h0 : a = ctaAg 0
    · exact .inl h0
    · by_cases h1 : a = ctaAg 1
      · exact .inr h1
      · simp [ts04FE, h0, h1] at hfe
  rcases only01 ax sx ex.event hfex with rfl | rfl <;>
    rcases only01 ay sy ey.event hfey with rfl | rfl
  · exact absurd rfl hsame
  · -- ctaAg 0 vs ctaAg 1: (0, 3) on tsBuf1 (ordered) or (3, 0) on tsBuf0 (impossible since 1:0 < 0:3)
    simp only [ts04FE, ↓reduceIte, ts04E0] at hfex
    simp only [ts04FE, hne.symm, ↓reduceIte, ts04E1] at hfey
    match sx, sy with
    | 0, 3 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨jW, ejW, hjW, hfejW, _, hpow⟩ := inv.earlier_step (k1 := 2) (by decide) hsty
      simp only [ts04FE, hne.symm, ↓reduceIte, ts04E1, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfejW; subst hfejW
      obtain ⟨iA, hiA, hrb⟩ := hRound (ctaAg 0) (ctaAg 1) tsBuf1 jW (.inl rfl) (.inr rfl) rfl hjW
      obtain ⟨i0, _, hi0, _, _, hpoi⟩ := inv.earlier_step (k1 := 0) (by decide) hiA
      rw [hstx] at hi0; cases hi0
      exact hnhb (((hpoi tsBuf1).trans hrb).trans (hpow tsBuf1))
    | 3, 0 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨jW, ejW, hjW, hfejW, _, hpow⟩ := inv.earlier_step (k1 := 2) (by decide) hstx
      simp only [ts04FE, ↓reduceIte, ts04E0, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfejW; subst hfejW
      obtain ⟨iA, hiA, hrb⟩ := hRound (ctaAg 1) (ctaAg 0) tsBuf0 jW (.inr rfl) (.inl rfl) rfl hjW
      obtain ⟨j0, _, hj0, _, _, hpoj⟩ := inv.earlier_step (k1 := 0) (by decide) hiA
      rw [hsty] at hj0; cases hj0
      have hji : j < i := (((hpoj tsBuf0).trans hrb).trans (hpow tsBuf0)).lt
      omega
    | 0, 0 | 0, 1 | 0, 2 | 0, 4 | 1, 0 | 1, 1 | 1, 2 | 1, 3 | 1, 4
    | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4 | 3, 1 | 3, 2 | 3, 3 | 3, 4
    | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 4 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses, Bump.accesses, ts04Rendez] at hmemx hmemy
      try (obtain ⟨_, rfl, _⟩ := hmemx; obtain ⟨_, hp, _⟩ := hmemy; simp [tsBuf0, tsBuf1, tsOut0, tsOut1, gAddr] at hp)
    | _ + 5, _ | _, _ + 5 => simp at hfex hfey
  · -- ctaAg 1 vs ctaAg 0: symmetric
    simp only [ts04FE, hne.symm, ↓reduceIte, ts04E1] at hfex
    simp only [ts04FE, ↓reduceIte, ts04E0] at hfey
    match sx, sy with
    | 0, 3 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨jW, ejW, hjW, hfejW, _, hpow⟩ := inv.earlier_step (k1 := 2) (by decide) hsty
      simp only [ts04FE, ↓reduceIte, ts04E0, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfejW; subst hfejW
      obtain ⟨iA, hiA, hrb⟩ := hRound (ctaAg 1) (ctaAg 0) tsBuf0 jW (.inr rfl) (.inl rfl) rfl hjW
      obtain ⟨i0, _, hi0, _, _, hpoi⟩ := inv.earlier_step (k1 := 0) (by decide) hiA
      rw [hstx] at hi0; cases hi0
      exact hnhb (((hpoi tsBuf0).trans hrb).trans (hpow tsBuf0))
    | 3, 0 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses] at hmemx hmemy; obtain ⟨_, rfl, _⟩ := hmemx
      obtain ⟨jW, ejW, hjW, hfejW, _, hpow⟩ := inv.earlier_step (k1 := 2) (by decide) hstx
      simp only [ts04FE, hne.symm, ↓reduceIte, ts04E1, List.getElem?_cons_succ,
        List.getElem?_cons_zero, Option.some.injEq] at hfejW; subst hfejW
      obtain ⟨iA, hiA, hrb⟩ := hRound (ctaAg 0) (ctaAg 1) tsBuf1 jW (.inl rfl) (.inr rfl) rfl hjW
      obtain ⟨j0, _, hj0, _, _, hpoj⟩ := inv.earlier_step (k1 := 0) (by decide) hiA
      rw [hsty] at hj0; cases hj0
      have hji : j < i := (((hpoj tsBuf1).trans hrb).trans (hpow tsBuf1)).lt
      omega
    | 0, 0 | 0, 1 | 0, 2 | 0, 4 | 1, 0 | 1, 1 | 1, 2 | 1, 3 | 1, 4
    | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4 | 3, 1 | 3, 2 | 3, 3 | 3, 4
    | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 4 =>
      simp at hfex hfey; rw [← hfex] at hmemx; rw [← hfey] at hmemy
      simp [Event.accesses, Bump.accesses, ts04Rendez] at hmemx hmemy
      try (obtain ⟨_, rfl, _⟩ := hmemx; obtain ⟨_, hp, _⟩ := hmemy; simp [tsBuf0, tsBuf1, tsOut0, tsOut1, gAddr] at hp)
    | _ + 5, _ | _, _ + 5 => simp at hfex hfey
  · exact absurd rfl hsame

theorem ts04_drf : DRF (launch (ts04Cut .ownRank)) (init (ts04Cut .ownRank)) :=
  ts04_drf_any .ownRank

theorem ts04_global_drf : DRF (launch (ts04Cut .global)) (init (ts04Cut .global)) :=
  ts04_drf_any .global

theorem ts04_completes : Completes (launch (ts04Cut .ownRank)) (init (ts04Cut .ownRank)) :=
  completes_of_findRun (ts04Cut .ownRank) 24 ts04_drf (by decide +kernel)

theorem ts04_global_completes : Completes (launch (ts04Cut .global)) (init (ts04Cut .global)) :=
  completes_of_findRun (ts04Cut .global) 24 ts04_global_drf (by decide +kernel)

def ts04Obs : List (String × Addr) := [("out0", tsOut0), ("out1", tsOut1)]

theorem ts04_report :
    (explore (explorer (ts04Cut .ownRank)) (init (ts04Cut .ownRank)) ts04Obs 24 Bool.true).truncated = Bool.false ∧
    (explore (explorer (ts04Cut .ownRank)) (init (ts04Cut .ownRank)) ts04Obs 24 Bool.true).finals =
      [[("out0", some 77), ("out1", some 42)]] := by decide +kernel

theorem ts04_global_report :
    (explore (explorer (ts04Cut .global)) (init (ts04Cut .global)) ts04Obs 24 Bool.true).truncated = Bool.false ∧
    (explore (explorer (ts04Cut .global)) (init (ts04Cut .global)) ts04Obs 24 Bool.true).finals =
      [[("out0", some 77), ("out1", some 42)]] := by decide +kernel

theorem ts04_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch (ts04Cut .ownRank)) ((launch (ts04Cut .ownRank)).initial (init (ts04Cut .ownRank))) cs f) (fin : Complete f) :
    observe ts04Obs f = [("out0", some 77), ("out1", some 42)] :=
  final_of_reduced (ts04Cut .ownRank) ts04Obs 24 _ ts04_report run fin

theorem ts04_global_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch (ts04Cut .global)) ((launch (ts04Cut .global)).initial (init (ts04Cut .global))) cs f) (fin : Complete f) :
    observe ts04Obs f = [("out0", some 77), ("out1", some 42)] :=
  final_of_reduced (ts04Cut .global) ts04Obs 24 _ ts04_global_report run fin

theorem ts04_no_stale :
    ¬ ∃ cs f, Run (launch (ts04Cut .ownRank)) ((launch (ts04Cut .ownRank)).initial (init (ts04Cut .ownRank))) cs f ∧
      Complete f ∧ ((f.mem.cell tsOut0).readAs .nat = some 0 ∨ (f.mem.cell tsOut1).readAs .nat = some 0) := by
  rintro ⟨cs, f, run, fin, h0⟩
  have h := ts04_outcome run fin
  simp [observe, ts04Obs] at h
  rcases h0 with h0 | h1
  · rw [h.1] at h0; cases h0
  · rw [h.2] at h1; cases h1

theorem ts04_global_no_stale :
    ¬ ∃ cs f, Run (launch (ts04Cut .global)) ((launch (ts04Cut .global)).initial (init (ts04Cut .global))) cs f ∧
      Complete f ∧ ((f.mem.cell tsOut0).readAs .nat = some 0 ∨ (f.mem.cell tsOut1).readAs .nat = some 0) := by
  rintro ⟨cs, f, run, fin, h0⟩
  have h := ts04_global_outcome run fin
  simp [observe, ts04Obs] at h
  rcases h0 with h0 | h1
  · rw [h.1] at h0; cases h0
  · rw [h.2] at h1; cases h1

/-! ### TS-05: `T.sync_blocks` counter rendezvous has no memory ordering (FAIL, Q) -/

def ts05Rendez : Counter := .rendezvous 1

def ts05Cut : Cut where
  scripts := [
    (ctaAg 0, [put tsBuf1 42, arrive ts05Rendez .plain, leave ts05Rendez .plain 2]),
    (ctaAg 1, [arrive ts05Rendez .plain, leave ts05Rendez .plain 2] ++ readOut tsBuf1 tsOut1)
  ]
  rosters := [(ts05Rendez, [ctaAg 0, ctaAg 1])]
  initial := [(tsBuf1, 0), (tsOut1, 0)]

theorem ts05_not_drf :
    (∃ sched final, Run (launch ts05Cut) ((launch ts05Cut).initial (init ts05Cut)) sched final ∧
      DataRace (launch ts05Cut) final.history) ∧ ¬ DRF (launch ts05Cut) (init ts05Cut) :=
  not_drf_of_findRun ts05Cut 20 (by decide +kernel)

/-! ### TS-06: Missing barrier before remote buffer reuse with `T.wait_ge` (FAIL, Q) -/

def ts06Cut : Cut where
  scripts := [
    (ctaAg 0, [put tsBuf1 11, put tsFlag1 1 sysRel, put tsBuf1 99]),
    (ctaAg 1, [poll tsFlag1 sysAcq .ge 1] ++ readOut tsBuf1 tsOut1)
  ]
  initial := [(tsBuf1, 0), (tsFlag1, 0), (tsOut1, 0)]

theorem ts06_not_drf :
    (∃ sched final, Run (launch ts06Cut) ((launch ts06Cut).initial (init ts06Cut)) sched final ∧
      DataRace (launch ts06Cut) final.history) ∧ ¬ DRF (launch ts06Cut) (init ts06Cut) :=
  not_drf_of_findRun ts06Cut 16 (by decide +kernel)

theorem ts06_overwrite_reachable :
    ∃ sched final, Run (launch ts06Cut) ((launch ts06Cut).initial (init ts06Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tsOut1).readAs .nat = some 99 := by
  obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun ts06Cut 16
    (fun f => (f.mem.cell tsOut1).readAs .nat == some 99) (by decide +kernel)
  exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩

/-! ### TS-07: Scoped `T.st(sys, release)` + `T.ld(sys, acquire)` message passing (PASS, R(A1 c, A3, A8)) -/

def ts07Cut : Cut where
  scripts := [
    (lane 0 0 0, [put tsBuf1 42, put tsFlag1 1 sysRel]),
    (lane 1 0 0, [poll tsFlag1 sysAcq .eq 1] ++ readOut tsBuf1 tsOut1)
  ]
  initial := [(tsBuf1, 0), (tsFlag1, 0), (tsOut1, 0)]

private def ts07E0 : List Event :=
  [.access .store tsBuf1 .plain, .access .store tsFlag1 sysRel]
private def ts07E1 : List Event :=
  [.wait (.word tsFlag1) .eq 1 sysAcq, .access .load tsBuf1 .plain, .access .store tsOut1 .plain]

private def ts07FE : FixedEvents ts07Cut where
  events a := if a = lane 0 0 0 then ts07E0 else if a = lane 1 0 0 then ts07E1 else []
  tracked := []
  trackedInitZero _ hp := by cases hp
  trackedOnlyAdd1 _ _ _ _ hc := by cases hc
  matchScript a pc σ := by
    by_cases h0 : a = lane 0 0 0
    · subst h0
      have hlu : ts07Cut.scripts.lookup (lane 0 0 0) = some [put tsBuf1 42, put tsFlag1 1 sysRel] := rfl
      simp only [launch, hlu, Option.getD_some, ↓reduceIte, ts07E0]
      rcases pc with ⟨n, v⟩
      match n with | 0 | 1 => simp [put, issue] | n + 2 => simp
    · by_cases h1 : a = lane 1 0 0
      · subst h1
        have hlu : ts07Cut.scripts.lookup (lane 1 0 0) =
            some ([poll tsFlag1 sysAcq .eq 1] ++ readOut tsBuf1 tsOut1) := rfl
        simp only [launch, hlu, Option.getD_some, h0, ↓reduceIte, ts07E1]
        rcases pc with ⟨n, v⟩
        match n with | 0 | 1 | 2 => simp [poll, readOut, load, save, issue] | n + 3 => simp [readOut]
      · have hlu : ts07Cut.scripts.lookup a = none := by simp [ts07Cut, List.lookup, beq_false_of_ne h0, beq_false_of_ne h1]
        simp [launch, hlu, h0, h1]

theorem ts07_drf : DRF (launch ts07Cut) (init ts07Cut) := by
  have hne : lane 0 0 0 ≠ lane 1 0 0 := by decide
  refine flag_mp_drf ts07Cut ts07FE (lane 0 0 0) (lane 1 0 0) tsFlag1 1 0 hne rfl
    (fun a h0 h1 => by simp [ts07FE, h0, h1]) (by simp [ts07FE, hne.symm, ts07E1]) ?_ ?_ ?_
  · intro a s ev hfe k m hmem hwr
    by_cases h0 : a = lane 0 0 0
    · subst h0; simp only [ts07FE, ↓reduceIte, ts07E0] at hfe
      match s with
      | 0 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, hp, _⟩ := hmem; exact absurd hp (by decide)
      | 1 => simp at hfe; exact ⟨rfl, rfl, hfe.symm⟩
      | _ + 2 => simp at hfe
    · by_cases h1 : a = lane 1 0 0
      · subst h1; simp only [ts07FE, h0, ↓reduceIte, ts07E1] at hfe
        match s with
        | 0 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨rfl, _, _⟩ := hmem; simp [AccessKind.writes] at hwr
        | 1 | 2 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, hp, _⟩ := hmem; exact absurd hp (by decide)
        | _ + 3 => simp at hfe
      · simp [ts07FE, h0, h1] at hfe
  · intro a s ev hfe k m hmem
    by_cases h0 : a = lane 0 0 0
    · subst h0; simp only [ts07FE, ↓reduceIte, ts07E0] at hfe
      match s with
      | 0 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, hp, _⟩ := hmem; exact absurd hp (by decide)
      | 1 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, _, rfl⟩ := hmem; exact ⟨.release, rfl⟩
      | _ + 2 => simp at hfe
    · by_cases h1 : a = lane 1 0 0
      · subst h1; simp only [ts07FE, h0, ↓reduceIte, ts07E1] at hfe
        match s with
        | 0 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, _, rfl⟩ := hmem; exact ⟨.acquire, rfl⟩
        | 1 | 2 => simp at hfe; rw [← hfe] at hmem; simp [Event.accesses] at hmem; obtain ⟨_, hp, _⟩ := hmem; exact absurd hp (by decide)
        | _ + 3 => simp at hfe
      · simp [ts07FE, h0, h1] at hfe
  · intro s0 s1 e0 e1 p k0 k1 m0 m1 h0 h1 hm0 hm1 hpf
    simp only [ts07FE, ↓reduceIte, ts07E0] at h0
    simp only [ts07FE, hne.symm, ↓reduceIte, ts07E1] at h1
    match s0, s1 with
    | 0, 1 => exact ⟨by decide, by decide⟩
    | 0, 0 | 0, 2 | 1, 0 | 1, 1 | 1, 2 =>
      simp at h0 h1; rw [← h0] at hm0; rw [← h1] at hm1
      simp [Event.accesses] at hm0 hm1
      obtain ⟨_, rfl, _⟩ := hm0; obtain ⟨_, hp, _⟩ := hm1
      first | exact absurd rfl hpf | exact absurd hp (by decide)
    | _ + 2, _ | _, _ + 3 => simp at h0 h1

theorem ts07_completes : Completes (launch ts07Cut) (init ts07Cut) :=
  completes_of_findRun ts07Cut 16 ts07_drf (by decide +kernel)

theorem ts07_report :
    (explore (explorer ts07Cut) (init ts07Cut) [("out", tsOut1)] 16 Bool.true).truncated = Bool.false ∧
    (explore (explorer ts07Cut) (init ts07Cut) [("out", tsOut1)] 16 Bool.true).finals =
      [[("out", some 42)]] := by decide +kernel

theorem ts07_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch ts07Cut) ((launch ts07Cut).initial (init ts07Cut)) cs f) (fin : Complete f) :
    (f.mem.cell tsOut1).readAs .nat = some 42 := by
  have h := final_of_reduced ts07Cut [("out", tsOut1)] 16 [("out", some 42)] ts07_report run fin
  simpa [observe] using h

theorem ts07_no_stale :
    ¬ ∃ cs f, Run (launch ts07Cut) ((launch ts07Cut).initial (init ts07Cut)) cs f ∧
      Complete f ∧ (f.mem.cell tsOut1).readAs .nat = some 0 := by
  rintro ⟨cs, f, run, fin, h0⟩
  have h42 := ts07_outcome run fin
  rw [h42] at h0; cases h0

/-! ### TS-08: Weakened `T.st(sys, relaxed)` and `T.ld(sys, relaxed)` break message passing (FAIL, R(A1 c)) -/

def ts08Cut : Cut where
  scripts := [
    (lane 0 0 0, [put tsBuf1 42, put tsFlag1 1 sysRelx]),
    (lane 1 0 0, [poll tsFlag1 sysAcq .eq 1] ++ readOut tsBuf1 tsOut1)
  ]
  initial := [(tsBuf1, 0), (tsFlag1, 0), (tsOut1, 0)]

def ts08RelaxedLoadCut : Cut where
  scripts := [
    (lane 0 0 0, [put tsBuf1 42, put tsFlag1 1 sysRel]),
    (lane 1 0 0, [poll tsFlag1 sysRelx .eq 1] ++ readOut tsBuf1 tsOut1)
  ]
  initial := [(tsBuf1, 0), (tsFlag1, 0), (tsOut1, 0)]

theorem ts08_not_drf :
    (∃ sched final, Run (launch ts08Cut) ((launch ts08Cut).initial (init ts08Cut)) sched final ∧
      DataRace (launch ts08Cut) final.history) ∧ ¬ DRF (launch ts08Cut) (init ts08Cut) :=
  not_drf_of_findRun ts08Cut 16 (by decide +kernel)

theorem ts08_relaxed_load_not_drf :
    (∃ sched final, Run (launch ts08RelaxedLoadCut) ((launch ts08RelaxedLoadCut).initial (init ts08RelaxedLoadCut)) sched final ∧
      DataRace (launch ts08RelaxedLoadCut) final.history) ∧
    ¬ DRF (launch ts08RelaxedLoadCut) (init ts08RelaxedLoadCut) :=
  not_drf_of_findRun ts08RelaxedLoadCut 16 (by decide +kernel)

/-! ### TS-09: Cross-rank `T.atom_add(sys, acq_rel)` under P-ATOM / A8 (PASS, R(A1 c, A8)) -/

def ts09Cut : Cut where
  scripts := [
    (ctaAg 0, [atomicAdd tsAcc1 3 sysAcqRel]),
    (ctaAg 1, [atomicAdd tsAcc1 7 sysAcqRel])
  ]
  initial := [(tsAcc1, 2)]

theorem ts09_drf : DRF (launch ts09Cut) (init ts09Cut) :=
  drf_of_checkAllRuns ts09Cut 12 (by decide +kernel)

theorem ts09_completes : Completes (launch ts09Cut) (init ts09Cut) :=
  completes_of_findRun ts09Cut 12 ts09_drf (by decide +kernel)

theorem ts09_report :
    (explore (explorer ts09Cut) (init ts09Cut) [("acc", tsAcc1)] 12 Bool.true).truncated = Bool.false ∧
    (explore (explorer ts09Cut) (init ts09Cut) [("acc", tsAcc1)] 12 Bool.true).finals =
      [[("acc", some 12)]] := by decide +kernel

theorem ts09_outcome {cs : Schedule} {f : Config PC}
    (run : Run (launch ts09Cut) ((launch ts09Cut).initial (init ts09Cut)) cs f) (fin : Complete f) :
    (f.mem.cell tsAcc1).readAs .nat = some 12 := by
  have h := final_of_reduced ts09Cut [("acc", tsAcc1)] 12 [("acc", some 12)] ts09_report run fin
  simpa [observe] using h

theorem ts09_no_lost_update :
    ¬ ∃ cs f, Run (launch ts09Cut) ((launch ts09Cut).initial (init ts09Cut)) cs f ∧
      Complete f ∧ ((f.mem.cell tsAcc1).readAs .nat = some 5 ∨ (f.mem.cell tsAcc1).readAs .nat = some 9) := by
  rintro ⟨cs, f, run, fin, hbad⟩
  have h12 := ts09_outcome run fin
  rcases hbad with h5 | h9 <;> rw [h12] at * <;> cases ‹_›

/-! ### TS-10: Plain weak remote read-modify-write across two ranks (FAIL, Q) -/

def ts10Cut : Cut where
  scripts := [
    (ctaAg 0, [load tsAcc1, save tsAcc1 (· + 3)]),
    (ctaAg 1, [load tsAcc1, save tsAcc1 (· + 7)])
  ]
  initial := [(tsAcc1, 2)]

theorem ts10_not_drf :
    (∃ sched final, Run (launch ts10Cut) ((launch ts10Cut).initial (init ts10Cut)) sched final ∧
      DataRace (launch ts10Cut) final.history) ∧ ¬ DRF (launch ts10Cut) (init ts10Cut) :=
  not_drf_of_findRun ts10Cut 16 (by decide +kernel)

theorem ts10_lost_update_reachable :
    (∃ sched final, Run (launch ts10Cut) ((launch ts10Cut).initial (init ts10Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tsAcc1).readAs .nat = some 5) ∧
    (∃ sched final, Run (launch ts10Cut) ((launch ts10Cut).initial (init ts10Cut)) sched final ∧
      Complete final ∧ (final.mem.cell tsAcc1).readAs .nat = some 9) := by
  refine ⟨?_, ?_⟩
  · obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun ts10Cut 16
      (fun f => (f.mem.cell tsAcc1).readAs .nat == some 5) (by decide +kernel)
    exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩
  · obtain ⟨cs, f, run, fin, hp⟩ := reachable_final_of_findRun ts10Cut 16
      (fun f => (f.mem.cell tsAcc1).readAs .nat == some 9) (by decide +kernel)
    exact ⟨cs, f, run, fin, beq_iff_eq.mp hp⟩

/-! ## 8. Lowering Correspondence Witnesses (`TileLangSync` A19 & `Scale.Mem`/`Scale.Comm`) -/

/-- `TL-01` TMA load and parity wait align with signed `TileLangSync.underReading` (A19). -/
theorem tl01_sync_lowering (r : Assumption.tilelang_barrier_phase_reading) :
    TileLangSync.underReading r (.tmaCopy (.ident `A) (.ident `smem) (.ident `mbars))
      { issuer := role 0 1, barrier := tl01Bar, src := [tl01A], dst := [tl01Smem], bytes := 64 } =
      some (.transfer ⟨role 0 1, ⟨[tl01A], [tl01Smem], Bool.true, some tl01TmaBump⟩, Bool.false⟩) ∧
    TileLangSync.underReading r (.mbarrierWaitParity (.ident `mbars) (.integer 0))
      { issuer := lane 0 0 0, barrier := tl01Bar, parity := 0, phases := 1, weight := 65 } =
      some (.events [.wait (.word tl01Bar) .ge 65 ctaAcq]) :=
  ⟨TileLangSync.tmaCopy_eq r _ _ _ _ rfl rfl rfl (by decide) (by decide),
   TileLangSync.mbarrierWaitParity_eq r _ _ _ rfl rfl (by decide) rfl⟩

/-- `TL-10` block barrier aligns with signed `TileLangSync.blockBarrier` (D8). -/
theorem tl10_block_barrier_lowering :
    TileLangSync.blockBarrier
      { issuer := tl10L0, barrier := tl01Bar, epoch := 1, threads := 2, warps := 1 } =
    some (.barrier (.bump ⟨.phase (cta0 0) 2, .add, 1, ctaRel⟩)
      (.wait (.phase (cta0 0) 2) .ge 2 ctaAcq) Bool.false) :=
  TileLangSync.blockBarrier_eq _ rfl (by decide) (by decide) rfl

/-- Hand-written TileScale `T.put_block`, `T.get_block`, `T.st`, `T.ld`, `T.wait_eq`,
`T.wait_ge`, and `T.atom_add` event shapes align with `Scale.Mem` and `Scale.Comm` (#195). -/
theorem tilescale_lowering_alignment (x : Primitive.Args) (p : Addr) :
    Mem.lower .tileScale71e7145 .st "sys" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p sysRel]]) ∧
    Mem.lower .tileScale71e7145 .st "sys" "relaxed" { x with cells := [p] } =
      some (.lanes [[.access .store p sysRelx]]) ∧
    Mem.lower .tileScale71e7145 (.ld Bool.false) "sys" "acquire" { x with cells := [p] } =
      some (.lanes [[.access .load p sysAcq]]) ∧
    Mem.lower .tileScale71e7145 .atomAdd "sys" "acq_rel" { x with cells := [p] } =
      some (.lanes [[.access .update p sysAcqRel]]) ∧
    Comm.lowerWait .eq "sys" "acquire" { x with word := p, value := 1 } =
      some (.events [.wait (.word p) .eq 1 sysAcq]) ∧
    Comm.lowerWait .ge "sys" "acquire" { x with word := p, value := 1 } =
      some (.events [.wait (.word p) .ge 1 sysAcq]) :=
  ⟨rfl, rfl, rfl, rfl,
   Comm.lowerWait_eq (scope := "sys") (semantics := "acquire") (m := .atomic .sys .acquire) rfl .eq _,
   Comm.lowerWait_eq (scope := "sys") (semantics := "acquire") (m := .atomic .sys .acquire) rfl .ge _⟩

theorem tilescale_put_get_lowering (x : Primitive.Args) (h : x.src.length = x.dst.length) :
    Rows.TileScale.«put_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) ∧
    Rows.TileScale.«get_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  ⟨(Comm.copy_lane_eq_ld_st _ (by simp [Comm.copyRows]) x h).1,
   (Comm.copy_lane_eq_ld_st _ (by simp [Comm.copyRows]) x h).1⟩

/-! ## 9. Axiom & Trust-Assumption Audits -/

#axiomsClean tl01_drf
#axiomsClean tl01_completes
#axiomsClean tl01_outcome
#axiomsClean tl01_no_stale
#axiomsClean tl02_not_drf
#axiomsClean tl02_stale_reachable
#axiomsClean tl03_not_drf
#axiomsClean tl03_stale_reachable
#axiomsClean tl04_drf
#axiomsClean tl04_completes
#axiomsClean tl04_outcome
#axiomsClean tl04_no_overwrite
#axiomsClean tl05_not_drf
#axiomsClean tl05_overwrite_reachable
#axiomsClean tl06_drf
#axiomsClean tl06_completes
#axiomsClean tl06_outcome
#axiomsClean tl07_not_drf
#axiomsClean tl07_both_values_reachable
#axiomsClean tl08_drf
#axiomsClean tl08_completes
#axiomsClean tl08_outcome
#axiomsClean tl08_no_lost_update
#axiomsClean tl09_not_drf
#axiomsClean tl09_lost_update_reachable
#axiomsClean tl10_drf
#axiomsClean tl10_completes
#axiomsClean tl10_outcome
#axiomsClean tl10_no_stale

#axiomsClean ts01_drf
#axiomsClean ts01_completes
#axiomsClean ts01_outcome
#axiomsClean ts01_no_stale
#axiomsClean ts02_not_drf
#axiomsClean ts02_stale_reachable
#axiomsClean ts03_global_drf
#axiomsClean ts03_global_completes
#axiomsClean ts03_global_outcome
#axiomsClean ts03_global_no_stale
#axiomsClean ts03_ownRank_not_drf
#axiomsClean ts04_drf_any
#axiomsClean ts04_drf
#axiomsClean ts04_global_drf
#axiomsClean ts04_completes
#axiomsClean ts04_global_completes
#axiomsClean ts04_outcome
#axiomsClean ts04_global_outcome
#axiomsClean ts04_no_stale
#axiomsClean ts04_global_no_stale
#axiomsClean ts05_not_drf
#axiomsClean ts06_not_drf
#axiomsClean ts06_overwrite_reachable
#axiomsClean ts07_drf
#axiomsClean ts07_completes
#axiomsClean ts07_outcome
#axiomsClean ts07_no_stale
#axiomsClean ts08_not_drf
#axiomsClean ts08_relaxed_load_not_drf
#axiomsClean ts09_drf
#axiomsClean ts09_completes
#axiomsClean ts09_outcome
#axiomsClean ts09_no_lost_update
#axiomsClean ts10_not_drf
#axiomsClean ts10_lost_update_reachable

#axiomsClean tl01_sync_lowering
#axiomsClean tl10_block_barrier_lowering
#axiomsClean tilescale_lowering_alignment
#axiomsClean tilescale_put_get_lowering

/--
info: Trust assumptions used by tl01_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions tl01_drf

/--
info: Trust assumptions used by tl04_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions tl04_drf

/--
info: Trust assumptions used by tl10_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions tl10_drf

/--
info: Trust assumptions used by ts01_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions ts01_drf

/--
info: Trust assumptions used by ts03_global_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions ts03_global_drf

/--
info: Trust assumptions used by ts03_ownRank_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions ts03_ownRank_not_drf

/--
info: Trust assumptions used by ts04_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions ts04_drf

/--
info: Trust assumptions used by ts09_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions ts09_drf

/--
info: Trust assumptions used by tl01_sync_lowering:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions tl01_sync_lowering

end VeriTile.Tests.Dist.LitmusTileLang
