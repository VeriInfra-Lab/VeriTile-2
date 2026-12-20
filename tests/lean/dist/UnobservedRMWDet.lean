/- S4.8 option (b) (#2381, scope update 7881339848): Determinism candidates for
launches whose atomic RMW return values are unobserved and whose atomic writes
to the same word commute.

#54 (C3, part 2) is closed as refuted: the fetch-add counterexample of #2335
(`FetchAddObservation`) shows two complete runs with different final memories
under `Safe` and `DetRaceFree`. Scope update 7881339848 asks for the **commuting**
version: every atomic RMW return value is unobserved AND all atomic writes to
the same word commute, excluding both #2335 (`FetchAddObservation`) and Codex's
constant-set control (`BlindUpdate`).

This module formalizes three statements over `VeriTile.Dist`:

1. `UnobservedRMWDet` (plain unobserved RMW returns, no commutativity):
   `Safe ∧ DetRaceFree ∧ IgnoresRMW → EqualFinalMemory`.
   - Status: NON-VACUOUS AND REFUTED (`BlindUpdate.blindUpdate_refutes`,
     `not_unobservedRMWDet`), reproducing Codex's constant-set control on #54.
   - Controls: #2335 (`FetchAddObservation`) fails `IgnoresRMW` and
     `IgnoresAllReturns`; #53 (`AtomicSetRuns`) fails `DetRaceFree`.

2. `BlindUpdateAddOnlyDet` (update/add-only commutation — NOT the full commuting
   version because `updateAddRmwFn?` ignores atomic `.bump .set` writes and
   multi-event `CASGroup` waits):
   `Safe ∧ DetRaceFree ∧ IgnoresAllReturns ∧ CommutingUpdateAddOnly → EqualFinalMemory`.
   - Status: NON-VACUOUS AND REFUTED (`CasMutex.casMutex_refutes`,
     `not_blindUpdateAddOnlyDet`), demonstrating why the commuting premise MUST
     cover atomic `.bump .set` writes (and `CASGroup`s): `CasMutex` acquires a
     lock via `CASGroup [wait eq 0, set 1]` and releases via `set 0`, which do
     not commute (`CasMutex.not_commutingAtomicWrites`).

3. `CommutingUnobservedRMWDet` (the named commuting version for #2381):
   `SoundLaunch ∧ DetRaceFree ∧ IgnoresAllReturns ∧ CommutingAtomicWrites ∧ SingletonGroups → EqualFinalMemory`.
   - Uses `SoundLaunch` (matching Codex's `UnobservedCandidate.Claim` on
     `codex/54-canonical-controls`; `DetRaceFree` already implies `DRF`).
   - `CommutingAtomicWrites` covers EVERY atomic write to a word: `.access .update`,
     atomic `.access .store`, `.bump .add`, `.bump .set`, and transfer completion
     bumps (`.add` and `.set`).
   - Explicit exclusions:
     * #2335 (`FetchAddObservation`): `fetchAdd_fails_ignoresAllReturns` (`¬ IgnoresAllReturns`)
       and `fetchAdd_fails_ignoresRMW` (`¬ IgnoresRMW`).
     * Codex's constant-set control (`BlindUpdate`): `BlindUpdate.not_commutingAtomicWrites`
       (`¬ CommutingAtomicWrites`).
     * `CasMutex`: `CasMutex.not_commutingAtomicWrites` (`¬ CommutingAtomicWrites`)
       and `CasMutex.launchNotSingletonGroups` (`¬ SingletonGroups`).
   - Non-vacuity witness (`BlindDiscardedAdds.witness`): satisfies `SoundLaunch`,
     `Safe`, `DetRaceFree`, `IgnoresRMW`, `IgnoresAllReturns`,
     `CommutingAtomicWrites`, `SingletonGroups`, `Completes`, and
     `EqualFinalMemory` (`counter = 3`), emitting two distinct commuting atomic
     RMWs (`addCell 1` and `addCell 2`).
   - General proof status: open; see `documents/dist/S4_8_UnobservedRMWDet.md`
     for the exact lemma-level obstacle analysis against `StepComm.lean`,
     `StepCommDelivery.lean`, and `StepCommSim.lean` (including why `wait` on a
     commuted word is an enabledness-level observation boundary).

Nothing here is signed or entered in the ledger. -/
import VeriTile.Staging.Dist.JudgmentSpec
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import tests.lean.dist.FetchAddObservation
import tests.lean.dist.AtomicSetRuns
import tests.lean.dist.CanonicalRefutations

namespace VeriTile.Tests.UnobservedRMW
open VeriTile.Dist
open VeriTile.Triton (MemCell)

/-! ## 1. Candidate definitions -/

/-- An access mode that is atomic (CUDA atomic or NVSHMEM). -/
def isAtomicMode : Mode → Prop
  | .plain => False
  | .atomic _ _ => True
  | .shmem _ => True

/-- An emission performs an atomic read-modify-write if it is an atomic
`.access .update` or an atomic `.bump` with `.add`. -/
def isAtomicRMW (x : Emission) : Prop :=
  match x.event with
  | .access .update _ m => isAtomicMode m
  | .bump b => b.op = .add ∧ isAtomicMode b.mode
  | _ => False

/-- No continuation in `l` observes the return value of any atomic RMW: for every
emitted group `h :: t` with continuation `k`, varying the result list at
atomic-RMW positions leaves `k` unchanged. -/
def IgnoresRMW {P : Type} (l : Launch P) : Prop :=
  ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
    ∀ vs₁ vs₂ : List (Option MemCell),
      vs₁.length = (h :: t).length →
      vs₂.length = (h :: t).length →
      (∀ (i : Nat) x, (h :: t)[i]? = some x → ¬ isAtomicRMW x → vs₁[i]? = vs₂[i]?) →
      k vs₁ = k vs₂

/-- Stronger condition: no continuation in `l` depends on the return values of
any emitted event at all. -/
def IgnoresAllReturns {P : Type} (l : Launch P) : Prop :=
  ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k →
    ∀ vs₁ vs₂ : List (Option MemCell),
      vs₁.length = (h :: t).length →
      vs₂.length = (h :: t).length →
      k vs₁ = k vs₂

theorem ignoresRMW_of_ignoresAllReturns {P : Type} {l : Launch P}
    (h : IgnoresAllReturns l) : IgnoresRMW l :=
  fun a pc σ hd tl k nx vs₁ vs₂ len₁ len₂ _ => h a pc σ hd tl k nx vs₁ vs₂ len₁ len₂

/-- Cell-level effect of a word-counter atomic add of `n`. -/
def addCell (n : Nat) (c : MemCell) : MemCell :=
  match c.readAs .nat with
  | some old => .of .nat (old + n)
  | none => c

theorem addCell_comm (n m : Nat) (c : MemCell) :
    addCell n (addCell m c) = addCell m (addCell n c) := by
  unfold addCell
  cases h : c.readAs .nat with
  | none => simp [h]
  | some old => simp [Nat.add_right_comm]

/-- Cell-level update function of an atomic `.access .update` or `.bump .add`
emission at word `p` ONLY (intentionally omits `.bump .set` and atomic
`.access .store` to show why update/add-only commutation is too weak). -/
def updateAddRmwFn? (p : Addr) (x : Emission) : Option (MemCell → MemCell) :=
  match x.event, x.data with
  | .access .update q m, .update f =>
      if q = p ∧ m ≠ .plain then some f else none
  | .bump ⟨.word q, .add, n, m⟩, .noValue =>
      if q = p ∧ m ≠ .plain then some (addCell n) else none
  | .bump ⟨.word q, .add, n, m⟩, .discardAddResult =>
      if q = p ∧ m ≠ .plain then some (addCell n) else none
  | _, _ => none

/-- Narrow update/add-only commutativity predicate (misses atomic `.bump .set`
writes and `CASGroup` lock pairs; refuted by `CasMutex` below). -/
def CommutingUpdateAddOnly {P : Type} (l : Launch P) : Prop :=
  ∀ a₁ pc₁ σ₁ h₁ t₁ k₁, (l.program a₁).next pc₁ σ₁ = .emitGroup h₁ t₁ k₁ →
  ∀ a₂ pc₂ σ₂ h₂ t₂ k₂, (l.program a₂).next pc₂ σ₂ = .emitGroup h₂ t₂ k₂ →
  ∀ x ∈ h₁ :: t₁, ∀ y ∈ h₂ :: t₂, ∀ p f g,
    updateAddRmwFn? p x = some f → updateAddRmwFn? p y = some g →
    ∀ c : MemCell, f (g c) = g (f c)

/-- Full cell-level write function of ANY atomic write emission at word `p`:
covers `.access .update`, atomic `.access .store`, `.bump .add`, `.bump .set`
(including inside `CASGroup`s), and atomic transfer completion bumps. -/
def atomicWriteFn? (p : Addr) (x : Emission) : Option (MemCell → MemCell) :=
  match x.event, x.data with
  | .access .update q m, .update f =>
      if q = p ∧ m ≠ .plain then some f else none
  | .access .store q m, .store v =>
      if q = p ∧ m ≠ .plain then some (fun _ => v) else none
  | .bump ⟨.word q, .add, n, m⟩, .noValue =>
      if q = p ∧ m ≠ .plain then some (addCell n) else none
  | .bump ⟨.word q, .add, n, m⟩, .discardAddResult =>
      if q = p ∧ m ≠ .plain then some (addCell n) else none
  | .bump ⟨.word q, .set, n, m⟩, _ =>
      if q = p ∧ m ≠ .plain then some (fun _ => .of .nat n) else none
  | .initiate tr, _ =>
      match tr.completion with
      | some ⟨.word q, .add, n, m⟩ =>
          if q = p ∧ m ≠ .plain then some (addCell n) else none
      | some ⟨.word q, .set, n, m⟩ =>
          if q = p ∧ m ≠ .plain then some (fun _ => .of .nat n) else none
      | _ => none
  | _, _ => none

/-- Full pairwise commutativity of EVERY atomic write that `l` can emit to the
same word `p` (covering `.update`, atomic `.store`, `.bump .add`, `.bump .set`,
`CASGroup` members, and transfer completion bumps). -/
def CommutingAtomicWrites {P : Type} (l : Launch P) : Prop :=
  ∀ a₁ pc₁ σ₁ h₁ t₁ k₁, (l.program a₁).next pc₁ σ₁ = .emitGroup h₁ t₁ k₁ →
  ∀ a₂ pc₂ σ₂ h₂ t₂ k₂, (l.program a₂).next pc₂ σ₂ = .emitGroup h₂ t₂ k₂ →
  ∀ x ∈ h₁ :: t₁, ∀ y ∈ h₂ :: t₂, ∀ p f g,
    atomicWriteFn? p x = some f → atomicWriteFn? p y = some g →
    ∀ c : MemCell, f (g c) = g (f c)

/-- Every emitted group of `l` is a singleton (forbids multi-event `CASGroup`s). -/
def SingletonGroups {P : Type} (l : Launch P) : Prop :=
  ∀ a pc σ h t k, (l.program a).next pc σ = .emitGroup h t k → t = []

/-- Physical-cell determinism: any two complete runs end with identical cell
contents at every address. -/
def EqualFinalCells {P : Type} (l : Launch P) (s : DistState) : Prop :=
  ∀ {c₁ c₂ : Schedule} {f g : Config P},
    Run l (l.initial s) c₁ f → Complete f →
    Run l (l.initial s) c₂ g → Complete g →
    f.mem.cell = g.mem.cell

/-- Full-state determinism (matching the original C3 candidate): any two
complete runs end with identical `DistState`. -/
def EqualFinalMemory {P : Type} (l : Launch P) (s : DistState) : Prop :=
  ∀ {c₁ c₂ : Schedule} {f g : Config P},
    Run l (l.initial s) c₁ f → Complete f →
    Run l (l.initial s) c₂ g → Complete g →
    f.mem = g.mem

theorem equalFinalCells_of_equalFinalMemory {P : Type} {l : Launch P} {s : DistState}
    (h : EqualFinalMemory l s) : EqualFinalCells l s :=
  fun rf cf rg cg => congrArg DistState.cell (h rf cf rg cg)

/-- Candidate 1: unobserved atomic RMW return values alone (reproduces Codex's
#54 refutation). -/
def UnobservedRMWDet : Prop :=
  ∀ {P : Type} (l : Launch P) (s : DistState),
    Safe l s → DetRaceFree l s → IgnoresRMW l → EqualFinalMemory l s

/-- Candidate 2 (update/add-only commutation, NOT the full commuting version):
ignores `.bump .set` and `CASGroup` waits; refuted by `CasMutex`. -/
def BlindUpdateAddOnlyDet : Prop :=
  ∀ {P : Type} (l : Launch P) (s : DistState),
    Safe l s → DetRaceFree l s → IgnoresAllReturns l → CommutingUpdateAddOnly l →
    EqualFinalMemory l s

/-- Named commuting unobserved-RMW determinism candidate (#2381, scope update
7881339848). Uses `SoundLaunch l` (matching Codex's `UnobservedCandidate.Claim`
on `codex/54-canonical-controls`; `DetRaceFree l s` already includes `DRF l s`)
with full `CommutingAtomicWrites` (covering `.update`, atomic `.store`,
`.bump .add`, `.bump .set`, `CASGroup` writes, and completion bumps) and
`SingletonGroups` (excluding multi-event `CASGroup`s). -/
def CommutingUnobservedRMWDet : Prop :=
  ∀ {P : Type} (l : Launch P) (s : DistState),
    SoundLaunch l → DetRaceFree l s → IgnoresAllReturns l →
    CommutingAtomicWrites l → SingletonGroups l → EqualFinalMemory l s

/-! ## 2. Checks against #2335 (`FetchAddObservation`) and #53 (`AtomicSetRuns`) -/

section Controls

/-- The #2335 fetch-add counterexample falls outside `IgnoresRMW` (and hence
outside `IgnoresAllReturns`), even though all of its atomic writes commute
(`CommutingAtomicWrites`) and all groups are singletons. -/
theorem fetchAdd_fails_ignoresRMW (w : CellWrites) :
    ¬ IgnoresRMW (FetchAddObservation.launch w) ∧
    CommutingAtomicWrites (FetchAddObservation.launch w) ∧
    SingletonGroups (FetchAddObservation.launch w) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ig
    have eq := ig FetchAddObservation.first .start FetchAddObservation.zeroState
      (FetchAddObservation.addEvent FetchAddObservation.first) []
      FetchAddObservation.afterAdd rfl
      [some (.of .nat 0)] [some (.of .nat 1)] rfl rfl (by
        intro i x hi notRmw
        cases i with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
          subst hi
          exact False.elim (notRmw ⟨rfl, trivial⟩)
        | succ n => simp at hi)
    simp only [FetchAddObservation.afterAdd, FetchAddObservation.PC.got.injEq] at eq
    have hnat := congrArg (fun c : MemCell => c.readAs .nat) eq
    simp at hnat
  · intro a₁ pc₁ σ₁ h₁ t₁ k₁ nx₁ a₂ pc₂ σ₂ h₂ t₂ k₂ nx₂ x hx y hy p f g hf hg c
    cases pc₁ <;> simp only [FetchAddObservation.launch, FetchAddObservation.nextOf,
      Next.emitGroup.injEq, reduceCtorEq] at nx₁
    all_goals
      obtain ⟨rfl, rfl, -⟩ := nx₁
      simp only [List.mem_singleton] at hx
      subst hx
    · cases pc₂ <;> simp only [FetchAddObservation.launch, FetchAddObservation.nextOf,
        Next.emitGroup.injEq, reduceCtorEq] at nx₂
      all_goals
        obtain ⟨rfl, rfl, -⟩ := nx₂
        simp only [List.mem_singleton] at hy
        subst hy
      · simp only [FetchAddObservation.addEvent, FetchAddObservation.mode,
          atomicWriteFn?, ne_eq, reduceCtorEq, not_false_eq_true, and_true] at hf hg
        split_ifs at hf hg
        cases hf; cases hg
        exact addCell_comm 1 1 c
      · simp [FetchAddObservation.storeEvent, atomicWriteFn?] at hg
    · simp [FetchAddObservation.storeEvent, atomicWriteFn?] at hf
  · intro a pc σ h t k nx
    cases pc <;> simp only [FetchAddObservation.launch, FetchAddObservation.nextOf,
      Next.emitGroup.injEq, reduceCtorEq] at nx
    all_goals exact nx.2.1.symm

/-- Explicit exclusion of #2335 (`FetchAddObservation`) from `CommutingUnobservedRMWDet`:
it fails `IgnoresAllReturns`. -/
theorem fetchAdd_fails_ignoresAllReturns (w : CellWrites) :
    ¬ IgnoresAllReturns (FetchAddObservation.launch w) :=
  fun h => (fetchAdd_fails_ignoresRMW w).1 (ignoresRMW_of_ignoresAllReturns h)

/-- The #53 relaxed-SET control satisfies `IgnoresRMW`, `IgnoresAllReturns`,
and `SingletonGroups`, and is rejected specifically by `DetRaceFree`. -/
theorem atomicSet_control (w : CellWrites) (s : DistState) :
    IgnoresRMW (AtomicSetRuns.launch w) ∧
    IgnoresAllReturns (AtomicSetRuns.launch w) ∧
    SingletonGroups (AtomicSetRuns.launch w) ∧
    DRF (AtomicSetRuns.launch w) s ∧
    ¬ DetRaceFree (AtomicSetRuns.launch w) s := by
  have allRet : IgnoresAllReturns (AtomicSetRuns.launch w) := by
    intro a pc σ h t k nx vs₁ vs₂ _ _
    cases pc <;> simp only [AtomicSetRuns.launch, Bool.false_eq_true, ↓reduceIte,
      Next.emitGroup.injEq, reduceCtorEq] at nx
    obtain ⟨-, -, rfl⟩ := nx
    rfl
  refine ⟨ignoresRMW_of_ignoresAllReturns allRet, allRet, ?_,
    AtomicSetRuns.sets_drf_not_det w s⟩
  · intro a pc σ h t k nx
    cases pc <;> simp only [AtomicSetRuns.launch, Bool.false_eq_true, ↓reduceIte,
      Next.emitGroup.injEq, reduceCtorEq] at nx
    exact nx.2.1.symm

end Controls

/-! ## 3. Refutation of `UnobservedRMWDet`: `BlindUpdate`

Two CTAs each perform a single `.access .update` with `.atomic .sys .acqRel`
on the same word, overwriting it with `1` vs `2` while completely ignoring the
returned old cell (`fun _ => true`). Every reachable pair of updates is ordered
by `ReadsFrom` + `SyncEdge` in whichever direction the schedule ran them, so
`Safe`, `DetRaceFree`, `IgnoresAllReturns`, and `SingletonGroups` all hold, yet
the two complete schedules end with `2` vs `1`. -/

namespace BlindUpdate

def first : Agent := FetchAddObservation.first
def second : Agent := FetchAddObservation.second
def word : Addr := ⟨.global 0, "signal", 0⟩
def mode : Mode := .atomic .sys .acqRel

def valOf (a : Agent) : Nat := if a = first then 1 else 2

def updateEvent (a : Agent) : Emission :=
  ⟨a, .access .update word mode, .update (fun _ => .of .nat (valOf a))⟩

def launch (w : CellWrites) : Launch Bool where
  program a := ⟨fun _ => FetchAddObservation.emptySegment a, fun finished _ =>
    if finished then .finish else .emitGroup (updateEvent a) [] (fun _ => true)⟩
  start a := if a = first ∨ a = second then some false else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

def Live (a : Agent) : Prop := a = first ∨ a = second

def Shape (x : Occurrence) : Prop :=
  (∃ a, x = FetchAddObservation.segOcc a) ∨
    ∃ a, Live a ∧ x = .issued a (updateEvent a)

structure Inv (s : Config Bool) : Prop where
  pending : s.pending = []
  live : ∀ a, s.pc a ≠ none → Live a
  waiting : ∀ a h t k, s.pc a = some (.waiting h t k) →
    h = updateEvent a ∧ t = [] ∧ k = fun _ => true
  history : ∀ x ∈ s.history, Shape x

private theorem oneGroup {w : CellWrites} {a : Agent} {s f : Machine} {values}
    (group : FireGroup (launch w) a s [updateEvent a] f values) :
    f.pending = s.pending ∧ f.history = s.history ++ [.issued a (updateEvent a)] := by
  cases group with
  | cons _ _ _ fire rest =>
    cases rest
    cases fire
    exact ⟨rfl, rfl⟩

private theorem stepInv {w : CellWrites} {s f : Config Bool} {c}
    (inv : Inv s) (move : step (launch w) s c f) : Inv f := by
  obtain ⟨pending, live, waiting, history⟩ := inv
  cases move with
  | @segment a pc seg mem atPC code _ _ _ =>
    subst seg
    refine ⟨pending, fun b hb => ?_, fun b h t k atB => ?_, fun x memX => ?_⟩
    · by_cases eq : b = a
      · subst eq; exact live _ (by simp [atPC])
      · exact live b (by simpa [Function.update, eq] using hb)
    · by_cases eq : b = a
      · subst eq
        cases pc <;> simp [Function.update, launch, Next.cursor] at atB
        exact ⟨atB.1.symm, atB.2.1, atB.2.2.symm⟩
      · exact waiting b h t k (by simpa [Function.update, eq] using atB)
    · rcases List.mem_append.mp memX with old | new
      · exact history _ old
      · exact Or.inl ⟨a, List.mem_singleton.mp new⟩
  | @fire a h t k final values atPC _ events =>
    obtain ⟨rfl, rfl, rfl⟩ := waiting _ _ _ _ atPC
    have alive := live a (by simp [atPC])
    obtain ⟨pend, hist⟩ := oneGroup events
    refine ⟨pend.trans pending, fun b hb => ?_, fun b h' t' k' atB => ?_, fun x memX => ?_⟩
    · by_cases eq : b = a
      · subst eq; exact alive
      · exact live b (by simpa [Function.update, eq] using hb)
    · by_cases eq : b = a
      · subst eq; simp [Function.update] at atB
      · exact waiting b h' t' k' (by simpa [Function.update, eq] using atB)
    · change x ∈ final.history at memX
      rw [hist] at memX
      rcases List.mem_append.mp memX with old | new
      · exact history _ old
      · have here := List.mem_singleton.mp new
        subst here
        exact Or.inr ⟨a, alive, rfl⟩
  | deliver outstanding _ _ _ _ _ _ => simp [pending] at outstanding

private theorem runInv {w : CellWrites} {start stop : Config Bool} {sched}
    (steps : Run (launch w) start sched stop) (inv : Inv start) : Inv stop := by
  induction steps with
  | nil => exact inv
  | cons mv _ ih => exact ih (stepInv inv mv)

private theorem initialInv (w : CellWrites) (s : DistState) : Inv ((launch w).initial s) := by
  refine ⟨rfl, fun a ha => ?_, fun a h t k atA => ?_, by simp [Launch.initial]⟩
  · by_cases h : a = first ∨ a = second
    · exact h
    · simp [Launch.initial, launch, h] at ha
  · cases hx : (launch w).start a <;> simp [Launch.initial, hx] at atA

private theorem shapeOwner {x : Occurrence} (shape : Shape x) {b : Agent}
    (prog : x.program? = some b) : x.owner = b := by
  rcases shape with ⟨a, rfl⟩ | ⟨a, _, rfl⟩ <;>
    (simp only [FetchAddObservation.segOcc, Occurrence.program?, Option.some.injEq] at prog
     subst prog; rfl)

theorem launchSound (w : CellWrites) : SoundLaunch (launch w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => FetchAddObservation.emptySound a
  pidLength := by
    intro a c started isCta
    by_cases h : a = first ∨ a = second
    · rcases h with rfl | rfl <;> (cases isCta; rfl)
    · simp [launch, h] at started
  groups := by
    intro a pc s h t k emitted
    cases pc <;> simp [launch] at emitted
    obtain ⟨rfl, rfl, _⟩ := emitted
    exact ⟨Or.inl rfl, by simpa [updateEvent] using FetchAddObservation.own a⟩
  nestedPath := by
    intro s sched f run x hx y hy a px py
    have inv := runInv run (initialInv w s)
    rw [shapeOwner (inv.history x hx) px, shapeOwner (inv.history y hy) py]
    exact Or.inl (FetchAddObservation.own a)
  uniqueThreadPath := by
    intro s sched f run x hx y hy c g t ox oy a b px py
    have inv := runInv run (initialInv w s)
    exact (shapeOwner (inv.history x hx) px).symm.trans
      (ox.trans (oy.symm.trans (shapeOwner (inv.history y hy) py)))
  rosters := Launch.BarrierFree.rosters fun x ⟨_, pc, _, _, _, _, nx, hx⟩ => by
    cases pc <;> simp only [launch, Bool.false_eq_true, ↓reduceIte,
      Next.emitGroup.injEq, reduceCtorEq] at nx
    obtain ⟨rfl, rfl, -⟩ := nx
    simp only [List.mem_singleton] at hx
    subst hx
    refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩ <;>
      simp [updateEvent, Event.bump?] at *

/-- Any two updates in a history of `Shape` occurrences are directly ordered by
`ReadsFrom` + `SyncEdge`, because every intervening update extends the release
sequence. -/
private theorem updatesOrdered (w : CellWrites) (h : History) (shape : ∀ x ∈ h, Shape x)
    (q : Addr) {i j : Nat} {a b : Agent} (lt : i < j)
    (hi : h[i]? = some (.issued a (updateEvent a)))
    (hj : h[j]? = some (.issued b (updateEvent b))) :
    HB (launch w) h q i j := by
  refine SyncEdge.hb_of_readsFrom (rel := (a, (updateEvent a).event))
    (acq := (b, (updateEvent b).event)) (c := .word word) (m := mode) ?_ ?_ ?_ ?_ ?_
  · exact ⟨.word word, mode, mode, rfl, rfl,
      by simp [Mode.Pairs, mode, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
  · simp [hi, Occurrence.event?, updateEvent]
  · simp [hj, Occurrence.event?, updateEvent]
  · rfl
  · refine ⟨lt, fun k x _ _ hx kd m acc _ => ?_, by simp [Counter.IsBarrier]⟩
    rcases shape x (List.mem_of_getElem? hx) with ⟨c, rfl⟩ | ⟨c, _, rfl⟩
    · cases kd <;> cases m <;> simp [FetchAddObservation.segOcc, Occurrence.access] at acc
    · simp only [Occurrence.access, updateEvent, Event.accesses, List.mem_singleton,
        Prod.mk.injEq] at acc
      exact ⟨acc.1, .sys, .acqRel, acc.2.2⟩

theorem launchDetRaceFree (w : CellWrites) (s : DistState) : DetRaceFree (launch w) s := by
  have ordered : ∀ sched final, Run (launch w) ((launch w).initial s) sched final →
      ∀ i j x y p k k' m m', i < j → final.history[i]? = some x → final.history[j]? = some y →
        x.access p k m → y.access p k' m' → HB (launch w) final.history p i j := by
    intro sched final run i j x y p k k' m m' lt hx hy ax ay
    have inv := runInv run (initialInv w s)
    rcases inv.history _ (List.mem_of_getElem? hx) with ⟨a, rfl⟩ | ⟨a, _, rfl⟩
    · cases k <;> cases m <;> simp [FetchAddObservation.segOcc, Occurrence.access] at ax
    · rcases inv.history _ (List.mem_of_getElem? hy) with ⟨b, rfl⟩ | ⟨b, _, rfl⟩
      · cases k' <;> cases m' <;> simp [FetchAddObservation.segOcc, Occurrence.access] at ay
      · exact updatesOrdered w _ inv.history p lt hx hy
  constructor
  · intro sched final run
    rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, _, _, nhb⟩
    exact nhb (ordered sched final run i j x y p k k' m m' lt hx hy ax ay)
  · intro sched final run
    rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, _, _, nhb, _⟩
    exact nhb (ordered sched final run i j x y p k k' m m' lt hx hy ax ay)

theorem launchSafe (w : CellWrites) (s : DistState) : Safe (launch w) s := by
  refine ⟨launchSound w, (launchDetRaceFree w s).1, ?_⟩
  intro sched f run
  have inv := runInv run (initialInv w s)
  have free (p) : ¬ InFlight f.trace p := by
    apply FetchAddObservation.notInFlight
    intro x hx t
    obtain ⟨o, ho, eq⟩ := List.mem_filterMap.mp hx
    rcases inv.history o ho with ⟨a, rfl⟩ | ⟨a, _, rfl⟩ <;>
      simp [FetchAddObservation.segOcc, Occurrence.event?, updateEvent] at eq
    subst x; simp
  rintro (⟨a, cursor, atPC, stuck, _⟩ | ⟨o, mem, _⟩)
  · apply stuck
    cases cursor with
    | ready pc =>
      exact ⟨_, .segment atPC rfl rfl (by simp [launch, FetchAddObservation.emptySegment]) rfl⟩
    | waiting h t k =>
      obtain ⟨rfl, rfl, rfl⟩ := inv.waiting _ _ _ _ atPC
      refine ⟨_, .fire atPC (by simpa [updateEvent] using FetchAddObservation.own a)
        (.cons ?_ (fun _ p _ _ => free p) ?_ (.update _ _ _ _) (.nil _))⟩
      · intro kd p m acc
        simp only [updateEvent, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
        obtain ⟨-, rfl, -⟩ := acc
        exact ⟨trivial, Or.inr rfl⟩
      · simp [PendingFence, inv.pending]
  · simp [inv.pending] at mem

theorem launchIgnoresAllReturns (w : CellWrites) : IgnoresAllReturns (launch w) := by
  intro a pc σ h t k nx vs₁ vs₂ _ _
  cases pc <;> simp only [launch, Bool.false_eq_true, ↓reduceIte,
    Next.emitGroup.injEq, reduceCtorEq] at nx
  obtain ⟨-, -, rfl⟩ := nx
  rfl

theorem launchSingletonGroups (w : CellWrites) : SingletonGroups (launch w) := by
  intro a pc σ h t k nx
  cases pc <;> simp only [launch, Bool.false_eq_true, ↓reduceIte,
    Next.emitGroup.injEq, reduceCtorEq] at nx
  exact nx.2.1.symm

/-- Explicit exclusion of Codex's constant-set control (`BlindUpdate`) from
`CommutingUnobservedRMWDet`: it fails `CommutingAtomicWrites`. -/
theorem not_commutingAtomicWrites (w : CellWrites) : ¬ CommutingAtomicWrites (launch w) := by
  intro comm
  have h := comm first false (DistState.single default) (updateEvent first) [] (fun _ => true) rfl
    second false (DistState.single default) (updateEvent second) [] (fun _ => true) rfl
    (updateEvent first) (List.mem_cons_self ..) (updateEvent second) (List.mem_cons_self ..)
    word (fun _ => .of .nat (valOf first)) (fun _ => .of .nat (valOf second))
    (by simp [updateEvent, mode, atomicWriteFn?])
    (by simp [updateEvent, mode, atomicWriteFn?])
    (.of .nat 0)
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) h
  simp [valOf, first, second, FetchAddObservation.first, FetchAddObservation.second] at hnat

def opened (s : Config Bool) (a : Agent) : Config Bool :=
  { s with history := s.history ++ [FetchAddObservation.segOcc a],
           pc := Function.update s.pc a (some (.waiting (updateEvent a) [] (fun _ => true))) }

def updated (w : CellWrites) (s : Config Bool) (a : Agent) : Config Bool :=
  { s with mem := w.put s.mem word (.of .nat (valOf a)),
           history := s.history ++ [.issued a (updateEvent a)],
           pc := Function.update s.pc a (some (.ready true)) }

def closed (s : Config Bool) (a : Agent) : Config Bool :=
  { s with history := s.history ++ [FetchAddObservation.segOcc a],
           pc := Function.update s.pc a none }

abbrev afterTurn (w : CellWrites) (s : Config Bool) (a : Agent) : Config Bool :=
  closed (updated w (opened s a) a) a

def turn (a : Agent) : Schedule := [.agent a, .agent a, .agent a]

private theorem turnRun (w : CellWrites) (s : Config Bool) (a : Agent)
    (ready : s.pc a = some (.ready false)) (clear : s.pending = [])
    (free : ¬ InFlight (opened s a).trace word) :
    Run (launch w) s (turn a) (afterTurn w s a) := by
  refine .cons (t := opened s a)
    (.segment ready rfl rfl (by simp [launch, FetchAddObservation.emptySegment]) rfl) ?_
  refine .cons (t := updated w (opened s a) a)
    (.fire (s := opened s a) (a := a) (h := updateEvent a) (t := [])
      (k := fun _ => true) (values := [some ((opened s a).mem.cell word)])
      (by simp [opened]) (by simpa [updateEvent] using FetchAddObservation.own a) ?_) ?_
  · refine .cons ?_ ?_ ?_ (.update _ _ _ _) (.nil _)
    · intro kd p m acc
      simp only [updateEvent, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨-, rfl, -⟩ := acc
      exact ⟨trivial, Or.inr rfl⟩
    · intro kd p m acc
      simp only [updateEvent, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨-, rfl, -⟩ := acc
      exact free
    · simp [PendingFence, opened, clear]
  · exact .cons (.segment (pc := true) (by simp [updated]) rfl rfl
      (by simp [launch, FetchAddObservation.emptySegment]) rfl) (.nil _)

abbrev endFS (w : CellWrites) (s : DistState) : Config Bool :=
  afterTurn w (afterTurn w ((launch w).initial s) first) second

abbrev endSF (w : CellWrites) (s : DistState) : Config Bool :=
  afterTurn w (afterTurn w ((launch w).initial s) second) first

theorem runFS (w : CellWrites) (s : DistState) :
    Run (launch w) ((launch w).initial s) (turn first ++ turn second) (endFS w s) := by
  refine FetchAddObservation.appendRuns
    (turnRun w _ first (by simp [Launch.initial, launch]) rfl ?_)
    (turnRun w _ second (by
      simp [closed, updated, opened, Launch.initial, launch, Function.update,
        first, second, FetchAddObservation.first, FetchAddObservation.second]) rfl ?_)
  · exact FetchAddObservation.notInFlight _ _ (by
      simp [Machine.trace, opened, Launch.initial, FetchAddObservation.segOcc, Occurrence.event?])
  · exact FetchAddObservation.notInFlight _ _ (by
      simp [Machine.trace, closed, updated, opened, Launch.initial,
        FetchAddObservation.segOcc, Occurrence.event?, updateEvent])

theorem runSF (w : CellWrites) (s : DistState) :
    Run (launch w) ((launch w).initial s) (turn second ++ turn first) (endSF w s) := by
  refine FetchAddObservation.appendRuns
    (turnRun w _ second (by simp [Launch.initial, launch]) rfl ?_)
    (turnRun w _ first (by
      simp [closed, updated, opened, Launch.initial, launch, Function.update,
        first, second, FetchAddObservation.first, FetchAddObservation.second]) rfl ?_)
  · exact FetchAddObservation.notInFlight _ _ (by
      simp [Machine.trace, opened, Launch.initial, FetchAddObservation.segOcc, Occurrence.event?])
  · exact FetchAddObservation.notInFlight _ _ (by
      simp [Machine.trace, closed, updated, opened, Launch.initial,
        FetchAddObservation.segOcc, Occurrence.event?, updateEvent])

private theorem completeOf (w : CellWrites) (s : DistState) (a b : Agent)
    (pair : (a = first ∧ b = second) ∨ (a = second ∧ b = first)) :
    Complete (afterTurn w (afterTurn w ((launch w).initial s) a) b) := by
  have ne : a ≠ b := by
    rcases pair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
      simp [first, second, FetchAddObservation.first, FetchAddObservation.second]
  refine ⟨fun c => ?_, by simp [closed, updated, opened, Launch.initial]⟩
  by_cases cb : c = b
  · subst cb; simp [closed, Function.update]
  by_cases ca : c = a
  · subst ca; simp [closed, updated, opened, Function.update, ne]
  rcases pair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    simp [closed, updated, opened, Launch.initial, launch, Function.update, ca, cb]

theorem completeFS (w : CellWrites) (s : DistState) : Complete (endFS w s) :=
  completeOf w s first second (Or.inl ⟨rfl, rfl⟩)

theorem completeSF (w : CellWrites) (s : DistState) : Complete (endSF w s) :=
  completeOf w s second first (Or.inr ⟨rfl, rfl⟩)

theorem cellFS (w : CellWrites) (s : DistState) : (endFS w s).mem.cell word = .of .nat 2 := by
  simp [closed, updated, opened, w.read_same, valOf,
    first, second, FetchAddObservation.first, FetchAddObservation.second]

theorem cellSF (w : CellWrites) (s : DistState) : (endSF w s).mem.cell word = .of .nat 1 := by
  simp [closed, updated, opened, w.read_same, valOf]

/-- Non-vacuous refutation of `UnobservedRMWDet` (and even physical-cell
determinism under `Safe ∧ DetRaceFree ∧ IgnoresAllReturns ∧ SingletonGroups`). -/
theorem blindUpdate_refutes (w : CellWrites) (s : DistState) :
    Safe (launch w) s ∧ DetRaceFree (launch w) s ∧
    IgnoresRMW (launch w) ∧ IgnoresAllReturns (launch w) ∧
    SingletonGroups (launch w) ∧ ¬ CommutingAtomicWrites (launch w) ∧
    Completes (launch w) s ∧
    ∃ f g, Run (launch w) ((launch w).initial s) (turn first ++ turn second) f ∧
      Run (launch w) ((launch w).initial s) (turn second ++ turn first) g ∧
      Complete f ∧ Complete g ∧
      f.mem.cell word = .of .nat 2 ∧ g.mem.cell word = .of .nat 1 ∧
      f.mem.cell ≠ g.mem.cell ∧ f.mem ≠ g.mem := by
  have neCell : (endFS w s).mem.cell ≠ (endSF w s).mem.cell := by
    intro eq
    have h := congrFun eq word
    rw [cellFS, cellSF] at h
    have hnat := congrArg (fun c : MemCell => c.readAs .nat) h
    simp at hnat
  refine ⟨launchSafe w s, launchDetRaceFree w s,
    ignoresRMW_of_ignoresAllReturns (launchIgnoresAllReturns w),
    launchIgnoresAllReturns w, launchSingletonGroups w, not_commutingAtomicWrites w,
    ⟨_, _, runFS w s, completeFS w s, (launchDetRaceFree w s).1 _ _ (runFS w s)⟩,
    endFS w s, endSF w s, runFS w s, runSF w s, completeFS w s, completeSF w s,
    cellFS w s, cellSF w s, neCell, fun eq => neCell (congrArg DistState.cell eq)⟩

end BlindUpdate

/-- Candidate 1 (`UnobservedRMWDet`) is non-vacuous and false. -/
theorem not_unobservedRMWDet : ¬ UnobservedRMWDet := by
  intro det
  obtain ⟨safe, drf, ig, _, _, _, _, f, g, rf, rg, cf, cg, _, _, _, ne⟩ :=
    BlindUpdate.blindUpdate_refutes FetchAddObservation.putCellWrites (DistState.single default)
  exact ne (det _ _ safe drf ig rf cf rg cg)

/-! ## 4. Refutation of `BlindUpdateAddOnlyDet` (update/add-only commutation): `CasMutex`

Shows why the commuting premise MUST cover atomic `.bump .set` writes (not just
`.access .update` and `.bump .add`): under the narrow `CommutingUpdateAddOnly`
predicate, two CTAs can acquire a lock via a `SoundLaunch`-valid `CASGroup`
(`wait eq 0 (acquire)` + `set 1 (relaxed)`), write plain stores `data := 1` vs
`data := 2`, and unlock via `set 0 (release)`. `CasMutex` satisfies
`CommutingUpdateAddOnly` vacuously yet fails `CommutingAtomicWrites` (because
`set 1` and `set 0` do not commute) and fails `SingletonGroups`. -/

namespace CasMutex

def first : Agent := FetchAddObservation.first
def second : Agent := FetchAddObservation.second
def lock : Addr := ⟨.global 0, "lock", 0⟩
def data : Addr := ⟨.global 0, "data", 0⟩

theorem lock_ne_data : lock ≠ data := by simp [lock, data]
theorem first_ne_second : first ≠ second := by
  simp [first, second, FetchAddObservation.first, FetchAddObservation.second]

def valOf (a : Agent) : Nat := if a = first then 1 else 2

inductive PC where
  | start
  | locked
  | unlock
  | done
  deriving DecidableEq

def acqWait (a : Agent) : Emission :=
  ⟨a, .wait (.word lock) .eq 0 (.atomic .sys .acquire), .noValue⟩

def acqSet (a : Agent) : Emission :=
  ⟨a, .bump ⟨.word lock, .set, 1, .atomic .sys .relaxed⟩, .noValue⟩

def writeData (a : Agent) : Emission :=
  ⟨a, .access .store data .plain, .store (.of .nat (valOf a))⟩

def relSet (a : Agent) : Emission :=
  ⟨a, .bump ⟨.word lock, .set, 0, .atomic .sys .release⟩, .noValue⟩

def nextOf (a : Agent) : PC → Next PC
  | .start  => .emitGroup (acqWait a) [acqSet a] (fun _ => .locked)
  | .locked => .emitGroup (writeData a) [] (fun _ => .unlock)
  | .unlock => .emitGroup (relSet a) [] (fun _ => .done)
  | .done   => .finish

def launch (w : CellWrites) : Launch PC where
  program a := ⟨fun _ => FetchAddObservation.emptySegment a, fun pc _ => nextOf a pc⟩
  start a := if a = first ∨ a = second then some .start else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

def zeroLock : DistState := (DistState.single default).putCell lock (.of .nat 0)

def Live (a : Agent) : Prop := a = first ∨ a = second

def IsIssued (x : Occurrence) : Prop := ∃ a e, x = .issued a e

def Shape (x : Occurrence) : Prop :=
  (∃ a, x = FetchAddObservation.segOcc a) ∨
    ∃ a, Live a ∧
      (x = .issued a (acqWait a) ∨ x = .issued a (acqSet a) ∨
       x = .issued a (writeData a) ∨ x = .issued a (relSet a))

def InCS (s : Config PC) (a : Agent) : Prop :=
  s.pc a = some (.ready .locked) ∨
  s.pc a = some (.waiting (writeData a) [] (fun _ => .unlock)) ∨
  s.pc a = some (.ready .unlock) ∨
  s.pc a = some (.waiting (relSet a) [] (fun _ => .done))

/-- Direct PO or reads-from/sync edges used by `CasMutex` are preserved when
extending a history at the tail. -/
private theorem directHB_append {w : CellWrites} {h ext : History} {p : Addr} {i j : Nat}
    (edge : DirectHB (launch w) h p i j) : DirectHB (launch w) (h ++ ext) p i j := by
  obtain ⟨x, y, hx, hy, lt, kind⟩ := edge
  have hiLen : i < h.length := (List.getElem?_eq_some_iff.mp hx).1
  have hjLen : j < h.length := (List.getElem?_eq_some_iff.mp hy).1
  have hx' : (h ++ ext)[i]? = some x := by rw [List.getElem?_append_left hiLen]; exact hx
  have hy' : (h ++ ext)[j]? = some y := by rw [List.getElem?_append_left hjLen]; exact hy
  refine ⟨x, y, hx', hy', lt, ?_⟩
  rcases kind with po | round | deliv | sync | count | bar | quiet
  · exact Or.inl po
  · obtain ⟨c, a, b, m, m', members, k, isBar, ros, nd, ha, hb, init0, hk, _, src, dst, all, arr, pairs⟩ := round
    refine Or.inr (Or.inl ⟨c, a, b, m, m', members, k, isBar, ros, nd, ha, hb, init0, hk, lt,
      ?_, ?_, ?_, ?_, pairs⟩)
    · rw [List.getElem?_append_left hiLen]; exact src
    · rw [List.getElem?_append_left hjLen]; exact dst
    · rw [List.take_append_of_le_length (Nat.le_of_lt hjLen)]; exact all
    · dsimp only at arr ⊢
      rw [List.take_append_of_le_length (Nat.le_of_lt hjLen),
          List.take_append_of_le_length (by omega)]
      exact arr
  · exact Or.inr (Or.inr (Or.inl deliv))
  · obtain ⟨a, b, c, m, ex, ey, rel, ⟨_, rf, nb⟩, se⟩ := sync
    refine Or.inr (Or.inr (Or.inr (Or.inl ⟨a, b, c, m, ex, ey, rel, ⟨lt, ?_, nb⟩, se⟩)))
    intro k z ik kj hz
    rw [List.getElem?_append_left (by omega)] at hz
    exact rf k z ik kj hz
  · obtain ⟨a, ev, b, c, amt, m, cmp, n, m', _, src, bp, dst, cmpOk, nb, between, pairs⟩ := count
    refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
      ⟨a, ev, b, c, amt, m, cmp, n, m', lt, ?_, bp, ?_, cmpOk, nb, ?_, pairs⟩))))
    · rw [List.getElem?_append_left hiLen]; exact src
    · rw [List.getElem?_append_left hjLen]; exact dst
    · intro k z ik kj hz
      rw [List.getElem?_append_left (by omega)] at hz
      exact between k z ik kj hz
  · obtain ⟨a, t, s, r, n, o, hiD, sr, hr, round⟩ := bar
    have rLen : r < h.length := by
      have := round.choose_spec.choose_spec.choose_spec.choose_spec.choose_spec.choose_spec.choose_spec.2.2.2.2.2.2.2.1
      omega
    obtain ⟨c, a', b, m, m', members, k, isBar, ros, nd, ha, hb, init0, hk, rj, src, dst, all, arr, pairs⟩ := round
    refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
      ⟨a, t, s, r, n, o, ?_, sr, ?_,
       ⟨c, a', b, m, m', members, k, isBar, ros, nd, ha, hb, init0, hk, rj, ?_, ?_, ?_, ?_, pairs⟩⟩)))))
    · rw [List.getElem?_append_left hiLen]; exact hiD
    · rw [List.getElem?_append_left rLen]; exact hr
    · rw [List.getElem?_append_left rLen]; exact src
    · rw [List.getElem?_append_left hjLen]; exact dst
    · rw [List.take_append_of_le_length (Nat.le_of_lt hjLen)]; exact all
    · dsimp only at arr ⊢
      rw [List.take_append_of_le_length (Nat.le_of_lt hjLen),
          List.take_append_of_le_length (by omega)]
      exact arr
  · obtain ⟨a, t, s, q, r, b, o, e, hiD, pdst, comp, count, qr, hq, hr, rk, hjE, reachOk, pub⟩ := quiet
    have rj : r < j := by
      rcases pub with ⟨_, _, _, _, _, _, _, _, _, lt', _⟩ | ⟨_, _, _, _, _, ⟨lt', _⟩, _⟩ <;> exact lt'
    have qLen : q < h.length := by omega
    have rLen : r < h.length := by omega
    refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
      ⟨a, t, s, q, r, b, o, e, ?_, pdst, comp, ?_, qr, ?_, ?_, rk, ?_, reachOk, ?_⟩)))))
    · rw [List.getElem?_append_left hiLen]; exact hiD
    · obtain ⟨a', ev, b', c, amt, m, cmp, n, m', iq, src, bp, dst, cmpOk, nb, between, pairs⟩ := count
      refine ⟨a', ev, b', c, amt, m, cmp, n, m', iq, ?_, bp, ?_, cmpOk, nb, ?_, pairs⟩
      · rw [List.getElem?_append_left hiLen]; exact src
      · rw [List.getElem?_append_left qLen]; exact dst
      · intro k z ik kq hz
        rw [List.getElem?_append_left (by omega)] at hz
        exact between k z ik kq hz
    · rw [List.getElem?_append_left qLen]; exact hq
    · rw [List.getElem?_append_left rLen]; exact hr
    · rw [List.getElem?_append_left hjLen]; exact hjE
    · rcases pub with cnt | ⟨rel, c, m, hrel, relOf, ⟨_, rf, nb⟩, se⟩
      · obtain ⟨a', ev, b', c, amt, m, cmp, n, m', rj', src, bp, dst, cmpOk, nb, between, pairs⟩ := cnt
        refine Or.inl ⟨a', ev, b', c, amt, m, cmp, n, m', rj', ?_, bp, ?_, cmpOk, nb, ?_, pairs⟩
        · rw [List.getElem?_append_left rLen]; exact src
        · rw [List.getElem?_append_left hjLen]; exact dst
        · intro k z rk kj hz
          rw [List.getElem?_append_left (by omega)] at hz
          exact between k z rk kj hz
      · refine Or.inr ⟨rel, c, m, ?_, relOf, ⟨rj, ?_, nb⟩, se⟩
        · rw [List.getElem?_append_left rLen]; exact hrel
        · intro k z rk kj hz
          rw [List.getElem?_append_left (by omega)] at hz
          exact rf k z rk kj hz

private theorem hb_append {w : CellWrites} {h ext : History} {p : Addr} {i j : Nat}
    (ord : HB (launch w) h p i j) : HB (launch w) (h ++ ext) p i j := by
  induction ord with
  | single e => exact .single (directHB_append e)
  | tail _ e ih => exact ih.trans (.single (directHB_append e))

structure CasInv (w : CellWrites) (s : Config PC) : Prop where
  pending : s.pending = []
  live : ∀ a, s.pc a ≠ none → Live a
  waiting : ∀ a h t k, s.pc a = some (.waiting h t k) →
    (h = acqWait a ∧ t = [acqSet a] ∧ k = fun _ => .locked) ∨
    (h = writeData a ∧ t = [] ∧ k = fun _ => .unlock) ∨
    (h = relSet a ∧ t = [] ∧ k = fun _ => .done)
  history : ∀ x ∈ s.history, Shape x
  mutex : ¬ (InCS s first ∧ InCS s second)
  lockHeld : (InCS s first ∨ InCS s second) → (s.mem.cell lock).readAs .nat = some 1
  lockFree : ¬ (InCS s first ∨ InCS s second) → (s.mem.cell lock).readAs .nat = some 0
  allOrdered : ∀ p i j x y, i < j → s.history[i]? = some x → s.history[j]? = some y →
    IsIssued x → IsIssued y → HB (launch w) s.history p i j
  lastInCS : ∀ a, InCS s a →
    ∃ (r : Nat) (e : Emission), s.history[r]? = some (Occurrence.issued a e) ∧
      ∀ (k : Nat) (x : Occurrence), r < k → s.history[k]? = some x → ¬ IsIssued x
  lastReleased : ¬ (InCS s first ∨ InCS s second) →
    (∀ x ∈ s.history, ¬ IsIssued x) ∨
    ∃ (b : Agent) (r : Nat), s.history[r]? = some (Occurrence.issued b (relSet b)) ∧
      ∀ (k : Nat) (x : Occurrence), r < k → s.history[k]? = some x → ¬ IsIssued x

private theorem inCS_ne_other {s : Config PC} (mx : ¬ (InCS s first ∧ InCS s second))
    {a b : Agent} (ha : InCS s a) (hb : InCS s b) (la : Live a) (lb : Live b) : a = b := by
  rcases la with rfl | rfl <;> rcases lb with rfl | rfl
  · rfl
  · exact False.elim (mx ⟨ha, hb⟩)
  · exact False.elim (mx ⟨hb, ha⟩)
  · rfl

private theorem seg_preserves_inCS {s : Config PC} {a : Agent} {pc : PC}
    (atPC : s.pc a = some (.ready pc)) (b : Agent) :
    InCS { s with
      history := s.history ++ [FetchAddObservation.segOcc a]
      pc := Function.update s.pc a ((nextOf a pc).cursor) } b ↔ InCS s b := by
  by_cases eq : b = a
  · subst eq
    cases pc <;> simp [InCS, nextOf, Next.cursor, atPC, Function.update]
  · simp [InCS, Function.update, eq]

private theorem fire_acq_group {w : CellWrites} {a : Agent} {s f : Machine} {values}
    (group : FireGroup (launch w) a s [acqWait a, acqSet a] f values) :
    (s.mem.cell lock).readAs .nat = some 0 ∧
    f.mem = w.put s.mem lock (.of .nat 1) ∧
    f.pending = s.pending ∧
    f.history = s.history ++ [.issued a (acqWait a), .issued a (acqSet a)] := by
  cases group with
  | cons _ _ _ fire₁ rest₁ =>
    cases fire₁ with
    | wait _ _ _ _ _ old read enabled =>
      simp only [Cmp.holds] at enabled
      subst enabled
      simp only [Machine.count?] at read
      cases rest₁ with
      | cons _ _ _ fire₂ rest₂ =>
        cases rest₂
        cases fire₂
        refine ⟨read, rfl, rfl, ?_⟩
        simp [List.append_assoc]

private theorem fire_writeData_group {w : CellWrites} {a : Agent} {s f : Machine} {values}
    (group : FireGroup (launch w) a s [writeData a] f values) :
    f.mem = w.put s.mem data (.of .nat (valOf a)) ∧
    f.pending = s.pending ∧
    f.history = s.history ++ [.issued a (writeData a)] := by
  cases group with
  | cons _ _ _ fire rest =>
    cases rest
    cases fire
    exact ⟨rfl, rfl, rfl⟩

private theorem fire_rel_group {w : CellWrites} {a : Agent} {s f : Machine} {values}
    (group : FireGroup (launch w) a s [relSet a] f values) :
    f.mem = w.put s.mem lock (.of .nat 0) ∧
    f.pending = s.pending ∧
    f.history = s.history ++ [.issued a (relSet a)] := by
  cases group with
  | cons _ _ _ fire rest =>
    cases rest
    cases fire
    exact ⟨rfl, rfl, rfl⟩

private theorem stepInv {w : CellWrites} {s f : Config PC} {c}
    (inv : CasInv w s) (move : step (launch w) s c f) : CasInv w f := by
  obtain ⟨pending, live, waiting, history, mutex, lockHeld, lockFree,
    allOrdered, lastInCS, lastReleased⟩ := inv
  cases move with
  | @segment a pc seg mem atPC code _ _ ok =>
    subst seg
    rw [show ((launch w).program a).segment pc = FetchAddObservation.emptySegment a from rfl] at ok
    change some s.mem = some mem at ok
    cases Option.some.inj ok
    have hInCS : ∀ b, InCS { s with
        history := s.history ++ [FetchAddObservation.segOcc a]
        pc := Function.update s.pc a ((nextOf a pc).cursor) } b ↔ InCS s b :=
      seg_preserves_inCS atPC
    refine ⟨pending, fun b hb => ?_, fun b h t k atB => ?_, fun x memX => ?_,
      ?_, ?_, ?_, ?_, ?_, ?_⟩
    · by_cases eq : b = a
      · subst eq; exact live _ (by simp [atPC])
      · exact live b (by simpa [Function.update, eq] using hb)
    · by_cases eq : b = a
      · subst eq
        cases pc <;> simp [Function.update, launch, nextOf, Next.cursor] at atB
        · exact Or.inl ⟨atB.1.symm, atB.2.1.symm, atB.2.2.symm⟩
        · exact Or.inr (Or.inl ⟨atB.1.symm, atB.2.1, atB.2.2.symm⟩)
        · exact Or.inr (Or.inr ⟨atB.1.symm, atB.2.1, atB.2.2.symm⟩)
      · exact waiting b h t k (by simpa [Function.update, eq] using atB)
    · rcases List.mem_append.mp memX with old | new
      · exact history _ old
      · exact Or.inl ⟨a, List.mem_singleton.mp new⟩
    · intro ⟨h1, h2⟩; exact mutex ⟨(hInCS first).mp h1, (hInCS second).mp h2⟩
    · intro h; exact lockHeld (h.imp (hInCS first).mp (hInCS second).mp)
    · intro h; exact lockFree (fun h' => h (h'.imp (hInCS first).mpr (hInCS second).mpr))
    · intro p i j x y lt hx hy ix iy
      have hne : ∀ z, z = FetchAddObservation.segOcc a → ¬ IsIssued z := by
        rintro _ rfl ⟨_, _, h⟩; cases h
      have hjLen : j < s.history.length := by
        have hlt := (List.getElem?_eq_some_iff.mp hy).1
        simp only [List.length_append, List.length_singleton] at hlt
        by_contra hge
        have heq : j = s.history.length := by omega
        subst heq
        simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
          List.getElem?_cons_zero, Option.some.injEq] at hy
        exact hne y hy.symm iy
      have hiLen : i < s.history.length := by omega
      rw [List.getElem?_append_left hiLen] at hx
      rw [List.getElem?_append_left hjLen] at hy
      exact hb_append (allOrdered p i j x y lt hx hy ix iy)
    · intro b hb
      obtain ⟨r, e, hr, hlast⟩ := lastInCS b ((hInCS b).mp hb)
      have rLen : r < s.history.length := (List.getElem?_eq_some_iff.mp hr).1
      refine ⟨r, e, by rw [List.getElem?_append_left rLen]; exact hr, fun k x rk hx => ?_⟩
      by_cases kLen : k < s.history.length
      · rw [List.getElem?_append_left kLen] at hx; exact hlast k x rk hx
      · have hlt := (List.getElem?_eq_some_iff.mp hx).1
        simp only [List.length_append, List.length_singleton] at hlt
        have heq : k = s.history.length := by omega
        subst heq
        simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
          List.getElem?_cons_zero, Option.some.injEq] at hx
        rintro ⟨_, _, bad⟩; rw [← hx] at bad; cases bad
    · intro hnone
      have hnone' : ¬ (InCS s first ∨ InCS s second) :=
        fun h => hnone (h.imp (hInCS first).mpr (hInCS second).mpr)
      rcases lastReleased hnone' with empty | ⟨b, r, hr, hlast⟩
      · left
        intro x hx
        rcases List.mem_append.mp hx with old | new
        · exact empty x old
        · rw [List.mem_singleton.mp new]; rintro ⟨_, _, bad⟩; cases bad
      · right
        have rLen : r < s.history.length := (List.getElem?_eq_some_iff.mp hr).1
        refine ⟨b, r, by rw [List.getElem?_append_left rLen]; exact hr, fun k x rk hx => ?_⟩
        by_cases kLen : k < s.history.length
        · rw [List.getElem?_append_left kLen] at hx; exact hlast k x rk hx
        · have hlt := (List.getElem?_eq_some_iff.mp hx).1
          simp only [List.length_append, List.length_singleton] at hlt
          have heq : k = s.history.length := by omega
          subst heq
          simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
            List.getElem?_cons_zero, Option.some.injEq] at hx
          rintro ⟨_, _, bad⟩; rw [← hx] at bad; cases bad
  | @fire a h t k final values atPC _ events =>
    have alive := live a (by simp [atPC])
    rcases waiting _ _ _ _ atPC with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · -- Case 1: `a` fires `[acqWait a, acqSet a]`
      obtain ⟨read0, memEq, pendEq, histEq⟩ := fire_acq_group events
      have noneInCS : ¬ (InCS s first ∨ InCS s second) := by
        intro h
        have read1 := lockHeld h
        rw [read0] at read1
        cases read1
      have hInCS : ∀ b, InCS { final with pc := Function.update s.pc a (some (.ready .locked)) } b ↔
          b = a := by
        intro b
        by_cases eq : b = a
        · subst eq; simp [InCS, Function.update]
        · constructor
          · intro hb
            have hb' : InCS s b := by simpa [InCS, Function.update, eq] using hb
            have lb : Live b := by
              apply live b
              rcases hb' with h1 | h1 | h1 | h1 <;> simp [h1]
            rcases lb with rfl | rfl
            · exact False.elim (noneInCS (Or.inl hb'))
            · exact False.elim (noneInCS (Or.inr hb'))
          · intro h; exact False.elim (eq h)
      refine ⟨pendEq.trans pending, fun b hb => ?_, fun b h' t' k' atB => ?_, fun x memX => ?_,
        ?_, ?_, ?_, ?_, ?_, ?_⟩
      · by_cases eq : b = a
        · subst eq; exact alive
        · exact live b (by simpa [Function.update, eq] using hb)
      · by_cases eq : b = a
        · subst eq; simp [Function.update] at atB
        · exact waiting b h' t' k' (by simpa [Function.update, eq] using atB)
      · change x ∈ final.history at memX
        rw [histEq] at memX
        rcases List.mem_append.mp memX with old | new
        · exact history _ old
        · simp only [List.mem_cons, List.not_mem_nil, or_false] at new
          rcases new with rfl | rfl
          · exact Or.inr ⟨a, alive, Or.inl rfl⟩
          · exact Or.inr ⟨a, alive, Or.inr (Or.inl rfl)⟩
      · intro ⟨h1, h2⟩
        have e1 := (hInCS first).mp h1
        have e2 := (hInCS second).mp h2
        exact first_ne_second (e1.trans e2.symm)
      · intro _; change (final.mem.cell lock).readAs .nat = some 1
        rw [memEq, w.read_same]; rfl
      · intro hnone
        have ha : InCS { final with pc := Function.update s.pc a (some (.ready .locked)) } a :=
          (hInCS a).mpr rfl
        rcases alive with rfl | rfl
        · exact False.elim (hnone (Or.inl ha))
        · exact False.elim (hnone (Or.inr ha))
      · -- allOrdered after `[acqWait a, acqSet a]`
        intro p i j x y lt hx hy ix iy
        change final.history[i]? = some x at hx
        change final.history[j]? = some y at hy
        change HB (launch w) final.history p i j
        rw [histEq] at hx hy ⊢
        let n := s.history.length
        have hjBound : j < n + 2 := by
          have := (List.getElem?_eq_some_iff.mp hy).1
          simpa [n] using this
        have poNew : HB (launch w) (s.history ++ [.issued a (acqWait a), .issued a (acqSet a)])
            p n (n + 1) := by
          refine .single ⟨.issued a (acqWait a), .issued a (acqSet a), ?_, ?_, by omega,
            Or.inl ⟨a, rfl, rfl⟩⟩
          · simp [n]
          · rw [List.getElem?_append_right (by omega)]; simp [n]
        by_cases hjOld : j < n
        · have hiOld : i < n := by omega
          rw [List.getElem?_append_left hiOld] at hx
          rw [List.getElem?_append_left hjOld] at hy
          exact hb_append (allOrdered p i j x y lt hx hy ix iy)
        · by_cases hiOld : i < n
          · rw [List.getElem?_append_left hiOld] at hx
            rcases lastReleased noneInCS with empty | ⟨b, r, hr, hlast⟩
            · exact False.elim (empty x (List.mem_of_getElem? hx) ix)
            · have rLen : r < n := (List.getElem?_eq_some_iff.mp hr).1
              have ir : i ≤ r := by
                by_contra hgt
                exact hlast i x (by omega) hx ix
              have syncRN : HB (launch w)
                  (s.history ++ [.issued a (acqWait a), .issued a (acqSet a)]) p r n := by
                refine SyncEdge.hb_of_readsFrom (rel := (b, (relSet b).event))
                  (acq := (a, (acqWait a).event)) (c := .word lock) (m := .atomic .sys .release)
                  ?_ ?_ ?_ ?_ ?_
                · exact ⟨.word lock, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
                    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩
                · rw [List.getElem?_append_left rLen, hr]; rfl
                · simp [n, Occurrence.event?, acqWait]
                · rfl
                · refine ⟨rLen, fun k z rk kn hz => ?_, by simp [Counter.IsBarrier]⟩
                  rw [List.getElem?_append_left kn] at hz
                  intro kd m acc _
                  rcases history z (List.mem_of_getElem? hz) with ⟨c, rfl⟩ | ⟨c, _, hzShape⟩
                  · cases kd <;> cases m <;> simp [FetchAddObservation.segOcc, Occurrence.access] at acc
                  · rcases hzShape with rfl | rfl | rfl | rfl <;>
                      exact False.elim (hlast k _ rk hz ⟨c, _, rfl⟩)
              have toN : HB (launch w)
                  (s.history ++ [.issued a (acqWait a), .issued a (acqSet a)]) p i n := by
                rcases Nat.eq_or_lt_of_le ir with rfl | iltr
                · exact syncRN
                · exact (hb_append (allOrdered p i r x (.issued b (relSet b)) iltr hx hr ix
                    ⟨b, relSet b, rfl⟩)).trans syncRN
              have hjCases : j = n ∨ j = n + 1 := by omega
              rcases hjCases with rfl | rfl
              · exact toN
              · exact toN.trans poNew
          · have hiEq : i = n := by omega
            have hjEq : j = n + 1 := by omega
            subst hiEq; subst hjEq
            exact poNew
      · -- lastInCS after `[acqWait a, acqSet a]`
        intro b hb
        have eq : b = a := (hInCS b).mp hb
        subst eq
        refine ⟨s.history.length + 1, acqSet b, ?_, ?_⟩
        · change final.history[s.history.length + 1]? = some (.issued b (acqSet b))
          rw [histEq, List.getElem?_append_right (by omega)]
          simp
        · intro k x rk hx
          change final.history[k]? = some x at hx
          have := (List.getElem?_eq_some_iff.mp hx).1
          rw [histEq] at this
          simp at this
          omega
      · -- lastReleased vacuous since `a` is now in CS
        intro hnone
        have ha : InCS { final with pc := Function.update s.pc a (some (.ready .locked)) } a :=
          (hInCS a).mpr rfl
        rcases alive with rfl | rfl
        · exact False.elim (hnone (Or.inl ha))
        · exact False.elim (hnone (Or.inr ha))
    · -- Case 2: `a` fires `[writeData a]`
      obtain ⟨memEq, pendEq, histEq⟩ := fire_writeData_group events
      have aInCS : InCS s a := Or.inr (Or.inl atPC)
      have hInCS : ∀ b, InCS { final with pc := Function.update s.pc a (some (.ready .unlock)) } b ↔
          InCS s b := by
        intro b
        by_cases eq : b = a
        · subst eq; simp [InCS, Function.update, atPC]
        · simp [InCS, Function.update, eq]
      refine ⟨pendEq.trans pending, fun b hb => ?_, fun b h' t' k' atB => ?_, fun x memX => ?_,
        ?_, ?_, ?_, ?_, ?_, ?_⟩
      · by_cases eq : b = a
        · subst eq; exact alive
        · exact live b (by simpa [Function.update, eq] using hb)
      · by_cases eq : b = a
        · subst eq; simp [Function.update] at atB
        · exact waiting b h' t' k' (by simpa [Function.update, eq] using atB)
      · change x ∈ final.history at memX
        rw [histEq] at memX
        rcases List.mem_append.mp memX with old | new
        · exact history _ old
        · rw [List.mem_singleton.mp new]
          exact Or.inr ⟨a, alive, Or.inr (Or.inr (Or.inl rfl))⟩
      · intro ⟨h1, h2⟩; exact mutex ⟨(hInCS first).mp h1, (hInCS second).mp h2⟩
      · intro _
        change (final.mem.cell lock).readAs .nat = some 1
        rw [memEq, w.read_other _ _ _ _ lock_ne_data]
        rcases alive with rfl | rfl
        · exact lockHeld (Or.inl aInCS)
        · exact lockHeld (Or.inr aInCS)
      · intro hnone
        rcases alive with rfl | rfl
        · exact False.elim (hnone (Or.inl ((hInCS first).mpr aInCS)))
        · exact False.elim (hnone (Or.inr ((hInCS second).mpr aInCS)))
      · -- allOrdered after `[writeData a]`
        intro p i j x y lt hx hy ix iy
        change final.history[i]? = some x at hx
        change final.history[j]? = some y at hy
        change HB (launch w) final.history p i j
        rw [histEq] at hx hy ⊢
        let n := s.history.length
        have hjBound : j < n + 1 := by
          have := (List.getElem?_eq_some_iff.mp hy).1
          simpa [n] using this
        by_cases hjOld : j < n
        · have hiOld : i < n := by omega
          rw [List.getElem?_append_left hiOld] at hx
          rw [List.getElem?_append_left hjOld] at hy
          exact hb_append (allOrdered p i j x y lt hx hy ix iy)
        · have hjEq : j = n := by omega
          subst hjEq
          have hiOld : i < n := by omega
          rw [List.getElem?_append_left hiOld] at hx
          obtain ⟨r, e, hr, hlast⟩ := lastInCS a aInCS
          have rLen : r < n := (List.getElem?_eq_some_iff.mp hr).1
          have ir : i ≤ r := by
            by_contra hgt
            exact hlast i x (by omega) hx ix
          have poRN : HB (launch w) (s.history ++ [.issued a (writeData a)]) p r n := by
            refine .single ⟨.issued a e, .issued a (writeData a), ?_, ?_, rLen,
              Or.inl ⟨a, rfl, rfl⟩⟩
            · rw [List.getElem?_append_left rLen]; exact hr
            · simp [n]
          rcases Nat.eq_or_lt_of_le ir with rfl | iltr
          · exact poRN
          · exact (hb_append (allOrdered p i r x (.issued a e) iltr hx hr ix ⟨a, e, rfl⟩)).trans poRN
      · -- lastInCS after `[writeData a]`
        intro b hb
        have hb' := (hInCS b).mp hb
        have lb : Live b := by
          apply live b
          rcases hb' with h1 | h1 | h1 | h1 <;> simp [h1]
        have eq : b = a := inCS_ne_other mutex hb' aInCS lb alive
        subst eq
        refine ⟨s.history.length, writeData b, ?_, ?_⟩
        · change final.history[s.history.length]? = some (.issued b (writeData b))
          rw [histEq]; simp
        · intro k x rk hx
          change final.history[k]? = some x at hx
          have := (List.getElem?_eq_some_iff.mp hx).1
          rw [histEq] at this; simp at this; omega
      · intro hnone
        rcases alive with rfl | rfl
        · exact False.elim (hnone (Or.inl ((hInCS first).mpr aInCS)))
        · exact False.elim (hnone (Or.inr ((hInCS second).mpr aInCS)))
    · -- Case 3: `a` fires `[relSet a]`
      obtain ⟨memEq, pendEq, histEq⟩ := fire_rel_group events
      have aInCS : InCS s a := Or.inr (Or.inr (Or.inr atPC))
      have noInCS : ∀ b, ¬ InCS { final with pc := Function.update s.pc a (some (.ready .done)) } b := by
        intro b hb
        by_cases eq : b = a
        · subst eq; simp [InCS, Function.update] at hb
        · have hb' : InCS s b := by simpa [InCS, Function.update, eq] using hb
          have lb : Live b := by
            apply live b
            rcases hb' with h1 | h1 | h1 | h1 <;> simp [h1]
          exact eq (inCS_ne_other mutex hb' aInCS lb alive)
      refine ⟨pendEq.trans pending, fun b hb => ?_, fun b h' t' k' atB => ?_, fun x memX => ?_,
        ?_, ?_, ?_, ?_, ?_, ?_⟩
      · by_cases eq : b = a
        · subst eq; exact alive
        · exact live b (by simpa [Function.update, eq] using hb)
      · by_cases eq : b = a
        · subst eq; simp [Function.update] at atB
        · exact waiting b h' t' k' (by simpa [Function.update, eq] using atB)
      · change x ∈ final.history at memX
        rw [histEq] at memX
        rcases List.mem_append.mp memX with old | new
        · exact history _ old
        · rw [List.mem_singleton.mp new]
          exact Or.inr ⟨a, alive, Or.inr (Or.inr (Or.inr rfl))⟩
      · intro ⟨h1, _⟩; exact noInCS first h1
      · intro h; rcases h with h1 | h2
        · exact False.elim (noInCS first h1)
        · exact False.elim (noInCS second h2)
      · intro _
        change (final.mem.cell lock).readAs .nat = some 0
        rw [memEq, w.read_same]; rfl
      · -- allOrdered after `[relSet a]`
        intro p i j x y lt hx hy ix iy
        change final.history[i]? = some x at hx
        change final.history[j]? = some y at hy
        change HB (launch w) final.history p i j
        rw [histEq] at hx hy ⊢
        let n := s.history.length
        have hjBound : j < n + 1 := by
          have := (List.getElem?_eq_some_iff.mp hy).1
          simpa [n] using this
        by_cases hjOld : j < n
        · have hiOld : i < n := by omega
          rw [List.getElem?_append_left hiOld] at hx
          rw [List.getElem?_append_left hjOld] at hy
          exact hb_append (allOrdered p i j x y lt hx hy ix iy)
        · have hjEq : j = n := by omega
          subst hjEq
          have hiOld : i < n := by omega
          rw [List.getElem?_append_left hiOld] at hx
          obtain ⟨r, e, hr, hlast⟩ := lastInCS a aInCS
          have rLen : r < n := (List.getElem?_eq_some_iff.mp hr).1
          have ir : i ≤ r := by
            by_contra hgt
            exact hlast i x (by omega) hx ix
          have poRN : HB (launch w) (s.history ++ [.issued a (relSet a)]) p r n := by
            refine .single ⟨.issued a e, .issued a (relSet a), ?_, ?_, rLen,
              Or.inl ⟨a, rfl, rfl⟩⟩
            · rw [List.getElem?_append_left rLen]; exact hr
            · simp [n]
          rcases Nat.eq_or_lt_of_le ir with rfl | iltr
          · exact poRN
          · exact (hb_append (allOrdered p i r x (.issued a e) iltr hx hr ix ⟨a, e, rfl⟩)).trans poRN
      · intro b hb; exact False.elim (noInCS b hb)
      · -- lastReleased after `[relSet a]`
        intro _
        right
        refine ⟨a, s.history.length, ?_, ?_⟩
        · change final.history[s.history.length]? = some (.issued a (relSet a))
          rw [histEq]; simp
        · intro k x rk hx
          change final.history[k]? = some x at hx
          have := (List.getElem?_eq_some_iff.mp hx).1
          rw [histEq] at this; simp at this; omega
  | deliver outstanding _ _ _ _ _ _ => simp [pending] at outstanding

private theorem runInv {w : CellWrites} {start stop : Config PC} {sched}
    (steps : Run (launch w) start sched stop) (inv : CasInv w start) : CasInv w stop := by
  induction steps with
  | nil => exact inv
  | cons mv _ ih => exact ih (stepInv inv mv)

private theorem initialInv (w : CellWrites) : CasInv w ((launch w).initial zeroLock) := by
  have noCS : ∀ a, ¬ InCS ((launch w).initial zeroLock) a := by
    intro a h
    by_cases ha : a = first ∨ a = second <;>
      simp [InCS, Launch.initial, launch, ha] at h
  refine ⟨rfl, fun a ha => ?_, fun a h t k atA => ?_, by simp [Launch.initial],
    fun ⟨h, _⟩ => noCS first h, fun h => by rcases h with h | h <;> exact False.elim (noCS _ h),
    fun _ => by simp [Launch.initial, zeroLock],
    by simp [Launch.initial], fun a ha => False.elim (noCS a ha),
    fun _ => Or.inl (by simp [Launch.initial])⟩
  · by_cases h : a = first ∨ a = second
    · exact h
    · simp [Launch.initial, launch, h] at ha
  · cases hx : (launch w).start a <;> simp [Launch.initial, hx] at atA

theorem launchSound (w : CellWrites) : SoundLaunch (launch w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => FetchAddObservation.emptySound a
  pidLength := by
    intro a c started isCta
    by_cases h : a = first ∨ a = second
    · rcases h with rfl | rfl <;> (cases isCta; rfl)
    · simp [launch, h] at started
  groups := by
    intro a pc s h t k emitted
    cases pc <;> simp only [launch, nextOf, Next.emitGroup.injEq, reduceCtorEq] at emitted
    · obtain ⟨rfl, rfl, -⟩ := emitted
      refine ⟨Or.inr ⟨a, lock, 0, 1, .sys, .acquire, .relaxed, rfl, rfl, rfl, rfl⟩, ?_⟩
      intro x hx
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;> simpa [acqWait, acqSet] using FetchAddObservation.own a
    · obtain ⟨rfl, rfl, -⟩ := emitted
      exact ⟨Or.inl rfl, by simpa [writeData] using FetchAddObservation.own a⟩
    · obtain ⟨rfl, rfl, -⟩ := emitted
      exact ⟨Or.inl rfl, by simpa [relSet] using FetchAddObservation.own a⟩
  nestedPath := by
    intro s sched f run x hx y hy a px py
    -- Prove owner = program? directly from the launch's static group ownership.
    have ownOf : ∀ {u : Config PC} {cs}, Run (launch w) ((launch w).initial s) cs u →
        ∀ z ∈ u.history, ∀ b, z.program? = some b → z.owner = b := by
      intro u cs r
      have go : ∀ {s₁ s₂ : Config PC} {cs'}, Run (launch w) s₁ cs' s₂ →
          ((∀ z ∈ s₁.history, ∀ b, z.program? = some b → z.owner = b) ∧
           (∀ d h t k, s₁.pc d = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = d)) →
          ((∀ z ∈ s₂.history, ∀ b, z.program? = some b → z.owner = b) ∧
           (∀ d h t k, s₂.pc d = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = d)) := by
        intro s₁ s₂ cs' r'
        induction r' with
        | nil => exact id
        | cons mv _ ih =>
          intro ⟨ho, hw⟩
          apply ih
          cases mv with
          | @segment d pc seg mem atPC =>
            refine ⟨fun z hz b pb => ?_, fun d' h t k hp e he => ?_⟩
            · rcases List.mem_append.mp hz with old | new
              · exact ho z old b pb
              · rw [List.mem_singleton.mp new] at pb ⊢
                simp only [Occurrence.program?, Option.some.injEq] at pb
                subst pb; rfl
            · by_cases eq : d' = d
              · subst eq
                cases pc <;> simp only [Function.update_self, launch, nextOf, Next.cursor,
                  Option.some.injEq, Cursor.waiting.injEq, reduceCtorEq] at hp
                · obtain ⟨rfl, rfl, -⟩ := hp
                  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
                  rcases he with rfl | rfl <;> rfl
                · obtain ⟨rfl, rfl, -⟩ := hp
                  simp only [List.mem_singleton] at he; subst he; rfl
                · obtain ⟨rfl, rfl, -⟩ := hp
                  simp only [List.mem_singleton] at he; subst he; rfl
              · exact hw d' h t k (by simpa [Function.update, eq] using hp) e he
          | @fire d h t k final values atPC _ events =>
            have hact := hw d h t k atPC
            have fg : ∀ {m₁ m₂ : Machine} {xs vs},
                FireGroup (launch w) d m₁ xs m₂ vs →
                (∀ e ∈ xs, e.actor = d) →
                (∀ z ∈ m₁.history, ∀ b, z.program? = some b → z.owner = b) →
                (∀ z ∈ m₂.history, ∀ b, z.program? = some b → z.owner = b) := by
              intro m₁ m₂ xs vs g
              induction g with
              | nil => intro _ h1; exact h1
              | @cons _ e _ _ _ _ _ _ _ _ _ _ _ ihg =>
                intro ha h1
                apply ihg (fun e' he' => ha e' (List.mem_cons_of_mem _ he'))
                intro z hz b pb
                rcases List.mem_append.mp hz with old | new
                · exact h1 z old b pb
                · rw [List.mem_singleton.mp new] at pb ⊢
                  simp only [Occurrence.program?, Option.some.injEq] at pb
                  subst pb
                  exact ha e (List.mem_cons_self ..)
            refine ⟨fg events hact ho, fun d' h' t' k' hp e he => ?_⟩
            by_cases eq : d' = d
            · subst eq; simp [Function.update] at hp
            · exact hw d' h' t' k' (by simpa [Function.update, eq] using hp) e he
          | @deliver pre post o b old outstanding =>
            refine ⟨fun z hz b' pb => ?_, hw⟩
            rcases List.mem_append.mp hz with old' | new
            · exact ho z old' b' pb
            · rw [List.mem_singleton.mp new] at pb; simp [Occurrence.program?] at pb
      exact (go r ⟨by simp [Launch.initial], fun d h t k hp => by
        cases h0 : (launch w).start d <;> simp [Launch.initial, h0] at hp⟩).1
    rw [ownOf run x hx a px, ownOf run y hy a py]
    exact Or.inl (FetchAddObservation.own a)
  uniqueThreadPath := by
    intro s sched f run x hx y hy c g t ox oy a b px py
    have ownOf : ∀ {u : Config PC} {cs}, Run (launch w) ((launch w).initial s) cs u →
        ∀ z ∈ u.history, ∀ d, z.program? = some d → z.owner = d := by
      intro u cs r
      have go : ∀ {s₁ s₂ : Config PC} {cs'}, Run (launch w) s₁ cs' s₂ →
          ((∀ z ∈ s₁.history, ∀ d, z.program? = some d → z.owner = d) ∧
           (∀ d h t k, s₁.pc d = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = d)) →
          ((∀ z ∈ s₂.history, ∀ d, z.program? = some d → z.owner = d) ∧
           (∀ d h t k, s₂.pc d = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = d)) := by
        intro s₁ s₂ cs' r'
        induction r' with
        | nil => exact id
        | cons mv _ ih =>
          intro ⟨ho, hw⟩
          apply ih
          cases mv with
          | @segment d pc seg mem atPC =>
            refine ⟨fun z hz d' pd => ?_, fun d' h t k hp e he => ?_⟩
            · rcases List.mem_append.mp hz with old | new
              · exact ho z old d' pd
              · rw [List.mem_singleton.mp new] at pd ⊢
                simp only [Occurrence.program?, Option.some.injEq] at pd
                subst pd; rfl
            · by_cases eq : d' = d
              · subst eq
                cases pc <;> simp only [Function.update_self, launch, nextOf, Next.cursor,
                  Option.some.injEq, Cursor.waiting.injEq, reduceCtorEq] at hp
                · obtain ⟨rfl, rfl, -⟩ := hp
                  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
                  rcases he with rfl | rfl <;> rfl
                · obtain ⟨rfl, rfl, -⟩ := hp
                  simp only [List.mem_singleton] at he; subst he; rfl
                · obtain ⟨rfl, rfl, -⟩ := hp
                  simp only [List.mem_singleton] at he; subst he; rfl
              · exact hw d' h t k (by simpa [Function.update, eq] using hp) e he
          | @fire d h t k final values atPC _ events =>
            have hact := hw d h t k atPC
            have fg : ∀ {m₁ m₂ : Machine} {xs vs},
                FireGroup (launch w) d m₁ xs m₂ vs →
                (∀ e ∈ xs, e.actor = d) →
                (∀ z ∈ m₁.history, ∀ d', z.program? = some d' → z.owner = d') →
                (∀ z ∈ m₂.history, ∀ d', z.program? = some d' → z.owner = d') := by
              intro m₁ m₂ xs vs g
              induction g with
              | nil => intro _ h1; exact h1
              | @cons _ e _ _ _ _ _ _ _ _ _ _ _ ihg =>
                intro ha h1
                apply ihg (fun e' he' => ha e' (List.mem_cons_of_mem _ he'))
                intro z hz d' pd
                rcases List.mem_append.mp hz with old | new
                · exact h1 z old d' pd
                · rw [List.mem_singleton.mp new] at pd ⊢
                  simp only [Occurrence.program?, Option.some.injEq] at pd
                  subst pd
                  exact ha e (List.mem_cons_self ..)
            refine ⟨fg events hact ho, fun d' h' t' k' hp e he => ?_⟩
            by_cases eq : d' = d
            · subst eq; simp [Function.update] at hp
            · exact hw d' h' t' k' (by simpa [Function.update, eq] using hp) e he
          | @deliver pre post o b' old outstanding =>
            refine ⟨fun z hz d' pd => ?_, hw⟩
            rcases List.mem_append.mp hz with old' | new
            · exact ho z old' d' pd
            · rw [List.mem_singleton.mp new] at pd; simp [Occurrence.program?] at pd
      exact (go r ⟨by simp [Launch.initial], fun d h t k hp => by
        cases h0 : (launch w).start d <;> simp [Launch.initial, h0] at hp⟩).1
    exact (ownOf run x hx a px).symm.trans (ox.trans (oy.symm.trans (ownOf run y hy b py)))
  rosters := Launch.BarrierFree.rosters fun x ⟨_, pc, _, _, _, _, nx, hx⟩ => by
    cases pc <;> simp only [launch, nextOf, Next.emitGroup.injEq, reduceCtorEq] at nx
    · obtain ⟨rfl, rfl, -⟩ := nx
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl <;>
        refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩ <;>
        (simp only [acqWait, acqSet, Event.bump?, Option.some.injEq, reduceCtorEq] at *; try subst_vars; try simp [Counter.IsBarrier])
    · obtain ⟨rfl, rfl, -⟩ := nx
      simp only [List.mem_singleton] at hx; subst hx
      refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩ <;>
        simp [writeData, Event.bump?] at *
    · obtain ⟨rfl, rfl, -⟩ := nx
      simp only [List.mem_singleton] at hx; subst hx
      refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩ <;>
        (simp only [relSet, Event.bump?, Option.some.injEq, reduceCtorEq] at *; try subst_vars; try simp [Counter.IsBarrier])

theorem launchDetRaceFree (w : CellWrites) : DetRaceFree (launch w) zeroLock := by
  have ordered : ∀ sched final, Run (launch w) ((launch w).initial zeroLock) sched final →
      ∀ i j x y p k k' m m', i < j → final.history[i]? = some x → final.history[j]? = some y →
        x.access p k m → y.access p k' m' → HB (launch w) final.history p i j := by
    intro sched final run i j x y p k k' m m' lt hx hy ax ay
    have inv := runInv run (initialInv w)
    have ix : IsIssued x := by
      rcases inv.history x (List.mem_of_getElem? hx) with ⟨a, rfl⟩ | ⟨a, _, h⟩
      · cases k <;> cases m <;> simp [FetchAddObservation.segOcc, Occurrence.access] at ax
      · rcases h with rfl | rfl | rfl | rfl <;> exact ⟨a, _, rfl⟩
    have iy : IsIssued y := by
      rcases inv.history y (List.mem_of_getElem? hy) with ⟨b, rfl⟩ | ⟨b, _, h⟩
      · cases k' <;> cases m' <;> simp [FetchAddObservation.segOcc, Occurrence.access] at ay
      · rcases h with rfl | rfl | rfl | rfl <;> exact ⟨b, _, rfl⟩
    exact inv.allOrdered p i j x y lt hx hy ix iy
  constructor
  · intro sched final run
    rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, _, _, nhb⟩
    exact nhb (ordered sched final run i j x y p k k' m m' lt hx hy ax ay)
  · intro sched final run
    rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, _, _, nhb, _⟩
    exact nhb (ordered sched final run i j x y p k k' m m' lt hx hy ax ay)

theorem launchSafe (w : CellWrites) : Safe (launch w) zeroLock := by
  refine ⟨launchSound w, (launchDetRaceFree w).1, ?_⟩
  intro sched f run
  have inv := runInv run (initialInv w)
  have free (p) : ¬ InFlight f.trace p := by
    apply FetchAddObservation.notInFlight
    intro x hx t
    obtain ⟨o, ho, eq⟩ := List.mem_filterMap.mp hx
    rcases inv.history o ho with ⟨a, rfl⟩ | ⟨a, _, rfl | rfl | rfl | rfl⟩ <;>
      simp [FetchAddObservation.segOcc, Occurrence.event?, acqWait, acqSet, writeData, relSet] at eq
    all_goals subst x; simp
  rintro (⟨a, cursor, atPC, stuck, notBlocked⟩ | ⟨o, mem, _⟩)
  · cases cursor with
    | ready pc =>
      exact stuck ⟨_, .segment atPC rfl rfl (by simp [launch, FetchAddObservation.emptySegment]) rfl⟩
    | waiting h t k =>
      rcases inv.waiting _ _ _ _ atPC with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · -- `acqWait a; acqSet a`: either enabled (`lock = 0`) or `BlockedGroup` (`lock = 1`)
        by_cases held : InCS f first ∨ InCS f second
        · apply notBlocked
          refine ⟨?_, [], acqWait a, [acqSet a], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
          · intro x hx
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
            rcases hx with rfl | rfl <;> simpa [acqWait, acqSet] using FetchAddObservation.own a
          · intro kd p m acc
            simp only [acqWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
            obtain ⟨-, rfl, -⟩ := acc
            exact ⟨trivial, Or.inr rfl⟩
          · intro _ p _ _; exact free p
          · right
            refine ⟨.word lock, .eq, 0, .atomic .sys .acquire, 1, rfl, rfl, ?_, by simp [Cmp.holds]⟩
            simpa [Machine.count?] using inv.lockHeld held
        · apply stuck
          have read0 := inv.lockFree held
          have freeAfter (p) : ¬ InFlight (Machine.trace
              ⟨f.mem, f.history ++ [.issued a (acqWait a)], f.pending⟩) p := by
            apply FetchAddObservation.notInFlight
            intro x hx tr
            obtain ⟨o, ho, eq⟩ := List.mem_filterMap.mp hx
            rcases List.mem_append.mp ho with old | new
            · rcases inv.history o old with ⟨c, rfl⟩ | ⟨c, _, rfl | rfl | rfl | rfl⟩ <;>
                simp [FetchAddObservation.segOcc, Occurrence.event?, acqWait, acqSet, writeData, relSet] at eq
              all_goals subst x; simp
            · rw [List.mem_singleton.mp new] at eq
              simp [Occurrence.event?, acqWait] at eq
              subst x; simp
          refine ⟨_, .fire atPC ?_ (.cons ?_ (fun _ p _ _ => free p) ?_
            (.wait a (.word lock) .eq 0 (.atomic .sys .acquire) 0 read0 rfl)
            (.cons ?_ (fun _ p _ _ => freeAfter p) ?_ (.bump _ _ 0 (by intro bad; cases bad)) (.nil _)))⟩
          · intro x hx
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
            rcases hx with rfl | rfl <;> simpa [acqWait, acqSet] using FetchAddObservation.own a
          · intro kd p m acc
            simp only [acqWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
            obtain ⟨-, rfl, -⟩ := acc
            exact ⟨trivial, Or.inr rfl⟩
          · simp [PendingFence, inv.pending]
          · intro kd p m acc
            simp only [acqSet, Event.accesses, Bump.accesses, SignalOp.kind,
              List.mem_singleton, Prod.mk.injEq] at acc
            obtain ⟨-, rfl, -⟩ := acc
            exact ⟨trivial, Or.inr rfl⟩
          · simp [PendingFence, inv.pending]
      · apply stuck
        refine ⟨_, .fire atPC (by simpa [writeData] using FetchAddObservation.own a)
          (.cons ?_ (fun _ p _ _ => free p) ?_ (.store _ _ _ _) (.nil _))⟩
        · intro kd p m acc
          simp only [writeData, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
          obtain ⟨-, rfl, -⟩ := acc
          exact ⟨trivial, Or.inr rfl⟩
        · simp [PendingFence, inv.pending]
      · apply stuck
        refine ⟨_, .fire atPC (by simpa [relSet] using FetchAddObservation.own a)
          (.cons ?_ (fun _ p _ _ => free p) ?_ (.bump _ _ 0 (by intro bad; cases bad)) (.nil _))⟩
        · intro kd p m acc
          simp only [relSet, Event.accesses, Bump.accesses, SignalOp.kind,
            List.mem_singleton, Prod.mk.injEq] at acc
          obtain ⟨-, rfl, -⟩ := acc
          exact ⟨trivial, Or.inr rfl⟩
        · simp [PendingFence, inv.pending]
  · simp [inv.pending] at mem

theorem launchIgnoresAllReturns (w : CellWrites) : IgnoresAllReturns (launch w) := by
  intro a pc σ h t k nx vs₁ vs₂ _ _
  cases pc <;> simp only [launch, nextOf, Next.emitGroup.injEq, reduceCtorEq] at nx
  all_goals
    obtain ⟨-, -, rfl⟩ := nx
    rfl

theorem launchCommutingUpdateAddOnly (w : CellWrites) : CommutingUpdateAddOnly (launch w) := by
  intro a₁ pc₁ σ₁ h₁ t₁ k₁ nx₁ _ _ _ _ _ _ _ x hx _ _ p f _ hf _ _
  cases pc₁ <;> simp only [launch, nextOf, Next.emitGroup.injEq, reduceCtorEq] at nx₁
  · obtain ⟨rfl, rfl, -⟩ := nx₁
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl <;> simp [acqWait, acqSet, updateAddRmwFn?] at hf
  · obtain ⟨rfl, rfl, -⟩ := nx₁
    simp only [List.mem_singleton] at hx; subst hx
    simp [writeData, updateAddRmwFn?] at hf
  · obtain ⟨rfl, rfl, -⟩ := nx₁
    simp only [List.mem_singleton] at hx; subst hx
    simp [relSet, updateAddRmwFn?] at hf

/-- Explicit exclusion of `CasMutex` from the full `CommutingAtomicWrites`
premise: `acqSet` writes `set 1` and `relSet` writes `set 0` on `lock`, which
do not commute. -/
theorem not_commutingAtomicWrites (w : CellWrites) : ¬ CommutingAtomicWrites (launch w) := by
  intro comm
  have h := comm first .start zeroLock (acqWait first) [acqSet first] (fun _ => .locked) rfl
    first .unlock zeroLock (relSet first) [] (fun _ => .done) rfl
    (acqSet first) (List.mem_cons_of_mem _ (List.mem_cons_self ..))
    (relSet first) (List.mem_cons_self ..)
    lock (fun _ => .of .nat 1) (fun _ => .of .nat 0)
    (by simp [acqSet, atomicWriteFn?])
    (by simp [relSet, atomicWriteFn?])
    (.of .nat 0)
  have hnat := congrArg (fun c : MemCell => c.readAs .nat) h
  simp at hnat

theorem launchNotSingletonGroups (w : CellWrites) : ¬ SingletonGroups (launch w) := by
  intro sg
  have h := sg first .start zeroLock (acqWait first) [acqSet first] (fun _ => .locked) rfl
  cases h

def opened (s : Config PC) (a : Agent) (pc : PC) : Config PC :=
  { s with history := s.history ++ [FetchAddObservation.segOcc a],
           pc := Function.update s.pc a ((nextOf a pc).cursor) }

def acquired (w : CellWrites) (s : Config PC) (a : Agent) : Config PC :=
  { s with mem := w.put s.mem lock (.of .nat 1),
           history := (s.history ++ [.issued a (acqWait a)]) ++ [.issued a (acqSet a)],
           pc := Function.update s.pc a (some (.ready .locked)) }

def wrote (w : CellWrites) (s : Config PC) (a : Agent) : Config PC :=
  { s with mem := w.put s.mem data (.of .nat (valOf a)),
           history := s.history ++ [.issued a (writeData a)],
           pc := Function.update s.pc a (some (.ready .unlock)) }

def released (w : CellWrites) (s : Config PC) (a : Agent) : Config PC :=
  { s with mem := w.put s.mem lock (.of .nat 0),
           history := s.history ++ [.issued a (relSet a)],
           pc := Function.update s.pc a (some (.ready .done)) }

def closed (s : Config PC) (a : Agent) : Config PC :=
  { s with history := s.history ++ [FetchAddObservation.segOcc a],
           pc := Function.update s.pc a none }

abbrev afterTurn (w : CellWrites) (s : Config PC) (a : Agent) : Config PC :=
  closed (released w (opened (wrote w (opened (acquired w (opened s a .start) a) a .locked) a) a .unlock) a) a

def turn (a : Agent) : Schedule :=
  [.agent a, .agent a, .agent a, .agent a, .agent a, .agent a, .agent a]

private theorem turnRun (w : CellWrites) (s : Config PC) (a : Agent)
    (ready : s.pc a = some (.ready .start)) (clear : s.pending = [])
    (zero : (s.mem.cell lock).readAs .nat = some 0)
    (noInit : ∀ x ∈ s.history, ∀ e, x.event? = some e → ∀ tr, e.2 ≠ .initiate tr) :
    Run (launch w) s (turn a) (afterTurn w s a) := by
  have freeOf : ∀ {h : History} {p : Addr},
      (∀ x ∈ h, ∀ e, x.event? = some e → ∀ tr, e.2 ≠ .initiate tr) →
      ¬ InFlight (h.filterMap Occurrence.event?) p := by
    intro h p hno
    apply FetchAddObservation.notInFlight
    intro x hx tr
    obtain ⟨o, ho, eq⟩ := List.mem_filterMap.mp hx
    exact hno o ho x eq tr
  have h1 : ∀ x ∈ (opened s a .start).history, ∀ e, x.event? = some e → ∀ tr, e.2 ≠ .initiate tr := by
    intro x hx e he tr
    rcases List.mem_append.mp hx with old | new
    · exact noInit x old e he tr
    · rw [List.mem_singleton.mp new] at he
      simp [FetchAddObservation.segOcc, Occurrence.event?] at he
  have h2 : ∀ x ∈ (opened s a .start).history ++ [.issued a (acqWait a)],
      ∀ e, x.event? = some e → ∀ tr, e.2 ≠ .initiate tr := by
    intro x hx e he tr
    rcases List.mem_append.mp hx with old | new
    · exact h1 x old e he tr
    · rw [List.mem_singleton.mp new] at he
      simp [Occurrence.event?, acqWait] at he; subst he; simp
  have h3 : ∀ x ∈ (opened (acquired w (opened s a .start) a) a .locked).history,
      ∀ e, x.event? = some e → ∀ tr, e.2 ≠ .initiate tr := by
    intro x hx e he tr
    rcases List.mem_append.mp hx with old | new
    · rcases List.mem_append.mp old with old' | mid2
      · exact h2 x old' e he tr
      · rw [List.mem_singleton.mp mid2] at he
        simp [Occurrence.event?, acqSet] at he; subst he; simp
    · rw [List.mem_singleton.mp new] at he
      simp [FetchAddObservation.segOcc, Occurrence.event?] at he
  have h4 : ∀ x ∈ (opened (wrote w (opened (acquired w (opened s a .start) a) a .locked) a) a .unlock).history,
      ∀ e, x.event? = some e → ∀ tr, e.2 ≠ .initiate tr := by
    intro x hx e he tr
    rcases List.mem_append.mp hx with old | new
    · rcases List.mem_append.mp old with old' | mid
      · exact h3 x old' e he tr
      · rw [List.mem_singleton.mp mid] at he
        simp [Occurrence.event?, writeData] at he; subst he; simp
    · rw [List.mem_singleton.mp new] at he
      simp [FetchAddObservation.segOcc, Occurrence.event?] at he
  refine .cons (t := opened s a .start)
    (.segment ready rfl rfl (by simp [launch, FetchAddObservation.emptySegment]) rfl) ?_
  refine .cons (t := acquired w (opened s a .start) a)
    (.fire (s := opened s a .start) (a := a) (h := acqWait a) (t := [acqSet a])
      (k := fun _ => .locked) (values := [some (.of .nat 0), none])
      (by simp [opened, nextOf, Next.cursor]) ?_ ?_) ?_
  · intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl <;> simpa [acqWait, acqSet] using FetchAddObservation.own a
  · refine .cons ?_ (fun _ p _ _ => freeOf h1) (by simp [PendingFence, opened, clear])
      (.wait a (.word lock) .eq 0 (.atomic .sys .acquire) 0 (by simpa [Machine.count?, opened] using zero) rfl)
      (.cons ?_ (fun _ p _ _ => freeOf h2) (by simp [PendingFence, opened, clear])
        (.bump _ _ 0 (by intro bad; cases bad)) (.nil _))
    · intro kd p m acc
      simp only [acqWait, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨-, rfl, -⟩ := acc; exact ⟨trivial, Or.inr rfl⟩
    · intro kd p m acc
      simp only [acqSet, Event.accesses, Bump.accesses, SignalOp.kind,
        List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨-, rfl, -⟩ := acc; exact ⟨trivial, Or.inr rfl⟩
  refine .cons (t := opened (acquired w (opened s a .start) a) a .locked)
    (.segment (pc := PC.locked) (by simp [acquired]) rfl rfl
      (by simp [launch, FetchAddObservation.emptySegment]) rfl) ?_
  refine .cons (t := wrote w (opened (acquired w (opened s a .start) a) a .locked) a)
    (.fire (s := opened (acquired w (opened s a .start) a) a .locked) (a := a)
      (h := writeData a) (t := []) (k := fun _ => .unlock) (values := [none])
      (by simp [opened, nextOf, Next.cursor])
      (by simpa [writeData] using FetchAddObservation.own a) ?_) ?_
  · refine .cons ?_ (fun _ p _ _ => freeOf h3)
      (by simp [PendingFence, opened, acquired, clear]) (.store _ _ _ _) (.nil _)
    intro kd p m acc
    simp only [writeData, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
    obtain ⟨-, rfl, -⟩ := acc; exact ⟨trivial, Or.inr rfl⟩
  refine .cons (t := opened (wrote w (opened (acquired w (opened s a .start) a) a .locked) a) a .unlock)
    (.segment (pc := PC.unlock) (by simp [wrote]) rfl rfl
      (by simp [launch, FetchAddObservation.emptySegment]) rfl) ?_
  refine .cons (t := released w (opened (wrote w (opened (acquired w (opened s a .start) a) a .locked) a) a .unlock) a)
    (.fire (s := opened (wrote w (opened (acquired w (opened s a .start) a) a .locked) a) a .unlock)
      (a := a) (h := relSet a) (t := []) (k := fun _ => .done) (values := [none])
      (by simp [opened, nextOf, Next.cursor])
      (by simpa [relSet] using FetchAddObservation.own a) ?_) ?_
  · refine .cons ?_ (fun _ p _ _ => freeOf h4)
      (by simp [PendingFence, opened, wrote, acquired, clear])
      (.bump _ _ 0 (by intro bad; cases bad)) (.nil _)
    intro kd p m acc
    simp only [relSet, Event.accesses, Bump.accesses, SignalOp.kind,
      List.mem_singleton, Prod.mk.injEq] at acc
    obtain ⟨-, rfl, -⟩ := acc; exact ⟨trivial, Or.inr rfl⟩
  · exact .cons (.segment (pc := PC.done) (by simp [released]) rfl rfl
      (by simp [launch, FetchAddObservation.emptySegment]) rfl) (.nil _)

abbrev endFS (w : CellWrites) : Config PC :=
  afterTurn w (afterTurn w ((launch w).initial zeroLock) first) second

abbrev endSF (w : CellWrites) : Config PC :=
  afterTurn w (afterTurn w ((launch w).initial zeroLock) second) first

private theorem noInitAfterTurn (w : CellWrites) (a : Agent) :
    ∀ x ∈ (afterTurn w ((launch w).initial zeroLock) a).history,
      ∀ e, x.event? = some e → ∀ tr, e.2 ≠ .initiate tr := by
  intro x hx e he tr
  simp only [closed, released, opened, wrote, acquired, Launch.initial,
    List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with ((((((((h0 | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl)
  · cases h0
  all_goals simp [FetchAddObservation.segOcc, Occurrence.event?, acqWait, acqSet, writeData, relSet] at he
  all_goals subst he; simp

theorem runFS (w : CellWrites) :
    Run (launch w) ((launch w).initial zeroLock) (turn first ++ turn second) (endFS w) := by
  refine FetchAddObservation.appendRuns
    (turnRun w _ first (by simp [Launch.initial, launch]) rfl
      (by simp [Launch.initial, zeroLock]) (by simp [Launch.initial]))
    (turnRun w _ second (by
      simp [closed, released, opened, wrote, acquired, Launch.initial, launch,
        Function.update, first_ne_second.symm]) rfl
      (by simp [closed, released, opened, wrote, acquired, w.read_same])
      (noInitAfterTurn w first))

theorem runSF (w : CellWrites) :
    Run (launch w) ((launch w).initial zeroLock) (turn second ++ turn first) (endSF w) := by
  refine FetchAddObservation.appendRuns
    (turnRun w _ second (by simp [Launch.initial, launch]) rfl
      (by simp [Launch.initial, zeroLock]) (by simp [Launch.initial]))
    (turnRun w _ first (by
      simp [closed, released, opened, wrote, acquired, Launch.initial, launch,
        Function.update, first_ne_second]) rfl
      (by simp [closed, released, opened, wrote, acquired, w.read_same])
      (noInitAfterTurn w second))

private theorem completeOf (w : CellWrites) (a b : Agent)
    (pair : (a = first ∧ b = second) ∨ (a = second ∧ b = first)) :
    Complete (afterTurn w (afterTurn w ((launch w).initial zeroLock) a) b) := by
  have ne : a ≠ b := by rcases pair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩; exact first_ne_second; exact first_ne_second.symm
  refine ⟨fun c => ?_, by simp [closed, released, opened, wrote, acquired, Launch.initial]⟩
  by_cases cb : c = b
  · subst cb; simp [closed, Function.update]
  by_cases ca : c = a
  · subst ca; simp [closed, released, opened, wrote, acquired, Function.update, ne]
  rcases pair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    simp [closed, released, opened, wrote, acquired, Launch.initial, launch, Function.update, ca, cb]

theorem completeFS (w : CellWrites) : Complete (endFS w) :=
  completeOf w first second (Or.inl ⟨rfl, rfl⟩)

theorem completeSF (w : CellWrites) : Complete (endSF w) :=
  completeOf w second first (Or.inr ⟨rfl, rfl⟩)

theorem dataFS (w : CellWrites) : (endFS w).mem.cell data = .of .nat 2 := by
  simp only [closed, released, opened, wrote, acquired]
  rw [w.read_other _ _ _ _ lock_ne_data.symm, w.read_same]
  simp [valOf, first_ne_second.symm]

theorem dataSF (w : CellWrites) : (endSF w).mem.cell data = .of .nat 1 := by
  simp only [closed, released, opened, wrote, acquired]
  rw [w.read_other _ _ _ _ lock_ne_data.symm, w.read_same]
  simp [valOf]

/-- Non-vacuous refutation of the narrow update/add-only candidate
`BlindUpdateAddOnlyDet`, together with explicit proof that `CasMutex` falls
outside the full `CommutingAtomicWrites` premise (`¬ CommutingAtomicWrites`)
and `¬ SingletonGroups`. -/
theorem casMutex_refutes (w : CellWrites) :
    Safe (launch w) zeroLock ∧ DetRaceFree (launch w) zeroLock ∧
    IgnoresRMW (launch w) ∧ IgnoresAllReturns (launch w) ∧
    CommutingUpdateAddOnly (launch w) ∧
    ¬ CommutingAtomicWrites (launch w) ∧ ¬ SingletonGroups (launch w) ∧
    Completes (launch w) zeroLock ∧
    ∃ f g, Run (launch w) ((launch w).initial zeroLock) (turn first ++ turn second) f ∧
      Run (launch w) ((launch w).initial zeroLock) (turn second ++ turn first) g ∧
      Complete f ∧ Complete g ∧
      f.mem.cell data = .of .nat 2 ∧ g.mem.cell data = .of .nat 1 ∧
      f.mem.cell ≠ g.mem.cell ∧ f.mem ≠ g.mem := by
  have neCell : (endFS w).mem.cell ≠ (endSF w).mem.cell := by
    intro eq
    have h := congrFun eq data
    rw [dataFS, dataSF] at h
    have hnat := congrArg (fun c : MemCell => c.readAs .nat) h
    simp at hnat
  refine ⟨launchSafe w, launchDetRaceFree w,
    ignoresRMW_of_ignoresAllReturns (launchIgnoresAllReturns w),
    launchIgnoresAllReturns w, launchCommutingUpdateAddOnly w,
    not_commutingAtomicWrites w, launchNotSingletonGroups w,
    ⟨_, _, runFS w, completeFS w, (launchDetRaceFree w).1 _ _ (runFS w)⟩,
    endFS w, endSF w, runFS w, runSF w, completeFS w, completeSF w,
    dataFS w, dataSF w, neCell, fun eq => neCell (congrArg DistState.cell eq)⟩

end CasMutex

/-- Candidate 2 (`BlindUpdateAddOnlyDet`, update/add-only commutation) is
non-vacuous and false. -/
theorem not_blindUpdateAddOnlyDet : ¬ BlindUpdateAddOnlyDet := by
  intro det
  obtain ⟨safe, drf, _, ig, comm, _, _, _, f, g, rf, rg, cf, cg, _, _, _, ne⟩ :=
    CasMutex.casMutex_refutes FetchAddObservation.putCellWrites
  exact ne (det _ _ safe drf ig comm rf cf rg cg)

/-! ## 5. Positive non-vacuity witness for `CommutingUnobservedRMWDet`: `BlindDiscardedAdds`

Two CTAs each execute a single blind commuting word-add (`.add 1` and `.add 2`,
`.atomic .sys .relaxed`, `.discardAddResult`, constant continuation). This
launch exercises genuine commuting atomic RMWs, satisfies ALL premises of
`CommutingUnobservedRMWDet` (`SoundLaunch`, `Safe`, `DetRaceFree`,
`IgnoresAllReturns`, `CommutingAtomicWrites`, `SingletonGroups`), completes,
and satisfies `EqualFinalMemory` across every complete run (`counter = 3`). -/

namespace BlindDiscardedAdds

def first : Agent := FetchAddObservation.first
def second : Agent := FetchAddObservation.second
def counter : Addr := FetchAddObservation.counter
def mode : Mode := .atomic .sys .relaxed

theorem first_ne_second : first ≠ second := by
  simp [first, second, FetchAddObservation.first, FetchAddObservation.second]

def amountOf (a : Agent) : Nat := if a = first then 1 else 2

def addEvent (a : Agent) : Emission :=
  ⟨a, .bump ⟨.word counter, .add, amountOf a, mode⟩, .discardAddResult⟩

def launch : Launch Bool where
  program a := ⟨fun _ => FetchAddObservation.emptySegment a, fun finished _ =>
    if finished then .finish else .emitGroup (addEvent a) [] (fun _ => true)⟩
  start a := if a = first ∨ a = second then some false else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := FetchAddObservation.putCellWrites

def zeroCounter : DistState := FetchAddObservation.zeroState

def Live (a : Agent) : Prop := a = first ∨ a = second

def Done (s : Config Bool) (a : Agent) : Prop :=
  s.pc a = some (.ready true) ∨ s.pc a = none

noncomputable def contrib (s : Config Bool) (a : Agent) : Nat :=
  open Classical in if Done s a then amountOf a else 0

def Shape (x : Occurrence) : Prop :=
  (∃ a, x = FetchAddObservation.segOcc a) ∨
    ∃ a, Live a ∧ x = .issued a (addEvent a)

structure Inv (s : Config Bool) : Prop where
  pending : s.pending = []
  live : ∀ a, s.pc a ≠ none → Live a
  waiting : ∀ a h t k, s.pc a = some (.waiting h t k) →
    h = addEvent a ∧ t = [] ∧ k = fun _ => true
  history : ∀ x ∈ s.history, Shape x
  memEq : s.mem = zeroCounter.putCell counter (.of .nat (contrib s first + contrib s second))

private theorem putCell_idem (s : DistState) (p : Addr) (u v : MemCell) :
    (s.putCell p u).putCell p v = s.putCell p v := by
  cases s
  simp [DistState.putCell, Function.update_idem]

private theorem oneGroup {a : Agent} {s f : Machine} {values}
    (group : FireGroup launch a s [addEvent a] f values) :
    ∃ old, (s.mem.cell counter).readAs .nat = some old ∧
      f.mem = s.mem.putCell counter (.of .nat (old + amountOf a)) ∧
      f.pending = s.pending ∧
      f.history = s.history ++ [.issued a (addEvent a)] := by
  cases group with
  | cons _ _ _ fire rest =>
    cases rest
    cases fire with
    | discardAdd _ _ _ _ old read =>
      exact ⟨old, read, rfl, rfl, rfl⟩

private theorem stepInv {s f : Config Bool} {c}
    (inv : Inv s) (move : step launch s c f) : Inv f := by
  obtain ⟨pending, live, waiting, history, memEq⟩ := inv
  cases move with
  | @segment a pc seg mem atPC code _ _ ok =>
    subst seg
    rw [show (launch.program a).segment pc = FetchAddObservation.emptySegment a from rfl] at ok
    change some s.mem = some mem at ok
    cases Option.some.inj ok
    have donePres : ∀ (h' : History) (b : Agent), Done { s with
        history := h'
        pc := Function.update s.pc a (((launch.program a).next pc s.mem).cursor) } b ↔ Done s b := by
      intro h' b
      by_cases eq : b = a
      · subst eq; cases pc <;> simp [Done, launch, Next.cursor, Function.update, atPC]
      · simp [Done, Function.update, eq]
    have cPres : ∀ (h' : History) (b : Agent), contrib { s with
        history := h'
        pc := Function.update s.pc a (((launch.program a).next pc s.mem).cursor) } b = contrib s b := by
      intro h' b
      unfold contrib
      open Classical in
      exact if_congr (donePres h' b) rfl rfl
    refine ⟨pending, fun b hb => ?_, fun b h t k atB => ?_, fun x memX => ?_, ?_⟩
    · by_cases eq : b = a
      · subst eq; exact live _ (by simp [atPC])
      · exact live b (by simpa [Function.update, eq] using hb)
    · by_cases eq : b = a
      · subst eq
        cases pc <;> simp [Function.update, launch, Next.cursor] at atB
        exact ⟨atB.1.symm, atB.2.1, atB.2.2.symm⟩
      · exact waiting b h t k (by simpa [Function.update, eq] using atB)
    · rcases List.mem_append.mp memX with old | new
      · exact history _ old
      · exact Or.inl ⟨a, List.mem_singleton.mp new⟩
    · change s.mem = _
      rw [cPres _ first, cPres _ second]
      exact memEq
  | @fire a h t k final values atPC _ events =>
    obtain ⟨rfl, rfl, rfl⟩ := waiting _ _ _ _ atPC
    have alive := live a (by simp [atPC])
    obtain ⟨old, read, memF, pendF, histF⟩ := oneGroup events
    have oldEq : old = contrib s first + contrib s second := by
      rw [memEq] at read
      simp only [DistState.cell_putCell] at read
      have hread : (MemCell.of .nat (contrib s first + contrib s second)).readAs .nat =
          some (contrib s first + contrib s second) := by simp
      rw [hread] at read
      exact (Option.some.inj read).symm
    have notDoneA : ¬ Done s a := by
      rintro (h1 | h1) <;> simp [atPC] at h1
    refine ⟨pendF.trans pending, fun b hb => ?_, fun b h' t' k' atB => ?_, fun x memX => ?_, ?_⟩
    · by_cases eq : b = a
      · subst eq; exact alive
      · exact live b (by simpa [Function.update, eq] using hb)
    · by_cases eq : b = a
      · subst eq; simp [Function.update] at atB
      · exact waiting b h' t' k' (by simpa [Function.update, eq] using atB)
    · change x ∈ final.history at memX
      rw [histF] at memX
      rcases List.mem_append.mp memX with old' | new
      · exact history _ old'
      · rw [List.mem_singleton.mp new]; exact Or.inr ⟨a, alive, rfl⟩
    · change final.mem = _
      rw [memF, memEq, putCell_idem, oldEq]
      rcases alive with rfl | rfl
      · have hcf : contrib { final with pc := Function.update s.pc first (some (.ready true)) } first =
            amountOf first := by
          unfold contrib; simp [Done, Function.update]
        have hcf0 : contrib s first = 0 := by unfold contrib; simp [notDoneA]
        have hcs : contrib { final with pc := Function.update s.pc first (some (.ready true)) } second =
            contrib s second := by
          unfold contrib; simp [Done, Function.update, first_ne_second.symm]
        rw [hcf, hcf0, hcs, Nat.zero_add, Nat.add_comm]
      · have hcs : contrib { final with pc := Function.update s.pc second (some (.ready true)) } second =
            amountOf second := by
          unfold contrib; simp [Done, Function.update]
        have hcs0 : contrib s second = 0 := by unfold contrib; simp [notDoneA]
        have hcf : contrib { final with pc := Function.update s.pc second (some (.ready true)) } first =
            contrib s first := by
          unfold contrib; simp [Done, Function.update, first_ne_second]
        rw [hcs, hcs0, hcf, Nat.add_zero]
  | deliver outstanding _ _ _ _ _ _ => simp [pending] at outstanding

private theorem runInv {start stop : Config Bool} {sched}
    (steps : Run launch start sched stop) (inv : Inv start) : Inv stop := by
  induction steps with
  | nil => exact inv
  | cons mv _ ih => exact ih (stepInv inv mv)

private theorem initialInv : Inv (launch.initial zeroCounter) := by
  have notDone : ∀ a, a = first ∨ a = second → ¬ Done (launch.initial zeroCounter) a := by
    intro a ha
    rintro (h1 | h1) <;> simp [Launch.initial, launch, ha] at h1
  have c1 : contrib (launch.initial zeroCounter) first = 0 := by
    unfold contrib; simp [notDone first (Or.inl rfl)]
  have c2 : contrib (launch.initial zeroCounter) second = 0 := by
    unfold contrib; simp [notDone second (Or.inr rfl)]
  refine ⟨rfl, fun a ha => ?_, fun a h t k atA => ?_, by simp [Launch.initial], ?_⟩
  · by_cases h : a = first ∨ a = second
    · exact h
    · simp [Launch.initial, launch, h] at ha
  · cases hx : launch.start a <;> simp [Launch.initial, hx] at atA
  · change zeroCounter = _
    rw [c1, c2]
    simp only [Nat.add_zero, zeroCounter, FetchAddObservation.zeroState]
    exact (putCell_idem _ _ _ _).symm

theorem launchSound : SoundLaunch launch where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := fun a _ => FetchAddObservation.emptySound a
  pidLength := by
    intro a c started isCta
    by_cases h : a = first ∨ a = second
    · rcases h with rfl | rfl <;> (cases isCta; rfl)
    · simp [launch, h] at started
  groups := by
    intro a pc s h t k emitted
    cases pc <;> simp [launch] at emitted
    obtain ⟨rfl, rfl, _⟩ := emitted
    exact ⟨Or.inl rfl, by simpa [addEvent] using FetchAddObservation.own a⟩
  nestedPath := by
    intro s sched f run x hx y hy a px py
    have ownOf : ∀ {u : Config Bool} {cs}, Run launch (launch.initial s) cs u →
        ∀ z ∈ u.history, ∀ b, z.program? = some b → z.owner = b := by
      intro u cs r
      have go : ∀ {s₁ s₂ : Config Bool} {cs'}, Run launch s₁ cs' s₂ →
          ((∀ z ∈ s₁.history, ∀ b, z.program? = some b → z.owner = b) ∧
           (∀ d h t k, s₁.pc d = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = d)) →
          ((∀ z ∈ s₂.history, ∀ b, z.program? = some b → z.owner = b) ∧
           (∀ d h t k, s₂.pc d = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = d)) := by
        intro s₁ s₂ cs' r'
        induction r' with
        | nil => exact id
        | cons mv _ ih =>
          intro ⟨ho, hw⟩
          apply ih
          cases mv with
          | @segment d pc seg mem atPC =>
            refine ⟨fun z hz b pb => ?_, fun d' h t k hp e he => ?_⟩
            · rcases List.mem_append.mp hz with old | new
              · exact ho z old b pb
              · rw [List.mem_singleton.mp new] at pb ⊢
                simp only [Occurrence.program?, Option.some.injEq] at pb
                subst pb; rfl
            · by_cases eq : d' = d
              · subst eq
                cases pc <;> simp only [Function.update_self, launch, Bool.false_eq_true, ↓reduceIte,
                  Next.cursor, Option.some.injEq, Cursor.waiting.injEq, reduceCtorEq] at hp
                obtain ⟨rfl, rfl, -⟩ := hp
                simp only [List.mem_singleton] at he; subst he; rfl
              · exact hw d' h t k (by simpa [Function.update, eq] using hp) e he
          | @fire d h t k final values atPC _ events =>
            have hact := hw d h t k atPC
            have fg : ∀ {m₁ m₂ : Machine} {xs vs},
                FireGroup launch d m₁ xs m₂ vs →
                (∀ e ∈ xs, e.actor = d) →
                (∀ z ∈ m₁.history, ∀ b, z.program? = some b → z.owner = b) →
                (∀ z ∈ m₂.history, ∀ b, z.program? = some b → z.owner = b) := by
              intro m₁ m₂ xs vs g
              induction g with
              | nil => intro _ h1; exact h1
              | @cons _ e _ _ _ _ _ _ _ _ _ _ _ ihg =>
                intro ha h1
                apply ihg (fun e' he' => ha e' (List.mem_cons_of_mem _ he'))
                intro z hz b pb
                rcases List.mem_append.mp hz with old | new
                · exact h1 z old b pb
                · rw [List.mem_singleton.mp new] at pb ⊢
                  simp only [Occurrence.program?, Option.some.injEq] at pb
                  subst pb
                  exact ha e (List.mem_cons_self ..)
            refine ⟨fg events hact ho, fun d' h' t' k' hp e he => ?_⟩
            by_cases eq : d' = d
            · subst eq; simp [Function.update] at hp
            · exact hw d' h' t' k' (by simpa [Function.update, eq] using hp) e he
          | @deliver pre post o b' old outstanding =>
            refine ⟨fun z hz b pb => ?_, hw⟩
            rcases List.mem_append.mp hz with old' | new
            · exact ho z old' b pb
            · rw [List.mem_singleton.mp new] at pb; simp [Occurrence.program?] at pb
      exact (go r ⟨by simp [Launch.initial], fun d h t k hp => by
        cases h0 : launch.start d <;> simp [Launch.initial, h0] at hp⟩).1
    rw [ownOf run x hx a px, ownOf run y hy a py]
    exact Or.inl (FetchAddObservation.own a)
  uniqueThreadPath := by
    intro s sched f run x hx y hy c g t ox oy a b px py
    have ownOf : ∀ {u : Config Bool} {cs}, Run launch (launch.initial s) cs u →
        ∀ z ∈ u.history, ∀ d, z.program? = some d → z.owner = d := by
      intro u cs r
      have go : ∀ {s₁ s₂ : Config Bool} {cs'}, Run launch s₁ cs' s₂ →
          ((∀ z ∈ s₁.history, ∀ d, z.program? = some d → z.owner = d) ∧
           (∀ d h t k, s₁.pc d = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = d)) →
          ((∀ z ∈ s₂.history, ∀ d, z.program? = some d → z.owner = d) ∧
           (∀ d h t k, s₂.pc d = some (.waiting h t k) → ∀ e ∈ h :: t, e.actor = d)) := by
        intro s₁ s₂ cs' r'
        induction r' with
        | nil => exact id
        | cons mv _ ih =>
          intro ⟨ho, hw⟩
          apply ih
          cases mv with
          | @segment d pc seg mem atPC =>
            refine ⟨fun z hz d' pd => ?_, fun d' h t k hp e he => ?_⟩
            · rcases List.mem_append.mp hz with old | new
              · exact ho z old d' pd
              · rw [List.mem_singleton.mp new] at pd ⊢
                simp only [Occurrence.program?, Option.some.injEq] at pd
                subst pd; rfl
            · by_cases eq : d' = d
              · subst eq
                cases pc <;> simp only [Function.update_self, launch, Bool.false_eq_true, ↓reduceIte,
                  Next.cursor, Option.some.injEq, Cursor.waiting.injEq, reduceCtorEq] at hp
                obtain ⟨rfl, rfl, -⟩ := hp
                simp only [List.mem_singleton] at he; subst he; rfl
              · exact hw d' h t k (by simpa [Function.update, eq] using hp) e he
          | @fire d h t k final values atPC _ events =>
            have hact := hw d h t k atPC
            have fg : ∀ {m₁ m₂ : Machine} {xs vs},
                FireGroup launch d m₁ xs m₂ vs →
                (∀ e ∈ xs, e.actor = d) →
                (∀ z ∈ m₁.history, ∀ d', z.program? = some d' → z.owner = d') →
                (∀ z ∈ m₂.history, ∀ d', z.program? = some d' → z.owner = d') := by
              intro m₁ m₂ xs vs g
              induction g with
              | nil => intro _ h1; exact h1
              | @cons _ e _ _ _ _ _ _ _ _ _ _ _ ihg =>
                intro ha h1
                apply ihg (fun e' he' => ha e' (List.mem_cons_of_mem _ he'))
                intro z hz d' pd
                rcases List.mem_append.mp hz with old | new
                · exact h1 z old d' pd
                · rw [List.mem_singleton.mp new] at pd ⊢
                  simp only [Occurrence.program?, Option.some.injEq] at pd
                  subst pd
                  exact ha e (List.mem_cons_self ..)
            refine ⟨fg events hact ho, fun d' h' t' k' hp e he => ?_⟩
            by_cases eq : d' = d
            · subst eq; simp [Function.update] at hp
            · exact hw d' h' t' k' (by simpa [Function.update, eq] using hp) e he
          | @deliver pre post o b' old outstanding =>
            refine ⟨fun z hz d' pd => ?_, hw⟩
            rcases List.mem_append.mp hz with old' | new
            · exact ho z old' d' pd
            · rw [List.mem_singleton.mp new] at pd; simp [Occurrence.program?] at pd
      exact (go r ⟨by simp [Launch.initial], fun d h t k hp => by
        cases h0 : launch.start d <;> simp [Launch.initial, h0] at hp⟩).1
    exact (ownOf run x hx a px).symm.trans (ox.trans (oy.symm.trans (ownOf run y hy b py)))
  rosters := Launch.BarrierFree.rosters fun x ⟨_, pc, _, _, _, _, nx, hx⟩ => by
    cases pc <;> simp only [launch, Bool.false_eq_true, ↓reduceIte,
      Next.emitGroup.injEq, reduceCtorEq] at nx
    obtain ⟨rfl, rfl, -⟩ := nx
    simp only [List.mem_singleton] at hx; subst hx
    refine ⟨fun b hb => ?_, fun _ _ _ _ _ _ => rfl, fun _ _ h => ?_⟩ <;>
      (simp only [addEvent, Event.bump?, Option.some.injEq, reduceCtorEq] at *; try subst_vars; try simp [Counter.IsBarrier])

theorem launchDetRaceFree : DetRaceFree launch zeroCounter := by
  constructor
  · intro sched final run
    have inv := runInv run initialInv
    rintro ⟨i, j, x, y, p, k, k', m, m', _, hx, hy, ax, ay, _, notAtom, _⟩
    rcases inv.history x (List.mem_of_getElem? hx) with ⟨a, rfl⟩ | ⟨a, _, rfl⟩
    · cases k <;> cases m <;> simp [FetchAddObservation.segOcc, Occurrence.access] at ax
    · rcases inv.history y (List.mem_of_getElem? hy) with ⟨b, rfl⟩ | ⟨b, _, rfl⟩
      · cases k' <;> cases m' <;> simp [FetchAddObservation.segOcc, Occurrence.access] at ay
      · simp [addEvent, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind] at ax ay
        obtain ⟨-, -, rfl⟩ := ax
        obtain ⟨-, -, rfl⟩ := ay
        exact notAtom (by simp [Mode.AtomicFor, mode, Scope.covers])
  · intro sched final run
    have inv := runInv run initialInv
    rintro ⟨i, j, x, y, p, k, k', m, m', _, hx, hy, ax, ay, _, _, _, notBoth⟩
    rcases inv.history x (List.mem_of_getElem? hx) with ⟨a, rfl⟩ | ⟨a, _, rfl⟩
    · cases k <;> cases m <;> simp [FetchAddObservation.segOcc, Occurrence.access] at ax
    · rcases inv.history y (List.mem_of_getElem? hy) with ⟨b, rfl⟩ | ⟨b, _, rfl⟩
      · cases k' <;> cases m' <;> simp [FetchAddObservation.segOcc, Occurrence.access] at ay
      · simp [addEvent, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind] at ax ay
        obtain ⟨-, rfl, -⟩ := ax
        exact notBoth ⟨⟨amountOf a, mode, rfl, rfl⟩, ⟨amountOf b, mode, rfl, rfl⟩⟩

theorem launchSafe : Safe launch zeroCounter := by
  refine ⟨launchSound, launchDetRaceFree.1, ?_⟩
  intro sched f run
  have inv := runInv run initialInv
  have free (p) : ¬ InFlight f.trace p := by
    apply FetchAddObservation.notInFlight
    intro x hx t
    obtain ⟨o, ho, eq⟩ := List.mem_filterMap.mp hx
    rcases inv.history o ho with ⟨a, rfl⟩ | ⟨a, _, rfl⟩ <;>
      simp [FetchAddObservation.segOcc, Occurrence.event?, addEvent] at eq
    subst x; simp
  rintro (⟨a, cursor, atPC, stuck, _⟩ | ⟨o, mem, _⟩)
  · apply stuck
    cases cursor with
    | ready pc =>
      exact ⟨_, .segment atPC rfl rfl (by simp [launch, FetchAddObservation.emptySegment]) rfl⟩
    | waiting h t k =>
      obtain ⟨rfl, rfl, rfl⟩ := inv.waiting _ _ _ _ atPC
      refine ⟨_, .fire atPC (by simpa [addEvent] using FetchAddObservation.own a)
        (.cons ?_ (fun _ p _ _ => free p) ?_ (.discardAdd a counter (amountOf a) mode
          (contrib f first + contrib f second) (by simp only [Machine.count?]; rw [inv.memEq]; simp)) (.nil _))⟩
      · intro kd p m acc
        simp only [addEvent, Event.accesses, Bump.accesses, SignalOp.kind,
          List.mem_singleton, Prod.mk.injEq] at acc
        obtain ⟨-, rfl, -⟩ := acc
        exact ⟨trivial, Or.inr rfl⟩
      · simp [PendingFence, inv.pending]
  · simp [inv.pending] at mem

theorem launchIgnoresAllReturns : IgnoresAllReturns launch := by
  intro a pc σ h t k nx vs₁ vs₂ _ _
  cases pc <;> simp only [launch, Bool.false_eq_true, ↓reduceIte,
    Next.emitGroup.injEq, reduceCtorEq] at nx
  obtain ⟨-, -, rfl⟩ := nx
  rfl

theorem launchCommutingAtomicWrites : CommutingAtomicWrites launch := by
  intro a₁ pc₁ σ₁ h₁ t₁ k₁ nx₁ a₂ pc₂ σ₂ h₂ t₂ k₂ nx₂ x hx y hy p f g hf hg c
  cases pc₁ <;> simp only [launch, Bool.false_eq_true, ↓reduceIte,
    Next.emitGroup.injEq, reduceCtorEq] at nx₁
  cases pc₂ <;> simp only [launch, Bool.false_eq_true, ↓reduceIte,
    Next.emitGroup.injEq, reduceCtorEq] at nx₂
  obtain ⟨rfl, rfl, -⟩ := nx₁
  obtain ⟨rfl, rfl, -⟩ := nx₂
  simp only [List.mem_singleton] at hx hy
  subst hx; subst hy
  simp only [addEvent, mode, atomicWriteFn?, ne_eq, reduceCtorEq, not_false_eq_true, and_true] at hf hg
  split_ifs at hf hg
  cases hf; cases hg
  exact addCell_comm (amountOf a₁) (amountOf a₂) c

theorem launchSingletonGroups : SingletonGroups launch := by
  intro a pc σ h t k nx
  cases pc <;> simp only [launch, Bool.false_eq_true, ↓reduceIte,
    Next.emitGroup.injEq, reduceCtorEq] at nx
  exact nx.2.1.symm

/-- Every complete run of `BlindDiscardedAdds` leaves `counter = 3` and the
exact same `DistState`. -/
theorem complete_mem_eq {sched : Schedule} {f : Config Bool}
    (run : Run launch (launch.initial zeroCounter) sched f) (done : Complete f) :
    f.mem = zeroCounter.putCell counter (.of .nat 3) := by
  have inv := runInv run initialInv
  have cf : contrib f first = 1 := by
    unfold contrib
    have hd : Done f first := Or.inr (done.1 first)
    simp [hd, amountOf]
  have cs : contrib f second = 2 := by
    unfold contrib
    have hd : Done f second := Or.inr (done.1 second)
    simp [hd, amountOf, first_ne_second.symm]
  rw [inv.memEq, cf, cs]

theorem launchEqualFinalMemory : EqualFinalMemory launch zeroCounter := by
  intro c₁ c₂ f g rf cf rg cg
  rw [complete_mem_eq rf cf, complete_mem_eq rg cg]

def opened (s : Config Bool) (a : Agent) : Config Bool :=
  { s with history := s.history ++ [FetchAddObservation.segOcc a],
           pc := Function.update s.pc a (some (.waiting (addEvent a) [] (fun _ => true))) }

def added (s : Config Bool) (a : Agent) (old : Nat) : Config Bool :=
  { s with mem := s.mem.putCell counter (.of .nat (old + amountOf a)),
           history := s.history ++ [.issued a (addEvent a)],
           pc := Function.update s.pc a (some (.ready true)) }

def closed (s : Config Bool) (a : Agent) : Config Bool :=
  { s with history := s.history ++ [FetchAddObservation.segOcc a],
           pc := Function.update s.pc a none }

abbrev afterTurn (s : Config Bool) (a : Agent) (old : Nat) : Config Bool :=
  closed (added (opened s a) a old) a

def turn (a : Agent) : Schedule := [.agent a, .agent a, .agent a]

private theorem turnRun (s : Config Bool) (a : Agent) (old : Nat)
    (ready : s.pc a = some (.ready false)) (clear : s.pending = [])
    (seen : (s.mem.cell counter).readAs .nat = some old)
    (free : ¬ InFlight (opened s a).trace counter) :
    Run launch s (turn a) (afterTurn s a old) := by
  refine .cons (t := opened s a)
    (.segment ready rfl rfl (by simp [launch, FetchAddObservation.emptySegment]) rfl) ?_
  refine .cons (t := added (opened s a) a old)
    (.fire (s := opened s a) (a := a) (h := addEvent a) (t := [])
      (k := fun _ => true) (values := [none]) (by simp [opened])
      (by simpa [addEvent] using FetchAddObservation.own a) ?_) ?_
  · refine .cons ?_ ?_ (by simp [PendingFence, opened, clear])
      (.discardAdd a counter (amountOf a) mode old (by simpa [Machine.count?, opened] using seen))
      (.nil _)
    · intro kd p m acc
      simp only [addEvent, Event.accesses, Bump.accesses, SignalOp.kind,
        List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨-, rfl, -⟩ := acc; exact ⟨trivial, Or.inr rfl⟩
    · intro kd p m acc
      simp only [addEvent, Event.accesses, Bump.accesses, SignalOp.kind,
        List.mem_singleton, Prod.mk.injEq] at acc
      obtain ⟨-, rfl, -⟩ := acc; exact free
  · exact .cons (.segment (pc := true) (by simp [added]) rfl rfl
      (by simp [launch, FetchAddObservation.emptySegment]) rfl) (.nil _)

/-- Non-vacuity witness for `CommutingUnobservedRMWDet` (`SoundLaunch`, `Safe`,
`DetRaceFree`, `IgnoresAllReturns`, `CommutingAtomicWrites`, `SingletonGroups`),
with two distinct actually-emitted commuting atomic RMWs and deterministic final
memory (`counter = 3`). -/
theorem witness :
    SoundLaunch launch ∧ Safe launch zeroCounter ∧ DetRaceFree launch zeroCounter ∧
    IgnoresRMW launch ∧ IgnoresAllReturns launch ∧
    CommutingAtomicWrites launch ∧ SingletonGroups launch ∧
    Completes launch zeroCounter ∧ EqualFinalMemory launch zeroCounter ∧
    isAtomicRMW (addEvent first) ∧ isAtomicRMW (addEvent second) ∧
    atomicWriteFn? counter (addEvent first) = some (addCell 1) ∧
    atomicWriteFn? counter (addEvent second) = some (addCell 2) := by
  have runFS : Run launch (launch.initial zeroCounter) (turn first ++ turn second)
      (afterTurn (afterTurn (launch.initial zeroCounter) first 0) second 1) := by
    refine FetchAddObservation.appendRuns
      (turnRun _ first 0 (by simp [Launch.initial, launch]) rfl
        (by simp [Launch.initial, zeroCounter, FetchAddObservation.zeroState, counter])
        (FetchAddObservation.notInFlight _ _ (by
          simp [Machine.trace, opened, Launch.initial, FetchAddObservation.segOcc, Occurrence.event?])))
      (turnRun _ second 1
        (by simp [closed, added, opened, Launch.initial, launch, Function.update, first_ne_second.symm])
        rfl (by simp [closed, added, opened, amountOf])
        (FetchAddObservation.notInFlight _ _ (by
          simp [Machine.trace, closed, added, opened, Launch.initial,
            FetchAddObservation.segOcc, Occurrence.event?, addEvent])))
  have compFS : Complete (afterTurn (afterTurn (launch.initial zeroCounter) first 0) second 1) := by
    refine ⟨fun c => ?_, by simp [closed, added, opened, Launch.initial]⟩
    by_cases h2 : c = second
    · subst h2; simp [closed, Function.update]
    by_cases h1 : c = first
    · subst h1; simp [closed, added, opened, Function.update, first_ne_second]
    simp [closed, added, opened, Launch.initial, launch, Function.update, h1, h2]
  refine ⟨launchSafe.1, launchSafe, launchDetRaceFree,
    ignoresRMW_of_ignoresAllReturns launchIgnoresAllReturns,
    launchIgnoresAllReturns, launchCommutingAtomicWrites, launchSingletonGroups,
    ⟨_, _, runFS, compFS, launchDetRaceFree.1 _ _ runFS⟩,
    launchEqualFinalMemory,
    ⟨rfl, trivial⟩, ⟨rfl, trivial⟩,
    by simp [addEvent, amountOf, mode, atomicWriteFn?],
    by simp [addEvent, amountOf, mode, atomicWriteFn?, first_ne_second.symm]⟩

end BlindDiscardedAdds

/-! ## 6. Axiom and trust-assumption audits -/

#axiomsClean fetchAdd_fails_ignoresRMW
#axiomsClean fetchAdd_fails_ignoresAllReturns
#axiomsClean atomicSet_control
#axiomsClean BlindUpdate.not_commutingAtomicWrites
#axiomsClean BlindUpdate.blindUpdate_refutes
#axiomsClean not_unobservedRMWDet
#axiomsClean CasMutex.not_commutingAtomicWrites
#axiomsClean CasMutex.casMutex_refutes
#axiomsClean not_blindUpdateAddOnlyDet
#axiomsClean BlindDiscardedAdds.witness

/--
info: Trust assumptions used by fetchAdd_fails_ignoresRMW:
  none
-/
#guard_msgs in #print_trust_assumptions fetchAdd_fails_ignoresRMW

/--
info: Trust assumptions used by fetchAdd_fails_ignoresAllReturns:
  none
-/
#guard_msgs in #print_trust_assumptions fetchAdd_fails_ignoresAllReturns

/--
info: Trust assumptions used by atomicSet_control:
  none
-/
#guard_msgs in #print_trust_assumptions atomicSet_control

/--
info: Trust assumptions used by BlindUpdate.not_commutingAtomicWrites:
  none
-/
#guard_msgs in #print_trust_assumptions BlindUpdate.not_commutingAtomicWrites

/--
info: Trust assumptions used by BlindUpdate.blindUpdate_refutes:
  none
-/
#guard_msgs in #print_trust_assumptions BlindUpdate.blindUpdate_refutes

/--
info: Trust assumptions used by not_unobservedRMWDet:
  none
-/
#guard_msgs in #print_trust_assumptions not_unobservedRMWDet

/--
info: Trust assumptions used by CasMutex.not_commutingAtomicWrites:
  none
-/
#guard_msgs in #print_trust_assumptions CasMutex.not_commutingAtomicWrites

/--
info: Trust assumptions used by CasMutex.casMutex_refutes:
  none
-/
#guard_msgs in #print_trust_assumptions CasMutex.casMutex_refutes

/--
info: Trust assumptions used by not_blindUpdateAddOnlyDet:
  none
-/
#guard_msgs in #print_trust_assumptions not_blindUpdateAddOnlyDet

/--
info: Trust assumptions used by BlindDiscardedAdds.witness:
  none
-/
#guard_msgs in #print_trust_assumptions BlindDiscardedAdds.witness

end VeriTile.Tests.UnobservedRMW
