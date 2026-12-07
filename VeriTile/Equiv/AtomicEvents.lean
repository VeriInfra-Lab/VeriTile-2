import VeriTile.Triton.Concurrency.Atomic

/-! Shared real atomic-add trace sum lemmas and 1-D grid/event helpers for
event-level grid-launched atomic proofs (#199, #790, #920, #1218, #1223).

Provides:
- `SumLemmas`: order-independence (`atomicAddRealSum_perm`), append/flatMap/filterMap
  decomposition, and single-event evaluation of `Trace.atomicAddRealSum`.
- 1-D grid helpers: `tokenGrid`, `axis_eq_zero`, `tokenOf`, `gridEquiv`, and
  `BlockState.withGridIndex` projection lemmas.
- `allEvents` and `allEvents_sum`: collecting all per-program atomic traces across
  a grid launch and summing their real atomic-add payloads per cell. -/

namespace VeriTile.Equiv.AtomicEvents
open VeriTile.Triton

/-! ### Real sums of atomic-add payloads -/

namespace SumLemmas

theorem foldl_add_eq {α : Type} (f : α → ℝ) (l : List α) (a : ℝ) :
    l.foldl (fun acc x => acc + f x) a = a + (l.map f).sum := by
  induction l generalizing a with
  | nil => simp
  | cons x l ih => simp [ih, add_assoc]

theorem atomicAddRealSum_eq (t : Trace) (cell : MemCellAddr) :
    t.atomicAddRealSum cell = ((t.atomicAddValues cell).map MemCell.realPayload).sum := by
  simp [Trace.atomicAddRealSum, foldl_add_eq]

theorem atomicAddRealSum_append (t₁ t₂ : Trace) (cell : MemCellAddr) :
    (t₁ ++ t₂).atomicAddRealSum cell = t₁.atomicAddRealSum cell + t₂.atomicAddRealSum cell := by
  simp [atomicAddRealSum_eq, Trace.atomicAddValues, Trace.rmwValuesAt, List.filterMap_append]

/-- The sum does not depend on the order of the events. -/
theorem atomicAddRealSum_perm {t₁ t₂ : Trace} (h : t₁.Perm t₂) (cell : MemCellAddr) :
    t₁.atomicAddRealSum cell = t₂.atomicAddRealSum cell := by
  simp only [atomicAddRealSum_eq, Trace.atomicAddValues, Trace.rmwValuesAt]
  exact ((h.filterMap _).map _).sum_eq

theorem atomicAddRealSum_flatMap {α : Type} (l : List α) (f : α → Trace) (cell : MemCellAddr) :
    Trace.atomicAddRealSum (l.flatMap f) cell = (l.map fun a => (f a).atomicAddRealSum cell).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp [List.flatMap_cons, atomicAddRealSum_append, ih]

theorem atomicAddRealSum_filterMap {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (e : α → TraceEvent) (cell : MemCellAddr) :
    Trace.atomicAddRealSum (l.filterMap fun a => if P a then some (e a) else none) cell =
      (l.map fun a => if P a then Trace.atomicAddRealSum [e a] cell else 0).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
      by_cases h : P a
      · rw [List.filterMap_cons, if_pos h]
        dsimp only
        rw [show e a :: l.filterMap _ = [e a] ++ l.filterMap _ from rfl, atomicAddRealSum_append, ih]
        simp [h]
      · rw [List.filterMap_cons, if_neg h]
        simp [h, ih]

theorem atomicAddRealSum_single (tid : ThreadId) (r : RegionName) (o : Nat) (x : ℝ)
    (cell : MemCellAddr) :
    Trace.atomicAddRealSum [Stmt.atomicTraceEvent tid r o .real (some x)] cell =
      if (r, o) = cell then x else 0 := by
  by_cases h : (r, o) = cell
  · subst h; rw [if_pos rfl]; exact Trace.atomicAddRealSum_single_real tid r o x
  · rw [if_neg h]
    obtain ⟨r', o'⟩ := cell
    simp only [Prod.mk.injEq] at h
    unfold Trace.atomicAddRealSum Trace.atomicAddValues Trace.rmwValuesAt TraceEvent.rmwValue?
      MemoryEvent.rmwValue? Stmt.atomicTraceEvent
    simp only [List.filterMap_cons, List.filterMap_nil]
    simp [h]

end SumLemmas

/-! ### 1-D grid and per-program trace aggregation -/

/-- One program per index in a 1-D grid. -/
abbrev tokenGrid (N : Nat) : Grid := { dims := [N] }

theorem axis_eq_zero {N : Nat} (a : Fin (tokenGrid N).rank) : a.val = 0 := by
  have h := a.isLt
  change a.val < 1 at h
  omega

/-- The 1-D index of a program in `tokenGrid N`. -/
def tokenOf {N : Nat} (i : GridIndex (tokenGrid N)) : Fin N := i ⟨0, by simp⟩

def gridEquiv (N : Nat) : GridIndex (tokenGrid N) ≃ Fin N where
  toFun := tokenOf
  invFun n := fun _ => ⟨n.val, by simp⟩
  left_inv i := by
    funext a
    obtain ⟨a, ha⟩ := a
    obtain rfl : a = 0 := by simpa using ha
    rfl
  right_inv _ := rfl

@[simp] theorem withGridIndex_pids_zero {N : Nat} (s : BlockState) (i : GridIndex (tokenGrid N)) :
    (s.withGridIndex i).pids 0 = (tokenOf i).val := by
  simp [BlockState.withGridIndex, tokenOf, GridIndex.toPids]

@[simp] theorem withGridIndex_readMem {g : Grid} (s : BlockState) (i : GridIndex g) (r : RegionName)
    (o : Nat) : (s.withGridIndex i).readMem r o = s.readMem r o := rfl

@[simp] theorem withGridIndex_readMemValue {g : Grid} (s : BlockState) (i : GridIndex g)
    (d : TileDType) (r : RegionName) (o : Nat) :
    (s.withGridIndex i).readMemValue d r o = s.readMemValue d r o := rfl

/-- All atomic events of a launch, in some order. -/
noncomputable def allEvents {k : Kernel} {g : Grid} {s : BlockState}
    (runs : (i : GridIndex g) → Kernel.ProgramRun k g s i) : Trace :=
  (Finset.univ : Finset (GridIndex g)).toList.flatMap fun i => (runs i).trace

theorem allEvents_sum {k : Kernel} {g : Grid} {s : BlockState}
    (runs : (i : GridIndex g) → Kernel.ProgramRun k g s i) (cell : MemCellAddr) :
    Trace.atomicAddRealSum (allEvents runs) cell =
      ∑ i, Trace.atomicAddRealSum (runs i).trace cell := by
  rw [allEvents, SumLemmas.atomicAddRealSum_flatMap, Finset.sum_map_toList]

end VeriTile.Equiv.AtomicEvents
