import VeriTile.TileLang.Exec.Footprint
import VeriTile.TileLang.Ops.FillPartition
import VeriTile.TileLang.Ops.CopyPartition

/-! F10 (#2804). Thread-semantics builders of `T.fill`, `T.clear` and `T.copy`.

UNSIGNED. `Ops.libraryAt` keeps its definition. `threadLibraryAt` is a new library for bodies that
run per thread. It differs from `libraryAt` in three entries:
- `T.fill` and `T.clear` on a shared or global buffer build the thread's share of the pinned
  partition (`Ops.threadFillContract`), with the partition parameters `(lo, n, v)` that the
  caller's plan states for the buffer;
- on a local buffer they build the A5.5 fill, which the thread runs whole (fill.cc L177–180);
- on a fragment buffer they refuse with `fillPartitionFragmentRefusal`, because the cells follow
  the inferred fragment layout (fill.cc L159–176);
- `T.copy` into a fragment refuses with `threadCopyFragmentRefusal` (F10b, DL-133): each thread
  holds only its part of the fragment;
- `T.copy` from global to global memory or from shared to shared memory builds the thread's
  share of the pinned partition (`Ops.threadCopyContract`, F10c), with the parameters that the
  plan states for the destination; the pinned lowering picks the SIMT copy for these pairs on
  every target (`GetCopyInst`, `src/op/copy.cc` L688–717);
- any other `T.copy` into shared or global memory refuses with `threadCopyRefusal`. At the pin,
  `CopyNode::Lower` (L723–750) picks a bulk TMA copy (`kBulkStore`, `kBulkLoad`, and their 1-D
  forms) between global and shared memory, `ldmatrix`/`stmatrix` with a fragment side, or the
  SIMT copy, from the target and the operands, and a fragment or local source sets the loop
  layout. The model does not state which thread writes which cell there (DL-131).

Every other call resolves as in `libraryAt`. `threadLibraryAt_sound` gives soundness for each
entry, as `libraryAt_sound` does for `libraryAt`. Nothing here changes which library the executor
uses; `Exec.contractFor` still uses `libraryAt`. -/
namespace VeriTile.TileLang.Ops
open Lean VeriTile.Dist Expr
open VeriTile.Triton (MemCell BlockState RoundingModel)

open private regionOperand fillValue from VeriTile.TileLang.Ops.Reduce

/-- UNSIGNED. The refusal of a per-thread fill of a fragment buffer. -/
def fillPartitionFragmentRefusal : String :=
  "per-thread T.fill/T.clear of a fragment buffer: the cells follow the inferred fragment " ++
    "layout, which the model does not state (F10, DL-131)"

/-- UNSIGNED. The refusal of a per-thread copy into shared or global memory. -/
def threadCopyRefusal : String :=
  "per-thread T.copy into shared or global memory: the pinned lowering chooses a bulk, " ++
    "matrix or SIMT copy by target and operands, and the model does not state which thread " ++
    "writes which cell (F10, DL-131)"

/-- UNSIGNED (F10b). The refusal of a per-thread copy into a fragment buffer. TileLang
distributes a fragment over the threads by its inferred layout, so the A5 copy, which writes the
whole fragment, would overstate what each thread writes (DL-133). -/
def threadCopyFragmentRefusal : String :=
  "per-thread T.copy into a fragment buffer: each thread holds only its part of the fragment, " ++
    "by an inferred layout that the model does not state (F10b, DL-133)"

/-- UNSIGNED. The partition parameters `(lo, n, v)` that a caller states for each buffer: the
thread range `[lo, lo + n)` of the call and the vector width the pinned planner picks
(DL-130). -/
abbrev FillPlan := Region → Nat × Nat × Nat

/-- UNSIGNED. A thread's contract for filling `buffer` with `value`, by space. -/
noncomputable def threadFillFor (plan : FillPlan) (agent : Agent) (buffer : Region)
    (value : MemCell) : Except String Contract :=
  match buffer.base.space with
  | .local _ _ => .ok (fillContract agent buffer value)
  | .shared _ | .global _ =>
    .ok (threadFillContract agent buffer value (plan buffer).1 (plan buffer).2.1 (plan buffer).2.2)
  | .fragment _ => .error fillPartitionFragmentRefusal
  | _ => .error "T.fill: unsupported scope"

/-- UNSIGNED. The per-thread builder of `T.fill`. -/
noncomputable def threadFillBuilder (plan : FillPlan) : Builder := fun agent names c => do
  let buffer ← regionOperand names (c.operand? `buffer)
  threadFillFor plan agent buffer (← fillValue buffer (c.operand? `value))

/-- UNSIGNED. The per-thread builder of `T.clear`. -/
noncomputable def threadClearBuilder (plan : FillPlan) : Builder := fun agent names c => do
  let buffer ← regionOperand names (c.operand? `buffer)
  threadFillFor plan agent buffer (MemCell.of buffer.dtype (BlockState.defaultCarrier buffer.dtype))

/-- UNSIGNED. The per-thread builder of `T.copy`: the thread's share of the partition for a
global-to-global or shared-to-shared copy (F10c), after the A5 builder's operand checks; the A5
copy when the destination is local; the named refusals otherwise (shared or global: DL-131;
fragment: DL-133). -/
def threadCopyBuilder (plan : FillPlan) (mode : Mode) (R : RoundingModel) : Builder :=
    fun agent names c => do
  let src ← copySide mode names (c.operand? `src) (c.operand? `dst)
  let dst ← copySide mode names (c.operand? `dst) (c.operand? `src)
  if copyPartitionSpaces src.base.space dst.base.space then
    let _ ← copyBuilder mode R agent names c
    return threadCopyContract R agent src dst (plan dst).1 (plan dst).2.1 (plan dst).2.2
  if partitionSpace dst.base.space then throw threadCopyRefusal
  if dst.base.space matches .fragment _ then throw threadCopyFragmentRefusal
  copyBuilder mode R agent names c

/-- UNSIGNED. The library of a body that runs per thread. -/
noncomputable def threadLibraryAt (mode : Mode) (support : GemmSupport) (R : RoundingModel)
    (plan : FillPlan) : Library
  | `T.fill => some (threadFillBuilder plan)
  | `T.clear => some (threadClearBuilder plan)
  | `T.copy => some (threadCopyBuilder plan mode R)
  | n => libraryAt mode support R n

end VeriTile.TileLang.Ops

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist
open VeriTile.TileLang.Ops

private theorem ok_of_bind' {α β : Type} {x : Except String α} {K : α → Except String β} {k : β}
    (h : (x >>= K) = .ok k) : ∃ v, K v = .ok k := by
  cases x with
  | error e => cases h
  | ok v => exact ⟨v, h⟩

private theorem threadFillFor_sound {plan : FillPlan} {a : Agent} {buffer : Expr.Region}
    {value : VeriTile.Triton.MemCell} {k : Contract}
    (h : threadFillFor plan a buffer value = .ok k) : k.Sound ∧ k.agent = a := by
  unfold threadFillFor at h
  split at h <;> cases h
  · exact ⟨fillContract_sound a buffer value, rfl⟩
  all_goals exact ⟨threadFillContract_sound a buffer value _ _ _, rfl⟩

open private regionOperand fillValue from VeriTile.TileLang.Ops.Reduce in
theorem threadFillBuilder_sound (plan : FillPlan) : BuilderSound (threadFillBuilder plan) := by
  intro a names c k h
  simp only [threadFillBuilder] at h
  obtain ⟨buf, h⟩ := ok_of_bind' h
  obtain ⟨v, h⟩ := ok_of_bind' h
  exact threadFillFor_sound h

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem threadClearBuilder_sound (plan : FillPlan) : BuilderSound (threadClearBuilder plan) := by
  intro a names c k h
  simp only [threadClearBuilder] at h
  obtain ⟨buf, h⟩ := ok_of_bind' h
  exact threadFillFor_sound h

theorem threadCopyBuilder_sound (plan : FillPlan) (mode) (R) :
    BuilderSound (threadCopyBuilder plan mode R) := by
  intro a names c k h
  simp only [threadCopyBuilder] at h
  obtain ⟨src, h⟩ := ok_of_bind' h
  obtain ⟨dst, h⟩ := ok_of_bind' h
  split at h
  · obtain ⟨_, h⟩ := ok_of_bind' h
    cases h
    exact ⟨threadCopyContract_sound R a src dst _ _ _, rfl⟩
  · split at h
    · cases h
    · split at h
      · cases h
      · exact copyBuilder_sound mode R a names c k h

/-- UNSIGNED (F10, #2804). Every entry of the per-thread library builds sound contracts. -/
theorem threadLibraryAt_sound (mode) (support : GemmSupport) (R) (plan : FillPlan) (n)
    (B : Builder) (h : threadLibraryAt mode support R plan n = some B) : BuilderSound B := by
  unfold threadLibraryAt at h
  split at h
  · cases h; exact threadFillBuilder_sound plan
  · cases h; exact threadClearBuilder_sound plan
  · cases h; exact threadCopyBuilder_sound plan mode R
  · exact libraryAt_sound mode support R _ B h

end VeriTile.TileLang.Exec
