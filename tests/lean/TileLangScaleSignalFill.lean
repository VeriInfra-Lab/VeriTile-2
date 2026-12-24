import VeriTile.TileLang
import VeriTile.TileLang.Scale.SignalFill
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.Meta.StatementAudit

/-! #2804 F19 (DL-164). `T.clear`/`T.fill` of a declared signal word through the per-thread
library `Ops.threadLibrarySig`, on rank 1 of 4, thread 3, with the plan `(0, 128, 1)`.

- **K24-shaped composition.** `T.clear(barrier_signal)` with `barrier_signal` declared: thread 3
  writes the counting-view zero into `barrier_signal[3]`. The `DD:208` word release of rank 3
  into that word fires on it with old count 0 (`barrier_release_fires`; on the int32 zero of
  F10 it is blocked, `barrier_release_blocked_int`). The patched-220 load of the word the release
  stores succeeds and assigns 1 (`ld220_after_release`). The K24 source at the DeepEP pin clears
  only the four channel tensors, not `barrier_signal`, so this clear is synthetic.
- **DeepEP site `DD:206`** (also `DC:38`): `T.clear(channel_tail_idx)`, the tail words that K25
  waits on (`DD:431`/`DD:433`), declared: the counting-view zero.
- **Undeclared buffers are unchanged**: the clear of `channel_tail_idx` with only
  `barrier_signal` declared is F10's int32 clear (`tail_clear_undeclared`).
- **Refusals**: a negative fill, a fill of `2^32 - 1`, and a declared non-int32 buffer. The fill
  of `2^32 - 2` is accepted.
- **Mutation**: dropping the `2^32 - 1` check breaks `fill_large_refused` (build rc 1). -/

namespace VeriTile.Tests.TileLangScaleSignalFill
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell)

private def cta : Cta := ⟨1, [0]⟩

private def thread : Agent := .thread cta 0 3

def ctx : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, 3)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

def barrierRegion : Expr.Region := ⟨⟨.global 1, ⟨"barrier_signal"⟩, 0⟩, Expr.denseAxes [4], .int, Bool.false⟩

def tailRegion : Expr.Region :=
  ⟨⟨.global 1, ⟨"channel_tail_idx"⟩, 0⟩, Expr.denseAxes [2, 4], .int, Bool.false⟩

def input : Expr.Frame :=
  { memory := .single default, fixed := [], floats := none,
    names := [(`tx, .integer 3), (`rank, .integer 1),
      (MemCut.ranksName, .integer 4), (MemCut.deepEPName, .boolean Bool.true),
      (`barrier_signal, .region barrierRegion), (`channel_tail_idx, .region tailRegion),
      (`weights, .region ⟨⟨.global 1, ⟨"weights"⟩, 0⟩, Expr.denseAxes [4], .fp32, Bool.false⟩),
      (`barrier_acq, .region ⟨⟨.local cta 3, ⟨"barrier_acq"⟩, 0⟩, [⟨1, 1⟩], .int, Bool.false⟩)] }

def plan : Ops.FillPlan := fun _ => (0, 128, 1)

noncomputable def lib (signals : List Name) : Ops.Library :=
  Ops.threadLibrarySig signals ctx.mode ctx.support ctx.rounding plan

def clearCall (n : Name) : Statement := .invoke `T.clear [.pos (.ident n)]

def fillCall (n : Name) (v : Value) : Statement := .invoke `T.fill [.pos (.ident n), .pos v]

/-- `barrier_signal[3]` on rank 1. -/
def word3 : Addr := ⟨.global 1, ⟨"barrier_signal"⟩, 3⟩

/-! ## K24-shaped: clear, one counting release, load -/

noncomputable def barrierClear : Ops.Contract :=
  Ops.threadFillContract thread (Ops.signalView barrierRegion) (.of .nat 0) 0 128 1

/-- The clear of the declared `barrier_signal` is thread 3's share of the counting-view zero. -/
theorem barrier_clear_contract :
    contractFor ctx.toContext input (clearCall `barrier_signal) thread (lib [`barrier_signal]) =
      .ok barrierClear := by
  rfl

theorem barrier_clear_ok :
    Ops.ThreadFillOk thread (Ops.signalView barrierRegion) (.of .nat 0) 0 128 :=
  ⟨⟨rfl, rfl, ViewName.visible_global _ _ _ _⟩, rfl, rfl⟩

theorem word3_share : word3 ∈ Ops.fillShare (Ops.signalView barrierRegion) 0 128 1 3 := by
  decide

/-- After the clear, `barrier_signal[3]` holds the counting-view zero. -/
theorem barrier_clear_run (σ : DistState) :
    ∃ σ', barrierClear.run σ = some σ' ∧ σ'.cell word3 = .of .nat 0 := by
  refine ⟨_, Ops.Contract.run_eq_some_of_pre barrierClear barrier_clear_ok, ?_⟩
  rw [Ops.threadFillContract_read (Ops.Contract.run_eq_some_of_pre barrierClear barrier_clear_ok)]
  exact if_pos word3_share

/-- **The release fires.** On the cleared word, the `DD:208` word release of rank 3 into rank 1
reads the count 0 (`Machine.count?`), so its `Fire.bump` premise holds. -/
theorem barrier_release_fires {P : Type} (l : Launch P) (s : Machine) (a : Agent) {σ : DistState}
    (h : barrierClear.run σ = some s.mem) :
    ∃ mem pend v,
      Fire l s ⟨a, BlocksCut.wordRelease barrierRegion.base 1 3 1, .noValue⟩ mem pend v := by
  obtain ⟨σ', h', hc⟩ := barrier_clear_run σ
  rw [h, Option.some.injEq] at h'
  have hw : BlocksCut.wordOn barrierRegion.base 1 3 1 = word3 := rfl
  have hcount : s.count? l.initialCount (.word (BlocksCut.wordOn barrierRegion.base 1 3 1)) = some 0 := by
    simp only [Machine.count?, hw, h', hc]; rfl
  exact ⟨_, _, _, Fire.bump a _ 0 fun _ => hcount⟩

/-- Without F19 the clear writes F10's int32 zero, and the same release is blocked. -/
theorem barrier_release_blocked_int {s : Machine} {init : Counter → Nat}
    (h : s.mem.cell word3 = MemCell.of barrierRegion.dtype
      (VeriTile.Triton.BlockState.defaultCarrier barrierRegion.dtype)) :
    s.count? init (.word (BlocksCut.wordOn barrierRegion.base 1 3 1)) = none := by
  have hw : BlocksCut.wordOn barrierRegion.base 1 3 1 = word3 := rfl
  simp only [Machine.count?, hw, h]; rfl

/-- Patched line 220, `T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")`. -/
def ld220 : Statement :=
  .invoke `T.ld [.pos (.index `barrier_signal [.atIndex (.ident `tx)]),
    .pos (.index `barrier_acq [.atIndex (.integer 0)]),
    .keyword `sem (.string "acquire"), .keyword `scope (.string "sys")]

/-- **The load succeeds.** The release stores `SignalOp.add.apply 0 1` into the word; the load
of that cell continues and assigns 1. -/
theorem ld220_after_release :
    (match (Cursor.start input [ld220] [`barrier_signal]).cutAfter ctx layout input with
      | .ok (.emitGroup ⟨a, e, _⟩ [] k) =>
        some (a, e, (k [some (.of .nat (SignalOp.add.apply 0 1))]).toOption.map (·.todo))
      | _ => none) =
    some (thread, .access .load word3 (.atomic .sys .acquire),
      some [.assign (.index `barrier_acq [.atIndex (.integer 0)]) (.integer 1)]) := by
  rfl'

/-! ## DeepEP `DD:206` and the undeclared case -/

/-- **`DD:206`** `T.clear(channel_tail_idx)` (also `DC:38`), declared: the counting-view zero. -/
theorem dd206_clear :
    contractFor ctx.toContext input (clearCall `channel_tail_idx) thread (lib [`channel_tail_idx]) =
      .ok (Ops.threadFillContract thread (Ops.signalView tailRegion) (.of .nat 0) 0 128 1) := by
  rfl

/-- An undeclared buffer's clear is F10's int32 clear, as in `threadLibraryAt`. -/
theorem tail_clear_undeclared :
    contractFor ctx.toContext input (clearCall `channel_tail_idx) thread (lib [`barrier_signal]) =
      .ok (Ops.threadClearContract thread tailRegion 0 128 1) ∧
    contractFor ctx.toContext input (clearCall `channel_tail_idx) thread (lib [`barrier_signal]) =
      contractFor ctx.toContext input (clearCall `channel_tail_idx) thread
        (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan) :=
  ⟨rfl, rfl⟩

/-! ## Fill values -/

/-- A fill of `2^32 - 2` is the counting-view cell `2^32 - 2`. -/
theorem fill_max_ok :
    contractFor ctx.toContext input (fillCall `barrier_signal (.integer 4294967294)) thread
        (lib [`barrier_signal]) =
      .ok (Ops.threadFillContract thread (Ops.signalView barrierRegion) (.of .nat 4294967294) 0 128 1) := by
  rfl'

/-- A negative fill is refused by name. -/
theorem fill_negative_refused :
    contractFor ctx.toContext input (fillCall `barrier_signal (.neg (.integer 1))) thread
      (lib [`barrier_signal]) = .error Ops.signalFillNegativeRefusal := by
  rfl'

/-- A fill of `2^32 - 1` is refused by name: one release would carry it to `2^32`. -/
theorem fill_large_refused :
    contractFor ctx.toContext input (fillCall `barrier_signal (.integer 4294967295)) thread
      (lib [`barrier_signal]) = .error Ops.signalFillLargeRefusal := by
  rfl'

/-- A declared buffer that is not int32 is refused. -/
example : contractFor ctx.toContext input (clearCall `weights) thread (lib [`weights]) =
    .error "T.fill/T.clear of a declared signal word: expected an int32 buffer (F19, DL-164)" := by
  rfl'

#axiomsClean VeriTile.TileLang.Ops.signalOperand_nil
#axiomsClean VeriTile.TileLang.Ops.signalFillBuilder_undeclared
#axiomsClean VeriTile.TileLang.Ops.signalClearBuilder_undeclared
#axiomsClean VeriTile.TileLang.Ops.threadLibrarySig_nil
#axiomsClean VeriTile.TileLang.Ops.signalFillInt_signalCell
#axiomsClean VeriTile.TileLang.Exec.signalFillBuilder_sound
#axiomsClean VeriTile.TileLang.Exec.signalClearBuilder_sound
#axiomsClean VeriTile.TileLang.Exec.threadLibrarySig_sound
#axiomsClean VeriTile.TileLang.Exec.contractsSoundAt_threadLibrarySig
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchSig_nil
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchSig_program
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchSig_start
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchSig_sound
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchSig_footprints
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.barrier_clear_contract
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.barrier_clear_run
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.barrier_release_fires
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.barrier_release_blocked_int
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.ld220_after_release
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.dd206_clear
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.tail_clear_undeclared
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.fill_max_ok
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.fill_negative_refused
#axiomsClean VeriTile.Tests.TileLangScaleSignalFill.fill_large_refused

#print axioms VeriTile.TileLang.Ops.threadLibrarySig_nil
#print axioms VeriTile.TileLang.Ops.signalFillInt_signalCell
#print axioms VeriTile.TileLang.Exec.threadLibrarySig_sound
#print axioms VeriTile.TileLang.Scale.Nested.threadLaunchSig_sound
#print axioms VeriTile.TileLang.Scale.Nested.threadLaunchSig_footprints
#print axioms VeriTile.Tests.TileLangScaleSignalFill.barrier_release_fires
#print axioms VeriTile.Tests.TileLangScaleSignalFill.ld220_after_release
#print axioms VeriTile.Tests.TileLangScaleSignalFill.fill_negative_refused
#print axioms VeriTile.Tests.TileLangScaleSignalFill.fill_large_refused

end VeriTile.Tests.TileLangScaleSignalFill
