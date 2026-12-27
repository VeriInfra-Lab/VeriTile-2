import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Scale.ShuffleElect

/-! UNSIGNED (F15, #2804). One launch with the nested-site walk (F7a/F7b, #2821) and the
per-thread library (F10b/F10c, #2828/#2844), and footprint soundness for both per-thread
launches (DL-132).

`Nested.threadLaunchAt` is `Nested.threadLaunch` with each thread's library set to
`Ops.threadLibraryAt`. It keeps the `uniformCheck` of `Nested.threadLaunch`: a body with a
CTA-collective site under a thread-divergent branch starts no participant (DL-120).

Soundness: `threadLibraryAt`'s contracts are sound (`contractsSoundAt_threadLibraryAt`, from
`threadLibraryAt_sound`), so `Scale.threadLaunchAt` and `Nested.threadLaunchAt` have sound
footprints at every scoped cursor (`threadLaunchAt_sound`, `Nested.threadLaunchAt_sound`), with
no allocation premise. `Nested.threadLaunchAt_footprints` states the footprints field at
scoped cursors; `SoundLaunch.footprints` itself is not proved. -/

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist

/-- UNSIGNED (F15, #2804). The per-thread library builds sound contracts in every context. -/
theorem contractsSoundAt_threadLibraryAt (ctx : Worker) (plan : Ops.FillPlan) :
    ContractsSoundAt ctx (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan) :=
  contractsSoundAt_of_builders ctx (threadLibraryAt_sound ctx.mode ctx.support ctx.rounding plan)

end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- UNSIGNED (F15, #2804). Footprint soundness of `Scale.threadLaunchAt` (DL-132). -/
theorem threadLaunchAt_sound {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt plan env σ threads body signals floats).program a.threadAgent).segment
      pc).FootprintSound :=
  threadLaunch_sound_lib h (contractsSoundAt_threadLibraryAt a.worker plan)
    (thread_allocsScoped _ _ _) hs

namespace Nested

/-- UNSIGNED (F15, #2804). The nested-site thread launch with the per-thread library: `T.fill`,
`T.clear` and the admitted `T.copy` pairs build the thread's share of the pinned partition
(DL-130, DL-134), also inside a branch the walk splices; other per-thread copies into shared or
global memory and fills of a fragment are refused by name (DL-131, DL-133). -/
noncomputable def threadLaunchAt (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunchLib env σ threads body signals floats fun a =>
      Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .ok _ => (threads actor).map fun a =>
        if actor = a.threadAgent then ShuffleElect.generatedStartAt 0 a σ body signals floats
        else .error "TileScale thread identity mismatch"
      | .error e => (threads actor).map fun _ => .error e }

/-- UNSIGNED (F15, #2804). Each participating thread runs the loop-walk program `Unroll.program` (#2804 P5b) with its
per-thread library. -/
theorem threadLaunchAt_program {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (threadLaunchAt plan env σ threads body signals floats).program a.threadAgent =
      Unroll.program a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Unroll.threadLaunchLib_program (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) h

/-- UNSIGNED (#2804 P5b). The bridge to the F15 definition: at a cursor with no loop hiding a
site (`Unroll.loopHides`), or whose local prefix hides no site, a participating thread has the segment and next event of
`Nested.program` with its per-thread library. -/
theorem threadLaunchAt_program_nested {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) {p : Cursor}
    (hp : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    ((threadLaunchAt plan env σ threads body signals floats).program a.threadAgent).segment
        (.ok p) = (program a.worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).segment
        (.ok p) ∧
      ∀ τ, ((threadLaunchAt plan env σ threads body signals floats).program a.threadAgent).next
          (.ok p) τ = (program a.worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).next
          (.ok p) τ := by
  rw [threadLaunchAt_program h]
  exact Unroll.program_eq_nested _ _ _ hp

/-- UNSIGNED (F15, #2804). A body with no `T.thread_return()`, no warp exchange site, and no
`T.shuffle_elect` (#2804 P12 / F11 / P4) that passes `uniformCheck` starts as
`Scale.threadLaunchAt` does. -/
theorem threadLaunchAt_start {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (h : uniformCheck body = .ok ())
    (hr : ThreadReturn.hasReturn body = Bool.false)
    (hw : (WarpShuffle.rewrite body).2 = 0)
    (he : ShuffleElect.hasElectL body = Bool.false) :
    (threadLaunchAt plan env σ threads body signals floats).start =
      (Scale.threadLaunchAt plan env σ threads body signals floats).start := by
  funext actor
  simp only [threadLaunchAt, Scale.threadLaunchAt, Scale.threadLaunch,
    ThreadReturn.uniformCheck_of_not_hasReturn hr, h,
    ShuffleElect.generatedStartAt_none hr hw he]

/-- UNSIGNED (#2804 P12 / F11 / P4). With a warp exchange site, `T.thread_return()`, or
`T.shuffle_elect`, a participating thread of a body passing `ThreadReturn.uniformCheck` starts at
`ShuffleElect.generatedStartAt 0` (which runs `WarpShuffle.generatedStart` before lowering
`T.shuffle_elect`; DL-152, DL-154, DL-158, DL-159). -/
theorem threadLaunchAt_start_warp {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hu : ThreadReturn.uniformCheck body = .ok ()) :
    (threadLaunchAt plan env σ threads body signals floats).start a.threadAgent =
      some (ShuffleElect.generatedStartAt 0 a σ body signals floats) := by
  simp [threadLaunchAt, h, hu]

/-- UNSIGNED (F15 / F11, #2804). A body failing `ThreadReturn.uniformCheck` starts no participant
(DL-120, DL-154). -/
theorem threadLaunchAt_refused {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String} (h : ThreadReturn.uniformCheck body = .error e)
    (actor : Agent) :
    (threadLaunchAt plan env σ threads body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  simp only [threadLaunchAt, h]

/-- UNSIGNED (F15, #2804). Footprint soundness of `Nested.threadLaunchAt` (DL-132). -/
theorem threadLaunchAt_sound {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt plan env σ threads body signals floats).program a.threadAgent).segment
      pc).FootprintSound := by
  rw [threadLaunchAt_program h]
  exact Unroll.program_sound_lib (contractsSoundAt_threadLibraryAt a.worker plan)
    (thread_allocsScoped _ _ _) a.signalRegion pc hs

/-- UNSIGNED (F15, #2804). The `footprints` field of `SoundLaunch` for `Nested.threadLaunchAt`,
at cursors whose names are scoped. -/
theorem threadLaunchAt_footprints {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  Unroll.threadLaunchLib_footprints (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) actor pc
    (fun a _ => contractsSoundAt_threadLibraryAt a.worker plan) hs

end Nested
end VeriTile.TileLang.Scale
