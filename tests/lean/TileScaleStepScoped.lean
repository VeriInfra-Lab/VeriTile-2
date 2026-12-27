import VeriTile.TileLang.Scale.StepScoped
import VeriTile.TileLang.Scale.BoundDynamic
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.DL85Insertion

/-! Tests for `#3019` (`VeriTile.TileLang.Scale.StepScoped`, DL-135 (1) step half):

1. Instantiates `Nested.dl135StepScoped` and `Nested.dl135StepScoped_run` directly on the K22
   generated launch (`Scale.bindLaunchDims ... (Nested.threadLaunchAtCells ...)` over the quoted
   `DL85Insertion.dl85Insert {} GetDispatchLayout.program` body), discharging both thread-table
   well-formedness and `AllocsScoped` (`Exec.thread_allocsScoped`).
2. Exercises `ScopedCursorsW` preservation across a concrete `Dist.step.fire` step resuming a
   waiting continuation.
3. Exercises `Cursor.resolveCut_regionsIn` on a `T.atom_add` cut (an arm outside
   `WriteFootprint.resolveCut_names`) and shows any `.ok` continuation preserves `Expr.Scoped`.
4. Audits axioms (`#axiomsClean`) on every theorem of `StepScoped` and the K22 instantiations. -/

namespace VeriTile.Tests.TileScaleStepScoped
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1

/-! ## 1. K22 generated launch instantiation of `DL135StepScoped` -/

/-- K22 generated launch in the `Scale.bindLaunchDims` + `Nested.threadLaunchAtCells` shape
consumed by `#2833` (`genLaunchC`). -/
noncomputable def k22GenLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (dims : List (Name × Expr.Scalar))
    (allocs : List Allocation) (code : List Statement) : Dist.Launch (Except String Cursor) :=
  Scale.bindLaunchDims threads dims
    (Nested.threadLaunchAtCells plan env σ threads allocs (SyncCut.declareThreads 256 :: code) [])

/-- A concrete K22 thread table for CTA `c` with `256` threads (`tx < 256`), where every mapped
entry is at its own `threadAgent`. -/
def k22ThreadArgs (c : Cta) (tx : Nat) (allocs : List Allocation) : ScaleArgs :=
  { rank := c.rank
    numRanks := 1
    cta := c
    grid := [1]
    threads := [256, 1, 1]
    threadCoord := [tx, 0, 0]
    allocs := allocs
    support := default }

def k22Threads (c : Cta) (allocs : List Allocation) (actor : Agent) : Option ScaleArgs :=
  match actor with
  | .thread c' g tx =>
    if c' == c && tx < 256 && g == tx / 32 then some (k22ThreadArgs c tx allocs) else none
  | _ => none

theorem k22Threads_agent (c : Cta) (allocs : List Allocation) :
    ∀ actor a, k22Threads c allocs actor = some a → actor = a.threadAgent := by
  intro actor a h
  cases actor with
  | cta _ | rank _ | group _ => simp [k22Threads] at h
  | thread c' g tx =>
    simp only [k22Threads] at h
    split at h
    · rename_i hcond
      cases h
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcond
      rcases hcond with ⟨⟨rfl, _⟩, rfl⟩
      simp [k22ThreadArgs, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
        warpSize]
    · cases h

theorem k22Threads_allocsScoped (c : Cta) (allocs : List Allocation) :
    ∀ a : ScaleArgs, k22Threads c allocs a.threadAgent = some a → AllocsScoped a.worker := by
  intro a _
  exact thread_allocsScoped _ _ _

/-- **K22 generated launch step-scoping theorem**: instantiates `Nested.dl135StepScoped` on
`k22GenLaunch` (including the `Scale.bindLaunchDims` wrapper). -/
theorem k22GenLaunch_step_scoped (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (c : Cta) (dims : List (Name × Expr.Scalar)) (allocs : List Allocation) (code : List Statement)
    (x y : Dist.Config (Except String Cursor)) (ch : Dist.Choice)
    (hsc : ScopedCursorsW (k22Threads c allocs) x)
    (hst : Dist.step (k22GenLaunch plan env σ (k22Threads c allocs) dims allocs code) x ch y) :
    ScopedCursorsW (k22Threads c allocs) y :=
  Nested.dl135StepScoped plan env σ (k22Threads c allocs) allocs
    (SyncCut.declareThreads 256 :: code) [] none
    (k22GenLaunch plan env σ (k22Threads c allocs) dims allocs code)
    (Scale.bindLaunchDims_program _ _ _)
    (k22Threads_agent c allocs)
    (k22Threads_allocsScoped c allocs)
    x ch y hsc hst

/-- **K22 generated launch multi-step `Dist.Run` scoping theorem**. -/
theorem k22GenLaunch_run_scoped (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (c : Cta) (dims : List (Name × Expr.Scalar)) (allocs : List Allocation) (code : List Statement)
    (x y : Dist.Config (Except String Cursor)) (sched : Dist.Schedule)
    (hsc : ScopedCursorsW (k22Threads c allocs) x)
    (hrun : Dist.Run (k22GenLaunch plan env σ (k22Threads c allocs) dims allocs code) x sched y) :
    ScopedCursorsW (k22Threads c allocs) y :=
  Nested.dl135StepScoped_run
    (Scale.bindLaunchDims_program _ _ _)
    (k22Threads_agent c allocs)
    (k22Threads_allocsScoped c allocs)
    hsc hrun

/-- Quoted K22 lowered body (with DL-85 barriers) lowers cleanly and its `k22GenLaunch`
instantiates `k22GenLaunch_step_scoped` directly. -/
def k22Lowered : Except String ThreadBody :=
  (DL85Insertion.dl85Insert {} VeriTile.Bench.References.GetDispatchLayout.program).threadBody

#guard match k22Lowered with
  | .ok tb => tb.allocs.length == 15 && !tb.code.isEmpty
  | .error _ => Bool.false

theorem k22Quoted_step_scoped {tb : ThreadBody} (_htb : k22Lowered = .ok tb)
    (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (c : Cta) (dims : List (Name × Expr.Scalar))
    (x y : Dist.Config (Except String Cursor)) (ch : Dist.Choice)
    (hsc : ScopedCursorsW (k22Threads c tb.allocs) x)
    (hst : Dist.step (k22GenLaunch plan env σ (k22Threads c tb.allocs) dims tb.allocs tb.code) x ch y) :
    ScopedCursorsW (k22Threads c tb.allocs) y :=
  k22GenLaunch_step_scoped plan env σ c dims tb.allocs tb.code x y ch hsc hst

/-! ## 2. Concrete waiting-continuation resumption (`Dist.step.fire`) preserves `ScopedCursorsW` -/

theorem k22_fire_keeps_scoped (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (c : Cta) (dims : List (Name × Expr.Scalar)) (allocs : List Allocation) (code : List Statement)
    {x : Dist.Config (Except String Cursor)} {hd : Emission} {tl : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    {final : Machine} {vals : List (Option VeriTile.Triton.MemCell)}
    (atPC : x.pc (.thread c 0 0) = some (.waiting hd tl k))
    (owned : ∀ e ∈ hd :: tl, e.actor.within (.thread c 0 0))
    (events : FireGroup (k22GenLaunch plan env σ (k22Threads c allocs) dims allocs code)
      (.thread c 0 0) x.toMachine (hd :: tl) final vals)
    (hsc : ScopedCursorsW (k22Threads c allocs) x) :
    ScopedCursorsW (k22Threads c allocs)
      { final with pc := Function.update x.pc (.thread c 0 0) (some (.ready (k vals))) } :=
  k22GenLaunch_step_scoped plan env σ c dims allocs code x _ _ hsc
    (Dist.step.fire atPC owned events)

/-! ## 3. Non-`namesCut` cut (`T.atom_add`) preserves `Expr.Scoped` through `resolveCut_regionsIn` -/

theorem atomAdd_cut_keeps_scoped {q : Cursor} {a : Agent} {v : Name} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hs : Expr.Scoped a q.names)
    (h : q.resolveCut (.assign (.variable v) (.call `T.atom_add args)) a layout = .ok n) :
    Cursor.Conts (fun q' => Expr.Scoped a q'.names) n :=
  Cursor.conts_mono (fun _ hreg => hreg.toScoped hs) (Cursor.resolveCut_regionsIn h)

/-! ## 4. Axiom audit -/

#axiomsClean Scale.accessibleAt_true_iff_visible
#axiomsClean Scale.home_true_iff_scoped
#axiomsClean Scale.RegionsIn.toScoped
#axiomsClean Scale.Cursor.resolveAtom_regionsIn
#axiomsClean Scale.Cursor.resolvePutWarp_regionsIn
#axiomsClean Scale.Cursor.resolvePutWarpVec_regionsIn
#axiomsClean Scale.Cursor.resolveCut_regionsIn
#axiomsClean Scale.Cursor.cutAfter_regionsIn
#axiomsClean Scale.Unroll.cutIn_regionsIn
#axiomsClean Scale.Unroll.program_next_scoped
#axiomsClean Scale.scopedCursorsW_initial
#axiomsClean Scale.Nested.threadLaunchAt_step_scoped
#axiomsClean Scale.Nested.dl135StepScoped
#axiomsClean Scale.Nested.dl135StepScoped_run
#axiomsClean VeriTile.Tests.TileScaleStepScoped.k22GenLaunch_step_scoped
#axiomsClean VeriTile.Tests.TileScaleStepScoped.k22GenLaunch_run_scoped
#axiomsClean VeriTile.Tests.TileScaleStepScoped.k22Quoted_step_scoped
#axiomsClean VeriTile.Tests.TileScaleStepScoped.k22_fire_keeps_scoped
#axiomsClean VeriTile.Tests.TileScaleStepScoped.atomAdd_cut_keeps_scoped

end VeriTile.Tests.TileScaleStepScoped
