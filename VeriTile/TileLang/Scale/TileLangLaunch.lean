import VeriTile.TileLang.Scale.ThreadLaunch
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2659). Single-rank entry for bound TileLang programs.
The TileLang admission check runs before the common TileScale path. The caller
supplies the S4 environment, global storage names and arithmetic.
Preparation alone does not establish execution of the body. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist
open VeriTile.Triton (RoundingModel)

/-- Assign exactly the threads selected by the grid, thread extents and warp.
The launch has one rank and passes no peer mappings to ScaleArgs. -/
private def localThreads (k : Exec.Launch) (dims : List Nat) (R : RoundingModel)
    (sup : Ops.GemmSupport) : Agent → Option ScaleArgs
  | .thread c w t => do
    let xyz ← (ScaleArgs.coordOfLinear dims t).toOption
    let args ← (ScaleArgs.fromLaunch k 0 1 c dims xyz (fun _ => Bool.false)
      (rounding := R) (support := sup)).toOption
    guard (args.warpIdx == w)
    return args
  | _ => none

/-- Entry for bound TileScale programs on the local subset. Check geometry
before dispatching the original body to the per-thread entry. -/
noncomputable def localScaleLaunch (p : Program) (env : Dist.Launch Unit)
    (σ : DistState) (fl : Expr.Floats) (sup : Ops.GemmSupport)
    (storage : Name → String := fun n => n.toString) :
    Except String (Dist.Launch (Except String Cursor)) := do
  unless p.mode == .tileScale do throw "expected TileScale"
  unless σ.numRanks == 1 do throw "expected a single rank"
  let k ← Exec.prepare p 0 storage
  let dims ← (← p.kernelContext).threads.mapM fun
    | .integer n => pure n
    | _ => throw "specialize thread extents"
  let origin := List.replicate k.grid.length 0
  let _ ← ScaleArgs.fromLaunch k 0 1 ⟨0, origin⟩ dims [0, 0, 0] (fun _ => Bool.false)
    (rounding := fl.rounding) (support := sup)
  return threadLaunch env σ (localThreads k dims fl.rounding sup) k.body [] (some fl)

/-- Check the bound TileLang quotation before using the TileScale launch path.
There is no separate lowering of statements. -/
noncomputable def tileLangLaunch (p : Program) (env : Dist.Launch Unit)
    (σ : DistState) (fl : Expr.Floats) (sup : Ops.GemmSupport)
    (storage : Name → String := fun n => n.toString) :
    Except String (Dist.Launch (Except String Cursor)) := do
  unless p.mode == .tileLang do throw "expected TileLang"
  let _ ← Exec.prepare p 0 storage
  localScaleLaunch {p with mode := .tileScale} env σ fl sup storage

theorem common_launch (p : Program) (env : Dist.Launch Unit) (σ : DistState)
    (fl : Expr.Floats) (sup : Ops.GemmSupport) (storage : Name → String) {k : Exec.Launch}
    (mode : p.mode = .tileLang) (admit : Exec.prepare p 0 storage = .ok k) :
    tileLangLaunch p env σ fl sup storage =
      localScaleLaunch {p with mode := .tileScale} env σ fl sup storage := by
  simp [tileLangLaunch, mode, admit, Bind.bind, Except.bind]
  rfl

#axiomsClean common_launch
end VeriTile.TileLang.Scale
