import VeriTile.TileLang.Scale.Args
import VeriTile.TileLang.Scale.Cursor

/-! UNSIGNED (#2648). Per-thread entry for a specialized TileScale body. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

def ScaleArgs.worker (args : ScaleArgs) : Worker :=
  ⟨args.execContext, some (args.warpIdx, args.linearThreadIdx)⟩

@[simp] theorem ScaleArgs.worker_agent (args : ScaleArgs) :
    args.worker.agent = args.threadAgent := rfl

/- Only query dimensions evaluable without bindings can be specialized.
In particular no tensor or local variable can supply a stale launch-time value. -/
private def queryFrame : Expr.Frame := ⟨.single default, [], [], none⟩

private def lowerPlace (a : ScaleArgs) : Place → Except String Place
  | .index b cs => do return .index b (← lowerScaleQueriesIndices a queryFrame cs)
  | p => .ok p

mutual
private def lowerStmt (a : ScaleArgs) : Statement → Except String Statement
  | .assign p v => do return .assign (← lowerPlace a p) (← lowerScaleQueries a queryFrame v)
  | .annotate n s d => do
    return .annotate n (← lowerScaleQueries a queryFrame s) (← lowerScaleQueries a queryFrame d)
  | .update p op v => do return .update (← lowerPlace a p) op (← lowerScaleQueries a queryFrame v)
  | .invoke n vs => do return .invoke n (← lowerScaleQueriesArgs a queryFrame vs)
  | .ret v => do return .ret (← lowerScaleQueries a queryFrame v)
  | .branch c t e => do
    return .branch (← lowerScaleQueries a queryFrame c) (← lowerBody a t) (← lowerBody a e)
  | .loop bs it vs body => do
    return .loop bs it (← lowerScaleQueriesArgs a queryFrame vs) (← lowerBody a body)
  | .kernel .. => .error "nested kernel in TileScale thread body"
  | .role n body => do return .role (← lowerScaleQueries a queryFrame n) (← lowerBody a body)
  | .assertStatic c m => do return .assertStatic (← lowerScaleQueries a queryFrame c) m
  | .whileLoop c body => do
    return .whileLoop (← lowerScaleQueries a queryFrame c) (← lowerBody a body)
  | .breakLoop => .ok .breakLoop
  | .continueLoop => .ok .continueLoop

private def lowerBody (a : ScaleArgs) : List Statement → Except String (List Statement)
  | [] => .ok []
  | s :: ss => do return (← lowerStmt a s) :: (← lowerBody a ss)
end

/-- The body is already specialized, with the enclosing kernel removed.
Only scalar rank and geometry queries are lowered here. -/
def ScaleArgs.initialCursor (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor := do
  let f ← a.toExecFrame σ floats
  return Cursor.start f (← lowerBody a body) signals

/-- The library defaults to the executor's `libraryAt` (F10b, #2804). -/
noncomputable def ScaleArgs.agentProgram (a : ScaleArgs)
    (lib : Ops.Library := Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    AgentProgram (Except String Cursor) :=
  Cursor.program a.worker a.signalRegion lib

private def blocked (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- The caller supplies the participating threads and the S4 environment.
A bad entry is a blocked PC, never a missing participant. Each thread's library defaults to the
executor's `libraryAt` (F10b, #2804). -/
noncomputable def threadLaunch (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a =>
      Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) where
  program actor := match threads actor with
    | some a => if actor = a.threadAgent then a.agentProgram (lib a) else blocked actor
    | none => blocked actor
  start actor := (threads actor).map fun a =>
    if actor = a.threadAgent then a.initialCursor σ body signals floats
    else .error "TileScale thread identity mismatch"
  symm := env.symm
  reach := env.reach
  gridRank := env.gridRank
  abstractInitial := env.abstractInitial
  roster := env.roster
  cells := env.cells

theorem threadLaunch_start {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (threadLaunch env σ threads body signals floats).start a.threadAgent =
      some (a.initialCursor σ body signals floats) := by
  simp [threadLaunch, h]

theorem threadLaunch_mismatch {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {t : Agent} (h : threads t = some a)
    (ne : t ≠ a.threadAgent) (pc : Except String Cursor) (s : DistState) :
    (((threadLaunch env σ threads body signals floats).program t).segment pc).run s = none := by
  simp [threadLaunch, h, ne, blocked]

theorem threadLaunch_sound {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a) (ha : AllocsScoped a.worker)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunch env σ threads body signals floats).program a.threadAgent).segment pc).FootprintSound := by
  simp only [threadLaunch, h, if_true, ScaleArgs.agentProgram]
  exact Cursor.program_sound ha a.signalRegion pc hs

/-- Every successful segment uses the post-prefix arguments of this very thread. -/
theorem threadLaunch_run {env : Dist.Launch Unit} {σ s t : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (run : (((threadLaunch env σ threads body signals floats).program a.threadAgent).segment pc).run s =
      some t) :
    ∃ p f, pc = .ok p ∧ p.after a.worker s = .ok f ∧ f.memory = t ∧
      p.cutAfter a.worker a.signalRegion f =
        .ok (((threadLaunch env σ threads body signals floats).program a.threadAgent).next pc s) := by
  simp only [threadLaunch, h, if_true, ScaleArgs.agentProgram] at run ⊢
  exact Cursor.program_run run

/-- UNSIGNED (#2804 P11). The barrier-phase name is a lowering name, so `ScaleArgs.valid`
refuses it as a grid binder. -/
theorem phaseName_isLoweringName : isLoweringName SyncCut.phaseName = Bool.true := by decide

/-- UNSIGNED (#2804 P11). **Discharges `K22NoReservedBinder`**: when every participant's
arguments are valid, no participant binds `SyncCut.phaseName` as a grid binder. The conclusion is
the body of `K22NoReservedBinder threads`. -/
theorem noReservedBinder_of_valid {threads : Agent → Option ScaleArgs}
    (hv : ∀ x : ScaleArgs, threads x.threadAgent = some x → x.valid = Bool.true) :
    ∀ x : ScaleArgs, threads x.threadAgent = some x → SyncCut.phaseName ∉ x.binders :=
  fun x hx => ScaleArgs.not_mem_binders_of_reserved ((ScaleArgs.valid_iff x).1 (hv x hx))
    phaseName_isLoweringName

end VeriTile.TileLang.Scale
