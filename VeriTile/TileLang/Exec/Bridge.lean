import VeriTile.TileLang.Exec.Cta
import VeriTile.TileLang.Parallel

/-! Connection between the executable local semantics and S3/A5 (#2594).
The caller provides sound iteration footprints. No disjointness is inferred
from the presence of T.Parallel in the source. -/
namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist

def memoryOf (r : Except String Expr.Frame) : Option DistState :=
  r.toOption.map (·.memory)

theorem execStmts_fold (ctx : Context) (f : Expr.Frame) (code : List Statement) :
    execStmts ctx f code = code.foldlM (execStmt ctx) f := by
  induction code generalizing f with
  | nil => rfl
  | cons s ss ih =>
    rw [execStmts, List.foldlM_cons]
    simp only [ih]

/-- A bound local call runs exactly the A5 contract's S3 segment, including
failure of its precondition. -/
theorem invoke_segment (ctx : Context) (f : Expr.Frame) (n : Name) (args : List Argument)
    (k : Ops.Contract) (h : contractFor ctx f (.invoke n args) = .ok k) :
    memoryOf (execStmt ctx f (.invoke n args)) = k.segment.run f.memory := by
  rw [execStmt]
  simp only [h, bind, Except.bind]
  change _ = k.run f.memory
  cases he : k.run f.memory <;> rfl

/-- Once the source call is bound, invoking it agrees with A5.1 row 286,
including a missing builder, a rejected operand or a false precondition. -/
theorem invoke_run (ctx : Context) (f : Expr.Frame) (n : Name) (args : List Argument)
    (call : TileOpCall) (h : (Statement.invoke n args).tileOpAt ctx.mode = .ok call) :
    memoryOf (execStmt ctx f (.invoke n args)) =
      call.run (Ops.libraryAt ctx.mode ctx.support ctx.rounding) (.cta ctx.cta) f.names f.memory := by
  rw [execStmt, contractFor, h, TileOpCall.run]
  cases get : Ops.libraryAt ctx.mode ctx.support ctx.rounding call.contract with
  | none => simp only [bind, Except.bind, get]; rfl
  | some build =>
    simp only [bind, Except.bind, get]
    cases make : build (.cta ctx.cta) f.names call with
    | error => rfl
    | ok k =>
      dsimp only
      cases k.run f.memory <;> rfl

theorem invoke_rejected (ctx : Context) (f : Expr.Frame) (n : Name) (args : List Argument)
    (e : String) (h : contractFor ctx f (.invoke n args) = .error e) :
    execStmt ctx f (.invoke n args) = .error e := by
  rw [execStmt, h]
  rfl

theorem execStmt_loop (ctx : Context) (f : Expr.Frame) (bs : List Name)
    (iter : Name) (args : List Argument) (code : List Statement) (l : LoopForm)
    (h : (Statement.loop bs iter args code).loopForm = .ok l) :
    execStmt ctx f (.loop bs iter args code) = runLoop (execStmts ctx · code) f l := by
  rw [execStmt, h]
  rfl

/-- Execute a point with lexical bindings from the enclosing frame.
The iteration changes only the memory handed to the next point. -/
def pointRun (body : Expr.Frame → Except String Expr.Frame) (bs : List Name)
    (outer : Expr.Frame) (idx : List Nat) (σ : DistState) : Option DistState :=
  memoryOf (iteration body { outer with memory := σ }
    (bs.zip (idx.map fun i => Expr.Scalar.integer i)))

theorem runParallel_segments (body : Expr.Frame → Except String Expr.Frame) (bs : List Name)
    (f : Expr.Frame) (it : List Nat → Segment) (points : List (List Nat))
    (h : ∀ i ∈ points, ∀ σ, (it i).run σ = pointRun body bs f i σ) (σ : DistState) :
    memoryOf (runParallel body bs { f with memory := σ } points) =
    Parallel.runAll (points.map it) σ := by
  induction points generalizing σ with
  | nil => rfl
  | cons i is ih =>
    rw [List.map_cons, Parallel.runAll, h i (by simp)]
    simp only [runParallel, List.foldlM_cons, pointRun, iteration]
    cases e : body _ with
    | error _ => rfl
    | ok r => exact ih (fun j hj => h j (by simp [hj])) r.memory

/-- With an A5.7 obligation on the actual point semantics, any permutation
has the same memory observation (including failure) as row-major execution. -/
theorem runParallel_perm (body : Expr.Frame → Except String Expr.Frame) (bs : List Name)
    (f : Expr.Frame) (it : List Nat → Segment) (points order : List (List Nat))
    (h : ∀ i ∈ points, ∀ σ, (it i).run σ = pointRun body bs f i σ)
    (sound : Parallel.Obligation it points f.memory) (perm : order.Perm points) :
    memoryOf (runParallel body bs f order) = memoryOf (runParallel body bs f points) := by
  exact (runParallel_segments body bs f it order
    (fun i hi => h i (perm.subset hi)) f.memory).trans
      ((Parallel.runAll_perm sound perm).trans (runParallel_segments body bs f it points h f.memory).symm)

end VeriTile.TileLang.Exec
