import VeriTile.TileLang.DSL.ArmBindings
import VeriTile.TileLang.Exec.Stmt

/-! Execution of a specialized launch in a fixed CTA order (#2594).
By default, buffers are named by the source as in Program.evalExprThread.
An explicit storage map binds a benchmark's memory labels consistently for
globals and allocations. Equal labels in one address space alias. The caller
must justify its choice of distinct buffers in any separation argument.
A caller that needs another order must establish independence separately. -/
namespace VeriTile.TileLang
open Lean VeriTile.Dist
open VeriTile.Triton (RoundingModel)

namespace Exec

structure Launch where
  grid : List Nat
  binders : List Name
  tensors : List (Name × Expr.Scalar)
  allocs : List Allocation
  body : List Statement

private def tensorsAt (storage : Name → String) (rank : Rank) (params : List Parameter) (pre : List Statement) :
    Except String (List (Name × Expr.Scalar)) := do
  unless pre.all (fun
    | .annotate .. | .assign (.variable _) (.call `T.empty _) => true
    | _ => false) do throw "specialize the kernel prelude first"
  let decls ← Params.readPrelude {} pre
  let inputs ← params.mapM fun
    | .tensor n sh ty => pure (n, sh, ty)
    | .required n => do
      let some (sh,ty) := decls.annotations.lookup n | throw s!"missing tensor declaration {n}"
      pure (n,sh,ty)
    | _ => throw "specialize kernel parameters first"
  let inferred := params.filterMap fun | .required n => some n | _ => none
  unless decls.annotations.length == inferred.length do throw "extra tensor declaration"
  (inputs ++ decls.created).mapM fun (n, sh, ty) => do
    return (n, .region (← region ⟨.global rank, ⟨storage n⟩, 0⟩ sh ty))

/-- Read either an eager kernel or a specialized factory with a single prim_func.
Macro expansion and static specialization precede this entry. -/
def prepare (p : Program) (rank : Rank) (storage : Name → String := fun n => n.toString) : Except String Launch := do
  unless p.accepted do throw "program outside the admitted syntax"
  let (params, pre, body) ← match p.definition with
    | .direct f => do
      let pre := Params.preludeOf f.body
      let [.kernel _ _ body, .ret _] := f.body.drop pre.length | throw "expected one eager launch"
      pure (f.params, pre, body)
    | .factory f [] prim _ => do
      unless f.params.isEmpty && f.body.isEmpty do throw "specialize the kernel factory first"
      let [.kernel _ _ body] := prim.body | throw "specialize the prim_func prelude first"
      pure (prim.params, [], body)
    | _ => throw "expand macros first"
  let ctx ← p.kernelContext
  let grid ← ctx.grid.mapM fun v => do
    let n ← match v with
      | .integer n => pure n
      | dim@(.call `T.ceildiv _) => staticDim dim
      | _ => throw "grid needs specialization"
    unless 0 < n && n ≤ 2^31 do throw "invalid grid extent"
    return n
  unless ctx.threads.all (fun | .integer n => n > 0 | _ => false) do
    throw "expected positive specialized thread extents"
  let tensors ← tensorsAt storage rank params pre
  unless (tensors.map Prod.fst ++ ctx.binders).Nodup do throw "duplicate tensor or grid binder"
  Scale.checkArmBindings (tensors.map Prod.fst ++ ctx.binders) body
  return ⟨grid, ctx.binders, tensors, ← p.allocations, body⟩

private noncomputable def runCta (mode : Mode) (R : RoundingModel) (support : Ops.GemmSupport)
    (l : Launch) (cta : Cta) (s : DistState)
    (storage : Name → String := fun n => n.toString) : Except String DistState := do
  unless cta.rank < s.numRanks && cta.pid.length == l.grid.length &&
      (cta.pid.zip l.grid).all (fun (i,n) => i < n) do throw "CTA outside launch"
  let coords := l.binders.zip (cta.pid.map fun i => Expr.Scalar.integer i)
  let init := Expr.Frame.mk s (coords ++ l.tensors) (l.tensors.map Prod.fst ++ l.binders) (some (.real R))
  return (← execStmts ⟨mode, R, support, l.allocs, cta, storage, []⟩ init l.body).memory

end Exec

/-- Execute one in-grid CTA. This is a local reference, without a communication schedule. -/
noncomputable def Program.execCta (p : Program) (R : RoundingModel) (support : Ops.GemmSupport)
    (cta : Cta) (s : DistState)
    (storage : Name → String := fun n => n.toString) : Except String DistState := do
  Exec.runCta p.mode R support (← Exec.prepare p cta.rank storage) cta s storage

/-- Visit all CTAs of one rank once in row-major order. This does not assert
grid-order independence or physical scheduling. -/
noncomputable def Program.execGrid (p : Program) (R : RoundingModel) (support : Ops.GemmSupport)
    (rank : Rank) (s : DistState)
    (storage : Name → String := fun n => n.toString) : Except String DistState := do
  let l ← Exec.prepare p rank storage
  (Expr.indices l.grid).foldlM (fun mem pid => Exec.runCta p.mode R support l ⟨rank,pid⟩ mem storage) s

end VeriTile.TileLang
