import VeriTile.TileLang.Exec.Library
import VeriTile.TileLang.DSL.Loops

/-! Local execution of a specialized CTA body (#2594). A parallel loop
uses row-major order here. Changing that order requires the A5.7 obligation. -/
namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist
open VeriTile.Triton (RoundingModel TileDType)

structure Context where
  mode : Mode
  rounding : RoundingModel
  support : Ops.GemmSupport
  allocs : List Allocation
  cta : Cta
  /-- Region labels in the caller's memory. The default is Allocation.addr's convention. -/
  storage : Name → String := fun n => n.toString

/-- A concrete tensor declaration including uint32 word storage for the Scale cursor. -/
def region (base : Addr) (shape ty : Value) : Except String Expr.Region := do
  let ns ← match shape with
    | .list xs | .tuple xs => xs.mapM fun
        | .integer n => pure n
        | _ => throw "shape needs specialization"
    | _ => throw "expected a tensor shape"
  let (dtype, int64) ← match ty with
    | .ident `T.uint32 | .string "uint32" => pure (TileDType.nat, false)
    | .ident `T.int32 => pure (TileDType.int, false)
    | .ident `T.int64 => pure (.int, true)
    | .ident `T.bool => pure (.bool, false)
    | .ident `T.float32 => pure (.fp32, false)
    | .ident `T.float16 => pure (.fp16, false)
    | .ident `T.bfloat16 => pure (.bf16, false)
    | _ => throw "unsupported tensor dtype"
  return ⟨base, Expr.denseAxes ns, dtype, int64⟩

/-- CTA execution defaults to thread zero. Thread execution passes the CTA-linear index. -/
def allocate (storage : Name → String) (cta : Cta) (f : Expr.Frame) (a : Allocation) (tid : Option Nat := none) : Except String Expr.Frame := do
  let (shape, dtype) ← match a.form with
    | .shared sh ty | .fragment sh ty | .local sh ty => pure (sh, ty)
    | .var (.string "int32") none | .var (.ident `T.int32) none =>
      if tid.isSome then pure (.list [.integer 1], .ident `T.int32)
      else throw "expected a shaped element allocation"
    | _ => throw "expected a shaped element allocation"
  let r ← region { a.addr cta (tid.getD 0) 0 with region := ⟨storage a.name⟩ } shape dtype
  return { f with names := (a.name, .region r) :: f.names, fixed := a.name :: f.fixed }

/-- Shared with the segment bridge. Failure to build is distinct from a failed precondition. -/
noncomputable def contractFor (ctx : Context) (f : Expr.Frame) (s : Statement)
    (agent : Agent := .cta ctx.cta) : Except String Ops.Contract := do
  let call ← s.tileOpAt ctx.mode
  let some build := Ops.libraryAt ctx.mode ctx.support ctx.rounding call.contract
    | throw s!"no local contract for {call.contract}"
  build agent f.names call

/-- Static launch and loop dimensions share the parameter checker's int32
intermediate and divisor checks. -/
def staticDim (v : Value) : Except String Nat := do
  let .static n ← Params.dim [] v | throw "dimension needs specialization"
  return n

private def intBound (f : Expr.Frame) (v : Value) : Except String Int := do
  if let .call `T.ceildiv _ := v then return (← staticDim v)
  let .integer i ← Expr.eval f v | throw "expected a signed int32 loop bound"
  return i

/-- One logical iteration. The loop owns its binders and scalar temporaries.
As in the layernorm and fusedmoe interpreters, only memory escapes. -/
def iteration (body : Expr.Frame → Except String Expr.Frame) (f : Expr.Frame)
    (bindings : List (Name × Expr.Scalar)) : Except String Expr.Frame := do
  let after ← body { f with names := bindings ++ f.names, fixed := bindings.map Prod.fst ++ f.fixed }
  return { f with memory := after.memory }

def runParallel (body : Expr.Frame → Except String Expr.Frame) (binders : List Name)
    (f : Expr.Frame) (points : List (List Nat)) : Except String Expr.Frame :=
  points.foldlM (fun acc point =>
    iteration body acc (binders.zip (point.map fun i => Expr.Scalar.integer i))) f

private def runSerial (body : Expr.Frame → Except String Expr.Frame)
    (f : Expr.Frame) (r : LoopRange) : Except String Expr.Frame := do
  let lo ← intBound f r.start
  let hi ← intBound f r.stop
  let step ← intBound f r.step
  if step == 0 then throw "zero loop step"
  let distance := (if step > 0 then hi - lo else lo - hi).toNat
  let count := (distance + step.natAbs - 1) / step.natAbs
  (List.range count).foldlM (fun acc (k : Nat) =>
    iteration body acc [(r.binder, .integer (lo + step * k))]) f

def runLoop (body : Expr.Frame → Except String Expr.Frame)
    (f : Expr.Frame) (loop : LoopForm) : Except String Expr.Frame := do
  let bs := loop.ranges.map (·.binder)
  unless bs.Nodup && bs.all (fun b => !f.fixed.contains b) do throw "duplicate or shadowed loop binder"
  match loop.schedule with
  | .parallel =>
    let ns ← loop.ranges.mapM fun r => do
      let stop ← intBound f r.stop
      if stop < 0 then throw "negative parallel extent"
      return stop.toNat
    runParallel body bs f (Expr.indices ns)
  | .serial | .pipelined _ =>
    if let .pipelined stages := loop.schedule then
      if (← intBound f stages) < 0 then throw "negative pipeline depth"
    let [r] := loop.ranges | throw "expected one serial range"
    runSerial body f r
  | _ => throw "unsupported loop schedule"

/-- UNSIGNED (#2637). Check the source shape once, before evaluating either bound. -/
def counterShape (cond : Value) (code : List Statement) : Except String (Name × Value) := do
  let .binary .lt (.ident i) bound := cond | throw "expected a counter while loop"
  let unitStep := match code.getLast? with
    | some (.update (.variable j) .add (.integer 1)) => i == j
    | some (.assign (.variable j) (.binary .add (.ident k) (.integer 1))) => i == j && j == k
    | _ => false
  unless unitStep && !(Params.writtenList code.dropLast).contains i do
    throw "expected a final unit counter increment"
  match bound with
  | .integer _ => pure ()
  | .ident n => if (Params.writtenList code).contains n then throw "while bound is reassigned"
  | _ => throw "expected a stable while bound"
  return (i, bound)

/-- UNSIGNED (#2637). Counter and limit in the current frame. -/
def counterBounds (i : Name) (bound : Value) (f : Expr.Frame) : Except String (Int × Int) := do
  return (← intBound f (.ident i), ← intBound f bound)

/-- UNSIGNED (#2637). Check the actual increment and the stability of the limit. -/
def checkCounter (i : Name) (bound : Value) (start : Int × Int) (k : Nat)
    (f : Expr.Frame) : Except String Unit := do
  let now ← counterBounds i bound f
  unless now.1 == start.1 + k + 1 && now.2 == start.2 do
    throw "counter or bound changed unexpectedly"

/-- Local while loops use an int32 counter, a stable bound and a final unit
increment. Check the actual counter and bound after each step. There is no
user-supplied fuel and no fallback for polling or communication. -/
def runCounter (body : Expr.Frame → Except String Expr.Frame) (f : Expr.Frame)
    (cond : Value) (code : List Statement) : Except String Expr.Frame := do
  let (i, bound) ← counterShape cond code
  let start ← counterBounds i bound f
  (List.range (start.2 - start.1).toNat).foldlM (fun acc k => do
    let out ← body acc
    checkCounter i bound start k out
    return out) f

mutual
noncomputable def execStmt (ctx : Context) (f : Expr.Frame) : Statement → Except String Expr.Frame
  | s@(.assign (.variable n) (.call _ _)) =>
    match ctx.allocs.find? (·.name == n) with
    | some a => allocate ctx.storage ctx.cta f a
    | none => Expr.step f s
  | s@(.invoke ..) => do
    let k ← contractFor ctx f s
    let some m := k.run f.memory | throw "tile contract precondition failed"
    return { f with memory := m }
  | s@(.loop _ _ _ code) => do runLoop (execStmts ctx · code) f (← s.loopForm)
  | .branch cond yes no => do
    let .boolean b ← Expr.eval f cond | throw "expected a boolean condition"
    if b then execStmts ctx f yes else execStmts ctx f no
  | .whileLoop cond code => runCounter (execStmts ctx · code) f cond code
  | s => Expr.step f s

noncomputable def execStmts (ctx : Context) (f : Expr.Frame) : List Statement → Except String Expr.Frame
  | [] => .ok f
  | s :: ss => do execStmts ctx (← execStmt ctx f s) ss
end

end VeriTile.TileLang.Exec
