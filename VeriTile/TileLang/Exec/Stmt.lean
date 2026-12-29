import Mathlib.Tactic.Eqns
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
  /-- #2804. The factory captures the pin reads as Python ints (`captures`), the only names an
  allocation extent may use. No grid, thread or loop binder, body scalar, `prim_func` parameter
  or `T.dynamic` name: at the pin each of these is a `tir.Var`. -/
  consts : List (Name × Expr.Scalar) := []
  /-- #2804 (K28 gap 2, option (c)). State-dependent value oracle applied to `T.alloc_local`
  (`AllocForm.local`) allocations when `allocate` / `allocFx` runs. Overwriting every cell of the
  allocated `.local` region with `localAllocOracle masked p` (where `masked` restricts the incoming
  state to the region's cells) models fresh values, iteration-varying values, and stale values of
  the same buffer only; values left by another buffer, and different values for two iterations with
  equal region contents, are not modeled. -/
  localAllocOracle : DistState → Addr → VeriTile.Triton.MemCell := fun _ _ => .of .int 0

/-- #2804. The factory captures of `p` under `args`: the `σ` of `Program.bind` (the factory's
parameters and straight-line prelude), keeping each value that folds to an integer as CPython
folds it. TVMScript reads these names as the Python ints they hold (TileLang/tvm `23bce012`
`python/tvm/script/parser/core/utils.py` L49–66). A direct kernel has none. `Program.bind` runs
first, so a program that rebinds or writes a capture in its body (where the pin's extent would be
the body's value) and arguments it does not declare are refused. -/
def captures (p : Program) (args : Bindings) : Except String (List (Name × Expr.Scalar)) := do
  let _ ← p.bind args
  let .factory f _ _ _ := p.definition | return []
  let (σ, _) ← Params.prelude (← Params.outer args f.params) f.body
  return σ.filterMap fun (n, v) => match Params.evalStatic v with
    | .ok (.int c) => some (n, .integer c)
    | _ => none

/-- A concrete tensor declaration including uint32 word storage for the Scale cursor.
An extent that names a non-negative integer of `consts`, the launch's factory captures
(`Context.consts`), is that integer (#2804, K22 `DL:88`, `DL:119`, `DL:128`). A dtype
string is the `T.<dtype>` of the same name, as `T.alloc_buffer` takes it (`ir_builder/tir/ir.py`
L472–474; TileScale `9ba8a605` `tilelang/language/allocate.py` L40–69). -/
def region (base : Addr) (shape ty : Value) (consts : List (Name × Expr.Scalar) := []) :
    Except String Expr.Region := do
  let ns ← match shape with
    | .list xs | .tuple xs => xs.mapM fun
        | .integer n => pure n
        -- shortcut: one sum of two bound constants (`S + N`); fold deeper sums when a source needs them.
        | .binary .add (.integer m) (.integer n) => pure (m + n)
        | .ident n => match consts.lookup n with
          | some (.integer (.ofNat k)) => pure k
          | _ => throw "shape needs specialization"
        | _ => throw "shape needs specialization"
    | _ => throw "expected a tensor shape"
  let (dtype, int64) ← match ty with
    | .ident `T.uint32 | .string "uint32" => pure (TileDType.nat, false)
    | .ident `T.int32 | .string "int32" => pure (TileDType.int, false)
    | .ident `T.int64 | .string "int64" => pure (.int, true)
    | .ident `T.bool | .string "bool" => pure (.bool, false)
    | .ident `T.float32 | .string "float32" => pure (.fp32, false)
    | .ident `T.float16 | .string "float16" => pure (.fp16, false)
    | .ident `T.bfloat16 | .string "bfloat16" => pure (.bf16, false)
    | _ => throw "unsupported tensor dtype"
  return ⟨base, Expr.denseAxes ns, dtype, int64⟩

/-- #2804 (K28 `DC:305`, option 2(a)). The factory string captures of `p` under `args`: the `σ` of
`Program.bind` (the factory's parameters, including defaults such as `dtype="bfloat16"`, and
straight-line prelude), keeping each binding whose substituted value is a string literal.
A direct kernel has none. `Program.bind` runs first, so rebinding a capture in the body or passing
an undeclared argument is refused just as in `captures`. -/
def dtypeCaptures (p : Program) (args : Bindings) : Except String (List (Name × String)) := do
  let _ ← p.bind args
  let .factory f _ _ _ := p.definition | return []
  let (σ, _) ← Params.prelude (← Params.outer args f.params) f.body
  return σ.filterMap fun (n, v) => match v with
    | .string s => some (n, s)
    | _ => none

/-- #2804 (K28 `DC:305`, option 2(a)). Additive wrapper over `Exec.region` that resolves a
factory-parameter dtype name (`Value.ident n`) via `dtypes` (`dtypeCaptures`) before delegating
to `Exec.region`. Leaves `Exec.Context`, `Exec.allocFx`, `Exec.allocate`, `Exec.region`, and
`Exec.captures` untouched; an unknown or unbound dtype name still refuses with
`"unsupported tensor dtype"`. -/
def regionWithDtypes (base : Addr) (shape ty : Value)
    (consts : List (Name × Expr.Scalar) := [])
    (dtypes : List (Name × String) := []) : Except String Expr.Region :=
  match ty with
  | .ident n => match dtypes.lookup n with
    | some s => region base shape (.string s) consts
    | none => region base shape ty consts
  | _ => region base shape ty consts

/-- With no dtype captures, `regionWithDtypes` is `region`. -/
theorem regionWithDtypes_nil (base : Addr) (shape ty : Value)
    (consts : List (Name × Expr.Scalar)) :
    regionWithDtypes base shape ty consts [] = region base shape ty consts := by
  cases ty <;> rfl

/-- Total element count of a dense `Expr.Region` (`∏ axis.extent`). -/
def regionSize (r : Expr.Region) : Nat :=
  (r.axes.map (·.extent)).foldl (· * ·) 1

/-- The set of S1 addresses covered by a dense `Expr.Region`. -/
def regionCells (r : Expr.Region) : Set Addr :=
  { p | p.space = r.base.space ∧ p.region = r.base.region ∧
        r.base.offset ≤ p.offset ∧ p.offset < r.base.offset + regionSize r }

/-- #2804 (K28 gap 2, option (c)). Overwrite every cell of `r` (`0 .. regionSize r - 1`) with
`oracle masked p` via `DistState.putCell`, where `masked` restricts `σ` to the cells of `r`
(keeping `σ.cell q` inside `regionCells r`, `.of .int 0` outside, and canonical fixed metadata).
Quantifying over `oracle : DistState → Addr → MemCell` covers fresh arbitrary values
(`fun _ p => g p`), iteration-varying values, and stale values of the same buffer
(`fun σ p => σ.cell p`) while keeping `allocFx`'s read footprint contained in `regionCells r`;
values left by another buffer, and different values for two iterations with equal region contents,
are not modeled. -/
def havocLocalRegion (r : Expr.Region) (oracle : DistState → Addr → VeriTile.Triton.MemCell)
    (σ : DistState) : DistState :=
  let n := regionSize r
  let masked : DistState :=
    { numRanks := 0
      cell := fun q =>
        if (q.space == r.base.space) && (q.region == r.base.region) &&
           decide (r.base.offset ≤ q.offset ∧ q.offset < r.base.offset + n)
        then σ.cell q
        else VeriTile.Triton.MemCell.of .int (0 : Int)
      context := fun _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 0⟩ }
  (List.range n).foldl
    (fun s k => let p := { r.base with offset := r.base.offset + k }; s.putCell p (oracle masked p))
    σ

/-- CTA execution defaults to thread zero. Thread execution passes the CTA-linear index.
When `havocLocal` is true (the default, used by `T.alloc_local` statements), `.local` allocations
overwrite every cell of their allocated region with `havocLocalRegion r localOracle f.memory`,
modeling fresh values, iteration-varying values, and stale values of the same buffer only (values
left by another buffer, and different values for two iterations with equal region contents, are
not modeled). -/
def allocate (storage : Name → String) (cta : Cta) (f : Expr.Frame) (a : Allocation) (tid : Option Nat := none)
    (consts : List (Name × Expr.Scalar) := [])
    (localOracle : DistState → Addr → VeriTile.Triton.MemCell := fun _ _ => .of .int 0)
    (havocLocal : Bool := Bool.true) : Except String Expr.Frame := do
  let (shape, dtype) ← match a.form with
    | .shared sh ty | .fragment sh ty | .local sh ty => pure (sh, ty)
    | .var (.string "int32") none | .var (.ident `T.int32) none =>
      if tid.isSome then pure (.list [.integer 1], .ident `T.int32)
      else throw "expected a shaped element allocation"
    | _ => throw "expected a shaped element allocation"
  let r ← region { a.addr cta (tid.getD 0) 0 with region := ⟨storage a.name⟩ } shape dtype consts
  let mem' := match a.form with
    | .local _ _ => if havocLocal then havocLocalRegion r localOracle f.memory else f.memory
    | _ => f.memory
  return { f with memory := mem', names := (a.name, .region r) :: f.names, fixed := a.name :: f.fixed }

/-- Shared with the segment bridge. Failure to build is distinct from a failed precondition.
The library defaults to the executor's `libraryAt` (F10b, #2804). -/
noncomputable def contractFor (ctx : Context) (f : Expr.Frame) (s : Statement)
    (agent : Agent := .cta ctx.cta)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    Except String Ops.Contract := do
  let call ← s.tileOpAt ctx.mode
  let some build := lib call.contract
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

/-- Specializing the source determines how to read allocation shapes, tile
operands and loop bounds. Both clients traverse the same statement tree,
including branch selection and propagation of the first error. -/
structure Runtime (F : Type) where
  frame : F → Expr.Frame
  branchError : String := "expected a boolean condition"
  leaf : F → Statement → Except String F
  loop : F → Statement → (F → Except String F) → Except String F
  counter : F → Value → List Statement → (F → Except String F) → Except String F

mutual
noncomputable def Runtime.runStmt {F : Type} (r : Runtime F) (f : F) : Statement → Except String F
  | s@(.loop _ _ _ code) => r.loop f s (r.runStmts · code)
  | .branch cond yes no => do
    let .boolean b ← Expr.eval (r.frame f) cond | throw r.branchError
    if b then r.runStmts f yes else r.runStmts f no
  | .whileLoop cond code => r.counter f cond code (r.runStmts · code)
  | s => r.leaf f s

noncomputable def Runtime.runStmts {F : Type} (r : Runtime F) (f : F) : List Statement → Except String F
  | [] => .ok f
  | s :: ss => do r.runStmts (← r.runStmt f s) ss
end

/-- A failed signed operator leaves no successor frame. The caller supplies
the diagnostic so factory-specific errors survive specialization. -/
noncomputable def applyContract (f : Expr.Frame) (k : Ops.Contract) (failure : String) :
    Except String Expr.Frame := do
  let some m := k.run f.memory | throw failure
  return { f with memory := m }

private noncomputable def localLeaf (ctx : Context) (f : Expr.Frame) :
    Statement → Except String Expr.Frame
  | s@(.assign (.variable n) (.call callee _)) =>
    match ctx.allocs.find? (·.name == n) with
    | some a => allocate ctx.storage ctx.cta f a (consts := ctx.consts)
        (localOracle := ctx.localAllocOracle) (havocLocal := callee == `T.alloc_local)
    | none => Expr.step f s
  | s@(.invoke ..) => do
    let k ← contractFor ctx f s
    applyContract f k "tile contract precondition failed"
  | s => Expr.step f s

noncomputable def localRuntime (ctx : Context) : Runtime Expr.Frame where
  frame := id
  leaf := localLeaf ctx
  loop f s body := do runLoop body f (← s.loopForm)
  counter f cond code body := runCounter body f cond code

noncomputable def execStmt (ctx : Context) := (localRuntime ctx).runStmt
noncomputable def execStmts (ctx : Context) := (localRuntime ctx).runStmts

theorem execStmts_nil (ctx : Context) (f : Expr.Frame) : execStmts ctx f [] = .ok f := by
  unfold execStmts
  rw [Runtime.runStmts]

theorem execStmts_cons (ctx : Context) (f : Expr.Frame) (s : Statement) (ss : List Statement) :
    execStmts ctx f (s :: ss) = (do execStmts ctx (← execStmt ctx f s) ss) := by
  unfold execStmts execStmt
  rw [Runtime.runStmts]

attribute [eqns execStmts_nil execStmts_cons] execStmts

theorem execStmt_invoke (ctx : Context) (f : Expr.Frame) (n : Name) (args : List Argument) :
    execStmt ctx f (.invoke n args) = (do
      let k ← contractFor ctx f (.invoke n args)
      let some m := k.run f.memory | throw "tile contract precondition failed"
      return { f with memory := m }) := by
  unfold execStmt
  rw [Runtime.runStmt] <;> try (intros; contradiction)
  rfl

theorem execStmt_assign (ctx : Context) (f : Expr.Frame) (dst : Place) (v : Value) :
    execStmt ctx f (.assign dst v) =
      (match dst, v with
       | .variable n, .call callee _ =>
         match ctx.allocs.find? (·.name == n) with
         | some a => allocate ctx.storage ctx.cta f a (consts := ctx.consts)
             (localOracle := ctx.localAllocOracle) (havocLocal := callee == `T.alloc_local)
         | none => Expr.step f (.assign dst v)
       | _, _ => Expr.step f (.assign dst v)) := by
  unfold execStmt
  rw [Runtime.runStmt] <;> try (intros; contradiction)
  cases dst <;> cases v <;> rfl

theorem execStmt_update (ctx : Context) (f : Expr.Frame) (dst op v) :
    execStmt ctx f (.update dst op v) = Expr.step f (.update dst op v) := by
  unfold execStmt
  rw [Runtime.runStmt] <;> try (intros; contradiction)
  rfl

theorem execStmt_loopForm (ctx : Context) (f : Expr.Frame) (ns n args code) :
    execStmt ctx f (.loop ns n args code) =
      (do runLoop (execStmts ctx · code) f (← (Statement.loop ns n args code).loopForm)) := by
  unfold execStmt
  rw [Runtime.runStmt]
  rfl

attribute [eqns execStmt_invoke execStmt_assign execStmt_update execStmt_loopForm] execStmt

/-- #2804 P6. In TileScale mode `T.sync_warp()` steps on the executor and leaves the frame as it was
(`Ops.syncWarpContract`). -/
theorem execStmt_sync_warp (ctx : Context) (h : ctx.mode = .tileScale) (f : Expr.Frame) :
    execStmt ctx f (.invoke `T.sync_warp []) = .ok f := by
  rw [execStmt_invoke]
  simp only [contractFor, Statement.tileOpAt, h]
  rfl

end VeriTile.TileLang.Exec
