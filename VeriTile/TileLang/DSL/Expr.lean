import VeriTile.TileLang.DSL.Alloc
import VeriTile.TileLang.DSL.Accepted

/-! A3.4. Checked scalar operations use the same signed int32 carrier as the
TileLang core lowerer and fail on signed overflow instead of wrapping (#971). Direct element accesses check physical buffer bounds.
Range descriptors are available to region operations. Scalar statements reject
vector-valued loads until their by-value representation is modeled. -/
namespace VeriTile.TileLang
open Lean VeriTile.Dist VeriTile.Triton

namespace Expr

structure Axis where
  extent : Nat
  stride : Nat
  deriving Repr, BEq

/-- Physical storage plus the logical dimensions of this view. -/
structure Region where
  base : Addr
  axes : List Axis
  dtype : TileDType

def denseAxes (shape : List Nat) : List Axis :=
  match shape with
  | [] => []
  | n :: ns => ⟨n, ns.prod⟩ :: denseAxes ns

inductive Scalar where
  | integer (value : Int)
  | boolean (value : Bool)
  | region (view : Region)

structure Frame where
  memory : DistState
  names : List (Name × Scalar)
  fixed : List Name := []

private def integer : Scalar → Except String Int
  | .integer i => .ok i
  | _ => .error "expected signed integer"

private def boolean : Scalar → Except String Bool
  | .boolean b => .ok b
  | _ => .error "expected boolean"

private def narrow (i : Int) := (Int32.ofInt i).toInt

private def int32 (i : Int) : Except String Scalar := do
  unless -2^31 ≤ i && i < 2^31 do throw "signed int32 overflow"
  return .integer i

private def binary (op : Binary) (x y : Scalar) : Except String Scalar := do
  match x, y with
  | .integer a, .integer b =>
    match op with
    | .add => int32 (a+b)
    | .sub => int32 (a-b)
    | .mul => int32 (a*b)
    | .floorDiv | .mod =>
      if b == 0 then throw "integer division by zero"
      let q := if b > 0 then a / b else (-a) / (-b)
      int32 (if op == .floorDiv then q else a-b*q)
    | .xor => return .integer ((Int32.ofInt a ^^^ Int32.ofInt b).toInt)
    | .eq => return .boolean (a == b)
    | .ne => return .boolean (a != b)
    | .lt => return .boolean (a < b)
    | .le => return .boolean (a ≤ b)
    | .gt => return .boolean (a > b)
    | .ge => return .boolean (a ≥ b)
    | .div => throw "ambiguous signed integer division; use floor division"
    | .pow => throw "power is unavailable on signed integer expressions"
    | _ => throw "unsupported operator on signed int32"
  | .boolean a, .boolean b =>
    match op with
    | .eq => return .boolean (a == b)
    | .ne => return .boolean (a != b)
    | _ => throw "unsupported operator on booleans"
  | _, _ => throw "incompatible scalar operands"

inductive Subscript where
  | point (index : Int)
  | range (first last : Option Int)

/-- A range is half-open. Each subsequent subscript uses the original stride
and the extent of the current view, including when the view is empty. -/
def Region.select (v : Region) (subs : List Subscript) : Except String Region := do
  unless subs.length == v.axes.length do throw "index rank differs from region rank"
  let mut offset := v.base.offset
  let mut axes := []
  for (ax, sub) in v.axes.zip subs do
    match sub with
    | .point i =>
      unless 0 ≤ i && i < ax.extent do throw "element index outside region"
      offset := offset + i.toNat * ax.stride
    | .range low high =>
      let i := low.getD 0
      let j := high.getD (Int.ofNat ax.extent)
      unless 0 ≤ i && i ≤ j && j ≤ ax.extent do throw "slice outside region"
      offset := offset + i.toNat * ax.stride
      axes := axes ++ [⟨(j-i).toNat,ax.stride⟩]
  return {v with base := {v.base with offset := offset}, axes := axes}

private def lookupView (f : Frame) (n : Name) : Except String Region :=
  match f.names.lookup n with
  | some (.region r) => .ok r
  | _ => .error s!"unknown buffer {n}"

private def read (f : Frame) (r : Region) : Except String Scalar := do
  unless r.axes.isEmpty do throw "vector-valued slice load is unsupported"
  let cell := f.memory.cell r.base
  match r.dtype with
  | .int =>
    let some i := cell.readAs .int | throw "buffer cell is not an integer"
    return .integer (narrow i)
  | .bool =>
    let some b := cell.readAs .bool | throw "buffer cell is not boolean"
    return .boolean b
  | _ => throw "unsupported buffer element dtype"

mutual
def eval (f : Frame) : Value → Except String Scalar
  | .integer n => do
    unless n < 2^31 do throw "literal outside signed int32"
    return .integer n
  | .boolean b => return .boolean b
  | .ident n => do
    let some v := f.names.lookup n | throw s!"unbound name {n}"
    return v
  | .neg x => do int32 (-(← integer (← eval f x)))
  | .not x => do return .boolean (!(← boolean (← eval f x)))
  | .binary .and x y => do
    if ← boolean (← eval f x) then return .boolean (← boolean (← eval f y)) else return .boolean false
  | .binary .or x y => do
    if ← boolean (← eval f x) then return .boolean true else return .boolean (← boolean (← eval f y))
  | .binary op x y => do binary op (← eval f x) (← eval f y)
  | .conditional yes cond no | .call `T.if_then_else [.pos cond, .pos yes, .pos no] => do
    if ← boolean (← eval f cond) then eval f yes else eval f no
  | .index n indices => do
    let view ← lookupView f n
    read f (← view.select (← subscripts f indices))
  | _ => throw "unsupported scalar expression"
termination_by value => sizeOf value
decreasing_by all_goals decreasing_tactic

def subscripts (f : Frame) : List Index → Except String (List Subscript)
  | [] => return []
  | .atIndex x :: xs => do return .point (← integer (← eval f x)) :: (← subscripts f xs)
  | .slice lo hi :: xs => do
    let i ← match lo with | none => pure none | some x => some <$> (eval f x >>= integer)
    let j ← match hi with | none => pure none | some x => some <$> (eval f x >>= integer)
    return .range i j :: (← subscripts f xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic
end

private def assign (f : Frame) (dst : Place) (v : Scalar) : Except String Frame := do
  match dst with
  | .variable id =>
    if id ∈ f.fixed then throw s!"assignment shadows buffer or launch binder {id}"
    if let .region _ := v then throw "buffer binding is not a scalar assignment"
    if let some old := f.names.lookup id then
      match old, v with
      | .integer _, .integer _ | .boolean _, .boolean _ => pure ()
      | _, _ => throw "scalar assignment changes its dtype"
    return {f with names := (id,v) :: f.names}
  | .index id coords =>
    let view ← lookupView f id
    let dst ← view.select (← subscripts f coords)
    unless dst.axes.isEmpty do throw "element assignment requires a single cell"
    let val ← match dst.dtype, v with
      | .int, .integer i => pure (MemCell.of .int (narrow i))
      | .bool, .boolean b => pure (MemCell.of .bool b)
      | _, _ => throw "buffer store dtype mismatch"
    return {f with memory := f.memory.putCell dst.base val}
  | _ => throw "unpacking is not an element assignment"

/-- Execute one expression statement; an error returns no partially updated frame. -/
def step (f : Frame) : Statement → Except String Frame
  | .assign dst x => do assign f dst (← eval f x)
  | .update dst op x => do
    let old ← match dst with
      | .variable n => eval f (.ident n)
      | .index n cs => eval f (.index n cs)
      | _ => throw "unpacking is not a scalar update"
    assign f dst (← binary op old (← eval f x))
  | _ => throw "expected an assignment in the expression kernel"

private def dims : Value → Except String (List Nat)
  | .list xs | .tuple xs => xs.mapM fun
    | .integer n => pure n
    | _ => throw "shape needs specialization"
  | _ => throw "expected a tensor shape"

private def dtypeOf : Value → Except String TileDType
  | .ident `T.int32 => pure .int
  | .ident `T.bool => pure .bool
  | _ => throw "expected an int32 or bool tensor"

private def globalTensor (rank : Nat) (decl : Name × Value × Value) : Except String (Name × Scalar) := do
  let (n, shape, ty) := decl
  return (n, .region ⟨⟨.global rank, ⟨n.toString⟩, 0⟩, denseAxes (← dims shape), ← dtypeOf ty⟩)

private def parameter (rank : Nat) (declarations : List (Name × (Value × Value)))
    (param : Parameter) : Except String (Name × Scalar) := do
  let (n, shape, ty) ← match param with
    | .tensor n shape ty => pure (n, shape, ty)
    | .required n => do
      let some (sh,ty) := declarations.lookup n | throw s!"missing tensor declaration {n}"
      pure (n,sh,ty)
    | _ => throw "specialize the kernel parameters first"
  globalTensor rank (n, shape, ty)

private def deviceStep (allocs : List Allocation) (cta : Cta) (thread : Nat)
    (f : Frame) (stmt : Statement) : Except String Frame := do
  if let .assign (.variable name) (.call _ _) := stmt then
    if let some a := allocs.find? (·.name == name) then
      let (shape, ty) ← match a.form with
        | .shared sh ty | .fragment sh ty | .local sh ty => pure (sh, ty)
        | _ => throw "expected a shaped element allocation"
      let region := Scalar.region ⟨a.addr cta thread 0, denseAxes (← dims shape), ← dtypeOf ty⟩
      return {f with names := (name, region) :: f.names, fixed := name :: f.fixed}
  step f stmt

end Expr

/-- Execute the scalar and element statements for one physical thread. Tensor
declarations and A3.3 allocations supply the backing addresses. Region bounds
are checked when the source actually loads or stores. The caller chooses an
in-grid CTA and a linear thread index within its declared block. -/
def Program.evalExprThread (p : Program) (cta : Cta) (thread : Nat)
    (s : DistState) : Except String DistState := do
  unless p.mode == .tileLang && p.accepted do throw "program outside the admitted TileLang syntax"
  let .direct proc := p.definition | throw "specialize the kernel factory first"
  let pre := Params.preludeOf proc.body
  let [.kernel _ _ body, .ret (.ident result)] := proc.body.drop pre.length
    | throw "expected a direct expression kernel"
  unless pre.all (fun
    | .annotate .. | .assign (.variable _) (.call `T.empty _) => true
    | _ => false) do
    throw "specialize the expression kernel prelude first"
  let declarations ← Params.readPrelude {} pre
  let decls := declarations.annotations
  unless (declarations.created.lookup result).isSome do
    throw "return requires a tensor created by T.empty"
  let inferred := proc.params.filterMap fun | .required n => some n | _ => none
  unless decls.length == inferred.length && inferred.all (fun n => (decls.lookup n).isSome) do
    throw "tensor declarations do not match kernel parameters"
  let ctx ← p.kernelContext
  let allocs ← p.allocations
  let extents ← ctx.threads.mapM fun
    | .integer n => pure n
    | _ => throw "thread extents need specialization"
  unless thread < extents.prod do throw "thread outside block"
  unless cta.pid.length == ctx.grid.length && cta.rank < s.numRanks do throw "CTA outside launch"
  let params ← proc.params.mapM (Expr.parameter cta.rank decls)
  let outputs ← declarations.created.mapM (Expr.globalTensor cta.rank)
  let mut names := params ++ outputs
  let fixed := names.map Prod.fst ++ ctx.binders
  unless fixed.Nodup do throw "duplicate buffer or grid binder"
  for ((b,e),i) in (ctx.binders.zip ctx.grid).zip cta.pid do
    let .integer extent := e | throw "grid needs specialization"
    unless i < extent && extent ≤ 2^31 do throw "CTA outside int32 grid"
    names := (b,.integer i) :: names
  return (← body.foldlM (Expr.deviceStep allocs cta thread) ⟨s,names,fixed⟩).memory

end VeriTile.TileLang
