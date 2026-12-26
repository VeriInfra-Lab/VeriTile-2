import VeriTile.TileLang.DSL.Alloc
import VeriTile.TileLang.DSL.Accepted
import VeriTile.Triton.Float.RoundingModel
import VeriTile.Triton.Semantics.TileOps

/-! A3.4. Checked scalar operations use the same signed int32 carrier as the
TileLang core lowerer and fail on signed overflow instead of wrapping (#971). Direct element accesses check physical buffer bounds.
Range descriptors are available to region operations. Scalar statements reject
vector-valued loads until their by-value representation is modeled.

A3.4-f (#1296). Signed int64 scalars use the same guard at 2^63. Floating scalars
have real-number semantics, with rounding abstracted at cast and store; nothing is
claimed about IEEE or GPU behaviour. See `Floats` and `storeCell`. -/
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
  /-- `.int` cells hold signed int64 values instead of int32 (#1296). -/
  int64 : Bool := false

def denseAxes (shape : List Nat) : List Axis :=
  match shape with
  | [] => []
  | n :: ns => ⟨n, ns.prod⟩ :: denseAxes ns

inductive Scalar where
  | integer (value : Int)
  | boolean (value : Bool)
  | region (view : Region)
  /-- A signed int64 value (#1296). -/
  | int64 (value : Int)
  /-- A floating value on the real carrier, `⊥` being −∞ (#1296). `dtype` is the source
  dtype; `.real` marks a decimal literal, a TVM `FloatImm` that is `float32`. -/
  | float (dtype : FloatDType) (value : WithBot ℝ)

/-- The floating layer (#1296, owner decision of 2026-12-10, item 14): real-number
semantics, with rounding abstracted at cast and store; no claim about IEEE or GPU
behaviour. Operations are exact on `WithBot ℝ` and take the values of the Triton
evaluator (`EvalOp.lean`); `T.exp2`, `T.log2` and `T.erf` are the mathematical
functions. The fields are the operations Lean cannot compile, kept apart so that the
int32/bool layer stays executable; `Floats.real` is the instance the public entry uses.
Statements about TileLang floats use `Program.evalFloatThread` or `Floats.real R`; any
other instance is a test device. -/
structure Floats where
  rounding : RoundingModel
  ofScientific : Nat → Bool → Nat → ℝ
  lt : WithBot ℝ → WithBot ℝ → Bool
  div : WithBot ℝ → WithBot ℝ → WithBot ℝ
  pow : WithBot ℝ → WithBot ℝ → WithBot ℝ
  exp2 : WithBot ℝ → WithBot ℝ
  log2 : WithBot ℝ → WithBot ℝ
  erf : WithBot ℝ → WithBot ℝ

noncomputable def Floats.real (R : RoundingModel) : Floats where
  rounding := R
  ofScientific := OfScientific.ofScientific
  lt x y := decide (x < y)
  div := WithBot.realDiv
  pow := WithBot.realPow
  exp2 := WithBot.realExp2
  log2 := WithBot.realLog2
  erf := WithBot.realErf

/-- The cell a write of `x` (source dtype `src`) leaves in a `d` buffer of `space`.
Owner decision R1+R2 (d) of 2026-12-10: a global or shared write is Triton's store
(`RoundingModel.storeValue`): it rounds at the buffer dtype, f32 included, and stores
`⊥` as 0. That `⊥ ↦ 0` is a model convention; a theorem through such a write carries or
proves that the written value is finite. A fragment or local write is a Triton
register: it keeps `⊥` and rounds only when a value of another dtype is written, which
is the cast the pinned `BufferStore` inserts (`src/tirx/script/builder/ir.cc:565-610`). A
literal (`.real`) is `float32` there. An integer is cast by the caller before it gets here. -/
def storeCell (R : RoundingModel) (space : Space) (d src : FloatDType) (x : WithBot ℝ) : MemCell :=
  let store := MemCell.of d.toTileDType (d.ofReal (R.storeValue d (d.ofWithBot x)))
  match space with
  | .fragment _ | .local _ _ =>
    let src := if src == .real then .fp32 else src
    .of d.toTileDType (d.ofWithBot (if src == d then x else R.roundW d x))
  | .global _ | .shared _ | .barrier _ | .tmem _ => store

structure Frame where
  memory : DistState
  names : List (Name × Scalar)
  fixed : List Name := []
  /-- `none` refuses floating expressions (the executable int32/bool layer). -/
  floats : Option Floats := none

private def integer : Scalar → Except String Int
  | .integer i | .int64 i => .ok i
  | _ => .error "expected signed integer"

private def boolean : Scalar → Except String Bool
  | .boolean b => .ok b
  | _ => .error "expected boolean"

private def narrow (i : Int) := (Int32.ofInt i).toInt

private def int32 (i : Int) : Except String Scalar := do
  unless -2^31 ≤ i && i < 2^31 do throw "signed int32 overflow"
  return .integer i

/-- An int32 operand meets an int64 one as int64, as TVM promotes. -/
private def signed (wide : Bool) (i : Int) : Except String Scalar :=
  if wide then
    if -2^63 ≤ i && i < 2^63 then .ok (.int64 i) else .error "signed int64 overflow"
  else int32 i

private def intOf : Scalar → Option (Bool × Int)
  | .integer i => some (false, i)
  | .int64 i => some (true, i)
  | _ => none

private def floatLayer := "floating-point evaluation needs Program.evalFloatThread"

private def floats (f : Frame) : Except String Floats :=
  match f.floats with
  | some F => .ok F
  | none => .error floatLayer

/-- `float16` and `bfloat16` meet `float32` as `float32`; `float16` against `bfloat16`
is refused (the pinned frontend casts the right operand to the left one's dtype). -/
private def wider (d e : FloatDType) : Except String FloatDType :=
  if d == e then .ok d else if d == .fp32 || e == .fp32 then .ok .fp32
  else .error "float16 against bfloat16 needs an explicit cast"

/-- The dtype of a floating operation, as TVM's `BinaryOpMatchTypes`
(`src/tirx/op/op.cc:146-232`): a decimal literal is `float32` (`include/tvm/ir/expr.h:745-750`);
an integer meets a float as a cast to the float's dtype (`op.cc:183-189`); two literals stay a
literal. The comparisons type the same way: the eager builder behind `T.prim_func` keeps them as
Python operators (`tilelang/language/eager/ast.py:105-135, 694-706`), which reach
`BinaryOpMatchTypes` through `ExprOp` (`python/tvm/tirx/expr.py:162-178`, `op.cc:1268-1273`). -/
private def target : Scalar → Scalar → Except String FloatDType
  | .float .real _, .float .real _ => .ok .real
  | .float .real _, .float e _ | .float e _, .float .real _ => wider .fp32 e
  | .float d _, .float e _ => wider d e
  | .float d _, .integer _ | .float d _, .int64 _ | .integer _, .float d _ | .int64 _, .float d _ =>
    .ok (if d == .real then .fp32 else d)
  | _, _ => .error "incompatible scalar operands"

/-- An operand at dtype `d`. Every conversion the frontend inserts is a cast, so it rounds
at `d`; a literal is exact at any dtype, like a TVM constant. -/
private def castTo (R : RoundingModel) (d : FloatDType) : Scalar → WithBot ℝ
  | .float e v => if e == d || e == .real then v else R.roundW d v
  | .integer i | .int64 i => R.roundW d (some (i : ℝ))
  | _ => ⊥

private def floatPair (F : Floats) (x y : Scalar) :
    Except String (FloatDType × WithBot ℝ × WithBot ℝ) := do
  let d ← target x y
  return (d, castTo F.rounding d x, castTo F.rounding d y)

private def floatBinary (F : Floats) (op : Binary) (x y : Scalar) : Except String Scalar := do
  let (d, a, b) ← floatPair F x y
  match op with
  | .add => return .float d (WithBot.realAdd a b)
  | .sub => return .float d (WithBot.realSub a b)
  | .mul => return .float d (WithBot.realMul a b)
  | .div => return .float d (F.div a b)
  | .pow => return .float d (F.pow a b)
  | .lt => return .boolean (F.lt a b)
  | .gt => return .boolean (F.lt b a)
  | .le => return .boolean !(F.lt b a)
  | .ge => return .boolean !(F.lt a b)
  | .eq => return .boolean (!(F.lt a b) && !(F.lt b a))
  | .ne => return .boolean (F.lt a b || F.lt b a)
  | _ => throw "unsupported operator on floating operands"

private def binary (fl : Option Floats) (op : Binary) (x y : Scalar) : Except String Scalar := do
  match x, y with
  | .boolean a, .boolean b =>
    match op with
    | .eq => return .boolean (a == b)
    | .ne => return .boolean (a != b)
    | _ => throw "unsupported operator on booleans"
  | .float .., _ | _, .float .. =>
    let some F := fl | throw floatLayer
    floatBinary F op x y
  | _, _ =>
    let some (w, a) := intOf x | throw "incompatible scalar operands"
    let some (w', b) := intOf y | throw "incompatible scalar operands"
    let wide := w || w'
    match op with
    | .add => signed wide (a+b)
    | .sub => signed wide (a-b)
    | .mul => signed wide (a*b)
    | .floorDiv | .mod =>
      if b == 0 then throw "integer division by zero"
      let q := if b > 0 then a / b else (-a) / (-b)
      signed wide (if op == .floorDiv then q else a-b*q)
    | .xor => return if wide then .int64 ((Int64.ofInt a ^^^ Int64.ofInt b).toInt)
        else .integer ((Int32.ofInt a ^^^ Int32.ofInt b).toInt)
    | .eq => return .boolean (a == b)
    | .ne => return .boolean (a != b)
    | .lt => return .boolean (a < b)
    | .le => return .boolean (a ≤ b)
    | .gt => return .boolean (a > b)
    | .ge => return .boolean (a ≥ b)
    | .div => throw "ambiguous signed integer division; use floor division"
    | .pow => throw "power is unavailable on signed integer expressions"
    | _ => throw s!"unsupported operator on signed {if wide then "int64" else "int32"}"

private def negate : Scalar → Except String Scalar
  | .integer i => int32 (-i)
  | .int64 i => signed true (-i)
  | .float d (some r) => .ok (.float d (some (-r)))
  | .float _ none => .error "negating -inf gives +inf, outside the WithBot ℝ carrier"
  | _ => .error "expected signed integer"

private def unary (f : Frame) (g : Floats → WithBot ℝ → WithBot ℝ) (x : Scalar) :
    Except String Scalar := do
  let F ← floats f
  let .float d v := x | throw "expected a floating operand"
  return .float (if d == .real then .fp32 else d) (g F v)

private def divOperands (x y : Scalar) : Except String (Bool × Int × Int) := do
  let some (w, a) := intOf x | throw "integer division needs integer operands"
  let some (w', b) := intOf y | throw "integer division needs integer operands"
  if b == 0 then throw "integer division by zero"
  return (w || w', a, b)

/-- #2804 (K23): `T.ceildiv` is TVM `ceildiv` (pinned TileScale `9ba8a605`,
`tilelang/language/tir/ir.py:195`), which is `FloorDiv(a + b - 1, b)` (pinned TVM `23bce012`,
`src/tir/op/op.cc:586-592`). For `b > 0` this is the ceiling of `a / b`; for `b < 0` it is
not the mathematical ceiling (`ceildiv(7, -2) = floordiv(4, -2) = -2`, not `-3`), and this
follows the pin. TIR builds `Add(a, b)` before subtracting 1, so both intermediates `a + b` and
`a + b - 1` are guarded like every other operation (#971). -/
private def tirCeilDiv (x y : Scalar) : Except String Scalar := do
  let (w, a, b) ← divOperands x y
  let _ ← signed w (a + b)
  let s ← integer (← signed w (a + b - 1))
  signed w (s.fdiv b)

/-- #2804 (K23): `T.truncdiv` (pinned `tilelang/language/tir/ir.py:233`) is TVM `truncdiv`, which
is `div`, a `tir::Div` (`src/tir/op/op.cc:540-550`): integer division truncating toward zero. -/
private def tirTruncDiv (x y : Scalar) : Except String Scalar := do
  let (w, a, b) ← divOperands x y
  signed w (a.tdiv b)

/-- `T.max` and `T.min` on integers or on floats (where `⊥` is the least value). -/
private def extreme (f : Frame) (isMax : Bool) (x y : Scalar) : Except String Scalar :=
  match intOf x, intOf y with
  | some (w, a), some (w', b) => signed (w || w') (if isMax then max a b else min a b)
  | _, _ => do
    let F ← floats f
    let (d, a, b) ← floatPair F x y
    return .float d (if F.lt a b == isMax then b else a)

/-! #2804 P4. Reserved bindings of the warp reading. None is a Python identifier, so no source
name collides with them. A TileScale thread launch binds them: `threadIdxName` to the thread's
`threadIdx.x` in a one-dimensional block, `electLaneName` to the elected lane `ℓ` of DL-152, and
`blockThreadsName` (the same name as `SyncCut.threadsName`) to the block's thread count. -/
def threadIdxName : Name := .str .anonymous "#thread_idx_x"
def electLaneName : Name := .str .anonymous "#elect_lane"
def blockThreadsName : Name := .str .anonymous "#block_threads"

def natBinding (names : List (Name × Scalar)) (n : Name) (what : String) :
    Except String Nat :=
  match names.lookup n with
  | some (.integer i) => if 0 ≤ i then .ok i.toNat else .error s!"shuffle_elect: negative {what}"
  | _ => .error s!"shuffle_elect needs the {what}"

/-- #2804 P4. `T.shuffle_elect(n)` (TileScale `9ba8a605`, `tilelang/language/builtin.py:438-459`,
op `tl.tl_shuffle_elect`, `src/op/builtin.cc:312-315`, printed as `tl::tl_shuffle_elect<n>()` by
`src/target/codegen_cuda.cc:2613-2614`) is `tl_shuffle_elect<n>` of
`src/tl_templates/cuda/intrin.h:88-122`: for `n ≠ 0`,
`__shfl_sync(~0, (threadIdx.x / 32) % (n / 32), 0) == 0 && cute::elect_one_sync()`, and for
`n = 0`, `canonical_warp_idx_sync() == 0 && cute::elect_one_sync()`. Each thread gets its own
boolean: true on one lane of each group-leader warp, the lane `ℓ` of DL-152 (`WarpOps.elected`,
`WarpOps.eval_shuffle_elect`). The extent is a template argument, so it must be a literal; one
in 1..31 divides by `n / 32 = 0` and is refused. Both helpers use the full mask `0xffffffff`; on a
partial warp it names lanes that do not exist, which the pinned sources do not define, so a block
that is not whole warps is refused. -/
def shuffleElect (names : List (Name × Scalar)) (args : List Argument) :
    Except String Scalar := do
  let n ← match args with
    | [.pos (.integer n)] | [.keyword `thread_extent (.integer n)] => pure n
    | _ => throw "shuffle_elect needs a literal thread extent"
  unless n = 0 ∨ 32 ≤ n do throw "shuffle_elect thread extent below the warp width"
  let t ← natBinding names threadIdxName "thread index"
  let ℓ ← natBinding names electLaneName "elected lane"
  let m ← natBinding names blockThreadsName "block thread count"
  unless ℓ < 32 do throw "shuffle_elect: elected lane outside the warp"
  unless t < m ∧ m % 32 = 0 do throw "shuffle_elect needs a block of whole warps"
  return .boolean ((if n = 0 then t / 32 == 0 else t / 32 % (n / 32) == 0) && t % 32 == ℓ)

private def floatOfTile : TileDType → Option FloatDType
  | .fp32 => some .fp32
  | .fp16 => some .fp16
  | .bf16 => some .bf16
  | _ => none

private def digits (cs : List Char) : Option Nat :=
  if cs.all Char.isDigit then some (cs.foldl (fun n c => 10 * n + (c.toNat - '0'.toNat)) 0) else none

/-- An admitted decimal spelling as the arguments of `OfScientific.ofScientific`. -/
private def scientific (s : String) : Option (Nat × Bool × Nat) := do
  let (body, rest) := s.toList.span fun c => c != 'e' && c != 'E'
  let (whole, frac) := body.span (· != '.')
  let frac := frac.drop 1
  let k : Int ← match rest with
    | [] => pure 0
    | _ :: '-' :: ds => (- Int.ofNat ·) <$> digits ds
    | _ :: '+' :: ds | _ :: ds => Int.ofNat <$> digits ds
  let n := k - frac.length
  return (← digits (whole ++ frac), decide (n < 0), n.natAbs)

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
    return if r.int64 then .int64 (Int64.ofInt i).toInt else .integer (narrow i)
  | .bool =>
    let some b := cell.readAs .bool | throw "buffer cell is not boolean"
    return .boolean b
  | t =>
    let some d := floatOfTile t | throw "unsupported buffer element dtype"
    let _ ← floats f
    let some v := cell.readAs d.toTileDType | throw "buffer cell does not hold the buffer dtype"
    return .float d (d.toWithBot v)

private def floatDType (f : Frame) : Value → Except String FloatDType
  | .ident `T.float32 => pure .fp32
  | .ident `T.float16 => pure .fp16
  | .ident `T.bfloat16 => pure .bf16
  | .ident (.str n "dtype") => do
    let some d := floatOfTile (← lookupView f n).dtype | throw "expected a floating dtype"
    pure d
  | _ => throw "expected a floating dtype"

mutual
def eval (f : Frame) : Value → Except String Scalar
  | .integer n => do
    unless n < 2^31 do throw "literal outside signed int32"
    return .integer n
  | .boolean b => return .boolean b
  | .decimal s => do
    let F ← floats f
    let some (m, neg, e) := scientific s | throw "malformed decimal literal"
    return .float .real (some (F.ofScientific m neg e))
  | .neg (.call `T.infinity [.pos d]) => do
    let _ ← floats f
    return .float (← floatDType f d) ⊥
  | .call `T.infinity _ => throw "+inf is outside the WithBot ℝ carrier"
  | .ident n => do
    let some v := f.names.lookup n | throw s!"unbound name {n}"
    return v
  | .neg x => do negate (← eval f x)
  | .not x => do return .boolean (!(← boolean (← eval f x)))
  | .binary .and x y => do
    if ← boolean (← eval f x) then return .boolean (← boolean (← eval f y)) else return .boolean false
  | .binary .or x y => do
    if ← boolean (← eval f x) then return .boolean true else return .boolean (← boolean (← eval f y))
  | .binary op x y => do binary f.floats op (← eval f x) (← eval f y)
  | .conditional yes cond no | .call `T.if_then_else [.pos cond, .pos yes, .pos no] => do
    if ← boolean (← eval f cond) then eval f yes else eval f no
  | .call `T.exp2 [.pos x] => do unary f Floats.exp2 (← eval f x)
  | .call `T.log2 [.pos x] => do unary f Floats.log2 (← eval f x)
  | .call `T.erf [.pos x] => do unary f Floats.erf (← eval f x)
  -- #2782: `T.rsqrt` (pinned `tilelang/language/tir/ir.py:251`) is `1 / x ** 0.5` on this layer,
  -- which on a finite `x` is `1 / √x`, the value of Triton's `tl.rsqrt` (`WithBot.realRsqrt`).
  -- For `x ≤ 0` Lean gives 0 (the same convention as `WithBot.realRsqrt`), where hardware
  -- gives `+inf` or NaN.
  | .call `T.rsqrt [.pos x] => do
    unary f (fun F v => F.div (some (F.ofScientific 1 false 0)) (F.pow v (some (F.ofScientific 5 true 1))))
      (← eval f x)
  -- #2782 (owner decision (a)): `T.sqrt` (pinned `tilelang/language/tir/ir.py:257`) is `x ** 0.5` on
  -- this layer, which is `WithBot.realSqrt x` on every input (`Floats.real_pow_half`). For `x < 0`
  -- Lean gives 0 (`eval_sqrt_of_neg`) and `⊥` stays `⊥`, where hardware gives NaN.
  | .call `T.sqrt [.pos x] => do
    unary f (fun F v => F.pow v (some (F.ofScientific 5 true 1))) (← eval f x)
  | .call `T.max [.pos x, .pos y] => do extreme f true (← eval f x) (← eval f y)
  | .call `T.min [.pos x, .pos y] => do extreme f false (← eval f x) (← eval f y)
  | .call `T.shuffle_elect args => shuffleElect f.names args
  | .call `T.ceildiv [.pos x, .pos y] => do tirCeilDiv (← eval f x) (← eval f y)
  | .call `T.truncdiv [.pos x, .pos y] => do tirTruncDiv (← eval f x) (← eval f y)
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
    -- a literal bound to a name is a `float32` `FloatImm`
    let v := match v with | .float .real x => .float .fp32 x | v => v
    if let some old := f.names.lookup id then
      match old, v with
      | .integer _, .integer _ | .boolean _, .boolean _ | .int64 _, .int64 _ => pure ()
      | .float d _, .float e _ => unless d == e do throw "scalar assignment changes its dtype"
      | _, _ => throw "scalar assignment changes its dtype"
    return {f with names := (id,v) :: f.names}
  | .index id coords =>
    let view ← lookupView f id
    let dst ← view.select (← subscripts f coords)
    unless dst.axes.isEmpty do throw "element assignment requires a single cell"
    let val ← match dst.dtype, v with
      | .int, .integer i => pure (MemCell.of .int (if dst.int64 then i else narrow i))
      -- TVMScript `BufferStore` casts to the cell dtype (`ir.cc:649`): int64 into int32 truncates (#2804).
      | .int, .int64 i => pure (MemCell.of .int (if dst.int64 then i else narrow i))
      | .bool, .boolean b => pure (MemCell.of .bool b)
      | t, v => do
        let some d := floatOfTile t | throw "buffer store dtype mismatch"
        let F ← floats f
        match v with
        | .float src x => pure (storeCell F.rounding dst.base.space d src x)
        | .integer _ | .int64 _ => pure (storeCell F.rounding dst.base.space d d (castTo F.rounding d v))
        | _ => throw "buffer store dtype mismatch"
    return {f with memory := f.memory.putCell dst.base val}
  | _ => throw "unpacking is not an element assignment"

/-- Execute one expression statement; an error returns no partially updated frame. -/
def step (f : Frame) : Statement → Except String Frame
  -- #2804 P7 (K23 DD:57): `a, b = x, y` as the pin (TVM 23bce012). The whole right side is
  -- evaluated before any binding (`tir/parser.py:274`), so the assignment is simultaneous;
  -- duplicate targets are refused (`core/parser.py:562-563`); Python unpacking needs equal arity
  -- (`core/evaluator.py:566–607`); each name is then bound as a single-name assignment.
  -- A component that is not a scalar (a nested tuple, a buffer) is refused.
  | .assign (.unpack ns) (.tuple xs) => do
    let vs ← xs.mapM (eval f)
    unless ns.Nodup do throw "duplicate unpacking target"
    unless ns.length == vs.length do throw "unpacking arity differs from the tuple"
    (ns.zip vs).foldlM (fun g p => assign g (.variable p.1) p.2) f
  -- One arm per target kind, so that these equations carry no hypothesis excluding a tuple.
  | .assign (.variable n) x => do assign f (.variable n) (← eval f x)
  | .assign (.index n cs) x => do assign f (.index n cs) (← eval f x)
  | .assign dst x => do assign f dst (← eval f x)
  | .update dst op x => do
    let old ← match dst with
      | .variable n => eval f (.ident n)
      | .index n cs => eval f (.index n cs)
      | _ => throw "unpacking is not a scalar update"
    assign f dst (← binary f.floats op old (← eval f x))
  | _ => throw "expected an assignment in the expression kernel"

private def dims (shape : Value) (consts : List (Name × Scalar) := []) : Except String (List Nat) :=
  match shape with
  | .list xs | .tuple xs => xs.mapM fun
    | .integer n => pure n
    | .binary .add (.integer m) (.integer n) => pure (m + n)
    | .ident n => match consts.lookup n with
      | some (.integer (.ofNat k)) => pure k
      | _ => throw "shape needs specialization"
    | _ => throw "shape needs specialization"
  | _ => throw "expected a tensor shape"

/-- Align with `Exec.region` (#2804): resolve integer factory captures from `consts` (and one
literal sum `m + n`) and accept both `T.<dtype>` identifiers and TVM dtype strings. -/
private def region (base : Addr) (shape ty : Value) (consts : List (Name × Scalar) := []) :
    Except String Scalar := do
  let axes := denseAxes (← dims shape consts)
  let (dtype, int64) ← match ty with
    | .ident `T.uint32 | .string "uint32" => pure (TileDType.nat, false)
    | .ident `T.int32 | .string "int32" => pure (TileDType.int, false)
    | .ident `T.int64 | .string "int64" => pure (.int, true)
    | .ident `T.bool | .string "bool" => pure (.bool, false)
    | .ident `T.float32 | .string "float32" => pure (.fp32, false)
    | .ident `T.float16 | .string "float16" => pure (.fp16, false)
    | .ident `T.bfloat16 | .string "bfloat16" => pure (.bf16, false)
    | _ => throw "unsupported tensor dtype"
  return .region ⟨base, axes, dtype, int64⟩

private def globalTensor (rank : Nat) (decl : Name × Value × Value) : Except String (Name × Scalar) := do
  let (n, shape, ty) := decl
  return (n, ← region ⟨.global rank, ⟨n.toString⟩, 0⟩ shape ty)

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
      let region ← region (a.addr cta thread 0) shape ty
      return {f with names := (name, region) :: f.names, fixed := name :: f.fixed}
  step f stmt

private def deviceStepWith (allocs : List Allocation) (cta : Cta) (thread : Nat)
    (consts : List (Name × Scalar)) (f : Frame) (stmt : Statement) : Except String Frame := do
  if let .assign (.variable name) (.call _ _) := stmt then
    if let some a := allocs.find? (·.name == name) then
      let (shape, ty) ← match a.form with
        | .shared sh ty | .fragment sh ty | .local sh ty => pure (sh, ty)
        | _ => throw "expected a shaped element allocation"
      let region ← region (a.addr cta thread 0) shape ty consts
      return {f with names := (name, region) :: f.names, fixed := name :: f.fixed}
  step f stmt

/-- #2782: `x ** 0.5` on the real layer is `WithBot.realSqrt x` on every input: `√x` on a finite
`x` (Mathlib's `√x = 0` for `x < 0`), and `⊥` on `⊥`. -/
theorem Floats.real_pow_half (R : RoundingModel) (v : WithBot ℝ) :
    (Floats.real R).pow v (some ((Floats.real R).ofScientific 5 true 1)) = WithBot.realSqrt v := by
  cases v with
  | bot => rfl
  | coe x =>
    show some (Real.rpow x (OfScientific.ofScientific 5 true 1)) = some (Real.sqrt x)
    rw [show (OfScientific.ofScientific 5 true 1 : ℝ) = 1 / 2 by norm_num, Real.sqrt_eq_rpow]
    rfl

/-- #2782: `T.sqrt x` evaluates to `WithBot.realSqrt` of `x`'s value, at `x`'s dtype (a literal
operand is `float32`), on every floating operand. -/
theorem eval_sqrt (R : RoundingModel) (f : Frame) (hf : f.floats = some (Floats.real R))
    (x : Value) (d : FloatDType) (v : WithBot ℝ) (hx : eval f x = .ok (.float d v)) :
    eval f (.call `T.sqrt [.pos x]) =
      .ok (.float (if d == .real then .fp32 else d) (WithBot.realSqrt v)) := by
  rw [eval.eq_def]
  simp only [hx, Bind.bind, Except.bind, unary, floats, hf, Pure.pure, Except.pure]
  rw [Floats.real_pow_half]

/-- #2782: on a negative finite operand `T.sqrt` gives 0 on this layer; hardware gives NaN. -/
theorem eval_sqrt_of_neg (R : RoundingModel) (f : Frame) (hf : f.floats = some (Floats.real R))
    (x : Value) (d : FloatDType) (r : ℝ) (hr : r < 0) (hx : eval f x = .ok (.float d (some r))) :
    eval f (.call `T.sqrt [.pos x]) = .ok (.float (if d == .real then .fp32 else d) (some 0)) := by
  rw [eval_sqrt R f hf x d _ hx]
  simp [WithBot.realSqrt, Real.sqrt_eq_zero'.mpr hr.le]

/-- #2782: on a `float32` operand, `T.sqrt x` and `x ** 0.5` evaluate alike, in every frame and on
every floating layer. -/
theorem eval_sqrt_eq_pow_half (f : Frame) (x : Value) (v : WithBot ℝ)
    (hx : eval f x = .ok (.float .fp32 v)) :
    eval f (.call `T.sqrt [.pos x]) = eval f (.binary .pow x (.decimal "0.5")) := by
  have hsci : scientific "0.5" = some (5, true, 1) := by decide
  cases hfl : f.floats with
  | none =>
    have hl : eval f (.call `T.sqrt [.pos x]) = .error floatLayer := by
      rw [eval.eq_def]
      simp only [hx, Bind.bind, Except.bind, unary, floats, hfl]
      all_goals rfl
    have hr : eval f (.binary .pow x (.decimal "0.5")) = .error floatLayer := by
      rw [eval]
      · rw [hx, eval]
        simp only [floats, hfl, Bind.bind, Except.bind]
        all_goals rfl
      all_goals intro h; cases h
    rw [hl, hr]
  | some F =>
    have hl : eval f (.call `T.sqrt [.pos x]) =
        .ok (.float .fp32 (F.pow v (some (F.ofScientific 5 true 1)))) := by
      rw [eval.eq_def]
      simp only [hx, Bind.bind, Except.bind, unary, floats, hfl, Pure.pure, Except.pure]
      all_goals rfl
    have hd : eval f (.decimal "0.5") = .ok (.float .real (some (F.ofScientific 5 true 1))) := by
      rw [eval]
      simp only [floats, hfl, hsci, Bind.bind, Except.bind, Pure.pure, Except.pure]
      all_goals rfl
    have hr : eval f (.binary .pow x (.decimal "0.5")) =
        .ok (.float .fp32 (F.pow v (some (F.ofScientific 5 true 1)))) := by
      rw [eval]
      · rw [hx, hd]
        simp only [hfl, Bind.bind, Except.bind]
        with_unfolding_all rfl
      all_goals intro h; cases h
    rw [hl, hr]

end Expr

/-- Execute the scalar and element statements for one physical thread. Tensor
declarations and A3.3 allocations supply the backing addresses. Region bounds
are checked when the source actually loads or stores. The caller chooses an
in-grid CTA and a linear thread index within its declared block. Without `floats`
the evaluator refuses floating expressions; `Program.evalFloatThread` supplies them. -/
def Program.evalExprThread (p : Program) (cta : Cta) (thread : Nat)
    (s : DistState) (floats : Option Expr.Floats := none)
    (consts : List (Name × Expr.Scalar) := []) : Except String DistState := do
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
  return (← body.foldlM (match consts with
    | [] => Expr.deviceStep allocs cta thread
    | _ => Expr.deviceStepWith allocs cta thread consts) ⟨s,names,fixed,floats⟩).memory

/-- The evaluator with floating scalars under the rounding model `R` (#1296): real-number
semantics, rounding abstracted at cast and store, no claim about IEEE or GPU behaviour.
A theorem stating a floating result also states the program's `TL_ENABLE_FAST_MATH`
setting (`Program.fastMath`) as a premise. -/
noncomputable def Program.evalFloatThread (R : RoundingModel) (p : Program) (cta : Cta)
    (thread : Nat) (s : DistState) : Except String DistState :=
  p.evalExprThread cta thread s (some (.real R))

end VeriTile.TileLang
