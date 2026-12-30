import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.CursorMetaWorker

/-! UNSIGNED (#2596). P3 (rem.) `T.cast` / `T.Cast` source-to-source rewrite pass and
`Nested` / `Unroll` launch composition.

Leaves `DSL/Expr.lean`, `ScalarRewrite.lean`, `LaunchRewrite.lean`, and every signed/frozen
definition untouched. Rewrites both `T.cast(val, dtype)` and `T.Cast(dtype, val)` for literal
integer target dtypes (`"int32"`, `"int64"`, `T.int32`, `T.int64`) only; variable dtype aliases
(`accum_dtype`, etc.) and extra keyword arguments (such as `sat=False`) are refused fail-closed.

Floating-point casts (`"float32"`, `"float16"`, `"bfloat16"`) are refused here; floating-point
semantics wait for upstream and are tracked under the FP tickets (owner lists 71/72).

Admitted integer target dtypes:

1. **`"int32"` / `T.int32` (comparison-operand-only)**: admitted **only** as a direct operand of a
   comparison (`.binary cmp lhs rhs` where `cmp ∈ {.eq, .ne, .lt, .le, .gt, .ge}`). Rewrites
   `T.cast(x', "int32")` / `T.Cast(T.int32, x')` (and `T.cast(x', T.int32)` / `T.Cast("int32", x')`)
   in those direct comparison positions to the fail-closed signed int32 range guard:
   ```
   intX     := x' // 1
   minI32   := -2147483647 - 1
   maxI32   := 2147483647
   inRange  := (minI32 <= intX) and (intX <= maxI32)
   overflow := maxI32 + 1
   T.if_then_else(inRange, intX, overflow)
   ```
   - On `.integer i` with `-2^31 ≤ i < 2^31`, evaluates to `.integer i`.
   - On `.int64 i` with `-2^31 ≤ i < 2^31`, evaluates to `.int64 i`. Because `Expr.eval` retains
     the `.int64` scalar tag rather than narrowing it to `.integer`, restricting `int32` casts to
     direct operands of comparisons (which are tag-insensitive between `.integer` and `.int64` in
     `Expr.eval`) handles patterns such as K25 `DD:385`
     (`recv_expert_begin <= T.cast(idx_value, "int32") and
     T.cast(idx_value, "int32") < recv_expert_end`) while preventing over-acceptance in arithmetic
     positions (`+`, `-`, `*`, `//`, `%`, etc.), where an `.int64` tag would evaluate at int64
     width instead of checking signed int32 overflow.
   - Every occurrence of `T.cast(_, "int32")` / `T.Cast(T.int32, _)` outside a direct comparison
     operand (arithmetic, top-level assignments, standalone `if` conditions, call arguments, etc.)
     is left untouched so `Expr.eval` fails closed with `"unsupported scalar expression"`.
   - On `.int64 i` with `-2^63 ≤ i < 2^63` and `i < -2^31 ∨ 2^31 ≤ i`, evaluates `overflow` and
     fails closed with `"signed int32 overflow"` (never silently wraps or ignores truncation).
   - On `.float ..` (with `f.floats = some F`), `intX` fails closed with
     `"unsupported operator on floating operands"`. On `.boolean ..`, `intX` fails closed with
     `"incompatible scalar operands"`.
   - Although `x'` appears in both `inRange` and `intX`, `Expr.eval` is pure and read-only
     (`f.memory` is unchanged and `Expr.evalReads` of `x'` is identical across occurrences).

2. **`"int64"` / `T.int64`**: rewrites `T.cast(x', "int64")` / `T.Cast(T.int64, x')` (and
   `T.cast(x', T.int64)` / `T.Cast("int64", x')`) to `.binary .floorDiv x' (.integer 1)`.
   Preserves exact integer values for `.integer` and `.int64` and fails closed on floats and
   booleans. `T.cast(a, "int64")` on an `.integer` value retains `.integer`, so
   `T.cast(a, "int64") * T.cast(b, "int64")` overflowing `2^31` is refused fail-closed
   (`"signed int32 overflow"`), which is conservative (over-refusal only, never over-acceptance).

All other casts (`"float32"`, `"float16"`, `"bfloat16"`, `"uint32"`, `"bool"`, unknown dtypes,
variable dtype aliases, extra keyword arguments, or wrong arity) are left unchanged so `Expr.eval`
continues to fail closed with `"unsupported scalar expression"`.

**`uint32` (`TileDType.nat`) boundary:** `Expr.read` refuses reading a `TileDType.nat` buffer cell
(`"unsupported buffer element dtype"`), so `T.cast(old_cnt, "int32")` on a `uint32` `T.atom_add`
result buffer (K19 / D4Gather / D5Gather) remains refused until `Expr.read` or a dedicated
`uint32` bridge handles `.nat` cells. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec

namespace CastRewrite

/-! ## 1. Target dtype recognition and cast emission -/

/-- UNSIGNED (#2596). Admitted integer scalar cast targets. -/
inductive CastTarget where
  | int32
  | int64
  deriving Repr, BEq, DecidableEq

/-- UNSIGNED (#2596). Parse a literal TileLang integer dtype string into an admitted `CastTarget`.
Floating-point dtypes (`"float32"`, `"float16"`, `"bfloat16"`), `"uint32"`, `"bool"`, and unknown
strings return `none`. -/
def targetDTypeOfString : String → Option CastTarget
  | "int32" => some .int32
  | "int64" => some .int64
  | _ => none

/-- UNSIGNED (#2596). Recognize an admitted literal integer target dtype spelling (`"int32"`,
`"int64"`, `T.int32`, `T.int64`). Floating-point dtypes, `"uint32"`, `"bool"`, and variable dtype
aliases return `none`. -/
def targetDType? : Value → Option CastTarget
  | .string s => targetDTypeOfString s
  | .ident `T.int32 => some .int32
  | .ident `T.int64 => some .int64
  | _ => none

/-- UNSIGNED (#2596). Extract `(arg, target)` from exact-arity `T.cast(val, dtype)` or
`T.Cast(dtype, val)` with no extra keyword arguments. -/
def extractCast? (callee : Name) (args : List Argument) : Option (Value × CastTarget) :=
  match callee, args with
  | `T.cast, [.pos x, .pos ty]
  | `T.cast, [.pos x, .keyword `dtype ty]
  | `T.cast, [.keyword `value x, .keyword `dtype ty] =>
    (targetDType? ty).map (x, ·)
  | `T.Cast, [.pos ty, .pos x]
  | `T.Cast, [.pos ty, .keyword `value x]
  | `T.Cast, [.keyword `dtype ty, .keyword `value x] =>
    (targetDType? ty).map (x, ·)
  | _, _ => none

/-- UNSIGNED (#2596). Whether a `Binary` operator is a tag-insensitive comparison
(`==`, `!=`, `<`, `<=`, `>`, `>=`) in `Expr.eval`. -/
def isComparisonOp : Binary → Bool
  | .eq | .ne | .lt | .le | .gt | .ge => Bool.true
  | _ => Bool.false

/-- UNSIGNED (#2596). Fail-closed `int32` cast lowering with signed 32-bit range guard. -/
def castInt32Expr (x : Value) : Value :=
  let intX := .binary .floorDiv x (.integer 1)
  let minI32 := .binary .sub (.neg (.integer 2147483647)) (.integer 1)
  let maxI32 := .integer 2147483647
  let inRange := .binary .and (.binary .le minI32 intX) (.binary .le intX maxI32)
  let overflow := .binary .add maxI32 (.integer 1)
  .call `T.if_then_else [.pos inRange, .pos intX, .pos overflow]

/-- UNSIGNED (#2596). `int64` cast lowering: `x // 1`. -/
def castInt64Expr (x : Value) : Value :=
  .binary .floorDiv x (.integer 1)

/-- UNSIGNED (#2596). Lower a direct `int32` cast appearing immediately as an operand of a
comparison operator; leave all other expressions unchanged. -/
def rewriteDirectInt32 : Value → Value
  | .call callee args =>
    match extractCast? callee args with
    | some (x', .int32) => castInt32Expr x'
    | _ => .call callee args
  | v => v

/-! ## 2. Cast-occurrence predicates -/

mutual
/-- UNSIGNED (#2596). Whether `T.cast` or `T.Cast` occurs anywhere in a `Value`. -/
def hasCastV : Value → Bool
  | .tuple xs | .list xs => hasCastVs xs
  | .index _ cs => hasCastIdx cs
  | .neg x | .not x => hasCastV x
  | .binary _ x y => hasCastV x || hasCastV y
  | .conditional y c n => hasCastV y || hasCastV c || hasCastV n
  | .call callee args => (callee == `T.cast || callee == `T.Cast) || hasCastArgs args
  | .layout s _ m => hasCastV s || hasCastV m
  | .layoutMap _ l => hasCastV l
  | _ => Bool.false

/-- UNSIGNED (#2596). Whether `T.cast` or `T.Cast` occurs in a list of values. -/
def hasCastVs : List Value → Bool
  | [] => Bool.false
  | v :: vs => hasCastV v || hasCastVs vs

/-- UNSIGNED (#2596). Whether `T.cast` or `T.Cast` occurs in an argument list. -/
def hasCastArgs : List Argument → Bool
  | [] => Bool.false
  | .pos v :: args | .keyword _ v :: args => hasCastV v || hasCastArgs args

/-- UNSIGNED (#2596). Whether `T.cast` or `T.Cast` occurs in a subscript list. -/
def hasCastIdx : List Index → Bool
  | [] => Bool.false
  | .atIndex v :: cs => hasCastV v || hasCastIdx cs
  | .slice lo hi :: cs => hasCastOpt lo || hasCastOpt hi || hasCastIdx cs

/-- UNSIGNED (#2596). Whether `T.cast` or `T.Cast` occurs in an optional value. -/
def hasCastOpt : Option Value → Bool
  | none => Bool.false
  | some v => hasCastV v
end

/-- UNSIGNED (#2596). Whether `T.cast` or `T.Cast` occurs in an assignment target `Place`. -/
def hasCastPlace : Place → Bool
  | .variable _ | .unpack _ => Bool.false
  | .index _ cs => hasCastIdx cs

mutual
/-- UNSIGNED (#2596). Whether `T.cast` or `T.Cast` occurs anywhere in a `Statement`. -/
def hasCastS : Statement → Bool
  | .assign dst v | .update dst _ v => hasCastPlace dst || hasCastV v
  | .annotate _ sh ty => hasCastV sh || hasCastV ty
  | .invoke _ args => hasCastArgs args
  | .ret v | .assertStatic v _ => hasCastV v
  | .branch c y n => hasCastV c || hasCastL y || hasCastL n
  | .loop _ _ args body | .kernel args _ body => hasCastArgs args || hasCastL body
  | .role n body | .whileLoop n body => hasCastV n || hasCastL body
  | .breakLoop | .continueLoop => Bool.false

/-- UNSIGNED (#2596). Whether `T.cast` or `T.Cast` occurs anywhere in a statement list. -/
def hasCastL : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hasCastS s || hasCastL ss
end

/-! ## 3. Source-to-source cast rewrite pass -/

mutual
/-- UNSIGNED (#2596). Recursively rewrite admitted `T.cast` / `T.Cast` calls in a `Value`:
`int64` casts are lowered everywhere, `int32` casts are lowered **only** as direct operands of
comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), and all other casts stay untouched. -/
def rewriteCastV : Value → Value
  | .ident n => .ident n
  | .integer n => .integer n
  | .decimal s => .decimal s
  | .string s => .string s
  | .boolean b => .boolean b
  | .tuple xs => .tuple (rewriteCastVs xs)
  | .list xs => .list (rewriteCastVs xs)
  | .index b cs => .index b (rewriteCastIdx cs)
  | .neg x => .neg (rewriteCastV x)
  | .not x => .not (rewriteCastV x)
  | .binary op x y =>
    let x' := rewriteCastV x
    let y' := rewriteCastV y
    if isComparisonOp op then
      .binary op (rewriteDirectInt32 x') (rewriteDirectInt32 y')
    else
      .binary op x' y'
  | .conditional y c n =>
    .conditional (rewriteCastV y) (rewriteCastV c) (rewriteCastV n)
  | .call callee args =>
    let args' := rewriteCastArgs args
    match extractCast? callee args' with
    | some (x', .int64) => castInt64Expr x'
    | _ => .call callee args'
  | .layout s cs m => .layout (rewriteCastV s) cs (rewriteCastV m)
  | .layoutMap b l => .layoutMap b (rewriteCastV l)
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts in a list of values. -/
def rewriteCastVs : List Value → List Value
  | [] => []
  | v :: vs => rewriteCastV v :: rewriteCastVs vs
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts in an argument list. -/
def rewriteCastArgs : List Argument → List Argument
  | [] => []
  | .pos v :: args => .pos (rewriteCastV v) :: rewriteCastArgs args
  | .keyword k v :: args => .keyword k (rewriteCastV v) :: rewriteCastArgs args
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts in a subscript list. -/
def rewriteCastIdx : List Index → List Index
  | [] => []
  | .atIndex v :: cs => .atIndex (rewriteCastV v) :: rewriteCastIdx cs
  | .slice lo hi :: cs =>
    .slice (rewriteCastOpt lo) (rewriteCastOpt hi) :: rewriteCastIdx cs
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts in an optional value. -/
def rewriteCastOpt : Option Value → Option Value
  | none => none
  | some v => some (rewriteCastV v)
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

/-- UNSIGNED (#2596). Rewrite admitted casts in an assignment target `Place`. -/
def rewriteCastPlace : Place → Place
  | .variable n => .variable n
  | .index b cs => .index b (rewriteCastIdx cs)
  | .unpack ns => .unpack ns

mutual
/-- UNSIGNED (#2596). Rewrite admitted casts throughout a `Statement`. -/
def rewriteCastS : Statement → Statement
  | .assign dst v => .assign (rewriteCastPlace dst) (rewriteCastV v)
  | .annotate n sh ty => .annotate n (rewriteCastV sh) (rewriteCastV ty)
  | .update dst op v => .update (rewriteCastPlace dst) op (rewriteCastV v)
  | .invoke callee args => .invoke callee (rewriteCastArgs args)
  | .ret v => .ret (rewriteCastV v)
  | .branch c y n => .branch (rewriteCastV c) (rewriteCastL y) (rewriteCastL n)
  | .loop bs it args body => .loop bs it (rewriteCastArgs args) (rewriteCastL body)
  | .kernel grid bs body => .kernel (rewriteCastArgs grid) bs (rewriteCastL body)
  | .role n body => .role (rewriteCastV n) (rewriteCastL body)
  | .assertStatic c msg => .assertStatic (rewriteCastV c) msg
  | .whileLoop c body => .whileLoop (rewriteCastV c) (rewriteCastL body)
  | .breakLoop => .breakLoop
  | .continueLoop => .continueLoop
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts throughout a statement list. -/
def rewriteCastL : List Statement → List Statement
  | [] => []
  | s :: ss => rewriteCastS s :: rewriteCastL ss
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-! ## 4. Cast-free identity and refusal metatheorems -/

private theorem extractCast_none_of_not_cast {callee : Name} (h1 : callee ≠ `T.cast)
    (h2 : callee ≠ `T.Cast) (args : List Argument) :
    extractCast? callee args = none := by
  unfold extractCast?
  split <;> simp_all

private theorem rewriteDirectInt32_of_not_hasCast :
    ∀ (v : Value), hasCastV v = Bool.false → rewriteDirectInt32 v = v
  | .call callee args, h => by
    have h' : ((callee == `T.cast) = Bool.false ∧ (callee == `T.Cast) = Bool.false) ∧
        hasCastArgs args = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    have hc1 : callee ≠ `T.cast := by simpa [beq_eq_false_iff_ne] using h'.1.1
    have hc2 : callee ≠ `T.Cast := by simpa [beq_eq_false_iff_ne] using h'.1.2
    simp [rewriteDirectInt32, extractCast_none_of_not_cast hc1 hc2 args]
  | .ident _, _ => rfl
  | .integer _, _ => rfl
  | .decimal _, _ => rfl
  | .string _, _ => rfl
  | .boolean _, _ => rfl
  | .tuple _, _ => rfl
  | .list _, _ => rfl
  | .index _ _, _ => rfl
  | .neg _, _ => rfl
  | .not _, _ => rfl
  | .binary _ _ _, _ => rfl
  | .conditional _ _ _, _ => rfl
  | .layout _ _ _, _ => rfl
  | .layoutMap _ _, _ => rfl

mutual
/-- UNSIGNED (#2596). Cast-free values are identically unchanged by `rewriteCastV`. -/
theorem rewriteCastV_of_not_hasCast :
    ∀ (v : Value), hasCastV v = Bool.false → rewriteCastV v = v
  | .ident _, _ => by simp [rewriteCastV]
  | .integer _, _ => by simp [rewriteCastV]
  | .decimal _, _ => by simp [rewriteCastV]
  | .string _, _ => by simp [rewriteCastV]
  | .boolean _, _ => by simp [rewriteCastV]
  | .tuple xs, h => by
    simp [rewriteCastV, rewriteCastVs_of_not_hasCast xs (by simpa [hasCastV] using h)]
  | .list xs, h => by
    simp [rewriteCastV, rewriteCastVs_of_not_hasCast xs (by simpa [hasCastV] using h)]
  | .index b cs, h => by
    simp [rewriteCastV, rewriteCastIdx_of_not_hasCast cs (by simpa [hasCastV] using h)]
  | .neg x, h => by
    simp [rewriteCastV, rewriteCastV_of_not_hasCast x (by simpa [hasCastV] using h)]
  | .not x, h => by
    simp [rewriteCastV, rewriteCastV_of_not_hasCast x (by simpa [hasCastV] using h)]
  | .binary op x y, h => by
    have h' : hasCastV x = Bool.false ∧ hasCastV y = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    have hx := rewriteCastV_of_not_hasCast x h'.1
    have hy := rewriteCastV_of_not_hasCast y h'.2
    have hdx := rewriteDirectInt32_of_not_hasCast x h'.1
    have hdy := rewriteDirectInt32_of_not_hasCast y h'.2
    simp [rewriteCastV, hx, hy, hdx, hdy]
  | .conditional y c n, h => by
    have h' : (hasCastV y = Bool.false ∧ hasCastV c = Bool.false) ∧ hasCastV n = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    simp [rewriteCastV, rewriteCastV_of_not_hasCast y h'.1.1,
      rewriteCastV_of_not_hasCast c h'.1.2,
      rewriteCastV_of_not_hasCast n h'.2]
  | .call callee args, h => by
    have h' : ((callee == `T.cast) = Bool.false ∧ (callee == `T.Cast) = Bool.false) ∧
        hasCastArgs args = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    have hc1 : callee ≠ `T.cast := by simpa [beq_eq_false_iff_ne] using h'.1.1
    have hc2 : callee ≠ `T.Cast := by simpa [beq_eq_false_iff_ne] using h'.1.2
    have ha := rewriteCastArgs_of_not_hasCast args h'.2
    simp [rewriteCastV, ha, extractCast_none_of_not_cast hc1 hc2 args]
  | .layout s cs m, h => by
    have h' : hasCastV s = Bool.false ∧ hasCastV m = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    simp [rewriteCastV, rewriteCastV_of_not_hasCast s h'.1,
      rewriteCastV_of_not_hasCast m h'.2]
  | .layoutMap b l, h => by
    simp [rewriteCastV, rewriteCastV_of_not_hasCast l (by simpa [hasCastV] using h)]
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

theorem rewriteCastVs_of_not_hasCast :
    ∀ (vs : List Value), hasCastVs vs = Bool.false → rewriteCastVs vs = vs
  | [], _ => by simp [rewriteCastVs]
  | v :: vs, h => by
    have h' : hasCastV v = Bool.false ∧ hasCastVs vs = Bool.false := by
      simpa [hasCastVs, Bool.or_eq_false_iff] using h
    simp [rewriteCastVs, rewriteCastV_of_not_hasCast v h'.1,
      rewriteCastVs_of_not_hasCast vs h'.2]
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

theorem rewriteCastArgs_of_not_hasCast :
    ∀ (args : List Argument), hasCastArgs args = Bool.false → rewriteCastArgs args = args
  | [], _ => by simp [rewriteCastArgs]
  | .pos v :: args, h => by
    have h' : hasCastV v = Bool.false ∧ hasCastArgs args = Bool.false := by
      simpa [hasCastArgs, Bool.or_eq_false_iff] using h
    simp [rewriteCastArgs, rewriteCastV_of_not_hasCast v h'.1,
      rewriteCastArgs_of_not_hasCast args h'.2]
  | .keyword k v :: args, h => by
    have h' : hasCastV v = Bool.false ∧ hasCastArgs args = Bool.false := by
      simpa [hasCastArgs, Bool.or_eq_false_iff] using h
    simp [rewriteCastArgs, rewriteCastV_of_not_hasCast v h'.1,
      rewriteCastArgs_of_not_hasCast args h'.2]
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

theorem rewriteCastIdx_of_not_hasCast :
    ∀ (cs : List Index), hasCastIdx cs = Bool.false → rewriteCastIdx cs = cs
  | [], _ => by simp [rewriteCastIdx]
  | .atIndex v :: cs, h => by
    have h' : hasCastV v = Bool.false ∧ hasCastIdx cs = Bool.false := by
      simpa [hasCastIdx, Bool.or_eq_false_iff] using h
    simp [rewriteCastIdx, rewriteCastV_of_not_hasCast v h'.1,
      rewriteCastIdx_of_not_hasCast cs h'.2]
  | .slice lo hi :: cs, h => by
    have h' : (hasCastOpt lo = Bool.false ∧ hasCastOpt hi = Bool.false) ∧
        hasCastIdx cs = Bool.false := by
      simpa [hasCastIdx, Bool.or_eq_false_iff] using h
    simp [rewriteCastIdx, rewriteCastOpt_of_not_hasCast lo h'.1.1,
      rewriteCastOpt_of_not_hasCast hi h'.1.2,
      rewriteCastIdx_of_not_hasCast cs h'.2]
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

theorem rewriteCastOpt_of_not_hasCast :
    ∀ (o : Option Value), hasCastOpt o = Bool.false → rewriteCastOpt o = o
  | none, _ => by simp [rewriteCastOpt]
  | some v, h => by
    simp [rewriteCastOpt, rewriteCastV_of_not_hasCast v (by simpa [hasCastOpt] using h)]
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

/-- UNSIGNED (#2596). Cast-free places are unchanged by `rewriteCastPlace`. -/
theorem rewriteCastPlace_of_not_hasCast :
    ∀ (p : Place), hasCastPlace p = Bool.false → rewriteCastPlace p = p
  | .variable _, _ => by simp [rewriteCastPlace]
  | .unpack _, _ => by simp [rewriteCastPlace]
  | .index b cs, h => by
    simp [rewriteCastPlace,
      rewriteCastIdx_of_not_hasCast cs (by simpa [hasCastPlace] using h)]

mutual
/-- UNSIGNED (#2596). Cast-free statements are identically unchanged by `rewriteCastS`. -/
theorem rewriteCastS_of_not_hasCast :
    ∀ (s : Statement), hasCastS s = Bool.false → rewriteCastS s = s
  | .assign dst v, h => by
    have h' : hasCastPlace dst = Bool.false ∧ hasCastV v = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastPlace_of_not_hasCast dst h'.1,
      rewriteCastV_of_not_hasCast v h'.2]
  | .annotate n sh ty, h => by
    have h' : hasCastV sh = Bool.false ∧ hasCastV ty = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastV_of_not_hasCast sh h'.1,
      rewriteCastV_of_not_hasCast ty h'.2]
  | .update dst op v, h => by
    have h' : hasCastPlace dst = Bool.false ∧ hasCastV v = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastPlace_of_not_hasCast dst h'.1,
      rewriteCastV_of_not_hasCast v h'.2]
  | .invoke callee args, h => by
    simp [rewriteCastS,
      rewriteCastArgs_of_not_hasCast args (by simpa [hasCastS] using h)]
  | .ret v, h => by
    simp [rewriteCastS, rewriteCastV_of_not_hasCast v (by simpa [hasCastS] using h)]
  | .branch c y n, h => by
    have h' : (hasCastV c = Bool.false ∧ hasCastL y = Bool.false) ∧ hasCastL n = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastV_of_not_hasCast c h'.1.1,
      rewriteCastL_of_not_hasCast y h'.1.2,
      rewriteCastL_of_not_hasCast n h'.2]
  | .loop bs it args body, h => by
    have h' : hasCastArgs args = Bool.false ∧ hasCastL body = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastArgs_of_not_hasCast args h'.1,
      rewriteCastL_of_not_hasCast body h'.2]
  | .kernel grid bs body, h => by
    have h' : hasCastArgs grid = Bool.false ∧ hasCastL body = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastArgs_of_not_hasCast grid h'.1,
      rewriteCastL_of_not_hasCast body h'.2]
  | .role n body, h => by
    have h' : hasCastV n = Bool.false ∧ hasCastL body = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastV_of_not_hasCast n h'.1,
      rewriteCastL_of_not_hasCast body h'.2]
  | .assertStatic c msg, h => by
    simp [rewriteCastS, rewriteCastV_of_not_hasCast c (by simpa [hasCastS] using h)]
  | .whileLoop c body, h => by
    have h' : hasCastV c = Bool.false ∧ hasCastL body = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastV_of_not_hasCast c h'.1,
      rewriteCastL_of_not_hasCast body h'.2]
  | .breakLoop, _ => by simp [rewriteCastS]
  | .continueLoop, _ => by simp [rewriteCastS]
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Cast-free statement lists are identically unchanged by `rewriteCastL`. -/
theorem rewriteCastL_of_not_hasCast :
    ∀ (ss : List Statement), hasCastL ss = Bool.false → rewriteCastL ss = ss
  | [], _ => by simp [rewriteCastL]
  | s :: ss, h => by
    have h' : hasCastS s = Bool.false ∧ hasCastL ss = Bool.false := by
      simpa [hasCastL, Bool.or_eq_false_iff] using h
    simp [rewriteCastL, rewriteCastS_of_not_hasCast s h'.1,
      rewriteCastL_of_not_hasCast ss h'.2]
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-- UNSIGNED (#2596). Unadmitted casts (floating-point casts `"float32"` / `"float16"` /
`"bfloat16"`, `"uint32"`, variable dtype aliases, extra keyword arguments, or unexpected arities)
stay untouched when their arguments contain no casts, so `Expr.eval` continues to fail closed with
`"unsupported scalar expression"`. -/
theorem rewriteCastV_unsupported_unchanged {callee : Name} {args : List Argument}
    (ha : hasCastArgs args = Bool.false)
    (he : extractCast? callee args = none) :
    rewriteCastV (.call callee args) = .call callee args := by
  have hargs := rewriteCastArgs_of_not_hasCast args ha
  simp [rewriteCastV, hargs, he]

/-- UNSIGNED (#2596). Outside a direct comparison operand, `int32` casts stay untouched by
`rewriteCastV` when their arguments contain no casts, so `Expr.eval` fails closed with
`"unsupported scalar expression"`. -/
theorem rewriteCastV_int32_outside_cmp_unchanged {callee : Name} {args : List Argument}
    {x : Value}
    (ha : hasCastArgs args = Bool.false)
    (he : extractCast? callee args = some (x, .int32)) :
    rewriteCastV (.call callee args) = .call callee args := by
  have hargs := rewriteCastArgs_of_not_hasCast args ha
  simp [rewriteCastV, hargs, he]

/-- UNSIGNED (#2596). `rewriteDirectInt32` leaves unadmitted calls untouched even in comparison
operand position. -/
theorem rewriteDirectInt32_unsupported_unchanged {callee : Name} {args : List Argument}
    (he : extractCast? callee args = none) :
    rewriteDirectInt32 (.call callee args) = .call callee args := by
  simp [rewriteDirectInt32, he]

/-! ## 5. Exact `Expr.eval` semantics of lowered casts -/

private theorem eval_minI32 (f : Expr.Frame) :
    Expr.eval f (.binary .sub (.neg (.integer 2147483647)) (.integer 1)) =
      .ok (.integer (-2147483648)) := by
  with_unfolding_all rfl

private theorem eval_maxI32 (f : Expr.Frame) :
    Expr.eval f (.integer 2147483647) = .ok (.integer 2147483647) := by
  with_unfolding_all rfl

private theorem eval_overflowI32 (f : Expr.Frame) :
    Expr.eval f (.binary .add (.integer 2147483647) (.integer 1)) =
      .error "signed int32 overflow" := by
  with_unfolding_all rfl

private theorem eval_floorDiv1_int {f : Expr.Frame} {x : Value} {i : Int}
    (hx : Expr.eval f x = .ok (.integer i))
    (hlo : -(2 ^ 31 : Int) ≤ i) (hhi : i < 2 ^ 31) :
    Expr.eval f (.binary .floorDiv x (.integer 1)) = .ok (.integer i) := by
  have hstep : Expr.eval f (.binary .floorDiv x (.integer 1)) =
      if -(2 ^ 31 : Int) ≤ i / 1 && i / 1 < 2 ^ 31 then .ok (.integer (i / 1))
      else .error "signed int32 overflow" := by
    rw [Expr.eval]
    · rw [hx]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hstep, Int.ediv_one]
  simp only [hlo, hhi, decide_true, Bool.and_self, ↓reduceIte]

private theorem eval_floorDiv1_int64 {f : Expr.Frame} {x : Value} {i : Int}
    (hx : Expr.eval f x = .ok (.int64 i))
    (hlo : -(2 ^ 63 : Int) ≤ i) (hhi : i < 2 ^ 63) :
    Expr.eval f (.binary .floorDiv x (.integer 1)) = .ok (.int64 i) := by
  have hstep : Expr.eval f (.binary .floorDiv x (.integer 1)) =
      if -(2 ^ 63 : Int) ≤ i / 1 && i / 1 < 2 ^ 63 then .ok (.int64 (i / 1))
      else .error "signed int64 overflow" := by
    rw [Expr.eval]
    · rw [hx]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hstep, Int.ediv_one]
  simp only [hlo, hhi, decide_true, Bool.and_self, ↓reduceIte]

private theorem eval_floorDiv1_float_error {f : Expr.Frame} {F : Expr.Floats} {x : Value}
    {d : FloatDType} {v : WithBot ℝ}
    (hf : f.floats = some F)
    (hx : Expr.eval f x = .ok (.float d v)) :
    Expr.eval f (.binary .floorDiv x (.integer 1)) =
      .error "unsupported operator on floating operands" := by
  rw [Expr.eval]
  · rw [hx, hf]
    cases d <;> with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_floorDiv1_bool_error {f : Expr.Frame} {x : Value} {b : Bool}
    (hx : Expr.eval f x = .ok (.boolean b)) :
    Expr.eval f (.binary .floorDiv x (.integer 1)) =
      .error "incompatible scalar operands" := by
  rw [Expr.eval]
  · rw [hx]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_ite_true {f : Expr.Frame} {c y n : Value}
    (hc : Expr.eval f c = .ok (.boolean Bool.true)) :
    Expr.eval f (.call `T.if_then_else [.pos c, .pos y, .pos n]) = Expr.eval f y := by
  rw [Expr.eval]
  simp only [hc, bind, Except.bind]
  with_unfolding_all rfl

private theorem eval_ite_false {f : Expr.Frame} {c y n : Value}
    (hc : Expr.eval f c = .ok (.boolean Bool.false)) :
    Expr.eval f (.call `T.if_then_else [.pos c, .pos y, .pos n]) = Expr.eval f n := by
  rw [Expr.eval]
  simp only [hc, bind, Except.bind]
  with_unfolding_all rfl

private theorem eval_and_bool {f : Expr.Frame} {a b : Value} {ba bb : Bool}
    (ha : Expr.eval f a = .ok (.boolean ba)) (hb : Expr.eval f b = .ok (.boolean bb)) :
    Expr.eval f (.binary .and a b) = .ok (.boolean (ba && bb)) := by
  rw [Expr.eval]
  simp only [ha, hb, bind, Except.bind]
  cases ba <;> cases bb <;> with_unfolding_all rfl

private theorem eval_and_false_left {f : Expr.Frame} {a b : Value}
    (ha : Expr.eval f a = .ok (.boolean Bool.false)) :
    Expr.eval f (.binary .and a b) = .ok (.boolean Bool.false) := by
  rw [Expr.eval]
  simp only [ha, bind, Except.bind]
  with_unfolding_all rfl

private theorem eval_le_int_int {f : Expr.Frame} {a b : Value} {ia ib : Int}
    (ha : Expr.eval f a = .ok (.integer ia)) (hb : Expr.eval f b = .ok (.integer ib)) :
    Expr.eval f (.binary .le a b) = .ok (.boolean (decide (ia ≤ ib))) := by
  rw [Expr.eval]
  · rw [ha, hb]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_le_int_int64 {f : Expr.Frame} {a b : Value} {ia ib : Int}
    (ha : Expr.eval f a = .ok (.integer ia)) (hb : Expr.eval f b = .ok (.int64 ib)) :
    Expr.eval f (.binary .le a b) = .ok (.boolean (decide (ia ≤ ib))) := by
  rw [Expr.eval]
  · rw [ha, hb]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_le_int64_int {f : Expr.Frame} {a b : Value} {ia ib : Int}
    (ha : Expr.eval f a = .ok (.int64 ia)) (hb : Expr.eval f b = .ok (.integer ib)) :
    Expr.eval f (.binary .le a b) = .ok (.boolean (decide (ia ≤ ib))) := by
  rw [Expr.eval]
  · rw [ha, hb]
    with_unfolding_all rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castInt32Expr` on in-range `.integer`
operands. -/
theorem eval_castInt32_int {f : Expr.Frame} {x : Value} {i : Int}
    (hx : Expr.eval f x = .ok (.integer i))
    (hlo : -(2 ^ 31 : Int) ≤ i) (hhi : i < 2 ^ 31) :
    Expr.eval f (castInt32Expr x) = .ok (.integer i) := by
  have hint := eval_floorDiv1_int hx hlo hhi
  have hge : (-2147483648 : Int) ≤ i := by
    have hpow : -(2 ^ 31 : Int) = -2147483648 := by norm_num
    omega
  have hle : i ≤ 2147483647 := by
    have hpow : (2 ^ 31 : Int) = 2147483648 := by norm_num
    omega
  have hle1 : Expr.eval f (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
      (.binary .floorDiv x (.integer 1))) = .ok (.boolean Bool.true) := by
    rw [eval_le_int_int (eval_minI32 f) hint, decide_eq_true hge]
  have hle2 : Expr.eval f (.binary .le (.binary .floorDiv x (.integer 1)) (.integer 2147483647)) =
      .ok (.boolean Bool.true) := by
    rw [eval_le_int_int hint (eval_maxI32 f), decide_eq_true hle]
  have hand := eval_and_bool hle1 hle2
  unfold castInt32Expr
  rw [eval_ite_true hand]
  exact hint

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castInt32Expr` on in-range `.int64`
operands: succeeds with `.int64 i` (preserving the exact integer value; see module docstring on
why `int32` casts are admitted only as direct comparison operands). -/
theorem eval_castInt32_int64_inRange {f : Expr.Frame} {x : Value} {i : Int}
    (hx : Expr.eval f x = .ok (.int64 i))
    (hlo : -(2 ^ 31 : Int) ≤ i) (hhi : i < 2 ^ 31) :
    Expr.eval f (castInt32Expr x) = .ok (.int64 i) := by
  have hge : (-2147483648 : Int) ≤ i := by
    have hpow : -(2 ^ 31 : Int) = -2147483648 := by norm_num
    omega
  have hle : i ≤ 2147483647 := by
    have hpow : (2 ^ 31 : Int) = 2147483648 := by norm_num
    omega
  have h64lo : -(2 ^ 63 : Int) ≤ i := by
    have hpow : -(2 ^ 63 : Int) = -9223372036854775808 := by norm_num
    omega
  have h64hi : i < 2 ^ 63 := by
    have hpow : (2 ^ 63 : Int) = 9223372036854775808 := by norm_num
    omega
  have hint := eval_floorDiv1_int64 hx h64lo h64hi
  have hle1 : Expr.eval f (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
      (.binary .floorDiv x (.integer 1))) = .ok (.boolean Bool.true) := by
    rw [eval_le_int_int64 (eval_minI32 f) hint, decide_eq_true hge]
  have hle2 : Expr.eval f (.binary .le (.binary .floorDiv x (.integer 1)) (.integer 2147483647)) =
      .ok (.boolean Bool.true) := by
    rw [eval_le_int64_int hint (eval_maxI32 f), decide_eq_true hle]
  have hand := eval_and_bool hle1 hle2
  unfold castInt32Expr
  rw [eval_ite_true hand]
  exact hint

/-- UNSIGNED (#2596). Fail-closed signed int32 overflow of `castInt32Expr` on any valid `.int64`
outside `[-2^31, 2^31)`. -/
theorem eval_castInt32_int64_overflow {f : Expr.Frame} {x : Value} {i : Int}
    (hx : Expr.eval f x = .ok (.int64 i))
    (h64lo : -(2 ^ 63 : Int) ≤ i) (h64hi : i < 2 ^ 63)
    (hout : i < -(2 ^ 31 : Int) ∨ (2 ^ 31 : Int) ≤ i) :
    Expr.eval f (castInt32Expr x) = .error "signed int32 overflow" := by
  have hint := eval_floorDiv1_int64 hx h64lo h64hi
  have hpow : (2 ^ 31 : Int) = 2147483648 := by norm_num
  have hle1_eq := eval_le_int_int64 (eval_minI32 f) hint
  have hle2_eq := eval_le_int64_int hint (eval_maxI32 f)
  have hand : Expr.eval f (.binary .and
      (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
        (.binary .floorDiv x (.integer 1)))
      (.binary .le (.binary .floorDiv x (.integer 1)) (.integer 2147483647))) =
      .ok (.boolean Bool.false) := by
    rcases hout with hlt | hge
    · have hf1 : ¬((-2147483648 : Int) ≤ i) := by omega
      rw [decide_eq_false hf1] at hle1_eq
      exact eval_and_false_left hle1_eq
    · have ht1 : (-2147483648 : Int) ≤ i := by omega
      have hf2 : ¬(i ≤ 2147483647) := by omega
      rw [decide_eq_true ht1] at hle1_eq
      rw [decide_eq_false hf2] at hle2_eq
      exact eval_and_bool hle1_eq hle2_eq
  unfold castInt32Expr
  rw [eval_ite_false hand]
  exact eval_overflowI32 f

/-- UNSIGNED (#2596). `castInt32Expr` fails closed on floating operands with
`"unsupported operator on floating operands"`. -/
theorem eval_castInt32_float_error {f : Expr.Frame} {F : Expr.Floats} {x : Value}
    {d : FloatDType} {v : WithBot ℝ}
    (hf : f.floats = some F)
    (hx : Expr.eval f x = .ok (.float d v)) :
    Expr.eval f (castInt32Expr x) = .error "unsupported operator on floating operands" := by
  have herr := eval_floorDiv1_float_error hf hx
  have hmin := eval_minI32 f
  have hle1 : Expr.eval f (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
      (.binary .floorDiv x (.integer 1))) =
      .error "unsupported operator on floating operands" := by
    rw [Expr.eval]
    · rw [hmin, herr]
      rfl
    all_goals intro h; cases h
  have hand : Expr.eval f (.binary .and
      (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
        (.binary .floorDiv x (.integer 1)))
      (.binary .le (.binary .floorDiv x (.integer 1)) (.integer 2147483647))) =
      .error "unsupported operator on floating operands" := by
    rw [Expr.eval]
    rw [hle1]
    rfl
  unfold castInt32Expr
  rw [Expr.eval]
  rw [hand]
  rfl

/-- UNSIGNED (#2596). `castInt32Expr` fails closed on boolean operands with
`"incompatible scalar operands"`. -/
theorem eval_castInt32_bool_error {f : Expr.Frame} {x : Value} {b : Bool}
    (hx : Expr.eval f x = .ok (.boolean b)) :
    Expr.eval f (castInt32Expr x) = .error "incompatible scalar operands" := by
  have herr := eval_floorDiv1_bool_error hx
  have hmin := eval_minI32 f
  have hle1 : Expr.eval f (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
      (.binary .floorDiv x (.integer 1))) = .error "incompatible scalar operands" := by
    rw [Expr.eval]
    · rw [hmin, herr]
      rfl
    all_goals intro h; cases h
  have hand : Expr.eval f (.binary .and
      (.binary .le (.binary .sub (.neg (.integer 2147483647)) (.integer 1))
        (.binary .floorDiv x (.integer 1)))
      (.binary .le (.binary .floorDiv x (.integer 1)) (.integer 2147483647))) =
      .error "incompatible scalar operands" := by
    rw [Expr.eval]
    rw [hle1]
    rfl
  unfold castInt32Expr
  rw [Expr.eval]
  rw [hand]
  rfl

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castInt64Expr` on in-range `.integer`
operands. -/
theorem eval_castInt64_int {f : Expr.Frame} {x : Value} {i : Int}
    (hx : Expr.eval f x = .ok (.integer i))
    (hlo : -(2 ^ 31 : Int) ≤ i) (hhi : i < 2 ^ 31) :
    Expr.eval f (castInt64Expr x) = .ok (.integer i) :=
  eval_floorDiv1_int hx hlo hhi

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castInt64Expr` on in-range `.int64`
operands. -/
theorem eval_castInt64_int64 {f : Expr.Frame} {x : Value} {i : Int}
    (hx : Expr.eval f x = .ok (.int64 i))
    (hlo : -(2 ^ 63 : Int) ≤ i) (hhi : i < 2 ^ 63) :
    Expr.eval f (castInt64Expr x) = .ok (.int64 i) :=
  eval_floorDiv1_int64 hx hlo hhi

/-- UNSIGNED (#2596). `castInt64Expr` fails closed on floating operands with
`"unsupported operator on floating operands"`. -/
theorem eval_castInt64_float_error {f : Expr.Frame} {F : Expr.Floats} {x : Value}
    {d : FloatDType} {v : WithBot ℝ}
    (hf : f.floats = some F)
    (hx : Expr.eval f x = .ok (.float d v)) :
    Expr.eval f (castInt64Expr x) = .error "unsupported operator on floating operands" :=
  eval_floorDiv1_float_error hf hx

/-- UNSIGNED (#2596). `castInt64Expr` fails closed on boolean operands with
`"incompatible scalar operands"`. -/
theorem eval_castInt64_bool_error {f : Expr.Frame} {x : Value} {b : Bool}
    (hx : Expr.eval f x = .ok (.boolean b)) :
    Expr.eval f (castInt64Expr x) = .error "incompatible scalar operands" :=
  eval_floorDiv1_bool_error hx

/-! ## 6. Launch composition wrappers (`Nested` and `Unroll`) -/

/-- UNSIGNED (#2596). `Nested.rewrittenLaunchAt` preceded by `rewriteCastL`. -/
noncomputable def rewrittenLaunchAtWithCast
    (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  Nested.rewrittenLaunchAt plan env σ threads outer (rewriteCastL body) signals floats

/-- UNSIGNED (#2596). On cast-free bodies, `rewrittenLaunchAtWithCast` is identically
`Nested.rewrittenLaunchAt`. -/
theorem rewrittenLaunchAtWithCast_of_not_hasCast
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : hasCastL body = Bool.false) :
    rewrittenLaunchAtWithCast plan env σ threads outer body signals floats =
      Nested.rewrittenLaunchAt plan env σ threads outer body signals floats := by
  simp only [rewrittenLaunchAtWithCast, rewriteCastL_of_not_hasCast body h]

/-- UNSIGNED (#2596). Participating thread program of `rewrittenLaunchAtWithCast`. -/
theorem rewrittenLaunchAtWithCast_program
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer (rewriteCastL body) = .ok (allocs, code))
    (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAtWithCast plan env σ threads outer body signals floats).program
        a.threadAgent =
      Unroll.program (Nested.entry allocs a).worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Nested.rewrittenLaunchAt_program hb h

/-- UNSIGNED (#2596). Participating thread start cursor of `rewrittenLaunchAtWithCast`. -/
theorem rewrittenLaunchAtWithCast_start_pre
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer (rewriteCastL body) = .ok (allocs, code))
    (h : threads a.threadAgent = some a) (hu : ThreadReturn.uniformCheck code = .ok ()) :
    (rewrittenLaunchAtWithCast plan env σ threads outer body signals floats).start
        a.threadAgent =
      some (Nested.generatedStart (Nested.entry allocs a) σ code signals floats) :=
  Nested.rewrittenLaunchAt_start_pre hb h hu

/-- UNSIGNED (#2596). Footprint soundness of `rewrittenLaunchAtWithCast` at scoped cursors. -/
theorem rewrittenLaunchAtWithCast_footprints
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : Nested.launchBody outer (rewriteCastL body) = .ok (allocs, code))
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAtWithCast plan env σ threads outer body signals floats).program
      actor).segment pc).FootprintSound :=
  Nested.rewrittenLaunchAt_footprints hb actor pc hs

/-- UNSIGNED (#2596). `Unroll.program_frame` lifted to `rewrittenLaunchAtWithCast`. -/
theorem rewrittenLaunchAtWithCast_program_frame
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer (rewriteCastL body) = .ok (allocs, code))
    (h : threads a.threadAgent = some a) {p : Cursor}
    (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((rewrittenLaunchAtWithCast plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((rewrittenLaunchAtWithCast plan env σ threads outer body signals
          floats).program a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((rewrittenLaunchAtWithCast plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((rewrittenLaunchAtWithCast plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).reads τ =
      (((rewrittenLaunchAtWithCast plan env σ threads outer body signals
          floats).program a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((rewrittenLaunchAtWithCast plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).writes τ =
      (((rewrittenLaunchAtWithCast plan env σ threads outer body signals
          floats).program a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((rewrittenLaunchAtWithCast plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((rewrittenLaunchAtWithCast plan env σ threads outer body signals
            floats).program a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((rewrittenLaunchAtWithCast plan env σ threads outer body signals
        floats).program a.threadAgent).next (.ok p) τ =
      ((rewrittenLaunchAtWithCast plan env σ threads outer body signals
          floats).program a.threadAgent).next (.ok p) σ₁ := by
  have hp := rewrittenLaunchAtWithCast_program (plan := plan)
    (env := env) (σ := σ) (threads := threads) (outer := outer) (body := body)
    (signals := signals) (floats := floats) hb h
  rw [hp] at hrun hag ⊢
  have hk : ContractsSoundAt (Nested.entry allocs a).worker
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
    have hm : (Nested.entry allocs a).worker.mode = a.worker.mode := by cases allocs <;> rfl
    have hsup : (Nested.entry allocs a).worker.support = a.worker.support := by cases allocs <;> rfl
    have hrnd : (Nested.entry allocs a).worker.rounding = a.worker.rounding := by cases allocs <;> rfl
    rw [← hm, ← hsup, ← hrnd]
    exact contractsSoundAt_threadLibraryAt (Nested.entry allocs a).worker plan
  have hagent : (Nested.entry allocs a).worker.agent = a.threadAgent := by
    cases allocs <;> rfl
  have ha : AllocsScoped (Nested.entry allocs a).worker := thread_allocsScoped _ _ _
  have hs' : Expr.Scoped (Nested.entry allocs a).worker.agent p.names := hagent.symm ▸ hs
  have hl' : DistState.SameLocal (Nested.entry allocs a).worker.agent σ₁ τ := hagent.symm ▸ hl
  simpa only [hagent] using Unroll.program_frame hk ha hs' hrun hag hl'

/-- UNSIGNED (#2596). `Unroll.threadLaunchLib` preceded by `rewriteCastL`. -/
noncomputable def unrollThreadLaunchLibWithCast
    (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  Unroll.threadLaunchLib env σ threads (rewriteCastL body) signals floats lib

/-- UNSIGNED (#2596). On cast-free bodies, `unrollThreadLaunchLibWithCast` is identically
`Unroll.threadLaunchLib`. -/
theorem unrollThreadLaunchLibWithCast_of_not_hasCast
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} (h : hasCastL body = Bool.false) :
    unrollThreadLaunchLibWithCast env σ threads body signals floats lib =
      Unroll.threadLaunchLib env σ threads body signals floats lib := by
  simp only [unrollThreadLaunchLibWithCast, rewriteCastL_of_not_hasCast body h]

/-- UNSIGNED (#2596). Footprint soundness of `unrollThreadLaunchLibWithCast` for every actor. -/
theorem unrollThreadLaunchLibWithCast_footprints
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} (actor : Agent) (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchLibWithCast env σ threads body signals floats lib).program
      actor).segment pc).FootprintSound :=
  Unroll.threadLaunchLib_footprints actor pc hk hs

/-- UNSIGNED (#2596). Per-thread footprint soundness of `unrollThreadLaunchLibWithCast`. -/
theorem unrollThreadLaunchLibWithCast_sound_lib
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a))
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchLibWithCast env σ threads body signals floats lib).program
      a.threadAgent).segment pc).FootprintSound :=
  unrollThreadLaunchLibWithCast_footprints a.threadAgent pc
    (fun a' ha' => by rw [h] at ha'; cases ha'; exact hk)
    (fun a' p ha' hp => by rw [h] at ha'; cases ha'; exact hs p hp)

/-- UNSIGNED (#2596). `Unroll.program_frame` lifted to `unrollThreadLaunchLibWithCast`. -/
theorem unrollThreadLaunchLibWithCast_program_frame
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a))
    {p : Cursor} (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((unrollThreadLaunchLibWithCast env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((unrollThreadLaunchLibWithCast env σ threads body signals floats
          lib).program a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((unrollThreadLaunchLibWithCast env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((unrollThreadLaunchLibWithCast env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).reads τ =
      (((unrollThreadLaunchLibWithCast env σ threads body signals floats
          lib).program a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((unrollThreadLaunchLibWithCast env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).writes τ =
      (((unrollThreadLaunchLibWithCast env σ threads body signals floats
          lib).program a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((unrollThreadLaunchLibWithCast env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((unrollThreadLaunchLibWithCast env σ threads body signals floats
            lib).program a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((unrollThreadLaunchLibWithCast env σ threads body signals floats
        lib).program a.threadAgent).next (.ok p) τ =
      ((unrollThreadLaunchLibWithCast env σ threads body signals floats
          lib).program a.threadAgent).next (.ok p) σ₁ := by
  have hp : (unrollThreadLaunchLibWithCast env σ threads body signals floats
      lib).program a.threadAgent = Unroll.program a.worker a.signalRegion (lib a) :=
    Unroll.threadLaunchLib_program h
  rw [hp] at hrun hag ⊢
  exact Unroll.program_frame hk (thread_allocsScoped _ _ _) hs hrun hag hl

/-- UNSIGNED (#2596). `Unroll.threadLaunch` preceded by `rewriteCastL`. -/
noncomputable def unrollThreadLaunchWithCast
    (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  Unroll.threadLaunch env σ threads (rewriteCastL body) signals floats

/-- UNSIGNED (#2596). On cast-free bodies, `unrollThreadLaunchWithCast` is identically
`Unroll.threadLaunch`. -/
theorem unrollThreadLaunchWithCast_of_not_hasCast
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : hasCastL body = Bool.false) :
    unrollThreadLaunchWithCast env σ threads body signals floats =
      Unroll.threadLaunch env σ threads body signals floats := by
  simp only [unrollThreadLaunchWithCast, rewriteCastL_of_not_hasCast body h]

/-- UNSIGNED (#2596). Footprint soundness of `unrollThreadLaunchWithCast` for a participating
thread. -/
theorem unrollThreadLaunchWithCast_sound_lib
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchWithCast env σ threads body signals floats).program
      a.threadAgent).segment pc).FootprintSound :=
  Unroll.threadLaunch_sound h (thread_allocsScoped _ _ _) hs

/-- UNSIGNED (#2596). `Unroll.program_frame` lifted to `unrollThreadLaunchWithCast`. -/
theorem unrollThreadLaunchWithCast_program_frame
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {a : ScaleArgs} (h : threads a.threadAgent = some a)
    {p : Cursor} (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((unrollThreadLaunchWithCast env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((unrollThreadLaunchWithCast env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((unrollThreadLaunchWithCast env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((unrollThreadLaunchWithCast env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).reads τ =
      (((unrollThreadLaunchWithCast env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((unrollThreadLaunchWithCast env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).writes τ =
      (((unrollThreadLaunchWithCast env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((unrollThreadLaunchWithCast env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((unrollThreadLaunchWithCast env σ threads body signals floats).program
            a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((unrollThreadLaunchWithCast env σ threads body signals floats).program
        a.threadAgent).next (.ok p) τ =
      ((unrollThreadLaunchWithCast env σ threads body signals floats).program
          a.threadAgent).next (.ok p) σ₁ := by
  have hp : (unrollThreadLaunchWithCast env σ threads body signals floats).program
      a.threadAgent = Unroll.program a.worker a.signalRegion := by
    simp only [unrollThreadLaunchWithCast, Unroll.threadLaunch, h, if_true]
  rw [hp] at hrun hag ⊢
  exact Unroll.program_frame (contractsSoundAt_libraryAt a.worker) (thread_allocsScoped _ _ _) hs
    hrun hag hl

end CastRewrite
end VeriTile.TileLang.Scale
