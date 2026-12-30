import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.CursorMetaWorker

/-! UNSIGNED (#2596). P3 (rem.) `T.cast` / `T.Cast` source-to-source rewrite pass and
`Nested` / `Unroll` launch composition.

Leaves `DSL/Expr.lean`, `ScalarRewrite.lean`, `LaunchRewrite.lean`, and every signed/frozen
definition untouched. Rewrites both `T.cast(val, dtype)` and `T.Cast(dtype, val)` (with optional
`dtypeAliases` such as `(`accum_dtype, "float32")` for D4/D5 `T.cast(peer_stage[i, j], accum_dtype)`)
for three admitted widening / range-checked target dtypes:

1. **`"float32"` / `T.float32`**: rewrites `T.cast(x', "float32")` to `.binary .add (.decimal "0.0") x'`.
   Under `Expr.Floats.real R`, `Expr.eval` computes `.float .fp32 (R.roundW .fp32 v)` for `.fp16`,
   `.bf16`, `.integer`, and `.int64`, is the exact identity `.float .fp32 v` on `.fp32`, and fails
   closed on `.boolean` (`"incompatible scalar operands"`) and when `f.floats = none`
   (`"floating-point evaluation needs Program.evalFloatThread"`).

2. **`"int32"` / `T.int32`**: rewrites `T.cast(x', "int32")` to the fail-closed signed int32
   range guard:
   ```
   intX     := x' // 1
   minI32   := -2147483647 - 1
   maxI32   := 2147483647
   inRange  := (minI32 <= intX) and (intX <= maxI32)
   overflow := maxI32 + 1
   T.if_then_else(inRange, intX, overflow)
   ```
   - On `.integer i` with `-2^31 ≤ i < 2^31`, evaluates to `.integer i`.
   - On `.int64 i` with `-2^31 ≤ i < 2^31`, evaluates to `.int64 i`. Note that `Expr.eval` retains
     the `.int64` scalar tag rather than narrowing the tag to `.integer`, so comparisons such as
     K25 `DD:385` (`recv_expert_begin <= T.cast(idx_value, "int32") and
     T.cast(idx_value, "int32") < recv_expert_end`) and int64 arithmetic behave identically, while
     assigning the result directly to an `int32` `T.alloc_var` remains refused by `Expr.assign`'s
     strict scalar-tag check.
   - On `.int64 i` with `-2^63 ≤ i < 2^63` and `i < -2^31 ∨ 2^31 ≤ i`, evaluates `overflow` and
     fails closed with `"signed int32 overflow"` (never silently wraps or ignores truncation).
   - On `.float ..` (with `f.floats = some F`), `intX` fails closed with
     `"unsupported operator on floating operands"`. On `.boolean ..`, `intX` fails closed with
     `"incompatible scalar operands"`.
   - Although `x'` appears in both `inRange` and `intX`, `Expr.eval` is pure and read-only
     (`f.memory` is unchanged and `Expr.evalReads` of `x'` is identical across occurrences).

3. **`"int64"` / `T.int64`**: rewrites `T.cast(x', "int64")` to `.binary .floorDiv x' (.integer 1)`.
   Preserves exact integer values for `.integer` and `.int64` and fails closed on floats and
   booleans. Note that `Expr.eval` has no pure int32-to-int64 tag widener without an int64 operand,
   so `.integer` inputs retain the `.integer` tag and still widen to `.int64` whenever combined
   with any `.int64` operand via `Expr.binary`.

All other casts (`"float16"`, `"bfloat16"`, `"uint32"`, `"bool"`, unknown dtypes, wrong arity, or
unresolved dtype identifiers) are left unchanged so `Expr.eval` continues to fail closed with
`"unsupported scalar expression"`.

**`uint32` (`TileDType.nat`) boundary:** `Expr.read` refuses reading a `TileDType.nat` buffer cell
(`"unsupported buffer element dtype"`), so `T.cast(old_cnt, "int32")` on a `uint32` `T.atom_add`
result buffer (K19 / D4Gather / D5Gather) remains refused until `Expr.read` or a dedicated
`uint32` bridge handles `.nat` cells. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Exec

namespace CastRewrite

/-! ## 1. Target dtype recognition and cast emission -/

/-- UNSIGNED (#2596). Admitted widening / range-checked scalar cast targets. -/
inductive CastTarget where
  | float32
  | int32
  | int64
  deriving Repr, BEq, DecidableEq

/-- UNSIGNED (#2596). Parse a TileLang dtype string into an admitted `CastTarget`. -/
def targetDTypeOfString : String → Option CastTarget
  | "float32" => some .float32
  | "int32" => some .int32
  | "int64" => some .int64
  | _ => none

/-- UNSIGNED (#2596). Recognize an admitted target dtype spelling, resolving optional identifier
aliases (`dtypeAliases`, e.g. `(`accum_dtype, "float32")`). Narrowing float dtypes (`"float16"`,
`"bfloat16"`), `"uint32"`, `"bool"`, and unknown or unbound identifiers return `none`. -/
def targetDType? (dtypeAliases : List (Name × String) := []) : Value → Option CastTarget
  | .string s => targetDTypeOfString s
  | .ident `T.float32 => some .float32
  | .ident `T.int32 => some .int32
  | .ident `T.int64 => some .int64
  | .ident n => (dtypeAliases.lookup n).bind targetDTypeOfString
  | _ => none

/-- UNSIGNED (#2596). Extract `(arg, target)` from `T.cast(val, dtype)` or `T.Cast(dtype, val)`. -/
def extractCast? (dtypeAliases : List (Name × String) := []) (callee : Name)
    (args : List Argument) : Option (Value × CastTarget) :=
  match callee, args with
  | `T.cast, [.pos x, .pos ty]
  | `T.cast, [.pos x, .keyword `dtype ty]
  | `T.cast, [.keyword `value x, .keyword `dtype ty] =>
    (targetDType? dtypeAliases ty).map (x, ·)
  | `T.Cast, [.pos ty, .pos x]
  | `T.Cast, [.pos ty, .keyword `value x]
  | `T.Cast, [.keyword `dtype ty, .keyword `value x] =>
    (targetDType? dtypeAliases ty).map (x, ·)
  | _, _ => none

/-- UNSIGNED (#2596). `float32` cast lowering: `0.0 + x`. -/
def castFloat32Expr (x : Value) : Value :=
  .binary .add (.decimal "0.0") x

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

/-- UNSIGNED (#2596). Emit the source-to-source replacement for an admitted `CastTarget`. -/
def emitCast (t : CastTarget) (x : Value) : Value :=
  match t with
  | .float32 => castFloat32Expr x
  | .int32 => castInt32Expr x
  | .int64 => castInt64Expr x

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
/-- UNSIGNED (#2596). Recursively rewrite admitted `T.cast` / `T.Cast` calls in a `Value`,
leaving unadmitted casts untouched. -/
def rewriteCastV (dtypeAliases : List (Name × String) := []) : Value → Value
  | .ident n => .ident n
  | .integer n => .integer n
  | .decimal s => .decimal s
  | .string s => .string s
  | .boolean b => .boolean b
  | .tuple xs => .tuple (rewriteCastVs dtypeAliases xs)
  | .list xs => .list (rewriteCastVs dtypeAliases xs)
  | .index b cs => .index b (rewriteCastIdx dtypeAliases cs)
  | .neg x => .neg (rewriteCastV dtypeAliases x)
  | .not x => .not (rewriteCastV dtypeAliases x)
  | .binary op x y => .binary op (rewriteCastV dtypeAliases x) (rewriteCastV dtypeAliases y)
  | .conditional y c n =>
    .conditional (rewriteCastV dtypeAliases y) (rewriteCastV dtypeAliases c)
      (rewriteCastV dtypeAliases n)
  | .call callee args =>
    let args' := rewriteCastArgs dtypeAliases args
    match extractCast? dtypeAliases callee args' with
    | some (x', t) => emitCast t x'
    | none => .call callee args'
  | .layout s cs m => .layout (rewriteCastV dtypeAliases s) cs (rewriteCastV dtypeAliases m)
  | .layoutMap b l => .layoutMap b (rewriteCastV dtypeAliases l)
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts in a list of values. -/
def rewriteCastVs (dtypeAliases : List (Name × String) := []) : List Value → List Value
  | [] => []
  | v :: vs => rewriteCastV dtypeAliases v :: rewriteCastVs dtypeAliases vs
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts in an argument list. -/
def rewriteCastArgs (dtypeAliases : List (Name × String) := []) : List Argument → List Argument
  | [] => []
  | .pos v :: args => .pos (rewriteCastV dtypeAliases v) :: rewriteCastArgs dtypeAliases args
  | .keyword k v :: args =>
    .keyword k (rewriteCastV dtypeAliases v) :: rewriteCastArgs dtypeAliases args
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts in a subscript list. -/
def rewriteCastIdx (dtypeAliases : List (Name × String) := []) : List Index → List Index
  | [] => []
  | .atIndex v :: cs => .atIndex (rewriteCastV dtypeAliases v) :: rewriteCastIdx dtypeAliases cs
  | .slice lo hi :: cs =>
    .slice (rewriteCastOpt dtypeAliases lo) (rewriteCastOpt dtypeAliases hi) ::
      rewriteCastIdx dtypeAliases cs
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts in an optional value. -/
def rewriteCastOpt (dtypeAliases : List (Name × String) := []) : Option Value → Option Value
  | none => none
  | some v => some (rewriteCastV dtypeAliases v)
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

/-- UNSIGNED (#2596). Rewrite admitted casts in an assignment target `Place`. -/
def rewriteCastPlace (dtypeAliases : List (Name × String) := []) : Place → Place
  | .variable n => .variable n
  | .index b cs => .index b (rewriteCastIdx dtypeAliases cs)
  | .unpack ns => .unpack ns

mutual
/-- UNSIGNED (#2596). Rewrite admitted casts throughout a `Statement`. -/
def rewriteCastS (dtypeAliases : List (Name × String) := []) : Statement → Statement
  | .assign dst v => .assign (rewriteCastPlace dtypeAliases dst) (rewriteCastV dtypeAliases v)
  | .annotate n sh ty =>
    .annotate n (rewriteCastV dtypeAliases sh) (rewriteCastV dtypeAliases ty)
  | .update dst op v =>
    .update (rewriteCastPlace dtypeAliases dst) op (rewriteCastV dtypeAliases v)
  | .invoke callee args => .invoke callee (rewriteCastArgs dtypeAliases args)
  | .ret v => .ret (rewriteCastV dtypeAliases v)
  | .branch c y n =>
    .branch (rewriteCastV dtypeAliases c) (rewriteCastL dtypeAliases y)
      (rewriteCastL dtypeAliases n)
  | .loop bs it args body =>
    .loop bs it (rewriteCastArgs dtypeAliases args) (rewriteCastL dtypeAliases body)
  | .kernel grid bs body =>
    .kernel (rewriteCastArgs dtypeAliases grid) bs (rewriteCastL dtypeAliases body)
  | .role n body => .role (rewriteCastV dtypeAliases n) (rewriteCastL dtypeAliases body)
  | .assertStatic c msg => .assertStatic (rewriteCastV dtypeAliases c) msg
  | .whileLoop c body => .whileLoop (rewriteCastV dtypeAliases c) (rewriteCastL dtypeAliases body)
  | .breakLoop => .breakLoop
  | .continueLoop => .continueLoop
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Rewrite admitted casts throughout a statement list. -/
def rewriteCastL (dtypeAliases : List (Name × String) := []) : List Statement → List Statement
  | [] => []
  | s :: ss => rewriteCastS dtypeAliases s :: rewriteCastL dtypeAliases ss
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-! ## 4. Cast-free identity metatheorems -/

private theorem extractCast_none_of_not_cast (dtypeAliases : List (Name × String))
    {callee : Name} (h1 : callee ≠ `T.cast) (h2 : callee ≠ `T.Cast) (args : List Argument) :
    extractCast? dtypeAliases callee args = none := by
  unfold extractCast?
  split <;> simp_all

mutual
/-- UNSIGNED (#2596). Cast-free values are identically unchanged by `rewriteCastV`. -/
theorem rewriteCastV_of_not_hasCast (dtypeAliases : List (Name × String)) :
    ∀ (v : Value), hasCastV v = Bool.false → rewriteCastV dtypeAliases v = v
  | .ident _, _ => by simp [rewriteCastV]
  | .integer _, _ => by simp [rewriteCastV]
  | .decimal _, _ => by simp [rewriteCastV]
  | .string _, _ => by simp [rewriteCastV]
  | .boolean _, _ => by simp [rewriteCastV]
  | .tuple xs, h => by
    simp [rewriteCastV, rewriteCastVs_of_not_hasCast dtypeAliases xs (by simpa [hasCastV] using h)]
  | .list xs, h => by
    simp [rewriteCastV, rewriteCastVs_of_not_hasCast dtypeAliases xs (by simpa [hasCastV] using h)]
  | .index b cs, h => by
    simp [rewriteCastV, rewriteCastIdx_of_not_hasCast dtypeAliases cs (by simpa [hasCastV] using h)]
  | .neg x, h => by
    simp [rewriteCastV, rewriteCastV_of_not_hasCast dtypeAliases x (by simpa [hasCastV] using h)]
  | .not x, h => by
    simp [rewriteCastV, rewriteCastV_of_not_hasCast dtypeAliases x (by simpa [hasCastV] using h)]
  | .binary op x y, h => by
    have h' : hasCastV x = Bool.false ∧ hasCastV y = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    simp [rewriteCastV, rewriteCastV_of_not_hasCast dtypeAliases x h'.1,
      rewriteCastV_of_not_hasCast dtypeAliases y h'.2]
  | .conditional y c n, h => by
    have h' : (hasCastV y = Bool.false ∧ hasCastV c = Bool.false) ∧ hasCastV n = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    simp [rewriteCastV, rewriteCastV_of_not_hasCast dtypeAliases y h'.1.1,
      rewriteCastV_of_not_hasCast dtypeAliases c h'.1.2,
      rewriteCastV_of_not_hasCast dtypeAliases n h'.2]
  | .call callee args, h => by
    have h' : ((callee == `T.cast) = Bool.false ∧ (callee == `T.Cast) = Bool.false) ∧
        hasCastArgs args = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    have hc1 : callee ≠ `T.cast := by simpa [beq_eq_false_iff_ne] using h'.1.1
    have hc2 : callee ≠ `T.Cast := by simpa [beq_eq_false_iff_ne] using h'.1.2
    have ha := rewriteCastArgs_of_not_hasCast dtypeAliases args h'.2
    simp [rewriteCastV, ha, extractCast_none_of_not_cast dtypeAliases hc1 hc2 args]
  | .layout s cs m, h => by
    have h' : hasCastV s = Bool.false ∧ hasCastV m = Bool.false := by
      simpa [hasCastV, Bool.or_eq_false_iff] using h
    simp [rewriteCastV, rewriteCastV_of_not_hasCast dtypeAliases s h'.1,
      rewriteCastV_of_not_hasCast dtypeAliases m h'.2]
  | .layoutMap b l, h => by
    simp [rewriteCastV, rewriteCastV_of_not_hasCast dtypeAliases l (by simpa [hasCastV] using h)]
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

theorem rewriteCastVs_of_not_hasCast (dtypeAliases : List (Name × String)) :
    ∀ (vs : List Value), hasCastVs vs = Bool.false → rewriteCastVs dtypeAliases vs = vs
  | [], _ => by simp [rewriteCastVs]
  | v :: vs, h => by
    have h' : hasCastV v = Bool.false ∧ hasCastVs vs = Bool.false := by
      simpa [hasCastVs, Bool.or_eq_false_iff] using h
    simp [rewriteCastVs, rewriteCastV_of_not_hasCast dtypeAliases v h'.1,
      rewriteCastVs_of_not_hasCast dtypeAliases vs h'.2]
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

theorem rewriteCastArgs_of_not_hasCast (dtypeAliases : List (Name × String)) :
    ∀ (args : List Argument), hasCastArgs args = Bool.false →
      rewriteCastArgs dtypeAliases args = args
  | [], _ => by simp [rewriteCastArgs]
  | .pos v :: args, h => by
    have h' : hasCastV v = Bool.false ∧ hasCastArgs args = Bool.false := by
      simpa [hasCastArgs, Bool.or_eq_false_iff] using h
    simp [rewriteCastArgs, rewriteCastV_of_not_hasCast dtypeAliases v h'.1,
      rewriteCastArgs_of_not_hasCast dtypeAliases args h'.2]
  | .keyword k v :: args, h => by
    have h' : hasCastV v = Bool.false ∧ hasCastArgs args = Bool.false := by
      simpa [hasCastArgs, Bool.or_eq_false_iff] using h
    simp [rewriteCastArgs, rewriteCastV_of_not_hasCast dtypeAliases v h'.1,
      rewriteCastArgs_of_not_hasCast dtypeAliases args h'.2]
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

theorem rewriteCastIdx_of_not_hasCast (dtypeAliases : List (Name × String)) :
    ∀ (cs : List Index), hasCastIdx cs = Bool.false → rewriteCastIdx dtypeAliases cs = cs
  | [], _ => by simp [rewriteCastIdx]
  | .atIndex v :: cs, h => by
    have h' : hasCastV v = Bool.false ∧ hasCastIdx cs = Bool.false := by
      simpa [hasCastIdx, Bool.or_eq_false_iff] using h
    simp [rewriteCastIdx, rewriteCastV_of_not_hasCast dtypeAliases v h'.1,
      rewriteCastIdx_of_not_hasCast dtypeAliases cs h'.2]
  | .slice lo hi :: cs, h => by
    have h' : (hasCastOpt lo = Bool.false ∧ hasCastOpt hi = Bool.false) ∧
        hasCastIdx cs = Bool.false := by
      simpa [hasCastIdx, Bool.or_eq_false_iff] using h
    simp [rewriteCastIdx, rewriteCastOpt_of_not_hasCast dtypeAliases lo h'.1.1,
      rewriteCastOpt_of_not_hasCast dtypeAliases hi h'.1.2,
      rewriteCastIdx_of_not_hasCast dtypeAliases cs h'.2]
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

theorem rewriteCastOpt_of_not_hasCast (dtypeAliases : List (Name × String)) :
    ∀ (o : Option Value), hasCastOpt o = Bool.false → rewriteCastOpt dtypeAliases o = o
  | none, _ => by simp [rewriteCastOpt]
  | some v, h => by
    simp [rewriteCastOpt, rewriteCastV_of_not_hasCast dtypeAliases v (by simpa [hasCastOpt] using h)]
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

/-- UNSIGNED (#2596). Cast-free places are unchanged by `rewriteCastPlace`. -/
theorem rewriteCastPlace_of_not_hasCast (dtypeAliases : List (Name × String)) :
    ∀ (p : Place), hasCastPlace p = Bool.false → rewriteCastPlace dtypeAliases p = p
  | .variable _, _ => by simp [rewriteCastPlace]
  | .unpack _, _ => by simp [rewriteCastPlace]
  | .index b cs, h => by
    simp [rewriteCastPlace,
      rewriteCastIdx_of_not_hasCast dtypeAliases cs (by simpa [hasCastPlace] using h)]

mutual
/-- UNSIGNED (#2596). Cast-free statements are identically unchanged by `rewriteCastS`. -/
theorem rewriteCastS_of_not_hasCast (dtypeAliases : List (Name × String)) :
    ∀ (s : Statement), hasCastS s = Bool.false → rewriteCastS dtypeAliases s = s
  | .assign dst v, h => by
    have h' : hasCastPlace dst = Bool.false ∧ hasCastV v = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastPlace_of_not_hasCast dtypeAliases dst h'.1,
      rewriteCastV_of_not_hasCast dtypeAliases v h'.2]
  | .annotate n sh ty, h => by
    have h' : hasCastV sh = Bool.false ∧ hasCastV ty = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastV_of_not_hasCast dtypeAliases sh h'.1,
      rewriteCastV_of_not_hasCast dtypeAliases ty h'.2]
  | .update dst op v, h => by
    have h' : hasCastPlace dst = Bool.false ∧ hasCastV v = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastPlace_of_not_hasCast dtypeAliases dst h'.1,
      rewriteCastV_of_not_hasCast dtypeAliases v h'.2]
  | .invoke callee args, h => by
    simp [rewriteCastS,
      rewriteCastArgs_of_not_hasCast dtypeAliases args (by simpa [hasCastS] using h)]
  | .ret v, h => by
    simp [rewriteCastS, rewriteCastV_of_not_hasCast dtypeAliases v (by simpa [hasCastS] using h)]
  | .branch c y n, h => by
    have h' : (hasCastV c = Bool.false ∧ hasCastL y = Bool.false) ∧ hasCastL n = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastV_of_not_hasCast dtypeAliases c h'.1.1,
      rewriteCastL_of_not_hasCast dtypeAliases y h'.1.2,
      rewriteCastL_of_not_hasCast dtypeAliases n h'.2]
  | .loop bs it args body, h => by
    have h' : hasCastArgs args = Bool.false ∧ hasCastL body = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastArgs_of_not_hasCast dtypeAliases args h'.1,
      rewriteCastL_of_not_hasCast dtypeAliases body h'.2]
  | .kernel grid bs body, h => by
    have h' : hasCastArgs grid = Bool.false ∧ hasCastL body = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastArgs_of_not_hasCast dtypeAliases grid h'.1,
      rewriteCastL_of_not_hasCast dtypeAliases body h'.2]
  | .role n body, h => by
    have h' : hasCastV n = Bool.false ∧ hasCastL body = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastV_of_not_hasCast dtypeAliases n h'.1,
      rewriteCastL_of_not_hasCast dtypeAliases body h'.2]
  | .assertStatic c msg, h => by
    simp [rewriteCastS, rewriteCastV_of_not_hasCast dtypeAliases c (by simpa [hasCastS] using h)]
  | .whileLoop c body, h => by
    have h' : hasCastV c = Bool.false ∧ hasCastL body = Bool.false := by
      simpa [hasCastS, Bool.or_eq_false_iff] using h
    simp [rewriteCastS, rewriteCastV_of_not_hasCast dtypeAliases c h'.1,
      rewriteCastL_of_not_hasCast dtypeAliases body h'.2]
  | .breakLoop, _ => by simp [rewriteCastS]
  | .continueLoop, _ => by simp [rewriteCastS]
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

/-- UNSIGNED (#2596). Cast-free statement lists are identically unchanged by `rewriteCastL`. -/
theorem rewriteCastL_of_not_hasCast (dtypeAliases : List (Name × String)) :
    ∀ (ss : List Statement), hasCastL ss = Bool.false → rewriteCastL dtypeAliases ss = ss
  | [], _ => by simp [rewriteCastL]
  | s :: ss, h => by
    have h' : hasCastS s = Bool.false ∧ hasCastL ss = Bool.false := by
      simpa [hasCastL, Bool.or_eq_false_iff] using h
    simp [rewriteCastL, rewriteCastS_of_not_hasCast dtypeAliases s h'.1,
      rewriteCastL_of_not_hasCast dtypeAliases ss h'.2]
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-- UNSIGNED (#2596). Unadmitted casts (narrowing float casts `"float16"` / `"bfloat16"`, `"uint32"`,
unknown or unresolved dtypes, or unexpected arities) stay untouched when their arguments contain no
admitted casts, so `Expr.eval` continues to fail closed with `"unsupported scalar expression"`. -/
theorem rewriteCastV_unsupported_unchanged (dtypeAliases : List (Name × String))
    {callee : Name} {args : List Argument}
    (ha : hasCastArgs args = Bool.false)
    (he : extractCast? dtypeAliases callee args = none) :
    rewriteCastV dtypeAliases (.call callee args) = .call callee args := by
  have hargs := rewriteCastArgs_of_not_hasCast dtypeAliases args ha
  simp [rewriteCastV, hargs, he]

/-! ## 5. Exact `Expr.eval` semantics of lowered casts -/

private theorem withBot_realAdd_zero_left (w : WithBot ℝ) :
    WithBot.realAdd (some (0 : ℝ)) w = w := by
  cases w with
  | bot => rfl
  | coe r =>
    show some ((0 : ℝ) + r) = some r
    rw [zero_add]

private theorem eval_decimal_zero_real {f : Expr.Frame} {R : RoundingModel}
    (hf : f.floats = some (Expr.Floats.real R)) :
    Expr.eval f (.decimal "0.0") = .ok (.float .real (some (0 : ℝ))) := by
  cases f with
  | mk mem names fixed fl =>
    simp only at hf
    subst hf
    have h1 : Expr.eval ⟨mem, names, fixed, some (Expr.Floats.real R)⟩ (.decimal "0.0") =
        .ok (.float .real (some (OfScientific.ofScientific 0 Bool.true 1))) := by
      with_unfolding_all rfl
    rw [h1]
    have h0 : (OfScientific.ofScientific 0 Bool.true 1 : ℝ) = 0 := by norm_num
    rw [h0]

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castFloat32Expr` on `.fp16` operands. -/
theorem eval_castFloat32_fp16 {f : Expr.Frame} {R : RoundingModel} {x : Value} {v : WithBot ℝ}
    (hf : f.floats = some (Expr.Floats.real R))
    (hx : Expr.eval f x = .ok (.float .fp16 v)) :
    Expr.eval f (castFloat32Expr x) = .ok (.float .fp32 (R.roundW .fp32 v)) := by
  have h0 := eval_decimal_zero_real hf
  have hbin : Expr.eval f (castFloat32Expr x) =
      .ok (.float .fp32 (WithBot.realAdd (some (0 : ℝ)) (R.roundW .fp32 v))) := by
    unfold castFloat32Expr
    rw [Expr.eval]
    · rw [h0, hx, hf]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hbin, withBot_realAdd_zero_left]

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castFloat32Expr` on `.bf16` operands. -/
theorem eval_castFloat32_bf16 {f : Expr.Frame} {R : RoundingModel} {x : Value} {v : WithBot ℝ}
    (hf : f.floats = some (Expr.Floats.real R))
    (hx : Expr.eval f x = .ok (.float .bf16 v)) :
    Expr.eval f (castFloat32Expr x) = .ok (.float .fp32 (R.roundW .fp32 v)) := by
  have h0 := eval_decimal_zero_real hf
  have hbin : Expr.eval f (castFloat32Expr x) =
      .ok (.float .fp32 (WithBot.realAdd (some (0 : ℝ)) (R.roundW .fp32 v))) := by
    unfold castFloat32Expr
    rw [Expr.eval]
    · rw [h0, hx, hf]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hbin, withBot_realAdd_zero_left]

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castFloat32Expr` on `.fp32` operands: exact
identity with no extra rounding. -/
theorem eval_castFloat32_fp32 {f : Expr.Frame} {R : RoundingModel} {x : Value} {v : WithBot ℝ}
    (hf : f.floats = some (Expr.Floats.real R))
    (hx : Expr.eval f x = .ok (.float .fp32 v)) :
    Expr.eval f (castFloat32Expr x) = .ok (.float .fp32 v) := by
  have h0 := eval_decimal_zero_real hf
  have hbin : Expr.eval f (castFloat32Expr x) =
      .ok (.float .fp32 (WithBot.realAdd (some (0 : ℝ)) v)) := by
    unfold castFloat32Expr
    rw [Expr.eval]
    · rw [h0, hx, hf]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hbin, withBot_realAdd_zero_left]

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castFloat32Expr` on `.integer` operands. -/
theorem eval_castFloat32_int {f : Expr.Frame} {R : RoundingModel} {x : Value} {i : Int}
    (hf : f.floats = some (Expr.Floats.real R))
    (hx : Expr.eval f x = .ok (.integer i)) :
    Expr.eval f (castFloat32Expr x) = .ok (.float .fp32 (R.roundW .fp32 (some (i : ℝ)))) := by
  have h0 := eval_decimal_zero_real hf
  have hbin : Expr.eval f (castFloat32Expr x) =
      .ok (.float .fp32 (WithBot.realAdd (some (0 : ℝ)) (R.roundW .fp32 (some (i : ℝ))))) := by
    unfold castFloat32Expr
    rw [Expr.eval]
    · rw [h0, hx, hf]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hbin, withBot_realAdd_zero_left]

/-- UNSIGNED (#2596). Exact `Expr.eval` semantics of `castFloat32Expr` on `.int64` operands. -/
theorem eval_castFloat32_int64 {f : Expr.Frame} {R : RoundingModel} {x : Value} {i : Int}
    (hf : f.floats = some (Expr.Floats.real R))
    (hx : Expr.eval f x = .ok (.int64 i)) :
    Expr.eval f (castFloat32Expr x) = .ok (.float .fp32 (R.roundW .fp32 (some (i : ℝ)))) := by
  have h0 := eval_decimal_zero_real hf
  have hbin : Expr.eval f (castFloat32Expr x) =
      .ok (.float .fp32 (WithBot.realAdd (some (0 : ℝ)) (R.roundW .fp32 (some (i : ℝ))))) := by
    unfold castFloat32Expr
    rw [Expr.eval]
    · rw [h0, hx, hf]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [hbin, withBot_realAdd_zero_left]

/-- UNSIGNED (#2596). `castFloat32Expr` fails closed on `.boolean` operands with
`"incompatible scalar operands"`. -/
theorem eval_castFloat32_bool_error {f : Expr.Frame} {F : Expr.Floats} {x : Value} {b : Bool}
    (hf : f.floats = some F)
    (hx : Expr.eval f x = .ok (.boolean b)) :
    Expr.eval f (castFloat32Expr x) = .error "incompatible scalar operands" := by
  have h0 : Expr.eval f (.decimal "0.0") =
      .ok (.float .real (some (F.ofScientific 0 Bool.true 1))) := by
    cases f with
    | mk mem names fixed fl =>
      simp only at hf; subst hf
      with_unfolding_all rfl
  unfold castFloat32Expr
  rw [Expr.eval]
  · rw [h0, hx, hf]
    with_unfolding_all rfl
  all_goals intro h; cases h

/-- UNSIGNED (#2596). `castFloat32Expr` fails closed when `f.floats = none`. -/
theorem eval_castFloat32_noFloats_error {f : Expr.Frame} (hf : f.floats = none) (x : Value) :
    Expr.eval f (castFloat32Expr x) =
      .error "floating-point evaluation needs Program.evalFloatThread" := by
  have h0 : Expr.eval f (.decimal "0.0") =
      .error "floating-point evaluation needs Program.evalFloatThread" := by
    cases f with
    | mk mem names fixed fl =>
      simp only at hf; subst hf
      with_unfolding_all rfl
  unfold castFloat32Expr
  rw [Expr.eval]
  · rw [h0]
    rfl
  all_goals intro h; cases h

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
the retained `.int64` scalar tag). -/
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
noncomputable def rewrittenLaunchAtWithCast (dtypeAliases : List (Name × String) := [])
    (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  Nested.rewrittenLaunchAt plan env σ threads outer (rewriteCastL dtypeAliases body) signals floats

/-- UNSIGNED (#2596). On cast-free bodies, `rewrittenLaunchAtWithCast` is identically
`Nested.rewrittenLaunchAt`. -/
theorem rewrittenLaunchAtWithCast_of_not_hasCast {dtypeAliases : List (Name × String)}
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : hasCastL body = Bool.false) :
    rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals floats =
      Nested.rewrittenLaunchAt plan env σ threads outer body signals floats := by
  simp only [rewrittenLaunchAtWithCast, rewriteCastL_of_not_hasCast dtypeAliases body h]

/-- UNSIGNED (#2596). Participating thread program of `rewrittenLaunchAtWithCast`. -/
theorem rewrittenLaunchAtWithCast_program {dtypeAliases : List (Name × String)}
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer (rewriteCastL dtypeAliases body) = .ok (allocs, code))
    (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals floats).program
        a.threadAgent =
      Unroll.program (Nested.entry allocs a).worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Nested.rewrittenLaunchAt_program hb h

/-- UNSIGNED (#2596). Participating thread start cursor of `rewrittenLaunchAtWithCast`. -/
theorem rewrittenLaunchAtWithCast_start_pre {dtypeAliases : List (Name × String)}
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer (rewriteCastL dtypeAliases body) = .ok (allocs, code))
    (h : threads a.threadAgent = some a) (hu : ThreadReturn.uniformCheck code = .ok ()) :
    (rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals floats).start
        a.threadAgent =
      some (Nested.generatedStart (Nested.entry allocs a) σ code signals floats) :=
  Nested.rewrittenLaunchAt_start_pre hb h hu

/-- UNSIGNED (#2596). Footprint soundness of `rewrittenLaunchAtWithCast` at scoped cursors. -/
theorem rewrittenLaunchAtWithCast_footprints {dtypeAliases : List (Name × String)}
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : Nested.launchBody outer (rewriteCastL dtypeAliases body) = .ok (allocs, code))
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals floats).program
      actor).segment pc).FootprintSound :=
  Nested.rewrittenLaunchAt_footprints hb actor pc hs

/-- UNSIGNED (#2596). `Unroll.program_frame` lifted to `rewrittenLaunchAtWithCast`. -/
theorem rewrittenLaunchAtWithCast_program_frame {dtypeAliases : List (Name × String)}
    {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer (rewriteCastL dtypeAliases body) = .ok (allocs, code))
    (h : threads a.threadAgent = some a) {p : Cursor}
    (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
          floats).program a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).reads τ =
      (((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
          floats).program a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).writes τ =
      (((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
          floats).program a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
        floats).program a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
            floats).program a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
        floats).program a.threadAgent).next (.ok p) τ =
      ((rewrittenLaunchAtWithCast dtypeAliases plan env σ threads outer body signals
          floats).program a.threadAgent).next (.ok p) σ₁ := by
  have hp := rewrittenLaunchAtWithCast_program (dtypeAliases := dtypeAliases) (plan := plan)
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
noncomputable def unrollThreadLaunchLibWithCast (dtypeAliases : List (Name × String) := [])
    (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  Unroll.threadLaunchLib env σ threads (rewriteCastL dtypeAliases body) signals floats lib

/-- UNSIGNED (#2596). On cast-free bodies, `unrollThreadLaunchLibWithCast` is identically
`Unroll.threadLaunchLib`. -/
theorem unrollThreadLaunchLibWithCast_of_not_hasCast {dtypeAliases : List (Name × String)}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} (h : hasCastL body = Bool.false) :
    unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats lib =
      Unroll.threadLaunchLib env σ threads body signals floats lib := by
  simp only [unrollThreadLaunchLibWithCast, rewriteCastL_of_not_hasCast dtypeAliases body h]

/-- UNSIGNED (#2596). Footprint soundness of `unrollThreadLaunchLibWithCast` for every actor. -/
theorem unrollThreadLaunchLibWithCast_footprints {dtypeAliases : List (Name × String)}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} (actor : Agent) (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats lib).program
      actor).segment pc).FootprintSound :=
  Unroll.threadLaunchLib_footprints actor pc hk hs

/-- UNSIGNED (#2596). Per-thread footprint soundness of `unrollThreadLaunchLibWithCast`. -/
theorem unrollThreadLaunchLibWithCast_sound_lib {dtypeAliases : List (Name × String)}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a))
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats lib).program
      a.threadAgent).segment pc).FootprintSound :=
  unrollThreadLaunchLibWithCast_footprints a.threadAgent pc
    (fun a' ha' => by rw [h] at ha'; cases ha'; exact hk)
    (fun a' p ha' hp => by rw [h] at ha'; cases ha'; exact hs p hp)

/-- UNSIGNED (#2596). `Unroll.program_frame` lifted to `unrollThreadLaunchLibWithCast`. -/
theorem unrollThreadLaunchLibWithCast_program_frame {dtypeAliases : List (Name × String)}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a))
    {p : Cursor} (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
          lib).program a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).reads τ =
      (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
          lib).program a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).writes τ =
      (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
          lib).program a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
        lib).program a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
            lib).program a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
        lib).program a.threadAgent).next (.ok p) τ =
      ((unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
          lib).program a.threadAgent).next (.ok p) σ₁ := by
  have hp : (unrollThreadLaunchLibWithCast dtypeAliases env σ threads body signals floats
      lib).program a.threadAgent = Unroll.program a.worker a.signalRegion (lib a) :=
    Unroll.threadLaunchLib_program h
  rw [hp] at hrun hag ⊢
  exact Unroll.program_frame hk (thread_allocsScoped _ _ _) hs hrun hag hl

/-- UNSIGNED (#2596). `Unroll.threadLaunch` preceded by `rewriteCastL`. -/
noncomputable def unrollThreadLaunchWithCast (dtypeAliases : List (Name × String) := [])
    (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  Unroll.threadLaunch env σ threads (rewriteCastL dtypeAliases body) signals floats

/-- UNSIGNED (#2596). On cast-free bodies, `unrollThreadLaunchWithCast` is identically
`Unroll.threadLaunch`. -/
theorem unrollThreadLaunchWithCast_of_not_hasCast {dtypeAliases : List (Name × String)}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : hasCastL body = Bool.false) :
    unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats =
      Unroll.threadLaunch env σ threads body signals floats := by
  simp only [unrollThreadLaunchWithCast, rewriteCastL_of_not_hasCast dtypeAliases body h]

/-- UNSIGNED (#2596). Footprint soundness of `unrollThreadLaunchWithCast` for a participating
thread. -/
theorem unrollThreadLaunchWithCast_sound_lib {dtypeAliases : List (Name × String)}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
      a.threadAgent).segment pc).FootprintSound :=
  Unroll.threadLaunch_sound h (thread_allocsScoped _ _ _) hs

/-- UNSIGNED (#2596). `Unroll.program_frame` lifted to `unrollThreadLaunchWithCast`. -/
theorem unrollThreadLaunchWithCast_program_frame {dtypeAliases : List (Name × String)}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {a : ScaleArgs} (h : threads a.threadAgent = some a)
    {p : Cursor} (hs : Expr.Scoped a.threadAgent p.names) {σ₁ τ σ' : DistState}
    (hrun : (((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).run σ₁ = some σ')
    (hag : DistState.AgreesOn
      ((((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).reads σ₁) σ₁ τ)
    (hl : DistState.SameLocal a.threadAgent σ₁ τ) :
    (∀ q, q ∉ (((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).writes σ₁ → σ'.cell q = σ₁.cell q) ∧
    (((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).reads τ =
      (((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).reads σ₁ ∧
    (((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).writes τ =
      (((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).writes σ₁ ∧
    (∃ τ', (((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
            a.threadAgent).segment (.ok p)).writes σ₁) σ' τ' ∧
      DistState.SameLocal a.threadAgent σ' τ') ∧
    ((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
        a.threadAgent).next (.ok p) τ =
      ((unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
          a.threadAgent).next (.ok p) σ₁ := by
  have hp : (unrollThreadLaunchWithCast dtypeAliases env σ threads body signals floats).program
      a.threadAgent = Unroll.program a.worker a.signalRegion := by
    simp only [unrollThreadLaunchWithCast, Unroll.threadLaunch, h, if_true]
  rw [hp] at hrun hag ⊢
  exact Unroll.program_frame (contractsSoundAt_libraryAt a.worker) (thread_allocsScoped _ _ _) hs
    hrun hag hl

end CastRewrite
end VeriTile.TileLang.Scale
