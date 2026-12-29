import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.Expr

/-! UNSIGNED (#2804 P3, option a). Zero-move `Scale/` scalar rewrites.

Two targeted source-to-source passes before expression lowering, leaving `DSL/Expr.lean` and every
signed/frozen definition untouched:

1. **`foldPow`**: constant-folds closed integer subexpressions containing `**` (`Binary.pow`) via
   `Params.evalStatic` when the exact Python result fits in a signed 32-bit literal
   (`-(2^31 - 1) ≤ i < 2^31`). This resolves K28 `DC:258/259` and `DC:263` (`2 ** 31 - 1` →
   `2147483647`) and K27 `DC:42` (`init=2 ** 25` → `33554432`) without evaluating `2 ** 31` in
   int32. Runtime/non-closed `**` expressions (DL-99) and out-of-range constant powers (such as
   bare `2 ** 31`) are left unchanged so `Expr.eval` continues to refuse them. Expressions without
   `**` are untouched (`foldPowV_of_not_hasPow`).

2. **`promoteBoolArith`**: rewrites reads of named boolean buffers in integer arithmetic positions
   (`.binary op` and `.update _ op` for `op ∈ {.add, .sub, .mul, .floorDiv, .mod}`) from `b[...]`
   to `T.if_then_else(b[...], 1, 0)`. This resolves K23 `DD:110`
   (`cnt += is_token_in_rank[i, dst_rank]` and scalar-cell `cnt[0] += is_token_in_rank[i, dst_rank]`)
   while leaving boolean contexts (`if not b[...]`, `T.if_then_else(b[...], ...)`, `b1 == b2`),
   non-bool buffers, and raw scalar booleans untouched so `Expr.eval` continues to refuse mixed
   int/bool arithmetic outside the explicit rewrite. `boolTensorNames` extracts `"bool"` / `T.bool`
   buffer names directly from a `Program`.

Note: `T.cast` (K25.11 `DD:385`) is deferred under P3 (a). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.TileLang

namespace ScalarRewrite

/-! ## 1. Closed `**` constant folding -/

mutual
/-- Whether `**` (`Binary.pow`) occurs anywhere in a value. -/
def hasPowV : Value → Bool
  | .binary .pow _ _ => Bool.true
  | .binary _ x y => hasPowV x || hasPowV y
  | .neg x | .not x => hasPowV x
  | .tuple xs | .list xs => hasPowVs xs
  | .index _ cs => hasPowIdx cs
  | .conditional y c n => hasPowV y || hasPowV c || hasPowV n
  | .call _ args => hasPowArgs args
  | .layout s _ m => hasPowV s || hasPowV m
  | .layoutMap _ l => hasPowV l
  | _ => Bool.false

def hasPowVs : List Value → Bool
  | [] => Bool.false
  | v :: vs => hasPowV v || hasPowVs vs

def hasPowArgs : List Argument → Bool
  | [] => Bool.false
  | .pos v :: args | .keyword _ v :: args => hasPowV v || hasPowArgs args

def hasPowIdx : List Index → Bool
  | [] => Bool.false
  | .atIndex v :: cs => hasPowV v || hasPowIdx cs
  | .slice lo hi :: cs => hasPowOpt lo || hasPowOpt hi || hasPowIdx cs

def hasPowOpt : Option Value → Bool
  | none => Bool.false
  | some v => hasPowV v
end

/-- Encode an exact integer as a single `Value` accepted by `Expr.eval` when `|i| < 2^31`.
Out-of-range values (including `2^31` and `-2^31`) return `none` so they never silently wrap. -/
def int32Value? (i : Int) : Option Value :=
  if 0 ≤ i ∧ i < (2 ^ 31 : Int) then
    some (.integer i.toNat)
  else if -((2 ^ 31 - 1 : Int)) ≤ i ∧ i < 0 then
    some (.neg (.integer i.natAbs))
  else
    none

/-- If `v` contains `**` and evaluates statically to an in-range int32, return that literal. -/
def tryFoldPow (v : Value) : Option Value :=
  if hasPowV v then
    match Params.evalStatic v with
    | .ok (.int i) => int32Value? i
    | _ => none
  else
    none

mutual
/-- Constant-fold closed `**` subexpressions in `v` via `Params.evalStatic`. -/
def foldPowV (v : Value) : Value :=
  match tryFoldPow v with
  | some lit => lit
  | none =>
    match v with
    | .ident n => .ident n
    | .integer n => .integer n
    | .decimal s => .decimal s
    | .string s => .string s
    | .boolean b => .boolean b
    | .tuple xs => .tuple (foldPowVs xs)
    | .list xs => .list (foldPowVs xs)
    | .index b cs => .index b (foldPowIdx cs)
    | .neg x => .neg (foldPowV x)
    | .not x => .not (foldPowV x)
    | .binary op x y => .binary op (foldPowV x) (foldPowV y)
    | .conditional y c n => .conditional (foldPowV y) (foldPowV c) (foldPowV n)
    | .call callee args => .call callee (foldPowArgs args)
    | .layout s cs m => .layout (foldPowV s) cs (foldPowV m)
    | .layoutMap b l => .layoutMap b (foldPowV l)
termination_by sizeOf v
decreasing_by all_goals decreasing_tactic

def foldPowVs : List Value → List Value
  | [] => []
  | v :: vs => foldPowV v :: foldPowVs vs
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

def foldPowArgs : List Argument → List Argument
  | [] => []
  | .pos v :: args => .pos (foldPowV v) :: foldPowArgs args
  | .keyword k v :: args => .keyword k (foldPowV v) :: foldPowArgs args
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

def foldPowIdx : List Index → List Index
  | [] => []
  | .atIndex v :: cs => .atIndex (foldPowV v) :: foldPowIdx cs
  | .slice lo hi :: cs => .slice (foldPowOpt lo) (foldPowOpt hi) :: foldPowIdx cs
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

def foldPowOpt : Option Value → Option Value
  | none => none
  | some v => some (foldPowV v)
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

def foldPowPlace : Place → Place
  | .variable n => .variable n
  | .index b cs => .index b (foldPowIdx cs)
  | .unpack ns => .unpack ns

mutual
def foldPowStmt : Statement → Statement
  | .assign dst v => .assign (foldPowPlace dst) (foldPowV v)
  | .annotate n sh ty => .annotate n (foldPowV sh) (foldPowV ty)
  | .update dst op v => .update (foldPowPlace dst) op (foldPowV v)
  | .invoke callee args => .invoke callee (foldPowArgs args)
  | .ret v => .ret (foldPowV v)
  | .branch c yes no => .branch (foldPowV c) (foldPowStmts yes) (foldPowStmts no)
  | .loop bs it args body => .loop bs it (foldPowArgs args) (foldPowStmts body)
  | .kernel grid bs body => .kernel (foldPowArgs grid) bs (foldPowStmts body)
  | .role n body => .role (foldPowV n) (foldPowStmts body)
  | .assertStatic c msg => .assertStatic (foldPowV c) msg
  | .whileLoop c body => .whileLoop (foldPowV c) (foldPowStmts body)
  | .breakLoop => .breakLoop
  | .continueLoop => .continueLoop
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

def foldPowStmts : List Statement → List Statement
  | [] => []
  | s :: ss => foldPowStmt s :: foldPowStmts ss
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-! ## 2. Bool-read-in-arithmetic rewrite -/

/-- Boolean tensor dtype spellings used in TileLang/TileScale quotations. -/
def isBoolDType : Value → Bool
  | .string "bool" | .ident `T.bool => Bool.true
  | _ => Bool.false

/-- Arithmetic binary operators in which a bool buffer read is promoted to `0`/`1`.
Boolean equality (`==`, `!=`) and logical operators (`and`, `or`) are intentionally excluded. -/
def isArithOp : Binary → Bool
  | .add | .sub | .mul | .floorDiv | .mod => Bool.true
  | _ => Bool.false

/-- Extract names of boolean-typed tensor parameters. -/
def boolTensorNamesOfParams : List Parameter → List Name
  | [] => []
  | .tensor id _ ty :: ps =>
    if isBoolDType ty then id :: boolTensorNamesOfParams ps else boolTensorNamesOfParams ps
  | _ :: ps => boolTensorNamesOfParams ps

/-- Extract names of boolean-typed tensor annotations in statements. -/
def boolTensorNamesOfStmts : List Statement → List Name
  | [] => []
  | .annotate n _ ty :: ss =>
    let rest := boolTensorNamesOfStmts ss
    if isBoolDType ty then n :: rest else rest
  | .branch _ a b :: ss =>
    boolTensorNamesOfStmts a ++ boolTensorNamesOfStmts b ++ boolTensorNamesOfStmts ss
  | .loop _ _ _ body :: ss | .kernel _ _ body :: ss | .role _ body :: ss
  | .whileLoop _ body :: ss =>
    boolTensorNamesOfStmts body ++ boolTensorNamesOfStmts ss
  | _ :: ss => boolTensorNamesOfStmts ss

/-- Extract all declared boolean buffer names from a `Program`. -/
def boolTensorNames (p : Program) : List Name :=
  match p.definition with
  | .direct f => boolTensorNamesOfParams f.params ++ boolTensorNamesOfStmts f.body
  | .factory f _ pf _ =>
    boolTensorNamesOfParams f.params ++ boolTensorNamesOfParams pf.params ++
      boolTensorNamesOfStmts pf.body

/-- Rewrite a direct read of a named bool buffer to `T.if_then_else(b[...], 1, 0)`. -/
def promoteBoolRead (boolBufs : List Name) : Value → Value
  | .index b cs =>
    if boolBufs.contains b then
      .call `T.if_then_else [.pos (.index b cs), .pos (.integer 1), .pos (.integer 0)]
    else
      .index b cs
  | v => v

mutual
/-- Promote reads of buffers in `boolBufs` when they appear as operands of arithmetic operators. -/
def promoteBoolArithV (boolBufs : List Name) : Value → Value
  | .ident n => .ident n
  | .integer n => .integer n
  | .decimal s => .decimal s
  | .string s => .string s
  | .boolean b => .boolean b
  | .tuple xs => .tuple (promoteBoolArithVs boolBufs xs)
  | .list xs => .list (promoteBoolArithVs boolBufs xs)
  | .index b cs => .index b (promoteBoolArithIdx boolBufs cs)
  | .neg x => .neg (promoteBoolArithV boolBufs x)
  | .not x => .not (promoteBoolArithV boolBufs x)
  | .binary op x y =>
    let x' := promoteBoolArithV boolBufs x
    let y' := promoteBoolArithV boolBufs y
    if isArithOp op then
      .binary op (promoteBoolRead boolBufs x') (promoteBoolRead boolBufs y')
    else
      .binary op x' y'
  | .conditional y c n =>
    .conditional (promoteBoolArithV boolBufs y) (promoteBoolArithV boolBufs c)
      (promoteBoolArithV boolBufs n)
  | .call callee args => .call callee (promoteBoolArithArgs boolBufs args)
  | .layout s cs m => .layout (promoteBoolArithV boolBufs s) cs (promoteBoolArithV boolBufs m)
  | .layoutMap b l => .layoutMap b (promoteBoolArithV boolBufs l)
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

def promoteBoolArithVs (boolBufs : List Name) : List Value → List Value
  | [] => []
  | v :: vs => promoteBoolArithV boolBufs v :: promoteBoolArithVs boolBufs vs
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

def promoteBoolArithArgs (boolBufs : List Name) : List Argument → List Argument
  | [] => []
  | .pos v :: args => .pos (promoteBoolArithV boolBufs v) :: promoteBoolArithArgs boolBufs args
  | .keyword k v :: args =>
    .keyword k (promoteBoolArithV boolBufs v) :: promoteBoolArithArgs boolBufs args
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

def promoteBoolArithIdx (boolBufs : List Name) : List Index → List Index
  | [] => []
  | .atIndex v :: cs => .atIndex (promoteBoolArithV boolBufs v) :: promoteBoolArithIdx boolBufs cs
  | .slice lo hi :: cs =>
    .slice (promoteBoolArithOpt boolBufs lo) (promoteBoolArithOpt boolBufs hi) ::
      promoteBoolArithIdx boolBufs cs
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

def promoteBoolArithOpt (boolBufs : List Name) : Option Value → Option Value
  | none => none
  | some v => some (promoteBoolArithV boolBufs v)
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

def promoteBoolArithPlace (boolBufs : List Name) : Place → Place
  | .variable n => .variable n
  | .index b cs => .index b (promoteBoolArithIdx boolBufs cs)
  | .unpack ns => .unpack ns

mutual
def promoteBoolArithStmt (boolBufs : List Name) : Statement → Statement
  | .assign dst v => .assign (promoteBoolArithPlace boolBufs dst) (promoteBoolArithV boolBufs v)
  | .annotate n sh ty =>
    .annotate n (promoteBoolArithV boolBufs sh) (promoteBoolArithV boolBufs ty)
  | .update dst op v =>
    let dst' := promoteBoolArithPlace boolBufs dst
    let v' := promoteBoolArithV boolBufs v
    .update dst' op (if isArithOp op then promoteBoolRead boolBufs v' else v')
  | .invoke callee args => .invoke callee (promoteBoolArithArgs boolBufs args)
  | .ret v => .ret (promoteBoolArithV boolBufs v)
  | .branch c yes no =>
    .branch (promoteBoolArithV boolBufs c) (promoteBoolArithStmts boolBufs yes)
      (promoteBoolArithStmts boolBufs no)
  | .loop bs it args body =>
    .loop bs it (promoteBoolArithArgs boolBufs args) (promoteBoolArithStmts boolBufs body)
  | .kernel grid bs body =>
    .kernel (promoteBoolArithArgs boolBufs grid) bs (promoteBoolArithStmts boolBufs body)
  | .role n body => .role (promoteBoolArithV boolBufs n) (promoteBoolArithStmts boolBufs body)
  | .assertStatic c msg => .assertStatic (promoteBoolArithV boolBufs c) msg
  | .whileLoop c body =>
    .whileLoop (promoteBoolArithV boolBufs c) (promoteBoolArithStmts boolBufs body)
  | .breakLoop => .breakLoop
  | .continueLoop => .continueLoop
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

def promoteBoolArithStmts (boolBufs : List Name) : List Statement → List Statement
  | [] => []
  | s :: ss => promoteBoolArithStmt boolBufs s :: promoteBoolArithStmts boolBufs ss
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-! ## 3. Combined pass -/

/-- Run both P3 (a) rewrites on a statement list. -/
def rewriteStmts (boolBufs : List Name) (ss : List Statement) : List Statement :=
  promoteBoolArithStmts boolBufs (foldPowStmts ss)

private def rewriteProc (boolBufs : List Name) (f : Procedure) : Procedure :=
  { f with body := rewriteStmts boolBufs f.body }

/-- Run both P3 (a) rewrites on a `Program`, extracting `boolTensorNames p` automatically. -/
def rewriteProgram (p : Program) : Program :=
  let boolBufs := boolTensorNames p
  let defn := match p.definition with
    | .direct f => .direct (rewriteProc boolBufs f)
    | .factory f ms pf r =>
      .factory (rewriteProc boolBufs f) (ms.map (rewriteProc boolBufs))
        (rewriteProc boolBufs pf) r
  { p with definition := defn }

/-! ## Theorems -/

/-- K28 `DC:258/259` and `DC:263`: `2 ** 31 - 1` folds to `2147483647`. -/
theorem foldPowV_int32_max :
    foldPowV (.binary .sub (.binary .pow (.integer 2) (.integer 31)) (.integer 1)) =
      .integer 2147483647 := by
  simp [foldPowV, tryFoldPow, hasPowV, Params.evalStatic, int32Value?, bind, Except.bind,
    pure, Except.pure]

/-- K27 `DC:42`: `2 ** 25` folds to `33554432`. -/
theorem foldPowV_pow2_25 :
    foldPowV (.binary .pow (.integer 2) (.integer 25)) = .integer 33554432 := by
  simp [foldPowV, tryFoldPow, hasPowV, Params.evalStatic, int32Value?, bind, Except.bind,
    pure, Except.pure]

/-- Bare `2 ** 31` exceeds signed int32 and stays unfolded (so `Expr.eval` refuses it). -/
theorem foldPowV_overflow_unchanged :
    foldPowV (.binary .pow (.integer 2) (.integer 31)) =
      .binary .pow (.integer 2) (.integer 31) := by
  simp [foldPowV, tryFoldPow, hasPowV, Params.evalStatic, int32Value?, bind, Except.bind,
    pure, Except.pure]

/-- Non-closed `x ** k` stays unfolded (DL-99 refusal preserved). -/
theorem foldPowV_runtime_unchanged (n : Name) (k : Nat) :
    foldPowV (.binary .pow (.ident n) (.integer k)) =
      .binary .pow (.ident n) (.integer k) := by
  simp [foldPowV, tryFoldPow, hasPowV, Params.evalStatic, bind, Except.bind,
    throw, throwThe, MonadExceptOf.throw]

mutual
/-- Expressions without `**` are unchanged by `foldPowV`. -/
theorem foldPowV_of_not_hasPow : ∀ (v : Value), hasPowV v = Bool.false → foldPowV v = v
  | .ident _, _ => by simp [foldPowV, tryFoldPow, hasPowV]
  | .integer _, _ => by simp [foldPowV, tryFoldPow, hasPowV]
  | .decimal _, _ => by simp [foldPowV, tryFoldPow, hasPowV]
  | .string _, _ => by simp [foldPowV, tryFoldPow, hasPowV]
  | .boolean _, _ => by simp [foldPowV, tryFoldPow, hasPowV]
  | .tuple xs, h => by
    have hx := foldPowVs_of_not_hasPow xs (by simpa [hasPowV] using h)
    simp [foldPowV, tryFoldPow, h, hx]
  | .list xs, h => by
    have hx := foldPowVs_of_not_hasPow xs (by simpa [hasPowV] using h)
    simp [foldPowV, tryFoldPow, h, hx]
  | .index b cs, h => by
    have hc := foldPowIdx_of_not_hasPow cs (by simpa [hasPowV] using h)
    simp [foldPowV, tryFoldPow, h, hc]
  | .neg x, h => by
    have hx := foldPowV_of_not_hasPow x (by simpa [hasPowV] using h)
    simp [foldPowV, tryFoldPow, h, hx]
  | .not x, h => by
    have hx := foldPowV_of_not_hasPow x (by simpa [hasPowV] using h)
    simp [foldPowV, tryFoldPow, h, hx]
  | .binary .pow _ _, h => by simp [hasPowV] at h
  | .binary op x y, h => by
    cases op with
    | pow => simp [hasPowV] at h
    | _ =>
      have h' : hasPowV x = Bool.false ∧ hasPowV y = Bool.false := by
        simpa [hasPowV, Bool.or_eq_false_iff] using h
      have hx := foldPowV_of_not_hasPow x h'.1
      have hy := foldPowV_of_not_hasPow y h'.2
      simp [foldPowV, tryFoldPow, h, hx, hy]
  | .conditional y c n, h => by
    have h' : (hasPowV y = Bool.false ∧ hasPowV c = Bool.false) ∧ hasPowV n = Bool.false := by
      simpa [hasPowV, Bool.or_eq_false_iff] using h
    have hy := foldPowV_of_not_hasPow y h'.1.1
    have hc := foldPowV_of_not_hasPow c h'.1.2
    have hn := foldPowV_of_not_hasPow n h'.2
    simp [foldPowV, tryFoldPow, h, hy, hc, hn]
  | .call callee args, h => by
    have ha := foldPowArgs_of_not_hasPow args (by simpa [hasPowV] using h)
    simp [foldPowV, tryFoldPow, h, ha]
  | .layout s cs m, h => by
    have h' : hasPowV s = Bool.false ∧ hasPowV m = Bool.false := by
      simpa [hasPowV, Bool.or_eq_false_iff] using h
    have hs := foldPowV_of_not_hasPow s h'.1
    have hm := foldPowV_of_not_hasPow m h'.2
    simp [foldPowV, tryFoldPow, h, hs, hm]
  | .layoutMap b l, h => by
    have hl := foldPowV_of_not_hasPow l (by simpa [hasPowV] using h)
    simp [foldPowV, tryFoldPow, h, hl]
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

theorem foldPowVs_of_not_hasPow : ∀ (vs : List Value), hasPowVs vs = Bool.false → foldPowVs vs = vs
  | [], _ => by simp [foldPowVs]
  | v :: vs, h => by
    have h' : hasPowV v = Bool.false ∧ hasPowVs vs = Bool.false := by
      simpa [hasPowVs, Bool.or_eq_false_iff] using h
    simp [foldPowVs, foldPowV_of_not_hasPow v h'.1, foldPowVs_of_not_hasPow vs h'.2]
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

theorem foldPowArgs_of_not_hasPow :
    ∀ (args : List Argument), hasPowArgs args = Bool.false → foldPowArgs args = args
  | [], _ => by simp [foldPowArgs]
  | .pos v :: args, h => by
    have h' : hasPowV v = Bool.false ∧ hasPowArgs args = Bool.false := by
      simpa [hasPowArgs, Bool.or_eq_false_iff] using h
    simp [foldPowArgs, foldPowV_of_not_hasPow v h'.1, foldPowArgs_of_not_hasPow args h'.2]
  | .keyword k v :: args, h => by
    have h' : hasPowV v = Bool.false ∧ hasPowArgs args = Bool.false := by
      simpa [hasPowArgs, Bool.or_eq_false_iff] using h
    simp [foldPowArgs, foldPowV_of_not_hasPow v h'.1, foldPowArgs_of_not_hasPow args h'.2]
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

theorem foldPowIdx_of_not_hasPow :
    ∀ (cs : List Index), hasPowIdx cs = Bool.false → foldPowIdx cs = cs
  | [], _ => by simp [foldPowIdx]
  | .atIndex v :: cs, h => by
    have h' : hasPowV v = Bool.false ∧ hasPowIdx cs = Bool.false := by
      simpa [hasPowIdx, Bool.or_eq_false_iff] using h
    simp [foldPowIdx, foldPowV_of_not_hasPow v h'.1, foldPowIdx_of_not_hasPow cs h'.2]
  | .slice lo hi :: cs, h => by
    have h' : (hasPowOpt lo = Bool.false ∧ hasPowOpt hi = Bool.false) ∧
        hasPowIdx cs = Bool.false := by
      simpa [hasPowIdx, Bool.or_eq_false_iff] using h
    simp [foldPowIdx, foldPowOpt_of_not_hasPow lo h'.1.1, foldPowOpt_of_not_hasPow hi h'.1.2,
      foldPowIdx_of_not_hasPow cs h'.2]
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

theorem foldPowOpt_of_not_hasPow :
    ∀ (o : Option Value), hasPowOpt o = Bool.false → foldPowOpt o = o
  | none, _ => by simp [foldPowOpt]
  | some v, h => by
    simp [foldPowOpt, foldPowV_of_not_hasPow v (by simpa [hasPowOpt] using h)]
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

mutual
/-- With no bool buffers declared, `promoteBoolArithV` is the identity. -/
theorem promoteBoolArithV_nil : ∀ (v : Value), promoteBoolArithV [] v = v
  | .ident _ => by simp [promoteBoolArithV]
  | .integer _ => by simp [promoteBoolArithV]
  | .decimal _ => by simp [promoteBoolArithV]
  | .string _ => by simp [promoteBoolArithV]
  | .boolean _ => by simp [promoteBoolArithV]
  | .tuple xs => by simp [promoteBoolArithV, promoteBoolArithVs_nil xs]
  | .list xs => by simp [promoteBoolArithV, promoteBoolArithVs_nil xs]
  | .index b cs => by simp [promoteBoolArithV, promoteBoolArithIdx_nil cs]
  | .neg x => by simp [promoteBoolArithV, promoteBoolArithV_nil x]
  | .not x => by simp [promoteBoolArithV, promoteBoolArithV_nil x]
  | .binary op x y => by
    have hpr : ∀ z, promoteBoolRead [] z = z := fun z => by cases z <;> rfl
    simp [promoteBoolArithV, promoteBoolArithV_nil x, promoteBoolArithV_nil y, hpr]
  | .conditional y c n => by
    simp [promoteBoolArithV, promoteBoolArithV_nil y, promoteBoolArithV_nil c,
      promoteBoolArithV_nil n]
  | .call callee args => by simp [promoteBoolArithV, promoteBoolArithArgs_nil args]
  | .layout s cs m => by
    simp [promoteBoolArithV, promoteBoolArithV_nil s, promoteBoolArithV_nil m]
  | .layoutMap b l => by simp [promoteBoolArithV, promoteBoolArithV_nil l]
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

theorem promoteBoolArithVs_nil : ∀ (vs : List Value), promoteBoolArithVs [] vs = vs
  | [] => by simp [promoteBoolArithVs]
  | v :: vs => by simp [promoteBoolArithVs, promoteBoolArithV_nil v, promoteBoolArithVs_nil vs]
termination_by vs => sizeOf vs
decreasing_by all_goals decreasing_tactic

theorem promoteBoolArithArgs_nil : ∀ (args : List Argument), promoteBoolArithArgs [] args = args
  | [] => by simp [promoteBoolArithArgs]
  | .pos v :: args => by
    simp [promoteBoolArithArgs, promoteBoolArithV_nil v, promoteBoolArithArgs_nil args]
  | .keyword k v :: args => by
    simp [promoteBoolArithArgs, promoteBoolArithV_nil v, promoteBoolArithArgs_nil args]
termination_by args => sizeOf args
decreasing_by all_goals decreasing_tactic

theorem promoteBoolArithIdx_nil : ∀ (cs : List Index), promoteBoolArithIdx [] cs = cs
  | [] => by simp [promoteBoolArithIdx]
  | .atIndex v :: cs => by
    simp [promoteBoolArithIdx, promoteBoolArithV_nil v, promoteBoolArithIdx_nil cs]
  | .slice lo hi :: cs => by
    simp [promoteBoolArithIdx, promoteBoolArithOpt_nil lo, promoteBoolArithOpt_nil hi,
      promoteBoolArithIdx_nil cs]
termination_by cs => sizeOf cs
decreasing_by all_goals decreasing_tactic

theorem promoteBoolArithOpt_nil : ∀ (o : Option Value), promoteBoolArithOpt [] o = o
  | none => by simp [promoteBoolArithOpt]
  | some v => by simp [promoteBoolArithOpt, promoteBoolArithV_nil v]
termination_by o => sizeOf o
decreasing_by all_goals decreasing_tactic
end

/-- Semantic soundness of `promoteBoolRead`: when `b ∈ boolBufs` and `b[cs]` evaluates to
`.boolean flag`, the promoted `T.if_then_else(b[cs], 1, 0)` evaluates to `.integer 1` if `flag`
and `.integer 0` otherwise. -/
theorem promoteBoolRead_eval {f : Expr.Frame} {boolBufs : List Name} {b : Name}
    {cs : List Index} {flag : Bool}
    (hb : boolBufs.contains b = Bool.true)
    (he : Expr.eval f (.index b cs) = .ok (.boolean flag)) :
    Expr.eval f (promoteBoolRead boolBufs (.index b cs)) =
      .ok (.integer (if flag then 1 else 0)) := by
  simp only [promoteBoolRead, hb, ↓reduceIte]
  rw [Expr.eval]
  simp only [he, bind, Except.bind]
  cases flag <;> with_unfolding_all rfl

end ScalarRewrite
end VeriTile.TileLang.Scale
