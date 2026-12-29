import VeriTile.TileLang.Scale.ScalarRewrite
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CombinePatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched

/-! #2804 P3 (option a). Tests for `VeriTile.TileLang.Scale.ScalarRewrite`.

Covers:
1. Closed `**` constant folding on quoted patched references:
   - K28.16 `DC:258/259` (`min_head = 2 ** 31 - 1` → `min_head = 2147483647`)
   - K28.17 `DC:263` (`if min_head != 2 ** 31 - 1 and min_head > last_head:` → `2147483647`)
   - K27 `DC:42` (`last_head = T.alloc_var("int32", init=2 ** 25)` → `init=33554432`)
   - Negative / refusal controls: runtime `x ** 2` (DL-99) and bare int32-overflowing `2 ** 31`
     stay unfolded and remain refused by `Expr.eval`.
2. Bool-read-in-arithmetic promotion on quoted patched K23 (`NotifyDispatchPatched.programP1`):
   - `boolTensorNames` extracts `[`is_token_in_rank]`
   - K23.7 `DD:110` (`cnt += is_token_in_rank[i, dst_rank]` and scalar-cell `cnt[0] += ...`)
     fails `Expr.step` BEFORE rewrite with `"incompatible scalar operands"` and succeeds AFTER
     rewrite (`+1` when `true`, `+0` when `false`)
   - Boolean contexts in K25 (`DispatchPatched.programP1P2`, `if not is_token_in_rank[...]` and
     `T.if_then_else(is_token_in_rank[...], ...)`) and non-bool buffers (`per_expert_buffer`) stay
     untouched; raw scalar `int + bool` stays refused by `Expr.eval`. -/
namespace TileScaleScalarRewriteTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def anyStmt (p : Statement → Bool) : List Statement → Bool
  | [] => Bool.false
  | s :: ss =>
    p s || (match s with
      | .branch _ a b => anyStmt p a || anyStmt p b
      | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body => anyStmt p body
      | _ => Bool.false) || anyStmt p ss

private def hasPowInStmts : List Statement → Bool :=
  anyStmt fun
    | .assign _ v | .update _ _ v | .ret v | .assertStatic v _ => ScalarRewrite.hasPowV v
    | .annotate _ sh ty => ScalarRewrite.hasPowV sh || ScalarRewrite.hasPowV ty
    | .invoke _ args => ScalarRewrite.hasPowArgs args
    | .branch c _ _ | .role c _ | .whileLoop c _ => ScalarRewrite.hasPowV c
    | .loop _ _ args _ | .kernel args _ _ => ScalarRewrite.hasPowArgs args
    | .breakLoop | .continueLoop => Bool.false

/-! ## 1. Closed `**` constant folding on K28 (`CombinePatched`) and K27 (`CachedNotifyCombinePatched`) -/

private def k28Before := VeriTile.Bench.References.CombinePatched.programP1
private def k28After := ScalarRewrite.rewriteProgram k28Before

-- Before rewrite, K28 has `2 ** 31 - 1` at `DC:258/259` and `DC:263`.
#guard hasPowInStmts (kernelBody k28Before)

-- After rewrite, zero `**` remain in K28, and both sites hold `2147483647`.
#guard !hasPowInStmts (kernelBody k28After)
#guard anyStmt (fun
    | .assign (.variable `min_head) (.integer 2147483647) => Bool.true
    | _ => Bool.false) (kernelBody k28After)
#guard anyStmt (fun
    | .branch (.binary .and (.binary .ne (.ident `min_head) (.integer 2147483647))
        (.binary .gt (.ident `min_head) (.ident `last_head))) _ _ => Bool.true
    | _ => Bool.false) (kernelBody k28After)

-- K27 (`CachedNotifyCombinePatched`) folds `init=2 ** 25` to `init=33554432`.
private def k27Before := VeriTile.Bench.References.CachedNotifyCombinePatched.program
private def k27After := ScalarRewrite.rewriteProgram k27Before
#guard hasPowInStmts (kernelBody k27Before)
#guard !hasPowInStmts (kernelBody k27After)
#guard anyStmt (fun
    | .assign (.variable `last_head)
        (.call `T.alloc_var [.pos (.string "int32"), .keyword `init (.integer 33554432)]) => Bool.true
    | _ => Bool.false) (kernelBody k27After)

-- End-to-end `Expr.eval` checks on K28.16 (`2 ** 31 - 1`), K28.17 (`min_head != 2 ** 31 - 1`),
-- and negative controls (`x ** 2` DL-99 and bare `2 ** 31`).
private def k28MaxExpr : Value :=
  .binary .sub (.binary .pow (.integer 2) (.integer 31)) (.integer 1)

private def k28CmpExpr : Value :=
  .binary .and (.binary .ne (.ident `min_head) k28MaxExpr)
    (.binary .gt (.ident `min_head) (.ident `last_head))

private def k28Frame (minHead lastHead : Int) : Expr.Frame :=
  { names := [(`min_head, .integer minHead), (`last_head, .integer lastHead), (`x, .integer 3)]
    fixed := []
    memory := DistState.single default
    floats := none }

private def evalInt (f : Expr.Frame) (v : Value) : Except String Int := do
  match ← Expr.eval f v with
  | .integer n => .ok n
  | _ => .error "expected integer"

private def evalBool (f : Expr.Frame) (v : Value) : Except String Bool := do
  match ← Expr.eval f v with
  | .boolean b => .ok b
  | _ => .error "expected boolean"

-- Before rewrite, `Expr.eval` refuses `2 ** 31 - 1`.
#guard decide (evalInt (k28Frame 5 0) k28MaxExpr =
  .error "power is unavailable on signed integer expressions")

-- After rewrite, `Expr.eval` produces `2147483647` and evaluates the `DC:263` guard accurately.
#guard decide (evalInt (k28Frame 5 0) (ScalarRewrite.foldPowV k28MaxExpr) = .ok 2147483647)
#guard decide (evalBool (k28Frame 5 0) (ScalarRewrite.foldPowV k28CmpExpr) = .ok true)
#guard decide (evalBool (k28Frame 2147483647 0) (ScalarRewrite.foldPowV k28CmpExpr) = .ok false)

-- DL-99 refusal control: runtime `x ** 2` is untouched and still refused by `Expr.eval`.
#guard decide (evalInt (k28Frame 5 0)
    (ScalarRewrite.foldPowV (.binary .pow (.ident `x) (.integer 2))) =
  .error "power is unavailable on signed integer expressions")

-- Overflow refusal control: bare `2 ** 31` exceeds signed int32, stays untouched, and is refused.
#guard decide (evalInt (k28Frame 5 0)
    (ScalarRewrite.foldPowV (.binary .pow (.integer 2) (.integer 31))) =
  .error "power is unavailable on signed integer expressions")

/-! ## 2. Bool-read-in-arithmetic promotion on K23 (`NotifyDispatchPatched`) and K25 (`DispatchPatched`) -/

private def k23Before := VeriTile.Bench.References.NotifyDispatchPatched.programP1
private def k23After := ScalarRewrite.rewriteProgram k23Before

-- `boolTensorNames` extracts `is_token_in_rank` from K23 (`NotifyDispatchPatched.programP1`).
#guard ScalarRewrite.boolTensorNames k23Before == [`is_token_in_rank]

private def k23Read : Value :=
  .index `is_token_in_rank [.atIndex (.ident `i), .atIndex (.ident `dst_rank)]

private def k23UpdateVar : Statement := .update (.variable `cnt) .add k23Read
private def k23UpdateCell : Statement := .update (.index `cnt [.atIndex (.integer 0)]) .add k23Read

private def k23PromotedRead : Value :=
  .call `T.if_then_else [.pos k23Read, .pos (.integer 1), .pos (.integer 0)]

-- Quoted K23 contains `cnt += is_token_in_rank[i, dst_rank]` before rewrite and
-- `cnt += T.if_then_else(is_token_in_rank[i, dst_rank], 1, 0)` after rewrite.
#guard anyStmt (fun s => s == k23UpdateVar) (kernelBody k23Before)
#guard !anyStmt (fun s => s == k23UpdateVar) (kernelBody k23After)
#guard anyStmt (fun s => s == .update (.variable `cnt) .add k23PromotedRead) (kernelBody k23After)

-- Non-bool buffer `per_expert_buffer` in K23 (`sum[0] += per_expert_buffer[i, tx]`) is untouched.
private def k23IntUpdate : Statement :=
  .update (.index `sum [.atIndex (.integer 0)]) .add
    (.index `per_expert_buffer [.atIndex (.ident `i), .atIndex (.ident `tx)])
#guard anyStmt (fun s => s == k23IntUpdate) (kernelBody k23Before)
#guard anyStmt (fun s => s == k23IntUpdate) (kernelBody k23After)

-- Boolean contexts in K25 (`DispatchPatched.programP1P2`) are untouched:
-- `if not is_token_in_rank[token_idx, responsible_rank]:` and
-- `T.if_then_else(is_token_in_rank[token_idx, responsible_rank], cached_channel_tail_idx, -1)`.
private def k25Before := VeriTile.Bench.References.DispatchPatched.programP1P2
private def k25After := ScalarRewrite.rewriteProgram k25Before
private def k25Read : Value :=
  .index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)]

#guard ScalarRewrite.boolTensorNames k25Before == [`is_token_in_rank]
#guard anyStmt (fun
    | .branch (.not v) _ _ => v == k25Read
    | _ => Bool.false) (kernelBody k25After)
#guard anyStmt (fun
    | .assign (.index `send_head _) (.call `T.if_then_else [.pos v, _, _]) => v == k25Read
    | _ => Bool.false) (kernelBody k25After)

-- End-to-end `Expr.step` checks for K23.7 (`cnt += is_token_in_rank[i, dst_rank]` and
-- `cnt[0] += is_token_in_rank[i, dst_rank]`).
private def boolAddr (off : Nat) : Addr := ⟨.global 0, ⟨"is_token_in_rank"⟩, off⟩
private def cntAddr : Addr := ⟨.global 0, ⟨"cnt"⟩, 0⟩

private def k23Frame (iVal : Int) (cellFlag : Bool) (cntCell : Bool) : Expr.Frame :=
  let mem0 : DistState := DistState.single default
  let mem1 := mem0.putCell (boolAddr 0) (.of .bool cellFlag)
  let mem2 := mem1.putCell cntAddr (.of .int 4)
  let cntRegion : Expr.Region :=
    { base := cntAddr, axes := [⟨1, 1⟩], dtype := .int, int64 := false }
  let boolRegion : Expr.Region :=
    { base := boolAddr 0, axes := [⟨2, 1⟩, ⟨1, 1⟩], dtype := .bool, int64 := false }
  let cntEntry : Name × Expr.Scalar :=
    if cntCell then (`cnt, .region cntRegion) else (`cnt, .integer 4)
  { names := [cntEntry, (`is_token_in_rank, .region boolRegion),
              (`i, .integer iVal), (`dst_rank, .integer 0), (`raw_b, .boolean true)]
    fixed := if cntCell then [`cnt, `is_token_in_rank] else [`is_token_in_rank]
    memory := mem2
    floats := none }

-- Before rewrite, `Expr.step` refuses `cnt += is_token_in_rank[i, dst_rank]` with
-- `"incompatible scalar operands"`.
#guard match Expr.step (k23Frame 0 true false) k23UpdateVar with
  | .error e => e == "incompatible scalar operands"
  | .ok _ => false

-- After rewrite, `cnt += is_token_in_rank[0, 0]` adds 1 when `true` and 0 when `false`.
private def runK23Var (cellFlag : Bool) : Except String Int := do
  let s' := ScalarRewrite.promoteBoolArithStmt [`is_token_in_rank] k23UpdateVar
  let f' ← Expr.step (k23Frame 0 cellFlag false) s'
  match f'.names.lookup `cnt with
  | some (.integer n) => .ok n
  | _ => .error "missing cnt"

#guard decide (runK23Var true = .ok 5)
#guard decide (runK23Var false = .ok 4)

-- Scalar-cell variant (`cnt[0] += is_token_in_rank[0, 0]`): refused before, +1 / +0 after.
#guard match Expr.step (k23Frame 0 true true) k23UpdateCell with
  | .error e => e == "incompatible scalar operands"
  | .ok _ => false

private def runK23Cell (cellFlag : Bool) : Except String Int := do
  let s' := ScalarRewrite.promoteBoolArithStmt [`is_token_in_rank] k23UpdateCell
  let f' ← Expr.step (k23Frame 0 cellFlag true) s'
  match (f'.memory.cell cntAddr).readAs .int with
  | some n => .ok n
  | none => .error "missing cnt cell"

#guard decide (runK23Cell true = .ok 5)
#guard decide (runK23Cell false = .ok 4)

-- Refusal control: a raw scalar bool (`cnt += raw_b`) is NOT a bool buffer read, stays
-- untouched, and remains refused by `Expr.step`.
#guard match Expr.step (k23Frame 0 true false)
    (ScalarRewrite.promoteBoolArithStmt [`is_token_in_rank]
      (.update (.variable `cnt) .add (.ident `raw_b))) with
  | .error e => e == "incompatible scalar operands"
  | .ok _ => false

#axiomsClean ScalarRewrite.foldPowV_int32_max
#axiomsClean ScalarRewrite.foldPowV_pow2_25
#axiomsClean ScalarRewrite.foldPowV_overflow_unchanged
#axiomsClean ScalarRewrite.foldPowV_runtime_unchanged
#axiomsClean ScalarRewrite.foldPowV_of_not_hasPow
#axiomsClean ScalarRewrite.promoteBoolArithV_nil
#axiomsClean ScalarRewrite.promoteBoolRead_eval

end TileScaleScalarRewriteTests
