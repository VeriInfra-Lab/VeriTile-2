import VeriTile.TileLang.Scale.LoopControl
import VeriTile.TileLang.DSL.Expr
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CombinePatched

/-! #2804 P7 (option a1). Tests for `VeriTile.TileLang.Scale.LoopControl`.

Covers:
1. All three DeepEP `continue` sites taken directly from the quoted patched references:
   - K25 `DD:354` (`DispatchPatched.programP1P2`, `if not is_token_in_rank[...]: { token_idx += 1; continue }; B`)
   - K26 `DD:623` (`CachedDispatchPatched.programP1`, same pattern)
   - K28 `DC:287` (`CombinePatched.programP1`, trailing `continue` in `while T.warp_any(...)`)
2. Refusal controls:
   - `continue` nested inside an inner `while` or `for` loop (`nestedLoopRefusal`), including the
     outer K25/K26 `while token_idx < token_end_idx` loop whose body contains the inner `while`
     loop with `continue`
   - `break` at all three DeepEP `break` sites (K25 `DD:454`, K26 `DD:705`, K28 `DC:251`)
     refused with `breakRefusal`
   - `continue` outside a loop refused by `elimLoop` with `outsideLoopRefusal`
3. One-iteration execution check via `Expr.step` proving that hoisting `B` into `else` skips `B`
   when the guard holds and runs `B` when the guard fails. -/
namespace TileScaleLoopControlTests
open Lean VeriTile.TileLang VeriTile.TileLang.Scale

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

/-- Collect every `whileLoop` statement at any depth in a statement list. -/
private def collectWhile : List Statement → List Statement
  | [] => []
  | s@(.whileLoop _ body) :: ss => s :: collectWhile body ++ collectWhile ss
  | .branch _ a b :: ss => collectWhile a ++ collectWhile b ++ collectWhile ss
  | .loop _ _ _ body :: ss | .kernel _ _ body :: ss | .role _ body :: ss =>
      collectWhile body ++ collectWhile ss
  | _ :: ss => collectWhile ss

private def whileBody : Statement → List Statement
  | .whileLoop _ body => body
  | _ => []

private def errorOf {α : Type} : Except String α → String
  | .ok _ => ""
  | .error e => e

private def isOk {α : Type} : Except String α → Bool
  | .ok _ => Bool.true
  | .error _ => Bool.false

private def k25Whiles : List Statement :=
  collectWhile (kernelBody VeriTile.Bench.References.DispatchPatched.programP1P2)

private def k26Whiles : List Statement :=
  collectWhile (kernelBody VeriTile.Bench.References.CachedDispatchPatched.programP1)

private def k28Whiles : List Statement :=
  collectWhile (kernelBody VeriTile.Bench.References.CombinePatched.programP1)

/-- K25 inner send `while` loop containing `DD:354` `continue`. -/
private def k25ContinueLoop : Statement :=
  (k25Whiles.filter fun s => LoopControl.hasContinue (whileBody s) &&
      !(whileBody s).any fun | .whileLoop .. => Bool.true | _ => Bool.false).head!

/-- K25 outer send `while` loop wrapping the inner loop with `continue`. -/
private def k25OuterContinueLoop : Statement :=
  (k25Whiles.filter fun s => LoopControl.hasContinue (whileBody s) &&
      (whileBody s).any fun | .whileLoop .. => Bool.true | _ => Bool.false).head!

/-- K25 inner recv polling `while` loop containing `DD:454` `break`. -/
private def k25BreakLoop : Statement :=
  (k25Whiles.filter fun s => LoopControl.hasBreak (whileBody s) &&
      !(whileBody s).any fun | .whileLoop .. => Bool.true | _ => Bool.false).head!

/-- K26 inner send `while` loop containing `DD:623` `continue`. -/
private def k26ContinueLoop : Statement :=
  (k26Whiles.filter fun s => LoopControl.hasContinue (whileBody s) &&
      !(whileBody s).any fun | .whileLoop .. => Bool.true | _ => Bool.false).head!

/-- K26 inner recv polling `while` loop containing `DD:705` `break`. -/
private def k26BreakLoop : Statement :=
  (k26Whiles.filter fun s => LoopControl.hasBreak (whileBody s) &&
      !(whileBody s).any fun | .whileLoop .. => Bool.true | _ => Bool.false).head!

/-- K28 polling `while T.warp_any(...)` loop containing `DC:287` trailing `continue`. -/
private def k28ContinueLoop : Statement :=
  (k28Whiles.filter fun s => LoopControl.hasContinue (whileBody s)).head!

/-- K28 manager `while` loop containing `DC:251` `break`. -/
private def k28BreakLoop : Statement :=
  (k28Whiles.filter fun s => LoopControl.hasBreak (whileBody s)).head!

/-! ## 1. Positive: all three quoted DeepEP `continue` sites -/

private def k25Guard : Value :=
  .not (.index `is_token_in_rank [.atIndex (.ident `token_idx), .atIndex (.ident `responsible_rank)])

private def tokenInc : Statement := .update (.variable `token_idx) .add (.integer 1)
private def chunkInc : Statement := .update (.variable `chunk_token_idx) .add (.integer 1)

-- K25 `DD:354`: `if not is_token_in_rank[...]: { token_idx += 1; continue }; B`
-- Hoists the exact post-`if` suffix `B` (starting with `dst_slot_idx` and ending with
-- `chunk_token_idx += 1; token_idx += 1`) into the `else` arm, and leaves `yes = [token_idx += 1]`.
#guard LoopControl.hasContinue (whileBody k25ContinueLoop)
#guard match LoopControl.elimLoop k25ContinueLoop with
  | .ok (.whileLoop _ [_, .branch c yes no]) =>
      !LoopControl.hasContinue [Statement.branch c yes no] &&
      c == k25Guard &&
      yes == [tokenInc] &&
      no.length == 6 &&
      no.getLast? == some tokenInc &&
      no.dropLast.getLast? == some chunkInc
  | _ => Bool.false

-- K26 `DD:623`: same hoist structure on the quoted patched K26 body.
#guard LoopControl.hasContinue (whileBody k26ContinueLoop)
#guard match LoopControl.elimLoop k26ContinueLoop with
  | .ok (.whileLoop _ [_, .branch c yes no]) =>
      !LoopControl.hasContinue [Statement.branch c yes no] &&
      c == k25Guard &&
      yes == [tokenInc] &&
      no.length == 6 &&
      no.getLast? == some tokenInc &&
      no.dropLast.getLast? == some chunkInc
  | _ => Bool.false

-- K28 `DC:287`: trailing `continue` is dropped, leaving only the single `T.ld(...)` statement.
#guard LoopControl.hasContinue (whileBody k28ContinueLoop)
#guard (whileBody k28ContinueLoop).length == 2
#guard match LoopControl.elimLoop k28ContinueLoop with
  | .ok (.whileLoop _ [s]) =>
      !LoopControl.hasContinue [s] &&
      s == (whileBody k28ContinueLoop).head!
  | _ => Bool.false

/-! ## 2. Refusal controls -/

private def sA : Statement := .update (.variable `x) .add (.integer 1)
private def sB : Statement := .update (.variable `y) .add (.integer 10)
private def sC : Statement := .update (.variable `z) .add (.integer 100)
private def cFlag : Value := .ident `flag

-- Nested `continue` inside an inner `for` loop is refused with `nestedLoopRefusal`.
#guard errorOf (LoopControl.elimBody
    [.loop [`i] `T.serial [.pos (.integer 4)] [.continueLoop], sB] []) ==
  LoopControl.nestedLoopRefusal

-- Nested `continue` inside an inner `while` loop is refused with `nestedLoopRefusal`.
#guard errorOf (LoopControl.elimBody
    [.whileLoop cFlag [.continueLoop], sB] []) ==
  LoopControl.nestedLoopRefusal

-- Nested `continue` inside an inner `while` loop under a branch is refused with `nestedLoopRefusal`.
#guard errorOf (LoopControl.elimBody
    [.branch cFlag [.whileLoop cFlag [.continueLoop]] [], sB] []) ==
  LoopControl.nestedLoopRefusal

-- Outer K25 `while` loop wrapping the inner K25 `while` loop with `continue` is refused by
-- `elimLoop` on the outer loop with `nestedLoopRefusal`.
#guard errorOf (LoopControl.elimLoop k25OuterContinueLoop) == LoopControl.nestedLoopRefusal

-- All three DeepEP `break` sites stay refused with `breakRefusal`.
#guard errorOf (LoopControl.elimLoop k25BreakLoop) == LoopControl.breakRefusal
#guard errorOf (LoopControl.elimLoop k26BreakLoop) == LoopControl.breakRefusal
#guard errorOf (LoopControl.elimLoop k28BreakLoop) == LoopControl.breakRefusal

-- Synthetic `break` in a branch arm is refused with `breakRefusal`.
#guard errorOf (LoopControl.elimBody [.branch cFlag [sA, .breakLoop] [], sB] []) ==
  LoopControl.breakRefusal

-- `continue` outside a loop is refused by `elimLoop` with `outsideLoopRefusal`.
#guard errorOf (LoopControl.elimLoop .continueLoop) == LoopControl.outsideLoopRefusal
#guard errorOf (LoopControl.elimLoop (.branch cFlag [sA, .continueLoop] [])) ==
  LoopControl.outsideLoopRefusal

-- Control-free statement is unchanged by `elimLoop`.
#guard match LoopControl.elimLoop sA with
  | .ok s => s == sA
  | .error _ => Bool.false

/-! ## 3. Exact suffix-hoisting check & 1-iteration execution semantics -/

-- Exact suffix order: `if flag: { x += 1; continue }; y += 10; z += 100`
-- MUST become `if flag: { x += 1 } else: { y += 10; z += 100 }` (NOT dropping `z += 100` or
-- leaking `y += 10; z += 100` into the `then` arm!).
theorem suffix_hoist_exact :
    LoopControl.elimBody [.branch cFlag [sA, .continueLoop] [], sB, sC] [] =
      .ok [.branch cFlag [sA] [sB, sC]] := by
  simp [LoopControl.elimBody, LoopControl.hasContinue, LoopControl.hasBreak,
    LoopControl.isContinue, LoopControl.isBreak, Macro.anyNestedList, Macro.anyNested,
    cFlag, sA, sB, sC, bind, Except.bind, pure, Except.pure]

-- Nested branch: `if c1: { if c2: { x += 1; continue }; y += 10 }; z += 100`
-- Hoists `z += 100` into BOTH arms of the outer branch and `y += 10; z += 100` into the `else`
-- arm of the inner branch, while dropping both `y += 10` and `z += 100` at `continue`.
private def cFlag2 : Value := .ident `flag2

theorem nested_branch_suffix_hoist_exact :
    LoopControl.elimBody
      [.branch cFlag [.branch cFlag2 [sA, .continueLoop] [], sB] [], sC] [] =
      .ok [.branch cFlag [.branch cFlag2 [sA] [sB, sC]] [sC]] := by
  simp [LoopControl.elimBody, LoopControl.hasContinue, LoopControl.hasBreak,
    LoopControl.isContinue, LoopControl.isBreak, Macro.anyNestedList, Macro.anyNested,
    cFlag, cFlag2, sA, sB, sC, bind, Except.bind, pure, Except.pure]

-- Trailing `continue` exact check (K28 `DC:287` shape).
theorem trailing_continue_exact :
    LoopControl.elimBody [sA, sB, .continueLoop] [] = .ok [sA, sB] := by
  simp [LoopControl.elimBody, LoopControl.hasContinue, LoopControl.hasBreak,
    LoopControl.isContinue, LoopControl.isBreak, Macro.anyNestedList, Macro.anyNested,
    sA, sB, bind, Except.bind, pure, Except.pure]

-- Simple 1-iteration straight-line/branch interpreter over `Expr.step` to confirm runtime behavior.
private def runSimple (f : Expr.Frame) : List Statement → Except String Expr.Frame
  | [] => .ok f
  | .branch c yes no :: ss => do
    let v ← Expr.eval f c
    match v with
    | .boolean true => do
      let f' ← runSimple f yes
      runSimple f' ss
    | .boolean false => do
      let f' ← runSimple f no
      runSimple f' ss
    | _ => .error "expected boolean condition"
  | s :: ss => do
    let f' ← Expr.step f s
    runSimple f' ss

private def mkFrame (flag : Bool) : Expr.Frame :=
  { names := [(`flag, .boolean flag), (`x, .integer 0), (`y, .integer 0), (`z, .integer 0)]
    fixed := []
    memory := VeriTile.Dist.DistState.single default
    floats := none }

private def evalTransformed (flag : Bool) : Except String (Int × Int × Int) := do
  let b ← LoopControl.elimBody [.branch cFlag [sA, .continueLoop] [], sB, sC] []
  let f' ← runSimple (mkFrame flag) b
  match f'.names.lookup `x, f'.names.lookup `y, f'.names.lookup `z with
  | some (.integer vx), some (.integer vy), some (.integer vz) => .ok (vx, vy, vz)
  | _, _, _ => .error "missing output"

-- When `flag = true`, `continue` skips `y += 10; z += 100` (so `x = 1, y = 0, z = 0`).
#guard decide (evalTransformed true = .ok (1, 0, 0))

-- When `flag = false`, `y += 10; z += 100` runs and `x` stays `0` (so `x = 0, y = 10, z = 100`).
#guard decide (evalTransformed false = .ok (0, 10, 100))

#axiomsClean LoopControl.elimBody_nil
#axiomsClean LoopControl.elimBody_continue
#axiomsClean LoopControl.elimBody_break
#axiomsClean LoopControl.elimBody_branch
#axiomsClean LoopControl.elimBody_of_not_hasControl
#axiomsClean LoopControl.elimBody_trailing_continue
#axiomsClean LoopControl.elimBody_if_continue_suffix
#axiomsClean LoopControl.elimBody_no_control
#axiomsClean LoopControl.elimBody_no_continue
#axiomsClean LoopControl.elimBody_no_break
#axiomsClean LoopControl.elimLoop_while_no_control
#axiomsClean suffix_hoist_exact
#axiomsClean nested_branch_suffix_hoist_exact
#axiomsClean trailing_continue_exact

end TileScaleLoopControlTests
