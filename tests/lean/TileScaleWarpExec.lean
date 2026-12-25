import VeriTile.TileLang.Scale.WarpOps
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched

/-! #2804 P4/P6. `T.shuffle_elect(n)` on `Expr.eval` and `T.sync_warp()` on the executor, as the
pin (TileScale `9ba8a605`): `tl_shuffle_elect<n>` (`src/tl_templates/cuda/intrin.h:88-122`) and
`__syncwarp()` (`src/target/codegen_cuda.cc:2752-2753`, `tilelang/language/builtin.py:1082-1084`).
The probe at the end takes the K25 and K26 sender rounds from the quoted references. -/
namespace TileScaleWarpExecTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def binds (t ℓ m : Int) : List (Name × Expr.Scalar) :=
  [(Expr.threadIdxName, .integer t), (Expr.electLaneName, .integer ℓ),
   (Expr.blockThreadsName, .integer m)]

private def frame (names : List (Name × Expr.Scalar)) : Expr.Frame :=
  ⟨DistState.single default, names, [], none⟩

private def elect (n : Nat) : Value := .call `T.shuffle_elect [.pos (.integer n)]

/-- The boolean of a result; `Scalar` has no decidable equality. -/
private def run (names : List (Name × Expr.Scalar)) (v : Value) : Except String Bool := do
  match ← Expr.eval (frame names) v with
  | .boolean b => return b
  | _ => throw "not a boolean"

/-- Every thread of a 256-thread block gets the value of the DL-152 lowering, `WarpOps.elected`. -/
private def agrees (n ℓ : Nat) : Bool :=
  (List.range 256).all fun t => run (binds t ℓ 256) (elect n) == .ok (WarpOps.elected n ℓ t)

#guard agrees 32 0 && agrees 64 0 && agrees 96 0 && agrees 0 0 && agrees 48 0
#guard agrees 32 7 && agrees 96 31 && agrees 0 5

-- Per thread, one lane per group: lane 0 of warp 0 and of warp 3 (`n = 96`), and only lane `ℓ`.
#guard run (binds 0 0 256) (elect 96) == .ok Bool.true
#guard run (binds 96 0 256) (elect 96) == .ok Bool.true
#guard run (binds 32 0 256) (elect 96) == .ok Bool.false
#guard run (binds 1 0 256) (elect 32) == .ok Bool.false
#guard run (binds 37 5 256) (elect 32) == .ok Bool.true
#guard run (binds 32 0 256) (elect 0) == .ok Bool.false
#guard ((List.range 256).filter fun t => run (binds t 0 256) (elect 96) == .ok Bool.true) == [0, 96, 192]
-- The keyword form of the pinned signature `shuffle_elect(thread_extent)`.
#guard run (binds 0 0 256) (.call `T.shuffle_elect [.keyword `thread_extent (.integer 32)]) == .ok Bool.true
-- It composes in a condition, as at K26 `DD:581`.
#guard run ((`w, .integer 0) :: binds 0 0 256)
  (.binary .and (.binary .eq (.ident `w) (.integer 0)) (elect 32)) == .ok Bool.true

-- Refusals: extents the pin does not compile or divides by zero, symbolic extents, missing or
-- out-of-range bindings, and a block that is not whole warps (a partial warp).
#guard run (binds 0 0 256) (elect 16) == .error "shuffle_elect thread extent below the warp width"
#guard run (binds 0 0 256) (elect 1) == .error "shuffle_elect thread extent below the warp width"
#guard run (binds 0 0 256) (.call `T.shuffle_elect [.pos (.ident `k)]) ==
  .error "shuffle_elect needs a literal thread extent"
#guard run (binds 0 0 256) (.call `T.shuffle_elect []) == .error "shuffle_elect needs a literal thread extent"
#guard run [] (elect 32) == .error "shuffle_elect needs the thread index"
#guard run ((binds 0 0 256).drop 1) (elect 32) == .error "shuffle_elect needs the thread index"
#guard run [(Expr.threadIdxName, .integer 0)] (elect 32) == .error "shuffle_elect needs the elected lane"
#guard run ((binds 0 0 256).take 2) (elect 32) == .error "shuffle_elect needs the block thread count"
#guard run (binds (-1) 0 256) (elect 32) == .error "shuffle_elect: negative thread index"
#guard run (binds 0 32 256) (elect 32) == .error "shuffle_elect: elected lane outside the warp"
#guard run (binds 0 0 100) (elect 32) == .error "shuffle_elect needs a block of whole warps"
#guard run (binds 256 0 256) (elect 32) == .error "shuffle_elect needs a block of whole warps"
#guard run [(Expr.threadIdxName, .boolean Bool.true)] (elect 32) == .error "shuffle_elect needs the thread index"

/-! ## `T.sync_warp()` -/

-- It binds in TileScale mode with no operand; the pin's `sync_warp()` takes none.
#guard ((Statement.invoke `T.sync_warp []).tileOpAt .tileScale).toOption.map (·.contract) ==
  some `T.sync_warp
#guard ((Statement.invoke `T.sync_warp [.pos (.integer (2^32 - 1))]).tileOpAt .tileScale).toBool == Bool.false
#guard ((Statement.invoke `T.sync_warp [.keyword `mask (.integer 1)]).tileOpAt .tileScale).toBool == Bool.false
-- TileLang has no `T.sync_warp`.
#guard ((Statement.invoke `T.sync_warp []).tileOpAt .tileLang).toBool == Bool.false

-- The cursor cuts at it, so the executor's no-op never stands in for the warp barrier.
#guard Cursor.site [] (.invoke `T.sync_warp [])

theorem cursor_sync_warp_refused (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    q.resolveCut (.invoke `T.sync_warp []) a layout = .error "sync_warp has no warp-barrier cut" := by
  simp [Cursor.resolveCut]

theorem sync_warp_steps (ctx : Context) (h : ctx.mode = .tileScale) (f : Expr.Frame) :
    execStmt ctx f (.invoke `T.sync_warp []) = .ok f :=
  execStmt_sync_warp ctx h f

/-! ## Probe: the sender rounds of K25 (`DD:332-338`) and K26 (`DD:601-607`) -/

/-- The body of the first `while` loop, at any depth, whose condition satisfies `p`. -/
private partial def findWhile (p : Value → Bool) : List Statement → Option (List Statement)
  | [] => none
  | s :: ss =>
    let inner := match s with
      | .whileLoop c b => if p c then some b else findWhile p b
      | .branch _ y n => findWhile p y <|> findWhile p n
      | .loop _ _ _ b | .kernel _ _ b | .role _ b => findWhile p b
      | _ => none
    inner <|> findWhile p ss

private def body (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => pf.body
  | .direct fn => fn.body

private def outer : Value := .binary .lt (.ident `token_idx) (.ident `token_end_idx)

private def round (p : Program) : List Statement := (findWhile (reprStr · == reprStr outer) (body p)).getD []

private def k25Round := round VeriTile.Bench.References.DispatchPatched.programP1P2
private def k26Round := round VeriTile.Bench.References.CachedDispatchPatched.programP1

/-- The round's first statement, a branch with no else arm, its arm, and the second statement. -/
private def head (r : List Statement) : Option (Value × List Statement × Statement) :=
  match r with
  | .branch c yes [] :: s :: _ => some (c, yes, s)
  | _ => none

-- The first statement is `if T.shuffle_elect(32): T.wait_ge(...)`, the second `T.sync_warp()`.
#guard (head k26Round).map (fun (c, _, s) => reprStr c == reprStr (elect 32) &&
  reprStr s == reprStr (Statement.invoke `T.sync_warp [])) == some Bool.true
#guard (head k25Round).map (fun (c, _, s) => reprStr c == reprStr (elect 32) &&
  reprStr s == reprStr (Statement.invoke `T.sync_warp [])) == some Bool.true

-- The condition is decided on every lane: lane 0 is elected (`ℓ = 0`), lane 1 is not.
#guard (head k26Round).map (fun (c, _, _) => run (binds 0 0 256) c == .ok Bool.true &&
  run (binds 1 0 256) c == .ok Bool.false) == some Bool.true

-- The arm's statement: the elected lane's next refusal, the same in K25 and K26.
#guard (head k26Round).map (fun (_, yes, _) => match yes with
  | [s@(.invoke `T.wait_ge _)] => (s.tileOpAt .tileScale).toBool == Bool.false
  | _ => Bool.false) == some Bool.true
#guard (head k25Round).map (fun (_, yes, _) => match yes with
  | [s@(.invoke `T.wait_ge _)] => (s.tileOpAt .tileScale).toBool == Bool.false
  | _ => Bool.false) == some Bool.true

-- The third statement, where a lane that is not elected stops when the context does not
-- allocate it: `chunk_token_idx = T.alloc_var("int32")` (K25 `DD:337`, K26 `DD:606`).
#guard k26Round[2]?.map (fun s => match s with
  | .assign (.variable `chunk_token_idx) (.call `T.alloc_var _) =>
    (Expr.step (frame (binds 1 0 256)) s).toBool == Bool.false
  | _ => Bool.false) == some Bool.true
#guard k25Round[2]?.map (fun s => match s with
  | .assign (.variable `chunk_token_idx) (.call `T.alloc_var _) => Bool.true
  | _ => Bool.false) == some Bool.true

/-- A lane that is not elected skips the arm and leaves the frame as it was. -/
theorem round_head_not_elected (ctx : Context) (yes : List Statement) :
    execStmt ctx (frame (binds 1 0 256)) (.branch (elect 32) yes []) = .ok (frame (binds 1 0 256)) := by
  have he : WarpOps.elected 32 0 1 = Bool.false := by decide
  have hc : Expr.eval (frame (binds 1 0 256)) (elect 32) = .ok (.boolean Bool.false) := by
    show Expr.eval _ (.call `T.shuffle_elect [.pos (.integer 32)]) = _
    rw [WarpOps.eval_shuffle_elect (f := frame (binds 1 0 256)) (n := 32) (ℓ := 0) (t := 1) (m := 256)
      (by decide) rfl rfl rfl (by decide) (by decide) (by decide), he]
  unfold execStmt
  rw [Runtime.runStmt]
  · simp only [localRuntime, id, hc, bind, Except.bind, Bool.false_eq_true, ↓reduceIte]
    rw [Runtime.runStmts]
  all_goals intros; contradiction

/-- The elected lane takes the arm. -/
theorem round_head_elected (ctx : Context) (yes : List Statement) :
    execStmt ctx (frame (binds 0 0 256)) (.branch (elect 32) yes []) =
      execStmts ctx (frame (binds 0 0 256)) yes := by
  have he : WarpOps.elected 32 0 0 = Bool.true := by decide
  have hc : Expr.eval (frame (binds 0 0 256)) (elect 32) = .ok (.boolean Bool.true) := by
    show Expr.eval _ (.call `T.shuffle_elect [.pos (.integer 32)]) = _
    rw [WarpOps.eval_shuffle_elect (f := frame (binds 0 0 256)) (n := 32) (ℓ := 0) (t := 0) (m := 256)
      (by decide) rfl rfl rfl (by decide) (by decide) (by decide), he]
  unfold execStmt execStmts
  rw [Runtime.runStmt]
  · simp only [localRuntime, id, hc, bind, Except.bind, ↓reduceIte]
  all_goals intros; contradiction

end TileScaleWarpExecTests
