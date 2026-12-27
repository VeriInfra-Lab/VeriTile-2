import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.UniformCells
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CombinePatched
import bench.tilelang.deepep_v1.intranode.References.CachedNotifyCombinePatched
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched

/-! #2804 P3 (#2992) + P5(3A) (#2993) launch-wiring follow-up tests.

Verifies that composing `ScalarRewrite` and `VectorizedDesugar` into `Nested.threadLaunchAt` and
`Nested.rewrittenLaunchAt` clears the target inventory rows directly on the launch path (with
zero frozen-table moves):
1. **K23.7 (`DD:110`):** `cnt += is_token_in_rank[i, dst_rank]` with `is_token_in_rank` bound as a
   `.bool` tensor in `ScaleArgs.tensors` is promoted in `Nested.threadLaunchAt` and
   `Nested.rewrittenLaunchAt`, and executes to `1` / `0` instead of failing with
   `"incompatible scalar operands"`.
2. **K28.16 / K28.17 (`DC:258/259`, `DC:263`) & K27 (`DC:51`):** `2 ** 31 - 1` → `2147483647` and
   `init=2 ** 25` → `33554432` are handled by the pre-pass (`Nested.preLowerBody`) on quoted
   `CombinePatched` and `CachedNotifyCombinePatched`, and clear on both `Nested.threadLaunchAt` and
   `Nested.rewrittenLaunchAt` for the hand-written `k28Snippet` (for K27, `Nested.launchBody` also
   succeeds on the quoted body). On the quoted `CombinePatched` generated launch, `Nested.launchBody`
   is still refused earlier by `Scale.scopedBody` (`only scalar allocations inside serial loops`,
   non-scalar `T.alloc_local` inside `DC:276`), so K28.16/K28.17 clear on the quoted launch only
   once that refusal is lifted.
3. **K28.33 / K28.34 (`DC:311`, plus `DC:322`/`DC:324`):** all 3 `T.vectorized(8)` loops in quoted
   `CombinePatched` are desugared to `T.serial(8)` by `Nested.preLowerBody` (with `DC:311` admitted
   by `Unroll.dynamic?`), and clear on both `Nested.threadLaunchAt` and `Nested.rewrittenLaunchAt`
   for `k28Snippet`; on the quoted K28 generated launch, `Nested.launchBody` still stops earlier at
   `Scale.scopedBody`, so K28.33/K28.34 clear on the quoted launch once that refusal is lifted.
4. **Refusal controls on the launch path:**
   - Cross-iteration dependent `T.vectorized(8)` (`a[k + 1] = a[k]`) is refused with
     `VectorizedDesugar.crossIterDepRefusal` on both `Nested.threadLaunchAt` and
     `Nested.rewrittenLaunchAt`.
   - Runtime `x ** 2` (DL-99) and bare int32-overflowing `2 ** 31` remain unfolded in the launch
     cursor's `todo`. -/
namespace TileScaleLaunchP3P5Tests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def cta0 : Cta := ⟨0, [0]⟩

private def boolTensorRegion : Expr.Scalar :=
  .region { base := ⟨.global 0, ⟨"is_token_in_rank"⟩, 0⟩, axes := Expr.denseAxes [2, 2], dtype := .bool }

private def mkArgs (tensors : List (Name × Expr.Scalar) := []) : ScaleArgs :=
  { rank := 0
    numRanks := 1
    cta := cta0
    grid := [1]
    binders := [`bx]
    threads := [32, 1, 1]
    threadCoord := [0, 0, 0]
    tensors := tensors
    support := Ops.supportConservative }

private def singleThread (a : ScaleArgs) : Agent → Option ScaleArgs :=
  fun actor => if actor = a.threadAgent then some a else none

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

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)

private def isOkCursor (x : Except String Cursor) (p : Cursor → Bool) : Bool :=
  match x with
  | .ok c => p c
  | .error _ => Bool.false

private def isErrEq (x : Except String Cursor) (msg : String) : Bool :=
  match x with
  | .error e => e == msg
  | .ok _ => Bool.false

/-! ## 1. K23.7 (`DD:110`): bool-read-in-arithmetic cleared on `Nested.threadLaunchAt` and `Nested.rewrittenLaunchAt` -/

private def k23Args : ScaleArgs := mkArgs [(`is_token_in_rank, boolTensorRegion)]

-- `ScaleArgs.boolTensorNames` discovers `is_token_in_rank` automatically from `a.tensors`.
#guard k23Args.boolTensorNames == [`is_token_in_rank]

private def k23dd110Stmt : Statement :=
  .update (.variable `cnt) .add (idx `is_token_in_rank [.ident `i, .ident `dst_rank])

private def k23dd110Promoted : Statement :=
  .update (.variable `cnt) .add
    (.call `T.if_then_else [.pos (idx `is_token_in_rank [.ident `i, .ident `dst_rank]),
      .pos (.integer 1), .pos (.integer 0)])

private def k23dd110Body : List Statement :=
  [.assign (.variable `cnt) (.integer 0),
   .assign (.variable `i) (.integer 0),
   .assign (.variable `dst_rank) (.integer 0),
   k23dd110Stmt]

private theorem k23dd110_uniform : ThreadReturn.uniformCheck k23dd110Body = .ok () := by
  decide +kernel

-- On `Nested.threadLaunchAt`, the initial cursor holds the promoted `T.if_then_else` update.
theorem k23dd110_threadLaunchAt_start (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState) :
    (Nested.threadLaunchAt plan env σ (singleThread k23Args) k23dd110Body []).start
      k23Args.threadAgent =
    some (Nested.generatedStart k23Args σ k23dd110Body []) :=
  Nested.threadLaunchAt_start_pre (by simp [singleThread]) k23dd110_uniform

#guard isOkCursor (Nested.generatedStart k23Args (DistState.single default) k23dd110Body []) fun c =>
  c.todo.contains k23dd110Promoted && !c.todo.contains k23dd110Stmt

-- On `Nested.rewrittenLaunchAt`, `k23dd110Body` also starts with the promoted update.
theorem k23dd110_rewrittenLaunchAt_start (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (hb : Nested.launchBody [] k23dd110Body = .ok (none, k23dd110Body)) :
    (Nested.rewrittenLaunchAt plan env σ (singleThread k23Args) [] k23dd110Body []).start
      k23Args.threadAgent =
    some (Nested.generatedStart k23Args σ k23dd110Body []) := by
  have h := Nested.rewrittenLaunchAt_start_pre (plan := plan) (env := env) (σ := σ)
    (threads := singleThread k23Args) (signals := []) (floats := none) (a := k23Args)
    hb (by simp [singleThread]) k23dd110_uniform
  simpa only [Nested.entry] using h

#guard match Nested.launchBody [] k23dd110Body with
  | .ok (none, code) => code == k23dd110Body
  | _ => Bool.false

-- Live execution of the launch cursor's rewritten `todo` succeeds (`cnt = 1` when `true`, `0` when
-- `false`), whereas raw `k23dd110Stmt` fails `Expr.step` with `"incompatible scalar operands"`.
private def k23Mem (b : Bool) : DistState :=
  ⟨1, fun _ => VeriTile.Triton.MemCell.of .bool b, (DistState.single default).context⟩

private def execTodoCnt (b : Bool) (ss : List Statement) : Except String Int := do
  let f0 ← k23Args.toExecFrame (k23Mem b) none
  let f1 ← ss.foldlM (fun f s => Expr.step f s) f0
  match f1.names.lookup `cnt with
  | some (.integer n) => .ok n
  | _ => .error "missing cnt"

#guard decide (execTodoCnt Bool.true k23dd110Body = .error "incompatible scalar operands")
#guard match Nested.generatedStart k23Args (k23Mem Bool.true) k23dd110Body [] with
  | .ok c => decide (execTodoCnt Bool.true c.todo = .ok 1)
  | .error _ => Bool.false
#guard match Nested.generatedStart k23Args (k23Mem Bool.false) k23dd110Body [] with
  | .ok c => decide (execTodoCnt Bool.false c.todo = .ok 0)
  | .error _ => Bool.false

-- Quoted K23 (`NotifyDispatchPatched.programP1`) has `k23dd110Stmt` promoted by `Nested.preLowerBody`.
private def k23QuotedBody := kernelBody VeriTile.Bench.References.NotifyDispatchPatched.programP1

#guard match Nested.preLowerBody k23Args k23QuotedBody with
  | .ok b' => anyStmt (fun s => s == k23dd110Promoted) b' &&
      !anyStmt (fun s => s == k23dd110Stmt) b'
  | .error _ => Bool.false

/-! ## 2. K28.16 / K28.17 (`DC:258/259`, `DC:263`), K27 (`DC:51`), and K28.33 / K28.34 (`DC:311`, `DC:322/324`) -/

private def plainArgs : ScaleArgs := mkArgs []

private def k28Snippet : List Statement :=
  [.assign (.variable `min_head) (.binary .sub (.binary .pow (.integer 2) (.integer 31)) (.integer 1)),
   .branch (.binary .and (.binary .ne (.ident `min_head)
       (.binary .sub (.binary .pow (.integer 2) (.integer 31)) (.integer 1)))
       (.binary .gt (.ident `min_head) (.ident `last_head)))
     [.loop [`k] `T.vectorized [.pos (.integer 8)]
       [.invoke `T.ld [.pos (idx `channel_x_buffers [.ident `k]),
         .pos (idx `recv_value [.ident `j, .ident `k]), .keyword `nc (.boolean Bool.true)]]] []]

private def k28SnippetRewritten : List Statement :=
  [.assign (.variable `min_head) (.integer 2147483647),
   .branch (.binary .and (.binary .ne (.ident `min_head) (.integer 2147483647))
       (.binary .gt (.ident `min_head) (.ident `last_head)))
     [.loop [`k] `T.serial [.pos (.integer 8)]
       [.invoke `T.ld [.pos (idx `channel_x_buffers [.ident `k]),
         .pos (idx `recv_value [.ident `j, .ident `k]), .keyword `nc (.boolean Bool.true)]]] []]

private theorem k28Snippet_uniform : ThreadReturn.uniformCheck k28Snippet = .ok () := by
  decide +kernel
#guard match Nested.launchBody [] k28Snippet with
  | .ok (none, code) => code == k28SnippetRewritten
  | _ => Bool.false
private theorem k28SnippetRewritten_uniform :
    ThreadReturn.uniformCheck k28SnippetRewritten = .ok () := by decide +kernel

-- On `k28Snippet`, both `Nested.threadLaunchAt` and `Nested.rewrittenLaunchAt` clear the K28.16,
-- K28.17, and K28.33/34 shapes (on the quoted K28 body, `Nested.launchBody` still stops earlier
-- at `Scale.scopedBody`'s non-scalar `T.alloc_local` refusal inside `DC:276`).
theorem k28Snippet_threadLaunchAt_start (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState) :
    (Nested.threadLaunchAt plan env σ (singleThread plainArgs) k28Snippet []).start
      plainArgs.threadAgent =
    some (Nested.generatedStart plainArgs σ k28Snippet []) :=
  Nested.threadLaunchAt_start_pre (by simp [singleThread]) k28Snippet_uniform

theorem k28Snippet_rewrittenLaunchAt_start (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (hb : Nested.launchBody [] k28Snippet = .ok (none, k28SnippetRewritten)) :
    (Nested.rewrittenLaunchAt plan env σ (singleThread plainArgs) [] k28Snippet []).start
      plainArgs.threadAgent =
    some (Nested.generatedStart plainArgs σ k28SnippetRewritten []) := by
  have h := Nested.rewrittenLaunchAt_start_pre (plan := plan) (env := env) (σ := σ)
    (threads := singleThread plainArgs) (signals := []) (floats := none) (a := plainArgs)
    hb (by simp [singleThread]) k28SnippetRewritten_uniform
  simpa only [Nested.entry] using h

-- On the launch cursor, zero `**` and zero `T.vectorized` remain, and the `DC:311` loop is
-- admitted by `Unroll.dynamic?` (and unrolled by `Unroll.unrollL`).
#guard isOkCursor (Nested.generatedStart plainArgs (DistState.single default) k28Snippet []) fun c =>
  !hasPowInStmts c.todo && !VectorizedDesugar.hasVectorized c.todo &&
    anyStmt (fun
      | .assign (.variable `min_head) (.integer 2147483647) => Bool.true
      | _ => Bool.false) c.todo

-- Quoted K28 (`CombinePatched.programP1`): `preLowerBody` folds all `**` (`DC:258/259`, `DC:263`)
-- and desugars all 3 `T.vectorized(8)` loops (`DC:311`, `DC:322`, `DC:324`) with `DC:311` admitted
-- by `Unroll.dynamic?`.
private def k28QuotedBody := kernelBody VeriTile.Bench.References.CombinePatched.programP1

#guard hasPowInStmts k28QuotedBody && VectorizedDesugar.hasVectorized k28QuotedBody
#guard match Nested.preLowerBody plainArgs k28QuotedBody with
  | .ok b' =>
    !hasPowInStmts b' && !VectorizedDesugar.hasVectorized b' &&
      anyStmt (fun
        | s@(.loop [`k] `T.serial [.pos (.integer 8)] [.invoke `T.ld _]) =>
          (Unroll.dynamic? [] s).isSome
        | _ => Bool.false) b'
  | .error _ => Bool.false

-- Quoted K27 (`CachedNotifyCombinePatched.program`): `DC:51` (`init=2 ** 25`) folds to `33554432`.
private def k27QuotedBody := kernelBody VeriTile.Bench.References.CachedNotifyCombinePatched.program

#guard hasPowInStmts k27QuotedBody
#guard match Nested.preLowerBody plainArgs k27QuotedBody with
  | .ok b' => !hasPowInStmts b' &&
      anyStmt (fun
        | .assign (.variable `last_head)
            (.call `T.alloc_var [.pos (.string "int32"), .keyword `init (.integer 33554432)]) =>
          Bool.true
        | _ => Bool.false) b'
  | .error _ => Bool.false

/-! ## 3. Refusal controls on both launch paths -/

-- Cross-iteration dependent `T.vectorized(8)` (`a[k + 1] = a[k]`) is refused on BOTH
-- `Nested.threadLaunchAt` (`generatedStart`) and `Nested.rewrittenLaunchAt` (`launchBody`).
private def badVecBody : List Statement :=
  [.loop [`k] `T.vectorized [.pos (.integer 8)]
    [.assign (.index `a [.atIndex (.binary .add (.ident `k) (.integer 1))]) (idx `a [.ident `k])]]

#guard isErrEq (Nested.generatedStart plainArgs (DistState.single default) badVecBody [])
  VectorizedDesugar.crossIterDepRefusal

#guard match Nested.launchBody [] badVecBody with
  | .error e => e == VectorizedDesugar.crossIterDepRefusal
  | .ok _ => Bool.false

theorem badVec_rewrittenLaunchAt_refused (plan : Ops.FillPlan) (env : Launch Unit) (σ : DistState)
    (hb : Nested.launchBody [] badVecBody = .error VectorizedDesugar.crossIterDepRefusal) :
    (Nested.rewrittenLaunchAt plan env σ (singleThread plainArgs) [] badVecBody []).start
      plainArgs.threadAgent =
    some (.error VectorizedDesugar.crossIterDepRefusal) := by
  rw [Nested.rewrittenLaunchAt_refused hb]
  simp [singleThread]

-- Runtime `x ** 2` (DL-99) and overflowing `2 ** 31` stay unfolded on the launch cursor.
private def unclosedPowBody : List Statement :=
  [.assign (.variable `y) (.binary .pow (.ident `x) (.integer 2)),
   .assign (.variable `z) (.binary .pow (.integer 2) (.integer 31))]

#guard isOkCursor (Nested.generatedStart plainArgs (DistState.single default) unclosedPowBody []) fun c =>
  hasPowInStmts c.todo && c.todo == unclosedPowBody

/-! ## 4. Axiom audit -/

#axiomsClean Nested.preLowerBody_id
#axiomsClean Nested.preLowerBody_id_of_empty
#axiomsClean Nested.preLowerBody_id_of_no_bool
#axiomsClean Nested.preLowerBodyWith_id_of_shadowed
#axiomsClean Nested.preLowerBodyWith_id_of_extra_shadowed
#axiomsClean Nested.generatedStart_eq_warp
#axiomsClean Nested.generatedStart_none
#axiomsClean Nested.threadLaunchAt_start
#axiomsClean Nested.threadLaunchAt_start_pre
#axiomsClean Nested.threadLaunchAt_start_warp
#axiomsClean Nested.rewrittenLaunchAt_of_preserved
#axiomsClean Nested.rewrittenLaunchAt_start
#axiomsClean Nested.rewrittenLaunchAt_start_pre
#axiomsClean Nested.threadLaunchAtCells_start_pre

end TileScaleLaunchP3P5Tests
