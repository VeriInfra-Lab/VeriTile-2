import VeriTile.TileLang.Scale.VectorizedDesugar
import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CombinePatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched

/-! #2804 P5 (option 3A). Tests for `VeriTile.TileLang.Scale.VectorizedDesugar`.

Clears inventory rows **K28.33** and **K28.34** (`CombinePatched.lean:180`, `DC:311/322`:
`for k in T.vectorized(8): { T.ld(...) }`) as well as K28's two local-only `T.vectorized(8)`
loops (`CombinePatched.lean:185,189`, `DC:315,319`).

Covers:
1. Quoted K28 (`CombinePatched.programP1`):
   - Before desugaring: 3 `T.vectorized(8)` loops; `DC:311` is refused by `Unroll.dynamic?`
     and `DC:315`/`DC:319` are refused by `Exec.loopPlan` (`"unsupported loop schedule"`).
   - After `desugarProgram`: 0 `T.vectorized` loops remain (`!hasVectorized`); `DC:311` is
     admitted by `Unroll.dynamic?` (clearing K28.33/K28.34); `DC:315` and `DC:319` evaluate in
     `Exec.loopPlan` to `[0, 1, 2, 3, 4, 5, 6, 7]`.
2. Unchanged controls: K23 (`NotifyDispatchPatched`), K25 (`DispatchPatched`), and K26
   (`CachedDispatchPatched`) have no `T.vectorized` loops and are unchanged by `desugarProgram`.
3. Non-target schedule control: `T.parallel` is NOT desugared to `T.serial`. -/
namespace TileScaleVectorizedDesugarTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

private def kernelBody (p : Program) : List Statement :=
  match p.definition with
  | .factory _ _ pf _ => match pf.body.find? (fun | .kernel .. => Bool.true | _ => Bool.false) with
    | some (.kernel _ _ b) => b
    | _ => []
  | _ => []

private def collectVecLoops : List Statement → List Statement
  | [] => []
  | s@(.loop _ it _ body) :: ss =>
    (if it == `T.vectorized then [s] else []) ++ collectVecLoops body ++ collectVecLoops ss
  | .branch _ a b :: ss => collectVecLoops a ++ collectVecLoops b ++ collectVecLoops ss
  | .kernel _ _ body :: ss | .role _ body :: ss | .whileLoop _ body :: ss =>
    collectVecLoops body ++ collectVecLoops ss
  | _ :: ss => collectVecLoops ss

private def emptyFrame : Expr.Frame := ⟨.single default, [], [], none⟩

private noncomputable def planVals (s : Statement) : Except String (List Int) := do
  let l ← s.loopForm
  let plan ← Exec.loopPlan emptyFrame l
  plan.mapM fun
    | [(_, .integer z)] => .ok z
    | _ => .error "unexpected binding"

/-! ## 1. Quoted K28 (`CombinePatched.programP1`): clears K28.33, K28.34, plus DC:315/DC:319 -/

private def k28Before := VeriTile.Bench.References.CombinePatched.programP1
private def k28After := VectorizedDesugar.desugarProgram k28Before
private def k28VecLoops := collectVecLoops (kernelBody k28Before)

-- Quoted K28 has exactly 3 `T.vectorized(8)` loops (`DC:311`, `DC:315`, `DC:319`).
#guard VectorizedDesugar.hasVectorized (kernelBody k28Before)
#guard k28VecLoops.length == 3

-- After `desugarProgram`, zero `T.vectorized` loops remain in K28.
#guard !VectorizedDesugar.hasVectorized (kernelBody k28After)
#guard (collectVecLoops (kernelBody k28After)).isEmpty

-- K28.33 / K28.34 (`DC:311`: `for k in T.vectorized(8): { T.ld(...) }`):
-- Refused by `Unroll.dynamic?` before desugaring; admitted after desugaring!
private def k28Dc311 : Statement := k28VecLoops[0]!
private def k28Dc315 : Statement := k28VecLoops[1]!
private def k28Dc319 : Statement := k28VecLoops[2]!

#guard (Unroll.dynamic? [] k28Dc311).isNone
#guard (Unroll.dynamic? [] (VectorizedDesugar.desugarStmt k28Dc311)).isSome

-- Exact header shapes of the three quoted K28 `T.vectorized(8)` loops (`DC:311`, `DC:315`, `DC:319`):
#guard match k28Dc311 with
  | .loop [`k] `T.vectorized [.pos (.integer 8)] [.invoke `T.ld _] => Bool.true
  | _ => Bool.false
#guard match k28Dc315 with
  | .loop [`k] `T.vectorized [.pos (.integer 8)] [.update (.index `values _) .add _] => Bool.true
  | _ => Bool.false
#guard match k28Dc319 with
  | .loop [`j] `T.vectorized [.pos (.integer 8)] [.assign (.index `recv_x _) _] => Bool.true
  | _ => Bool.false

-- `Exec.loopPlan` refuses `T.vectorized(8)` before desugaring and produces `[0..7]` after.
private def vec8 (b : Name) : Statement := .loop [b] `T.vectorized [.pos (.integer 8)] []
example : planVals (vec8 `k) = .error "unsupported loop schedule" := by rfl'
example : planVals (VectorizedDesugar.desugarStmt (vec8 `k)) = .ok [0, 1, 2, 3, 4, 5, 6, 7] := by rfl'
example : planVals (vec8 `j) = .error "unsupported loop schedule" := by rfl'
example : planVals (VectorizedDesugar.desugarStmt (vec8 `j)) = .ok [0, 1, 2, 3, 4, 5, 6, 7] := by rfl'

/-! ## 2. Unchanged controls: K23, K25, K26 -/

#guard !VectorizedDesugar.hasVectorized (kernelBody VeriTile.Bench.References.NotifyDispatchPatched.programP1)
#guard !VectorizedDesugar.hasVectorized (kernelBody VeriTile.Bench.References.DispatchPatched.programP1P2)
#guard !VectorizedDesugar.hasVectorized (kernelBody VeriTile.Bench.References.CachedDispatchPatched.programP1)
#guard VectorizedDesugar.desugarProgram VeriTile.Bench.References.NotifyDispatchPatched.programP1 ==
  VeriTile.Bench.References.NotifyDispatchPatched.programP1

/-! ## 3. Non-target schedule control: `T.parallel` stays `T.parallel` -/

private def parLoop : Statement :=
  .loop [`i] `T.parallel [.pos (.integer 8)] [.assign (.variable `x) (.ident `i)]

#guard VectorizedDesugar.desugarStmt parLoop == parLoop

#axiomsClean VectorizedDesugar.desugarStmt_vectorized
#axiomsClean VectorizedDesugar.desugarStmt_no_vectorized
#axiomsClean VectorizedDesugar.desugarStmts_no_vectorized
#axiomsClean VectorizedDesugar.hasVectorized_desugarStmts
#axiomsClean VectorizedDesugar.desugarStmt_of_not_hasVectorized
#axiomsClean VectorizedDesugar.desugarStmts_of_not_hasVectorized

end TileScaleVectorizedDesugarTests
