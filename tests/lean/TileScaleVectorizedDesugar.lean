import VeriTile.TileLang.Scale.VectorizedDesugar
import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.CombinePatched
import bench.tilelang.deepep_v1.intranode.References.DispatchPatched
import bench.tilelang.deepep_v1.intranode.References.CachedDispatchPatched
import bench.tilelang.deepep_v1.intranode.References.NotifyDispatchPatched

/-! #2804 P5 (option 3A). Tests for `VeriTile.TileLang.Scale.VectorizedDesugar`.

Addresses inventory rows **K28.33** and **K28.34** (`CombinePatched.lean:180`, `DC:311`:
`for k in T.vectorized(8): { T.ld(...) }`) as well as K28's two local-only `T.vectorized(8)`
loops (`CombinePatched.lean:185,189`, `DC:322` and `DC:324`). Enclosing `DC:308`/`DC:310` rows
(K28.29–K28.32) remain for option 1A, and launch-path wiring is a separate follow-up.

Covers:
1. Quoted K28 (`CombinePatched.programP1`):
   - Before desugaring: 3 `T.vectorized(8)` loops (`DC:311`, `DC:322`, `DC:324`); `DC:311` is
     refused by `Unroll.dynamic?` and `DC:322`/`DC:324` are refused by `Exec.loopPlan`.
   - After `desugarProgram`: `.ok` with 0 `T.vectorized` loops remaining (`!hasVectorized`);
     `DC:311` is admitted by `Unroll.dynamic?`; `DC:322` and `DC:324` evaluate in `Exec.loopPlan`
     to `[0..7]`.
2. B1 lockstep-dependence refusal controls (`#2993` review `8109539531` option (a)):
   - `a[k + 1] = a[k]` (loop-carried RAW/WAR) → `.error crossIterDepRefusal`;
   - `a[k] = 0; b[k] = a[k + 1]` (loop-carried RAW across statements) → `.error crossIterDepRefusal`;
   - `acc[0] += a[k]` (write index does not depend on binder `k`, cross-iteration WAW) → `.error crossIterDepRefusal`.
3. Unchanged controls: K23 (`NotifyDispatchPatched`), K25 (`DispatchPatched`), and K26
   (`CachedDispatchPatched`) have no `T.vectorized` loops and are unchanged by `desugarProgram`.
4. Non-target schedule control: `T.parallel` is NOT desugared to `T.serial`. -/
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

private def errorOf {α : Type} : Except String α → String
  | .ok _ => ""
  | .error e => e

/-! ## 1. Quoted K28 (`CombinePatched.programP1`): DC:311, DC:322, DC:324 -/

private def k28Before := VeriTile.Bench.References.CombinePatched.programP1
private def k28VecLoops := collectVecLoops (kernelBody k28Before)

-- Quoted K28 has exactly 3 `T.vectorized(8)` loops (`DC:311`, `DC:322`, `DC:324`).
#guard VectorizedDesugar.hasVectorized (kernelBody k28Before)
#guard k28VecLoops.length == 3

-- `desugarProgram` succeeds on quoted K28 and leaves zero `T.vectorized` loops.
#guard match VectorizedDesugar.desugarProgram k28Before with
  | .ok p' => !VectorizedDesugar.hasVectorized (kernelBody p') &&
      (collectVecLoops (kernelBody p')).isEmpty
  | .error _ => Bool.false

-- K28.33 / K28.34 (`DC:311`: `for k in T.vectorized(8): { T.ld(...) }`):
-- Refused by `Unroll.dynamic?` before desugaring; admitted after desugaring!
private def k28Dc311 : Statement := k28VecLoops[0]!
private def k28Dc322 : Statement := k28VecLoops[1]!
private def k28Dc324 : Statement := k28VecLoops[2]!

#guard (Unroll.dynamic? [] k28Dc311).isNone
#guard match VectorizedDesugar.desugarStmt k28Dc311 with
  | .ok s' => (Unroll.dynamic? [] s').isSome
  | .error _ => Bool.false

-- Exact header shapes of the three quoted K28 `T.vectorized(8)` loops (`DC:311`, `DC:322`, `DC:324`):
#guard match k28Dc311 with
  | .loop [`k] `T.vectorized [.pos (.integer 8)] [.invoke `T.ld _] => Bool.true
  | _ => Bool.false
#guard match k28Dc322 with
  | .loop [`k] `T.vectorized [.pos (.integer 8)] [.update (.index `values _) .add _] => Bool.true
  | _ => Bool.false
#guard match k28Dc324 with
  | .loop [`j] `T.vectorized [.pos (.integer 8)] [.assign (.index `recv_x _) _] => Bool.true
  | _ => Bool.false

-- `Exec.loopPlan` refuses `T.vectorized(8)` before desugaring and produces `[0..7]` after.
private def vec8 (b : Name) : Statement := .loop [b] `T.vectorized [.pos (.integer 8)] []
example : planVals (vec8 `k) = .error "unsupported loop schedule" := by rfl'
example : (VectorizedDesugar.desugarStmt (vec8 `k) >>= planVals) = .ok [0, 1, 2, 3, 4, 5, 6, 7] := by rfl'
example : planVals (vec8 `j) = .error "unsupported loop schedule" := by rfl'
example : (VectorizedDesugar.desugarStmt (vec8 `j) >>= planVals) = .ok [0, 1, 2, 3, 4, 5, 6, 7] := by rfl'

/-! ## 2. B1 lockstep-dependence refusal controls (#2993 review 8109539531) -/

private def idx (b : Name) (xs : List Value) : Value := .index b (xs.map .atIndex)

-- Counterexample 1: `for k in T.vectorized(8): a[k + 1] = a[k]` (shifted read/write on `a`).
private def shiftedDepLoop : Statement :=
  .loop [`k] `T.vectorized [.pos (.integer 8)]
    [.assign (.index `a [.atIndex (.binary .add (.ident `k) (.integer 1))]) (idx `a [.ident `k])]

#guard errorOf (VectorizedDesugar.desugarStmt shiftedDepLoop) == VectorizedDesugar.crossIterDepRefusal

-- Counterexample 2: `for k in T.vectorized(8): a[k] = 0; b[k] = a[k + 1]` (cross-statement RAW).
private def crossStmtDepLoop : Statement :=
  .loop [`k] `T.vectorized [.pos (.integer 8)]
    [.assign (.index `a [.atIndex (.ident `k)]) (.integer 0),
     .assign (.index `b [.atIndex (.ident `k)]) (idx `a [.binary .add (.ident `k) (.integer 1)])]

#guard errorOf (VectorizedDesugar.desugarStmt crossStmtDepLoop) == VectorizedDesugar.crossIterDepRefusal

-- Counterexample 3: `for k in T.vectorized(8): acc[0] += a[k]` (loop-invariant write target).
private def invariantWriteLoop : Statement :=
  .loop [`k] `T.vectorized [.pos (.integer 8)]
    [.update (.index `acc [.atIndex (.integer 0)]) .add (idx `a [.ident `k])]

#guard errorOf (VectorizedDesugar.desugarStmt invariantWriteLoop) == VectorizedDesugar.crossIterDepRefusal

-- Counterexample 4: `for k in T.vectorized(8): a[k % 2] = b[k]` (non-injective write target).
private def nonInjectiveWriteLoop : Statement :=
  .loop [`k] `T.vectorized [.pos (.integer 8)]
    [.assign (.index `a [.atIndex (.binary .mod (.ident `k) (.integer 2))]) (idx `b [.ident `k])]

#guard errorOf (VectorizedDesugar.desugarStmt nonInjectiveWriteLoop) == VectorizedDesugar.crossIterDepRefusal

/-! ## 3. Unchanged controls: K23, K25, K26 -/

#guard !VectorizedDesugar.hasVectorized (kernelBody VeriTile.Bench.References.NotifyDispatchPatched.programP1)
#guard !VectorizedDesugar.hasVectorized (kernelBody VeriTile.Bench.References.DispatchPatched.programP1P2)
#guard !VectorizedDesugar.hasVectorized (kernelBody VeriTile.Bench.References.CachedDispatchPatched.programP1)
#guard match VectorizedDesugar.desugarProgram VeriTile.Bench.References.NotifyDispatchPatched.programP1 with
  | .ok p' => p' == VeriTile.Bench.References.NotifyDispatchPatched.programP1
  | .error _ => Bool.false

/-! ## 4. Non-target schedule control: `T.parallel` stays `T.parallel` -/

private def parLoop : Statement :=
  .loop [`i] `T.parallel [.pos (.integer 8)] [.assign (.variable `x) (.ident `i)]

#guard match VectorizedDesugar.desugarStmt parLoop with
  | .ok s' => s' == parLoop
  | .error _ => Bool.false

#axiomsClean VectorizedDesugar.desugarStmt_vectorized_ok
#axiomsClean VectorizedDesugar.desugarStmt_vectorized_refused
#axiomsClean VectorizedDesugar.desugarStmt_no_vectorized
#axiomsClean VectorizedDesugar.desugarStmts_no_vectorized
#axiomsClean VectorizedDesugar.hasVectorized_desugarStmts
#axiomsClean VectorizedDesugar.desugarStmt_of_not_hasVectorized
#axiomsClean VectorizedDesugar.desugarStmts_of_not_hasVectorized

end TileScaleVectorizedDesugarTests
