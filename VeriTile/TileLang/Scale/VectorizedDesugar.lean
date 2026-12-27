import VeriTile.TileLang.DSL.Macro

/-! UNSIGNED (#2804 P5, option 3A). Additive `T.vectorized` → `T.serial` desugaring.

Desugars single-thread `T.vectorized` loops into `T.serial` loops before cursor/executor lowering,
with zero edits to `Exec/Stmt.lean`, `Exec/Footprint.lean`, or `Scale/Cursor.lean` (0 moves on
`fork/main` and on `#2887`'s 548-row closure).

Clears inventory rows **K28.33** and **K28.34** (`Combine.lean:147` / `CombinePatched.lean:180`,
`DC:311/322`: `for k in T.vectorized(8): { T.ld(...) }`) as well as K28's local-only
`T.vectorized(8)` loops (`Combine.lean:152,156` / `CombinePatched.lean:185,189`, `DC:315,319`),
which otherwise fail in both `Unroll.dynamic?` and `Exec.loopPlan` (`"unsupported loop schedule"`).

### Semantic note (for limits register)
On a single thread, `T.vectorized(N)` is a codegen vectorization hint with no cross-lane or
cross-thread synchronization; desugaring models it as `N` sequential scalar iterations
(`T.serial`). For K28 `DC:311` (`T.ld(channel_x_buffers[...], recv_value[j, k], nc=True)`),
sequentializing into 8 scalar `T.ld` sites omits vector-load width/alignment and atomic-tearing
distinctions, which are irrelevant for `channel_x_buffers` because reads are synchronized by
`shared_channel_tail_idx` acquire plus `T.sync_warp()`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.TileLang

namespace VectorizedDesugar

/-- Whether a statement is a `T.vectorized` loop header. -/
def isVectorized : Statement → Bool
  | .loop _ it _ _ => it == `T.vectorized
  | _ => Bool.false

/-- Whether any `T.vectorized` loop appears in `ss`, at any nesting depth. -/
def hasVectorized (ss : List Statement) : Bool :=
  Macro.anyNestedList isVectorized ss

mutual
/-- Desugar every `T.vectorized` loop in a statement into `T.serial`, preserving binders,
arguments, and recursively desugared body. All other schedules (`T.serial`, `T.parallel`,
`T.unroll`, etc.) and non-loop statements are left untouched. -/
def desugarStmt : Statement → Statement
  | .loop bs it args body =>
    .loop bs (if it == `T.vectorized then `T.serial else it) args (desugarStmts body)
  | .branch c yes no => .branch c (desugarStmts yes) (desugarStmts no)
  | .kernel grid bs body => .kernel grid bs (desugarStmts body)
  | .role n body => .role n (desugarStmts body)
  | .whileLoop c body => .whileLoop c (desugarStmts body)
  | s => s
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

def desugarStmts : List Statement → List Statement
  | [] => []
  | s :: ss => desugarStmt s :: desugarStmts ss
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

private def desugarProc (f : Procedure) : Procedure :=
  { f with body := desugarStmts f.body }

/-- Desugar every `T.vectorized` loop in a `Program`. -/
def desugarProgram (p : Program) : Program :=
  let defn := match p.definition with
    | .direct f => .direct (desugarProc f)
    | .factory f ms pf r =>
      .factory (desugarProc f) (ms.map desugarProc) (desugarProc pf) r
  { p with definition := defn }

/-! ## Theorems -/

theorem desugarStmt_vectorized (bs : List Name) (args : List Argument) (body : List Statement) :
    desugarStmt (.loop bs `T.vectorized args body) =
      .loop bs `T.serial args (desugarStmts body) := by
  simp [desugarStmt]

mutual
/-- Output of `desugarStmt` contains no `T.vectorized` loop at any depth. -/
theorem desugarStmt_no_vectorized : ∀ (s : Statement),
    Macro.anyNested isVectorized (desugarStmt s) = Bool.false
  | .assign .. => by simp [desugarStmt, Macro.anyNested, isVectorized]
  | .annotate .. => by simp [desugarStmt, Macro.anyNested, isVectorized]
  | .update .. => by simp [desugarStmt, Macro.anyNested, isVectorized]
  | .invoke .. => by simp [desugarStmt, Macro.anyNested, isVectorized]
  | .ret .. => by simp [desugarStmt, Macro.anyNested, isVectorized]
  | .assertStatic .. => by simp [desugarStmt, Macro.anyNested, isVectorized]
  | .breakLoop => by simp [desugarStmt, Macro.anyNested, isVectorized]
  | .continueLoop => by simp [desugarStmt, Macro.anyNested, isVectorized]
  | .branch c yes no => by
    simp [desugarStmt, Macro.anyNested, isVectorized,
      desugarStmts_no_vectorized yes, desugarStmts_no_vectorized no]
  | .kernel grid bs body => by
    simp [desugarStmt, Macro.anyNested, isVectorized, desugarStmts_no_vectorized body]
  | .role n body => by
    simp [desugarStmt, Macro.anyNested, isVectorized, desugarStmts_no_vectorized body]
  | .whileLoop c body => by
    simp [desugarStmt, Macro.anyNested, isVectorized, desugarStmts_no_vectorized body]
  | .loop bs it args body => by
    simp only [desugarStmt, Macro.anyNested, isVectorized, desugarStmts_no_vectorized body,
      Bool.or_false]
    cases h : (it == `T.vectorized) <;> simp [h]
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

theorem desugarStmts_no_vectorized : ∀ (ss : List Statement),
    Macro.anyNestedList isVectorized (desugarStmts ss) = Bool.false
  | [] => by simp [desugarStmts, Macro.anyNestedList]
  | s :: ss => by
    simp [desugarStmts, Macro.anyNestedList, desugarStmt_no_vectorized s,
      desugarStmts_no_vectorized ss]
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

theorem hasVectorized_desugarStmts (ss : List Statement) :
    hasVectorized (desugarStmts ss) = Bool.false :=
  desugarStmts_no_vectorized ss

mutual
/-- Statements without `T.vectorized` are unchanged by `desugarStmt`. -/
theorem desugarStmt_of_not_hasVectorized : ∀ (s : Statement),
    Macro.anyNested isVectorized s = Bool.false → desugarStmt s = s
  | .assign .., _ => by simp [desugarStmt]
  | .annotate .., _ => by simp [desugarStmt]
  | .update .., _ => by simp [desugarStmt]
  | .invoke .., _ => by simp [desugarStmt]
  | .ret .., _ => by simp [desugarStmt]
  | .assertStatic .., _ => by simp [desugarStmt]
  | .breakLoop, _ => by simp [desugarStmt]
  | .continueLoop, _ => by simp [desugarStmt]
  | .branch c yes no, h => by
    simp only [Macro.anyNested, isVectorized, Bool.false_or, Bool.or_eq_false_iff] at h
    simp [desugarStmt, desugarStmts_of_not_hasVectorized yes h.1,
      desugarStmts_of_not_hasVectorized no h.2]
  | .kernel grid bs body, h => by
    simp only [Macro.anyNested, isVectorized, Bool.false_or] at h
    simp [desugarStmt, desugarStmts_of_not_hasVectorized body h]
  | .role n body, h => by
    simp only [Macro.anyNested, isVectorized, Bool.false_or] at h
    simp [desugarStmt, desugarStmts_of_not_hasVectorized body h]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, isVectorized, Bool.false_or] at h
    simp [desugarStmt, desugarStmts_of_not_hasVectorized body h]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, isVectorized, Bool.or_eq_false_iff] at h
    simp [desugarStmt, h.1, desugarStmts_of_not_hasVectorized body h.2]
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

theorem desugarStmts_of_not_hasVectorized : ∀ (ss : List Statement),
    Macro.anyNestedList isVectorized ss = Bool.false → desugarStmts ss = ss
  | [], _ => by simp [desugarStmts]
  | s :: ss, h => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp [desugarStmts, desugarStmt_of_not_hasVectorized s h.1,
      desugarStmts_of_not_hasVectorized ss h.2]
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

end VectorizedDesugar
end VeriTile.TileLang.Scale
