import VeriTile.TileLang.DSL.Macro

/-! UNSIGNED (#2804 P5, option 3A). Additive, dependence-checked `T.vectorized` → `T.serial`
desugaring.

Desugars single-thread `T.vectorized` loops into `T.serial` loops before cursor/executor lowering,
with zero edits to `Exec/Stmt.lean`, `Exec/Footprint.lean`, or `Scale/Cursor.lean` (0 moves on
`fork/main` and on `#2887`'s table).

Addresses inventory rows **K28.33** and **K28.34** (`Combine.lean:147` / `CombinePatched.lean:180`,
`DC:311`: `for k in T.vectorized(8): { T.ld(...) }`) as well as K28's two local-only
`T.vectorized(8)` loops (`Combine.lean:152,156` / `CombinePatched.lean:185,189`, `DC:322` and
`DC:324`), which otherwise fail in both `Unroll.dynamic?` and `Exec.loopPlan`
(`"unsupported loop schedule"`). Note that K28's enclosing `DC:308`/`DC:310` serial loops
(K28.29–K28.32) remain for option 1A, and wiring this pass into a launch entry is a separate
follow-up.

### Lockstep-dependence guard & semantic note (for limits register)
TVM's `TLVectorizer` (`vectorize_loop.cc` L213–223) executes all lanes of a `T.vectorized(N)`
loop in lockstep, which agrees with `T.serial(N)` only when no iteration reads or writes a cell
that another iteration writes. `admitsVectorizedBody` enforces this syntactically: every
desugared `T.vectorized` loop must have a single binder `i`, every buffer write in its body must
index by an expression mentioning `i` (ruling out cross-iteration WAW such as `acc[0] += a[i]`),
all writes to the same buffer must use the same index expression, and every read of any written
buffer must use that same index expression (refusing e.g. `a[i + 1] = a[i]` and
`a[i] = 0; b[i] = a[i + 1]` by name with `crossIterDepRefusal`).

For K28 `DC:311` (`T.ld(channel_x_buffers[...], recv_value[j, k], nc=True)`), sequentializing
into 8 scalar `T.ld` sites omits vector-load width/alignment and atomic-tearing distinctions
(memory ordering of `nc=True` itself is covered by `DL-86`). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.TileLang

namespace VectorizedDesugar

/-- Refusal when a `T.vectorized` loop body fails the syntactic lockstep-dependence check
(cross-iteration read/write or write/write dependence, or unsupported statement form). -/
def crossIterDepRefusal : String :=
  "vectorized loop body may have cross-iteration memory dependence"

/-- Refusal when a `T.vectorized` loop does not have a single binder. -/
def singleBinderRefusal : String :=
  "vectorized loop needs a single binder"

/-- Whether a statement is a `T.vectorized` loop header. -/
def isVectorized : Statement → Bool
  | .loop _ it _ _ => it == `T.vectorized
  | _ => Bool.false

/-- Whether any `T.vectorized` loop appears in `ss`, at any nesting depth. -/
def hasVectorized (ss : List Statement) : Bool :=
  Macro.anyNestedList isVectorized ss

/-! ## Syntactic lockstep-dependence guard (#2993 B1 option (a)) -/

mutual
private def valueMentions (binder : Name) : Value → Bool
  | .ident n => n == binder
  | .index _ cs => indicesMention binder cs
  | .call _ args => argsMention binder args
  | .list xs | .tuple xs => valuesMention binder xs
  | .neg x | .not x => valueMentions binder x
  | .binary _ x y => valueMentions binder x || valueMentions binder y
  | .conditional a b c => valueMentions binder a || valueMentions binder b || valueMentions binder c
  | _ => Bool.false
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private def valuesMention (binder : Name) : List Value → Bool
  | [] => Bool.false
  | x :: xs => valueMentions binder x || valuesMention binder xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private def argsMention (binder : Name) : List Argument → Bool
  | [] => Bool.false
  | .pos x :: xs | .keyword _ x :: xs => valueMentions binder x || argsMention binder xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private def indicesMention (binder : Name) : List Index → Bool
  | [] => Bool.false
  | .atIndex v :: is => valueMentions binder v || indicesMention binder is
  | .slice a b :: is =>
    (match a with | none => Bool.false | some v => valueMentions binder v) ||
    (match b with | none => Bool.false | some v => valueMentions binder v) ||
    indicesMention binder is
termination_by is => sizeOf is
decreasing_by all_goals decreasing_tactic
end

mutual
private def readsV : Value → List (Name × List Index)
  | .index b cs => (b, cs) :: readsIs cs
  | .call _ args => readsAs args
  | .list xs | .tuple xs => readsVs xs
  | .neg x | .not x => readsV x
  | .binary _ x y => readsV x ++ readsV y
  | .conditional a b c => readsV a ++ readsV b ++ readsV c
  | _ => []
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private def readsVs : List Value → List (Name × List Index)
  | [] => []
  | x :: xs => readsV x ++ readsVs xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private def readsAs : List Argument → List (Name × List Index)
  | [] => []
  | .pos x :: xs | .keyword _ x :: xs => readsV x ++ readsAs xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private def readsIs : List Index → List (Name × List Index)
  | [] => []
  | .atIndex v :: is => readsV v ++ readsIs is
  | .slice a b :: is =>
    (match a with | none => [] | some v => readsV v) ++
    (match b with | none => [] | some v => readsV v) ++
    readsIs is
termination_by is => sizeOf is
decreasing_by all_goals decreasing_tactic
end

/-- Conservatively extract `(writes, reads)` from one statement inside a `T.vectorized` body.
Admits indexed buffer assignments, indexed buffer updates, and `T.ld(src, dst[...], ...)`; returns
`none` (refused) for scalar variable rebinds, nested control flow, or other calls that could carry
cross-iteration dependence. -/
private def stmtAccesses? : Statement → Option (List (Name × List Index) × List (Name × List Index))
  | .assign (.index b cs) v => some ([(b, cs)], readsIs cs ++ readsV v)
  | .update (.index b cs) _ v => some ([(b, cs)], (b, cs) :: readsIs cs ++ readsV v)
  | .invoke `T.ld (.pos src :: .pos (.index b cs) :: rest) =>
    some ([(b, cs)], readsV src ++ readsIs cs ++ readsAs rest)
  | _ => none

private def stmtsAccesses? : List Statement → Option (List (Name × List Index) × List (Name × List Index))
  | [] => some ([], [])
  | s :: ss => do
    let (w1, r1) ← stmtAccesses? s
    let (w2, r2) ← stmtsAccesses? ss
    return (w1 ++ w2, r1 ++ r2)

/-- Whether `v` is a unit-stride affine function of `binder` (`i`, `e + i`, `i + e`, or `i - e`
where `e` does not mention `binder`), hence strictly injective across iterations. -/
private def isUnitAffineIn (binder : Name) : Value → Bool
  | .ident n => n == binder
  | .binary .add x (.ident n) => n == binder && !valueMentions binder x
  | .binary .add (.ident n) y => n == binder && !valueMentions binder y
  | .binary .sub (.ident n) y => n == binder && !valueMentions binder y
  | _ => Bool.false

/-- Whether `cs` contains at least one coordinate that is unit-stride affine in `binder` (so
distinct iterations of `binder` address distinct cells). -/
private def indicesInjectiveIn (binder : Name) : List Index → Bool
  | [] => Bool.false
  | .atIndex v :: is => isUnitAffineIn binder v || indicesInjectiveIn binder is
  | .slice _ _ :: is => indicesInjectiveIn binder is

/-- Syntactic lockstep-dependence guard (#2993 B1 option (a)): admits a `T.vectorized` body for
binder `i` only when:
1. Every statement is an admitted indexed write (`stmtAccesses?`).
2. Every write `(b, cs)` has at least one coordinate that is unit-stride affine in `i`
   (`i`, `e + i`, `i + e`, or `i - e` with `e` not mentioning `i`), ruling out loop-invariant
   writes (`acc[0] += a[i]`) and non-injective writes (`a[i % 2] = b[i]`).
3. Any two writes to the same buffer `b` use the exact same index list `cs`.
4. Every read `(b, cs_r)` of any written buffer `b` uses the exact same index list as the writes
   to `b` (ruling out `a[i + 1] = a[i]` and `a[i] = 0; b[i] = a[i + 1]`). -/
def admitsVectorizedBody (binder : Name) (body : List Statement) : Bool :=
  match stmtsAccesses? body with
  | none => Bool.false
  | some (writes, reads) =>
    writes.all (fun (_, cs) => indicesInjectiveIn binder cs) &&
    writes.all (fun (b, cs) => writes.all fun (b', cs') => b != b' || cs == cs') &&
    reads.all (fun (b, cs_r) => writes.all fun (b_w, cs_w) => b != b_w || cs_r == cs_w)

mutual
/-- Desugar every `T.vectorized` loop in a statement into `T.serial` after checking
`admitsVectorizedBody` (refusing cross-iteration dependences with `crossIterDepRefusal`).
All other schedules (`T.serial`, `T.parallel`, `T.unroll`, etc.) and non-loop statements are left
untouched. -/
def desugarStmt : Statement → Except String Statement
  | .loop bs it args body => do
    let body' ← desugarStmts body
    if it == `T.vectorized then
      match bs with
      | [binder] =>
        if admitsVectorizedBody binder body' then
          return .loop [binder] `T.serial args body'
        else
          .error crossIterDepRefusal
      | _ => .error singleBinderRefusal
    else
      return .loop bs it args body'
  | .branch c yes no => do return .branch c (← desugarStmts yes) (← desugarStmts no)
  | .kernel grid bs body => do return .kernel grid bs (← desugarStmts body)
  | .role n body => do return .role n (← desugarStmts body)
  | .whileLoop c body => do return .whileLoop c (← desugarStmts body)
  | s => .ok s
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

def desugarStmts : List Statement → Except String (List Statement)
  | [] => .ok []
  | s :: ss => do return (← desugarStmt s) :: (← desugarStmts ss)
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

private def desugarProc (f : Procedure) : Except String Procedure := do
  return { f with body := ← desugarStmts f.body }

/-- Desugar every `T.vectorized` loop in a `Program` (refusing cross-iteration dependences). -/
def desugarProgram (p : Program) : Except String Program := do
  let defn ← match p.definition with
    | .direct f => .direct <$> desugarProc f
    | .factory f ms pf r => do
      let f' ← desugarProc f
      let ms' ← ms.mapM desugarProc
      let pf' ← desugarProc pf
      pure (.factory f' ms' pf' r)
  return { p with definition := defn }

/-! ## Theorems -/

theorem desugarStmt_vectorized_ok {binder : Name} {args : List Argument} {body body' : List Statement}
    (hb : desugarStmts body = .ok body')
    (ha : admitsVectorizedBody binder body' = Bool.true) :
    desugarStmt (.loop [binder] `T.vectorized args body) =
      .ok (.loop [binder] `T.serial args body') := by
  simp [desugarStmt, hb, ha, bind, Except.bind, pure, Except.pure]

theorem desugarStmt_vectorized_refused {binder : Name} {args : List Argument}
    {body body' : List Statement}
    (hb : desugarStmts body = .ok body')
    (ha : admitsVectorizedBody binder body' = Bool.false) :
    desugarStmt (.loop [binder] `T.vectorized args body) =
      .error crossIterDepRefusal := by
  simp [desugarStmt, hb, ha, bind, Except.bind]

mutual
/-- Any statement returned by `desugarStmt` contains no `T.vectorized` loop at any depth. -/
theorem desugarStmt_no_vectorized : ∀ (s s' : Statement),
    desugarStmt s = .ok s' → Macro.anyNested isVectorized s' = Bool.false
  | .assign .., s', h | .annotate .., s', h | .update .., s', h | .invoke .., s', h
  | .ret .., s', h | .assertStatic .., s', h | .breakLoop, s', h | .continueLoop, s', h => by
    simp [desugarStmt] at h; subst h; simp [Macro.anyNested, isVectorized]
  | .branch c yes no, s', h => by
    simp only [desugarStmt, bind, Except.bind, pure, Except.pure] at h
    cases hy : desugarStmts yes with
    | error => rw [hy] at h; cases h
    | ok y' =>
      rw [hy] at h
      cases hn : desugarStmts no with
      | error => rw [hn] at h; cases h
      | ok n' =>
        rw [hn] at h; cases h
        simp [Macro.anyNested, isVectorized,
          desugarStmts_no_vectorized yes y' hy, desugarStmts_no_vectorized no n' hn]
  | .kernel grid bs body, s', h => by
    simp only [desugarStmt, bind, Except.bind, pure, Except.pure] at h
    cases hb : desugarStmts body with
    | error => rw [hb] at h; cases h
    | ok b' =>
      rw [hb] at h; cases h
      simp [Macro.anyNested, isVectorized, desugarStmts_no_vectorized body b' hb]
  | .role n body, s', h => by
    simp only [desugarStmt, bind, Except.bind, pure, Except.pure] at h
    cases hb : desugarStmts body with
    | error => rw [hb] at h; cases h
    | ok b' =>
      rw [hb] at h; cases h
      simp [Macro.anyNested, isVectorized, desugarStmts_no_vectorized body b' hb]
  | .whileLoop c body, s', h => by
    simp only [desugarStmt, bind, Except.bind, pure, Except.pure] at h
    cases hb : desugarStmts body with
    | error => rw [hb] at h; cases h
    | ok b' =>
      rw [hb] at h; cases h
      simp [Macro.anyNested, isVectorized, desugarStmts_no_vectorized body b' hb]
  | .loop bs it args body, s', h => by
    simp only [desugarStmt, bind, Except.bind, pure, Except.pure] at h
    cases hb : desugarStmts body with
    | error => rw [hb] at h; cases h
    | ok b' =>
      rw [hb] at h
      have ih := desugarStmts_no_vectorized body b' hb
      cases hv : (it == `T.vectorized)
      · simp only [hv, Bool.false_eq_true, ↓reduceIte] at h
        cases h
        simp [Macro.anyNested, isVectorized, hv, ih]
      · simp only [hv, ↓reduceIte] at h
        cases bs with
        | nil => cases h
        | cons binder rest =>
          cases rest with
          | cons _ _ => cases h
          | nil =>
            dsimp only at h
            split at h
            · cases h; simp [Macro.anyNested, isVectorized, ih]
            · cases h
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

theorem desugarStmts_no_vectorized : ∀ (ss ss' : List Statement),
    desugarStmts ss = .ok ss' → Macro.anyNestedList isVectorized ss' = Bool.false
  | [], ss', h => by simp [desugarStmts] at h; subst h; rfl
  | s :: ss, ss', h => by
    simp only [desugarStmts, bind, Except.bind, pure, Except.pure] at h
    cases hs : desugarStmt s with
    | error => rw [hs] at h; cases h
    | ok s' =>
      rw [hs] at h
      cases hss : desugarStmts ss with
      | error => rw [hss] at h; cases h
      | ok rest' =>
        rw [hss] at h; cases h
        simp [Macro.anyNestedList, desugarStmt_no_vectorized s s' hs,
          desugarStmts_no_vectorized ss rest' hss]
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

theorem hasVectorized_desugarStmts {ss ss' : List Statement} (h : desugarStmts ss = .ok ss') :
    hasVectorized ss' = Bool.false :=
  desugarStmts_no_vectorized ss ss' h

mutual
/-- Statements without `T.vectorized` succeed and are unchanged by `desugarStmt`. -/
theorem desugarStmt_of_not_hasVectorized : ∀ (s : Statement),
    Macro.anyNested isVectorized s = Bool.false → desugarStmt s = .ok s
  | .assign .., _ | .annotate .., _ | .update .., _ | .invoke .., _
  | .ret .., _ | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => by
    simp [desugarStmt]
  | .branch c yes no, h => by
    simp only [Macro.anyNested, isVectorized, Bool.false_or, Bool.or_eq_false_iff] at h
    simp [desugarStmt, desugarStmts_of_not_hasVectorized yes h.1,
      desugarStmts_of_not_hasVectorized no h.2, bind, Except.bind, pure, Except.pure]
  | .kernel grid bs body, h => by
    simp only [Macro.anyNested, isVectorized, Bool.false_or] at h
    simp [desugarStmt, desugarStmts_of_not_hasVectorized body h,
      bind, Except.bind, pure, Except.pure]
  | .role n body, h => by
    simp only [Macro.anyNested, isVectorized, Bool.false_or] at h
    simp [desugarStmt, desugarStmts_of_not_hasVectorized body h,
      bind, Except.bind, pure, Except.pure]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, isVectorized, Bool.false_or] at h
    simp [desugarStmt, desugarStmts_of_not_hasVectorized body h,
      bind, Except.bind, pure, Except.pure]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, isVectorized, Bool.or_eq_false_iff] at h
    simp [desugarStmt, h.1, desugarStmts_of_not_hasVectorized body h.2,
      bind, Except.bind, pure, Except.pure]
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

theorem desugarStmts_of_not_hasVectorized : ∀ (ss : List Statement),
    Macro.anyNestedList isVectorized ss = Bool.false → desugarStmts ss = .ok ss
  | [], _ => by simp [desugarStmts]
  | s :: ss, h => by
    simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp [desugarStmts, desugarStmt_of_not_hasVectorized s h.1,
      desugarStmts_of_not_hasVectorized ss h.2, bind, Except.bind, pure, Except.pure]
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

end VectorizedDesugar
end VeriTile.TileLang.Scale
