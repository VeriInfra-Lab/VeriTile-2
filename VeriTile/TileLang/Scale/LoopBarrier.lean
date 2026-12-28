import VeriTile.TileLang.Scale.CursorNested

/-! UNSIGNED (#3031 F1, owner list 85): front-end loop-barrier reading for unconditional
`T.sync_threads` inside a loop body.

### Motivation
In the four DeepEP token loops (`k25Outer` `DD:332`/`DD:410`, `k26Outer` `DD:601`/`DD:652`,
`k28Loop` `DC:171`/`DC:216`, `k25Recv` `DD:451`/`DD:461`/`DD:509`), an unconditional
`T.sync_threads(...)` stands at the top level of the loop body. The local executor (`Exec.execStmt`)
lists neither `T.sync_threads()` nor `T.sync_threads(id, n)` in `tileSignature?`/`tileSignatureAt`
(so `TokenLoopReceiverRound.k26Refused_unlisted` stays intact and untouched). Consequently, the
local executor alone refuses every iteration of all four loops.

### Design (zero-move additive module)
1. **Unconditional-barrier check (`checkLoopBarriers`):** accepts `T.sync_threads()` and
   `T.sync_threads(id, n)` only when every enclosing branch, `for` header, and `while` header inside
   the loop body is CTA-uniform with respect to `u` (`Nested.uniformV` / `Nested.uniformAs`).
   Any `T.sync_threads` under a thread-dependent condition (`tx == 0`, `lane_id == 0`,
   `T.shuffle_elect(32)`, memory reads, `role`, etc.) is refused with `divergentBarrierRefusal`.
2. **Per-iteration round-boundary step (`execStmtWithBarrier`):** extends `Exec.execStmt` so an
   unconditional `T.sync_threads()` (either mode) or `T.sync_threads(id, n)` (`.tileScale` mode)
   advances an explicit barrier round counter `round ↦ round + 1` while leaving the thread's
   `Expr.Frame` (scalars and memory) unchanged on that single-thread step. Uninitialized scalar
   declarations `n = T.alloc_var("int32")` (K25 `DD:341`, K26 `DD:610`) bind `(n, .integer 0)`
   when `n ∉ f.fixed`. Every other statement delegates directly to `Exec.execStmt`, preserving
   `round`.
3. **Guarded execution (`GuardedStep`):** permits barrier steps only on loop bodies that pass
   `checkLoopBarriers u body`, so a body with a barrier under a thread-dependent condition has no
   run (`no_guardedStep_of_divergent`).

### Boundaries (zero signed-text change)
This module models only the single-thread round-boundary transition of an unconditional barrier
inside a loop body (sufficient for per-thread loop-progress and rewrite instantiation with `N ≥ 1`
rounds). Cross-thread S2 memory ordering stays gated on signed row D8 for `T.sync_threads()` and
on `#1557` for named `T.sync_threads(id, n)`. Touches no frozen definitions or statements. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.TileLang VeriTile.TileLang.Exec

namespace LoopBarrier

/-- Refusal message when `T.sync_threads` occurs under a thread-dependent condition. -/
def divergentBarrierRefusal : String :=
  "sync_threads under a thread-dependent condition"

/-- Recognises a syntactically valid `T.sync_threads()` (0-arg) or `T.sync_threads(id, n)` (2-arg)
call statement. -/
def isSyncThreads : Statement → Bool
  | .invoke `T.sync_threads [] => Bool.true
  | .invoke `T.sync_threads [_, _] => Bool.true
  | _ => Bool.false

/-- Recognises an uninitialized scalar `int32` declaration `n = T.alloc_var("int32")` (as at
K25 `DD:341` and K26 `DD:610` before `Scale.scopedBody` lowers scalar allocations to 1-cell
local arrays). -/
def isScalarAllocVar : Statement → Bool
  | .assign (.variable _) (.call `T.alloc_var [.pos (.string "int32")]) => Bool.true
  | .assign (.variable _) (.call `T.alloc_var [.pos (.ident `T.int32)]) => Bool.true
  | _ => Bool.false

private def dropNames (u ns : List Name) : List Name :=
  u.filter fun n => !ns.contains n

mutual
/-- Static check of a loop body statement in a context that is CTA-uniform iff `uni = true`,
with CTA-uniform name set `u`. Every `T.sync_threads` under `uni = false` is refused with
`divergentBarrierRefusal`. -/
def checkS (u : List Name) (uni : Bool) : Statement → Except String (List Name)
  | .invoke `T.sync_threads args =>
    if !uni then
      .error divergentBarrierRefusal
    else if args.length == 0 || args.length == 2 then
      .ok u
    else
      .error "T.sync_threads takes no operand or both barrier_id and arrive_count"
  | .assign (.variable n) v =>
    .ok (if uni && Nested.uniformV u v then n :: u else dropNames u [n])
  | .assign (.unpack ns) v =>
    .ok (if uni && Nested.uniformV u v then ns ++ u else dropNames u ns)
  | .update (.variable n) _ v =>
    .ok (if uni && Nested.uniformV u v then u else dropNames u [n])
  | .annotate n _ _ => .ok (dropNames u [n])
  | .branch c yes no => do
    let u' := uni && Nested.uniformV u c
    let a ← checkL u u' yes
    let b ← checkL u u' no
    return a.filter b.contains
  | .loop bs _ args body => do
    let w := bs ++ Params.writtenList body
    let uOuter := dropNames u w
    let uArgs := Nested.uniformAs uOuter args
    let _ ← checkL ((if uArgs then bs else []) ++ uOuter) (uni && uArgs) body
    return uOuter
  | .whileLoop c body => do
    let w := Params.writtenList body
    let uOuter := dropNames u w
    let _ ← checkL uOuter (uni && Nested.uniformV uOuter c) body
    return uOuter
  | .role _ body => do
    let w := Params.writtenList body
    let _ ← checkL (dropNames u w) Bool.false body
    return dropNames u w
  | _ => .ok u

def checkL (u : List Name) (uni : Bool) : List Statement → Except String (List Name)
  | [] => .ok u
  | s :: ss => do checkL (← checkS u uni s) uni ss
end

/-- Static gate for a loop body: every `T.sync_threads(...)` inside `body` must be unconditional
(with respect to CTA-uniform names `u`, defaulting to `[]` so only constant/top-level barriers are
accepted). Any barrier under a thread-dependent branch, loop, or role is refused RED. -/
def checkLoopBarriers (u : List Name) (body : List Statement) : Except String Unit := do
  let _ ← checkL u Bool.true body

/-- Count of unconditional top-level `T.sync_threads` round boundaries in a statement list. -/
def topLevelBarrierCount : List Statement → Nat
  | [] => 0
  | s :: ss => (if isSyncThreads s then 1 else 0) + topLevelBarrierCount ss

/-- Single-thread statement step extended with an unconditional `T.sync_threads` round boundary
(and uninitialized `n = T.alloc_var("int32")` scalar declarations for unlowered token-loop ASTs):
- `T.sync_threads()` (any mode) and `T.sync_threads(id, n)` (`.tileScale` mode) succeed with the
  same frame `f` and increment the round-boundary counter `round ↦ round + 1`.
- `n = T.alloc_var("int32")` (when `n ∉ f.fixed`) introduces scalar binding `(n, .integer 0)`
  leaving every other scalar, memory, and `round` unchanged.
- Every other statement delegates directly to `Exec.execStmt ctx f st`, preserving `round`. -/
noncomputable def execStmtWithBarrier (ctx : Exec.Context) (f : Expr.Frame) (round : Nat)
    (st : Statement) : Except String (Expr.Frame × Nat) :=
  match st with
  | .invoke `T.sync_threads [] => .ok (f, round + 1)
  | .invoke `T.sync_threads [_, _] =>
    if ctx.mode == .tileScale then .ok (f, round + 1)
    else .error "named sync_threads requires TileScale mode"
  | .assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])
  | .assign (.variable n) (.call `T.alloc_var [.pos (.ident `T.int32)]) =>
    if f.fixed.contains n then .error s!"cannot reallocate fixed name {n}"
    else .ok ({ f with names := (n, .integer 0) :: f.names }, round)
  | _ => do
    let f' ← Exec.execStmt ctx f st
    return (f', round)

theorem execStmtWithBarrier_sync_threads_0 (ctx : Exec.Context) (f : Expr.Frame) (round : Nat) :
    execStmtWithBarrier ctx f round (.invoke `T.sync_threads []) = .ok (f, round + 1) := rfl

theorem execStmtWithBarrier_sync_threads_2 (ctx : Exec.Context) (hmode : ctx.mode = .tileScale)
    (f : Expr.Frame) (round : Nat) (a b : Argument) :
    execStmtWithBarrier ctx f round (.invoke `T.sync_threads [a, b]) = .ok (f, round + 1) := by
  have hm : (ctx.mode == Mode.tileScale) = Bool.true := by rw [hmode]; rfl
  simp [execStmtWithBarrier, hm]

theorem execStmtWithBarrier_alloc_var_str (ctx : Exec.Context) (f : Expr.Frame) (round : Nat)
    (n : Name) (hfix : f.fixed.contains n = Bool.false) :
    execStmtWithBarrier ctx f round
      (.assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])) =
      .ok ({ f with names := (n, .integer 0) :: f.names }, round) := by
  simp only [execStmtWithBarrier, hfix, Bool.false_eq_true, ↓reduceIte]

theorem execStmtWithBarrier_of_non_sync (ctx : Exec.Context) (f f' : Expr.Frame) (round : Nat)
    (st : Statement) (hns : isSyncThreads st = Bool.false)
    (hna : isScalarAllocVar st = Bool.false)
    (h : Exec.execStmt ctx f st = .ok f') :
    execStmtWithBarrier ctx f round st = .ok (f', round) := by
  unfold execStmtWithBarrier
  split
  · simp [isSyncThreads] at hns
  · simp [isSyncThreads] at hns
  · simp [isScalarAllocVar] at hna
  · simp [isScalarAllocVar] at hna
  · simp [h, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- Soundness of the round-boundary step: if `execStmtWithBarrier` succeeds on `st`, then either
`st` is a `T.sync_threads` round boundary (frame unchanged, `round' = round + 1`), or `st` is an
uninitialized `n = T.alloc_var("int32")` scalar declaration (`round' = round`, frame updated only
at `n`), or `st` is an ordinary `Exec.execStmt` step (`round' = round`). -/
theorem execStmtWithBarrier_cases (ctx : Exec.Context) {f f' : Expr.Frame} {round round' : Nat}
    {st : Statement} (h : execStmtWithBarrier ctx f round st = .ok (f', round')) :
    (isSyncThreads st = Bool.true ∧ f' = f ∧ round' = round + 1) ∨
    (isScalarAllocVar st = Bool.true ∧
      ∃ n, (st = .assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")]) ∨
            st = .assign (.variable n) (.call `T.alloc_var [.pos (.ident `T.int32)])) ∧
           f' = { f with names := (n, .integer 0) :: f.names } ∧ round' = round) ∨
    (isSyncThreads st = Bool.false ∧ isScalarAllocVar st = Bool.false ∧
      Exec.execStmt ctx f st = .ok f' ∧ round' = round) := by
  unfold execStmtWithBarrier at h
  split at h
  · injection h with hp; injection hp with hf hr
    exact Or.inl ⟨rfl, hf.symm, hr.symm⟩
  · split at h
    · injection h with hp; injection hp with hf hr
      exact Or.inl ⟨rfl, hf.symm, hr.symm⟩
    · cases h
  · rename_i n
    split at h
    · cases h
    · injection h with hp; injection hp with hf hr
      exact Or.inr (Or.inl ⟨rfl, n, Or.inl rfl, hf.symm, hr.symm⟩)
  · rename_i n
    split at h
    · cases h
    · injection h with hp; injection hp with hf hr
      exact Or.inr (Or.inl ⟨rfl, n, Or.inr rfl, hf.symm, hr.symm⟩)
  · rename_i h1 h2 h3 h4
    have hns : isSyncThreads st = Bool.false := by
      unfold isSyncThreads
      split
      · exact absurd rfl h1
      · exact absurd rfl (h2 _ _)
      · rfl
    have hna : isScalarAllocVar st = Bool.false := by
      unfold isScalarAllocVar
      split
      · exact absurd rfl (h3 _)
      · exact absurd rfl (h4 _)
      · rfl
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    cases hs : Exec.execStmt ctx f st with
    | error e => rw [hs] at h; cases h
    | ok f₁ =>
      rw [hs] at h
      injection h with hp; injection hp with hf hr
      subst hf; subst hr
      exact Or.inr (Or.inr ⟨hns, hna, rfl, rfl⟩)

/-- Plain `T.sync_threads()` has no written scalar names (`Params.writtenNames = []`). -/
theorem sync_threads_0_writtenNames :
    Params.writtenNames (.invoke `T.sync_threads []) = [] := rfl

/-- Guarded leaf predicate for a loop body `body`: `checkLoopBarriers u body` must succeed, and
the statement steps through `execStmtWithBarrier`. Any body containing a barrier under a
thread-dependent condition admits no guarded step. -/
def GuardedStep (ctx : Exec.Context) (u : List Name) (body : List Statement)
    (st : Statement) (s s' : Expr.Frame × Nat) : Prop :=
  checkLoopBarriers u body = .ok () ∧
  execStmtWithBarrier ctx s.1 s.2 st = .ok s'

theorem no_guardedStep_of_divergent (ctx : Exec.Context) (u : List Name) (body : List Statement)
    (e : String) (herr : checkLoopBarriers u body = .error e)
    (st : Statement) (s s' : Expr.Frame × Nat) :
    ¬ GuardedStep ctx u body st s s' := by
  rintro ⟨hok, _⟩
  rw [herr] at hok
  cases hok

/-- A barrier under a non-uniform branch condition is refused by `checkS`. -/
theorem checkS_branch_nonuniform_sync_refused (u : List Name) (uni : Bool) (c : Value)
    (args : List Argument) (hnu : Nested.uniformV u c = Bool.false) :
    checkS u uni (.branch c [.invoke `T.sync_threads args] []) = .error divergentBarrierRefusal := by
  simp [checkS, checkL, hnu, Bind.bind, Except.bind]

/-- A barrier under a non-uniform branch inside a loop body fails `checkLoopBarriers` with
`divergentBarrierRefusal`. -/
theorem checkLoopBarriers_branch_nonuniform_sync_refused (u : List Name) (c : Value)
    (args : List Argument) (rest : List Statement) (hnu : Nested.uniformV u c = Bool.false) :
    checkLoopBarriers u (.branch c [.invoke `T.sync_threads args] [] :: rest) =
      .error divergentBarrierRefusal := by
  simp [checkLoopBarriers, checkL, checkS_branch_nonuniform_sync_refused u Bool.true c args hnu,
    Bind.bind, Except.bind]

end LoopBarrier
end VeriTile.TileLang.Scale
