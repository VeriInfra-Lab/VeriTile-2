import VeriTile.TileLang.Scale.ThreadReturn
import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.CursorMetaWorker

/-! UNSIGNED (#2596, DL-154). Launch-boundary composition of `F11` `T.thread_return()` elimination
(`ThreadReturn.elim`) with `Nested.rewrittenLaunchAt` (`LaunchRewrite.lean`) and
`Unroll.threadLaunchLib` / `Unroll.threadLaunch` (`CursorLoop.lean`).

`Nested.rewrittenLaunchAt` and `Unroll.threadLaunchLib` already run `ThreadReturn.elim` when a
thread starts (`Nested.threadLaunchAt` via `ThreadReturn.uniformCheck` and
`WarpShuffle.generatedStart`); here `rewrittenLaunchAtWithReturn` moves `elim` ahead of
`Nested.launchBody`'s hoists, `unrollThreadLaunchLibWithReturn` lifts `elim` to the launch
boundary, and `unrollThreadLaunchWithReturn` adds return handling to `Unroll.threadLaunch`
(whose underlying `Nested.threadLaunch` start does not run `elim`).

`ThreadReturn.elim` runs before front-end hoisting (`Nested.launchBody`) and loop unrolling
(`Unroll.threadLaunch` / `Unroll.threadLaunchLib`):
- Any `T.thread_return()` inside a loop, `while`, or role is refused fail-closed with
  `ThreadReturn.loopRefusal` before hoisting or lowering runs (DL-154).
- Statements after `T.thread_return()` are dropped from the eliminated body before
  hoisting/lowering (backed syntactically by `elim_early_return_drops_tail` and verified
  end-to-end on the concrete `tx = 0` launch instances in `TileScaleThreadReturnLaunch.lean`).
- A CTA-wide collective site after a thread-dependent early return remains refused by
  `Nested.uniformCheck` with `Nested.divergentRefusal` (DL-154).
- On return-free bodies (`ThreadReturn.hasReturn body = Bool.false`), each composed launch is
  equal to the underlying `Nested.rewrittenLaunchAt`, `Unroll.threadLaunchLib`,
  or `Unroll.threadLaunch` (propositionally via `elim_of_not_hasReturn`).
- Footprint soundness and `Unroll.program_frame` lift cleanly from `Nested.rewrittenLaunchAt`,
  `Unroll.threadLaunchLib`, and `CursorMetaWorker`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace ThreadReturn

/-! ## `hasReturn` and `elim` preservation lemmas -/

theorem hasReturn_append (xs ys : List Statement) :
    hasReturn (xs ++ ys) = (hasReturn xs || hasReturn ys) := by
  induction xs with
  | nil => simp [hasReturn, Macro.anyNestedList]
  | cons s ss ih =>
    simp only [List.cons_append, hasReturn, Macro.anyNestedList] at ih ⊢
    rw [ih, Bool.or_assoc]

/-- The output of `ThreadReturn.elim` is return-free whenever its continuation `k` is. -/
theorem elim_hasReturn_false :
    ∀ (ss k b : List Statement), hasReturn k = Bool.false → elim ss k = .ok b →
      hasReturn b = Bool.false
  | [], k, b, hk, h => by
    simp only [elim, Except.ok.injEq] at h
    subst h
    exact hk
  | .branch c yes no :: ss, k, b, hk, h => by
    rw [elim] at h
    split at h
    · cases hss : elim ss k with
      | error e => simp [hss, bind, Except.bind] at h
      | ok k' =>
        have hk' := elim_hasReturn_false ss k k' hk hss
        simp only [hss, bind, Except.bind] at h
        cases hy : elim yes k' with
        | error e => simp [hy] at h
        | ok yes' =>
          have hy' := elim_hasReturn_false yes k' yes' hk' hy
          simp only [hy] at h
          cases hn : elim no k' with
          | error e => simp [hn] at h
          | ok no' =>
            have hn' := elim_hasReturn_false no k' no' hk' hn
            simp only [hn, pure, Except.pure, Except.ok.injEq] at h
            subst h
            simp only [hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn,
              Bool.false_or, Bool.or_false] at hy' hn' ⊢
            simp [hy', hn']
    · rename_i hbr
      simp only [Bool.not_eq_true, Bool.or_eq_false_iff] at hbr
      cases hss : elim ss k with
      | error e => simp [hss, bind, Except.bind] at h
      | ok ss' =>
        have hss' := elim_hasReturn_false ss k ss' hk hss
        simp only [hss, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        simp only [hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn,
          Bool.false_or] at hbr hss' ⊢
        simp [hbr.1, hbr.2, hss']
  | .assign dst v :: ss, k, b, hk, h | .annotate n sh ty :: ss, k, b, hk, h
  | .update dst op v :: ss, k, b, hk, h | .invoke n args :: ss, k, b, hk, h
  | .ret v :: ss, k, b, hk, h | .loop bs it args body :: ss, k, b, hk, h
  | .kernel grid bs body :: ss, k, b, hk, h | .role n body :: ss, k, b, hk, h
  | .assertStatic c msg :: ss, k, b, hk, h | .whileLoop c body :: ss, k, b, hk, h
  | .breakLoop :: ss, k, b, hk, h | .continueLoop :: ss, k, b, hk, h => by
    simp only [elim] at h
    split at h
    · simp only [Except.ok.injEq] at h
      subst h
      rfl
    · split at h
      · cases h
      · rename_i _ hsingle
        cases hss : elim ss k with
        | error e => simp [hss, bind, Except.bind] at h
        | ok ss' =>
          have hss' := elim_hasReturn_false ss k ss' hk hss
          simp only [hss, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
          subst h
          simp only [hasReturn, Macro.anyNestedList, Bool.or_false,
            Bool.not_eq_true] at hsingle hss' ⊢
          simp [hsingle, hss']
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic

/-- Top-level `ThreadReturn.elim body []` produces a return-free body. -/
theorem elim_nil_hasReturn_false {body b : List Statement} (h : elim body [] = .ok b) :
    hasReturn b = Bool.false :=
  elim_hasReturn_false body [] b rfl h

/-- `ThreadReturn.elim` is idempotent on every admitted body. -/
theorem elim_idempotent {body b : List Statement} (h : elim body [] = .ok b) :
    elim b [] = .ok b := by
  simpa using elim_of_not_hasReturn b [] (elim_nil_hasReturn_false h)

/-- Statements after `T.thread_return()` are dropped before hoisting or lowering. -/
theorem elim_early_return_drops_tail :
    ∀ (pre : List Statement) (args : List Argument) (post k : List Statement),
      elim (pre ++ .invoke `T.thread_return args :: post) k = elim pre []
  | [], args, post, k => by simp [elim, isReturn]
  | .branch c yes no :: ss, args, post, k => by
    simp only [List.cons_append]
    rw [elim, elim]
    have ih := elim_early_return_drops_tail ss args post k
    split <;> simp [ih]
  | .assign dst v :: ss, args, post, k | .annotate n sh ty :: ss, args, post, k
  | .update dst op v :: ss, args, post, k | .invoke n iargs :: ss, args, post, k
  | .ret v :: ss, args, post, k | .loop bs it iargs body :: ss, args, post, k
  | .kernel grid bs body :: ss, args, post, k | .role n body :: ss, args, post, k
  | .assertStatic c msg :: ss, args, post, k | .whileLoop c body :: ss, args, post, k
  | .breakLoop :: ss, args, post, k | .continueLoop :: ss, args, post, k => by
    simp only [List.cons_append]
    conv => lhs; rw [elim.eq_def]
    conv => rhs; rw [elim.eq_def]
    dsimp only
    have ih := elim_early_return_drops_tail ss args post k
    split
    · rfl
    · split
      · rfl
      · simp [ih]
termination_by pre => sizeOf pre
decreasing_by all_goals decreasing_tactic

/-- A return-free prefix followed by `T.thread_return()` and any tail reduces to the prefix. -/
theorem elim_early_return_of_not_hasReturn {pre : List Statement} (h : hasReturn pre = Bool.false)
    (args : List Argument) (post k : List Statement) :
    elim (pre ++ .invoke `T.thread_return args :: post) k = .ok pre := by
  rw [elim_early_return_drops_tail, elim_of_not_hasReturn pre [] h, List.append_nil]

/-- An early return in the `then` arm moves the return-free tail solely into the `else` arm. -/
theorem elim_branch_early_return (c : Value) (args : List Argument) {tail : List Statement}
    (ht : hasReturn tail = Bool.false) :
    elim (.branch c [.invoke `T.thread_return args] [] :: tail) [] =
      .ok [.branch c [] tail] := by
  have hbr : (hasReturn [.invoke `T.thread_return args] || hasReturn []) = Bool.true := by
    simp [hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn]
  rw [elim_branch hbr, elim_of_not_hasReturn tail [] ht, List.append_nil]
  simp [elim_return, elim_nil, bind, Except.bind, pure, Except.pure]

/-- An early return in the `else` arm moves the return-free tail solely into the `then` arm. -/
theorem elim_branch_else_early_return (c : Value) (args : List Argument) {yes tail : List Statement}
    (hy : hasReturn yes = Bool.false) (ht : hasReturn tail = Bool.false) :
    elim (.branch c yes [.invoke `T.thread_return args] :: tail) [] =
      .ok [.branch c (yes ++ tail) []] := by
  have hbr : (hasReturn yes || hasReturn [.invoke `T.thread_return args]) = Bool.true := by
    simp [hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn]
  rw [elim_branch hbr, elim_of_not_hasReturn tail [] ht, List.append_nil]
  simp [elim_of_not_hasReturn yes tail hy, elim_return, bind, Except.bind, pure, Except.pure]

/-- `T.thread_return()` inside a loop body is refused with `loopRefusal` (DL-154). -/
theorem elim_loop_refused {bs : List Name} {it : Name} {args : List Argument}
    {body ss k : List Statement} (h : hasReturn body = Bool.true) :
    elim (.loop bs it args body :: ss) k = .error loopRefusal := by
  rw [elim.eq_def]
  simp [isReturn, hasReturn, Macro.anyNestedList, Macro.anyNested] at h ⊢
  simp [h]

/-- `T.thread_return()` inside a `while` loop body is refused with `loopRefusal` (DL-154). -/
theorem elim_while_refused {c : Value} {body ss k : List Statement}
    (h : hasReturn body = Bool.true) :
    elim (.whileLoop c body :: ss) k = .error loopRefusal := by
  rw [elim.eq_def]
  simp [isReturn, hasReturn, Macro.anyNestedList, Macro.anyNested] at h ⊢
  simp [h]

/-- `T.thread_return()` inside a role body is refused with `loopRefusal` (DL-154). -/
theorem elim_role_refused {n : Value} {body ss k : List Statement}
    (h : hasReturn body = Bool.true) :
    elim (.role n body :: ss) k = .error loopRefusal := by
  rw [elim.eq_def]
  simp [isReturn, hasReturn, Macro.anyNestedList, Macro.anyNested] at h ⊢
  simp [h]

/-- When `elim` succeeds, `ThreadReturn.uniformCheck` is `Nested.uniformCheck` on its output. -/
theorem uniformCheck_of_elim {body b : List Statement} (h : elim body [] = .ok b) :
    uniformCheck body = Nested.uniformCheck b := by
  simp [uniformCheck, h, bind, Except.bind]

/-- When `elim` fails, `ThreadReturn.uniformCheck` propagates the refusal error. -/
theorem uniformCheck_of_elim_error {body : List Statement} {e : String}
    (h : elim body [] = .error e) :
    uniformCheck body = .error e := by
  simp [uniformCheck, h, bind, Except.bind]

/-! ## Preservation of return-freedom across `Nested.hoists` -/

mutual
private theorem hasReturn_memCut_deepS (k : Nat) :
    ∀ s : Statement, Macro.anyNested isReturn s = Bool.false →
      hasReturn (MemCut.hoistStoresDeepS k s).2 = Bool.false
  | .branch c y n, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or, Bool.or_eq_false_iff] at h
    have hy := hasReturn_memCut_deepL k y h.1
    have hn := hasReturn_memCut_deepL (MemCut.hoistStoresDeepL k y).1 n h.2
    simp only [MemCut.hoistStoresDeepS, hasReturn, Macro.anyNestedList, Macro.anyNested,
      isReturn, Bool.false_or, Bool.or_false] at hy hn ⊢
    simp [hy, hn]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or] at h
    have hb := hasReturn_memCut_deepL k body h
    simp only [MemCut.hoistStoresDeepS, hasReturn, Macro.anyNestedList, Macro.anyNested,
      isReturn, Bool.false_or, Bool.or_false] at hb ⊢
    exact hb
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or] at h
    have hb := hasReturn_memCut_deepL k body h
    simp only [MemCut.hoistStoresDeepS, hasReturn, Macro.anyNestedList, Macro.anyNested,
      isReturn, Bool.false_or, Bool.or_false] at hb ⊢
    exact hb
  | .invoke n args, h => by
    simp only [MemCut.hoistStoresDeepS]
    by_cases hst : n = `T.st
    · subst hst
      simp only [↓reduceIte]
      split
      · split
        · simp [hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn]
        · simp [hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn]
      · simp [hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn]
    · simp [hst, hasReturn, Macro.anyNestedList, h]
  | .assign .., h | .annotate .., h | .update .., h | .ret .., h | .kernel .., h
  | .role .., h | .assertStatic .., h | .breakLoop, h | .continueLoop, h => by
    simp [MemCut.hoistStoresDeepS, hasReturn, Macro.anyNestedList, h]

private theorem hasReturn_memCut_deepL (k : Nat) :
    ∀ ss : List Statement, hasReturn ss = Bool.false →
      hasReturn (MemCut.hoistStoresDeepL k ss).2 = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [hasReturn, Macro.anyNestedList, Bool.or_eq_false_iff] at h
    have hs := hasReturn_memCut_deepS k s h.1
    have hss := hasReturn_memCut_deepL (MemCut.hoistStoresDeepS k s).1 ss h.2
    simp only [MemCut.hoistStoresDeepL, hasReturn_append, hs, hss, Bool.or_self]
end

private theorem hasReturn_waitCut :
    ∀ ss : List Statement, hasReturn ss = Bool.false →
      hasReturn (WaitCut.hoistThresholds ss) = Bool.false
  | [], _ => rfl
  | .invoke n args :: ss, h => by
    simp only [hasReturn, Macro.anyNestedList, Bool.or_eq_false_iff] at h
    have ih := hasReturn_waitCut ss h.2
    have hih : Macro.anyNestedList isReturn (WaitCut.hoistThresholds ss) = Bool.false := ih
    simp only [WaitCut.hoistThresholds]
    split
    · split
      · split
        · simp [hasReturn, Macro.anyNestedList, h.1, hih]
        · have hne : n ≠ `T.thread_return := by
            intro heq
            subst heq
            simp [Macro.anyNested, isReturn] at h
          have his : isReturn (.invoke n (WaitCut.setExpected (.ident WaitCut.thresholdName) args)) =
              Bool.false := by
            unfold isReturn
            split
            · rename_i heq; cases heq; exact absurd rfl hne
            · rfl
          simp only [hasReturn, Macro.anyNestedList, Macro.anyNested, his, hih, Bool.or_false]
          rfl
      · simp [hasReturn, Macro.anyNestedList, h.1, hih]
    · simp [hasReturn, Macro.anyNestedList, h.1, hih]
  | .assign .. :: ss, h | .annotate .. :: ss, h | .update .. :: ss, h | .ret .. :: ss, h
  | .branch .. :: ss, h | .loop .. :: ss, h | .kernel .. :: ss, h | .role .. :: ss, h
  | .assertStatic .. :: ss, h | .whileLoop .. :: ss, h | .breakLoop :: ss, h
  | .continueLoop :: ss, h => by
    simp only [hasReturn, Macro.anyNestedList, Bool.or_eq_false_iff] at h
    have hih : Macro.anyNestedList isReturn (WaitCut.hoistThresholds ss) = Bool.false :=
      hasReturn_waitCut ss h.2
    simp [WaitCut.hoistThresholds, hasReturn, Macro.anyNestedList, h.1, hih]

mutual
private theorem hasReturn_arm_stmt {f : List Statement → List Statement}
    (hf : ∀ l, hasReturn l = Bool.false → hasReturn (f l) = Bool.false) :
    ∀ s : Statement, Macro.anyNested isReturn s = Bool.false →
      Macro.anyNested isReturn (Arm.stmt f s) = Bool.false
  | .branch c y n, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or, Bool.or_eq_false_iff] at h
    have hy : Macro.anyNestedList isReturn (f (Arm.list f y)) = Bool.false :=
      hf _ (hasReturn_arm_list hf y h.1)
    have hn : Macro.anyNestedList isReturn (f (Arm.list f n)) = Bool.false :=
      hf _ (hasReturn_arm_list hf n h.2)
    simp [Arm.stmt, Macro.anyNested, isReturn, hy, hn]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or] at h
    have hb : Macro.anyNestedList isReturn (f (Arm.list f body)) = Bool.false :=
      hf _ (hasReturn_arm_list hf body h)
    simp [Arm.stmt, Macro.anyNested, isReturn, hb]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or] at h
    have hb : Macro.anyNestedList isReturn (f (Arm.list f body)) = Bool.false :=
      hf _ (hasReturn_arm_list hf body h)
    simp [Arm.stmt, Macro.anyNested, isReturn, hb]
  | .assign .., h | .annotate .., h | .update .., h | .invoke .., h | .ret .., h
  | .kernel .., h | .role .., h | .assertStatic .., h | .breakLoop, h | .continueLoop, h => by
    simpa [Arm.stmt] using h

private theorem hasReturn_arm_list {f : List Statement → List Statement}
    (hf : ∀ l, hasReturn l = Bool.false → hasReturn (f l) = Bool.false) :
    ∀ ss : List Statement, hasReturn ss = Bool.false →
      hasReturn (Arm.list f ss) = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [hasReturn, Macro.anyNestedList, Bool.or_eq_false_iff] at h
    have hs := hasReturn_arm_stmt hf s h.1
    have hss : Macro.anyNestedList isReturn (Arm.list f ss) = Bool.false :=
      hasReturn_arm_list hf ss h.2
    simp [Arm.list, hasReturn, Macro.anyNestedList, hs, hss]
end

private theorem hasReturn_arm_apply {f : List Statement → List Statement}
    (hf : ∀ l, hasReturn l = Bool.false → hasReturn (f l) = Bool.false)
    (ss : List Statement) (h : hasReturn ss = Bool.false) :
    hasReturn (Arm.apply f ss) = Bool.false :=
  hf _ (hasReturn_arm_list hf ss h)

private theorem hasReturn_putVec_map_assign (ns : List Name) :
    hasReturn (ns.map fun x => Statement.assign (.variable (PutVec.cellName x)) (.index x PutVec.zero)) =
      Bool.false := by
  induction ns with
  | nil => rfl
  | cons n ns ih =>
    simp only [List.map_cons, hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn,
      Bool.false_or] at ih ⊢
    exact ih

private theorem hasReturn_putVec_hoistPut (args : List Argument) :
    hasReturn (PutVec.hoistPut args) = Bool.false := by
  unfold PutVec.hoistPut
  rw [hasReturn_append, hasReturn_putVec_map_assign]
  simp [hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn]

mutual
private theorem hasReturn_putVecS :
    ∀ s : Statement, Macro.anyNested isReturn s = Bool.false →
      hasReturn (PutVec.hoistStmt s) = Bool.false
  | .invoke n args, h => by
    by_cases hp : n = `T.put_warp
    · subst hp
      exact hasReturn_putVec_hoistPut args
    · unfold PutVec.hoistStmt
      split <;> simp_all [hasReturn, Macro.anyNestedList]
  | .branch c y n, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or, Bool.or_eq_false_iff] at h
    have hy : Macro.anyNestedList isReturn (PutVec.hoistList y) = Bool.false :=
      hasReturn_putVecL y h.1
    have hn : Macro.anyNestedList isReturn (PutVec.hoistList n) = Bool.false :=
      hasReturn_putVecL n h.2
    simp [PutVec.hoistStmt, hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn, hy, hn]
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or] at h
    have hb : Macro.anyNestedList isReturn (PutVec.hoistList body) = Bool.false :=
      hasReturn_putVecL body h
    simp [PutVec.hoistStmt, hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn, hb]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, isReturn, Bool.false_or] at h
    have hb : Macro.anyNestedList isReturn (PutVec.hoistList body) = Bool.false :=
      hasReturn_putVecL body h
    simp [PutVec.hoistStmt, hasReturn, Macro.anyNestedList, Macro.anyNested, isReturn, hb]
  | .assign .., h | .annotate .., h | .update .., h | .ret .., h | .kernel .., h
  | .role .., h | .assertStatic .., h | .breakLoop, h | .continueLoop, h => by
    simp [PutVec.hoistStmt, hasReturn, Macro.anyNestedList, h]

private theorem hasReturn_putVecL :
    ∀ ss : List Statement, hasReturn ss = Bool.false →
      hasReturn (PutVec.hoistList ss) = Bool.false
  | [], _ => rfl
  | s :: ss, h => by
    simp only [hasReturn, Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [PutVec.hoistList, hasReturn_append, hasReturn_putVecS s h.1,
      hasReturn_putVecL ss h.2, Bool.or_self]
end

/-- `Nested.hoists` preserves return-freedom. -/
theorem hasReturn_hoists {ss : List Statement} (h : hasReturn ss = Bool.false) :
    hasReturn (Nested.hoists ss) = Bool.false :=
  hasReturn_putVecL _ (hasReturn_arm_apply hasReturn_waitCut _ (hasReturn_memCut_deepL 0 ss h))

/-- After `ThreadReturn.elim`, `Nested.hoists` produces a return-free body. -/
theorem elim_hoists_hasReturn_false {body b : List Statement} (h : elim body [] = .ok b) :
    hasReturn (Nested.hoists b) = Bool.false :=
  hasReturn_hoists (elim_nil_hasReturn_false h)

/-- After `ThreadReturn.elim` and `Nested.hoists`, `ThreadReturn.uniformCheck` reduces directly
to `Nested.uniformCheck`. -/
theorem elim_hoists_uniformCheck {body b : List Statement} (h : elim body [] = .ok b) :
    uniformCheck (Nested.hoists b) = Nested.uniformCheck (Nested.hoists b) :=
  uniformCheck_of_not_hasReturn (elim_hoists_hasReturn_false h)

/-! ## Composition into `Nested.rewrittenLaunchAt` -/

/-- Front-end launch body preparation with `T.thread_return()` elimination first (DL-154):
eliminates returns (refusing returns inside loops, `while`, or roles) before running
`Nested.launchBody` (Scoped rewrite and F1/F2b/F3b hoists). -/
def launchBodyWithReturn (outer : List Name) (body : List Statement) :
    Except String (Option (List Allocation) × List Statement) := do
  let body' ← elim body []
  Nested.launchBody outer body'

/-- Combined static check for `rewrittenLaunchAtWithReturn`: runs `launchBodyWithReturn`
(including `ThreadReturn.elim` and `Nested.launchBody`) followed by `ThreadReturn.uniformCheck`
on the rewritten code (DL-154, DL-120). -/
def uniformCheckWithReturn (outer : List Name) (body : List Statement) : Except String Unit := do
  let (_, code) ← launchBodyWithReturn outer body
  uniformCheck code

theorem launchBodyWithReturn_of_not_hasReturn {outer : List Name} {body : List Statement}
    (h : hasReturn body = Bool.false) :
    launchBodyWithReturn outer body = Nested.launchBody outer body := by
  simp [launchBodyWithReturn, elim_of_not_hasReturn body [] h, bind, Except.bind]

theorem launchBodyWithReturn_eq {outer : List Name} {body body' : List Statement}
    (h : elim body [] = .ok body') :
    launchBodyWithReturn outer body = Nested.launchBody outer body' := by
  simp [launchBodyWithReturn, h, bind, Except.bind]

theorem launchBodyWithReturn_refused {outer : List Name} {body : List Statement} {e : String}
    (h : elim body [] = .error e) :
    launchBodyWithReturn outer body = .error e := by
  simp [launchBodyWithReturn, h, bind, Except.bind]

theorem launchBodyWithReturn_ok {outer : List Name} {body : List Statement}
    {allocs : Option (List Allocation)} {code : List Statement}
    (h : launchBodyWithReturn outer body = .ok (allocs, code)) :
    ∃ body', elim body [] = .ok body' ∧ Nested.launchBody outer body' = .ok (allocs, code) := by
  unfold launchBodyWithReturn at h
  cases he : elim body [] with
  | error e => simp [he, bind, Except.bind] at h
  | ok body' => exact ⟨body', rfl, by simpa [he, bind, Except.bind] using h⟩

/-- `Nested.rewrittenLaunchAt` composed with `ThreadReturn.elim` at the front (DL-154).
Runs `ThreadReturn.elim body []` first — refusing fail-closed when `T.thread_return()` appears
inside a loop, `while`, or role — and delegates to `Nested.rewrittenLaunchAt` on the
return-eliminated body. -/
noncomputable def rewrittenLaunchAtWithReturn (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  match elim body [] with
  | .ok body' => Nested.rewrittenLaunchAt plan env σ threads outer body' signals floats
  | .error e =>
    { Nested.threadLaunchAt plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

/-- On a return-free body, `rewrittenLaunchAtWithReturn` equals `Nested.rewrittenLaunchAt`. -/
theorem rewrittenLaunchAtWithReturn_of_not_hasReturn {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : hasReturn body = Bool.false) :
    rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats =
      Nested.rewrittenLaunchAt plan env σ threads outer body signals floats := by
  simp [rewrittenLaunchAtWithReturn, elim_of_not_hasReturn body [] h]

/-- When `elim body [] = .ok body'`, `rewrittenLaunchAtWithReturn` equals `Nested.rewrittenLaunchAt`
on `body'`. -/
theorem rewrittenLaunchAtWithReturn_eq {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body body' : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : elim body [] = .ok body') :
    rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats =
      Nested.rewrittenLaunchAt plan env σ threads outer body' signals floats := by
  simp [rewrittenLaunchAtWithReturn, h]

/-- When the return-eliminated body satisfies `Nested.preserved`, `rewrittenLaunchAtWithReturn`
equals `Nested.threadLaunchAt` on it. -/
theorem rewrittenLaunchAtWithReturn_of_preserved {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body body' : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (he : elim body [] = .ok body') (hp : Nested.preserved body' = Bool.true) :
    rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats =
      Nested.threadLaunchAt plan env σ threads body' signals floats := by
  rw [rewrittenLaunchAtWithReturn_eq he, Nested.rewrittenLaunchAt_of_preserved hp]

/-- Each participating thread runs `Unroll.program` with the rewritten allocations and per-thread
library. -/
theorem rewrittenLaunchAtWithReturn_program {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBodyWithReturn outer body = .ok (allocs, code))
    (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent =
      Unroll.program (Nested.entry allocs a).worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  obtain ⟨body', he, hlb⟩ := launchBodyWithReturn_ok hb
  rw [rewrittenLaunchAtWithReturn_eq he]
  exact Nested.rewrittenLaunchAt_program hlb h

/-- When `launchBodyWithReturn` and `ThreadReturn.uniformCheck` succeed, each participating thread
starts at `Nested.generatedStart` on the rewritten code. -/
theorem rewrittenLaunchAtWithReturn_start_pre {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBodyWithReturn outer body = .ok (allocs, code))
    (h : threads a.threadAgent = some a) (hu : uniformCheck code = .ok ()) :
    (rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).start a.threadAgent =
      some (Nested.generatedStart (Nested.entry allocs a) σ code signals floats) := by
  obtain ⟨body', he, hlb⟩ := launchBodyWithReturn_ok hb
  rw [rewrittenLaunchAtWithReturn_eq he]
  exact Nested.rewrittenLaunchAt_start_pre hlb h hu

/-- When `launchBodyWithReturn` succeeds and the rewritten code passes `Nested.uniformCheck` and
is unaffected by `preLowerBody`, `ThreadReturn`, `WarpShuffle`, and `ShuffleElect`, each
participating thread starts at `initialCursor` on `code`. -/
theorem rewrittenLaunchAtWithReturn_start {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBodyWithReturn outer body = .ok (allocs, code))
    (h : threads a.threadAgent = some a)
    (hu : Nested.uniformCheck code = .ok ()) (hr : hasReturn code = Bool.false)
    (hw : (WarpShuffle.rewrite code).2 = 0) (he : ShuffleElect.hasElectL code = Bool.false)
    (hpre : Nested.preLowerBody (Nested.entry allocs a) code = .ok code) :
    (rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).start a.threadAgent =
      some ((Nested.entry allocs a).initialCursor σ code signals floats) := by
  obtain ⟨body', helim, hlb⟩ := launchBodyWithReturn_ok hb
  rw [rewrittenLaunchAtWithReturn_eq helim]
  exact Nested.rewrittenLaunchAt_start hlb h hu hr hw he hpre

/-- Fail-closed refusal when `ThreadReturn.elim` refuses the body (e.g. `loopRefusal`, DL-154):
every participant starts at `.error e`. -/
theorem rewrittenLaunchAtWithReturn_refused {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {e : String}
    (h : elim body [] = .error e) (actor : Agent) :
    (rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  simp [rewrittenLaunchAtWithReturn, h]

/-- Fail-closed refusal when `launchBodyWithReturn` fails (either in `elim` or in
`Nested.launchBody`): every participant starts at `.error e`. -/
theorem rewrittenLaunchAtWithReturn_refused_launchBody {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String}
    (h : launchBodyWithReturn outer body = .error e) (actor : Agent) :
    (rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  unfold launchBodyWithReturn at h
  cases he : elim body [] with
  | error e' =>
    simp [he, bind, Except.bind] at h
    subst h
    exact rewrittenLaunchAtWithReturn_refused he actor
  | ok body' =>
    simp only [he, bind, Except.bind] at h
    rw [rewrittenLaunchAtWithReturn_eq he]
    exact Nested.rewrittenLaunchAt_refused h actor

private theorem withAllocs_map_const {α : Type} (allocs : Option (List Allocation))
    (threads : Agent → Option ScaleArgs) (actor : Agent) (v : α) :
    (Nested.withAllocs allocs threads actor).map (fun _ => v) =
      (threads actor).map (fun _ => v) := by
  cases allocs with
  | none => rfl
  | some l =>
    simp only [Nested.withAllocs]
    cases threads actor <;> rfl

/-- Fail-closed refusal when `uniformCheckWithReturn` fails (in `elim`, in `Nested.launchBody`,
or in `ThreadReturn.uniformCheck` on the rewritten code, including `Nested.divergentRefusal`):
every participant starts at `.error e`. -/
theorem rewrittenLaunchAtWithReturn_refused_uniform {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {outer : List Name} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String}
    (h : uniformCheckWithReturn outer body = .error e) (actor : Agent) :
    (rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  unfold uniformCheckWithReturn at h
  cases hlb : launchBodyWithReturn outer body with
  | error e' =>
    simp [hlb, bind, Except.bind] at h
    subst h
    exact rewrittenLaunchAtWithReturn_refused_launchBody hlb actor
  | ok ac =>
    obtain ⟨allocs, code⟩ := ac
    simp only [hlb, bind, Except.bind] at h
    obtain ⟨body', he, hlb'⟩ := launchBodyWithReturn_ok hlb
    rw [rewrittenLaunchAtWithReturn_eq he]
    simp only [Nested.rewrittenLaunchAt, hlb']
    rw [Nested.threadLaunchAt_refused h actor, withAllocs_map_const]

/-- Footprint soundness of `rewrittenLaunchAtWithReturn` for every actor at scoped cursors. -/
theorem rewrittenLaunchAtWithReturn_footprints {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
      actor).segment pc).FootprintSound := by
  unfold rewrittenLaunchAtWithReturn
  cases he : elim body [] with
  | error e =>
    exact Nested.threadLaunchAt_footprints (plan := plan) (env := env) (σ := σ)
      (threads := threads) (body := []) (signals := signals) (floats := floats) actor pc hs
  | ok body' =>
    cases hlb : Nested.launchBody outer body' with
    | error e =>
      simp only [Nested.rewrittenLaunchAt, hlb]
      exact Nested.threadLaunchAt_footprints (plan := plan) (env := env) (σ := σ)
        (threads := threads) (body := []) (signals := signals) (floats := floats) actor pc hs
    | ok ac =>
      obtain ⟨allocs, code⟩ := ac
      exact Nested.rewrittenLaunchAt_footprints (plan := plan) (env := env) (σ := σ)
        (threads := threads) (outer := outer) (body := body') (signals := signals)
        (floats := floats) hlb actor pc hs

/-- Footprint soundness of `rewrittenLaunchAtWithReturn` for a participating thread `a`. -/
theorem rewrittenLaunchAtWithReturn_sound_lib {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
      a.threadAgent).segment pc).FootprintSound :=
  rewrittenLaunchAtWithReturn_footprints a.threadAgent pc fun a' p ha' hp => by
    rw [h] at ha'
    cases ha'
    exact hs p hp

private theorem entry_worker_fields (allocs : Option (List Allocation)) (a : ScaleArgs) :
    (Nested.entry allocs a).worker.agent = a.threadAgent ∧
    (Nested.entry allocs a).worker.mode = a.worker.mode ∧
    (Nested.entry allocs a).worker.support = a.worker.support ∧
    (Nested.entry allocs a).worker.rounding = a.worker.rounding := by
  cases allocs with
  | none => exact ⟨rfl, rfl, rfl, rfl⟩
  | some l =>
    refine ⟨?_, rfl, rfl, rfl⟩
    rw [ScaleArgs.worker_agent, Nested.entry_agent]

/-- **Frame (`rewrittenLaunchAtWithReturn`).** Stepping a participating thread's program preserves
every cell outside `segment.writes`, keeps footprints determined by `segment.reads` and
`SameLocal a.threadAgent`, and preserves `next` across agreeing states. -/
theorem rewrittenLaunchAtWithReturn_program_frame {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBodyWithReturn outer body = .ok (allocs, code))
    (h : threads a.threadAgent = some a) {p : Cursor}
    (hs : Expr.Scoped a.threadAgent p.names) {s τ s' : DistState}
    (hrun : (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).segment (.ok p)).run s = some s')
    (hag : DistState.AgreesOn
        ((((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
          a.threadAgent).segment (.ok p)).reads s) s τ)
    (hl : DistState.SameLocal a.threadAgent s τ) :
    (∀ q, q ∉ (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).segment (.ok p)).writes s → s'.cell q = s.cell q) ∧
    (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).segment (.ok p)).reads τ =
      (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).segment (.ok p)).reads s ∧
    (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).segment (.ok p)).writes τ =
      (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).segment (.ok p)).writes s ∧
    (∃ τ', (((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
          a.threadAgent).segment (.ok p)).writes s) s' τ' ∧
      DistState.SameLocal a.threadAgent s' τ') ∧
    ((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).next (.ok p) τ =
      ((rewrittenLaunchAtWithReturn plan env σ threads outer body signals floats).program
        a.threadAgent).next (.ok p) s := by
  have hprog := rewrittenLaunchAtWithReturn_program (plan := plan) (env := env) (σ := σ)
    (threads := threads) (outer := outer) (body := body) (signals := signals)
    (floats := floats) hb h
  obtain ⟨hagEq, hmode, hsupp, hround⟩ := entry_worker_fields allocs a
  have hk : ContractsSoundAt (Nested.entry allocs a).worker
      (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
    rw [← hmode, ← hsupp, ← hround]
    exact contractsSoundAt_threadLibraryAt (Nested.entry allocs a).worker plan
  have ha : AllocsScoped (Nested.entry allocs a).worker := thread_allocsScoped _ _ _
  rw [hprog] at hrun hag ⊢
  rw [← hagEq] at hs hl ⊢
  exact Unroll.program_frame hk ha hs hrun hag hl

/-! ## Composition into `Unroll.threadLaunchLib` and `Unroll.threadLaunch` -/

/-- `Unroll.threadLaunchLib` composed with `ThreadReturn.elim` at the front (DL-154).
Eliminates `T.thread_return()` before delegating to `Unroll.threadLaunchLib`, refusing every
participant fail-closed when `elim` fails. -/
noncomputable def unrollThreadLaunchLibWithReturn (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  match elim body [] with
  | .ok body' => Unroll.threadLaunchLib env σ threads body' signals floats lib
  | .error e =>
    { Unroll.threadLaunchLib env σ threads [] signals floats lib with
      start := fun actor => (threads actor).map fun _ => .error e }

/-- On a return-free body, `unrollThreadLaunchLibWithReturn` equals
`Unroll.threadLaunchLib`. -/
theorem unrollThreadLaunchLibWithReturn_of_not_hasReturn {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library}
    (h : hasReturn body = Bool.false) :
    unrollThreadLaunchLibWithReturn env σ threads body signals floats lib =
      Unroll.threadLaunchLib env σ threads body signals floats lib := by
  simp [unrollThreadLaunchLibWithReturn, elim_of_not_hasReturn body [] h]

/-- When `elim body [] = .ok body'`, `unrollThreadLaunchLibWithReturn` equals
`Unroll.threadLaunchLib` on `body'`. -/
theorem unrollThreadLaunchLibWithReturn_eq {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body body' : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library}
    (h : elim body [] = .ok body') :
    unrollThreadLaunchLibWithReturn env σ threads body signals floats lib =
      Unroll.threadLaunchLib env σ threads body' signals floats lib := by
  simp [unrollThreadLaunchLibWithReturn, h]

/-- Each participating thread runs `Unroll.program a.worker a.signalRegion (lib a)`. -/
theorem unrollThreadLaunchLibWithReturn_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program a.threadAgent =
      Unroll.program a.worker a.signalRegion (lib a) := by
  unfold unrollThreadLaunchLibWithReturn
  cases elim body [] with
  | ok body' => exact Unroll.threadLaunchLib_program h
  | error e =>
    exact Unroll.threadLaunchLib_program (env := env) (σ := σ) (threads := threads) (body := [])
      (signals := signals) (floats := floats) (lib := lib) h

/-- When `elim` succeeds and the eliminated body passes `Nested.uniformCheck`, each participating
thread starts at `WarpShuffle.generatedStart` on the eliminated body. -/
theorem unrollThreadLaunchLibWithReturn_start_warp {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body body' : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (he : elim body [] = .ok body') (h : threads a.threadAgent = some a)
    (hu : Nested.uniformCheck body' = .ok ()) :
    (unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).start a.threadAgent =
      some (WarpShuffle.generatedStart a σ body' signals floats) := by
  rw [unrollThreadLaunchLibWithReturn_eq he]
  exact Unroll.threadLaunchLib_start_warp h
    (by rw [uniformCheck_of_not_hasReturn (elim_nil_hasReturn_false he)]; exact hu)

/-- When `elim` succeeds, the eliminated body passes `Nested.uniformCheck`, and it has no warp
exchange site, each participating thread starts at `a.initialCursor σ body' signals floats`. -/
theorem unrollThreadLaunchLibWithReturn_start {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body body' : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (he : elim body [] = .ok body') (h : threads a.threadAgent = some a)
    (hu : Nested.uniformCheck body' = .ok ()) (hw : (WarpShuffle.rewrite body').2 = 0) :
    (unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).start a.threadAgent =
      some (a.initialCursor σ body' signals floats) := by
  rw [unrollThreadLaunchLibWithReturn_start_warp he h hu,
    WarpShuffle.generatedStart_none (elim_nil_hasReturn_false he) hw]

/-- Fail-closed refusal when `elim` fails: every participant starts at `.error e`. -/
theorem unrollThreadLaunchLibWithReturn_refused {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {e : String}
    (h : elim body [] = .error e) (actor : Agent) :
    (unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).start actor =
      (threads actor).map fun _ => .error e := by
  simp [unrollThreadLaunchLibWithReturn, h]

/-- Fail-closed refusal when `ThreadReturn.uniformCheck` fails (either in `elim` or in
`Nested.uniformCheck` after `elim`): every participant starts at `.error e`. -/
theorem unrollThreadLaunchLibWithReturn_refused_uniform {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {e : String}
    (h : uniformCheck body = .error e) (actor : Agent) :
    (unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).start actor =
      (threads actor).map fun _ => .error e := by
  unfold uniformCheck at h
  cases he : elim body [] with
  | error e' =>
    simp [he, bind, Except.bind] at h
    subst h
    exact unrollThreadLaunchLibWithReturn_refused he actor
  | ok body' =>
    simp only [he, bind, Except.bind] at h
    rw [unrollThreadLaunchLibWithReturn_eq he]
    exact Unroll.threadLaunchLib_refused
      (by rw [uniformCheck_of_not_hasReturn (elim_nil_hasReturn_false he)]; exact h) actor

/-- Footprint soundness of `unrollThreadLaunchLibWithReturn` for every actor at scoped cursors. -/
theorem unrollThreadLaunchLibWithReturn_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
      actor).segment pc).FootprintSound := by
  unfold unrollThreadLaunchLibWithReturn
  cases elim body [] with
  | ok body' => exact Unroll.threadLaunchLib_footprints actor pc hk hs
  | error e =>
    exact Unroll.threadLaunchLib_footprints (env := env) (σ := σ) (threads := threads) (body := [])
      (signals := signals) (floats := floats) (lib := lib) actor pc hk hs

/-- Footprint soundness of `unrollThreadLaunchLibWithReturn` for a participating thread `a`. -/
theorem unrollThreadLaunchLibWithReturn_sound_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    {pc : Except String Cursor}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a))
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
      a.threadAgent).segment pc).FootprintSound := by
  rw [unrollThreadLaunchLibWithReturn_program h]
  exact Unroll.program_sound_lib hk (thread_allocsScoped _ _ _) a.signalRegion pc hs

/-- **Frame (`unrollThreadLaunchLibWithReturn`).** Stepping a participating thread's program
preserves every cell outside `segment.writes`, keeps footprints determined by `segment.reads`
and `SameLocal a.threadAgent`, and preserves `next` across agreeing states. -/
theorem unrollThreadLaunchLibWithReturn_program_frame {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hk : ContractsSoundAt a.worker (lib a)) {p : Cursor}
    (hs : Expr.Scoped a.threadAgent p.names) {s τ s' : DistState}
    (hrun : (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).run s = some s')
    (hag : DistState.AgreesOn
        ((((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
          a.threadAgent).segment (.ok p)).reads s) s τ)
    (hl : DistState.SameLocal a.threadAgent s τ) :
    (∀ q, q ∉ (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).writes s → s'.cell q = s.cell q) ∧
    (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).reads τ =
      (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).reads s ∧
    (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).writes τ =
      (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).writes s ∧
    (∃ τ', (((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
          a.threadAgent).segment (.ok p)).writes s) s' τ' ∧
      DistState.SameLocal a.threadAgent s' τ') ∧
    ((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).next (.ok p) τ =
      ((unrollThreadLaunchLibWithReturn env σ threads body signals floats lib).program
        a.threadAgent).next (.ok p) s := by
  rw [unrollThreadLaunchLibWithReturn_program h] at hrun hag ⊢
  exact Unroll.program_frame hk (thread_allocsScoped _ _ _) hs hrun hag hl

/-- `Unroll.threadLaunch` composed with `ThreadReturn.elim` at the front (DL-154). -/
noncomputable def unrollThreadLaunchWithReturn (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  match elim body [] with
  | .ok body' => Unroll.threadLaunch env σ threads body' signals floats
  | .error e =>
    { Unroll.threadLaunch env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

/-- On a return-free body, `unrollThreadLaunchWithReturn` equals `Unroll.threadLaunch`. -/
theorem unrollThreadLaunchWithReturn_of_not_hasReturn {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (h : hasReturn body = Bool.false) :
    unrollThreadLaunchWithReturn env σ threads body signals floats =
      Unroll.threadLaunch env σ threads body signals floats := by
  simp [unrollThreadLaunchWithReturn, elim_of_not_hasReturn body [] h]

/-- When `elim body [] = .ok body'`, `unrollThreadLaunchWithReturn` equals `Unroll.threadLaunch`
on `body'`. -/
theorem unrollThreadLaunchWithReturn_eq {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body body' : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (h : elim body [] = .ok body') :
    unrollThreadLaunchWithReturn env σ threads body signals floats =
      Unroll.threadLaunch env σ threads body' signals floats := by
  simp [unrollThreadLaunchWithReturn, h]

/-- Each participating thread runs `Unroll.program a.worker a.signalRegion`. -/
theorem unrollThreadLaunchWithReturn_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    (unrollThreadLaunchWithReturn env σ threads body signals floats).program a.threadAgent =
      Unroll.program a.worker a.signalRegion := by
  unfold unrollThreadLaunchWithReturn
  cases elim body [] with
  | ok body' => simp [Unroll.threadLaunch, h]
  | error e => simp [Unroll.threadLaunch, h]

/-- Fail-closed refusal when `elim` fails: every participant starts at `.error e`. -/
theorem unrollThreadLaunchWithReturn_refused {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String} (h : elim body [] = .error e) (actor : Agent) :
    (unrollThreadLaunchWithReturn env σ threads body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  simp [unrollThreadLaunchWithReturn, h]

/-- Fail-closed refusal when `ThreadReturn.uniformCheck` fails: every participant starts at
`.error e`. -/
theorem unrollThreadLaunchWithReturn_refused_uniform {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {e : String} (h : uniformCheck body = .error e)
    (actor : Agent) :
    (unrollThreadLaunchWithReturn env σ threads body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  unfold uniformCheck at h
  cases he : elim body [] with
  | error e' =>
    simp [he, bind, Except.bind] at h
    subst h
    exact unrollThreadLaunchWithReturn_refused he actor
  | ok body' =>
    simp only [he, bind, Except.bind] at h
    rw [unrollThreadLaunchWithReturn_eq he]
    exact Unroll.threadLaunch_refused h actor

/-- Footprint soundness of `unrollThreadLaunchWithReturn` for a participating thread `a`. -/
theorem unrollThreadLaunchWithReturn_sound {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {pc : Except String Cursor}
    (h : threads a.threadAgent = some a)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((unrollThreadLaunchWithReturn env σ threads body signals floats).program
      a.threadAgent).segment pc).FootprintSound := by
  rw [unrollThreadLaunchWithReturn_program h]
  exact Unroll.program_sound (thread_allocsScoped _ _ _) a.signalRegion pc hs

/-- **Frame (`unrollThreadLaunchWithReturn`).** Stepping a participating thread's program
preserves every cell outside `segment.writes`, keeps footprints determined by `segment.reads`
and `SameLocal a.threadAgent`, and preserves `next` across agreeing states. -/
theorem unrollThreadLaunchWithReturn_program_frame {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} (h : threads a.threadAgent = some a)
    {p : Cursor} (hs : Expr.Scoped a.threadAgent p.names) {s τ s' : DistState}
    (hrun : (((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).run s = some s')
    (hag : DistState.AgreesOn
        ((((unrollThreadLaunchWithReturn env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).reads s) s τ)
    (hl : DistState.SameLocal a.threadAgent s τ) :
    (∀ q, q ∉ (((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).writes s → s'.cell q = s.cell q) ∧
    (((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).reads τ =
      (((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).reads s ∧
    (((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).writes τ =
      (((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).writes s ∧
    (∃ τ', (((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).segment (.ok p)).run τ = some τ' ∧
      DistState.AgreesOn
        ((((unrollThreadLaunchWithReturn env σ threads body signals floats).program
          a.threadAgent).segment (.ok p)).writes s) s' τ' ∧
      DistState.SameLocal a.threadAgent s' τ') ∧
    ((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).next (.ok p) τ =
      ((unrollThreadLaunchWithReturn env σ threads body signals floats).program
        a.threadAgent).next (.ok p) s := by
  rw [unrollThreadLaunchWithReturn_program h] at hrun hag ⊢
  exact Unroll.program_frame (contractsSoundAt_libraryAt a.worker)
    (thread_allocsScoped _ _ _) hs hrun hag hl

end ThreadReturn
end VeriTile.TileLang.Scale
