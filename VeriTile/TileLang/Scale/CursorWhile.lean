import VeriTile.TileLang.Scale.LaunchRewrite
import VeriTile.TileLang.Scale.WalkFootprint

/-! UNSIGNED (#2804 P5, token & poll `while` loops). Zero-move additive `while`-loop walker and
`CursorWhile.rewrittenLaunchAt`.

Walks `while` loops hiding communication sites without touching `Scale/Cursor.lean`,
`Scale/CursorLoop.lean`, `Scale/NestedLaunchAt.lean`, `Scale/LaunchRewrite.lean`,
`Exec/Stmt.lean`, or `Exec/Footprint.lean` (0 frozen moves on `fork/main` and on `#2887`'s
table).

### Design
Unlike `T.serial` (`CursorLoop.lean`), a `while` loop mutates enclosing frame variables in place
with no per-iteration lexical scope drop. Stopping at a site inside a `while` body therefore leaves
the updated `Expr.Frame` directly and places `rest_of_body ++ [.whileLoop c body] ++ after` into
`Cursor.todo`: no `unit` wrapper, `scopeStop`, `replay?`, or `exitAt` is required for the `while`
loop itself.

- **`break` elimination (`elimBreakL`, B1):** a `break` after a communication site (as in
  `K25.16 DD:452–458` and `K26.15 DD:694–700`, where `T.ld` precedes `if head != tail: ...; break`)
  runs at top level after resuming from the site, where `breakK = none`. `elimBreakL` eliminates
  every `while`-scoped `break` before walking by binding a fresh lexical boolean flag
  `#while_brk_d = false` (stored in `Cursor.names`, so it survives communication stops), rewriting
  the header condition `c` to `c && !#while_brk_d`, replacing each own-scope `break` by
  `#while_brk_d = true`, and guarding statements following a `break`-bearing statement under
  `if !#while_brk_d:`. Note: because the rewritten header is `c && !#while_brk_d`, `c` is evaluated
  once more on the exit round after a `break` (benign for the three quoted poll loops, whose header
  condition reads no memory).
- **Shared `fuel` across `while` nesting (A26 poll & token `while` loops):** `walkWhile (fuel' + 1)`
  walks its body with `walkWhile fuel'`, so `fuel` is shared across `while` nesting: a walk step
  needs `fuel` at least the `while`-nesting depth of the reached site plus the run of consecutive
  site-free rounds.
  - **A26 poll `while` loops** (`K25.16 DD:452`, `K26.15 DD:694`, `K28.13 DC:242`): every taken,
    non-exiting round hits a communication site (`T.ld`). A standalone poll loop takes `fuel ≥ 1`,
    while the nested K25/K26 poll loops (`DD:451 ⊃ DD:452`, `DD:693 ⊃ DD:694`) need `fuel ≥ 2` on
    entry (at `fuel = 1`, entering the outer `while` leaves `fuel = 0` for the inner poll loop,
    returning `fuelRefusal`). No theorem here uses A26 (`DL-174`), so poll termination is not
    claimed in this module.
  - **Token `while` loops** (`K25.5 DD:332`, `K25.7 DD:343`, `K25.15 DD:451`, `K26.4 DD:601`,
    `K26.6 DD:612`, `K26.14 DD:693`, `K28.3 DC:171`): an explicit local-skip budget `fuel : Nat`
    peels consecutive site-free iterations (such as `K25 DD:343` / `K26 DD:612` skipping a token
    with `not is_token_in_rank[...]` via `continue`) before hitting the next communication site or
    exiting. Because `DD:343`/`DD:612` are nested in `DD:332`/`DD:601`, their `fuel` bound is the
    longest consecutive skip run plus `1`.
- **Fail-closed `fuelRefusal` and kernel `fuel` choice:** `fuelRefusal` is a fail-closed refusal,
  not a model of a spinning thread. No default `fuel` is chosen for any kernel yet.
- **Structural recursion on `fuel` and `Statement`/`List Statement`**: kernel-reducible (`rfl'`),
  and preserves `Walk.Sound` and `WalkHome` unconditionally for every `fuel : Nat`.

### Launch status & named limits (B2)
- `CursorWhile.rewrittenLaunchAt fuel` composes `Nested.launchBody`, `ThreadReturn.uniformCheck`,
  `WarpShuffle.generatedStart`, `elimBreakL 0`, and `CursorWhile.program ... fuel` with proved
  footprint soundness (`rewrittenLaunchAt_footprints`).
- `Nested.threadLaunchAt` and `Nested.rewrittenLaunchAt` (which the benches currently use) still
  walk with `Unroll` because they take no `fuel` parameter: on those launches, the 10 scalar
  `while` rows (`K25.5/7/15/16`, `K26.4/6/14/15`, `K28.3/13`) are **walker +
  `CursorWhile.rewrittenLaunchAt fuel` available; cleared on `Nested.rewrittenLaunchAt` once a
  `fuel` policy is chosen and wired**.
- `K28.21/22` (`DC:285`: `while T.warp_any(...)`) is **not** claimed here: its warp-collective
  condition needs `WarpShuffle` hoisting out of the `while` header/latch, and its nesting inside
  the `DC:276` `T.serial` loop needs composition with P5 option 1A's nested stop stack. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace CursorWhile

/-- Refusal when `fuel` consecutive `while` iterations complete without exiting or reaching a
communication site. This is a fail-closed refusal, not a model of a spinning thread. -/
def fuelRefusal : String := "while loop local-skip budget exhausted without reaching a site"

/-- Refusal for `break` outside an enclosing `while` loop. -/
def breakRefusal : String := "break outside a while loop"

/-- Refusal for `continue` outside an enclosing `while` loop. -/
def continueRefusal : String := "continue outside a while loop"

/-- Reserved lexical flag name for `while`-loop `break` elimination at nesting depth `depth`. -/
def breakFlagName (depth : Nat) : Name := Name.mkSimple s!"#while_brk_{depth}"

/-- Refusal when a `while` loop header or body already mentions the reserved break flag. -/
def breakFlagRefusal : String := "while loop mentions reserved break flag"

/-- Loop control statements handled directly by `CursorWhile`. -/
def isLoopCtrl : Statement → Bool
  | .breakLoop | .continueLoop => Bool.true
  | _ => Bool.false

/-- Whether `ss` hides a communication stop or a loop-control statement (`break`/`continue`). -/
def hasStopOrCtrl (signals : List Name) (ss : List Statement) : Bool :=
  Macro.anyNestedList (fun s => Unroll.stop signals s || isLoopCtrl s) ss

/-- Whether `s` is a `while` loop hiding a communication site (the P5 `while` target predicate). -/
def isWhileSiteLoop (signals : List Name) : Statement → Bool
  | .whileLoop _ body => Macro.anyNestedList (Unroll.stop signals) body
  | _ => Bool.false

/-! ## `break` elimination for `while` loops (#2995 B1) -/

mutual
/-- Does `s` contain a `.breakLoop` targeting the immediately enclosing loop (not an inner
`for` or `while`)? -/
def hasOwnBreakS : Statement → Bool
  | .breakLoop => Bool.true
  | .branch _ y n => hasOwnBreakL y || hasOwnBreakL n
  | .role _ body | .kernel _ _ body => hasOwnBreakL body
  | _ => Bool.false

def hasOwnBreakL : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hasOwnBreakS s || hasOwnBreakL ss
end

mutual
/-- Does `s` contain any `.breakLoop` at any depth (including inside inner loops)? -/
def hasAnyBreakS : Statement → Bool
  | .breakLoop => Bool.true
  | .branch _ y n => hasAnyBreakL y || hasAnyBreakL n
  | .loop _ _ _ body | .whileLoop _ body | .role _ body | .kernel _ _ body => hasAnyBreakL body
  | _ => Bool.false

def hasAnyBreakL : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hasAnyBreakS s || hasAnyBreakL ss
end

mutual
/-- Replace every `.breakLoop` targeting the enclosing `while` loop with `flag = true`, and
guard statements following a `break`-bearing statement under `if !flag:`. Inner loops are left
untouched (their `break` statements belong to the inner loop). -/
def rewriteBreakS (flag : Name) : Statement → Statement
  | .breakLoop => .assign (.variable flag) (.boolean Bool.true)
  | .branch c y n =>
    if hasOwnBreakL y || hasOwnBreakL n then
      .branch c (rewriteBreakL flag y) (rewriteBreakL flag n)
    else .branch c y n
  | .role r body =>
    if hasOwnBreakL body then .role r (rewriteBreakL flag body) else .role r body
  | .kernel g bs body =>
    if hasOwnBreakL body then .kernel g bs (rewriteBreakL flag body) else .kernel g bs body
  | s => s

def rewriteBreakL (flag : Name) : List Statement → List Statement
  | [] => []
  | s :: ss =>
    let s' := rewriteBreakS flag s
    let ss' := rewriteBreakL flag ss
    if hasOwnBreakS s && !ss'.isEmpty then
      [s', .branch (.not (.ident flag)) ss' []]
    else
      s' :: ss'
end

mutual
theorem rewriteBreakS_no_own_break (flag : Name) (s : Statement) :
    hasOwnBreakS (rewriteBreakS flag s) = Bool.false := by
  cases s with
  | breakLoop => rfl
  | branch c y n =>
    simp only [rewriteBreakS]
    split
    · simp only [hasOwnBreakS, rewriteBreakL_no_own_break flag y, rewriteBreakL_no_own_break flag n,
        Bool.or_self]
    · rename_i h
      simp only [hasOwnBreakS]
      exact Bool.eq_false_iff.mpr h
  | role r body =>
    simp only [rewriteBreakS]
    split
    · exact rewriteBreakL_no_own_break flag body
    · rename_i h
      simp only [hasOwnBreakS]
      exact Bool.eq_false_iff.mpr h
  | kernel g bs body =>
    simp only [rewriteBreakS]
    split
    · exact rewriteBreakL_no_own_break flag body
    · rename_i h
      simp only [hasOwnBreakS]
      exact Bool.eq_false_iff.mpr h
  | _ => rfl

theorem rewriteBreakL_no_own_break (flag : Name) (ss : List Statement) :
    hasOwnBreakL (rewriteBreakL flag ss) = Bool.false := by
  cases ss with
  | nil => rfl
  | cons s rest =>
    simp only [rewriteBreakL]
    split
    · simp only [hasOwnBreakL, hasOwnBreakS, rewriteBreakS_no_own_break flag s,
        rewriteBreakL_no_own_break flag rest, Bool.or_false]
    · simp only [hasOwnBreakL, rewriteBreakS_no_own_break flag s,
        rewriteBreakL_no_own_break flag rest, Bool.or_false]
end

mutual
/-- Eliminate every `while`-scoped `break` by introducing `#while_brk_d = false` before the loop,
rewriting the header condition `c` to `c && !#while_brk_d`, and lowering own-scope `break`
statements via `rewriteBreakL`. Because `#while_brk_d` lives in `Cursor.names`, it survives
communication stops inside the loop body (clearing K25.16 `DD:452–458` and K26.15 `DD:694–700`
on resume). `while` loops without an own-scope `break` are kept unchanged. Because `c && !flag`
evaluates `c` once more on the exit round, this assumes `c` is side-effect-free and still valid
after a `break` (true for the quoted poll loops, whose header reads no memory). -/
def elimBreakS (depth : Nat) : Statement → Except String (List Statement)
  | .whileLoop c body => do
    let body1 ← elimBreakL (depth + 1) body
    if !hasOwnBreakL body1 then
      return [.whileLoop c body1]
    else
      let flag := breakFlagName depth
      if (Params.valueRefs c).contains flag || (Params.statementsNames body1).contains flag then
        throw breakFlagRefusal
      else
        return [.assign (.variable flag) (.boolean Bool.false),
                .whileLoop (.binary .and c (.not (.ident flag))) (rewriteBreakL flag body1)]
  | .branch c y n => do
    return [.branch c (← elimBreakL depth y) (← elimBreakL depth n)]
  | .loop bs it args body => do
    return [.loop bs it args (← elimBreakL depth body)]
  | .role r body => do
    return [.role r (← elimBreakL depth body)]
  | .kernel g bs body => do
    return [.kernel g bs (← elimBreakL depth body)]
  | s => .ok [s]

def elimBreakL (depth : Nat) : List Statement → Except String (List Statement)
  | [] => .ok []
  | s :: ss => do
    return (← elimBreakS depth s) ++ (← elimBreakL depth ss)
end

/-- Handler signature for a site/control-hiding `while` loop. -/
abbrev WhileHandler :=
  Option Walk → Option Walk → Value → List Statement → List Statement → Walk → Walk

section
variable (ctx : Worker) (signals : List Name)
  (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)

mutual
/-- Structural walk of one statement parameterized by a `while`-loop handler `onWhile`. -/
noncomputable def walkSWith (onWhile : WhileHandler) (breakK contK : Option Walk)
    (s : Statement) (after : List Statement) (K : Walk) : Walk :=
  match s with
  | .breakLoop =>
    match breakK with
    | some bK => bK
    | none => .fail breakRefusal
  | .continueLoop =>
    match contK with
    | some cK => cK
    | none => .fail continueRefusal
  | .branch c yes no =>
    if Unroll.stop signals (.branch c yes no) then
      .leaf (chk (.branch c yes no :: after)) (.branch c yes no :: after)
    else if hasStopOrCtrl signals yes || hasStopOrCtrl signals no then
      .cond (Expr.eval · c) (Expr.evalReads · c) fun
        | .boolean Bool.true => walkLWith onWhile breakK contK yes after K
        | .boolean Bool.false => walkLWith onWhile breakK contK no after K
        | _ => .fail "expected a boolean condition"
    else .seq (stmtFx ctx (.branch c yes no) lib) K
  | .whileLoop c body =>
    if hasStopOrCtrl signals body then onWhile breakK contK c body after K
    else .seq (stmtFx ctx (.whileLoop c body) lib) K
  | .loop bs it args body =>
    let s := Statement.loop bs it args body
    if Unroll.stop signals s then .leaf (chk (s :: after)) (s :: after)
    else match Unroll.dynamicCells? (Unroll.threadScalarCells ctx.allocs) signals s with
      | some (l, i, B) =>
        .cond (Unroll.dynPlan l i) (planReads · l)
          (Unroll.dynK ctx signals chk i B
            (walkLWith onWhile none none body [] (.leaf (chk []) [])) after K)
      | none =>
        if hasStopOrCtrl signals [s] then .fail Nested.loopRefusal
        else .seq (stmtFx ctx s lib) K
  | s =>
    if Unroll.stop signals s then .leaf (chk (s :: after)) (s :: after)
    else if hasStopOrCtrl signals [s] then .fail Nested.loopRefusal
    else .seq (stmtFx ctx s lib) K

/-- Structural walk of a statement list `l` followed by `after`, continuing with `K`. -/
noncomputable def walkLWith (onWhile : WhileHandler) (breakK contK : Option Walk)
    (l after : List Statement) (K : Walk) : Walk :=
  match l with
  | [] => K
  | s :: ss =>
    walkSWith onWhile breakK contK s (ss ++ after) (walkLWith onWhile breakK contK ss after K)
end

/-- Fuel-indexed `while`-loop handler: peels up to `fuel` consecutive site-free rounds before
exiting or failing closed with `fuelRefusal`. -/
noncomputable def walkWhile : Nat → WhileHandler
  | 0, _, _, c, _, _, K =>
    .cond (Expr.eval · c) (Expr.evalReads · c) fun
      | .boolean Bool.false => K
      | .boolean Bool.true => .fail fuelRefusal
      | _ => .fail "expected a boolean condition"
  | fuel' + 1, breakK, contK, c, body, after, K =>
    let loopStmt := Statement.whileLoop c body
    let latch := walkWhile fuel' breakK contK c body after K
    .cond (Expr.eval · c) (Expr.evalReads · c) fun
      | .boolean Bool.false => K
      | .boolean Bool.true =>
        walkLWith ctx signals chk lib (walkWhile fuel') (some K) (some latch)
          body (loopStmt :: after) latch
      | _ => .fail "expected a boolean condition"

/-- Walk one statement with loop-skip budget `fuel` and optional `break`/`continue` continuations. -/
noncomputable def walkS (fuel : Nat) (breakK contK : Option Walk)
    (s : Statement) (after : List Statement) (K : Walk) : Walk :=
  walkSWith ctx signals chk lib (walkWhile ctx signals chk lib fuel) breakK contK s after K

/-- Walk a statement list `l` followed by `after`, continuing with `K`. -/
noncomputable def walkL (fuel : Nat) (breakK contK : Option Walk)
    (l after : List Statement) (K : Walk) : Walk :=
  walkLWith ctx signals chk lib (walkWhile ctx signals chk lib fuel) breakK contK l after K

/-! ## Soundness (`Walk.Sound`) -/

mutual
private theorem walkSWith_sound {hk : ContractsSoundAt ctx lib} {ha : AllocsScoped ctx}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f)
    {onWhile : WhileHandler}
    (hw : ∀ breakK contK c body after K,
      (∀ w, breakK = some w → w.Sound ctx) →
      (∀ w, contK = some w → w.Sound ctx) →
      K.Sound ctx → (onWhile breakK contK c body after K).Sound ctx)
    (breakK contK : Option Walk)
    (hb : ∀ w, breakK = some w → w.Sound ctx)
    (hc : ∀ w, contK = some w → w.Sound ctx)
    (s : Statement) (after : List Statement) (K : Walk) (hK : K.Sound ctx) :
    (walkSWith ctx signals chk lib onWhile breakK contK s after K).Sound ctx := by
  cases s
  case breakLoop =>
    cases hbk : breakK with
    | none => exact Walk.fail_sound _ _
    | some bK => exact hb bK hbk
  case continueLoop =>
    cases hck : contK with
    | none => exact Walk.fail_sound _ _
    | some cK => exact hc cK hck
  case branch c yes no =>
    simp only [walkSWith]
    split
    · exact Walk.leaf_sound (hchk _) _
    · split
      · refine Walk.cond_sound
          (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
        cases v with
        | boolean b =>
          cases b
          · exact walkLWith_sound (hk := hk) (ha := ha) hchk hw breakK contK hb hc no after K hK
          · exact walkLWith_sound (hk := hk) (ha := ha) hchk hw breakK contK hb hc yes after K hK
        | _ => exact Walk.fail_sound _ _
      · exact Walk.seq_sound (stmtFx_sound_lib ctx hk ha _) hK
  case whileLoop c body =>
    simp only [walkSWith]
    split
    · exact hw breakK contK c body after K hb hc hK
    · exact Walk.seq_sound (stmtFx_sound_lib ctx hk ha _) hK
  case loop bs it args body =>
    simp only [walkSWith]
    split
    · exact Walk.leaf_sound (hchk _) _
    · split
      · rename_i l i B _
        exact Walk.cond_sound (fun f σ h => Unroll.dynPlan_congr l i f σ h)
          (Unroll.dynK_sound hchk hK
            (walkLWith_sound (hk := hk) (ha := ha) hchk hw none none
              (fun _ hw => by cases hw) (fun _ hw => by cases hw)
              body [] (.leaf (chk []) []) (Walk.leaf_sound (hchk _) _)))
      · split
        · exact Walk.fail_sound _ _
        · exact Walk.seq_sound (stmtFx_sound_lib ctx hk ha _) hK
  all_goals
    simp only [walkSWith]
    split
    · exact Walk.leaf_sound (hchk _) _
    · split
      · exact Walk.fail_sound _ _
      · exact Walk.seq_sound (stmtFx_sound_lib ctx hk ha _) hK

private theorem walkLWith_sound {hk : ContractsSoundAt ctx lib} {ha : AllocsScoped ctx}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f)
    {onWhile : WhileHandler}
    (hw : ∀ breakK contK c body after K,
      (∀ w, breakK = some w → w.Sound ctx) →
      (∀ w, contK = some w → w.Sound ctx) →
      K.Sound ctx → (onWhile breakK contK c body after K).Sound ctx)
    (breakK contK : Option Walk)
    (hb : ∀ w, breakK = some w → w.Sound ctx)
    (hc : ∀ w, contK = some w → w.Sound ctx)
    (l after : List Statement) (K : Walk) (hK : K.Sound ctx) :
    (walkLWith ctx signals chk lib onWhile breakK contK l after K).Sound ctx := by
  cases l with
  | nil => exact hK
  | cons s ss =>
    exact walkSWith_sound (hk := hk) (ha := ha) hchk hw breakK contK hb hc s (ss ++ after) _
      (walkLWith_sound (hk := hk) (ha := ha) hchk hw breakK contK hb hc ss after K hK)
end

private theorem walkWhile_sound {hk : ContractsSoundAt ctx lib} {ha : AllocsScoped ctx}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f) :
    ∀ fuel breakK contK c body after K,
      (∀ w, breakK = some w → w.Sound ctx) →
      (∀ w, contK = some w → w.Sound ctx) →
      K.Sound ctx →
      (walkWhile ctx signals chk lib fuel breakK contK c body after K).Sound ctx
  | 0, _, _, c, _, _, K, _, _, hK => by
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    cases v with
    | boolean b =>
      cases b
      · exact hK
      · exact Walk.fail_sound _ _
    | _ => exact Walk.fail_sound _ _
  | fuel' + 1, breakK, contK, c, body, after, K, hb, hc, hK => by
    have ih := walkWhile_sound (hk := hk) (ha := ha) hchk fuel'
    have hlatch := ih breakK contK c body after K hb hc hK
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    cases v with
    | boolean b =>
      cases b
      · exact hK
      · exact walkLWith_sound ctx signals chk lib (hk := hk) (ha := ha) hchk ih (some K) (some _)
          (fun _ h => by cases h; exact hK)
          (fun _ h => by cases h; exact hlatch)
          body (.whileLoop c body :: after) _ hlatch
    | _ => exact Walk.fail_sound _ _

theorem walkS_sound {hk : ContractsSoundAt ctx lib} {ha : AllocsScoped ctx}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f)
    (fuel : Nat) (breakK contK : Option Walk)
    (hb : ∀ w, breakK = some w → w.Sound ctx)
    (hc : ∀ w, contK = some w → w.Sound ctx)
    (s : Statement) (after : List Statement) (K : Walk) (hK : K.Sound ctx) :
    (walkS ctx signals chk lib fuel breakK contK s after K).Sound ctx :=
  walkSWith_sound ctx signals chk lib (hk := hk) (ha := ha) hchk
    (walkWhile_sound ctx signals chk lib (hk := hk) (ha := ha) hchk fuel)
    breakK contK hb hc s after K hK

theorem walkL_sound {hk : ContractsSoundAt ctx lib} {ha : AllocsScoped ctx}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f)
    (fuel : Nat) (breakK contK : Option Walk)
    (hb : ∀ w, breakK = some w → w.Sound ctx)
    (hc : ∀ w, contK = some w → w.Sound ctx)
    (l after : List Statement) (K : Walk) (hK : K.Sound ctx) :
    (walkL ctx signals chk lib fuel breakK contK l after K).Sound ctx :=
  walkLWith_sound ctx signals chk lib (hk := hk) (ha := ha) hchk
    (walkWhile_sound ctx signals chk lib (hk := hk) (ha := ha) hchk fuel)
    breakK contK hb hc l after K hK

/-! ## Footprint Home Preservation (`WalkHome`) -/

mutual
private theorem walkSWith_home {symm : Triton.RegionName → Bool}
    {hk : ContractsHome symm ctx lib} {ha : AllocsScoped ctx}
    {onWhile : WhileHandler}
    (hw : ∀ breakK contK c body after K,
      (∀ w, breakK = some w → WalkHome symm ctx.agent w) →
      (∀ w, contK = some w → WalkHome symm ctx.agent w) →
      WalkHome symm ctx.agent K → WalkHome symm ctx.agent (onWhile breakK contK c body after K))
    (breakK contK : Option Walk)
    (hb : ∀ w, breakK = some w → WalkHome symm ctx.agent w)
    (hc : ∀ w, contK = some w → WalkHome symm ctx.agent w)
    (s : Statement) (after : List Statement) (K : Walk) (hK : WalkHome symm ctx.agent K) :
    WalkHome symm ctx.agent (walkSWith ctx signals chk lib onWhile breakK contK s after K) := by
  cases s
  case breakLoop =>
    cases hbk : breakK with
    | none => exact WalkHome.fail _
    | some bK => exact hb bK hbk
  case continueLoop =>
    cases hck : contK with
    | none => exact WalkHome.fail _
    | some cK => exact hc cK hck
  case branch c yes no =>
    simp only [walkSWith]
    split
    · exact WalkHome.leaf _ _
    · split
      · refine WalkHome.cond (fun f hs q hq => Expr.evalReads_home hs c q hq) fun v _ => ?_
        cases v with
        | boolean b =>
          cases b
          · exact walkLWith_home (hk := hk) (ha := ha) hw breakK contK hb hc no after K hK
          · exact walkLWith_home (hk := hk) (ha := ha) hw breakK contK hb hc yes after K hK
        | _ => exact WalkHome.fail _
      · exact WalkHome.seq (stmtFx_home ctx hk ha _) hK
  case whileLoop c body =>
    simp only [walkSWith]
    split
    · exact hw breakK contK c body after K hb hc hK
    · exact WalkHome.seq (stmtFx_home ctx hk ha _) hK
  case loop bs it args body =>
    simp only [walkSWith]
    split
    · exact WalkHome.leaf _ _
    · split
      · rename_i l i B _
        exact WalkHome.cond (fun f hs q hq => planReads_home hs l q hq) fun vs _ =>
          Unroll.dynK_home hK
            (walkLWith_home (hk := hk) (ha := ha) hw none none
              (fun _ hw => by cases hw) (fun _ hw => by cases hw)
              body [] (.leaf (chk []) []) (WalkHome.leaf _ _)) vs
      · split
        · exact WalkHome.fail _
        · exact WalkHome.seq (stmtFx_home ctx hk ha _) hK
  all_goals
    simp only [walkSWith]
    split
    · exact WalkHome.leaf _ _
    · split
      · exact WalkHome.fail _
      · exact WalkHome.seq (stmtFx_home ctx hk ha _) hK

private theorem walkLWith_home {symm : Triton.RegionName → Bool}
    {hk : ContractsHome symm ctx lib} {ha : AllocsScoped ctx}
    {onWhile : WhileHandler}
    (hw : ∀ breakK contK c body after K,
      (∀ w, breakK = some w → WalkHome symm ctx.agent w) →
      (∀ w, contK = some w → WalkHome symm ctx.agent w) →
      WalkHome symm ctx.agent K → WalkHome symm ctx.agent (onWhile breakK contK c body after K))
    (breakK contK : Option Walk)
    (hb : ∀ w, breakK = some w → WalkHome symm ctx.agent w)
    (hc : ∀ w, contK = some w → WalkHome symm ctx.agent w)
    (l after : List Statement) (K : Walk) (hK : WalkHome symm ctx.agent K) :
    WalkHome symm ctx.agent (walkLWith ctx signals chk lib onWhile breakK contK l after K) := by
  cases l with
  | nil => exact hK
  | cons s ss =>
    exact walkSWith_home (hk := hk) (ha := ha) hw breakK contK hb hc s (ss ++ after) _
      (walkLWith_home (hk := hk) (ha := ha) hw breakK contK hb hc ss after K hK)
end

private theorem walkWhile_home {symm : Triton.RegionName → Bool}
    {hk : ContractsHome symm ctx lib} {ha : AllocsScoped ctx} :
    ∀ fuel breakK contK c body after K,
      (∀ w, breakK = some w → WalkHome symm ctx.agent w) →
      (∀ w, contK = some w → WalkHome symm ctx.agent w) →
      WalkHome symm ctx.agent K →
      WalkHome symm ctx.agent (walkWhile ctx signals chk lib fuel breakK contK c body after K)
  | 0, _, _, c, _, _, K, _, _, hK => by
    refine WalkHome.cond (fun f hs q hq => Expr.evalReads_home hs c q hq) fun v _ => ?_
    cases v with
    | boolean b =>
      cases b
      · exact hK
      · exact WalkHome.fail _
    | _ => exact WalkHome.fail _
  | fuel' + 1, breakK, contK, c, body, after, K, hb, hc, hK => by
    have ih := walkWhile_home (hk := hk) (ha := ha) fuel'
    have hlatch := ih breakK contK c body after K hb hc hK
    refine WalkHome.cond (fun f hs q hq => Expr.evalReads_home hs c q hq) fun v _ => ?_
    cases v with
    | boolean b =>
      cases b
      · exact hK
      · exact walkLWith_home ctx signals chk lib (hk := hk) (ha := ha) ih (some K) (some _)
          (fun _ h => by cases h; exact hK)
          (fun _ h => by cases h; exact hlatch)
          body (.whileLoop c body :: after) _ hlatch
    | _ => exact WalkHome.fail _

theorem walkS_home {symm : Triton.RegionName → Bool}
    {hk : ContractsHome symm ctx lib} {ha : AllocsScoped ctx}
    (fuel : Nat) (breakK contK : Option Walk)
    (hb : ∀ w, breakK = some w → WalkHome symm ctx.agent w)
    (hc : ∀ w, contK = some w → WalkHome symm ctx.agent w)
    (s : Statement) (after : List Statement) (K : Walk) (hK : WalkHome symm ctx.agent K) :
    WalkHome symm ctx.agent (walkS ctx signals chk lib fuel breakK contK s after K) :=
  walkSWith_home ctx signals chk lib (hk := hk) (ha := ha)
    (walkWhile_home ctx signals chk lib (hk := hk) (ha := ha) fuel)
    breakK contK hb hc s after K hK

theorem walkL_home {symm : Triton.RegionName → Bool}
    {hk : ContractsHome symm ctx lib} {ha : AllocsScoped ctx}
    (fuel : Nat) (breakK contK : Option Walk)
    (hb : ∀ w, breakK = some w → WalkHome symm ctx.agent w)
    (hc : ∀ w, contK = some w → WalkHome symm ctx.agent w)
    (l after : List Statement) (K : Walk) (hK : WalkHome symm ctx.agent K) :
    WalkHome symm ctx.agent (walkL ctx signals chk lib fuel breakK contK l after K) :=
  walkLWith_home ctx signals chk lib (hk := hk) (ha := ha)
    (walkWhile_home ctx signals chk lib (hk := hk) (ha := ha) fuel)
    breakK contK hb hc l after K hK

end

/-! ## Cursor walk, agent program, and fuel-parameterized launch -/

/-- Cursor walk with `while`-loop support (`fuel` bounds consecutive site-free iterations). -/
noncomputable def walk (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (fuel : Nat) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  .seq (LocalWord.writeback ctx p.pending)
    (walkL ctx p.signals (Unroll.check ctx layout p) lib fuel none none
      p.todo [] (.leaf (Unroll.check ctx layout p []) []))

/-- One agent program per thread with `while`-loop support. -/
noncomputable def program (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (fuel : Nat) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walk ctx layout fuel p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walk ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

private theorem check_memory (ctx : Worker) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    Unroll.check ctx layout p r { f with memory := σ } = Unroll.check ctx layout p r f := by
  unfold Unroll.check
  rw [Unroll.cutIn_memory]

/-- Soundness of `CursorWhile.walk` for any `fuel : Nat`. -/
theorem walk_sound {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (fuel : Nat) (p : Cursor) : (walk ctx layout fuel p lib).Sound ctx :=
  Walk.seq_sound (LocalWord.writeback_sound _ _)
    (walkL_sound ctx p.signals (Unroll.check ctx layout p) lib
      (hk := hk) (ha := ha) (check_memory ctx layout p) fuel none none
      (fun _ hw => by cases hw) (fun _ hw => by cases hw)
      p.todo [] _ (Walk.leaf_sound (check_memory ctx layout p []) []))

/-- Footprint soundness of `CursorWhile.program` for any `fuel : Nat`. -/
theorem program_sound {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((program ctx layout fuel lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [program]
  | ok p => exact (walk_sound hk ha layout fuel p).fx.segment _ (hs p rfl)

/-- `WalkHome` preservation of `CursorWhile.walk` for any `fuel : Nat`. -/
theorem walk_home {symm : Triton.RegionName → Bool} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (p : Cursor) :
    WalkHome symm ctx.agent (walk ctx layout fuel p lib) :=
  WalkHome.seq (LocalWord.writeback_home _ _)
    (walkL_home ctx p.signals (Unroll.check ctx layout p) lib
      (hk := hk) (ha := ha) fuel none none
      (fun _ hw => by cases hw) (fun _ hw => by cases hw)
      p.todo [] _ (WalkHome.leaf _ _))

/-- Next-event determinism: in states agreeing on the read footprint and agent-local state,
`CursorWhile.program` picks the same next event. -/
theorem next_determine {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat}
    {p : Cursor} {σ τ : DistState} {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walk ctx layout fuel p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walk ctx layout fuel p lib).run (p.frame σ) = .ok (f, r)) :
    (program ctx layout fuel lib).next (.ok p) τ = (program ctx layout fuel lib).next (.ok p) σ := by
  have hs := walk_sound hk ha layout fuel p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walk ctx layout fuel p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walk ctx layout fuel p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walk ctx layout fuel p lib).run (p.frame τ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walk ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (Unroll.cutIn ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD .finish =
    (Unroll.cutIn ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [Unroll.cutIn_memory]

/-- Start function at elected lane `ℓ`: runs `Nested.generatedStartAt ℓ` (`ScalarRewrite` +
`VectorizedDesugar` + `ShuffleElect.generatedStartAt ℓ`) first, then eliminates `while`-scoped
`break` via `elimBreakL 0` on `p.todo`. -/
def generatedStartAt (ℓ : Nat) (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor := do
  let p ← Nested.generatedStartAt ℓ a σ body signals floats
  let todo ← elimBreakL 0 p.todo
  return { p with todo }

/-- Start function for `CursorWhile.threadLaunchAt` / `CursorWhile.rewrittenLaunchAt` at elected
lane `0`: runs `Nested.generatedStart` (`ScalarRewrite` + `VectorizedDesugar` +
`ShuffleElect.generatedStartAt 0`) first, then eliminates `while`-scoped `break` via `elimBreakL 0`
on `p.todo`. -/
def generatedStart (a : ScaleArgs) (σ : DistState) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Except String Cursor :=
  generatedStartAt 0 a σ body signals floats

private def blocked (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Fuel-parameterized counterpart of `Nested.threadLaunchAt`, composing `ThreadReturn.uniformCheck`,
`CursorWhile.generatedStart` (`ScalarRewrite` + `VectorizedDesugar` + `WarpShuffle` + `elimBreakL 0`),
and `CursorWhile.program ... fuel` (which walks `while` loops alongside `Unroll.dynamicCells?`,
`constantStep`, and recursive `unitHead?`). -/
noncomputable def threadLaunchAt (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Nested.threadLaunchAt plan env σ threads body signals floats
  { base with
    program := fun actor => match threads actor with
      | some a => if actor = a.threadAgent then
          program a.worker a.signalRegion fuel
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)
        else blocked actor
      | none => blocked actor
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .ok _ => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch"
      | .error e => (threads actor).map fun _ => .error e }

theorem threadLaunchAt_program {fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAt fuel plan env σ threads body signals floats).program a.threadAgent =
      program a.worker a.signalRegion fuel
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [threadLaunchAt, h, ↓reduceIte]

theorem threadLaunchAt_start {fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) (hu : ThreadReturn.uniformCheck body = .ok ()) :
    (threadLaunchAt fuel plan env σ threads body signals floats).start a.threadAgent =
      some (generatedStart a σ body signals floats) := by
  simp only [threadLaunchAt, hu, h, Option.map_some, ↓reduceIte]

theorem threadLaunchAt_footprints {fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} (actor : Agent)
    (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt fuel plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchAt]
  cases hth : threads actor with
  | none => constructor <;> simp [blocked]
  | some a =>
    by_cases heq : actor = a.threadAgent
    · simp only [heq, ↓reduceIte]
      exact program_sound (contractsSoundAt_threadLibraryAt a.worker plan)
        (thread_allocsScoped _ _ _) a.signalRegion fuel pc (fun p hp => hs a p hth hp)
    · simp only [heq, ↓reduceIte]
      constructor <;> simp [blocked]

/-- Fuel-parameterized launch composing `Nested.launchBody` (`ScalarRewrite` + `VectorizedDesugar` +
`Scale.scopedBody` + arm hoists), `Nested.withAllocs` (`ScalarAlloc.execAllocs`),
`ThreadReturn.uniformCheck`, `CursorWhile.generatedStart` (including `elimBreakL 0`), and
`CursorWhile.program ... fuel` (`Unroll.dynamicCells?` + `constantStep` + recursive `unitHead?`).
`Nested.threadLaunchAt` / `Nested.rewrittenLaunchAt` keep their fuel-free signature until a kernel
`fuel` policy is chosen. -/
noncomputable def rewrittenLaunchAt (fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  match Nested.launchBody outer body with
  | .ok (allocs, code) =>
    let base := Nested.threadLaunchAt plan env σ (Nested.withAllocs allocs threads) code signals floats
    { base with
      program := fun actor => match Nested.withAllocs allocs threads actor with
        | some a => if actor = a.threadAgent then
            program a.worker a.signalRegion fuel
              (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)
          else blocked actor
        | none => blocked actor
      start := fun actor => match ThreadReturn.uniformCheck code with
        | .ok _ => (Nested.withAllocs allocs threads actor).map fun a =>
            if actor = a.threadAgent then generatedStart a σ code signals floats
            else .error "TileScale thread identity mismatch"
        | .error e => (threads actor).map fun _ => .error e }
  | .error e =>
    { Nested.threadLaunchAt plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

theorem rewrittenLaunchAt_program {fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAt fuel plan env σ threads outer body signals floats).program a.threadAgent =
      program (Nested.entry allocs a).worker a.signalRegion fuel
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry h]
  cases allocs <;> simp [Nested.entry] <;> rfl

theorem rewrittenLaunchAt_start {fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : ThreadReturn.uniformCheck code = .ok ()) :
    (rewrittenLaunchAt fuel plan env σ threads outer body signals floats).start a.threadAgent =
      some (generatedStart (Nested.entry allocs a) σ code signals floats) := by
  simp only [rewrittenLaunchAt, hb, hu]
  rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry h]
  simp

theorem rewrittenLaunchAt_footprints {fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (actor : Agent)
    (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAt fuel plan env σ threads outer body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [rewrittenLaunchAt, hb]
  cases hth : Nested.withAllocs allocs threads actor with
  | none => constructor <;> simp [blocked]
  | some a' =>
    by_cases heq : actor = a'.threadAgent
    · simp only [heq, ↓reduceIte]
      refine program_sound (contractsSoundAt_threadLibraryAt a'.worker plan)
        (thread_allocsScoped _ _ _) a'.signalRegion fuel pc fun p hp => ?_
      cases allocs with
      | none =>
        simp only [Nested.withAllocs] at hth
        exact hs a' p hth hp
      | some l =>
        simp only [Nested.withAllocs, Option.map_eq_some_iff] at hth
        obtain ⟨a, ha, rfl⟩ := hth
        exact hs a p ha hp
    · simp only [heq, ↓reduceIte]
      constructor <;> simp [blocked]

end CursorWhile
end VeriTile.TileLang.Scale
