import VeriTile.TileLang.Scale.WalkFootprint

/-! UNSIGNED (#2804 P5, token & poll `while` loops). Zero-move additive `while`-loop walker.

Walks `while` loops hiding communication sites without touching `Scale/Cursor.lean`,
`Scale/CursorLoop.lean`, `Exec/Stmt.lean`, or `Exec/Footprint.lean` (0 frozen moves on
`fork/main` and on `#2887`'s 548-row closure).

### Design
Unlike `T.serial` (`CursorLoop.lean`), a `while` loop mutates enclosing frame variables in place
with no per-iteration lexical scope drop. Stopping at a site inside a `while` body therefore leaves
the updated `Expr.Frame` directly and places `rest_of_body ++ [.whileLoop c body] ++ after` into
`Cursor.todo`: no `unit` wrapper, `scopeStop`, `replay?`, or `exitAt` is required for the `while`
loop itself.

- **A26 poll `while` loops** (`K25.16 DD:452`, `K26.15 DD:694`, `K28.13 DC:242`): every taken,
  non-exiting round hits a communication site (`T.ld`), so `fuel = 1` suffices with zero fuel in
  the theorem-level A26 run restriction (`DL-174`). Explicit `break` jumps straight to `after`.
- **Token `while` loops** (`K25.5 DD:332`, `K25.7 DD:343`, `K25.15 DD:451`, `K26.4 DD:601`,
  `K26.6 DD:612`, `K26.14 DD:693`, `K28.3 DC:171`): an explicit local-skip budget `fuel : Nat`
  peels consecutive site-free iterations (such as `K25 DD:343` / `K26 DD:612` skipping a token
  with `not is_token_in_rank[...]` via `continue`) before hitting the next communication site or
  exiting, failing closed with `fuelRefusal` if `fuel` reaches `0` without hitting a site or
  exiting.
- **Structural recursion on `fuel` and `Statement`/`List Statement`**: kernel-reducible (`rfl'`),
  and preserves `Walk.Sound` and `WalkHome` unconditionally for every `fuel : Nat`.

### Named limits
- `K28.21/22` (`DC:285`: `while T.warp_any(...)`) has a warp-collective condition, which requires
  `WarpShuffle` to hoist `T.warp_any` into a scalar boolean before the header and at the latch.
- Nesting a `while` loop directly inside a `T.serial` iteration (`K28 DC:285` inside `DC:276`)
  waits on composing `CursorWhile` with P5 option 1A's nested stop stack. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace CursorWhile

/-- Refusal when `fuel` consecutive `while` iterations complete without exiting or reaching a
communication site. -/
def fuelRefusal : String := "while loop local-skip budget exhausted without reaching a site"

/-- Refusal for `break` outside an enclosing `while` loop. -/
def breakRefusal : String := "break outside a while loop"

/-- Refusal for `continue` outside an enclosing `while` loop. -/
def continueRefusal : String := "continue outside a while loop"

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
    else match Unroll.dynamic? signals s with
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
  | 0, _, _, _, _, _, _ => .fail fuelRefusal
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
  | 0, _, _, _, _, _, _, _, _, _ => Walk.fail_sound _ _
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
  | 0, _, _, _, _, _, _, _, _, _ => WalkHome.fail _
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

/-! ## Cursor walk and agent program -/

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

end CursorWhile
end VeriTile.TileLang.Scale
