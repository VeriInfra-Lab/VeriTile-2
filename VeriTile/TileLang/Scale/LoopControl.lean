import VeriTile.TileLang.DSL.Macro

/-! UNSIGNED (#2804 P7, option a1). Loop-local `continue` elimination for TileScale loop bodies.

Modelled on `VeriTile.TileLang.Scale.ThreadReturn`: `LoopControl.elimBody` removes `continue`
from one loop's body before downstream lowering. A `continue` ends the current iteration, so
the statements after it in that iteration are skipped:

- Trailing `continue` (K28 `DC:287`): `A; continue` becomes `A`.
- Guarded `continue` (K25 `DD:354`, K26 `DD:623`): `if c: { A; continue }; B` hoists `B` into
  the continuation of both arms, dropping `B` at `continue` in the `then` arm and keeping `B` in
  the `else` arm (`if c: { A } else: { B }`).

Named limits (P7 a1):
- `break` (`breakLoop`) is refused by name (`breakRefusal`): K25 `DD:454`, K26 `DD:705`, and
  K28 `DC:251` stay refused until a separate break/while pass admits them.
- `continue` nested inside an inner loop, role, or kernel within the loop body being transformed
  is refused by name (`nestedLoopRefusal`), so an inner loop's `continue` can never drop an
  outer loop's suffix.
- `continue` outside a loop is refused by `elimLoop` (`outsideLoopRefusal`). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.TileLang

namespace LoopControl

def isContinue : Statement → Bool
  | .continueLoop => Bool.true
  | _ => Bool.false

def isBreak : Statement → Bool
  | .breakLoop => Bool.true
  | _ => Bool.false

/-- A `continue` anywhere in `ss`, at any depth. -/
def hasContinue (ss : List Statement) : Bool := Macro.anyNestedList isContinue ss

/-- A `break` anywhere in `ss`, at any depth. -/
def hasBreak (ss : List Statement) : Bool := Macro.anyNestedList isBreak ss

/-- Either `continue` or `break` anywhere in `ss`, at any depth. -/
def hasControl (ss : List Statement) : Bool := hasContinue ss || hasBreak ss

/-- Refusal for `break`, which P7 (a1) does not eliminate. -/
def breakRefusal : String := "break inside a loop is not eliminated"

/-- Refusal for `continue` nested inside an inner loop, role, or kernel. -/
def nestedLoopRefusal : String := "continue inside a nested loop or role"

/-- Refusal for `continue` outside a loop. -/
def outsideLoopRefusal : String := "continue outside a loop"

/-- `elimBody ss k` is `ss` followed by `k` within one loop iteration, with every `continue`
removed: a `continue` drops the rest of `ss` and all of `k`. A branch with `continue` in either
arm hoists the transformed suffix `k'` into both arms. Any `break` is refused with `breakRefusal`;
a `continue` nested inside an inner loop, role, or kernel is refused with `nestedLoopRefusal`. -/
def elimBody : List Statement → List Statement → Except String (List Statement)
  | [], k => .ok k
  | .branch c yes no :: ss, k =>
    if hasBreak yes || hasBreak no then .error breakRefusal
    else if hasContinue yes || hasContinue no then do
      let k' ← elimBody ss k
      return [.branch c (← elimBody yes k') (← elimBody no k')]
    else do return .branch c yes no :: (← elimBody ss k)
  | .continueLoop :: _, _ => .ok []
  | .breakLoop :: _, _ => .error breakRefusal
  | s :: ss, k =>
    if hasBreak [s] then .error breakRefusal
    else if hasContinue [s] then .error nestedLoopRefusal
    else do return s :: (← elimBody ss k)
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic

/-- Transform a single `.loop` or `.whileLoop` by eliminating `continue` from its body.
A non-loop statement containing `break` is refused with `breakRefusal`; one containing `continue`
is refused with `outsideLoopRefusal`; one without loop control is unchanged. -/
def elimLoop : Statement → Except String Statement
  | .loop bs it args body => do return .loop bs it args (← elimBody body [])
  | .whileLoop c body => do return .whileLoop c (← elimBody body [])
  | s =>
    if hasBreak [s] then .error breakRefusal
    else if hasContinue [s] then .error outsideLoopRefusal
    else .ok s

/-! ## Algebraic lemmas -/

theorem elimBody_nil (k : List Statement) : elimBody [] k = .ok k := by
  simp [elimBody]

/-- A `continue` skips the rest of the iteration and its continuation. -/
theorem elimBody_continue (ss k : List Statement) :
    elimBody (.continueLoop :: ss) k = .ok [] := by
  simp [elimBody]

/-- A `break` is refused by name. -/
theorem elimBody_break (ss k : List Statement) :
    elimBody (.breakLoop :: ss) k = .error breakRefusal := by
  simp [elimBody]

/-- A branch without `break` whose arm contains `continue` hoists the transformed suffix into
both arms. -/
theorem elimBody_branch {c : Value} {yes no ss k : List Statement}
    (hb : (hasBreak yes || hasBreak no) = Bool.false)
    (hc : (hasContinue yes || hasContinue no) = Bool.true) :
    elimBody (.branch c yes no :: ss) k =
      (do let k' ← elimBody ss k; return [.branch c (← elimBody yes k') (← elimBody no k')]) := by
  rw [elimBody]
  simp [hb, hc]

/-- A body without `continue` or `break` is unchanged. -/
theorem elimBody_of_not_hasControl : ∀ (ss k : List Statement),
    hasContinue ss = Bool.false → hasBreak ss = Bool.false →
    elimBody ss k = .ok (ss ++ k)
  | [], k, _, _ => by simp [elimBody]
  | s :: ss, k, hc, hb => by
    simp only [hasContinue, hasBreak, Macro.anyNestedList, Bool.or_eq_false_iff] at hc hb
    have ih := elimBody_of_not_hasControl ss k hc.2 hb.2
    cases s with
    | branch c yes no =>
      simp only [Macro.anyNested, isContinue, isBreak, Bool.or_eq_false_iff] at hc hb
      simp [elimBody, hasContinue, hasBreak, hc.1.1.2, hc.1.2, hb.1.1.2, hb.1.2, ih,
        bind, Except.bind, pure, Except.pure]
    | continueLoop =>
      simp [Macro.anyNested, isContinue] at hc
    | breakLoop =>
      simp [Macro.anyNested, isBreak] at hb
    | _ =>
      simp_all [elimBody, isContinue, isBreak, hasContinue, hasBreak, Macro.anyNestedList,
        Macro.anyNested, bind, Except.bind, pure, Except.pure]

/-- Helper: `anyNestedList p (a ++ b) = anyNestedList p a || anyNestedList p b`. -/
private theorem anyNestedList_append (p : Statement → Bool) :
    ∀ (a b : List Statement),
      Macro.anyNestedList p (a ++ b) = (Macro.anyNestedList p a || Macro.anyNestedList p b)
  | [], b => by simp [Macro.anyNestedList]
  | s :: a, b => by
    simp [Macro.anyNestedList, anyNestedList_append p a b, Bool.or_assoc]

/-- Trailing `continue` elimination (K28 `DC:287`): when `A` has no `continue` or `break`,
`A ++ [.continueLoop]` becomes `A`. -/
theorem elimBody_trailing_continue : ∀ (a : List Statement),
    hasContinue a = Bool.false → hasBreak a = Bool.false →
    elimBody (a ++ [.continueLoop]) [] = .ok a
  | [], _, _ => by simp [elimBody]
  | s :: a, hc, hb => by
    simp only [hasContinue, hasBreak, Macro.anyNestedList, Bool.or_eq_false_iff] at hc hb
    have ih := elimBody_trailing_continue a hc.2 hb.2
    cases s with
    | branch c yes no =>
      simp only [Macro.anyNested, isContinue, isBreak, Bool.or_eq_false_iff] at hc hb
      simp [elimBody, hasContinue, hasBreak, hc.1.1.2, hc.1.2, hb.1.1.2, hb.1.2, ih,
        bind, Except.bind, pure, Except.pure]
    | continueLoop =>
      simp [Macro.anyNested, isContinue] at hc
    | breakLoop =>
      simp [Macro.anyNested, isBreak] at hb
    | _ =>
      simp_all [elimBody, isContinue, isBreak, hasContinue, hasBreak, Macro.anyNestedList,
        Macro.anyNested, bind, Except.bind, pure, Except.pure]

/-- Guarded `continue` hoist (K25 `DD:354`, K26 `DD:623`): when `a` and `b` have no `continue` or
`break`, `if c: { a; continue }; b` becomes `if c: { a } else: { b }`. -/
theorem elimBody_if_continue_suffix (c : Value) (a b : List Statement)
    (hca : hasContinue a = Bool.false) (hba : hasBreak a = Bool.false)
    (hcb : hasContinue b = Bool.false) (hbb : hasBreak b = Bool.false) :
    elimBody (.branch c (a ++ [.continueLoop]) [] :: b) [] = .ok [.branch c a b] := by
  have hca' : hasContinue (a ++ [.continueLoop]) = Bool.true := by
    simp [hasContinue, anyNestedList_append, Macro.anyNestedList, Macro.anyNested, isContinue]
  have hba' : hasBreak (a ++ [.continueLoop]) = Bool.false := by
    have : hasBreak a = Bool.false := hba
    simp [hasBreak, anyNestedList_append, Macro.anyNestedList, Macro.anyNested, isBreak] at this ⊢
    exact this
  have hbr : (hasBreak (a ++ [.continueLoop]) || hasBreak []) = Bool.false := by
    rw [hba']; rfl
  have hct : (hasContinue (a ++ [.continueLoop]) || hasContinue []) = Bool.true := by
    simp [hca']
  rw [elimBody_branch hbr hct]
  have hb_res : elimBody b [] = .ok b := by
    simpa using elimBody_of_not_hasControl b [] hcb hbb
  have ha_res : elimBody (a ++ [.continueLoop]) b = .ok a := by
    clear hca' hba' hbr hct hb_res
    induction a with
    | nil => simp [elimBody]
    | cons s a ih =>
      simp only [hasContinue, hasBreak, Macro.anyNestedList, Bool.or_eq_false_iff] at hca hba
      have ih' := ih hca.2 hba.2
      cases s with
      | branch c' yes no =>
        simp only [Macro.anyNested, isContinue, isBreak, Bool.or_eq_false_iff] at hca hba
        simp [elimBody, hasContinue, hasBreak, hca.1.1.2, hca.1.2, hba.1.1.2, hba.1.2, ih',
          bind, Except.bind, pure, Except.pure]
      | continueLoop => simp [Macro.anyNested, isContinue] at hca
      | breakLoop => simp [Macro.anyNested, isBreak] at hba
      | _ =>
        simp_all [elimBody, isContinue, isBreak, hasContinue, hasBreak, Macro.anyNestedList,
          Macro.anyNested, bind, Except.bind, pure, Except.pure]
  simp [hb_res, ha_res, elimBody_nil, bind, Except.bind, pure, Except.pure]

private theorem bind_ok {α β : Type} {x : Except String α} {f : α → Except String β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

/-- Any output of `elimBody` on a control-free continuation is free of both `continue` and `break`. -/
theorem elimBody_no_control : ∀ (ss k b : List Statement),
    hasContinue k = Bool.false → hasBreak k = Bool.false →
    elimBody ss k = .ok b →
    hasContinue b = Bool.false ∧ hasBreak b = Bool.false
  | [], k, b, hck, hbk, h => by
    simp only [elimBody, Except.ok.injEq] at h
    subst h
    exact ⟨hck, hbk⟩
  | s :: ss, k, b, hck, hbk, h => by
    cases s with
    | branch c yes no =>
      rw [elimBody] at h
      split at h
      · cases h
      · split at h
        · obtain ⟨k', hk', h2⟩ := bind_ok h
          obtain ⟨yes', hyes', h3⟩ := bind_ok h2
          obtain ⟨no', hno', h4⟩ := bind_ok h3
          simp only [pure, Except.pure, Except.ok.injEq] at h4
          subst h4
          obtain ⟨hck', hbk'⟩ := elimBody_no_control ss k k' hck hbk hk'
          obtain ⟨hcy, hby⟩ := elimBody_no_control yes k' yes' hck' hbk' hyes'
          obtain ⟨hcn, hbn⟩ := elimBody_no_control no k' no' hck' hbk' hno'
          constructor
          · simp [hasContinue, Macro.anyNestedList, Macro.anyNested, isContinue]
            exact ⟨by simpa [hasContinue] using hcy, by simpa [hasContinue] using hcn⟩
          · simp [hasBreak, Macro.anyNestedList, Macro.anyNested, isBreak]
            exact ⟨by simpa [hasBreak] using hby, by simpa [hasBreak] using hbn⟩
        · rename_i hnb hnc
          simp only [Bool.not_eq_true, Bool.or_eq_false_iff] at hnb hnc
          obtain ⟨r, hr, h4⟩ := bind_ok h
          simp only [pure, Except.pure, Except.ok.injEq] at h4
          subst h4
          obtain ⟨hcr, hbr⟩ := elimBody_no_control ss k r hck hbk hr
          constructor
          · simp [hasContinue, Macro.anyNestedList, Macro.anyNested, isContinue]
            exact ⟨⟨by simpa [hasContinue] using hnc.1, by simpa [hasContinue] using hnc.2⟩,
              by simpa [hasContinue] using hcr⟩
          · simp [hasBreak, Macro.anyNestedList, Macro.anyNested, isBreak]
            exact ⟨⟨by simpa [hasBreak] using hnb.1, by simpa [hasBreak] using hnb.2⟩,
              by simpa [hasBreak] using hbr⟩
    | continueLoop =>
      simp only [elimBody, Except.ok.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
    | breakLoop =>
      simp [elimBody] at h
    | _ =>
      simp only [elimBody] at h
      split at h
      · cases h
      · split at h
        · cases h
        · rename_i hnb hnc
          simp only [Bool.not_eq_true, hasContinue, hasBreak, Macro.anyNestedList,
            Bool.or_false] at hnb hnc
          obtain ⟨r, hr, h4⟩ := bind_ok h
          simp only [pure, Except.pure, Except.ok.injEq] at h4
          subst h4
          obtain ⟨hcr, hbr⟩ := elimBody_no_control ss k r hck hbk hr
          exact ⟨by simp [hasContinue, Macro.anyNestedList, hnc,
              show Macro.anyNestedList isContinue r = Bool.false from hcr],
            by simp [hasBreak, Macro.anyNestedList, hnb,
              show Macro.anyNestedList isBreak r = Bool.false from hbr]⟩
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic

theorem elimBody_no_continue {ss b : List Statement} (h : elimBody ss [] = .ok b) :
    hasContinue b = Bool.false :=
  (elimBody_no_control ss [] b rfl rfl h).1

theorem elimBody_no_break {ss b : List Statement} (h : elimBody ss [] = .ok b) :
    hasBreak b = Bool.false :=
  (elimBody_no_control ss [] b rfl rfl h).2

theorem elimLoop_while_no_control {c : Value} {body : List Statement} {s : Statement}
    (h : elimLoop (.whileLoop c body) = .ok s) :
    hasContinue [s] = Bool.false ∧ hasBreak [s] = Bool.false := by
  unfold elimLoop at h
  obtain ⟨b, hb, h2⟩ := bind_ok h
  simp only [pure, Except.pure, Except.ok.injEq] at h2
  subst h2
  have hc := elimBody_no_continue hb
  have hbr := elimBody_no_break hb
  exact ⟨by simpa [hasContinue, Macro.anyNestedList, Macro.anyNested, isContinue] using hc,
    by simpa [hasBreak, Macro.anyNestedList, Macro.anyNested, isBreak] using hbr⟩

end LoopControl
end VeriTile.TileLang.Scale
