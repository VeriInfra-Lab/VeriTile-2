import bench.tilelang.examples.logexp.Kernels
import bench.examples.LogExp.RealCorrect

/-! LogExp on the shared TileLang executor (#2594). `Program.execCta` runs the
bound program's own statements: the serial loop, the scalar assignments, `T.exp2`,
`T.log2`, `T.if_then_else` and the global FP32 store. The two host constants are
symbolic reals here and rounded FP32 on device. Exact reals only; no FP claim. -/
namespace VeriTile.Bench.TileLang.Examples.LogExp
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.Examples.LogExp VeriTile.Bench.Examples.LogExp.Correct

noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 16000
set_option linter.unusedSimpArgs false

private def atIJ := [Index.atIndex (.ident `i), .atIndex (.ident `j)]
private def select (c a b : Value) : Value :=
  .call `T.if_then_else [.pos c, .pos a, .pos b]

private def logExp (x : Value) : Value :=
  let scale := Value.index `Consts [.atIndex (.integer 0)]
  let ln2 := Value.index `Consts [.atIndex (.integer 1)]
  let e := Value.call `T.exp2 [.pos (.binary .mul x scale)]
  .binary .mul (.call `T.log2 [.pos e]) ln2

def source (g : Bool) := if g then guarded else direct

/-- The body of the serial loop over `j`. -/
def code (g : Bool) : List Statement :=
  let x := Value.ident `x
  let a := Value.ident `abs_x
  let z := Value.decimal "0.0"
  let tail : List Statement := if g then [
    .assign (.variable `abs_x) (select (.binary .lt x z) (.neg x) x),
    .assign (.variable `simplify) (select (.binary .lt (.decimal "0.5") a)
      (.binary .le a (.decimal "80.0")) (.boolean Bool.false)),
    .assign (.variable `safe) (select (.ident `simplify) z x),
    .assign (.variable `fallback) (logExp (.ident `safe)),
    .assign (.index `Y atIJ) (select (.ident `simplify) x (.ident `fallback))]
    else [.assign (.index `Y atIJ) (logExp x)]
  .assign (.variable `x) (.index `X atIJ) :: tail

def loopOf (g : Bool) (B : Nat) : Statement := .loop [`j] `T.serial [.pos (.integer B)] (code g)

def bound (g : Bool) (M B : Nat) : Program :=
  let shape := Value.list [.integer M, .integer B]
  { direct with definition := .direct {
    name := if g then `log_exp_guarded else `log_exp
    params := [.required `X, .required `Consts]
    body := [
      .annotate `X shape (.ident `T.float32),
      .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
      .assign (.variable `Y) (.call `T.empty [.pos shape, .pos (.ident `T.float32)]),
      .kernel [.pos (.integer M), .keyword `threads (.integer 1)] [`i] [loopOf g B],
      .ret (.ident `Y)] } }

theorem specialization (g : Bool) (M B : Nat) :
    (source g).bind [(`M, .integer M), (`B, .integer B)] = .ok (bound g M B) := by
  cases g <;> rfl

theorem admitted (g : Bool) :
    (source g).accepted = Bool.true ∧ (source g).fastMath = some Bool.false := by
  cases g <;> decide +kernel

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK
  from VeriTile.TileLang.DSL.Accepted in
private theorem accepted_of_direct (p : Program) (name : Name) (params : List Parameter)
    (body : List Statement)
    (hmode : p.mode = .tileLang)
    (htma : p.tmaSourcesAccepted = Bool.true)
    (hnc : p.noncoherentLoadsAccepted = Bool.true)
    (hlay : p.layouts = [])
    (hjit : p.jit = some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) Bool.false])
    (hdef : p.definition = .direct ⟨name, params, body⟩)
    (hname : sourceIdentifier name = Bool.true)
    (hparams : parametersOK .tileLang params = Bool.true)
    (hdir : directOK .tileLang [] ⟨name, params, body⟩ = Bool.true) :
    p.accepted = Bool.true := by
  unfold Program.accepted
  rw [htma, hnc, hlay, hjit, hdef, hmode]
  simp only [Id.run, pure, List.map, List.all, List.any, Option.getD_some,
    Bool.and_true, Bool.true_and, Bool.not_false, hname, hparams, hdir]
  have hopt : optionsOK [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) Bool.false] = Bool.true := by
    decide
  have hnd : ([] : List Name).Nodup := List.nodup_nil
  simp only [hopt, hnd, decide_true, Bool.and_self, ↓reduceIte]
  rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK callAllowed Context Context.prelude
  from VeriTile.TileLang.DSL.Accepted in
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
theorem bound_accepted (g : Bool) (M B : Nat) : (bound g M B).accepted = Bool.true := by
  have hnc : (bound g M B).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang _ (by cases g <;> rfl)
  have htma : (bound g M B).tmaSourcesAccepted = Bool.true := by
    cases g <;> simp [Program.tmaSourcesAccepted, bound, loopOf, code, checkProcedure, hasCopy]
  have hX : sourceIdentifier `X = Bool.true := by decide
  have hC : sourceIdentifier `Consts = Bool.true := by decide
  have hY : sourceIdentifier `Y = Bool.true := by decide
  have hF : sourceValueName `T.float32 = Bool.true := by decide
  have hE : callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer M, .integer B]), .pos (.ident `T.float32)] = Bool.true := by
    with_unfolding_all rfl
  cases g <;>
  refine accepted_of_direct _ _ _ _ rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_ <;>
  simp only [directOK, launchOK, statementOK, topAllocationOK, staticOK, valueOK, argOK, indexOK,
    placeOK, callsEmpty, argCallsEmpty, indexCallsEmpty, stmtCallsEmpty, assignedNames,
    loopOf, code, atIJ, logExp, select, ↓reduceIte, Bool.false_eq_true,
    List.attach, List.attachWith, List.pmap, List.all, List.any, List.takeWhile, List.drop,
    List.length, List.filterMap, List.flatMap, List.map, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, Id.run, pure, bind, Option.bind, Bool.and_true, Bool.true_and, Bool.or_false,
    Bool.false_or, Bool.not_false, hX, hC, hY, hF, hE]
  all_goals with_unfolding_all rfl


/-! ## Launch, addresses and buffer separation -/

/-- Global address of buffer `name` at element `off` on rank 0. -/
def addr (name : Name) (off : Nat := 0) : Addr := ⟨.global 0, ⟨name.toString⟩, off⟩

/-- The three tensors in parameter and creation order. -/
def tensorsOf (M B : Nat) : List (Name × Expr.Scalar) :=
  [(`X, .region ⟨addr `X, [⟨M, B⟩, ⟨B, 1⟩], .fp32, Bool.false⟩),
   (`Consts, .region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩),
   (`Y, .region ⟨addr `Y, [⟨M, B⟩, ⟨B, 1⟩], .fp32, Bool.false⟩)]

private theorem bound_context (g : Bool) (M B : Nat) :
    (bound g M B).kernelContext = .ok ⟨[.integer M], [`i], [.integer 1, .integer 1, .integer 1]⟩ := by
  cases g <;> with_unfolding_all rfl

private theorem bound_allocations (g : Bool) (M B : Nat) : (bound g M B).allocations = .ok [] := by
  cases g <;> with_unfolding_all rfl

open private tensorsAt from VeriTile.TileLang.Exec.Cta in
theorem prepare_bound (g : Bool) (M B : Nat) (hM : 0 < M ∧ M ≤ 2^31) :
    Exec.prepare (bound g M B) 0 = .ok ⟨[M], [`i], tensorsOf M B, [], [loopOf g B]⟩ := by
  unfold Exec.prepare
  rw [bound_accepted, bound_context, bound_allocations]
  have h1 : decide (0 < M) = Bool.true := decide_eq_true hM.1
  have h2 : decide (M ≤ 2^31) = Bool.true := decide_eq_true hM.2
  have h3 : 0 < M ∧ M ≤ 2147483648 := ⟨hM.1, by simpa using hM.2⟩
  have hn : (`Consts == `X) = Bool.false := rfl
  have hcb : ∀ g', Scale.checkArmBindings [`X, `Consts, `Y, `i] [loopOf g' B] = .ok () := by
    intro g'; cases g' <;> exact Scale.checkArmBindings_of_noBranchPlainBinds _ rfl
  cases g <;> simp (config := {decide := Bool.true}) [bound, h1, h2, h3, tensorsAt, Exec.region,
    Expr.denseAxes, Params.preludeOf, Params.readPrelude, tensorsOf, addr, List.lookup, hn, hcb,
    List.mapM, List.mapM.loop, bind, pure, Except.bind, Except.pure]


private theorem toStringWithSep_str_cases (sep : String) (esc : Bool) (s : String)
    (tok : String → Bool) :
    Lean.Name.toStringWithSep sep esc (Lean.Name.str .anonymous s) tok = s ∨
      Lean.Name.toStringWithSep sep esc (Lean.Name.str .anonymous s) tok =
        Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString := by
  cases esc
  · left; rfl
  · change (Lean.Name.escapePart s (tok s)).getD s = s ∨
        (Lean.Name.escapePart s (tok s)).getD s =
          Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString
    unfold Lean.Name.escapePart
    split
    · split
      · exact Or.inl rfl
      · split
        · exact Or.inl rfl
        · exact Or.inr rfl
    · exact Or.inr rfl

private theorem simpleName_toString (s : String) :
    (Lean.Name.str .anonymous s).toString = s ∨
      (Lean.Name.str .anonymous s).toString =
        Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString :=
  toStringWithSep_str_cases "." _ s (fun _ => Bool.false)

theorem name_toString_ne {s₁ s₂ : String}
    (h1 : s₁ ≠ s₂)
    (h2 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂)
    (h4 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
          Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString) :
    (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString := by
  rcases simpleName_toString s₁ with hs₁ | hs₁ <;>
  rcases simpleName_toString s₂ with hs₂ | hs₂ <;>
  rw [hs₁, hs₂]
  · exact h1
  · exact h2
  · exact h3
  · exact h4

local macro "name_ne" : tactic =>
  `(tactic| exact name_toString_ne (by decide) (by decide) (by decide) (by decide))

theorem addr_ne_of_region {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : addr a i ≠ addr b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

theorem addr_ne_of_offset {a : Name} {i j : Nat} (h : i ≠ j) : addr a i ≠ addr a j :=
  fun heq => h (congrArg Addr.offset heq)

private theorem putCell_cell_ne (σ : DistState) (p q : Addr) (c : MemCell) (h : q ≠ p) :
    (σ.putCell p c).cell q = σ.cell q := by simp [DistState.putCell, Function.update_of_ne h]

/-! ## Expression and statement steps -/

private theorem ofSci_0_0 : (OfScientific.ofScientific 0 Bool.true 1 : ℝ) = 0 := by norm_num
private theorem ofSci_0_5 : (OfScientific.ofScientific 5 Bool.true 1 : ℝ) = (1 / 2 : ℝ) := by norm_num
private theorem ofSci_80_0 : (OfScientific.ofScientific 800 Bool.true 1 : ℝ) = 80 := by norm_num

private theorem select_1d (base : Addr) (n : Nat) (dt : TileDType) (j : Fin n) :
    Expr.Region.select { base := base, axes := [⟨n, 1⟩], dtype := dt } [.point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + j.val }, axes := [], dtype := dt } := by
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hj0, hjn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]


private theorem select_2d_point (base : Addr) (m n : Nat) (r : Fin m) (j : Fin n) :
    Expr.Region.select { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }
      [.point (r.val : Int), .point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + r.val * n + j.val },
            axes := [], dtype := .fp32 } := by
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hr0, hrm, hj0, hjn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true,
    ↓reduceIte, bind, pure, Except.bind, Except.pure]


section ExprEvalHelpers
open private lookupView read assign binary floatBinary unary negate floats from VeriTile.TileLang.DSL.Expr

private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ⟨{ DistState.single default with cell := fun _ => v }, [], [], some (.real R)⟩
    { base := addr `X 0, axes := [], dtype := .fp32 }

private theorem eval_ident (f : Expr.Frame) (n : Name) (v : Expr.Scalar)
    (h : f.names.lookup n = some v) : Expr.eval f (.ident n) = .ok v := by
  simp [Expr.eval, h, pure, Except.pure]

private theorem eval_int (f : Expr.Frame) (n : Nat) (h : n < 2 ^ 31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  have hlt : n < 2147483648 := by omega
  simp [Expr.eval, hlt, pure, Except.pure, bind, Except.bind]

private theorem eval_bool (f : Expr.Frame) (b : Bool) :
    Expr.eval f (.boolean b) = .ok (.boolean b) := by
  simp [Expr.eval, pure, Except.pure]

private theorem eval_index1_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (base : Addr) (n : Nat)
    (idxExpr : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + j.val } = .of .fp32 (some v)) :
    Expr.eval f (.index buf [.atIndex idxExpr]) = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hc; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hread : Expr.eval ⟨mem, names, fixed, some (.real R)⟩ (.index buf [.atIndex idxExpr]) =
      readFpCell R (mem.cell { base with offset := base.offset + j.val }) := by
    rw [Expr.eval, hlk, hsub]
    simp only [bind, Except.bind, select_1d base n .fp32 j]
    with_unfolding_all rfl
  rw [hread, hc]
  with_unfolding_all rfl

private theorem eval_fp32_mul (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .mul x y) = .ok (.float .fp32 (some (a * b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_exp2 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a))) :
    Expr.eval f (.call `T.exp2 [.pos x]) = .ok (.float .fp32 (some (Real.exp (a * Real.log 2)))) := by
  rw [Expr.eval, hx]
  simp only [bind, Except.bind, unary, floats, hfl]
  with_unfolding_all rfl

private theorem eval_fp32_log2 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a))) :
    Expr.eval f (.call `T.log2 [.pos x]) = .ok (.float .fp32 (some (Real.log a / Real.log 2))) := by
  rw [Expr.eval, hx]
  simp only [bind, Except.bind, unary, floats, hfl]
  with_unfolding_all rfl

private theorem eval_fp32_neg_ident (f : Expr.Frame) (nm : Name) (a : ℝ)
    (hx : Expr.eval f (.ident nm) = .ok (.float .fp32 (some a))) :
    Expr.eval f (.neg (.ident nm)) = .ok (.float .fp32 (some (-a))) := by
  rw [Expr.eval, hx]
  · with_unfolding_all rfl
  · intro d h; cases h

private theorem eval_fp32_cmp_le_dec (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ) (s : String) (b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hs : Expr.eval f (.decimal s) = .ok (.float .real (some b))) :
    Expr.eval f (.binary .le x (.decimal s)) = .ok (.boolean (!@decide (b < a) (Classical.propDecidable _))) := by
  rw [Expr.eval, hx, hs, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .le (.float .fp32 (some a)) (.float .real (some b)) =
        .ok (.boolean (!((Expr.Floats.real R).lt (some b) (some a)))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp only [Expr.Floats.real]
    by_cases h : b < a
    · have hw : (↑b : WithBot ℝ) < (↑a : WithBot ℝ) := WithBot.coe_lt_coe.mpr h
      change Except.ok (Expr.Scalar.boolean (!decide ((↑b : WithBot ℝ) < (↑a : WithBot ℝ)))) = _
      simp [h, hw]
    · have hw : ¬ ((↑b : WithBot ℝ) < (↑a : WithBot ℝ)) := fun hc => h (WithBot.coe_lt_coe.mp hc)
      change Except.ok (Expr.Scalar.boolean (!decide ((↑b : WithBot ℝ) < (↑a : WithBot ℝ)))) = _
      simp [h, hw]
  all_goals intro h; cases h

private theorem eval_fp32_cmp_lt_dec (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ) (s : String) (b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hs : Expr.eval f (.decimal s) = .ok (.float .real (some b))) :
    Expr.eval f (.binary .lt x (.decimal s)) = .ok (.boolean (@decide (a < b) (Classical.propDecidable _))) := by
  rw [Expr.eval, hx, hs, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .lt (.float .fp32 (some a)) (.float .real (some b)) =
        .ok (.boolean ((Expr.Floats.real R).lt (some a) (some b))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp only [Expr.Floats.real]
    by_cases h : a < b
    · have hw : (↑a : WithBot ℝ) < (↑b : WithBot ℝ) := WithBot.coe_lt_coe.mpr h
      change Except.ok (Expr.Scalar.boolean (decide ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)))) = _
      simp [h, hw]
    · have hw : ¬ ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)) := fun hc => h (WithBot.coe_lt_coe.mp hc)
      change Except.ok (Expr.Scalar.boolean (decide ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)))) = _
      simp [h, hw]
  all_goals intro h; cases h

private theorem eval_dec_cmp_lt_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (s : String) (a : ℝ) (x : Value) (b : ℝ)
    (hs : Expr.eval f (.decimal s) = .ok (.float .real (some a)))
    (hx : Expr.eval f x = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .lt (.decimal s) x) = .ok (.boolean (@decide (a < b) (Classical.propDecidable _))) := by
  rw [Expr.eval, hs, hx, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .lt (.float .real (some a)) (.float .fp32 (some b)) =
        .ok (.boolean ((Expr.Floats.real R).lt (some a) (some b))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp only [Expr.Floats.real]
    by_cases h : a < b
    · have hw : (↑a : WithBot ℝ) < (↑b : WithBot ℝ) := WithBot.coe_lt_coe.mpr h
      change Except.ok (Expr.Scalar.boolean (decide ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)))) = _
      simp [h, hw]
    · have hw : ¬ ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)) := fun hc => h (WithBot.coe_lt_coe.mp hc)
      change Except.ok (Expr.Scalar.boolean (decide ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)))) = _
      simp [h, hw]
  all_goals intro h; cases h

private theorem eval_if_then_else (f : Expr.Frame) (c y n : Value) (b : Bool)
    (hc : Expr.eval f c = .ok (.boolean b)) :
    Expr.eval f (.call `T.if_then_else [.pos c, .pos y, .pos n]) =
      if b then Expr.eval f y else Expr.eval f n := by
  rw [Expr.eval, hc]; cases b <;> rfl

private theorem eval_dec_0_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.0") = .ok (.float .real (some 0)) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 0 Bool.true 1 : ℝ))) = _
  rw [ofSci_0_0]

private theorem eval_dec_0_5 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.5") = .ok (.float .real (some (1 / 2 : ℝ))) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 5 Bool.true 1 : ℝ))) = _
  rw [ofSci_0_5]

private theorem eval_dec_80_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "80.0") = .ok (.float .real (some 80)) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 800 Bool.true 1 : ℝ))) = _
  rw [ofSci_80_0]

private theorem step_assign_var_fresh (f : Expr.Frame) (id : Name) (rhs : Value) (v : Expr.Scalar)
    (hfresh : id ∉ f.fixed) (hnone : f.names.lookup id = none)
    (hrhs : Expr.eval f rhs = .ok v)
    (hnotReg : ∀ r, v ≠ .region r) :
    let v' := match v with | .float .real x => .float .fp32 x | w => w
    Expr.step f (.assign (.variable id) rhs) = .ok { f with names := (id, v') :: f.names } := by
  intro v'
  rw [Expr.step, hrhs]
  simp only [bind, Except.bind, assign, hfresh, hnone, ↓reduceIte]
  cases v with
  | region r => exact absurd rfl (hnotReg r)
  | integer _ => rfl
  | int64 _ => rfl
  | boolean _ => rfl
  | «float» d x => cases d <;> rfl

private theorem eval_index2 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (base : Addr) (m n : Nat) (rExpr jExpr : Value) (r : Fin m) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }))
    (hr : Expr.eval f rExpr = .ok (.integer r.val))
    (hj : Expr.eval f jExpr = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + r.val * n + j.val } = .of .fp32 (some v)) :
    Expr.eval f (.index buf [.atIndex rExpr, .atIndex jExpr]) = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hc
  subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex rExpr, .atIndex jExpr] =
      .ok [.point (r.val : Int), .point (j.val : Int)] := by
    simp [Expr.subscripts, hr, hj, bind, pure, Except.bind, Except.pure]
    rfl
  have hread : Expr.eval ⟨mem, names, fixed, some (.real R)⟩
      (.index buf [.atIndex rExpr, .atIndex jExpr]) =
      readFpCell R (mem.cell { base with offset := base.offset + r.val * n + j.val }) := by
    rw [Expr.eval, hlk, hsub]
    simp only [bind, Except.bind, select_2d_point base m n r j]
    with_unfolding_all rfl
  rw [hread, hc]
  with_unfolding_all rfl

private theorem step_store2_global (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (m n : Nat) (rExpr jExpr rhs : Value) (r : Fin m) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := addr buf 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }))
    (hr : Expr.eval f rExpr = .ok (.integer r.val))
    (hj : Expr.eval f jExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex rExpr, .atIndex jExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (addr buf (r.val * n + j.val)) (Expr.storeCell R (.global 0) .fp32 .fp32 (some v)) } := by
  have hlk : lookupView f buf =
      .ok { base := addr buf 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts f [.atIndex rExpr, .atIndex jExpr] =
      .ok [.point (r.val : Int), .point (j.val : Int)] := by
    simp [Expr.subscripts, hr, hj, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_2d_point (addr buf 0) m n r j
  simp only [Expr.step, hrhs, assign, hlk, hsub, hsel, floats, hfl,
    List.isEmpty_nil, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  simp only [addr, Nat.zero_add]
  with_unfolding_all rfl

end ExprEvalHelpers

/-! ## Loop body -/

/-- The statement context of `Program.execCta` for row `i`. -/
abbrev ctxOf (R : RoundingModel) (i : Nat) : Exec.Context :=
  ⟨.tileLang, R, Ops.supportConservative, [], ⟨0, [i]⟩, fun n => n.toString, []⟩

/-- The frame in which the launch body starts. -/
def frame0 (R : RoundingModel) (M B i : Nat) (s : DistState) : Expr.Frame :=
  ⟨s, (`i, .integer i) :: tensorsOf M B, [`X, `Consts, `Y, `i], some (.real R)⟩

/-- Iteration `k` of the serial loop, with memory `σ`. -/
def iterFrame (R : RoundingModel) (M B i k : Nat) (σ : DistState) : Expr.Frame :=
  ⟨σ, (`j, .integer k) :: (`i, .integer i) :: tensorsOf M B, [`j, `X, `Consts, `Y, `i], some (.real R)⟩

/-- One output cell as a real number for host constants `c₀` and `c₁`. -/
def cellValue (g : Bool) (c₀ c₁ x : ℝ) : ℝ :=
  let a := if x < 0 then -x else x
  if g = Bool.true ∧ 1 / 2 < a ∧ ¬ 80 < a then x else x * c₀ * c₁

theorem cellValue_eq (g : Bool) {c₀ c₁ : ℝ} (h : c₀ * c₁ = 1) (x : ℝ) :
    cellValue g c₀ c₁ x = x := by
  unfold cellValue
  split_ifs <;> simp [mul_assoc, h]

theorem logExp_real (s c₀ c₁ : ℝ) :
    Real.log (Real.exp (s * c₀ * Real.log 2)) / Real.log 2 * c₁ = s * c₀ * c₁ := by
  have h : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  rw [Real.log_exp]
  field_simp

private theorem execStmt_assign_nil (R : RoundingModel) (i : Nat) (f : Expr.Frame) (dst : Place) (v : Value) :
    Exec.execStmt (ctxOf R i) f (.assign dst v) = Expr.step f (.assign dst v) := by
  rw [Exec.execStmt_assign]
  cases dst <;> cases v <;> rfl

private theorem storeCell_fp32 (R : RoundingModel) (v : ℝ) :
    Expr.storeCell R (.global 0) .fp32 .fp32 (some v) = .of .fp32 (some (R.round .fp32 v)) := rfl

/-- `logExp (.ident n)` in frame `f`, given the value of `n` and both constants. -/
private theorem eval_logExp (R : RoundingModel) (f : Expr.Frame) (hfl : f.floats = some (.real R))
    (n : Name) (v c₀ c₁ : ℝ)
    (hn : Expr.eval f (.ident n) = .ok (.float .fp32 (some v)))
    (hC : f.names.lookup `Consts = some (.region ⟨addr `Consts, [⟨2, 1⟩], .fp32, Bool.false⟩))
    (hc₀ : f.memory.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : f.memory.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    Expr.eval f (logExp (.ident n)) = .ok (.float .fp32 (some (v * c₀ * c₁))) := by
  have h0 := eval_index1_fp32 f R hfl `Consts (addr `Consts 0) 2 (.integer 0) ⟨0, by decide⟩ c₀ hC
    (eval_int f 0 (by decide)) (by simpa [addr] using hc₀)
  have h1 := eval_index1_fp32 f R hfl `Consts (addr `Consts 0) 2 (.integer 1) ⟨1, by decide⟩ c₁ hC
    (eval_int f 1 (by decide)) (by simpa [addr] using hc₁)
  have hm := eval_fp32_mul f R hfl _ _ v c₀ hn h0
  have he := eval_fp32_exp2 f R hfl _ _ hm
  have hl := eval_fp32_log2 f R hfl _ _ he
  have hr := eval_fp32_mul f R hfl _ _ _ _ hl h1
  rw [logExp_real] at hr
  exact hr

private theorem body_direct (R : RoundingModel) (M B i k : Nat) (σ : DistState) (x c₀ c₁ : ℝ)
    (hi : i < M) (hk : k < B)
    (hx : σ.cell (addr `X (i * B + k)) = .of .fp32 (some x))
    (hc₀ : σ.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : σ.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ after, Exec.execStmts (ctxOf R i) (iterFrame R M B i k σ) (code Bool.false) = .ok after ∧
      after.memory = σ.putCell (addr `Y (i * B + k))
        (.of .fp32 (some (R.round .fp32 (cellValue Bool.false c₀ c₁ x)))) := by
  let f0 := iterFrame R M B i k σ
  have hxv : Expr.eval f0 (.index `X atIJ) = .ok (.float .fp32 (some x)) :=
    eval_index2 f0 R rfl `X (addr `X 0) M B (.ident `i) (.ident `j) ⟨i, hi⟩ ⟨k, hk⟩ x rfl
      (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (by simpa [addr, f0, iterFrame] using hx)
  have h1 := step_assign_var_fresh f0 `x _ _ (by simp (config := {decide := Bool.true}) [f0, iterFrame]) rfl hxv (fun r h => by cases h)
  let f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some x)) :: f0.names }
  have hrhs := eval_logExp R f1 rfl `x x c₀ c₁ (eval_ident _ _ _ rfl) rfl hc₀ hc₁
  have h2 := step_store2_global f1 R rfl `Y M B (.ident `i) (.ident `j) _ ⟨i, hi⟩ ⟨k, hk⟩ _ rfl
    (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) hrhs
  simp only at h1
  let m' := f1.memory.putCell (addr `Y (i * B + k))
    (Expr.storeCell R (.global 0) .fp32 .fp32 (some (x * c₀ * c₁)))
  have hrun : Exec.execStmts (ctxOf R i) f0 (code Bool.false) = .ok { f1 with memory := m' } := by
    rw [Exec.execStmts_fold]
    simp only [code, Bool.false_eq_true, ↓reduceIte, List.foldlM_cons, List.foldlM_nil, execStmt_assign_nil]
    rw [h1]
    simp only [bind, Except.bind]
    erw [h2]
    rfl
  refine ⟨_, hrun, ?_⟩
  simp [m', cellValue, storeCell_fp32, f1, f0, iterFrame]

private theorem body_guarded (R : RoundingModel) (M B i k : Nat) (σ : DistState) (x c₀ c₁ : ℝ)
    (hi : i < M) (hk : k < B)
    (hx : σ.cell (addr `X (i * B + k)) = .of .fp32 (some x))
    (hc₀ : σ.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : σ.cell (addr `Consts 1) = .of .fp32 (some c₁)) :
    ∃ after, Exec.execStmts (ctxOf R i) (iterFrame R M B i k σ) (code Bool.true) = .ok after ∧
      after.memory = σ.putCell (addr `Y (i * B + k))
        (.of .fp32 (some (R.round .fp32 (cellValue Bool.true c₀ c₁ x)))) := by
  let f0 := iterFrame R M B i k σ
  have hxv : Expr.eval f0 (.index `X atIJ) = .ok (.float .fp32 (some x)) :=
    eval_index2 f0 R rfl `X (addr `X 0) M B (.ident `i) (.ident `j) ⟨i, hi⟩ ⟨k, hk⟩ x rfl
      (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) (by simpa [addr, f0, iterFrame] using hx)
  have h1 := step_assign_var_fresh f0 `x _ _
    (by simp (config := {decide := Bool.true}) [f0, iterFrame]) rfl hxv (fun r h => by cases h)
  simp only at h1
  -- abs_x
  let f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some x)) :: f0.names }
  let a := if x < 0 then -x else x
  have hxe1 : Expr.eval f1 (.ident `x) = .ok (.float .fp32 (some x)) := eval_ident _ _ _ rfl
  have habs : Expr.eval f1 (select (.binary .lt (.ident `x) (.decimal "0.0")) (.neg (.ident `x)) (.ident `x)) =
      .ok (.float .fp32 (some a)) := by
    unfold select
    rw [eval_if_then_else f1 _ _ _ _
      (eval_fp32_cmp_lt_dec f1 R rfl (.ident `x) x "0.0" 0 hxe1 (eval_dec_0_0 f1 R rfl))]
    by_cases h : x < 0
    · simp only [h, decide_true, ↓reduceIte, a]
      exact eval_fp32_neg_ident f1 `x x hxe1
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte, a]
      exact hxe1
  have h2 := step_assign_var_fresh f1 `abs_x _ _
    (by simp (config := {decide := Bool.true}) [f1, f0, iterFrame]) rfl habs (fun r h => by cases h)
  simp only at h2
  -- simplify
  let f2 : Expr.Frame := { f1 with names := (`abs_x, .float .fp32 (some a)) :: f1.names }
  have ha2 : Expr.eval f2 (.ident `abs_x) = .ok (.float .fp32 (some a)) := eval_ident _ _ _ rfl
  generalize hsb : (decide (1 / 2 < a ∧ ¬ 80 < a) : Bool) = sb
  have hsimp : Expr.eval f2 (select (.binary .lt (.decimal "0.5") (.ident `abs_x))
      (.binary .le (.ident `abs_x) (.decimal "80.0")) (.boolean Bool.false)) = .ok (.boolean sb) := by
    unfold select
    rw [eval_if_then_else f2 _ _ _ _
      (eval_dec_cmp_lt_fp32 f2 R rfl "0.5" (1 / 2) (.ident `abs_x) a (eval_dec_0_5 f2 R rfl) ha2)]
    have hle := eval_fp32_cmp_le_dec f2 R rfl (.ident `abs_x) a "80.0" 80 ha2 (eval_dec_80_0 f2 R rfl)
    subst hsb
    by_cases p : (2:ℝ)⁻¹ < a <;> by_cases q : (80:ℝ) < a <;> simp [one_div, p, q, hle, eval_bool]
  have h3 := step_assign_var_fresh f2 `simplify _ _
    (by simp (config := {decide := Bool.true}) [f2, f1, f0, iterFrame]) rfl hsimp (fun r h => by cases h)
  simp only at h3
  let f3 : Expr.Frame := { f2 with names := (`simplify, .boolean sb) :: f2.names }
  have hs3 : Expr.eval f3 (.ident `simplify) = .ok (.boolean sb) := eval_ident _ _ _ rfl
  have hx3 : Expr.eval f3 (.ident `x) = .ok (.float .fp32 (some x)) := eval_ident _ _ _ rfl
  -- safe, fallback and the store
  let sv : ℝ := if sb then 0 else x
  have hsafe : Expr.step f3 (.assign (.variable `safe) (select (.ident `simplify) (.decimal "0.0") (.ident `x))) =
      .ok { f3 with names := (`safe, .float .fp32 (some sv)) :: f3.names } := by
    have hfr : `safe ∉ f3.fixed := by simp (config := {decide := Bool.true}) [f3, f2, f1, f0, iterFrame]
    cases sb
    · have he : Expr.eval f3 (select (.ident `simplify) (.decimal "0.0") (.ident `x)) =
          .ok (.float .fp32 (some x)) := by
        unfold select; rw [eval_if_then_else f3 _ _ _ _ hs3]; exact hx3
      exact step_assign_var_fresh f3 `safe _ _ hfr rfl he (fun r h => by cases h)
    · have he : Expr.eval f3 (select (.ident `simplify) (.decimal "0.0") (.ident `x)) =
          .ok (.float .real (some 0)) := by
        unfold select; rw [eval_if_then_else f3 _ _ _ _ hs3]; exact eval_dec_0_0 f3 R rfl
      exact step_assign_var_fresh f3 `safe _ _ hfr rfl he (fun r h => by cases h)
  let f4 : Expr.Frame := { f3 with names := (`safe, .float .fp32 (some sv)) :: f3.names }
  have hfb := eval_logExp R f4 rfl `safe sv c₀ c₁ (eval_ident _ _ _ rfl) rfl hc₀ hc₁
  have h5 := step_assign_var_fresh f4 `fallback _ _
    (by simp (config := {decide := Bool.true}) [f4, f3, f2, f1, f0, iterFrame]) rfl hfb (fun r h => by cases h)
  simp only at h5
  let f5 : Expr.Frame := { f4 with names := (`fallback, .float .fp32 (some (sv * c₀ * c₁))) :: f4.names }
  let yv : ℝ := if sb then x else sv * c₀ * c₁
  have hy : Expr.eval f5 (select (.ident `simplify) (.ident `x) (.ident `fallback)) =
      .ok (.float .fp32 (some yv)) := by
    unfold select
    rw [eval_if_then_else f5 _ _ _ _ (eval_ident _ _ _ rfl)]
    cases sb
    · exact eval_ident _ _ _ rfl
    · exact eval_ident _ _ _ rfl
  have h6 := step_store2_global f5 R rfl `Y M B (.ident `i) (.ident `j) _ ⟨i, hi⟩ ⟨k, hk⟩ _ rfl
    (eval_ident _ _ _ rfl) (eval_ident _ _ _ rfl) hy
  let m' := f5.memory.putCell (addr `Y (i * B + k))
    (Expr.storeCell R (.global 0) .fp32 .fp32 (some yv))
  have hrun : Exec.execStmts (ctxOf R i) f0 (code Bool.true) = .ok { f5 with memory := m' } := by
    rw [Exec.execStmts_fold]
    simp only [code, ↓reduceIte, List.foldlM_cons, List.foldlM_nil, execStmt_assign_nil]
    rw [h1]
    simp only [bind, Except.bind]
    erw [h2]
    simp only [bind, Except.bind]
    erw [h3]
    simp only [bind, Except.bind]
    erw [hsafe]
    simp only [bind, Except.bind]
    erw [h5]
    simp only [bind, Except.bind]
    erw [h6]
    rfl
  refine ⟨_, hrun, ?_⟩
  have hv : yv = cellValue Bool.true c₀ c₁ x := by
    simp only [yv, sv, cellValue]
    subst hsb
    by_cases p : (2:ℝ)⁻¹ < a <;> by_cases q : (80:ℝ) < a <;> simp [one_div, p, q, a]
  simp [m', hv, storeCell_fp32, f5, f4, f3, f2, f1, f0, iterFrame]

/-! ## Serial loop and launch -/

open private runSerial intBound from VeriTile.TileLang.Exec.Stmt in
private theorem serial_run (body : Expr.Frame → Except String Expr.Frame) (f : Expr.Frame)
    (B : Nat) (code : List Statement) (hB : B < 2^31) (hj : `j ∉ f.fixed) :
    Exec.runLoop body f ⟨.serial, [⟨`j, .integer 0, .integer B, .integer 1⟩], code⟩ =
      (List.range B).foldlM (fun acc (k : Nat) => Exec.iteration body acc [(`j, .integer k)]) f := by
  have hB' : B < 2147483648 := by simpa using hB
  simp [Exec.runLoop, runSerial, intBound, Expr.eval, hj, hB', bind, pure, Except.bind, Except.pure]

private theorem loopForm_loopOf (g : Bool) (B : Nat) :
    (loopOf g B).loopForm = .ok ⟨.serial, [⟨`j, .integer 0, .integer B, .integer 1⟩], code g⟩ := by
  cases g <;> with_unfolding_all rfl

private theorem loop_run (g : Bool) (R : RoundingModel) (M B i : Nat) (c₀ c₁ : ℝ)
    (xs : Fin B → ℝ) (s : DistState) (hi : i < M)
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁))
    (hx : ∀ j : Fin B, s.cell (addr `X (i * B + j)) = .of .fp32 (some (xs j))) :
    ∀ k, k ≤ B → ∃ σ, (List.range k).foldlM (fun acc (k : Nat) =>
        Exec.iteration (Exec.execStmts (ctxOf R i) · (code g)) acc [(`j, .integer k)])
        (frame0 R M B i s) = .ok { frame0 R M B i s with memory := σ } ∧
      (∀ j : Fin B, j.val < k →
        σ.cell (addr `Y (i * B + j)) = .of .fp32 (some (R.round .fp32 (cellValue g c₀ c₁ (xs j))))) ∧
      (∀ a, (∀ j : Fin B, j.val < k → a ≠ addr `Y (i * B + j)) → σ.cell a = s.cell a) := by
  intro k
  induction k with
  | zero => intro _; exact ⟨s, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σ, hrun, hdone, hframe⟩ := ih (Nat.le_of_succ_le hk)
    let jk : Fin B := ⟨k, hk⟩
    have hYX : ∀ j : Fin B, j.val < k → addr `X (i * B + k) ≠ addr `Y (i * B + j) :=
      fun _ _ => addr_ne_of_region (by name_ne)
    have hYC : ∀ (o : Nat) (j : Fin B), j.val < k → addr `Consts o ≠ addr `Y (i * B + j) :=
      fun _ _ _ => addr_ne_of_region (by name_ne)
    have hxk : σ.cell (addr `X (i * B + k)) = .of .fp32 (some (xs jk)) := by
      rw [hframe _ (hYX)]; exact hx jk
    have hc₀' : σ.cell (addr `Consts 0) = .of .fp32 (some c₀) := by rw [hframe _ (hYC 0)]; exact hc₀
    have hc₁' : σ.cell (addr `Consts 1) = .of .fp32 (some c₁) := by rw [hframe _ (hYC 1)]; exact hc₁
    obtain ⟨after, hbody, hmem⟩ : ∃ after, Exec.execStmts (ctxOf R i) (iterFrame R M B i k σ) (code g) = .ok after ∧
        after.memory = σ.putCell (addr `Y (i * B + k))
          (.of .fp32 (some (R.round .fp32 (cellValue g c₀ c₁ (xs jk))))) := by
      cases g
      · exact body_direct R M B i k σ (xs jk) c₀ c₁ hi hk hxk hc₀' hc₁'
      · exact body_guarded R M B i k σ (xs jk) c₀ c₁ hi hk hxk hc₀' hc₁'
    refine ⟨σ.putCell (addr `Y (i * B + k)) (.of .fp32 (some (R.round .fp32 (cellValue g c₀ c₁ (xs jk))))),
      ?_, ?_, ?_⟩
    · rw [List.range_succ, List.foldlM_append, hrun]
      simp only [List.foldlM_cons, List.foldlM_nil, bind, Except.bind]
      unfold Exec.iteration
      beta_reduce
      erw [hbody]
      simp [bind, Except.bind, pure, Except.pure, hmem]
    · intro j hj
      by_cases h : j.val = k
      · have hj' : j = jk := Fin.ext h
        rw [hj']
        simp [jk, DistState.putCell]
      · have hlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) h
        rw [putCell_cell_ne _ _ _ _ (addr_ne_of_offset (by omega)), hdone j hlt]
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jk (Nat.lt_succ_self k)),
        hframe a (fun j hj => ha j (Nat.lt_succ_of_lt hj))]

private theorem bound_mode (g : Bool) (M B : Nat) : (bound g M B).mode = .tileLang := by
  cases g <;> rfl

/-! ## Results -/

open private runCta from VeriTile.TileLang.Exec.Cta in
/-- Row `i` on the shared executor. Each output cell holds the stored value of
`cellValue`, and no other cell changes. -/
theorem tilelang_row (g : Bool) (R : RoundingModel) (M B i : Nat) (c₀ c₁ : ℝ) (xs : Fin B → ℝ)
    (s : DistState) (hv : i < M ∧ M ≤ 2^31 ∧ B < 2^31) (hr : 0 < s.numRanks)
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some c₀))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁))
    (hx : ∀ j : Fin B, s.cell (addr `X (i * B + j)) = .of .fp32 (some (xs j))) :
    ∃ t, (bound g M B).execCta R Ops.supportConservative ⟨0, [i]⟩ s = .ok t ∧
      (∀ j : Fin B, t.cell (addr `Y (i * B + j)) =
        .of .fp32 (some (R.round .fp32 (cellValue g c₀ c₁ (xs j))))) ∧
      (∀ a, (∀ j : Fin B, a ≠ addr `Y (i * B + j)) → t.cell a = s.cell a) := by
  obtain ⟨hi, hM, hB⟩ := hv
  obtain ⟨σ, hrun, hdone, hframe⟩ := loop_run g R M B i c₀ c₁ xs s hi hc₀ hc₁ hx B le_rfl
  refine ⟨σ, ?_, fun j => hdone j j.isLt, fun a ha => hframe a (fun j _ => ha j)⟩
  have hloop : Exec.execStmt (ctxOf R i) (frame0 R M B i s) (loopOf g B) =
      .ok { frame0 R M B i s with memory := σ } := by
    unfold loopOf
    rw [Exec.execStmt_loopForm]
    have hlf : (Statement.loop [`j] `T.serial [.pos (.integer B)] (code g)).loopForm =
        .ok ⟨.serial, [⟨`j, .integer 0, .integer B, .integer 1⟩], code g⟩ := loopForm_loopOf g B
    rw [hlf]
    simp only [bind, Except.bind]
    rw [serial_run _ _ B _ hB (by simp (config := {decide := Bool.true}) [frame0]), hrun]
  unfold Program.execCta
  rw [prepare_bound g M B ⟨by omega, hM⟩, bound_mode]
  simp [runCta, hr, hi, Exec.execStmts_cons, Exec.execStmts_nil, bind, pure, Except.bind,
    Except.pure]
  erw [hloop]

/-- With exact base-conversion constants, every cell stores its input. -/
theorem tilelang_row_identity (g : Bool) (R : RoundingModel) (M B i : Nat) (xs : Fin B → ℝ)
    (s : DistState) (hv : i < M ∧ M ≤ 2^31 ∧ B < 2^31) (hr : 0 < s.numRanks)
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some (1 / Real.log 2)))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some (Real.log 2)))
    (hx : ∀ j : Fin B, s.cell (addr `X (i * B + j)) = .of .fp32 (some (xs j))) :
    ∃ t, (bound g M B).execCta R Ops.supportConservative ⟨0, [i]⟩ s = .ok t ∧
      (∀ j : Fin B, t.cell (addr `Y (i * B + j)) = .of .fp32 (some (R.round .fp32 (xs j)))) ∧
      (∀ a, (∀ j : Fin B, a ≠ addr `Y (i * B + j)) → t.cell a = s.cell a) := by
  have h : 1 / Real.log 2 * Real.log 2 = 1 :=
    one_div_mul_cancel (Real.log_pos (by norm_num)).ne'
  obtain ⟨t, ht, hout, hfr⟩ := tilelang_row g R M B i _ _ xs s hv hr hc₀ hc₁ hx
  exact ⟨t, ht, fun j => by rw [hout j, cellValue_eq g h], hfr⟩

/-- Every output cell agrees for the same complete row. This compares exact-real
results without rounding and does not transport a libdevice FP guarantee to
base-two intrinsics. -/
theorem cross_frontend (g : Bool) (M B : Nat) (s : BlockState) (d : DistState) (xs : Fin B → ℝ)
    (hv : s.pid < M ∧ M ≤ 2^31 ∧ B < 2^31) (hr : 0 < d.numRanks)
    (hx : ∀ j, s.readMem "x" (s.pid * B + j.val) = xs j)
    (hc₀ : d.cell (addr `Consts 0) = .of .fp32 (some (1 / Real.log 2)))
    (hc₁ : d.cell (addr `Consts 1) = .of .fp32 (some (Real.log 2)))
    (hd : ∀ j : Fin B, d.cell (addr `X (s.pid * B + j)) = .of .fp32 (some (xs j))) :
    ∃ t u, exec (if g then (log_exp_guardedKernel "x" "y" B).toAlgKernel
      else (log_expKernel "x" "y" B).toAlgKernel) s = some t ∧
      (bound g M B).execCta .triv Ops.supportConservative ⟨0, [s.pid]⟩ d = .ok u ∧
      ∀ j : Fin B, u.cell (addr `Y (s.pid * B + j)) =
        .of .fp32 (some (t.readMem "y" (s.pid * B + j.val))) := by
  obtain ⟨u, hu, hout, _⟩ := tilelang_row_identity g .triv M B s.pid xs d hv hr hc₀ hc₁ hd
  cases g
  · obtain ⟨t, ht, ht', _⟩ := original_run "x" "y" B s xs hx
    exact ⟨t, u, ht, hu, fun j => by rw [hout j, ht' j]; rfl⟩
  · obtain ⟨t, ht, ht', _⟩ := optimized_run "x" "y" B s xs hx
    exact ⟨t, u, ht, hu, fun j => by rw [hout j, ht' j]; rfl⟩

/-- The GPU control: zero in place of log2(e) makes the direct kernel store zero. -/
theorem wrong_base (R : RoundingModel) (M B i : Nat) (c₁ : ℝ) (xs : Fin B → ℝ) (s : DistState)
    (hv : i < M ∧ M ≤ 2^31 ∧ B < 2^31) (hr : 0 < s.numRanks)
    (hc₀ : s.cell (addr `Consts 0) = .of .fp32 (some 0))
    (hc₁ : s.cell (addr `Consts 1) = .of .fp32 (some c₁))
    (hx : ∀ j : Fin B, s.cell (addr `X (i * B + j)) = .of .fp32 (some (xs j))) :
    ∃ t, (bound Bool.false M B).execCta R Ops.supportConservative ⟨0, [i]⟩ s = .ok t ∧
      ∀ j : Fin B, t.cell (addr `Y (i * B + j)) = .of .fp32 (some (R.round .fp32 0)) := by
  obtain ⟨t, ht, hout, _⟩ := tilelang_row Bool.false R M B i 0 c₁ xs s hv hr hc₀ hc₁ hx
  exact ⟨t, ht, fun j => by rw [hout j]; simp [cellValue]⟩

#guard_msgs (drop info) in
#auditModuleAxioms

end
end VeriTile.Bench.TileLang.Examples.LogExp
