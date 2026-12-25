import bench.tilelang.examples.hyperconnectionsdepth.Sinkhorn

/-! Expression and statement steps of the shared TileLang executor (#2594) for the
two HyperConnections examples. They follow the LogExp proof (#2586) with the buffer
base left general. Exact reals only; no FP claim. -/
namespace VeriTile.Bench.TileLang.Examples.Steps
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.Sinkhorn.Pattern

noncomputable section
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- Global address of buffer `name` at element `off` on rank 0. -/
def addr (name : Name) (off : Nat := 0) : Addr := ⟨.global 0, ⟨name.toString⟩, off⟩

theorem putCell_cell_ne (σ : DistState) (p q : Addr) (c : MemCell) (h : q ≠ p) :
    (σ.putCell p c).cell q = σ.cell q := by simp [DistState.putCell, Function.update_of_ne h]

theorem putCell_cell_eq (σ : DistState) (p : Addr) (c : MemCell) :
    (σ.putCell p c).cell p = c := by simp [DistState.putCell]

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

/-- Distinct one-component names give distinct region labels. -/
macro "name_ne" : tactic =>
  `(tactic| exact name_toString_ne (by decide) (by decide) (by decide) (by decide))

theorem addr_ne_of_offset {a : Name} {i j : Nat} (h : i ≠ j) : addr a i ≠ addr a j :=
  fun heq => h (congrArg Addr.offset heq)

/-! ## Region selection -/

theorem select_1d (base : Addr) (n : Nat) (j : Fin n) :
    Expr.Region.select { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } [.point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + j.val }, axes := [], dtype := .fp32 } := by
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hj0, hjn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

theorem select_2d (base : Addr) (m n : Nat) (r : Fin m) (j : Fin n) :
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

/-! ## Expressions -/

theorem eval_ident (f : Expr.Frame) (n : Name) (v : Expr.Scalar)
    (h : f.names.lookup n = some v) : Expr.eval f (.ident n) = .ok v := by
  simp [Expr.eval, h, pure, Except.pure]

theorem eval_int (f : Expr.Frame) (n : Nat) (h : n < 2 ^ 31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  have hlt : n < 2147483648 := by omega
  simp [Expr.eval, hlt, pure, Except.pure, bind, Except.bind]

theorem subscripts_nil (f : Expr.Frame) : Expr.subscripts f [] = .ok [] := by
  simp [Expr.subscripts, pure, Except.pure]

theorem subscripts_cons (f : Expr.Frame) (x : Value) (xs : List Index) (i : Nat)
    (ss : List Expr.Subscript)
    (hx : Expr.eval f x = .ok (.integer i)) (hxs : Expr.subscripts f xs = .ok ss) :
    Expr.subscripts f (.atIndex x :: xs) = .ok (.point (i : Int) :: ss) := by
  simp [Expr.subscripts, hx, hxs, bind, pure, Except.bind, Except.pure]
  rfl

private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ⟨{ DistState.single default with cell := fun _ => v }, [], [], some (.real R)⟩
    { base := addr `X 0, axes := [], dtype := .fp32 }

/-- A point read from an FP32 buffer. -/
theorem eval_index_fp32 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (r : Expr.Region) (idx : List Index) (subs : List Expr.Subscript) (b : Addr) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region r))
    (hsub : Expr.subscripts f idx = .ok subs)
    (hsel : r.select subs = .ok { base := b, axes := [], dtype := .fp32 })
    (hc : f.memory.cell b = .of .fp32 (some v)) :
    Expr.eval f (.index buf idx) = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hc hsub; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf = .ok r := by simp [lookupView, hbuf]
  have hread : Expr.eval ⟨mem, names, fixed, some (.real R)⟩ (.index buf idx) =
      readFpCell R (mem.cell b) := by
    rw [Expr.eval, hlk, hsub]
    simp only [bind, Except.bind, hsel]
    with_unfolding_all rfl
  rw [hread, hc]
  with_unfolding_all rfl

theorem eval_fp32_add (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .add x y) = .ok (.float .fp32 (some (a + b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

theorem eval_fp32_mul (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .mul x y) = .ok (.float .fp32 (some (a * b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

theorem eval_fp32_div (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .div x y) = .ok (.float .fp32 (some (a / b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

theorem eval_fp32_exp2 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a))) :
    Expr.eval f (.call `T.exp2 [.pos x]) = .ok (.float .fp32 (some (Real.exp (a * Real.log 2)))) := by
  rw [Expr.eval, hx]
  simp only [bind, Except.bind, unary, floats, hfl]
  with_unfolding_all rfl

/-! ## Statements -/

theorem step_assign_var_fresh (f : Expr.Frame) (id : Name) (rhs : Value) (v : Expr.Scalar)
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

/-- A point store of a floating value into an FP32 buffer. -/
theorem step_store_fp32 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (r : Expr.Region) (idx : List Index) (subs : List Expr.Subscript) (b : Addr)
    (rhs : Value) (d : FloatDType) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region r))
    (hsub : Expr.subscripts f idx = .ok subs)
    (hsel : r.select subs = .ok { base := b, axes := [], dtype := .fp32 })
    (hrhs : Expr.eval f rhs = .ok (.float d (some v))) :
    Expr.step f (.assign (.index buf idx) rhs) =
      .ok { f with memory := f.memory.putCell b (Expr.storeCell R b.space .fp32 d (some v)) } := by
  have hlk : lookupView f buf = .ok r := by simp [lookupView, hbuf]
  simp only [Expr.step, hrhs, assign, hlk, hsub, hsel, floats, hfl,
    List.isEmpty_nil, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  with_unfolding_all rfl

theorem storeCell_global (R : RoundingModel) (v : ℝ) :
    Expr.storeCell R (.global 0) .fp32 .fp32 (some v) = .of .fp32 (some (R.round .fp32 v)) := rfl

/-! ## Point reads and stores in the pattern spelling -/

theorem eval_load1 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (base : Addr) (n : Nat) (idx : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨base, [⟨n, 1⟩], .fp32, Bool.false⟩))
    (hidx : Expr.eval f idx = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + j.val } = .of .fp32 (some v)) :
    Expr.eval f (loadAt buf [idx]) = .ok (.float .fp32 (some v)) :=
  eval_index_fp32 f R hfl buf _ _ _ _ v hbuf (subscripts_cons f _ _ _ _ hidx (subscripts_nil f))
    (select_1d base n j) hc

theorem step_put1 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (base : Addr) (n : Nat) (idx rhs : Value) (j : Fin n) (d : FloatDType) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨base, [⟨n, 1⟩], .fp32, Bool.false⟩))
    (hidx : Expr.eval f idx = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float d (some v))) :
    Expr.step f (put buf [idx] rhs) = .ok { f with memory := (f.memory.putCell
      (Addr.mk base.space base.region (base.offset + j.val)) (Expr.storeCell R base.space .fp32 d (some v))) } :=
  step_store_fp32 f R hfl buf _ _ _ _ rhs d v hbuf (subscripts_cons f _ _ _ _ hidx (subscripts_nil f))
    (select_1d base n j) hrhs

theorem step_put2 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (base : Addr) (m n : Nat) (i₁ i₂ rhs : Value) (r : Fin m) (j : Fin n)
    (d : FloatDType) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region ⟨base, [⟨m, n⟩, ⟨n, 1⟩], .fp32, Bool.false⟩))
    (h₁ : Expr.eval f i₁ = .ok (.integer r.val)) (h₂ : Expr.eval f i₂ = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float d (some v))) :
    Expr.step f (put buf [i₁, i₂] rhs) = .ok { f with memory := (f.memory.putCell
      (Addr.mk base.space base.region (base.offset + r.val * n + j.val))
      (Expr.storeCell R base.space .fp32 d (some v))) } :=
  step_store_fp32 f R hfl buf _ _ _ _ rhs d v hbuf
    (subscripts_cons f _ _ _ _ h₁ (subscripts_cons f _ _ _ _ h₂ (subscripts_nil f)))
    (select_2d base m n r j) hrhs

end ExprEvalHelpers

/-! ## Statements on the executor -/

/-- The statement context of `Program.execCta` for CTA `b`. -/
abbrev ctxOf (R : RoundingModel) (b : Nat) : Exec.Context :=
  ⟨.tileLang, R, Ops.supportConservative, [], ⟨0, [b]⟩, fun n => n.toString, []⟩

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK placeOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK
  from VeriTile.TileLang.DSL.Accepted in
/-- Acceptance of a direct kernel from its definition check. -/
theorem accepted_of_direct (p : Program) (name : Lean.Name) (params : List Parameter)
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
  have hnd : ([] : List Lean.Name).Nodup := List.nodup_nil
  simp only [hopt, hnd, decide_true, Bool.and_self, ↓reduceIte]
  rfl


theorem execStmt_assign_index (ctx : Exec.Context) (f : Expr.Frame) (n : Name) (idx : List Index)
    (v : Value) :
    Exec.execStmt ctx f (.assign (.index n idx) v) = Expr.step f (.assign (.index n idx) v) := by
  rw [Exec.execStmt_assign]

theorem execStmt_assign_var (ctx : Exec.Context) (f : Expr.Frame) (n : Name) (v : Value)
    (h : ∀ c args, v = .call c args → ctx.allocs.find? (·.name == n) = none) :
    Exec.execStmt ctx f (.assign (.variable n) v) = Expr.step f (.assign (.variable n) v) := by
  rw [Exec.execStmt_assign]
  cases v <;> try rfl
  rename_i c args
  simp [h c args rfl]

#guard_msgs (drop info) in
#auditModuleAxioms

end
end VeriTile.Bench.TileLang.Examples.Steps
