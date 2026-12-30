import bench.nanogpt.layernorm.tilelang.Correct
import bench.nanogpt.layernorm.tilelang.KernelsSqrt
import bench.nanogpt.layernorm.triton.Backward
import VeriTile.TileLang.Exec.Bridge
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Parallel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2782 (owner decision (a)): the forward theorems of `Correct.lean` re-proved for the `T.sqrt`
restatements in `KernelsSqrt.lean`, under the same names in namespace `Sqrt`, with the same
statements except that the forward kernel is the `T.sqrt` one: `forward_execCta`, `forward_cta`,
`runForwardGrid`, `forward_grid`, `forward_grid_canonical`, `forward_parallel_perm`, the composed
`forward_then_backward_grid` (with the backward theorems of `Correct.lean`) and the negative
control `negative_bessel_variance_fails`. The proofs use the same signed A5 contracts as the
original: A5.2 `T.copy`, A5.5 `T.reduce_sum` and A5.7 `T.Parallel`. The backward theorems and the
other negative controls do not involve the forward kernel and are used from `Correct.lean`, which is
kept unchanged. The square-root step uses `Expr.eval_sqrt_eq_pow_half`: on a `float32` operand
`T.sqrt e` and `e ** 0.5` evaluate alike. Model boundary as in `Correct.lean`: real-number
arithmetic with abstract store rounding; no claim about IEEE-754 rounding or GPU execution. -/
namespace VeriTile.Bench.NanoGPT.LayerNorm.Tile.Sqrt

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.LayerNorm

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

/-! ## 1. Addresses and in-kernel region-name separation -/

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
  toStringWithSep_str_cases "." _ s (fun _ => false)

local macro "name_ne" : tactic =>
  `(tactic| exact name_toString_ne (by decide) (by decide) (by decide) (by decide))

private theorem fragAddr_ne_of_region {cta : Cta} {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : fragAddr cta a i ≠ fragAddr cta b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

private theorem fragAddr_ne_of_offset {cta : Cta} {a : Name} {i j : Nat}
    (h : i ≠ j) : fragAddr cta a i ≠ fragAddr cta a j :=
  fun heq => h (congrArg Addr.offset heq)

private theorem global_ne_frag {cta : Cta} {a b : Name} {i j : Nat} :
    addr a i ≠ fragAddr cta b j := by
  intro heq
  have hs := congrArg Addr.space heq
  cases hs

private theorem frag_ne_global {cta : Cta} {a b : Name} {i j : Nat} :
    fragAddr cta a i ≠ addr b j :=
  global_ne_frag.symm

@[simp] private theorem putCell_cell_eq (σ : DistState) (p : Addr) (c : MemCell) :
    (σ.putCell p c).cell p = c := by
  simp [DistState.putCell]

private theorem putCell_cell_ne (σ : DistState) (p q : Addr) (c : MemCell) (h : q ≠ p) :
    (σ.putCell p c).cell q = σ.cell q := by
  simp [DistState.putCell, Function.update_of_ne h]

private theorem rowCol_ne {m n : Nat} {r₁ r₂ : Fin m} {j₁ j₂ : Fin n}
    (h : r₁ ≠ r₂) : r₁.val * n + j₁.val ≠ r₂.val * n + j₂.val := by
  have hn : 0 < n := Nat.zero_lt_of_lt j₁.isLt
  intro heq
  apply h
  apply Fin.ext
  have hdiv := congrArg (· / n) heq
  simpa [Nat.mul_comm _ n, Nat.mul_add_div hn, Nat.div_eq_of_lt j₁.isLt,
    Nat.div_eq_of_lt j₂.isLt] using hdiv

/-! ## 2. AST-driven TileLang CTA executor (A3.4-f + A5.2 + A5.5 + A5.7) -/

open private copyOperand from VeriTile.TileLang.Exec.Library
open private intBound from VeriTile.TileLang.Exec.Stmt
open private tensorsAt runCta from VeriTile.TileLang.Exec.Cta

theorem forward_execCta (R : RoundingModel) (m n : Nat) (hasBias : Bool) (cta : Cta) (s : DistState) :
    execTileLangCta R (forwardKernel m n hasBias) cta s =
      (forwardKernel m n hasBias).execCta R Ops.supportConservative cta s := by
  cases hasBias <;> rfl

/-! ## 3. Real-arithmetic & signed A5.2 / A5.5 / A5.7 bridge lemmas -/

private theorem foldl_lift2_add (xs : List Nat) (acc : ℝ) (g : Nat → ℝ) :
    (xs.map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ (· + ·) a (y.map id)) (some acc) =
      some (acc + (xs.map g).sum) := by
  induction xs generalizing acc with
  | nil => simp
  | cons x rest ih =>
    have hstep : Ops.lift₂ (· + ·) (some acc) ((some (g x) : WithBot ℝ).map id) = some (acc + g x) := rfl
    change (rest.map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ (· + ·) a (y.map id))
      (Ops.lift₂ (· + ·) (some acc) ((some (g x) : WithBot ℝ).map id)) =
      some (acc + (g x + (rest.map g).sum))
    rw [hstep, ih (acc + g x), add_assoc]

private theorem decimal_one : (OfScientific.ofScientific 10 true 1 : ℝ) = 1 := by norm_num
private theorem decimal_half : (OfScientific.ofScientific 5 true 1 : ℝ) = 1 / 2 := by norm_num
private theorem decimal_eps : (OfScientific.ofScientific 10 true 6 : ℝ) = epsilon := by
  unfold epsilon; norm_num

private theorem rstd_eq_invStd {n : Nat} (x : Row n) :
    (1 : ℝ) / (variance x + epsilon) ^ ((1 : ℝ) / 2) = invStd x := by
  rw [← Real.sqrt_eq_rpow, one_div]
  rfl

private theorem select_1d (base : Addr) (n : Nat) (j : Fin n) :
    Expr.Region.select { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }
      [.point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + j.val }, axes := [], dtype := .fp32 } := by
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hj0, hjn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

private theorem select_2d_point (base : Addr) (m n : Nat) (r : Fin m) (j : Fin n) :
    Expr.Region.select { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }
      [.point (r.val : Int), .point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + r.val * n + j.val },
            axes := [], dtype := .fp32 } := by
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hr0, hrm, hj0, hjn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true,
    ↓reduceIte, bind, pure, Except.bind, Except.pure]

private theorem select_2d_row_slice (name : Name) (m n : Nat) (r : Fin m) :
    Expr.Region.select { base := addr name 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }
      [.point (r.val : Int), .range none none] =
      .ok { base := addr name (r.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
  unfold Expr.Region.select
  simp [addr, bind, pure, Except.bind, Except.pure]

private theorem indices_1d (n : Nat) :
    Expr.indices [n] = (List.range n).map (fun j => [j]) := by
  simp [Expr.indices]
  induction n with
  | zero => rfl
  | succ k ih => simp [List.range_succ, ih]

private theorem pointAddr_1d (base : Addr) (n j : Nat) :
    Expr.Region.pointAddr { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.pointAddr]

private theorem addrAt_1d (base : Addr) (n j : Nat) :
    Expr.Region.addrAt { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.addrAt, Expr.offsetOf]

/-! ## 5. Shared `Expr.eval` / `Expr.step` helper lemmas -/

open private read from VeriTile.TileLang.DSL.Expr in
private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ⟨{ DistState.single default with cell := fun _ => v }, [], [], some (.real R)⟩
    { base := addr `X 0, axes := [], dtype := .fp32 }

open private lookupView from VeriTile.TileLang.DSL.Expr in
private theorem eval_index1 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (base : Addr) (n : Nat) (idxExpr : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + j.val } = .of .fp32 (some v)) :
    Expr.eval f (.index buf [.atIndex idxExpr]) = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hc
  subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]
    rfl
  have hread : Expr.eval ⟨mem, names, fixed, some (.real R)⟩ (.index buf [.atIndex idxExpr]) =
      readFpCell R (mem.cell { base with offset := base.offset + j.val }) := by
    rw [Expr.eval, hlk, hsub]
    simp only [bind, Except.bind, select_1d base n j]
    with_unfolding_all rfl
  rw [hread, hc]
  with_unfolding_all rfl

open private lookupView from VeriTile.TileLang.DSL.Expr in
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

private theorem eval_ident (f : Expr.Frame) (nm : Name) (v : Expr.Scalar)
    (h : f.names.lookup nm = some v) :
    Expr.eval f (.ident nm) = .ok v := by
  simp [Expr.eval, h, pure, Except.pure]

private theorem eval_int (f : Expr.Frame) (n : Nat) (hn : n < 2 ^ 31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  have hlt : n < 2147483648 := by omega
  simp [Expr.eval, hlt, pure, Except.pure, bind, Except.bind]

private theorem eval_fp32_add (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (e₁ e₂ : Value) (a b : ℝ)
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a)))
    (h₂ : Expr.eval f e₂ = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .add e₁ e₂) = .ok (.float .fp32 (some (a + b))) := by
  rw [Expr.eval, h₁, h₂, hfl]
  · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_sub (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (e₁ e₂ : Value) (a b : ℝ)
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a)))
    (h₂ : Expr.eval f e₂ = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .sub e₁ e₂) = .ok (.float .fp32 (some (a - b))) := by
  rw [Expr.eval, h₁, h₂, hfl]
  · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_mul (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (e₁ e₂ : Value) (a b : ℝ)
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a)))
    (h₂ : Expr.eval f e₂ = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .mul e₁ e₂) = .ok (.float .fp32 (some (a * b))) := by
  rw [Expr.eval, h₁, h₂, hfl]
  · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_div_int (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (e₁ : Value) (n : Nat) (hn : n < 2 ^ 31) (a : ℝ)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (h₁ : Expr.eval f e₁ = .ok (.float .fp32 (some a))) :
    Expr.eval f (.binary .div e₁ (.integer n)) = .ok (.float .fp32 (some (a / n))) := by
  have h₂ := eval_int f n hn
  rw [Expr.eval, h₁, h₂, hfl]
  · change Except.ok (Expr.Scalar.float .fp32
      (Option.map₂ (· / ·) (some a) (WithBot.map (R.round .fp32) (some (n : ℝ))))) = _
    have hmap : WithBot.map (R.round .fp32) (some (n : ℝ)) = some (R.round .fp32 (n : ℝ)) := rfl
    rw [hmap, hNExact]
    rfl
  all_goals intro h; cases h

open private floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_rstd_expr (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (varExpr : Value) (v : ℝ)
    (hv : Expr.eval f varExpr = .ok (.float .fp32 (some v))) :
    Expr.eval f (.binary .div (.decimal "1.0")
      (.call `T.sqrt [.pos (.binary .add varExpr (.decimal "1.0e-5"))])) =
      .ok (.float .fp32 (some ((1 : ℝ) / (v + epsilon) ^ ((1 : ℝ) / 2)))) := by
  have heps : Expr.eval f (.decimal "1.0e-5") = .ok (.float .real (some epsilon)) := by
    rw [Expr.eval]
    simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
    change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 true 6 : ℝ))) = _
    rw [decimal_eps]
  have hadd : Expr.eval f (.binary .add varExpr (.decimal "1.0e-5")) =
      .ok (.float .fp32 (some (v + epsilon))) := by
    rw [Expr.eval, hv, heps, hfl]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  have hhalf : Expr.eval f (.decimal "0.5") = .ok (.float .real (some ((1 : ℝ) / 2))) := by
    rw [Expr.eval]
    simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
    change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 5 true 1 : ℝ))) = _
    rw [decimal_half]
  have hpow : Expr.eval f (.call `T.sqrt [.pos (.binary .add varExpr (.decimal "1.0e-5"))]) =
      .ok (.float .fp32 (some ((v + epsilon) ^ ((1 : ℝ) / 2)))) := by
    rw [Expr.eval_sqrt_eq_pow_half f _ _ hadd, Expr.eval, hadd, hhalf, hfl]
    · with_unfolding_all rfl
    all_goals intro h; cases h
  have hone : Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
    rw [Expr.eval]
    simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
    change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 true 1 : ℝ))) = _
    rw [decimal_one]
  rw [Expr.eval, hone, hpow, hfl]
  · with_unfolding_all rfl
  all_goals intro h; cases h

open private assign from VeriTile.TileLang.DSL.Expr in
private theorem step_assign_var (f : Expr.Frame) (nm : Name) (rhs : Value) (v : ℝ)
    (hnotfixed : nm ∉ f.fixed) (hfresh : f.names.lookup nm = none)
    (heval : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.variable nm) rhs) =
      .ok { f with names := (nm, .float .fp32 (some v)) :: f.names } := by
  simp [Expr.step, heval, assign, hnotfixed, hfresh, bind, pure, Except.bind, Except.pure]

open private assign lookupView floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store1_frag (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (cta : Cta) (buf : Name) (n : Nat) (idxExpr rhs : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (fragAddr cta buf j.val) (.of .fp32 (some v)) } := by
  have hlk : lookupView f buf =
      .ok { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts f [.atIndex idxExpr] = .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (fragAddr cta buf 0) n j
  simp only [Expr.step, hrhs, assign, hlk, hsub, hsel, floats, hfl,
    List.isEmpty_nil, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  simp only [fragAddr, Nat.zero_add]
  with_unfolding_all rfl

open private assign lookupView floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store1_global (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R))
    (buf : Name) (n : Nat) (idxExpr rhs : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := addr buf 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (addr buf j.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some v)) } := by
  have hlk : lookupView f buf =
      .ok { base := addr buf 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
    simp [lookupView, hbuf]
  have hsub : Expr.subscripts f [.atIndex idxExpr] = .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (addr buf 0) n j
  simp only [Expr.step, hrhs, assign, hlk, hsub, hsel, floats, hfl,
    List.isEmpty_nil, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  simp only [addr, Nat.zero_add]
  with_unfolding_all rfl

open private assign lookupView floats from VeriTile.TileLang.DSL.Expr in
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

private theorem execStmt_copy (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (srcV dstV : Value) (src dst : Expr.Region) (σ' : DistState)
    (hsrc : Ops.copySide .tileLang f.names (some srcV) (some dstV) = .ok src)
    (hdst : Ops.copySide .tileLang f.names (some dstV) (some srcV) = .ok dst)
    (hrun : (Ops.copyContract R (.cta cta) src dst).run f.memory = some σ') :
    execTileLangStmt R allocs cta f (.invoke `T.copy [.pos srcV, .pos dstV]) =
      .ok { f with memory := σ' } := by
  unfold execTileLangStmt
  rw [Exec.execStmt]
  have hc : Exec.contractFor ⟨.tileLang, R, Ops.supportConservative, allocs, cta, (·.toString), []⟩ f
      (.invoke `T.copy [.pos srcV, .pos dstV]) = .ok (Ops.copyContract R (.cta cta) src dst) := by
    change (do
      let x ← Ops.copySide .tileLang f.names (some srcV) (some dstV)
      let y ← Ops.copySide .tileLang f.names (some dstV) (some srcV)
      pure (Ops.copyContract R (.cta cta) x y)) = _
    rw [hsrc, hdst]
    rfl
  simp only [hc, bind, Except.bind, hrun]
  rfl

private theorem execStmt_reduceSum (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (srcName dstName : Name) (σ' : DistState)
    (hrun : TileOpCall.run Ops.reduceLibrary (.cta cta) f.names
      ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
        (`dim, some (.integer 0)), (`clear, some (.boolean true))]⟩ f.memory = some σ') :
    execTileLangStmt R allocs cta f
      (.invoke `T.reduce_sum [.pos (.ident srcName), .pos (.ident dstName),
        .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok { f with memory := σ' } := by
  unfold execTileLangStmt
  rw [Exec.execStmt]
  let call : TileOpCall := ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)),
    (`out, some (.ident dstName)), (`dim, some (.integer 0)), (`clear, some (.boolean true))]⟩
  change (match Ops.reduceBuilder .sum (.cta cta) f.names call with
    | .error _ => none
    | .ok k => k.run f.memory) = some σ' at hrun
  change (do
    let k ← Ops.reduceBuilder .sum (.cta cta) f.names call
    let some m := k.run f.memory | throw "tile contract precondition failed"
    pure { f with memory := m }) = _
  cases hb : Ops.reduceBuilder .sum (.cta cta) f.names call <;> rw [hb] at hrun
  · contradiction
  · simp only [bind, Except.bind, hrun]
    rfl

private theorem parallel_one (var : Name) (body : List Statement) (n : Nat) (f : Expr.Frame) :
    Exec.runParallel (fun g => body.foldlM Expr.step g) [var] f (Expr.indices [n]) =
      execParallelLoop var body n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold Exec.runParallel at *
    rw [Expr.indices, List.range_succ, List.flatMap_append, List.foldlM_append]
    rw [Expr.indices] at ih
    rw [ih, execParallelLoop]
    simp only [Expr.indices, List.flatMap_cons, List.flatMap_nil, List.map_cons,
      List.map_nil, List.append_nil, List.foldlM_cons, List.foldlM_nil, bind_pure]
    rfl

private theorem execStmt_parallel (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (var : Name) (n : Nat) (hn : n < 2 ^ 31) (loopBody : List Statement)
    (σ' : DistState)
    (fresh : f.fixed.contains var = false)
    (scalar : ∀ g, Exec.execStmts ⟨.tileLang, R, Ops.supportConservative, allocs, cta, (·.toString), []⟩ g loopBody =
      loopBody.foldlM Expr.step g)
    (hrun : execParallelLoop var loopBody n f = .ok { f with memory := σ' }) :
    execTileLangStmt R allocs cta f (.loop [var] `T.Parallel [.pos (.integer n)] loopBody) =
      .ok { f with memory := σ' } := by
  have hlf : Statement.loopForm (.loop [var] `T.Parallel [.pos (.integer n)] loopBody) =
      .ok ⟨.parallel, [⟨var, .integer 0, .integer n, .integer 1⟩], loopBody⟩ := by
    unfold Statement.loopForm
    simp only [List.filterMap, List.all, bind, pure, Except.bind, Except.pure]
    rfl
  unfold execTileLangStmt
  rw [Exec.execStmt_loop _ _ _ _ _ _ _ hlf]
  have hev := eval_int f n hn
  have hf : var ∉ f.fixed := by simpa using fresh
  simp [Exec.runLoop, intBound, hf, not_lt.mpr (Int.natCast_nonneg n), hev, bind, pure, Except.bind, Except.pure,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, scalar, parallel_one, hrun]

/-! ## 6. Forward LayerNorm correctness (with and without bias) -/

private def reg1 (base : Addr) (n : Nat) : Expr.Scalar :=
  .region { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }

private def reg2 (base : Addr) (m n : Nat) : Expr.Scalar :=
  .region { base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }

private def forwardAllocList (n : Nat) : List Allocation :=
  [ ⟨`x_frag, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`diff_sq, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`sum_x, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`sum_sq, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]

private def forwardInitNames (m n : Nat) (hasBias : Bool) (row : Fin m) : List (Name × Expr.Scalar) :=
  if hasBias then
    [(`row, .integer row.val),
     (`X, reg2 (addr `X 0) m n), (`W, reg1 (addr `W 0) n), (`B, reg1 (addr `B 0) n),
     (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m),
     (`Y, reg2 (addr `Y 0) m n)]
  else
    [(`row, .integer row.val),
     (`X, reg2 (addr `X 0) m n), (`W, reg1 (addr `W 0) n),
     (`Mean, reg1 (addr `Mean 0) m), (`Rstd, reg1 (addr `Rstd 0) m),
     (`Y, reg2 (addr `Y 0) m n)]

private def forwardInitFixed (hasBias : Bool) : List Name :=
  if hasBias then [`X, `W, `B, `Mean, `Rstd, `Y, `row] else [`X, `W, `Mean, `Rstd, `Y, `row]

private def forwardAllocNames (cta : Cta) (m n : Nat) (hasBias : Bool) (row : Fin m) :
    List (Name × Expr.Scalar) :=
  [(`sum_sq, reg1 (fragAddr cta `sum_sq 0) 1),
   (`sum_x, reg1 (fragAddr cta `sum_x 0) 1),
   (`diff_sq, reg1 (fragAddr cta `diff_sq 0) n),
   (`x_frag, reg1 (fragAddr cta `x_frag 0) n)] ++ forwardInitNames m n hasBias row

private def forwardAllocFixed (hasBias : Bool) : List Name :=
  [`sum_sq, `sum_x, `diff_sq, `x_frag] ++ forwardInitFixed hasBias

private theorem forwardKernel_context (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).kernelContext =
      .ok ⟨[.integer m], [`row], [.integer 128, .integer 1, .integer 1]⟩ := by
  cases hasBias <;> with_unfolding_all rfl

private theorem forwardKernel_allocations (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).allocations = .ok (forwardAllocList n) := by
  cases hasBias <;> with_unfolding_all rfl

private theorem name_str_beq (s₁ s₂ : String) :
    (Lean.Name.str .anonymous s₁ == Lean.Name.str .anonymous s₂) = (s₁ == s₂) := by
  simp [BEq.beq, Lean.Name.beq]

private theorem execForward_unfold (R : RoundingModel) (m n : Nat) (hasBias : Bool)
    (hm : m ≤ 2 ^ 31) (row : Fin m) (s : DistState) (hr : 0 < s.numRanks) :
    execTileLangCta R (forwardKernel m n hasBias) ⟨0, [row.val]⟩ s =
      (do
        let f ← (forwardBody n hasBias).foldlM
          (execTileLangStmt R (forwardAllocList n) ⟨0, [row.val]⟩)
          ⟨s, forwardInitNames m n hasBias row, forwardInitFixed hasBias, some (.real R)⟩
        pure f.memory) := by
  rw [forward_execCta]
  unfold Program.execCta Exec.prepare
  rw [forwardKernel_accepted m n hasBias, forwardKernel_context m n hasBias,
    forwardKernel_allocations m n hasBias]
  have hempty1 : (`T.empty == `T.const || `T.empty == `T.dynamic) = false := rfl
  have hempty2 : (`T.empty == `T.empty) = true := rfl
  have h1 : decide (0 < s.numRanks) = true := decide_eq_true hr
  have hp : decide (0 < m) = true := decide_eq_true (Nat.zero_lt_of_lt row.isLt)
  have h3 : decide (m ≤ 2 ^ 31) = true := decide_eq_true hm
  have hcb : ∀ (b : Bool) (outer : List Name),
      Scale.checkArmBindings outer (forwardBody n b) = .ok () := by
    intro b outer; cases b <;> exact Scale.checkArmBindings_of_noBranchPlainBinds outer rfl
  cases hasBias <;> (
    simp only [forwardKernel, forwardBiasTemplate, forwardNoBiasTemplate,
      forwardInitNames, forwardInitFixed, reg1, reg2, addr, Exec.region,
      Params.preludeOf, Params.readPrelude, tensorsAt, runCta, Exec.execStmts_fold, execTileLangStmt,
      List.all, List.filterMap, hp, hempty1, hempty2, h1, h3,
      beq_self_eq_true, Bool.and_true, ↓reduceIte,
      Bool.false_eq_true, List.nil_append, List.cons_append, List.drop,
      List.length, List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.lookup,
      List.zip, hcb, bind, pure, Except.bind, Except.pure]
    simp [name_str_beq, Expr.denseAxes, List.mapM.loop, List.reverse,
      List.reverseAux, bind, pure, Except.bind, Except.pure])

private theorem diffSqLoop_run (R : RoundingModel) (cta : Cta) (m n : Nat) (hasBias : Bool)
    (row : Fin m) (xRow : Row n) (muVal : ℝ) (σ : DistState)
    (hx : ∀ j : Fin n, σ.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xRow j))) :
    let f0 : Expr.Frame :=
      { memory := σ
        names := (`mu, .float .fp32 (some muVal)) :: forwardAllocNames cta m n hasBias row
        fixed := forwardAllocFixed hasBias
        floats := some (.real R) }
    let body : List Statement :=
      [.assign (.index `diff_sq [.atIndex (.ident `j)])
        (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))
                      (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)))]
    ∀ (k : Nat), k ≤ n →
      ∃ σk, execParallelLoop `j body k f0 = .ok { f0 with memory := σk } ∧
        σk.numRanks = σ.numRanks ∧
        (∀ j : Fin n, j.val < k →
          σk.cell (fragAddr cta `diff_sq j.val) = .of .fp32 (some ((xRow j - muVal) ^ 2))) ∧
        (∀ a : Addr, (∀ j : Fin n, j.val < k → a ≠ fragAddr cta `diff_sq j.val) →
          σk.cell a = σ.cell a) := by
  intro f0 body k
  induction k with
  | zero =>
    intro _
    exact ⟨σ, rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hPrev, hRanks, hDone, hFrame⟩ := ih (Nat.le_of_succ_le hk)
    let jk : Fin n := ⟨k, hk⟩
    let fPrev : Expr.Frame := { f0 with memory := σk }
    let fIter : Expr.Frame := { fPrev with names := (`j, .integer k) :: fPrev.names, fixed := `j :: fPrev.fixed }
    have hxj : fIter.memory.cell (fragAddr cta `x_frag k) = .of .fp32 (some (xRow jk)) := by
      have hne : ∀ j : Fin n, j.val < k → fragAddr cta `x_frag k ≠ fragAddr cta `diff_sq j.val :=
        fun _ _ => fragAddr_ne_of_region (by name_ne)
      simpa [fIter, fPrev, jk, hFrame _ hne] using hx jk
    have hxEval : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (xRow jk))) := by
      refine eval_index1 fIter R rfl `x_frag (fragAddr cta `x_frag 0) n (.ident `j) jk (xRow jk)
        (by cases hasBias <;> rfl) (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [fragAddr] using hxj
    have hmuEval : Expr.eval fIter (.ident `mu) = .ok (.float .fp32 (some muVal)) :=
      eval_ident fIter `mu (.float .fp32 (some muVal)) rfl
    have hsub := eval_fp32_sub fIter R rfl _ _ (xRow jk) muVal hxEval hmuEval
    have hmul := eval_fp32_mul fIter R rfl _ _ (xRow jk - muVal) (xRow jk - muVal) hsub hsub
    have hstep := step_store1_frag fIter R rfl cta `diff_sq n (.ident `j) _ jk
      ((xRow jk - muVal) * (xRow jk - muVal))
      (by cases hasBias <;> rfl) (eval_ident fIter `j (.integer k) rfl) hmul
    let σ' := σk.putCell (fragAddr cta `diff_sq k) (.of .fp32 (some ((xRow jk - muVal) * (xRow jk - muVal))))
    refine ⟨σ', ?_, hRanks, ?_, ?_⟩
    · simp only [execParallelLoop, hPrev, bind, Except.bind, pure, Except.pure,
        body, List.foldlM_cons, List.foldlM_nil]
      erw [hstep]
    · intro j hj
      by_cases heq : j.val = k
      · have hjeq : j = jk := Fin.ext heq
        subst hjeq
        simp [σ', jk, pow_two]
      · have hlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) heq
        have hne : fragAddr cta `diff_sq j.val ≠ fragAddr cta `diff_sq k :=
          fragAddr_ne_of_offset heq
        rw [putCell_cell_ne _ _ _ _ hne, hDone j hlt]
    · intro a ha
      have hne : a ≠ fragAddr cta `diff_sq k := ha jk (Nat.lt_succ_self k)
      have hprev : ∀ j : Fin n, j.val < k → a ≠ fragAddr cta `diff_sq j.val :=
        fun j hj => ha j (Nat.lt_succ_of_lt hj)
      rw [putCell_cell_ne _ _ _ _ hne, hFrame a hprev]

private theorem forwardYLoop_run (R : RoundingModel) (cta : Cta) (m n : Nat) (hasBias : Bool)
    (row : Fin m) (xRow w : Row n) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (muVal varVal rstdVal : ℝ) (σ : DistState)
    (hx : ∀ j : Fin n, σ.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xRow j)))
    (hw : ∀ j : Fin n, σ.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, σ.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    let f0 : Expr.Frame :=
      { memory := σ
        names := (`rstd, .float .fp32 (some rstdVal)) ::
                 (`var, .float .fp32 (some varVal)) ::
                 (`mu, .float .fp32 (some muVal)) :: forwardAllocNames cta m n hasBias row
        fixed := forwardAllocFixed hasBias
        floats := some (.real R) }
    let scaled : Value :=
      .binary .mul (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
        (.index `W [.atIndex (.ident `j)])
    let yRhs : Value := if hasBias then .binary .add scaled (.index `B [.atIndex (.ident `j)]) else scaled
    let body : List Statement :=
      [.assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)]) yRhs]
    ∀ (k : Nat), k ≤ n →
      ∃ σk, execParallelLoop `j body k f0 = .ok { f0 with memory := σk } ∧
        σk.numRanks = σ.numRanks ∧
        (∀ j : Fin n, j.val < k →
          σk.cell (addr `Y (row.val * n + j.val)) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (some ((xRow j - muVal) * rstdVal * w j + bias.getD (fun _ => 0) j))) ∧
        (∀ a : Addr, (∀ j : Fin n, j.val < k → a ≠ addr `Y (row.val * n + j.val)) →
          σk.cell a = σ.cell a) := by
  intro f0 scaled yRhs body k
  induction k with
  | zero =>
    intro _
    exact ⟨σ, rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hPrev, hRanks, hDone, hFrame⟩ := ih (Nat.le_of_succ_le hk)
    let jk : Fin n := ⟨k, hk⟩
    let fPrev : Expr.Frame := { f0 with memory := σk }
    let fIter : Expr.Frame := { fPrev with names := (`j, .integer k) :: fPrev.names, fixed := `j :: fPrev.fixed }
    have hxCell : fIter.memory.cell (fragAddr cta `x_frag k) = .of .fp32 (some (xRow jk)) := by
      have hne : ∀ j : Fin n, j.val < k → fragAddr cta `x_frag k ≠ addr `Y (row.val * n + j.val) :=
        fun _ _ => frag_ne_global
      simpa [fIter, fPrev, jk, hFrame _ hne] using hx jk
    have hwCell : fIter.memory.cell (addr `W k) = .of .fp32 (some (w jk)) := by
      have hne : ∀ j : Fin n, j.val < k → addr `W k ≠ addr `Y (row.val * n + j.val) :=
        fun _ _ => addr_ne_of_region (by name_ne)
      simpa [fIter, fPrev, jk, hFrame _ hne] using hw jk
    have hxEval : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (xRow jk))) := by
      refine eval_index1 fIter R rfl `x_frag (fragAddr cta `x_frag 0) n (.ident `j) jk (xRow jk)
        (by cases hasBias <;> rfl) (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [fragAddr] using hxCell
    have hwEval : Expr.eval fIter (.index `W [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (w jk))) := by
      refine eval_index1 fIter R rfl `W (addr `W 0) n (.ident `j) jk (w jk)
        (by cases hasBias <;> rfl) (eval_ident fIter `j (.integer k) rfl) ?_
      simpa [addr] using hwCell
    have hmuEval : Expr.eval fIter (.ident `mu) = .ok (.float .fp32 (some muVal)) :=
      eval_ident fIter `mu _ rfl
    have hrstdEval : Expr.eval fIter (.ident `rstd) = .ok (.float .fp32 (some rstdVal)) :=
      eval_ident fIter `rstd _ rfl
    have hsub := eval_fp32_sub fIter R rfl _ _ (xRow jk) muVal hxEval hmuEval
    have hmul1 := eval_fp32_mul fIter R rfl _ _ (xRow jk - muVal) rstdVal hsub hrstdEval
    have hmul2 := eval_fp32_mul fIter R rfl _ _ ((xRow jk - muVal) * rstdVal) (w jk) hmul1 hwEval
    have hyRhs : Expr.eval fIter yRhs =
        .ok (.float .fp32 (some ((xRow jk - muVal) * rstdVal * w jk + bias.getD (fun _ => 0) jk))) := by
      cases bias with
      | none =>
        have hfb : hasBias = false := by simpa using hbias
        subst hfb
        simpa [yRhs, scaled] using hmul2
      | some b =>
        have hfb : hasBias = true := by simpa using hbias
        subst hfb
        have hbCell : fIter.memory.cell (addr `B k) = .of .fp32 (some (b jk)) := by
          have hne : ∀ j : Fin n, j.val < k → addr `B k ≠ addr `Y (row.val * n + j.val) :=
            fun _ _ => addr_ne_of_region (by name_ne)
          simpa [fIter, fPrev, jk, hFrame _ hne] using hb b rfl jk
        have hbEval : Expr.eval fIter (.index `B [.atIndex (.ident `j)]) =
            .ok (.float .fp32 (some (b jk))) := by
          refine eval_index1 fIter R rfl `B (addr `B 0) n (.ident `j) jk (b jk)
            rfl (eval_ident fIter `j (.integer k) rfl) ?_
          simpa [addr] using hbCell
        simpa [yRhs, scaled] using eval_fp32_add fIter R rfl _ _ _ (b jk) hmul2 hbEval
    have hrowEval : Expr.eval fIter (.ident `row) = .ok (.integer row.val) :=
      eval_ident fIter `row (.integer row.val) (by cases hasBias <;> rfl)
    have hstep := step_store2_global fIter R rfl `Y m n (.ident `row) (.ident `j) yRhs row jk
      ((xRow jk - muVal) * rstdVal * w jk + bias.getD (fun _ => 0) jk)
      (by cases hasBias <;> rfl) hrowEval (eval_ident fIter `j (.integer k) rfl) hyRhs
    let val := Expr.storeCell R (.global 0) .fp32 .fp32
      (some ((xRow jk - muVal) * rstdVal * w jk + bias.getD (fun _ => 0) jk))
    let σ' := σk.putCell (addr `Y (row.val * n + k)) val
    refine ⟨σ', ?_, hRanks, ?_, ?_⟩
    · simp only [execParallelLoop, hPrev, bind, Except.bind, pure, Except.pure,
        body, List.foldlM_cons, List.foldlM_nil]
      erw [hstep]
    · intro j hj
      by_cases heq : j.val = k
      · have hjeq : j = jk := Fin.ext heq
        subst hjeq
        simp [σ', jk, val]
      · have hlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) heq
        have hne : addr `Y (row.val * n + j.val) ≠ addr `Y (row.val * n + k) :=
          addr_ne_of_offset (by omega)
        rw [putCell_cell_ne _ _ _ _ hne, hDone j hlt]
    · intro a ha
      have hne : a ≠ addr `Y (row.val * n + k) := ha jk (Nat.lt_succ_self k)
      have hprev : ∀ j : Fin n, j.val < k → a ≠ addr `Y (row.val * n + j.val) :=
        fun j hj => ha j (Nat.lt_succ_of_lt hj)
      rw [putCell_cell_ne _ _ _ _ hne, hFrame a hprev]

/-- **Per-CTA forward LayerNorm correctness (TileLang, with or without bias).**
For any `m ≤ 2^31`, `0 < n < 2^31`, any `RoundingModel R` representing `n` exactly in FP32,
any row `row : Fin m`, and either bias choice (`hasBias = bias.isSome`), executing
`forwardKernel m n hasBias` (which disables fast math via `forwardKernel_fastMath`) writes:
- `Mean[row] = storeCell R (mean (x row))`,
- `Rstd[row] = storeCell R (invStd (x row))`,
- `Y[row, j] = storeCell R (affine (x row) w bias j)` for all `j : Fin n`,
and preserves every global address outside `Mean[row]`, `Rstd[row]`, and `Y[row, 0..n)`. -/
theorem forward_cta (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (s : DistState) (hr : 0 < s.numRanks)
    (x : Fin m → Row n) (w : Row n) (row : Fin m)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (x row j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ sFinal, execTileLangCta R (forwardKernel m n hasBias) ⟨0, [row.val]⟩ s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      sFinal.cell (addr `Mean row.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x row))) ∧
      sFinal.cell (addr `Rstd row.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x row))) ∧
      (∀ j : Fin n, sFinal.cell (addr `Y (row.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (affine (x row) w bias j))) ∧
      (∀ (reg : Name) (off : Nat),
        addr reg off ≠ addr `Mean row.val →
        addr reg off ≠ addr `Rstd row.val →
        (∀ j : Fin n, addr reg off ≠ addr `Y (row.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  have _ := forwardKernel_fastMath m n hasBias
  let cta : Cta := ⟨0, [row.val]⟩
  rw [execForward_unfold R m n hasBias hm row s hr]
  -- Step 1: 4 fragment allocations
  let fAlloc : Expr.Frame :=
    ⟨s, forwardAllocNames cta m n hasBias row, forwardAllocFixed hasBias, some (.real R)⟩
  have hallocSteps :
      ((forwardBody n hasBias).take 4).foldlM (execTileLangStmt R (forwardAllocList n) cta)
        ⟨s, forwardInitNames m n hasBias row, forwardInitFixed hasBias, some (.real R)⟩ =
      .ok fAlloc := by
    cases hasBias <;>
      simp [forwardBody, forwardAllocList, forwardAllocNames, forwardAllocFixed,
        forwardInitNames, forwardInitFixed, fAlloc, execTileLangStmt, Exec.execStmt_assign,
        Exec.allocate, Exec.region, reg1, reg2,
        Allocation.addr, AllocForm.space, fragAddr, cta, Expr.denseAxes,
        bind, pure, Except.bind, Except.pure]
  -- Step 2: T.copy(X[row, :], x_frag) via signed A5.2
  have hcopySrc : ∀ j : Fin n, (s.cell (addr `X (row.val * n + j.val))).1 = .fp32 := by
    intro j; rw [hx j]; rfl
  obtain ⟨σ1, hcopyRun, hRanks1, hCopyRead, hCopyFrame⟩ :=
    copy_row_to_frag R cta rfl `X `x_frag n (row.val * n) s hcopySrc
  have hcopyStep :
      execTileLangStmt R (forwardAllocList n) cta fAlloc
        (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)]) =
      .ok { fAlloc with memory := σ1 } := by
    have hresX : resolveBufferOperand fAlloc (.index `X [.atIndex (.ident `row), .slice none none]) =
        .ok { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlk : fAlloc.names.lookup `X = some (reg2 (addr `X 0) m n) := by cases hasBias <;> rfl
      have hsub : Ops.evalSubscripts fAlloc.names [.atIndex (.ident `row), .slice none none] =
          .ok [.point (row.val : Int), .range none none] := by cases hasBias <;> rfl
      simp [resolveBufferOperand, copyOperand, hlk, hsub, reg2, select_2d_row_slice `X m n row,
        bind, Except.bind]
    have hresDst : resolveBufferOperand fAlloc (.ident `x_frag) =
        .ok { base := fragAddr cta `x_frag 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlk : fAlloc.names.lookup `x_frag = some (reg1 (fragAddr cta `x_frag 0) n) := by
        cases hasBias <;> rfl
      simp [resolveBufferOperand, copyOperand, hlk, reg1, pure, Except.pure]
    exact execStmt_copy R (forwardAllocList n) cta fAlloc
      (.index `X [.atIndex (.ident `row), .slice none none]) (.ident `x_frag) _ _ σ1 hresX hresDst hcopyRun
  let f1 : Expr.Frame := { fAlloc with memory := σ1 }
  have hxFrag1 : ∀ j : Fin n, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (x row j)) :=
    fun j => (hCopyRead j).trans (hx j)
  -- Step 3: T.reduce_sum(x_frag, sum_x, dim=0, clear=True) via signed A5.5
  obtain ⟨σ2, hred1Run, hRanks2, hRed1Read, hRed1Frame⟩ :=
    reduceSum_frag1D cta `x_frag `sum_x n hn0 f1.names σ1 (x row)
      (by cases hasBias <;> rfl) (by cases hasBias <;> rfl) hxFrag1
  have hred1Step :
      execTileLangStmt R (forwardAllocList n) cta f1
        (.invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok { f1 with memory := σ2 } :=
    execStmt_reduceSum R (forwardAllocList n) cta f1 `x_frag `sum_x σ2 hred1Run
  let f2 : Expr.Frame := { f1 with memory := σ2 }
  -- Step 4: mu = sum_x[0] / N
  have hsumXEval : Expr.eval f2 (.index `sum_x [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (∑ j : Fin n, x row j))) := by
    refine eval_index1 f2 R rfl `sum_x (fragAddr cta `sum_x 0) 1 (.integer 0)
      ⟨0, Nat.zero_lt_one⟩ (∑ j : Fin n, x row j) (by cases hasBias <;> rfl)
      (eval_int f2 0 (by decide)) ?_
    simpa [f2, fragAddr] using hRed1Read
  have hmuRhs : Expr.eval f2 (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer n)) =
      .ok (.float .fp32 (some (mean (x row)))) := by
    simpa [mean] using eval_fp32_div_int f2 R rfl _ n hn _ hNExact hsumXEval
  have hmuStep :
      execTileLangStmt R (forwardAllocList n) cta f2
        (.assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer n))) =
      .ok { f2 with names := (`mu, .float .fp32 (some (mean (x row)))) :: f2.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f2 `mu _ (mean (x row))
      (show `mu ∉ forwardAllocFixed hasBias by cases hasBias <;> decide)
      (by cases hasBias <;> rfl) hmuRhs
  let f3 : Expr.Frame := { f2 with names := (`mu, .float .fp32 (some (mean (x row)))) :: f2.names }
  -- Step 5: Mean[row] = mu
  have hmeanStep :
      execTileLangStmt R (forwardAllocList n) cta f3
        (.assign (.index `Mean [.atIndex (.ident `row)]) (.ident `mu)) =
      .ok { f3 with memory := σ2.putCell (addr `Mean row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x row)))) } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_store1_global f3 R rfl `Mean m (.ident `row) (.ident `mu) row (mean (x row))
      (by cases hasBias <;> rfl) (eval_ident f3 `row (.integer row.val) (by cases hasBias <;> rfl))
      (eval_ident f3 `mu _ rfl)
  let σ3 := σ2.putCell (addr `Mean row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x row))))
  let f4 : Expr.Frame := { f3 with memory := σ3 }
  have hxFrag3 : ∀ j : Fin n, σ3.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (x row j)) := by
    intro j
    have h1 : fragAddr cta `x_frag j.val ≠ addr `Mean row.val := frag_ne_global
    have h2 : fragAddr cta `x_frag j.val ≠ fragAddr cta `sum_x 0 := fragAddr_ne_of_region (by name_ne)
    rw [putCell_cell_ne _ _ _ _ h1, hRed1Frame _ h2, hxFrag1 j]
  -- Step 6: for j in T.Parallel(N): diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
  obtain ⟨σ4, hdiffRun, hRanks4, hDiffRead, hDiffFrame⟩ :=
    diffSqLoop_run R cta m n hasBias row (x row) (mean (x row)) σ3 hxFrag3 n le_rfl
  have hdiffStep :
      execTileLangStmt R (forwardAllocList n) cta f4
        (.loop [`j] `T.Parallel [.pos (.integer n)]
          [.assign (.index `diff_sq [.atIndex (.ident `j)])
            (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))
                          (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)))]) =
      .ok { f4 with memory := σ4 } :=
    execStmt_parallel R (forwardAllocList n) cta f4 `j n hn _ σ4
      (by cases hasBias <;> rfl) (by intro g; rfl) hdiffRun
  let f5 : Expr.Frame := { f4 with memory := σ4 }
  have hdiffVals : ∀ j : Fin n, σ4.cell (fragAddr cta `diff_sq j.val) =
      .of .fp32 (some ((center (x row) j) ^ 2)) :=
    fun j => hDiffRead j j.isLt
  -- Step 7: T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True) via signed A5.5
  obtain ⟨σ5, hred2Run, hRanks5, hRed2Read, hRed2Frame⟩ :=
    reduceSum_frag1D cta `diff_sq `sum_sq n hn0 f5.names σ4 (fun j => (center (x row) j) ^ 2)
      (by cases hasBias <;> rfl) (by cases hasBias <;> rfl) hdiffVals
  have hred2Step :
      execTileLangStmt R (forwardAllocList n) cta f5
        (.invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok { f5 with memory := σ5 } :=
    execStmt_reduceSum R (forwardAllocList n) cta f5 `diff_sq `sum_sq σ5 hred2Run
  let f6 : Expr.Frame := { f5 with memory := σ5 }
  -- Step 8: var = sum_sq[0] / N
  have hsumSqEval : Expr.eval f6 (.index `sum_sq [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (∑ j : Fin n, (center (x row) j) ^ 2))) := by
    refine eval_index1 f6 R rfl `sum_sq (fragAddr cta `sum_sq 0) 1 (.integer 0)
      ⟨0, Nat.zero_lt_one⟩ _ (by cases hasBias <;> rfl) (eval_int f6 0 (by decide)) ?_
    simpa [f6, fragAddr] using hRed2Read
  have hvarRhs : Expr.eval f6 (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer n)) =
      .ok (.float .fp32 (some (variance (x row)))) := by
    simpa [variance, mean] using eval_fp32_div_int f6 R rfl _ n hn _ hNExact hsumSqEval
  have hvarStep :
      execTileLangStmt R (forwardAllocList n) cta f6
        (.assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer n))) =
      .ok { f6 with names := (`var, .float .fp32 (some (variance (x row)))) :: f6.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f6 `var _ (variance (x row))
      (show `var ∉ forwardAllocFixed hasBias by cases hasBias <;> decide)
      (by cases hasBias <;> rfl) hvarRhs
  let f7 : Expr.Frame := { f6 with names := (`var, .float .fp32 (some (variance (x row)))) :: f6.names }
  -- Step 9: rstd = 1.0 / T.sqrt(var + 1.0e-5)
  have hrstdRhs : Expr.eval f7
      (.binary .div (.decimal "1.0")
        (.call `T.sqrt [.pos (.binary .add (.ident `var) (.decimal "1.0e-5"))])) =
      .ok (.float .fp32 (some (invStd (x row)))) := by
    rw [← rstd_eq_invStd (x row)]
    exact eval_rstd_expr f7 R rfl (.ident `var) (variance (x row)) (eval_ident f7 `var _ rfl)
  have hrstdStep :
      execTileLangStmt R (forwardAllocList n) cta f7
        (.assign (.variable `rstd)
          (.binary .div (.decimal "1.0")
            (.call `T.sqrt [.pos (.binary .add (.ident `var) (.decimal "1.0e-5"))]))) =
      .ok { f7 with names := (`rstd, .float .fp32 (some (invStd (x row)))) :: f7.names } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_assign_var f7 `rstd _ (invStd (x row))
      (show `rstd ∉ forwardAllocFixed hasBias by cases hasBias <;> decide)
      (by cases hasBias <;> rfl) hrstdRhs
  let f8 : Expr.Frame := { f7 with names := (`rstd, .float .fp32 (some (invStd (x row)))) :: f7.names }
  -- Step 10: Rstd[row] = rstd
  have hrstdStoreStep :
      execTileLangStmt R (forwardAllocList n) cta f8
        (.assign (.index `Rstd [.atIndex (.ident `row)]) (.ident `rstd)) =
      .ok { f8 with memory := σ5.putCell (addr `Rstd row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x row)))) } := by
    simp only [execTileLangStmt, Exec.execStmt_assign]
    exact step_store1_global f8 R rfl `Rstd m (.ident `row) (.ident `rstd) row (invStd (x row))
      (by cases hasBias <;> rfl) (eval_ident f8 `row (.integer row.val) (by cases hasBias <;> rfl))
      (eval_ident f8 `rstd _ rfl)
  let σ6 := σ5.putCell (addr `Rstd row.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x row))))
  let f9 : Expr.Frame := { f8 with memory := σ6 }
  -- Helper: global addresses outside Mean[row] and Rstd[row] are unchanged from s to σ6
  have hglobal6 : ∀ (reg : Name) (off : Nat),
      addr reg off ≠ addr `Mean row.val →
      addr reg off ≠ addr `Rstd row.val →
      σ6.cell (addr reg off) = s.cell (addr reg off) := by
    intro reg off hneM hneR
    rw [putCell_cell_ne _ _ _ _ hneR, hRed2Frame _ global_ne_frag,
      hDiffFrame _ (fun _ _ => global_ne_frag), putCell_cell_ne _ _ _ _ hneM,
      hRed1Frame _ global_ne_frag, hCopyFrame _ (fun _ => global_ne_frag)]
  have hxFrag6 : ∀ j : Fin n, σ6.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (x row j)) := by
    intro j
    have hneR : fragAddr cta `x_frag j.val ≠ addr `Rstd row.val := frag_ne_global
    have hneS : fragAddr cta `x_frag j.val ≠ fragAddr cta `sum_sq 0 := fragAddr_ne_of_region (by name_ne)
    have hneD : ∀ i : Fin n, i.val < n → fragAddr cta `x_frag j.val ≠ fragAddr cta `diff_sq i.val :=
      fun _ _ => fragAddr_ne_of_region (by name_ne)
    rw [putCell_cell_ne _ _ _ _ hneR, hRed2Frame _ hneS, hDiffFrame _ hneD]
    exact hxFrag3 j
  have hw6 : ∀ j : Fin n, σ6.cell (addr `W j.val) = .of .fp32 (some (w j)) :=
    fun j => (hglobal6 `W j.val (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))).trans (hw j)
  have hb6 : ∀ b : Row n, bias = some b → ∀ j : Fin n, σ6.cell (addr `B j.val) = .of .fp32 (some (b j)) :=
    fun b hbeq j =>
      (hglobal6 `B j.val (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))).trans (hb b hbeq j)
  -- Step 11: for j in T.Parallel(N): Y[row, j] = ...
  obtain ⟨σFinal, hYRun, hRanksFinal, hYRead, hYFrame⟩ :=
    forwardYLoop_run R cta m n hasBias row (x row) w bias hbias
      (mean (x row)) (variance (x row)) (invStd (x row)) σ6 hxFrag6 hw6 hb6 n le_rfl
  have hYStep :
      execTileLangStmt R (forwardAllocList n) cta f9
        ((forwardBody n hasBias)[13]!) =
      .ok { f9 with memory := σFinal } := by
    have h13 : (forwardBody n hasBias)[13]! =
        .loop [`j] `T.Parallel [.pos (.integer n)]
          [.assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
            (let scaled := .binary .mul (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
              (.index `W [.atIndex (.ident `j)])
             if hasBias then .binary .add scaled (.index `B [.atIndex (.ident `j)]) else scaled)] := by
      cases hasBias <;> rfl
    rw [h13]
    exact execStmt_parallel R (forwardAllocList n) cta f9 `j n hn _ σFinal
      (by cases hasBias <;> rfl) (by intro g; rfl) hYRun
  -- Chain all 14 statements
  have hfull :
      (forwardBody n hasBias).foldlM (execTileLangStmt R (forwardAllocList n) cta)
        ⟨s, forwardInitNames m n hasBias row, forwardInitFixed hasBias, some (.real R)⟩ =
      .ok { f9 with memory := σFinal } := by
    have hsplit : forwardBody n hasBias = (forwardBody n hasBias).take 4 ++ (forwardBody n hasBias).drop 4 :=
      (List.take_append_drop 4 _).symm
    rw [hsplit, List.foldlM_append, hallocSteps]
    simp only [bind, Except.bind]
    have hdrop : (forwardBody n hasBias).drop 4 =
        [.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)],
         .invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
         .assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer n)),
         .assign (.index `Mean [.atIndex (.ident `row)]) (.ident `mu),
         .loop [`j] `T.Parallel [.pos (.integer n)]
           [.assign (.index `diff_sq [.atIndex (.ident `j)])
             (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))
                           (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)))],
         .invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
         .assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer n)),
         .assign (.variable `rstd)
           (.binary .div (.decimal "1.0")
             (.call `T.sqrt [.pos (.binary .add (.ident `var) (.decimal "1.0e-5"))])),
         .assign (.index `Rstd [.atIndex (.ident `row)]) (.ident `rstd),
         (forwardBody n hasBias)[13]!] := by
      cases hasBias <;> rfl
    rw [hdrop]
    simp only [List.foldlM_cons, List.foldlM_nil, bind, Except.bind]
    rw [hcopyStep]; dsimp only
    rw [hred1Step]; dsimp only
    rw [hmuStep]; dsimp only
    rw [hmeanStep]; dsimp only
    rw [hdiffStep]; dsimp only
    rw [hred2Step]; dsimp only
    rw [hvarStep]; dsimp only
    rw [hrstdStep]; dsimp only
    rw [hrstdStoreStep]; dsimp only
    rw [hYStep]; rfl
  refine ⟨σFinal, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hfull]; rfl
  · exact hRanksFinal.trans (hRanks5.trans (hRanks4.trans (hRanks2.trans hRanks1)))
  · rw [hYFrame _ (fun _ _ => addr_ne_of_region (by name_ne))]
    have hneRM : addr `Mean row.val ≠ addr `Rstd row.val := addr_ne_of_region (by name_ne)
    rw [putCell_cell_ne _ _ _ _ hneRM, hRed2Frame _ global_ne_frag,
      hDiffFrame _ (fun _ _ => global_ne_frag), putCell_cell_eq]
  · rw [hYFrame _ (fun _ _ => addr_ne_of_region (by name_ne)), putCell_cell_eq]
  · intro j
    simpa [affine, normalized, center] using hYRead j j.isLt
  · intro reg off hneM hneR hneY
    rw [hYFrame _ (fun j _ => hneY j)]
    exact hglobal6 reg off hneM hneR

/-- Sequential whole-grid execution of `forwardKernel m n hasBias` across a CTA row schedule. -/
def runForwardGrid (R : RoundingModel) (m n : Nat) (hasBias : Bool) :
    List (Fin m) → DistState → Except String DistState
  | [], s => .ok s
  | r :: rest, s => do
      let s' ← execTileLangCta R (forwardKernel m n hasBias) ⟨0, [r.val]⟩ s
      runForwardGrid R m n hasBias rest s'

private theorem runForwardGrid_prefix (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (x : Fin m → Row n) (w : Row n) (order : List (Fin m)) (hnodup : order.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ r ∈ order, ∀ j : Fin n, s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ sFinal, runForwardGrid R m n hasBias order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ r ∈ order, sFinal.cell (addr `Mean r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x r)))) ∧
      (∀ r ∈ order, sFinal.cell (addr `Rstd r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x r)))) ∧
      (∀ r ∈ order, ∀ j : Fin n, sFinal.cell (addr `Y (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (affine (x r) w bias j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ r ∈ order, addr reg off ≠ addr `Mean r.val ∧
                      addr reg off ≠ addr `Rstd r.val ∧
                      ∀ j : Fin n, addr reg off ≠ addr `Y (r.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  induction order generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, by simp, by simp, by simp⟩
  | cons r rest ih =>
    rcases List.nodup_cons.mp hnodup with ⟨hrnot, hnd_rest⟩
    obtain ⟨s', hstep, hRanks', hM', hR', hY', hFrame'⟩ :=
      forward_cta R m n hm hn0 hn hNExact hasBias bias hbias s hr x w r
        (hx r List.mem_cons_self) hw hb
    have hx' : ∀ r' ∈ rest, ∀ j : Fin n, s'.cell (addr `X (r'.val * n + j.val)) = .of .fp32 (some (x r' j)) :=
      fun r' hr' j =>
        (hFrame' `X _ (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hx r' (List.mem_cons_of_mem r hr') j)
    have hw' : ∀ j : Fin n, s'.cell (addr `W j.val) = .of .fp32 (some (w j)) :=
      fun j =>
        (hFrame' `W _ (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hw j)
    have hb' : ∀ b : Row n, bias = some b → ∀ j : Fin n, s'.cell (addr `B j.val) = .of .fp32 (some (b j)) :=
      fun b hbeq j =>
        (hFrame' `B _ (addr_ne_of_region (by name_ne)) (addr_ne_of_region (by name_ne))
          (fun _ => addr_ne_of_region (by name_ne))).trans (hb b hbeq j)
    obtain ⟨sFinal, hRun, hRanks, hM, hR, hY, hFrame⟩ :=
      ih hnd_rest s' (hRanks' ▸ hr) hx' hw' hb'
    refine ⟨sFinal, ?_, hRanks.trans hRanks', ?_, ?_, ?_, ?_⟩
    · simp only [runForwardGrid, hstep, bind, Except.bind]; exact hRun
    · intro a ha
      by_cases hm' : a ∈ rest
      · exact hM a hm'
      · have hEq : a = r := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `Mean a.val (fun b hb' => ⟨addr_ne_of_offset (fun h => hm' (Fin.ext h ▸ hb')),
          addr_ne_of_region (by name_ne), fun _ => addr_ne_of_region (by name_ne)⟩)]
        exact hM'
    · intro a ha
      by_cases hm' : a ∈ rest
      · exact hR a hm'
      · have hEq : a = r := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `Rstd a.val (fun b hb' => ⟨addr_ne_of_region (by name_ne),
          addr_ne_of_offset (fun h => hm' (Fin.ext h ▸ hb')),
          fun _ => addr_ne_of_region (by name_ne)⟩)]
        exact hR'
    · intro a ha j
      by_cases hm' : a ∈ rest
      · exact hY a hm' j
      · have hEq : a = r := (List.mem_cons.mp ha).resolve_right hm'
        subst hEq
        rw [hFrame `Y (a.val * n + j.val) (fun b hb' => ⟨addr_ne_of_region (by name_ne),
          addr_ne_of_region (by name_ne),
          fun j' => addr_ne_of_offset (rowCol_ne (fun h => hm' (h ▸ hb')))⟩)]
        exact hY' j
    · intro reg off haway
      have hrest := hFrame reg off (fun b hb' => haway b (List.mem_cons_of_mem r hb'))
      obtain ⟨h1, h2, h3⟩ := haway r List.mem_cons_self
      exact hrest.trans (hFrame' reg off h1 h2 h3)

/-- **Headline (TileLang forward LayerNorm, whole-grid, arbitrary permutation schedule).**
Covers both `layernorm_forward_bias` (`hasBias = true`, `bias = some b`) and
`layernorm_forward_nobias` (`hasBias = false`, `bias = none`). Writes exact `Mean`, `Rstd`,
and `Y = affine x w bias` across all `m × n` entries and preserves every other global address. -/
theorem forward_grid (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (x : Fin m → Row n) (w : Row n) (order : List (Fin m))
    (hnodup : order.Nodup) (hcovers : ∀ r : Fin m, r ∈ order)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ sFinal, runForwardGrid R m n hasBias order s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ r : Fin m, sFinal.cell (addr `Mean r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x r)))) ∧
      (∀ r : Fin m, sFinal.cell (addr `Rstd r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x r)))) ∧
      (∀ (r : Fin m) (j : Fin n), sFinal.cell (addr `Y (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (affine (x r) w bias j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ r : Fin m, addr reg off ≠ addr `Mean r.val) →
        (∀ r : Fin m, addr reg off ≠ addr `Rstd r.val) →
        (∀ (r : Fin m) (j : Fin n), addr reg off ≠ addr `Y (r.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) := by
  obtain ⟨sFinal, hRun, hRanks, hM, hR, hY, hFrame⟩ :=
    runForwardGrid_prefix R m n hm hn0 hn hNExact hasBias bias hbias x w order hnodup s hr
      (fun r _ => hx r) hw hb
  exact ⟨sFinal, hRun, hRanks,
    fun r => hM r (hcovers r),
    fun r => hR r (hcovers r),
    fun r => hY r (hcovers r),
    fun reg off h1 h2 h3 => hFrame reg off (fun r _ => ⟨h1 r, h2 r, h3 r⟩)⟩

/-- Canonical ascending forward grid schedule `[0, 1, ..., m - 1]`. -/
theorem forward_grid_canonical (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hNExact : R.round .fp32 (n : ℝ) = (n : ℝ))
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (x : Fin m → Row n) (w : Row n) (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ sFinal, runForwardGrid R m n hasBias (List.finRange m) s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ r : Fin m, sFinal.cell (addr `Mean r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (mean (x r)))) ∧
      (∀ r : Fin m, sFinal.cell (addr `Rstd r.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (invStd (x r)))) ∧
      (∀ (r : Fin m) (j : Fin n), sFinal.cell (addr `Y (r.val * n + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (affine (x r) w bias j))) ∧
      (∀ (reg : Name) (off : Nat),
        (∀ r : Fin m, addr reg off ≠ addr `Mean r.val) →
        (∀ r : Fin m, addr reg off ≠ addr `Rstd r.val) →
        (∀ (r : Fin m) (j : Fin n), addr reg off ≠ addr `Y (r.val * n + j.val)) →
        sFinal.cell (addr reg off) = s.cell (addr reg off)) :=
  forward_grid R m n hm hn0 hn hNExact hasBias bias hbias x w (List.finRange m)
    (List.nodup_finRange m) List.mem_finRange s hr hx hw hb

/-- **Signed A5.7 permutation-invariance for both `T.Parallel(N)` loops of `forwardKernel`.** -/
theorem forward_parallel_perm (R : RoundingModel) (cta : Cta) (row n : Nat) (muVal rstdVal : ℝ)
    (hasBias : Bool) (σ : DistState) :
    let diffIt : Fin n → Segment := fun j =>
      (Ops.writeContract (.cta cta) True {fragAddr cta `x_frag j.val} {fragAddr cta `diff_sq j.val}
        (fun f _ =>
          let xv := (Ops.readFloat .fp32 (f (fragAddr cta `x_frag j.val))).unbotD 0
          .of .fp32 (some ((xv - muVal) * (xv - muVal))))).segment
    let yIt : Fin n → Segment := fun j =>
      (Ops.writeContract (.cta cta) True
        ({fragAddr cta `x_frag j.val, addr `W j.val} ∪ if hasBias then {addr `B j.val} else ∅)
        {addr `Y (row * n + j.val)}
        (fun f _ =>
          let xv := (Ops.readFloat .fp32 (f (fragAddr cta `x_frag j.val))).unbotD 0
          let wv := (Ops.readFloat .fp32 (f (addr `W j.val))).unbotD 0
          let bv := if hasBias then (Ops.readFloat .fp32 (f (addr `B j.val))).unbotD 0 else 0
          Expr.storeCell R (.global 0) .fp32 .fp32 (some ((xv - muVal) * rstdVal * wv + bv)))).segment
    (Parallel.Obligation diffIt (List.finRange n) σ ∧
      ∀ order : List (Fin n), order.Perm (List.finRange n) →
        Parallel.runAll (order.map diffIt) σ = Parallel.runAll ((List.finRange n).map diffIt) σ) ∧
    (Parallel.Obligation yIt (List.finRange n) σ ∧
      ∀ order : List (Fin n), order.Perm (List.finRange n) →
        Parallel.runAll (order.map yIt) σ = Parallel.runAll ((List.finRange n).map yIt) σ) := by
  constructor
  · refine parallel_perm_invariant (.cta cta) (fun _ => True) _ _ _ (fun j => ?_) (fun i j hne => ?_) σ
    · refine Ops.writeContract_sound (fun _ => ⟨⟨cta, rfl⟩, ?_⟩) ?_
      · intro p hp; simp only [Set.mem_singleton_iff] at hp; subst hp
        rw [ViewName.visible_iff_accessible]; simp [fragAddr, Accessible, Agent.within, Agent.cta?]
      · intro f f' hf p _
        simp only [hf _ (Set.mem_singleton _)]
    · rw [Set.disjoint_singleton_left]
      rintro (h1 | h2)
      · exact fragAddr_ne_of_region (by name_ne) h1
      · exact fragAddr_ne_of_offset (Fin.val_ne_of_ne hne) h2
  · refine parallel_perm_invariant (.cta cta) (fun _ => True) _ _ _ (fun j => ?_) (fun i j hne => ?_) σ
    · refine Ops.writeContract_sound (fun _ => ⟨⟨cta, rfl⟩, ?_⟩) ?_
      · intro p hp; simp only [Set.mem_singleton_iff] at hp; subst hp
        rw [ViewName.visible_iff_accessible]; exact accessible_global _ _
      · intro f f' hf p _
        have hfx : f (fragAddr cta `x_frag j.val) = f' (fragAddr cta `x_frag j.val) :=
          hf _ (Or.inl (Set.mem_insert _ _))
        have hfw : f (addr `W j.val) = f' (addr `W j.val) :=
          hf _ (Or.inl (Set.mem_insert_of_mem _ (Set.mem_singleton _)))
        cases hasBias
        · simp [hfx, hfw]
        · have hfb : f (addr `B j.val) = f' (addr `B j.val) :=
            hf _ (Or.inr (Set.mem_singleton _))
          simp [hfx, hfw, hfb]
    · rw [Set.disjoint_singleton_left]
      rintro ((h1 | h2) | h3)
      · rcases h1 with hx | hw
        · exact global_ne_frag hx
        · exact addr_ne_of_region (by name_ne) hw
      · cases hasBias
        · exact h2
        · exact addr_ne_of_region (by name_ne) h2
      · exact addr_ne_of_offset (by omega) h3

/-! ## 9. End-to-end composed Forward → Backward (saved `Mean`/`Rstd` round-trip) -/

/-- **End-to-end Forward → Backward composition (TileLang, `RoundingModel.triv`).**
Runs `runForwardGrid` followed by `runBackwardXGrid` and `runBackwardAffineGrid` on the
same `DistState`, consuming the exact `Mean` and `Rstd` saved by forward, producing `Y`,
`Mean`, `Rstd`, `DX`, `DW`, and optional `DB` matching the shared LayerNorm spec. -/
theorem forward_then_backward_grid (m n : Nat) (hm0 : 0 < m) (hm : m < 2 ^ 31)
    (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hasBias : Bool) (bias : Option (Row n)) (hbias : hasBias = bias.isSome)
    (x dy : Fin m → Row n) (w : Row n)
    (rowOrder1 rowOrder2 : List (Fin m)) (colOrder : List (Fin n))
    (hnd1 : rowOrder1.Nodup) (hcov1 : ∀ r : Fin m, r ∈ rowOrder1)
    (hnd2 : rowOrder2.Nodup) (hcov2 : ∀ r : Fin m, r ∈ rowOrder2)
    (hndC : colOrder.Nodup) (hcovC : ∀ c : Fin n, c ∈ colOrder)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)))
    (hdy : ∀ (r : Fin m) (j : Fin n), s.cell (addr `DY (r.val * n + j.val)) = .of .fp32 (some (dy r j)))
    (hw : ∀ j : Fin n, s.cell (addr `W j.val) = .of .fp32 (some (w j)))
    (hb : ∀ b : Row n, bias = some b → ∀ j : Fin n, s.cell (addr `B j.val) = .of .fp32 (some (b j))) :
    ∃ s1 s2 s3,
      runForwardGrid .triv m n hasBias rowOrder1 s = .ok s1 ∧
      runBackwardXGrid .triv m n rowOrder2 s1 = .ok s2 ∧
      runBackwardAffineGrid .triv m n hasBias colOrder s2 = .ok s3 ∧
      (∀ (r : Fin m) (j : Fin n), s3.cell (addr `Y (r.val * n + j.val)) = .of .fp32 (some (affine (x r) w bias j))) ∧
      (∀ r : Fin m, s3.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r)))) ∧
      (∀ r : Fin m, s3.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r)))) ∧
      (∀ (r : Fin m) (j : Fin n), s3.cell (addr `DX (r.val * n + j.val)) = .of .fp32 (some (inputGrad (x r) w (dy r) j))) ∧
      (∀ c : Fin n, s3.cell (addr `DW c.val) = .of .fp32 (some (weightGrad x dy c))) ∧
      (hasBias = true → ∀ c : Fin n, s3.cell (addr `DB c.val) = .of .fp32 (some (biasGrad dy c))) := by
  have htriv : ∀ v : ℝ, Expr.storeCell .triv (.global 0) .fp32 .fp32 (some v) = .of .fp32 (some v) :=
    fun _ => rfl
  obtain ⟨s1, hF, hR1, hM1, hRs1, hY1, hFr1⟩ :=
    forward_grid .triv m n (Nat.le_of_lt hm) hn0 hn rfl hasBias bias hbias x w rowOrder1 hnd1 hcov1
      s hr hx hw hb
  have hx1 : ∀ (r : Fin m) (j : Fin n), s1.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (x r j)) :=
    fun r j => (hFr1 `X _ (fun _ => addr_ne_of_region (by name_ne))
      (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne))).trans (hx r j)
  have hdy1 : ∀ (r : Fin m) (j : Fin n), s1.cell (addr `DY (r.val * n + j.val)) = .of .fp32 (some (dy r j)) :=
    fun r j => (hFr1 `DY _ (fun _ => addr_ne_of_region (by name_ne))
      (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne))).trans (hdy r j)
  have hw1 : ∀ j : Fin n, s1.cell (addr `W j.val) = .of .fp32 (some (w j)) :=
    fun j => (hFr1 `W _ (fun _ => addr_ne_of_region (by name_ne))
      (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne))).trans (hw j)
  obtain ⟨s2, hBX, hR2, hDX2, hFr2⟩ :=
    backwardX_grid .triv m n (Nat.le_of_lt hm) hn0 hn rfl x dy w rowOrder2 hnd2 hcov2
      s1 (hR1 ▸ hr) hx1 hdy1 hw1 (fun r => (hM1 r).trans (htriv _)) (fun r => (hRs1 r).trans (htriv _))
  have hx2 : ∀ (r : Fin m) (c : Fin n), s2.cell (addr `X (r.val * n + c.val)) = .of .fp32 (some (x r c)) :=
    fun r c => (hFr2 `X _ (fun _ _ => addr_ne_of_region (by name_ne))).trans (hx1 r c)
  have hdy2 : ∀ (r : Fin m) (c : Fin n), s2.cell (addr `DY (r.val * n + c.val)) = .of .fp32 (some (dy r c)) :=
    fun r c => (hFr2 `DY _ (fun _ _ => addr_ne_of_region (by name_ne))).trans (hdy1 r c)
  have hM2 : ∀ r : Fin m, s2.cell (addr `Mean r.val) = .of .fp32 (some (mean (x r))) :=
    fun r => (hFr2 `Mean _ (fun _ _ => addr_ne_of_region (by name_ne))).trans ((hM1 r).trans (htriv _))
  have hRs2 : ∀ r : Fin m, s2.cell (addr `Rstd r.val) = .of .fp32 (some (invStd (x r))) :=
    fun r => (hFr2 `Rstd _ (fun _ _ => addr_ne_of_region (by name_ne))).trans ((hRs1 r).trans (htriv _))
  obtain ⟨s3, hBA, _, hDW3, hDB3, hFr3⟩ :=
    backwardAffine_grid .triv m n hm0 hm (Nat.le_of_lt hn) hasBias x dy colOrder hndC hcovC
      s2 (hR2 ▸ hR1 ▸ hr) hx2 hdy2 hM2 hRs2
  refine ⟨s1, s2, s3, hF, hBX, hBA, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r j
    rw [hFr3 `Y _ (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne)),
      hFr2 `Y _ (fun _ _ => addr_ne_of_region (by name_ne)), hY1 r j, htriv]
  · intro r
    rw [hFr3 `Mean _ (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne)),
      hM2 r]
  · intro r
    rw [hFr3 `Rstd _ (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne)),
      hRs2 r]
  · intro r j
    rw [hFr3 `DX _ (fun _ => addr_ne_of_region (by name_ne)) (fun _ _ => addr_ne_of_region (by name_ne)),
      hDX2 r j, htriv]
  · intro c; exact (hDW3 c).trans (htriv _)
  · intro hhb c; exact (hDB3 hhb c).trans (htriv _)

/-! ## 10. Negative controls (every `RoundingModel R`) -/

/-- **Negative control 3 (Bessel `N - 1` sample variance vs nanoGPT population variance `N`):**
On `x = [-1, 1]` (`N = 2`), dividing `sum_sq[0] = 2` by `N - 1 = 1` instead of `N = 2`
evaluates `rstd` to `(Real.sqrt (2 + epsilon))⁻¹`, which strictly disagrees with
`invStd ![-1, 1] = (Real.sqrt (1 + epsilon))⁻¹` for every `RoundingModel R` with
`R.round .fp32 2 = 2` and `R.round .fp32 1 = 1`. -/
theorem negative_bessel_variance_fails (R : RoundingModel)
    (h1 : R.round .fp32 (1 : ℝ) = 1) (h2 : R.round .fp32 (2 : ℝ) = 2) (s : DistState) :
    let x2 : Row 2 := ![-1, 1]
    let cta : Cta := ⟨0, [0]⟩
    let σ := s.putCell (fragAddr cta `sum_sq 0) (.of .fp32 (some (∑ j : Fin 2, (center x2 j) ^ 2)))
    let f : Expr.Frame :=
      { memory := σ
        names := [(`sum_sq, reg1 (fragAddr cta `sum_sq 0) 1)]
        floats := some (.real R) }
    let rstdOf (denom : Nat) : Value :=
      .binary .div (.decimal "1.0")
        (.call `T.sqrt [.pos (.binary .add (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer denom))
          (.decimal "1.0e-5"))])
    Expr.eval f (rstdOf 2) = .ok (.float .fp32 (some (invStd x2))) ∧
    Expr.eval f (rstdOf 1) ≠ .ok (.float .fp32 (some (invStd x2))) := by
  intro x2 cta σ f rstdOf
  have hsumEval : Expr.eval f (.index `sum_sq [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (∑ j : Fin 2, (center x2 j) ^ 2))) := by
    refine eval_index1 f R rfl `sum_sq (fragAddr cta `sum_sq 0) 1 (.integer 0) ⟨0, Nat.zero_lt_one⟩ _
      rfl (eval_int f 0 (by decide)) ?_
    change σ.cell (fragAddr cta `sum_sq 0) = _
    exact putCell_cell_eq _ _ _
  have hpop : Expr.eval f (rstdOf 2) = .ok (.float .fp32 (some (invStd x2))) := by
    have hdiv := eval_fp32_div_int f R rfl _ 2 (by decide) _ (by simpa using h2) hsumEval
    have hvarEq : (∑ j : Fin 2, (center x2 j) ^ 2) / ((2 : Nat) : ℝ) = variance x2 := rfl
    rw [hvarEq] at hdiv
    have hr := eval_rstd_expr f R rfl _ _ hdiv
    rw [rstd_eq_invStd x2] at hr
    exact hr
  have hsumVal : (∑ j : Fin 2, (center x2 j) ^ 2) = 2 := by
    have hm : mean x2 = 0 := by simp [mean, Fin.sum_univ_two, x2]
    simp [center, hm, Fin.sum_univ_two, x2]; norm_num
  have hbes : Expr.eval f (rstdOf 1) =
      .ok (.float .fp32 (some ((1 : ℝ) / ((2 : ℝ) + epsilon) ^ ((1 : ℝ) / 2)))) := by
    have hdiv := eval_fp32_div_int f R rfl _ 1 (by decide) _ (by simpa using h1) hsumEval
    have hr := eval_rstd_expr f R rfl _ _ hdiv
    simpa [rstdOf, hsumVal] using hr
  refine ⟨hpop, ?_⟩
  rw [hbes]
  intro heq
  have hval : (1 : ℝ) / ((2 : ℝ) + epsilon) ^ ((1 : ℝ) / 2) = invStd x2 := by
    injection heq with hs
    injection hs with _ hv
    exact Option.some_injective _ hv
  have hvar : variance x2 = 1 := by
    unfold variance mean; rw [hsumVal]; norm_num
  rw [← Real.sqrt_eq_rpow, one_div, invStd, hvar] at hval
  have hsq : Real.sqrt (2 + epsilon) = Real.sqrt (1 + epsilon) := inv_injective hval
  have heq2 : (2 : ℝ) + epsilon = 1 + epsilon :=
    (Real.sqrt_inj (by unfold epsilon; positivity) (by unfold epsilon; positivity)).mp hsq
  linarith

/-! ## 11. Axiom and trust-assumption audits (all must print `none`) -/

#axiomsClean forward_execCta
#axiomsClean forward_cta
#axiomsClean forward_grid
#axiomsClean forward_grid_canonical
#axiomsClean forward_parallel_perm
#axiomsClean forward_then_backward_grid
#axiomsClean negative_bessel_variance_fails

#print_trust_assumptions forward_execCta
#print_trust_assumptions forward_cta
#print_trust_assumptions forward_grid
#print_trust_assumptions forward_parallel_perm
#print_trust_assumptions forward_then_backward_grid
#print_trust_assumptions negative_bessel_variance_fails

end
end VeriTile.Bench.NanoGPT.LayerNorm.Tile.Sqrt

