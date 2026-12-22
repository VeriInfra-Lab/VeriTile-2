import bench.tilelang.examples.float_dtype_softmax.Kernels
import bench.examples.FloatDTypeSoftmax.RealCorrect
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Parallel
import VeriTile.Triton.Math.Softmax

/-! AST-driven exact-real correctness proofs for List 71 (#2585): `FloatDTypeSoftmax`.

**Dtype contract boundary:** Triton's `bench/examples/FloatDTypeSoftmax/FloatDTypeSoftmax.py`
widens FP32 inputs to `tl.float64` internally and narrows output back to `tl.float32`.
Because `T.float64` is outside the admitted 6-dtype TileLang DSL subset
(`VeriTile/TileLang/DSL/Accepted.lean`), the TileLang kernels in `Kernels.lean` use
`T.float32` input, working, and output storage, with `Consts[0] = log₂(e) = 1 / Real.log 2`
for exact `T.exp2`. Real semantics (`Spec.Real` and `CrossFrontendEquiv` at
`RoundingModel.triv`) match identically over `ℝ`; no IEEE-754 FP64-vs-FP32 rounding
equivalence or GPU execution is claimed here.

Key properties proved directly from the quoted TileLang ASTs in `Kernels.lean`:
1. **`stable_softmax_fp32` (`stable_softmax_cta`, `stable_softmax_grid`):** Uses signed
   A5.2 `Ops.copyContract`, signed A5.5 `T.reduce_max` and `T.reduce_sum` via
   `Ops.reduceLibrary`, `T.Parallel(B)` loops via A3.4-f `Expr.step` (`T.exp2` and `/`),
   and proves exact agreement with `softmaxSpec xs i = Real.exp (xs i) / ∑ j, Real.exp (xs j)`
   for every `RoundingModel R` and arbitrary `Nodup` covering schedules.
2. **`reciprocal_softmax_fp32` (`reciprocal_softmax_cta`, `reciprocal_softmax_grid`):**
   Computes shared `inv_s = 1.0 / total[0]` and `e_frag[j] * inv_s`; proves exact agreement
   with `softmaxSpec` and cell-for-cell equality with `stable_softmax_fp32`
   (`stable_eq_reciprocal_grid`).
3. **Signed A5.7 `Parallel.runAll_perm` (`output_parallel_perm`):** Order- and
   thread-assignment-invariance for the `T.Parallel(B)` global-output loop.
4. **AST-driven negative control (`unnormalized_softmax_cta`, `unnormalized_softmax_fails_spec`):**
   `unnormalizedSoftmaxKernel` executes cleanly through the same `execTileLangCta`, writes
   `Real.exp (xs j - tileMax hB xs)`, and strictly disagrees with `softmaxSpec` whenever
   `2 ≤ B`. -/
namespace VeriTile.Bench.TileLang.Examples.FloatDTypeSoftmax
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton VeriTile.Triton.TiledSoftmax

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

/-! ## 1. Exact real mathematical specification -/

def log2e : ℝ := 1 / Real.log 2

def softmaxSpec {B : Nat} (xs : Fin B → ℝ) (i : Fin B) : ℝ :=
  Real.exp (xs i) / ∑ j : Fin B, Real.exp (xs j)

theorem softmaxSpec_eq_naive {B : Nat} (xs : Fin B → ℝ) :
    softmaxSpec xs = naiveSoftmaxMath xs := rfl

private theorem exp2_mul_log2e (x : ℝ) :
    Real.exp ((x * log2e) * Real.log 2) = Real.exp x := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  rw [log2e, mul_assoc, one_div, inv_mul_cancel₀ hlog, mul_one]

private theorem sum_exp_pos {B : Nat} (hB : 0 < B) (ys : Fin B → ℝ) :
    0 < ∑ j : Fin B, Real.exp (ys j) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨⟨0, hB⟩, Finset.mem_univ _⟩

/-! ## 2. Addresses and AST-driven TileLang CTA executor -/

def addr (r : Name) (offset : Nat := 0) : Addr :=
  ⟨.global 0, ⟨r.toString⟩, offset⟩

def fragAddr (cta : Cta) (r : Name) (offset : Nat := 0) : Addr :=
  ⟨.fragment cta, ⟨r.toString⟩, offset⟩

private theorem fragAddr_ne_of_region {cta : Cta} {r₁ r₂ : Name} {o₁ o₂ : Nat}
    (h : r₁.toString ≠ r₂.toString) :
    fragAddr cta r₁ o₁ ≠ fragAddr cta r₂ o₂ := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem fragAddr_ne_of_offset {cta : Cta} {r : Name} {o₁ o₂ : Nat} (h : o₁ ≠ o₂) :
    fragAddr cta r o₁ ≠ fragAddr cta r o₂ := fun heq =>
  h (by simpa [fragAddr] using congrArg Addr.offset heq)

private theorem global_ne_frag {r₁ r₂ : Name} {cta : Cta} {o₁ o₂ : Nat} :
    addr r₁ o₁ ≠ fragAddr cta r₂ o₂ := fun heq => by
  have := congrArg Addr.space heq; cases this

private theorem addr_ne_of_region {r₁ r₂ : Name} {o₁ o₂ : Nat} (h : r₁.toString ≠ r₂.toString) :
    addr r₁ o₁ ≠ addr r₂ o₂ := fun heq =>
  h (congrArg (fun a => a.region.name) heq)

private theorem addr_ne_of_offset {r : Name} {o₁ o₂ : Nat} (h : o₁ ≠ o₂) :
    addr r o₁ ≠ addr r o₂ := fun heq =>
  h (by simpa [addr] using congrArg Addr.offset heq)

private theorem rowCol_ne {m n : Nat} {r₁ r₂ : Fin m} {j₁ j₂ : Fin n}
    (h : r₁ ≠ r₂) : r₁.val * n + j₁.val ≠ r₂.val * n + j₂.val := by
  have hn : 0 < n := Nat.zero_lt_of_lt j₁.isLt
  intro heq
  apply h
  apply Fin.ext
  have hdiv := congrArg (· / n) heq
  simpa [Nat.mul_comm _ n, Nat.mul_add_div hn, Nat.div_eq_of_lt j₁.isLt,
    Nat.div_eq_of_lt j₂.isLt] using hdiv

private theorem fragAddr_add (cta : Cta) (r : Name) (j : Nat) :
    { fragAddr cta r 0 with offset := (fragAddr cta r 0).offset + j } = fragAddr cta r j := by
  simp [fragAddr]

private theorem addr_add (r : Name) (j : Nat) :
    { addr r 0 with offset := (addr r 0).offset + j } = addr r j := by
  simp [addr]

private theorem lookup_cons_ne {α : Type} {k k' : Name} {v : α} {l : List (Name × α)}
    (h : (k == k') = Bool.false) : ((k', v) :: l).lookup k = l.lookup k := by
  simp [List.lookup, h]

private theorem putCell_cell_ne (σ : DistState) (p q : Addr) (c : MemCell) (h : q ≠ p) :
    (σ.putCell p c).cell q = σ.cell q := by simp [DistState.putCell, Function.update_of_ne h]

private theorem putCell_cell_eq (σ : DistState) (p : Addr) (c : MemCell) :
    (σ.putCell p c).cell p = c := by simp [DistState.putCell]

private def mkRegion (base : Addr) (shape dtype : Value) : Except String Expr.Region := do
  let ns ← match shape with
    | .list xs | .tuple xs => xs.mapM fun
      | .integer n => .ok n
      | _ => throw "shape needs specialization"
    | _ => throw "expected a list or tuple shape"
  let (d, i64) ← match dtype with
    | .ident `T.int32 => .ok (.int, Bool.false)
    | .ident `T.int64 => .ok (.int, Bool.true)
    | .ident `T.bool => .ok (.bool, Bool.false)
    | .ident `T.float32 => .ok (.fp32, Bool.false)
    | .ident `T.float16 => .ok (.fp16, Bool.false)
    | .ident `T.bfloat16 => .ok (.bf16, Bool.false)
    | _ => throw "expected one of the six admitted tensor dtypes"
  return { base, axes := Expr.denseAxes ns, dtype := d, int64 := i64 }

private def resolveBufferOperand (f : Expr.Frame) : Value → Except String Expr.Region
  | .ident n =>
    match f.names.lookup n with
    | some (.region r) => .ok r
    | _ => .error s!"unknown buffer {n}"
  | .index n xs => do
    let r ← match f.names.lookup n with
      | some (.region r) => .ok r
      | _ => .error s!"unknown buffer {n}"
    let subs ← Expr.subscripts f xs
    r.select subs
  | _ => .error "expected buffer name or slice"

def runLoopIters (loopVar : Name)
    (step : Expr.Frame → Except String Expr.Frame) :
    Nat → Expr.Frame → Except String Expr.Frame
  | 0, f => .ok f
  | k + 1, f => do
    let fPrev ← runLoopIters loopVar step k f
    let fIter : Expr.Frame := { fPrev with names := (loopVar, .integer k) :: fPrev.names }
    let fAfter ← step fIter
    pure { fPrev with memory := fAfter.memory }

mutual
def execTileLangStmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) : Statement → Except String Expr.Frame
  | s@(.assign (.variable n) (.call `T.alloc_fragment _)) =>
    match allocs.find? (·.name == n) with
    | some a =>
      match a.form with
      | .fragment sh ty => do
        let r ← mkRegion (a.addr cta 0 0) sh ty
        pure { f with names := (n, .region r) :: f.names, fixed := n :: f.fixed }
      | _ => Expr.step f s
    | none => .error s!"missing allocation record for {n}"
  | s@(.invoke _ _) => do
    let op ← s.tileOp
    if op.contract == `T.copy then
      let some srcV := op.operand? `src | throw "T.copy missing src"
      let some dstV := op.operand? `dst | throw "T.copy missing dst"
      let src ← resolveBufferOperand f srcV
      let dst ← resolveBufferOperand f dstV
      match (Ops.copyContract R (.cta cta) src dst).run f.memory with
      | some σ' => pure { f with memory := σ' }
      | none => .error "T.copy contract precondition failed"
    else
      match TileOpCall.run Ops.reduceLibrary (.cta cta) f.names op f.memory with
      | some σ' => pure { f with memory := σ' }
      | none => .error s!"tileOp {op.contract} contract failed"
  | s@(.loop _ _ _ body) => do
    let lf ← s.loopForm
    match lf.schedule, lf.ranges with
    | .parallel, [⟨v, .integer 0, hi, .integer 1⟩]
    | .serial, [⟨v, .integer 0, hi, .integer 1⟩] => do
      let .integer hiVal ← Expr.eval f hi | throw "loop extent must be integer"
      unless 0 ≤ hiVal do throw "negative loop extent"
      runLoopIters v (execTileLangStmts R allocs cta body) hiVal.toNat f
    | _, _ => .error "unsupported loop form"
  | s => Expr.step f s

def execTileLangStmts (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (stmts : List Statement) (f : Expr.Frame) : Except String Expr.Frame :=
  match stmts with
  | [] => .ok f
  | s :: rest => do
    let f' ← execTileLangStmt R allocs cta f s
    execTileLangStmts R allocs cta rest f'
end

def execTileLangCta (R : RoundingModel) (p : Program) (cta : Cta) (σ : DistState) :
    Except String DistState := do
  unless p.mode == .tileLang && p.accepted do throw "program not accepted in tileLang mode"
  let proc ← match p.definition with
    | .direct f => .ok f
    | .factory .. => throw "expected direct procedure"
  let pre := Params.preludeOf proc.body
  let [.kernel _ _ body, .ret (.ident result)] := proc.body.drop pre.length
    | throw "expected single launch followed by return"
  let declarations ← Params.readPrelude {} pre
  let decls := declarations.annotations
  unless (declarations.created.lookup result).isSome do throw "returned tensor not created"
  let ctx ← p.kernelContext
  let allocs ← p.allocations
  unless cta.rank < σ.numRanks do throw "CTA rank out of bounds"
  let params ← proc.params.mapM fun
    | .required n => do
      let some (sh, ty) := decls.lookup n | throw s!"missing tensor annotation for {n}"
      pure (n, Expr.Scalar.region (← mkRegion ⟨.global cta.rank, ⟨n.toString⟩, 0⟩ sh ty))
    | _ => throw "unsupported parameter form"
  let created ← declarations.created.mapM fun (n, sh, ty) => do
    pure (n, Expr.Scalar.region (← mkRegion ⟨.global cta.rank, ⟨n.toString⟩, 0⟩ sh ty))
  unless cta.pid.length == ctx.binders.length && ctx.grid.length == ctx.binders.length do
    throw "CTA pid rank mismatch"
  let mut gridBinds : List (Name × Expr.Scalar) := []
  for ((b, g), c) in (ctx.binders.zip ctx.grid).zip cta.pid do
    let .integer ext := g | throw "grid extent needs specialization"
    unless c < ext do throw "CTA coordinate out of bounds"
    gridBinds := (b, .integer c) :: gridBinds
  let fixed := params.map Prod.fst ++ created.map Prod.fst ++ ctx.binders
  unless fixed.Nodup do throw "duplicate kernel parameter/binder names"
  let initNames := gridBinds ++ params ++ created
  let f0 : Expr.Frame := ⟨σ, initNames, fixed, some (.real R)⟩
  let fEnd ← execTileLangStmts R allocs cta body f0
  pure fEnd.memory

def runSchedule {m : Nat} (R : RoundingModel) (p : Program) :
    List (Fin m) → DistState → Except String DistState
  | [], s => .ok s
  | row :: rest, s => do
    let s1 ← execTileLangCta R p ⟨0, [row.val]⟩ s
    runSchedule R p rest s1

/-! ## 3. A3.4-f `Expr.eval` / `Expr.step` and A5.2 / A5.5 primitive lemmas -/

private theorem select_1d (base : Addr) (n : Nat) (dt : TileDType) (j : Fin n) :
    ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).select [.point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + j.val }, axes := [], dtype := dt } := by
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hj0, hjn, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true, Bool.true_and, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

private theorem select_2d_point (base : Addr) (m n : Nat) (dt : TileDType) (r : Fin m) (j : Fin n) :
    ({ base := base, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := dt } : Expr.Region).select
        [.point (r.val : Int), .point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + r.val * n + j.val }, axes := [], dtype := dt } := by
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  have hj0 : decide ((0 : Int) ≤ (j.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg j.val)
  have hjn : decide ((j.val : Int) < (n : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr j.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hr0, hrm, hj0, hjn, Int.toNat_natCast, Nat.mul_one, beq_self_eq_true, Bool.true_and, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]

private theorem select_2d_row_slice_0n (rName : Name) (m n : Nat) (r : Fin m) :
    ({ base := addr rName 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 } : Expr.Region).select
        [.point (r.val : Int), .range (some 0) (some (n : Int))] =
      .ok { base := addr rName (r.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
  have hr0 : decide ((0 : Int) ≤ (r.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg r.val)
  have hrm : decide ((r.val : Int) < (m : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr r.isLt)
  unfold Expr.Region.select
  simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    hr0, hrm, Option.getD_some, sub_zero, le_refl, Int.toNat_natCast, Int.toNat_zero,
    Nat.zero_mul, Nat.add_zero, Nat.zero_add, beq_self_eq_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure, addr]
  simp

section ExprEvalHelpers
open private lookupView read assign binary floatBinary unary negate floats from VeriTile.TileLang.DSL.Expr

private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ⟨{ DistState.single default with cell := fun _ => v }, [], [], some (.real R)⟩
    { base := addr `X 0, axes := [], dtype := .fp32 }

private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num

private theorem eval_ident (f : Expr.Frame) (n : Name) (v : Expr.Scalar)
    (h : f.names.lookup n = some v) : Expr.eval f (.ident n) = .ok v := by
  simp [Expr.eval, h, pure, Except.pure]

private theorem eval_int (f : Expr.Frame) (n : Nat) (h : n < 2 ^ 31) :
    Expr.eval f (.integer n) = .ok (.integer n) := by
  have hlt : n < 2147483648 := by omega
  simp [Expr.eval, hlt, pure, Except.pure, bind, Except.bind]

private theorem eval_dec_1_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 Bool.true 1 : ℝ))) = _
  rw [ofSci_1_0]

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

private theorem eval_fp32_sub (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .sub x y) = .ok (.float .fp32 (some (a - b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_mul (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .mul x y) = .ok (.float .fp32 (some (a * b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_div (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .div x y) = .ok (.float .fp32 (some (a / b))) := by
  rw [Expr.eval, hx, hy, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .div (.float .fp32 (some a)) (.float .fp32 (some b)) =
        .ok (.float .fp32 ((Expr.Floats.real R).div (some a) (some b))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp [Expr.Floats.real, WithBot.realDiv]
  all_goals intro h; cases h

private theorem eval_real_div_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .real (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .div x y) = .ok (.float .fp32 (some (a / b))) := by
  rw [Expr.eval, hx, hy, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .div (.float .real (some a)) (.float .fp32 (some b)) =
        .ok (.float .fp32 ((Expr.Floats.real R).div (some a) (some b))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp [Expr.Floats.real, WithBot.realDiv]
  all_goals intro h; cases h

private theorem eval_exp2_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a))) :
    Expr.eval f (.call `T.exp2 [.pos x]) = .ok (.float .fp32 (some (Real.exp (a * Real.log 2)))) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hx; subst hfl
  rw [Expr.eval, hx]
  simp only [bind, Except.bind, unary, floats, pure, Except.pure]
  rfl

private theorem step_assign_var_fresh (f : Expr.Frame) (nm : Name) (rhs : Value) (v : ℝ)
    (hfresh : nm ∉ f.fixed) (hnone : f.names.lookup nm = none)
    (heval : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.variable nm) rhs) = .ok { f with names := (nm, .float .fp32 (some v)) :: f.names } := by
  rw [Expr.step, heval]
  simp only [bind, Except.bind, assign, hfresh, hnone, ↓reduceIte]
  rfl

private theorem step_store_frag1_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (cta : Cta) (buf : Name) (n : Nat)
    (idxExpr rhs : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (fragAddr cta buf j.val) (.of .fp32 (some v)) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hidx hrhs; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := fragAddr cta buf 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (fragAddr cta buf 0) n .fp32 j
  rw [Expr.step, hrhs]
  simp only [bind, Except.bind, assign, hlk, hsub, hsel]
  simp only [fragAddr, Nat.zero_add]
  with_unfolding_all rfl

private theorem step_store_global2_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (m n : Nat)
    (rExpr jExpr rhs : Value) (r : Fin m) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := addr buf 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }))
    (hr : Expr.eval f rExpr = .ok (.integer r.val))
    (hj : Expr.eval f jExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex rExpr, .atIndex jExpr]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr buf (r.val * n + j.val)) (Expr.storeCell R (.global 0) .fp32 .fp32 (some v))) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hr hj hrhs; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := addr buf 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex rExpr, .atIndex jExpr] =
      .ok [.point (r.val : Int), .point (j.val : Int)] := by
    simp [Expr.subscripts, hr, hj, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_2d_point (addr buf 0) m n .fp32 r j
  rw [Expr.step, hrhs]
  simp only [bind, Except.bind, assign, hlk, hsub, hsel]
  simp only [addr, Nat.zero_add]
  with_unfolding_all rfl

end ExprEvalHelpers

/-! ### Signed A5.2 `T.copy` and A5.5 `T.reduce_max` / `T.reduce_sum` lemmas -/

private theorem indices_1d (n : Nat) :
    Expr.indices [n] = (List.range n).map fun j => [j] := by
  simp [Expr.indices]
  induction n with
  | zero => rfl
  | succ k ih => simp [List.range_succ, ih]

private theorem pointAddr_1d (base : Addr) (n : Nat) (dt : TileDType) (j : Nat) :
    ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).pointAddr [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.pointAddr]

private theorem addrAt_1d (base : Addr) (n : Nat) (dt : TileDType) (j : Nat) :
    ({ base := base, axes := [⟨n, 1⟩], dtype := dt } : Expr.Region).addrAt [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.addrAt, Expr.offsetOf]

private theorem copy_row_to_frag (R : RoundingModel) (cta : Cta) (hrank : cta.rank = 0)
    (srcName dstName : Name) (n baseOff : Nat) (σ : DistState)
    (hsrc : ∀ j : Fin n, (σ.cell (addr srcName (baseOff + j.val))).1 = .fp32) :
    let src : Expr.Region := { base := addr srcName baseOff, axes := [⟨n, 1⟩], dtype := .fp32 }
    let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
    ∃ σ', (Ops.copyContract R (.cta cta) src dst).run σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin n, σ'.cell (fragAddr cta dstName j.val) = σ.cell (addr srcName (baseOff + j.val))) ∧
      (∀ a : Addr, (∀ j : Fin n, a ≠ fragAddr cta dstName j.val) → σ'.cell a = σ.cell a) := by
  intro src dst
  have hadm : Ops.copyAdmits (.cta cta) src dst = Bool.true := by
    unfold Ops.copyAdmits
    have hsp1 : Ops.copySpace cta src.base.space = Bool.true := by simp [src, addr, Ops.copySpace, hrank]
    have hsp2 : Ops.copySpace cta dst.base.space = Bool.true := by simp [dst, fragAddr, Ops.copySpace]
    have hdt : Ops.copyDTypes src dst = Bool.true := by simp [src, dst, Ops.copyDTypes]
    have hsh : (src.extents == dst.extents) = Bool.true := by simp [src, dst, Expr.Region.extents]
    have hfr : (!(Ops.isFragment src.base.space && Ops.isFragment dst.base.space)) = Bool.true := by
      simp [src, addr, Ops.isFragment]
    have hdisj : ∀ p ∈ src.addrs, p ∉ dst.addrs := by
      intro p hp hpd
      simp only [Expr.Region.addrs, List.mem_map] at hp hpd
      obtain ⟨_, _, rfl⟩ := hp; obtain ⟨_, _, heq⟩ := hpd
      have hsp' := congrArg Addr.space heq
      simp [src, dst, Expr.Region.addrAt, addr, fragAddr] at hsp'
    have hnd : ((Ops.copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup := by
      by_cases hn1 : n = 1
      · subst hn1; simp [Ops.copyIndices, dst, Expr.Region.extents, Expr.squeeze, Expr.indices]
      · have hsq : Expr.squeeze dst.extents = [n] := by simp [dst, Expr.Region.extents, Expr.squeeze, hn1]
        have hci : Ops.copyIndices dst = (List.range n).map (fun j => [j]) := by
          simp [Ops.copyIndices, hsq, indices_1d]
        rw [hci, List.map_map]
        apply List.Nodup.map _ List.nodup_range
        intro a b hab
        have ha : dst.addrAt (Expr.expand dst.extents [a]) = fragAddr cta dstName a := by
          simp [dst, Expr.Region.extents, Expr.expand, hn1, addrAt_1d, fragAddr]
        have hb : dst.addrAt (Expr.expand dst.extents [b]) = fragAddr cta dstName b := by
          simp [dst, Expr.Region.extents, Expr.expand, hn1, addrAt_1d, fragAddr]
        simp only [Function.comp_apply, ha, hb] at hab
        exact congrArg Addr.offset hab
    simpa [Agent.cta?, hsp1, hsp2, hdt, hsh, hfr, hnd] using hdisj
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1
    ((Ops.copyContract_run_isSome R (.cta cta) src dst σ).trans hadm)
  have hnumRanks : σ'.numRanks = σ.numRanks := by
    obtain ⟨⟨b, rfl⟩, -⟩ := (Ops.copyContract_sound R (.cta cta) src dst).confined σ σ' hrun
    rfl
  refine ⟨σ', hrun, hnumRanks, ?_, ?_⟩
  · intro j
    have hs : src.select ([j.val].map fun i => .point (Int.ofNat i)) =
        .ok { base := addr srcName (baseOff + j.val), axes := [], dtype := .fp32 } := by
      simpa [src, addr] using select_1d (addr srcName baseOff) n .fp32 j
    have hd : dst.select ([j.val].map fun i => .point (Int.ofNat i)) =
        .ok { base := fragAddr cta dstName j.val, axes := [], dtype := .fp32 } := by
      simpa [dst, fragAddr] using select_1d (fragAddr cta dstName 0) n .fp32 j
    exact Ops.copyContract_read R (.cta cta) (src := src) (dst := dst) rfl (Or.inl rfl) hrun hs hd (hsrc j)
  · intro a ha
    refine (Ops.copyContract_sound R (.cta cta) src dst).frame hrun ?_
    intro hmem
    have hcell := Ops.copyContract_writes_subset R (.cta cta) src dst σ hmem
    rw [Expr.mem_cells, Expr.Region.addrs, List.mem_map] at hcell
    obtain ⟨idx, hidx, rfl⟩ := hcell
    have hidx' : idx ∈ (List.range n).map (fun j => [j]) := by
      simpa [dst, Expr.Region.extents, indices_1d] using hidx
    rw [List.mem_map] at hidx'
    obtain ⟨j, hj, rfl⟩ := hidx'
    have hlt : j < n := List.mem_range.mp hj
    have heq : dst.addrAt [j] = fragAddr cta dstName j := by simp [dst, addrAt_1d, fragAddr]
    exact ha ⟨j, hlt⟩ heq

section ReduceOpHelpers
open private regionOperand dimOperand boolOperand from VeriTile.TileLang.Ops.Reduce

private theorem fold_sum_range {n : Nat} (hn : 0 < n) (g : Nat → ℝ) :
    Ops.ReduceKind.sum.fold ((List.range n).map fun j => (some (g j) : WithBot ℝ)) =
      some (∑ j : Fin n, g j.val) := by
  cases n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ k =>
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    unfold Ops.ReduceKind.fold
    have hfold : ∀ (init : ℝ) (l : List ℝ),
        (l.map fun r => (some r : WithBot ℝ)).foldl
          (fun acc y => Ops.lift₂ (· + ·) acc (y.map id)) (some init) =
          some (init + l.sum) := by
      intro init l
      induction l generalizing init with
      | nil => simp
      | cons a rest ih =>
        simp only [List.map_cons, List.foldl_cons, List.sum_cons]
        have hstep : Ops.lift₂ (· + ·) (some init) ((some a : WithBot ℝ).map id) = some (init + a) := rfl
        rw [hstep, ih (init + a), add_assoc]
    have hmap : ((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))) =
        ((List.range k).map fun j => g (j + 1)).map (fun r => (some r : WithBot ℝ)) := by
      rw [List.map_map]; rfl
    change (((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))).foldl
      (fun acc y => Ops.lift₂ (· + ·) acc (y.map id)) (some (g 0))) = _
    rw [hmap, hfold]
    congr 1
    rw [Fin.sum_univ_succ]
    congr 1
    clear hmap hfold
    induction k with
    | zero => simp
    | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, Fin.sum_univ_castSucc]
      simp [ih]

private theorem foldl_max_list (init : ℝ) (l : List ℝ) :
    (l.map fun r => (some r : WithBot ℝ)).foldl
      (fun acc y => Ops.lift₂ Max.max acc (y.map id)) (some init) =
      some (l.foldl Max.max init) := by
  induction l generalizing init with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.map_cons, List.foldl_cons]
    have hstep : Ops.lift₂ Max.max (some init) ((some a : WithBot ℝ).map id) =
        some (max init a) := rfl
    rw [hstep, ih (max init a)]

private theorem list_foldl_max_eq_sup' (k : Nat) (g : Nat → ℝ) :
    ((List.range k).map fun j => g (j + 1)).foldl Max.max (g 0) =
      Finset.univ.sup' ⟨(0 : Fin (k + 1)), Finset.mem_univ _⟩ (fun j : Fin (k + 1) => g j.val) := by
  induction k with
  | zero =>
    apply le_antisymm
    · exact Finset.le_sup' (fun j : Fin 1 => g j.val) (Finset.mem_univ (0 : Fin 1))
    · refine Finset.sup'_le _ _ fun j _ => ?_
      rw [Fin.eq_zero j]
      exact le_refl _
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.foldl_append, List.map_cons, List.map_nil,
        List.foldl_cons, List.foldl_nil, ih]
    apply le_antisymm
    · apply max_le
      · refine Finset.sup'_le _ _ (fun j _ => ?_)
        exact Finset.le_sup' (fun i : Fin (m + 2) => g i.val) (Finset.mem_univ j.castSucc)
      · exact Finset.le_sup' (fun i : Fin (m + 2) => g i.val) (Finset.mem_univ (Fin.last (m + 1)))
    · refine Finset.sup'_le _ _ (fun j _ => ?_)
      refine Fin.lastCases ?_ (fun i => ?_) j
      · exact le_max_right _ _
      · exact le_trans (Finset.le_sup' (fun i : Fin (m + 1) => g i.val) (Finset.mem_univ i))
          (le_max_left _ _)

private theorem fold_max_range {n : Nat} (hn : 0 < n) (g : Nat → ℝ) :
    Ops.ReduceKind.max.fold ((List.range n).map fun j => (some (g j) : WithBot ℝ)) =
      some (tileMax hn (fun j : Fin n => g j.val)) := by
  cases n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ k =>
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    unfold Ops.ReduceKind.fold
    have hmap : ((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))) =
        ((List.range k).map fun j => g (j + 1)).map (fun r => (some r : WithBot ℝ)) := by
      rw [List.map_map]; rfl
    change (((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))).foldl
      (fun acc y => Ops.lift₂ Max.max acc (y.map id)) (some (g 0))) = _
    rw [hmap, foldl_max_list, list_foldl_max_eq_sup']
    rfl

private theorem reduceMax_frag1D_zero (cta : Cta) (srcName dstName : Name) (n : Nat) (hn : 0 < n)
    (names : List (Name × Expr.Scalar)) (σ : DistState) (vs : Fin n → ℝ)
    (hsrc : names.lookup srcName = some (.region { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hdst : names.lookup dstName = some (.region { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hval : ∀ j : Fin n, σ.cell (fragAddr cta srcName j.val) = .of .fp32 (some (vs j))) :
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names
        ⟨`T.reduce_max, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
          (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩ σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some (tileMax hn vs)) ∧
      (∀ a : Addr, a ≠ fragAddr cta dstName 0 → σ'.cell a = σ.cell a) := by
  let call : TileOpCall :=
    ⟨`T.reduce_max, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
      (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩
  let src : Expr.Region := { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
  let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hbuild : Ops.reduceBuilder .max (.cta cta) names call =
      .ok (Ops.reduceContract .max (.cta cta) src dst 0 Bool.true) := by
    have hop1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hop2 : call.operand? `out = some (.ident dstName) := rfl
    have hop3 : call.operand? `dim = some (.integer 0) := rfl
    have hop4 : call.operand? `clear = some (.boolean Bool.true) := rfl
    unfold Ops.reduceBuilder
    rw [hop1, hop2, hop3, hop4]
    simp only [regionOperand, hsrc, hdst, dimOperand, boolOperand,
      src, dst, bind, pure, Except.bind, Except.pure]
    rfl
  have hrunEq : TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ =
      (Ops.reduceContract .max (.cta cta) src dst 0 Bool.true).run σ :=
    TileOpCall.run_of_build rfl hbuild σ
  have hok : Ops.ReduceOk (.cta cta) src dst 0 := by
    refine ⟨by simp [src], Or.inr (by simp [src, dst]), ?_, by simp [src, Ops.floatDType?],
      by simp [dst, Ops.floatDType?], by simp [src, dst, fragAddr, Ops.reduceSpaces],
      by simp [Agent.cta?], ?_, ?_, ?_⟩
    · simpa [src, Expr.Region.extents] using hn
    · rw [ViewName.visible_iff_accessible]; exact rfl
    · rw [ViewName.visible_iff_accessible]; exact rfl
    · simp [dst, Expr.Region.extents, Expr.indices]
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1
    ((Ops.reduceContract_run_isSome .max (.cta cta) src dst 0 Bool.true σ).mpr hok)
  have hnumRanks : σ'.numRanks = σ.numRanks := by
    obtain ⟨⟨b, rfl⟩, -⟩ := (Ops.reduceContract_sound .max (.cta cta) src dst 0 Bool.true).confined σ σ' hrun
    rfl
  refine ⟨σ', hrunEq.trans hrun, hnumRanks, ?_, ?_⟩
  · have hmem0 : [0] ∈ Expr.indices dst.extents := by simp [dst, Expr.Region.extents, Expr.indices]
    have hread := Ops.reduceContract_read .max (.cta cta) hrun hmem0
    have hdst0 : dst.pointAddr [0] = fragAddr cta dstName 0 := by simp [dst, pointAddr_1d, fragAddr]
    rw [hdst0] at hread; rw [hread]
    unfold Ops.reduceValue Ops.reduceInputs Ops.reduceSrcIdx
    simp only [src, dst, Ops.floatDType?, Option.getD_some, Expr.Region.extents,
      List.map_cons, List.map_nil, List.getD_cons_zero, List.length_cons, List.length_nil,
      lt_self_iff_false, ↓reduceIte, List.set_cons_zero]
    let g : Nat → ℝ := fun j => if h : j < n then vs ⟨j, h⟩ else 0
    have hmap : (List.range n).map (fun j =>
        Ops.readFloat .fp32 (σ.cell (Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j]))) =
        (List.range n).map (fun j => (some (g j) : WithBot ℝ)) := by
      apply List.map_congr_left
      intro j hj
      have hlt : j < n := List.mem_range.mp hj
      have hpa : Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
          fragAddr cta srcName j := by simp [pointAddr_1d, fragAddr]
      rw [hpa, hval ⟨j, hlt⟩]; simp only [g, hlt, ↓reduceDIte]; rfl
    change Ops.floatCell .fp32 (Ops.ReduceKind.max.fold _) = _
    rw [hmap]
    have hfold := fold_max_range hn g
    have hfn : (fun j : Fin n => g j.val) = vs := funext fun j => by simp [g, j.isLt]
    rw [hfn] at hfold
    exact congrArg (Ops.floatCell .fp32) hfold
  · intro a ha
    refine (Ops.reduceContract_sound .max (.cta cta) src dst 0 Bool.true).frame hrun ?_
    intro hmem
    simp only [Ops.reduceContract, Ops.writeContract, Ops.regionCells, Set.mem_setOf_eq] at hmem
    rcases hmem with ⟨o, ho, hpa⟩
    simp [dst, Expr.Region.extents, Expr.indices] at ho
    subst ho
    simp only [dst, pointAddr_1d, fragAddr, Nat.add_zero] at hpa
    exact ha hpa.symm

private theorem reduceSum_frag1D_zero (cta : Cta) (srcName dstName : Name) (n : Nat) (hn : 0 < n)
    (names : List (Name × Expr.Scalar)) (σ : DistState) (vs : Fin n → ℝ)
    (hsrc : names.lookup srcName = some (.region { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hdst : names.lookup dstName = some (.region { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hval : ∀ j : Fin n, σ.cell (fragAddr cta srcName j.val) = .of .fp32 (some (vs j))) :
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names
        ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
          (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩ σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some (∑ j : Fin n, vs j)) ∧
      (∀ a : Addr, a ≠ fragAddr cta dstName 0 → σ'.cell a = σ.cell a) := by
  let call : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
      (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩
  let src : Expr.Region := { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
  let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hbuild : Ops.reduceBuilder .sum (.cta cta) names call =
      .ok (Ops.reduceContract .sum (.cta cta) src dst 0 Bool.true) := by
    have hop1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hop2 : call.operand? `out = some (.ident dstName) := rfl
    have hop3 : call.operand? `dim = some (.integer 0) := rfl
    have hop4 : call.operand? `clear = some (.boolean Bool.true) := rfl
    unfold Ops.reduceBuilder
    rw [hop1, hop2, hop3, hop4]
    simp only [regionOperand, hsrc, hdst, dimOperand, boolOperand,
      src, dst, bind, pure, Except.bind, Except.pure]
    rfl
  have hrunEq : TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ =
      (Ops.reduceContract .sum (.cta cta) src dst 0 Bool.true).run σ :=
    TileOpCall.run_of_build rfl hbuild σ
  have hok : Ops.ReduceOk (.cta cta) src dst 0 := by
    refine ⟨by simp [src], Or.inr (by simp [src, dst]), ?_, by simp [src, Ops.floatDType?],
      by simp [dst, Ops.floatDType?], by simp [src, dst, fragAddr, Ops.reduceSpaces],
      by simp [Agent.cta?], ?_, ?_, ?_⟩
    · simpa [src, Expr.Region.extents] using hn
    · rw [ViewName.visible_iff_accessible]; exact rfl
    · rw [ViewName.visible_iff_accessible]; exact rfl
    · simp [dst, Expr.Region.extents, Expr.indices]
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1
    ((Ops.reduceContract_run_isSome .sum (.cta cta) src dst 0 Bool.true σ).mpr hok)
  have hnumRanks : σ'.numRanks = σ.numRanks := by
    obtain ⟨⟨b, rfl⟩, -⟩ := (Ops.reduceContract_sound .sum (.cta cta) src dst 0 Bool.true).confined σ σ' hrun
    rfl
  refine ⟨σ', hrunEq.trans hrun, hnumRanks, ?_, ?_⟩
  · have hmem0 : [0] ∈ Expr.indices dst.extents := by simp [dst, Expr.Region.extents, Expr.indices]
    have hread := Ops.reduceContract_read .sum (.cta cta) hrun hmem0
    have hdst0 : dst.pointAddr [0] = fragAddr cta dstName 0 := by simp [dst, pointAddr_1d, fragAddr]
    rw [hdst0] at hread; rw [hread]
    unfold Ops.reduceValue Ops.reduceInputs Ops.reduceSrcIdx
    simp only [src, dst, Ops.floatDType?, Option.getD_some, Expr.Region.extents,
      List.map_cons, List.map_nil, List.getD_cons_zero, List.length_cons, List.length_nil,
      lt_self_iff_false, ↓reduceIte, List.set_cons_zero]
    let g : Nat → ℝ := fun j => if h : j < n then vs ⟨j, h⟩ else 0
    have hmap : (List.range n).map (fun j =>
        Ops.readFloat .fp32 (σ.cell (Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j]))) =
        (List.range n).map (fun j => (some (g j) : WithBot ℝ)) := by
      apply List.map_congr_left
      intro j hj
      have hlt : j < n := List.mem_range.mp hj
      have hpa : Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
          fragAddr cta srcName j := by simp [pointAddr_1d, fragAddr]
      rw [hpa, hval ⟨j, hlt⟩]; simp only [g, hlt, ↓reduceDIte]; rfl
    change Ops.floatCell .fp32 (Ops.ReduceKind.sum.fold _) = _
    rw [hmap]
    have hfold := fold_sum_range hn g
    have hsum : (∑ j : Fin n, g j.val) = ∑ j : Fin n, vs j := by
      apply Finset.sum_congr rfl; intro j _; simp [g, j.isLt]
    rw [hsum] at hfold
    exact congrArg (Ops.floatCell .fp32) hfold
  · intro a ha
    refine (Ops.reduceContract_sound .sum (.cta cta) src dst 0 Bool.true).frame hrun ?_
    intro hmem
    simp only [Ops.reduceContract, Ops.writeContract, Ops.regionCells, Set.mem_setOf_eq] at hmem
    rcases hmem with ⟨o, ho, hpa⟩
    simp [dst, Expr.Region.extents, Expr.indices] at ho
    subst ho
    simp only [dst, pointAddr_1d, fragAddr, Nat.add_zero] at hpa
    exact ha hpa.symm

end ReduceOpHelpers

/-! ## 4. Loop lemmas for the shared prefix and output loops -/

private theorem expLoop_run (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (B : Nat) (_hB31 : B < 2 ^ 31) (f : Expr.Frame)
    (xs : Fin B → ℝ) (m : ℝ)
    (hfl : f.floats = some (.real R))
    (hxf : f.names.lookup `x_frag = some (.region { base := fragAddr cta `x_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }))
    (hef : f.names.lookup `e_frag = some (.region { base := fragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }))
    (hpk : f.names.lookup `peak = some (.region { base := fragAddr cta `peak 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hcs : f.names.lookup `Consts = some (.region { base := addr `Consts 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hxcell : ∀ j : Fin B, f.memory.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)))
    (hpkcell : f.memory.cell (fragAddr cta `peak 0) = .of .fp32 (some m))
    (hcscell : f.memory.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∀ k (_hk : k ≤ B),
      ∃ σ',
        runLoopIters `j
          (execTileLangStmts R allocs cta [
            .assign (.index `e_frag [.atIndex (.ident `j)])
              (.call `T.exp2 [.pos (.binary .mul
                (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.index `peak [.atIndex (.integer 0)]))
                (.index `Consts [.atIndex (.integer 0)]))])
          ]) k f = .ok { f with memory := σ' } ∧
        σ'.numRanks = f.memory.numRanks ∧
        (∀ j : Fin B, j.val < k →
          σ'.cell (fragAddr cta `e_frag j.val) = .of .fp32 (some (Real.exp (xs j - m)))) ∧
        (∀ a : Addr, (∀ j : Fin B, j.val < k → a ≠ fragAddr cta `e_frag j.val) →
          σ'.cell a = f.memory.cell a) := by
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨f.memory, rfl, rfl, fun _ hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    have hklt : k < B := Nat.lt_of_succ_le hk
    let jFin : Fin B := ⟨k, hklt⟩
    obtain ⟨σk, hrun, hnr, hdone, hframe⟩ := ih (Nat.le_of_lt hklt)
    let fIter : Expr.Frame := { f with memory := σk, names := (`j, .integer k) :: f.names }
    have hfl' : fIter.floats = some (.real R) := hfl
    have hxj : Expr.eval fIter (.index `x_frag [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (xs jFin))) := by
      apply eval_index1_fp32 fIter R hfl' `x_frag (fragAddr cta `x_frag 0) B (.ident `j) jFin (xs jFin)
      · exact (lookup_cons_ne (by decide)).trans hxf
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { fragAddr cta `x_frag 0 with offset := (fragAddr cta `x_frag 0).offset + jFin.val } = _
        rw [fragAddr_add, hframe _ (fun j' _ => fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        exact hxcell jFin
    have hpk0 : Expr.eval fIter (.index `peak [.atIndex (.integer 0)]) = .ok (.float .fp32 (some m)) := by
      apply eval_index1_fp32 fIter R hfl' `peak (fragAddr cta `peak 0) 1 (.integer 0) ⟨0, by decide⟩ m
      · exact (lookup_cons_ne (by decide)).trans hpk
      · exact eval_int fIter 0 (by decide)
      · change σk.cell { fragAddr cta `peak 0 with offset := (fragAddr cta `peak 0).offset + 0 } = _
        rw [fragAddr_add, hframe _ (fun j' _ => fragAddr_ne_of_region DSL.atomicName_toString_ne)]
        exact hpkcell
    have hcs0 : Expr.eval fIter (.index `Consts [.atIndex (.integer 0)]) = .ok (.float .fp32 (some log2e)) := by
      apply eval_index1_fp32 fIter R hfl' `Consts (addr `Consts 0) 1 (.integer 0) ⟨0, by decide⟩ log2e
      · exact (lookup_cons_ne (by decide)).trans hcs
      · exact eval_int fIter 0 (by decide)
      · change σk.cell { addr `Consts 0 with offset := (addr `Consts 0).offset + 0 } = _
        rw [addr_add, hframe _ (fun j' _ => global_ne_frag)]
        exact hcscell
    have hsub := eval_fp32_sub fIter R hfl' _ _ _ _ hxj hpk0
    have hmul := eval_fp32_mul fIter R hfl' _ _ _ _ hsub hcs0
    have hexp := eval_exp2_fp32 fIter R hfl' _ _ hmul
    rw [exp2_mul_log2e] at hexp
    have hstep : Expr.step fIter
        (.assign (.index `e_frag [.atIndex (.ident `j)])
          (.call `T.exp2 [.pos (.binary .mul
            (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.index `peak [.atIndex (.integer 0)]))
            (.index `Consts [.atIndex (.integer 0)]))]) ) =
        .ok { fIter with memory := σk.putCell (fragAddr cta `e_frag k) (.of .fp32 (some (Real.exp (xs jFin - m)))) } :=
      step_store_frag1_fp32 fIter R hfl' cta `e_frag B (.ident `j) _ jFin (Real.exp (xs jFin - m))
        ((lookup_cons_ne (by decide)).trans hef)
        (eval_ident fIter `j (.integer k) rfl)
        hexp
    refine ⟨σk.putCell (fragAddr cta `e_frag k) (.of .fp32 (some (Real.exp (xs jFin - m)))), ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hrun, bind, Except.bind, pure, Except.pure]
      change (execTileLangStmts R allocs cta [_] fIter) >>= (fun fAfter => .ok { f with memory := fAfter.memory }) = _
      simp only [execTileLangStmts, execTileLangStmt, bind, Except.bind, hstep]
    · simpa [DistState.putCell] using hnr
    · intro j hj
      by_cases heq : j.val = k
      · have hjEq : j = jFin := Fin.ext heq
        subst hjEq
        exact putCell_cell_eq _ _ _
      · rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset heq)]
        exact hdone j (by omega)
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jFin (Nat.lt_succ_self k))]
      exact hframe a (fun j' hj' => ha j' (Nat.lt_succ_of_lt hj'))

private theorem outDivLoop_run (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (M B : Nat) (row : Fin M) (f : Expr.Frame)
    (es : Fin B → ℝ) (tot : ℝ)
    (hfl : f.floats = some (.real R))
    (hrow : f.names.lookup `row = some (.integer row.val))
    (hef : f.names.lookup `e_frag = some (.region { base := fragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }))
    (htot : f.names.lookup `total = some (.region { base := fragAddr cta `total 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hout : f.names.lookup `Out = some (.region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }))
    (hecell : ∀ j : Fin B, f.memory.cell (fragAddr cta `e_frag j.val) = .of .fp32 (some (es j)))
    (htotcell : f.memory.cell (fragAddr cta `total 0) = .of .fp32 (some tot)) :
    ∀ k (_hk : k ≤ B),
      ∃ σ',
        runLoopIters `j
          (execTileLangStmts R allocs cta [
            .assign (.index `Out [.atIndex (.ident `row), .atIndex (.ident `j)])
              (.binary .div (.index `e_frag [.atIndex (.ident `j)]) (.index `total [.atIndex (.integer 0)]))
          ]) k f = .ok { f with memory := σ' } ∧
        σ'.numRanks = f.memory.numRanks ∧
        (∀ j : Fin B, j.val < k →
          σ'.cell (addr `Out (row.val * B + j.val)) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (es j / tot))) ∧
        (∀ a : Addr, (∀ j : Fin B, j.val < k → a ≠ addr `Out (row.val * B + j.val)) →
          σ'.cell a = f.memory.cell a) := by
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨f.memory, rfl, rfl, fun _ hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    have hklt : k < B := Nat.lt_of_succ_le hk
    let jFin : Fin B := ⟨k, hklt⟩
    obtain ⟨σk, hrun, hnr, hdone, hframe⟩ := ih (Nat.le_of_lt hklt)
    let fIter : Expr.Frame := { f with memory := σk, names := (`j, .integer k) :: f.names }
    have hfl' : fIter.floats = some (.real R) := hfl
    have hej : Expr.eval fIter (.index `e_frag [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (es jFin))) := by
      apply eval_index1_fp32 fIter R hfl' `e_frag (fragAddr cta `e_frag 0) B (.ident `j) jFin (es jFin)
      · exact (lookup_cons_ne (by decide)).trans hef
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { fragAddr cta `e_frag 0 with offset := (fragAddr cta `e_frag 0).offset + jFin.val } = _
        rw [fragAddr_add, hframe _ (fun j' _ => global_ne_frag.symm)]
        exact hecell jFin
    have htot0 : Expr.eval fIter (.index `total [.atIndex (.integer 0)]) = .ok (.float .fp32 (some tot)) := by
      apply eval_index1_fp32 fIter R hfl' `total (fragAddr cta `total 0) 1 (.integer 0) ⟨0, by decide⟩ tot
      · exact (lookup_cons_ne (by decide)).trans htot
      · exact eval_int fIter 0 (by decide)
      · change σk.cell { fragAddr cta `total 0 with offset := (fragAddr cta `total 0).offset + 0 } = _
        rw [fragAddr_add, hframe _ (fun j' _ => global_ne_frag.symm)]
        exact htotcell
    have hdiv := eval_fp32_div fIter R hfl' _ _ _ _ hej htot0
    have hstep := step_store_global2_fp32 fIter R hfl' `Out M B (.ident `row) (.ident `j) _ row jFin (es jFin / tot)
      ((lookup_cons_ne (by decide)).trans hout)
      (eval_ident fIter `row (.integer row.val) ((lookup_cons_ne (by decide)).trans hrow))
      (eval_ident fIter `j (.integer k) rfl)
      hdiv
    refine ⟨σk.putCell (addr `Out (row.val * B + k)) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (es jFin / tot))),
      ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hrun, bind, Except.bind, pure, Except.pure]
      change (execTileLangStmts R allocs cta [_] fIter) >>= (fun fAfter => .ok { f with memory := fAfter.memory }) = _
      simp only [execTileLangStmts, execTileLangStmt, bind, Except.bind, hstep]
      rfl
    · simpa [DistState.putCell] using hnr
    · intro j hj
      by_cases heq : j.val = k
      · have hjEq : j = jFin := Fin.ext heq
        subst hjEq
        exact putCell_cell_eq _ _ _
      · rw [putCell_cell_ne _ _ _ _ (addr_ne_of_offset (by omega))]
        exact hdone j (by omega)
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jFin (Nat.lt_succ_self k))]
      exact hframe a (fun j' hj' => ha j' (Nat.lt_succ_of_lt hj'))

private theorem outMulLoop_run (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (M B : Nat) (row : Fin M) (f : Expr.Frame)
    (es : Fin B → ℝ) (invS : ℝ)
    (hfl : f.floats = some (.real R))
    (hrow : f.names.lookup `row = some (.integer row.val))
    (hef : f.names.lookup `e_frag = some (.region { base := fragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }))
    (hinv : f.names.lookup `inv_s = some (.float .fp32 (some invS)))
    (hout : f.names.lookup `Out = some (.region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }))
    (hecell : ∀ j : Fin B, f.memory.cell (fragAddr cta `e_frag j.val) = .of .fp32 (some (es j))) :
    ∀ k (_hk : k ≤ B),
      ∃ σ',
        runLoopIters `j
          (execTileLangStmts R allocs cta [
            .assign (.index `Out [.atIndex (.ident `row), .atIndex (.ident `j)])
              (.binary .mul (.index `e_frag [.atIndex (.ident `j)]) (.ident `inv_s))
          ]) k f = .ok { f with memory := σ' } ∧
        σ'.numRanks = f.memory.numRanks ∧
        (∀ j : Fin B, j.val < k →
          σ'.cell (addr `Out (row.val * B + j.val)) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (es j * invS))) ∧
        (∀ a : Addr, (∀ j : Fin B, j.val < k → a ≠ addr `Out (row.val * B + j.val)) →
          σ'.cell a = f.memory.cell a) := by
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨f.memory, rfl, rfl, fun _ hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    have hklt : k < B := Nat.lt_of_succ_le hk
    let jFin : Fin B := ⟨k, hklt⟩
    obtain ⟨σk, hrun, hnr, hdone, hframe⟩ := ih (Nat.le_of_lt hklt)
    let fIter : Expr.Frame := { f with memory := σk, names := (`j, .integer k) :: f.names }
    have hfl' : fIter.floats = some (.real R) := hfl
    have hej : Expr.eval fIter (.index `e_frag [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (es jFin))) := by
      apply eval_index1_fp32 fIter R hfl' `e_frag (fragAddr cta `e_frag 0) B (.ident `j) jFin (es jFin)
      · exact (lookup_cons_ne (by decide)).trans hef
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { fragAddr cta `e_frag 0 with offset := (fragAddr cta `e_frag 0).offset + jFin.val } = _
        rw [fragAddr_add, hframe _ (fun j' _ => global_ne_frag.symm)]
        exact hecell jFin
    have hinvE : Expr.eval fIter (.ident `inv_s) = .ok (.float .fp32 (some invS)) :=
      eval_ident fIter `inv_s _ ((lookup_cons_ne (by decide)).trans hinv)
    have hmul := eval_fp32_mul fIter R hfl' _ _ _ _ hej hinvE
    have hstep := step_store_global2_fp32 fIter R hfl' `Out M B (.ident `row) (.ident `j) _ row jFin (es jFin * invS)
      ((lookup_cons_ne (by decide)).trans hout)
      (eval_ident fIter `row (.integer row.val) ((lookup_cons_ne (by decide)).trans hrow))
      (eval_ident fIter `j (.integer k) rfl)
      hmul
    refine ⟨σk.putCell (addr `Out (row.val * B + k)) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (es jFin * invS))),
      ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hrun, bind, Except.bind, pure, Except.pure]
      change (execTileLangStmts R allocs cta [_] fIter) >>= (fun fAfter => .ok { f with memory := fAfter.memory }) = _
      simp only [execTileLangStmts, execTileLangStmt, bind, Except.bind, hstep]
      rfl
    · simpa [DistState.putCell] using hnr
    · intro j hj
      by_cases heq : j.val = k
      · have hjEq : j = jFin := Fin.ext heq
        subst hjEq
        exact putCell_cell_eq _ _ _
      · rw [putCell_cell_ne _ _ _ _ (addr_ne_of_offset (by omega))]
        exact hdone j (by omega)
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jFin (Nat.lt_succ_self k))]
      exact hframe a (fun j' hj' => ha j' (Nat.lt_succ_of_lt hj'))

private theorem outRawLoop_run (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (M B : Nat) (row : Fin M) (f : Expr.Frame)
    (es : Fin B → ℝ)
    (hfl : f.floats = some (.real R))
    (hrow : f.names.lookup `row = some (.integer row.val))
    (hef : f.names.lookup `e_frag = some (.region { base := fragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }))
    (hout : f.names.lookup `Out = some (.region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }))
    (hecell : ∀ j : Fin B, f.memory.cell (fragAddr cta `e_frag j.val) = .of .fp32 (some (es j))) :
    ∀ k (_hk : k ≤ B),
      ∃ σ',
        runLoopIters `j
          (execTileLangStmts R allocs cta [
            .assign (.index `Out [.atIndex (.ident `row), .atIndex (.ident `j)])
              (.index `e_frag [.atIndex (.ident `j)])
          ]) k f = .ok { f with memory := σ' } ∧
        σ'.numRanks = f.memory.numRanks ∧
        (∀ j : Fin B, j.val < k →
          σ'.cell (addr `Out (row.val * B + j.val)) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (es j))) ∧
        (∀ a : Addr, (∀ j : Fin B, j.val < k → a ≠ addr `Out (row.val * B + j.val)) →
          σ'.cell a = f.memory.cell a) := by
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨f.memory, rfl, rfl, fun _ hj => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    have hklt : k < B := Nat.lt_of_succ_le hk
    let jFin : Fin B := ⟨k, hklt⟩
    obtain ⟨σk, hrun, hnr, hdone, hframe⟩ := ih (Nat.le_of_lt hklt)
    let fIter : Expr.Frame := { f with memory := σk, names := (`j, .integer k) :: f.names }
    have hfl' : fIter.floats = some (.real R) := hfl
    have hej : Expr.eval fIter (.index `e_frag [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (es jFin))) := by
      apply eval_index1_fp32 fIter R hfl' `e_frag (fragAddr cta `e_frag 0) B (.ident `j) jFin (es jFin)
      · exact (lookup_cons_ne (by decide)).trans hef
      · exact eval_ident fIter `j (.integer k) rfl
      · change σk.cell { fragAddr cta `e_frag 0 with offset := (fragAddr cta `e_frag 0).offset + jFin.val } = _
        rw [fragAddr_add, hframe _ (fun j' _ => global_ne_frag.symm)]
        exact hecell jFin
    have hstep := step_store_global2_fp32 fIter R hfl' `Out M B (.ident `row) (.ident `j) _ row jFin (es jFin)
      ((lookup_cons_ne (by decide)).trans hout)
      (eval_ident fIter `row (.integer row.val) ((lookup_cons_ne (by decide)).trans hrow))
      (eval_ident fIter `j (.integer k) rfl)
      hej
    refine ⟨σk.putCell (addr `Out (row.val * B + k)) (Expr.storeCell R (.global 0) .fp32 .fp32 (some (es jFin))),
      ?_, ?_, ?_, ?_⟩
    · simp only [runLoopIters, hrun, bind, Except.bind, pure, Except.pure]
      change (execTileLangStmts R allocs cta [_] fIter) >>= (fun fAfter => .ok { f with memory := fAfter.memory }) = _
      simp only [execTileLangStmts, execTileLangStmt, bind, Except.bind, hstep]
      rfl
    · simpa [DistState.putCell] using hnr
    · intro j hj
      by_cases heq : j.val = k
      · have hjEq : j = jFin := Fin.ext heq
        subst hjEq
        exact putCell_cell_eq _ _ _
      · rw [putCell_cell_ne _ _ _ _ (addr_ne_of_offset (by omega))]
        exact hdone j (by omega)
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jFin (Nat.lt_succ_self k))]
      exact hframe a (fun j' hj' => ha j' (Nat.lt_succ_of_lt hj'))

/-! ## 5. Per-CTA and whole-grid correctness theorems -/

private theorem cta_prelude_setup (R : RoundingModel) (name : Name) (M B : Nat)
    (body : List Statement) (allocs : List Allocation) (row : Fin M) (σ : DistState)
    (hacc : (mkSoftmaxProgram name M B body).accepted = Bool.true)
    (hallocs : (mkSoftmaxProgram name M B body).allocations = .ok allocs)
    (hrank : 0 < σ.numRanks) :
    execTileLangCta R (mkSoftmaxProgram name M B body) ⟨0, [row.val]⟩ σ =
      (execTileLangStmts R allocs ⟨0, [row.val]⟩ body
        ⟨σ,
          [(`row, .integer row.val),
           (`X, .region { base := addr `X 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }),
           (`Consts, .region { base := addr `Consts 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
           (`Out, .region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 })],
          [`X, `Consts, `Out, `row],
          some (.real R)⟩).map Expr.Frame.memory := by
  have hctx : (mkSoftmaxProgram name M B body).kernelContext =
      .ok ⟨[.integer M], [`row], [.integer 128, .integer 1, .integer 1]⟩ := rfl
  have hpre : Params.readPrelude {}
      [.annotate `X (.list [.integer M, .integer B]) (.ident `T.float32),
       .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
       .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer M, .integer B]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`X, .list [.integer M, .integer B], .ident `T.float32),
                            (`Consts, .list [.integer 1], .ident `T.float32)],
            created := [(`Out, .list [.integer M, .integer B], .ident `T.float32)] } := rfl
  unfold execTileLangCta
  rw [hacc, hctx, hallocs]
  have hlkOut : List.lookup `Out [(`Out, Value.list [Value.integer M, Value.integer B], Value.ident `T.float32)] =
      some (Value.list [Value.integer M, Value.integer B], Value.ident `T.float32) := rfl
  have hlkX : List.lookup `X [(`X, Value.list [Value.integer M, Value.integer B], Value.ident `T.float32),
      (`Consts, Value.list [Value.integer 1], Value.ident `T.float32)] =
      some (Value.list [Value.integer M, Value.integer B], Value.ident `T.float32) := rfl
  have hlkC : List.lookup `Consts [(`X, Value.list [Value.integer M, Value.integer B], Value.ident `T.float32),
      (`Consts, Value.list [Value.integer 1], Value.ident `T.float32)] =
      some (Value.list [Value.integer 1], Value.ident `T.float32) := rfl
  simp only [mkSoftmaxProgram, Params.preludeOf, hpre,
    List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    Bool.and_true, hrank, row.isLt, ↓reduceIte,
    List.mapM_cons, List.mapM_nil, hlkOut, hlkX, hlkC, Option.isSome_some,
    mkRegion, Expr.denseAxes, List.prod_cons, List.prod_nil, Nat.mul_one,
    List.zip, List.zipWith, List.forIn_cons, List.forIn_nil, List.map,
    List.cons_append, List.nil_append,
    bind, pure, Except.bind, Except.pure, addr, beq_self_eq_true,
    if_pos (show ([`X, `Consts, `Out, `row] : List Name).Nodup from by decide)]
  cases execTileLangStmts R allocs ⟨0, [row.val]⟩ body _ <;> rfl

private theorem exec_reduce_op (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (opName : Name) (args : List Argument) (call : TileOpCall) (σ' : DistState)
    (htop : (Statement.invoke opName args).tileOp = .ok call)
    (hne : (call.contract == `T.copy) = Bool.false)
    (hrun : TileOpCall.run Ops.reduceLibrary (.cta cta) f.names call f.memory = some σ') :
    execTileLangStmt R allocs cta f (.invoke opName args) = .ok { f with memory := σ' } := by
  simp only [execTileLangStmt, htop, hne, Bool.false_eq_true, ↓reduceIte,
    bind, Except.bind, pure, Except.pure, hrun]

private theorem exec_parallel_loop (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (v : Name) (n : Nat) (body : List Statement) (f f' : Expr.Frame)
    (hn : Expr.eval f (.integer n) = .ok (.integer n))
    (hrun : runLoopIters v (execTileLangStmts R allocs cta body) n f = .ok f') :
    execTileLangStmt R allocs cta f (.loop [v] `T.Parallel [.pos (.integer n)] body) = .ok f' := by
  have hlf : Statement.loopForm (.loop [v] `T.Parallel [.pos (.integer n)] body) =
      .ok { schedule := .parallel, ranges := [⟨v, .integer 0, .integer n, .integer 1⟩], body := body } := rfl
  simp only [execTileLangStmt, hlf, bind, Except.bind, hn, Int.toNat_natCast]
  exact hrun

private theorem exec_stmts_cons (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (s : Statement) (rest : List Statement) (f f' f'' : Expr.Frame)
    (h1 : execTileLangStmt R allocs cta f s = .ok f')
    (h2 : execTileLangStmts R allocs cta rest f' = .ok f'') :
    execTileLangStmts R allocs cta (s :: rest) f = .ok f'' := by
  simp [execTileLangStmts, h1, h2, bind, Except.bind]

/-- **Per-CTA correctness for `stable_softmax_fp32`:** for every `RoundingModel R`,
every `0 < B < 2^31`, every row `row : Fin M`, and every state `σ` holding row `xs` in `X`
and `log2e` in `Consts[0]`, `execTileLangCta` succeeds, writes `softmaxSpec xs j` to
`Out[row, j]`, and preserves all other global cells. -/
theorem stable_softmax_cta (R : RoundingModel) (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (row : Fin M) (xs : Fin B → ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin B, σ.cell (addr `X (row.val * B + j.val)) = .of .fp32 (some (xs j)))
    (hc : σ.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σ', execTileLangCta R (stableSoftmaxBound M B) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin B, σ'.cell (addr `Out (row.val * B + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (softmaxSpec xs j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin B, a ≠ addr `Out (row.val * B + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
    ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
    ⟨`peak, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`total, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [stableSoftmaxBound, cta_prelude_setup R `stable_softmax_fp32 M B (stableSoftmaxBody B) allocs row σ
    (stableSoftmaxBound_accepted M B) (stableSoftmaxBound_allocations M B) hrank]
  let names4 : List (Name × Expr.Scalar) :=
    [(`total, .region { base := fragAddr cta `total 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`peak, .region { base := fragAddr cta `peak 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`e_frag, .region { base := fragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }),
     (`Consts, .region { base := addr `Consts 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Out, .region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 })]
  let fixed4 : List Name := [`total, `peak, `e_frag, `x_frag, `X, `Consts, `Out, `row]
  let f4 : Expr.Frame := ⟨σ, names4, fixed4, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))] =
      .ok [.point (row.val : Int), .range (some 0) (some (B : Int))] := by
    have h0 : Expr.eval f4 (.integer 0) = .ok (.integer 0) := eval_int f4 0 (by decide)
    have hB' : Expr.eval f4 (.integer B) = .ok (.integer B) := eval_int f4 B hB31
    have hrow' : Expr.eval f4 (.ident `row) = .ok (.integer row.val) :=
      eval_ident f4 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hB', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f4
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))]) =
      .ok { base := addr `X (row.val * B), axes := [⟨B, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f4, names4, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M B row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag B (row.val * B) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin B, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hmax_run, hnr2, hpk2, hfr2⟩ := reduceMax_frag1D_zero cta `x_frag `peak B hB names4 σ1 xs
    rfl rfl hxf1'
  let f2 : Expr.Frame := { f4 with memory := σ2 }
  let m := tileMax hB xs
  let es : Fin B → ℝ := fun j => Real.exp (xs j - m)
  obtain ⟨σ3, hexp_run, hnr3, hef3, hfr3⟩ := expLoop_run R allocs cta B hB31 f2 xs m rfl
    rfl rfl rfl rfl
    (fun j => (hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j))
    hpk2
    ((hfr2 _ global_ne_frag).trans ((hfr1 _ (fun _ => global_ne_frag)).trans hc))
    B (le_refl B)
  obtain ⟨σ4, hsum_run, hnr4, htot4, hfr4⟩ := reduceSum_frag1D_zero cta `e_frag `total B hB names4 σ3 es
    rfl rfl (fun j => hef3 j j.isLt)
  let f4' : Expr.Frame := { f4 with memory := σ4 }
  let tot := ∑ j : Fin B, es j
  obtain ⟨σ5, hout_run, hnr5, hout5, hfr5⟩ := outDivLoop_run R allocs cta M B row f4' es tot rfl
    rfl rfl rfl rfl
    (fun j => (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hef3 j j.isLt))
    htot4
    B (le_refl B)
  have hB_eval : Expr.eval f2 (.integer B) = .ok (.integer B) := eval_int f2 B hB31
  have hB_eval' : Expr.eval f4' (.integer B) = .ok (.integer B) := eval_int f4' B hB31
  have hstmt_run : execTileLangStmts R allocs cta (stableSoftmaxBody B)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }),
         (`Consts, .region { base := addr `Consts 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Out, .region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 })],
        [`X, `Consts, `Out, `row],
        some (.real R)⟩ = .ok { f4 with memory := σ5 } := by
    unfold stableSoftmaxBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f4 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f4 _
        let dst ← resolveBufferOperand f4 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f4 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ f2 _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ1 } _ _ _ _ rfl rfl hmax_run
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ3 } _
    · exact exec_parallel_loop R allocs cta `j B _ f2 _ hB_eval hexp_run
    apply exec_stmts_cons _ _ _ _ _ _ f4' _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ3 } _ _ _ _ rfl rfl hsum_run
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ5 } _
    · exact exec_parallel_loop R allocs cta `j B _ f4' _ hB_eval' hout_run
    rfl
  refine ⟨σ5, by rw [hstmt_run]; rfl, ?_, ?_, ?_⟩
  · exact hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1)))
  · intro j
    rw [hout5 j j.isLt]
    have hst : es j / tot = softmaxSpec xs j :=
      (congrFun (naive_eq_stable xs m) j).symm
    rw [hst]
  · intro a hglob hne
    have hfr_g : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr5 a (fun j _ => hne j), hfr4 a (hfr_g `total 0), hfr3 a (fun j _ => hfr_g `e_frag j.val),
      hfr2 a (hfr_g `peak 0), hfr1 a (fun j => hfr_g `x_frag j.val)]

/-- **Per-CTA correctness for `reciprocal_softmax_fp32`:** computes shared `inv_s = 1.0 / total[0]`
and `e_frag[j] * inv_s`, matching `softmaxSpec` for every `RoundingModel R`. -/
theorem reciprocal_softmax_cta (R : RoundingModel) (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (row : Fin M) (xs : Fin B → ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin B, σ.cell (addr `X (row.val * B + j.val)) = .of .fp32 (some (xs j)))
    (hc : σ.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σ', execTileLangCta R (reciprocalSoftmaxBound M B) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin B, σ'.cell (addr `Out (row.val * B + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (softmaxSpec xs j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin B, a ≠ addr `Out (row.val * B + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
    ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
    ⟨`peak, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`total, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [reciprocalSoftmaxBound, cta_prelude_setup R `reciprocal_softmax_fp32 M B (reciprocalSoftmaxBody B) allocs row σ
    (reciprocalSoftmaxBound_accepted M B) (reciprocalSoftmaxBound_allocations M B) hrank]
  let names4 : List (Name × Expr.Scalar) :=
    [(`total, .region { base := fragAddr cta `total 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`peak, .region { base := fragAddr cta `peak 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`e_frag, .region { base := fragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }),
     (`Consts, .region { base := addr `Consts 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Out, .region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 })]
  let fixed4 : List Name := [`total, `peak, `e_frag, `x_frag, `X, `Consts, `Out, `row]
  let f4 : Expr.Frame := ⟨σ, names4, fixed4, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))] =
      .ok [.point (row.val : Int), .range (some 0) (some (B : Int))] := by
    have h0 : Expr.eval f4 (.integer 0) = .ok (.integer 0) := eval_int f4 0 (by decide)
    have hB' : Expr.eval f4 (.integer B) = .ok (.integer B) := eval_int f4 B hB31
    have hrow' : Expr.eval f4 (.ident `row) = .ok (.integer row.val) :=
      eval_ident f4 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hB', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f4
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))]) =
      .ok { base := addr `X (row.val * B), axes := [⟨B, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f4, names4, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M B row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag B (row.val * B) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin B, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hmax_run, hnr2, hpk2, hfr2⟩ := reduceMax_frag1D_zero cta `x_frag `peak B hB names4 σ1 xs
    rfl rfl hxf1'
  let f2 : Expr.Frame := { f4 with memory := σ2 }
  let m := tileMax hB xs
  let es : Fin B → ℝ := fun j => Real.exp (xs j - m)
  obtain ⟨σ3, hexp_run, hnr3, hef3, hfr3⟩ := expLoop_run R allocs cta B hB31 f2 xs m rfl
    rfl rfl rfl rfl
    (fun j => (hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j))
    hpk2
    ((hfr2 _ global_ne_frag).trans ((hfr1 _ (fun _ => global_ne_frag)).trans hc))
    B (le_refl B)
  obtain ⟨σ4, hsum_run, hnr4, htot4, hfr4⟩ := reduceSum_frag1D_zero cta `e_frag `total B hB names4 σ3 es
    rfl rfl (fun j => hef3 j j.isLt)
  let f4' : Expr.Frame := { f4 with memory := σ4 }
  let tot := ∑ j : Fin B, es j
  have hinv_eval : Expr.eval f4' (.binary .div (.decimal "1.0") (.index `total [.atIndex (.integer 0)])) =
      .ok (.float .fp32 (some (1 / tot))) := by
    apply eval_real_div_fp32 f4' R rfl
    · exact eval_dec_1_0 f4' R rfl
    · exact eval_index1_fp32 f4' R rfl `total (fragAddr cta `total 0) 1 (.integer 0) ⟨0, by decide⟩ tot
        rfl (eval_int f4' 0 (by decide)) (by simpa [f4', fragAddr] using htot4)
  have hinv_step : Expr.step f4' (.assign (.variable `inv_s)
      (.binary .div (.decimal "1.0") (.index `total [.atIndex (.integer 0)]))) =
      .ok { f4' with names := (`inv_s, .float .fp32 (some (1 / tot))) :: names4 } :=
    step_assign_var_fresh f4' `inv_s _ (1 / tot) (by simp [f4', f4, fixed4]) rfl hinv_eval
  let f5 : Expr.Frame := { f4' with names := (`inv_s, .float .fp32 (some (1 / tot))) :: names4 }
  obtain ⟨σ5, hout_run, hnr5, hout5, hfr5⟩ := outMulLoop_run R allocs cta M B row f5 es (1 / tot) rfl
    rfl rfl rfl rfl
    (fun j => (hfr4 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hef3 j j.isLt))
    B (le_refl B)
  have hB_eval : Expr.eval f2 (.integer B) = .ok (.integer B) := eval_int f2 B hB31
  have hB_eval' : Expr.eval f5 (.integer B) = .ok (.integer B) := eval_int f5 B hB31
  have hstmt_run : execTileLangStmts R allocs cta (reciprocalSoftmaxBody B)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }),
         (`Consts, .region { base := addr `Consts 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Out, .region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 })],
        [`X, `Consts, `Out, `row],
        some (.real R)⟩ = .ok { f5 with memory := σ5 } := by
    unfold reciprocalSoftmaxBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f4 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f4 _
        let dst ← resolveBufferOperand f4 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f4 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ f2 _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ1 } _ _ _ _ rfl rfl hmax_run
    apply exec_stmts_cons _ _ _ _ _ _ { f4 with memory := σ3 } _
    · exact exec_parallel_loop R allocs cta `j B _ f2 _ hB_eval hexp_run
    apply exec_stmts_cons _ _ _ _ _ _ f4' _
    · exact exec_reduce_op R allocs cta { f4 with memory := σ3 } _ _ _ _ rfl rfl hsum_run
    apply exec_stmts_cons _ _ _ _ _ _ f5 _
    · exact hinv_step
    apply exec_stmts_cons _ _ _ _ _ _ { f5 with memory := σ5 } _
    · exact exec_parallel_loop R allocs cta `j B _ f5 _ hB_eval' hout_run
    rfl
  refine ⟨σ5, by rw [hstmt_run]; rfl, ?_, ?_, ?_⟩
  · exact hnr5.trans (hnr4.trans (hnr3.trans (hnr2.trans hnr1)))
  · intro j
    rw [hout5 j j.isLt]
    have hst : es j * (1 / tot) = softmaxSpec xs j := by
      rw [mul_one_div]
      exact (congrFun (naive_eq_stable xs m) j).symm
    rw [hst]
  · intro a hglob hne
    have hfr_g : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr5 a (fun j _ => hne j), hfr4 a (hfr_g `total 0), hfr3 a (fun j _ => hfr_g `e_frag j.val),
      hfr2 a (hfr_g `peak 0), hfr1 a (fun j => hfr_g `x_frag j.val)]

/-- Generic multi-CTA covering-schedule lifting theorem for row-wise softmax kernels. -/
private theorem grid_of_cta {M B : Nat} (R : RoundingModel) (p : Program)
    (rows : Fin M → Fin B → ℝ) (spec : (Fin B → ℝ) → Fin B → ℝ)
    (hcta : ∀ (row : Fin M) (σ : DistState),
      0 < σ.numRanks →
      (∀ j : Fin B, σ.cell (addr `X (row.val * B + j.val)) = .of .fp32 (some (rows row j))) →
      σ.cell (addr `Consts 0) = .of .fp32 (some log2e) →
      ∃ σ', execTileLangCta R p ⟨0, [row.val]⟩ σ = .ok σ' ∧
        σ'.numRanks = σ.numRanks ∧
        (∀ j : Fin B, σ'.cell (addr `Out (row.val * B + j.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some (spec (rows row) j))) ∧
        (∀ a : Addr, a.space = .global 0 →
          (∀ j : Fin B, a ≠ addr `Out (row.val * B + j.val)) → σ'.cell a = σ.cell a)) :
    ∀ (sched : List (Fin M)) (_hnd : sched.Nodup) (σ : DistState),
      0 < σ.numRanks →
      (∀ (r : Fin M) (j : Fin B), σ.cell (addr `X (r.val * B + j.val)) = .of .fp32 (some (rows r j))) →
      σ.cell (addr `Consts 0) = .of .fp32 (some log2e) →
      ∃ σ', runSchedule R p sched σ = .ok σ' ∧
        σ'.numRanks = σ.numRanks ∧
        (∀ r ∈ sched, ∀ j : Fin B, σ'.cell (addr `Out (r.val * B + j.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some (spec (rows r) j))) ∧
        (∀ a : Addr, a.space = .global 0 →
          (∀ r ∈ sched, ∀ j : Fin B, a ≠ addr `Out (r.val * B + j.val)) →
          σ'.cell a = σ.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro _ σ _ _ _
    exact ⟨σ, rfl, rfl, (fun _ hr => by cases hr), (fun _ _ _ => rfl)⟩
  | cons r rest ih =>
    intro hnd σ hrank hx hc
    rw [List.nodup_cons] at hnd
    obtain ⟨hrnot, hndRest⟩ := hnd
    obtain ⟨σ1, hrun1, hnr1, hout1, hfr1⟩ := hcta r σ hrank (hx r) hc
    have hx1 : ∀ (r' : Fin M) (j : Fin B), σ1.cell (addr `X (r'.val * B + j.val)) = .of .fp32 (some (rows r' j)) :=
      fun r' j => (hfr1 _ rfl (fun _ => addr_ne_of_region DSL.atomicName_toString_ne)).trans (hx r' j)
    have hc1 : σ1.cell (addr `Consts 0) = .of .fp32 (some log2e) :=
      (hfr1 _ rfl (fun _ => addr_ne_of_region DSL.atomicName_toString_ne)).trans hc
    obtain ⟨σ2, hrun2, hnr2, hout2, hfr2⟩ := ih hndRest σ1 (hnr1.symm ▸ hrank) hx1 hc1
    refine ⟨σ2, by simp [runSchedule, hrun1, hrun2, bind, Except.bind], hnr2.trans hnr1, ?_, ?_⟩
    · intro r' hr' j
      rcases List.mem_cons.mp hr' with rfl | hmem
      · rw [hfr2 _ rfl (fun r'' hr'' j'' => addr_ne_of_offset (rowCol_ne (fun h => by subst h; exact hrnot hr'')))]
        exact hout1 j
      · exact hout2 r' hmem j
    · intro a hglob hne
      rw [hfr2 a hglob (fun r'' hr'' j'' => hne r'' (List.mem_cons_of_mem r hr'') j'')]
      exact hfr1 a hglob (fun j'' => hne r List.mem_cons_self j'')

/-- **Whole-grid correctness for `stable_softmax_fp32`** over any `Nodup` covering schedule. -/
theorem stable_softmax_grid (R : RoundingModel) (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (rows : Fin M → Fin B → ℝ) (sched : List (Fin M)) (hnd : sched.Nodup)
    (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin B), σ.cell (addr `X (r.val * B + j.val)) = .of .fp32 (some (rows r j)))
    (hc : σ.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σ', runSchedule R (stableSoftmaxBound M B) sched σ = .ok σ' ∧
      (∀ (r : Fin M) (j : Fin B), σ'.cell (addr `Out (r.val * B + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (softmaxSpec (rows r) j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ (r : Fin M) (j : Fin B), a ≠ addr `Out (r.val * B + j.val)) → σ'.cell a = σ.cell a) := by
  obtain ⟨σ', hrun, _, hout, hfr⟩ := grid_of_cta R (stableSoftmaxBound M B) rows softmaxSpec
    (fun r σ0 hr0 hx0 hc0 => stable_softmax_cta R M B hB hB31 r (rows r) σ0 hr0 hx0 hc0)
    sched hnd σ hrank hx hc
  exact ⟨σ', hrun, fun r j => hout r (hcov r) j, fun a hg hne => hfr a hg (fun r _ j => hne r j)⟩

/-- **Whole-grid correctness for `reciprocal_softmax_fp32`** over any `Nodup` covering schedule. -/
theorem reciprocal_softmax_grid (R : RoundingModel) (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (rows : Fin M → Fin B → ℝ) (sched : List (Fin M)) (hnd : sched.Nodup)
    (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin B), σ.cell (addr `X (r.val * B + j.val)) = .of .fp32 (some (rows r j)))
    (hc : σ.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σ', runSchedule R (reciprocalSoftmaxBound M B) sched σ = .ok σ' ∧
      (∀ (r : Fin M) (j : Fin B), σ'.cell (addr `Out (r.val * B + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (softmaxSpec (rows r) j))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ (r : Fin M) (j : Fin B), a ≠ addr `Out (r.val * B + j.val)) → σ'.cell a = σ.cell a) := by
  obtain ⟨σ', hrun, _, hout, hfr⟩ := grid_of_cta R (reciprocalSoftmaxBound M B) rows softmaxSpec
    (fun r σ0 hr0 hx0 hc0 => reciprocal_softmax_cta R M B hB hB31 r (rows r) σ0 hr0 hx0 hc0)
    sched hnd σ hrank hx hc
  exact ⟨σ', hrun, fun r j => hout r (hcov r) j, fun a hg hne => hfr a hg (fun r _ j => hne r j)⟩

/-- **Cell-for-cell agreement between `stable_softmax_fp32` and `reciprocal_softmax_fp32`**
over `ℝ` for every `RoundingModel R` and arbitrary covering schedule. -/
theorem stable_eq_reciprocal_grid (R : RoundingModel) (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (rows : Fin M → Fin B → ℝ) (sched : List (Fin M)) (hnd : sched.Nodup)
    (hcov : ∀ r : Fin M, r ∈ sched) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ (r : Fin M) (j : Fin B), σ.cell (addr `X (r.val * B + j.val)) = .of .fp32 (some (rows r j)))
    (hc : σ.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σS σR,
      runSchedule R (stableSoftmaxBound M B) sched σ = .ok σS ∧
      runSchedule R (reciprocalSoftmaxBound M B) sched σ = .ok σR ∧
      ∀ a : Addr, a.space = .global 0 → σS.cell a = σR.cell a := by
  obtain ⟨σS, hrS, hoS, hfS⟩ := stable_softmax_grid R M B hB hB31 rows sched hnd hcov σ hrank hx hc
  obtain ⟨σR, hrR, hoR, hfR⟩ := reciprocal_softmax_grid R M B hB hB31 rows sched hnd hcov σ hrank hx hc
  refine ⟨σS, σR, hrS, hrR, fun a hglob => ?_⟩
  by_cases h : ∃ r : Fin M, ∃ j : Fin B, a = addr `Out (r.val * B + j.val)
  · rcases h with ⟨r, j, rfl⟩
    rw [hoS r j, hoR r j]
  · push Not at h
    rw [hfS a hglob h, hfR a hglob h]

/-! ## 6. Signed A5.7 `T.Parallel` permutation / thread-assignment invariance -/

/-- One iteration `j` of the `T.Parallel(B)` output loop modeled as a signed `Ops.writeContract`
reading `fragAddr cta `e_frag j` and `fragAddr cta `total 0` and writing `addr `Out (row * B + j)`. -/
def outDivContract (R : RoundingModel) (cta : Cta) (row B : Nat) (j : Fin B) : Ops.Contract :=
  Ops.writeContract (.cta cta) (cta.rank = 0)
    {fragAddr cta `e_frag j.val, fragAddr cta `total 0}
    {addr `Out (row * B + j.val)}
    (fun f _ =>
      let ev := Ops.readFloat .fp32 (f (fragAddr cta `e_frag j.val))
      let tv := Ops.readFloat .fp32 (f (fragAddr cta `total 0))
      Expr.storeCell R (.global 0) .fp32 .fp32 (WithBot.realDiv ev tv))

def outDivIterSeg (R : RoundingModel) (cta : Cta) (row B : Nat) (j : Fin B) : Segment :=
  (outDivContract R cta row B j).segment

private theorem outDivIterSeg_keepsLocal (R : RoundingModel) (cta : Cta) (row B : Nat) (j : Fin B) :
    Parallel.KeepsLocal (outDivIterSeg R cta row B j) := by
  intro σ σ' h
  obtain ⟨-, hσ'⟩ := Ops.writeContract_run h
  rw [hσ']
  rfl

private theorem outDivIterSeg_sound (R : RoundingModel) (cta : Cta) (row B : Nat) (j : Fin B) :
    (outDivIterSeg R cta row B j).FootprintSound := by
  refine Ops.writeContract_sound (fun hrk => ⟨⟨cta, rfl⟩, fun p hp => ?_⟩) ?_
  · have hp' : p = addr `Out (row * B + j.val) := by simpa using hp
    subst hp'
    rw [ViewName.visible_iff_accessible]
    simp [addr, Accessible, hrk]
  · intro f₁ f₂ hag _ _
    have he : f₁ (fragAddr cta `e_frag j.val) = f₂ (fragAddr cta `e_frag j.val) := hag _ (by simp)
    have ht : f₁ (fragAddr cta `total 0) = f₂ (fragAddr cta `total 0) := hag _ (by simp)
    simp [he, ht]

/-- **Signed A5.7 `Parallel.runAll_perm`** for the `T.Parallel(B)` softmax output loop:
executing the `B` iterations in any permutation `perm` of `List.finRange B` yields the
exact same `DistState`. -/
theorem output_parallel_perm (R : RoundingModel) (cta : Cta) (row B : Nat)
    (perm : List (Fin B)) (hperm : perm.Perm (List.finRange B)) (σ : DistState) :
    Parallel.runAll (perm.map (outDivIterSeg R cta row B)) σ =
      Parallel.runAll ((List.finRange B).map (outDivIterSeg R cta row B)) σ := by
  have hob : Parallel.Obligation (outDivIterSeg R cta row B) (List.finRange B) σ := by
    refine ⟨List.nodup_finRange B, fun i _ => outDivIterSeg_sound R cta row B i, ?_, ?_⟩
    · intro i _ j _ hij
      rw [Set.disjoint_left]
      intro a hai haj
      have hai' : a = addr `Out (row * B + i.val) := by
        simpa [outDivIterSeg, outDivContract, Ops.Contract.segment, Ops.writeContract] using hai
      subst hai'
      simp only [outDivIterSeg, outDivContract, Ops.Contract.segment, Ops.writeContract,
        Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at haj
      rcases haj with (h1 | h2) | h3
      · exact global_ne_frag h1
      · exact global_ne_frag h2
      · have hoff := congrArg Addr.offset h3
        simp only [addr] at hoff
        exact hij (Fin.ext (by omega))
    · intro i _ j _ _
      exact Or.inr ⟨outDivIterSeg_keepsLocal R cta row B i, outDivIterSeg_keepsLocal R cta row B j⟩
  exact Parallel.runAll_perm hob hperm

/-! ## 7. AST-driven negative control (`unnormalized_softmax_fp32`) -/

/-- Exact execution of the negative control `unnormalized_softmax_fp32`: writes
`Real.exp (xs j - tileMax hB xs)` (without dividing by the sum of exponentials). -/
theorem unnormalized_softmax_cta (R : RoundingModel) (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (row : Fin M) (xs : Fin B → ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin B, σ.cell (addr `X (row.val * B + j.val)) = .of .fp32 (some (xs j)))
    (hc : σ.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σ', execTileLangCta R (unnormalizedSoftmaxBound M B) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      (∀ j : Fin B, σ'.cell (addr `Out (row.val * B + j.val)) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (Real.exp (xs j - tileMax hB xs)))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ j : Fin B, a ≠ addr `Out (row.val * B + j.val)) → σ'.cell a = σ.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation := [
    ⟨`x_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
    ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
    ⟨`peak, .fragment (.list [.integer 1]) (.ident `T.float32)⟩
  ]
  rw [unnormalizedSoftmaxBound, cta_prelude_setup R `unnormalized_softmax_fp32 M B (unnormalizedSoftmaxBody B) allocs row σ
    (unnormalizedSoftmaxBound_accepted M B) (unnormalizedSoftmaxBound_allocations M B) hrank]
  let names3 : List (Name × Expr.Scalar) :=
    [(`peak, .region { base := fragAddr cta `peak 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`e_frag, .region { base := fragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }),
     (`x_frag, .region { base := fragAddr cta `x_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }),
     (`row, .integer row.val),
     (`X, .region { base := addr `X 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }),
     (`Consts, .region { base := addr `Consts 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`Out, .region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 })]
  let fixed3 : List Name := [`peak, `e_frag, `x_frag, `X, `Consts, `Out, `row]
  let f3 : Expr.Frame := ⟨σ, names3, fixed3, some (.real R)⟩
  have hcopy_sub : Expr.subscripts f3 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))] =
      .ok [.point (row.val : Int), .range (some 0) (some (B : Int))] := by
    have h0 : Expr.eval f3 (.integer 0) = .ok (.integer 0) := eval_int f3 0 (by decide)
    have hB' : Expr.eval f3 (.integer B) = .ok (.integer B) := eval_int f3 B hB31
    have hrow' : Expr.eval f3 (.ident `row) = .ok (.integer row.val) :=
      eval_ident f3 `row (.integer row.val) rfl
    simp [Expr.subscripts, hrow', h0, hB', bind, pure, Except.bind, Except.pure]; rfl
  have hcopy_src : resolveBufferOperand f3
      (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer B))]) =
      .ok { base := addr `X (row.val * B), axes := [⟨B, 1⟩], dtype := .fp32 } := by
    simp only [resolveBufferOperand, f3, names3, List.lookup, bind, Except.bind, hcopy_sub]
    exact select_2d_row_slice_0n `X M B row
  obtain ⟨σ1, hcopy_run, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_frag B (row.val * B) σ
    (fun j => by rw [hx j]; rfl)
  have hxf1' : ∀ j : Fin B, σ1.cell (fragAddr cta `x_frag j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hmax_run, hnr2, hpk2, hfr2⟩ := reduceMax_frag1D_zero cta `x_frag `peak B hB names3 σ1 xs
    rfl rfl hxf1'
  let f2 : Expr.Frame := { f3 with memory := σ2 }
  let m := tileMax hB xs
  let es : Fin B → ℝ := fun j => Real.exp (xs j - m)
  obtain ⟨σ3, hexp_run, hnr3, hef3, hfr3⟩ := expLoop_run R allocs cta B hB31 f2 xs m rfl
    rfl rfl rfl rfl
    (fun j => (hfr2 _ (fragAddr_ne_of_region DSL.atomicName_toString_ne)).trans (hxf1' j))
    hpk2
    ((hfr2 _ global_ne_frag).trans ((hfr1 _ (fun _ => global_ne_frag)).trans hc))
    B (le_refl B)
  let f3' : Expr.Frame := { f3 with memory := σ3 }
  obtain ⟨σ4, hout_run, hnr4, hout4, hfr4⟩ := outRawLoop_run R allocs cta M B row f3' es rfl
    rfl rfl rfl (fun j => hef3 j j.isLt) B (le_refl B)
  have hB_eval : Expr.eval f2 (.integer B) = .ok (.integer B) := eval_int f2 B hB31
  have hB_eval' : Expr.eval f3' (.integer B) = .ok (.integer B) := eval_int f3' B hB31
  have hstmt_run : execTileLangStmts R allocs cta (unnormalizedSoftmaxBody B)
      ⟨σ,
        [(`row, .integer row.val),
         (`X, .region { base := addr `X 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 }),
         (`Consts, .region { base := addr `Consts 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
         (`Out, .region { base := addr `Out 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .fp32 })],
        [`X, `Consts, `Out, `row],
        some (.real R)⟩ = .ok { f3 with memory := σ4 } := by
    unfold unnormalizedSoftmaxBody
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ _ _ rfl
    apply exec_stmts_cons _ _ _ _ _ _ { f3 with memory := σ1 } _
    · have hdst_xf : resolveBufferOperand f3 (.ident `x_frag) =
          .ok { base := fragAddr cta `x_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 } := rfl
      change (do
        let src ← resolveBufferOperand f3 _
        let dst ← resolveBufferOperand f3 (.ident `x_frag)
        match (Ops.copyContract R (.cta cta) src dst).run σ with
        | some σ' => pure { f3 with memory := σ' }
        | none => .error "T.copy contract precondition failed") = _
      rw [hcopy_src, hdst_xf]
      simp only [bind, Except.bind, pure, Except.pure, hcopy_run]
    apply exec_stmts_cons _ _ _ _ _ _ f2 _
    · exact exec_reduce_op R allocs cta { f3 with memory := σ1 } _ _ _ _ rfl rfl hmax_run
    apply exec_stmts_cons _ _ _ _ _ _ f3' _
    · exact exec_parallel_loop R allocs cta `j B _ f2 _ hB_eval hexp_run
    apply exec_stmts_cons _ _ _ _ _ _ { f3 with memory := σ4 } _
    · exact exec_parallel_loop R allocs cta `j B _ f3' _ hB_eval' hout_run
    rfl
  refine ⟨σ4, by rw [hstmt_run]; rfl, hnr4.trans (hnr3.trans (hnr2.trans hnr1)), ?_, ?_⟩
  · intro j; exact hout4 j j.isLt
  · intro a hglob hne
    have hfr_g : ∀ (r : Name) (o : Nat), a ≠ fragAddr cta r o := by
      intro r o heq; rw [heq] at hglob; cases hglob
    rw [hfr4 a (fun j _ => hne j), hfr3 a (fun j _ => hfr_g `e_frag j.val),
      hfr2 a (hfr_g `peak 0), hfr1 a (fun j => hfr_g `x_frag j.val)]

/-- **Negative-control failure theorem:** for any `2 ≤ B < 2^31` and ANY row `xs : Fin B → ℝ`,
`unnormalized_softmax_fp32` strictly violates `softmaxSpec` at every lane `j` (its output
exceeds `softmaxSpec xs j` because `∑ k, exp(xs k - max xs) > 1`). -/
theorem unnormalized_softmax_fails_spec (M B : Nat) (hB2 : 2 ≤ B) (hB31 : B < 2 ^ 31)
    (row : Fin M) (xs : Fin B → ℝ) (σ : DistState)
    (hrank : 0 < σ.numRanks)
    (hx : ∀ j : Fin B, σ.cell (addr `X (row.val * B + j.val)) = .of .fp32 (some (xs j)))
    (hc : σ.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σ', execTileLangCta .triv (unnormalizedSoftmaxBound M B) ⟨0, [row.val]⟩ σ = .ok σ' ∧
      ∀ j : Fin B, σ'.cell (addr `Out (row.val * B + j.val)) ≠
        Expr.storeCell .triv (.global 0) .fp32 .fp32 (some (softmaxSpec xs j)) := by
  have hB : 0 < B := by omega
  obtain ⟨σ', hrun, _, hout, _⟩ := unnormalized_softmax_cta .triv M B hB hB31 row xs σ hrank hx hc
  refine ⟨σ', hrun, fun j heq => ?_⟩
  rw [hout j] at heq
  have hval : Real.exp (xs j - tileMax hB xs) = softmaxSpec xs j := by
    have h0 := congrArg (Ops.readFloat .fp32) heq
    have hread : ∀ r : ℝ, Ops.readFloat .fp32 (Expr.storeCell .triv (.global 0) .fp32 .fp32 (some r)) = some r :=
      fun _ => rfl
    rw [hread, hread] at h0
    exact Option.some.inj h0
  have hst : softmaxSpec xs j =
      Real.exp (xs j - tileMax hB xs) / ∑ k : Fin B, Real.exp (xs k - tileMax hB xs) :=
    congrFun (naive_eq_stable xs (tileMax hB xs)) j
  rw [hst] at hval
  have hexp_pos : 0 < Real.exp (xs j - tileMax hB xs) := Real.exp_pos _
  -- Find an index attaining tileMax and another distinct index (since B ≥ 2)
  obtain ⟨kmax, _, hkmax⟩ := Finset.exists_mem_eq_sup' ⟨⟨0, hB⟩, Finset.mem_univ _⟩ xs
  have hkmax_eq : xs kmax = tileMax hB xs := hkmax.symm
  let kother : Fin B := if kmax.val = 0 then ⟨1, by omega⟩ else ⟨0, hB⟩
  have hkne : kother ≠ kmax := by
    intro h
    dsimp only [kother] at h
    split_ifs at h with h0
    · have := congrArg Fin.val h; dsimp at this; omega
    · exact h0 (congrArg Fin.val h).symm
  have htot_gt_one : 1 < ∑ k : Fin B, Real.exp (xs k - tileMax hB xs) := by
    have hsub : ({kmax, kother} : Finset (Fin B)) ⊆ Finset.univ := Finset.subset_univ _
    have hle := Finset.sum_le_sum_of_subset_of_nonneg (f := fun k => Real.exp (xs k - tileMax hB xs))
      hsub (fun k _ _ => (Real.exp_pos _).le)
    rw [Finset.sum_pair hkne.symm] at hle
    have h1 : Real.exp (xs kmax - tileMax hB xs) = 1 := by rw [hkmax_eq, sub_self, Real.exp_zero]
    have h2 : 0 < Real.exp (xs kother - tileMax hB xs) := Real.exp_pos _
    linarith
  have hlt : Real.exp (xs j - tileMax hB xs) / ∑ k : Fin B, Real.exp (xs k - tileMax hB xs) <
      Real.exp (xs j - tileMax hB xs) :=
    div_lt_self hexp_pos htot_gt_one
  linarith

end
end VeriTile.Bench.TileLang.Examples.FloatDTypeSoftmax
