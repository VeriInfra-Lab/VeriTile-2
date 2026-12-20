import bench.tilelang.examples.logsumexp.Kernels
import bench.examples.StableLogSumExp.RealCorrect
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Parallel
import VeriTile.TileLang.DSL.RegionName
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Real-semantics correctness proofs for the K-L.5 `StableLogSumExp` TileLang worked example
(#232), matching `bench/tilelang/examples/logsumexp/Kernels.lean`,
`bench/tilelang/examples/SELECTION.md`, and the existing Triton specification in
`bench/examples/StableLogSumExp/RealCorrect.lean` (reused UNCHANGED).

Covers:
1. AST-driven CTA executor (`execTileLangStmt`, `execTileLangCta`, `runSchedule`) executing
   directly from the quoted `Program` AST via signed A5.2 `Ops.copyContract`, signed A5.5
   `TileOpCall.run Ops.reduceLibrary`, signed A5.7 `Parallel.Obligation` / `Parallel.runAll_perm`,
   and A3.4-f `Expr.step` (no tag-equality dispatch).
2. Exact mathematical specification `logSumExpSpec` (`Real.log (∑ j : Fin n, Real.exp (xs j))`)
   and shift-invariance theorems (`logSumExpSpec_shift`, `stable_logSumExp_identity`).
3. Per-CTA and arbitrary `Nodup` covering-schedule whole-grid correctness with full exterior
   frame preservation for ALL THREE positive kernels:
   - `direct_logsumexp` (`direct_logsumexp_cta`, `direct_logsumexp_grid`)
   - `stable_logsumexp` (`stable_logsumexp_cta`, `stable_logsumexp_grid`)
   - `guarded_logsumexp` (`guarded_logsumexp_cta`, `guarded_logsumexp_grid`), covering all three
     branch regimes (`keep`, `simplify`, `fallback`).
4. Cell-for-cell agreement across all three positive kernels for every `RoundingModel R`
   (`logsumexp_variants_agree_grid`), signed A5.7 `T.Parallel` permutation & thread-assignment
   independence (`stable_logsumexp_parallel_perm`), and cross-frontend real-semantics agreement
   with `VeriTile.Bench.Examples.StableLogSumExpCorrect` (`logsumexp_agrees_with_triton_spec`).
5. AST-driven negative controls:
   - `logsumexp_missing_max_disagrees`: strictly disagrees whenever `rowMax hn xs ≠ 0`.
   - `logsumexp_wrong_reduce_disagrees`: strictly disagrees for EVERY row whenever `2 ≤ n`.
   - `stable_logsumexp_fast_math_rejected`: `TL_ENABLE_FAST_MATH: True` is rejected by
     `Program.fastMath = some Bool.false`.

Model boundaries: exact real arithmetic with rounding abstracted at global store via
`RoundingModel R`; `Consts = [1 / Real.log 2, Real.log 2]` supplies exact constants for
`T.exp2`/`T.log2`; `0 < n` guarantees non-empty rows so `-∞` masked max does not arise.
No IEEE-754 rounding error bound or GPU execution is claimed here. -/
namespace VeriTile.Bench.TileLang.Examples.LogSumExp

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open scoped VeriTile.Triton.KernelIO₁

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## 1. Mathematical specification, shift invariance, and addresses -/

/-- Base-2 logarithm of `e`: `log₂(e) = 1 / ln(2)`. -/
def log2e : ℝ := 1 / Real.log 2

/-- Natural logarithm of `2`: `ln(2)`. -/
def ln2 : ℝ := Real.log 2

/-- Exact mathematical LogSumExp specification matching
`bench/examples/StableLogSumExp/RealCorrect.lean`. -/
def logSumExpSpec {n : Nat} (xs : Fin n → ℝ) : ℝ :=
  Real.log (∑ j : Fin n, Real.exp (xs j))

/-- Row maximum over a non-empty row (`0 < n`). -/
def rowMax {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) : ℝ :=
  Finset.univ.sup' (Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩) xs

theorem le_rowMax {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) (j : Fin n) :
    xs j ≤ rowMax hn xs :=
  Finset.le_sup' xs (Finset.mem_univ j)

theorem exists_eq_rowMax {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) :
    ∃ j : Fin n, rowMax hn xs = xs j := by
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩) xs
  exact ⟨j, hj⟩

theorem sum_exp_pos {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) :
    0 < ∑ j : Fin n, Real.exp (xs j) :=
  Finset.sum_pos (fun j _ => Real.exp_pos (xs j)) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hn⟩⟩)

/-- Shift-invariance of `logSumExpSpec`: adding a constant `c` to every element shifts the
result by `c`. -/
theorem logSumExpSpec_shift {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) (c : ℝ) :
    logSumExpSpec (fun j => xs j + c) = logSumExpSpec xs + c := by
  unfold logSumExpSpec
  have hsum : (∑ j : Fin n, Real.exp (xs j + c)) =
      (∑ j : Fin n, Real.exp (xs j)) * Real.exp c := by
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro j _
    rw [Real.exp_add]
  rw [hsum, Real.log_mul (sum_exp_pos hn xs).ne' (Real.exp_pos c).ne', Real.log_exp]

/-- Core stability identity: for any shift `m` (in particular `rowMax hn xs`),
`m + log(∑ exp(x_j - m)) = log(∑ exp(x_j))`. -/
theorem stable_logSumExp_identity {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) (m : ℝ) :
    m + Real.log (∑ j : Fin n, Real.exp (xs j - m)) = logSumExpSpec xs := by
  have h := logSumExpSpec_shift hn (fun j => xs j - m) m
  have hfn : (fun j : Fin n => xs j - m + m) = xs := by funext j; ring
  rw [hfn] at h
  unfold logSumExpSpec at h ⊢
  linarith

/-- Global memory address on rank 0 at buffer `name` and element offset `off`. -/
def addr (name : Name) (off : Nat := 0) : Addr :=
  ⟨.global 0, ⟨name.toString⟩, off⟩

/-- CTA-private fragment address for buffer `name` at offset `off`. -/
def fragAddr (cta : Cta) (name : Name) (off : Nat := 0) : Addr :=
  ⟨.fragment cta, ⟨name.toString⟩, off⟩

theorem addr_ne_of_region {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : addr a i ≠ addr b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

theorem addr_ne_of_offset {a : Name} {i j : Nat}
    (h : i ≠ j) : addr a i ≠ addr a j :=
  fun heq => h (congrArg Addr.offset heq)

private theorem fragAddr_ne_of_region {cta : Cta} {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : fragAddr cta a i ≠ fragAddr cta b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

private theorem fragAddr_ne_of_offset {cta : Cta} {a : Name} {i j : Nat}
    (h : i ≠ j) : fragAddr cta a i ≠ fragAddr cta a j :=
  fun heq => h (congrArg Addr.offset heq)

private theorem global_ne_frag {cta : Cta} {a b : Name} {i j : Nat} :
    addr a i ≠ fragAddr cta b j := by
  intro heq; cases congrArg Addr.space heq

private theorem frag_ne_global {cta : Cta} {a b : Name} {i j : Nat} :
    fragAddr cta a i ≠ addr b j := global_ne_frag.symm

@[simp] private theorem putCell_cell_eq (σ : DistState) (p : Addr) (c : MemCell) :
    (σ.putCell p c).cell p = c := by simp [DistState.putCell]

private theorem putCell_cell_ne (σ : DistState) (p q : Addr) (c : MemCell) (h : q ≠ p) :
    (σ.putCell p c).cell q = σ.cell q := by simp [DistState.putCell, Function.update_of_ne h]

/-! ## 2. AST-driven TileLang CTA executor (A3.4-f + A5.2 + A5.5 + A5.7) -/

/-- Resolve a buffer operand (`ident` or indexed slice/point) in `f` to a concrete `Expr.Region`. -/
def resolveBufferOperand (f : Expr.Frame) : Value → Except String Expr.Region
  | .ident n => match f.names.lookup n with
      | some (.region r) => .ok r
      | _ => .error s!"unknown buffer {n}"
  | .index n idxs => do
      let view ← match f.names.lookup n with
        | some (.region r) => .ok r
        | _ => .error s!"unknown buffer {n}"
      view.select (← Expr.subscripts f idxs)
  | _ => .error "expected a buffer operand"

/-- Execute the first `k` iterations (`0, ..., k - 1`) of a `T.Parallel(k)` loop body directly
from the quoted AST statements via `Expr.step`. Arbitrary iteration-order and thread-assignment
independence is proved separately via signed A5.7 `Parallel.Obligation` + `Parallel.runAll_perm`. -/
def execParallelLoop (var : Name) (loopBody : List Statement) :
    Nat → Expr.Frame → Except String Expr.Frame
  | 0, f => .ok f
  | k + 1, f => do
      let fPrev ← execParallelLoop var loopBody k f
      let fIter := { fPrev with names := (var, .integer k) :: fPrev.names }
      let fAfter ← loopBody.foldlM Expr.step fIter
      return { fPrev with memory := fAfter.memory }

private def mkRegion (base : Addr) (shape ty : Value) : Except String Expr.Region := do
  let ns ← match shape with
    | .list xs | .tuple xs => xs.mapM fun
        | .integer n => pure n
        | _ => throw "shape needs specialization"
    | _ => throw "expected a tensor shape"
  let (dtype, int64) ← match ty with
    | .ident `T.int32 => pure (TileDType.int, Bool.false)
    | .ident `T.int64 => pure (.int, Bool.true)
    | .ident `T.bool => pure (.bool, Bool.false)
    | .ident `T.float32 => pure (.fp32, Bool.false)
    | .ident `T.float16 => pure (.fp16, Bool.false)
    | .ident `T.bfloat16 => pure (.bf16, Bool.false)
    | _ => throw "expected one of the six admitted tensor dtypes"
  return ⟨base, Expr.denseAxes ns, dtype, int64⟩

/-- Execute one statement of an admitted TileLang CTA body directly from the AST (no tag dispatch). -/
def execTileLangStmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (stmt : Statement) : Except String Expr.Frame := do
  if let .assign (.variable name) (.call _ _) := stmt then
    if let some a := allocs.find? (·.name == name) then
      let (shape, ty) ← match a.form with
        | .shared sh ty | .fragment sh ty | .local sh ty => pure (sh, ty)
        | _ => throw "expected a shaped element allocation"
      let reg ← mkRegion (a.addr cta 0 0) shape ty
      return { f with names := (name, .region reg) :: f.names, fixed := name :: f.fixed }
  if let .invoke _ _ := stmt then
    let c ← stmt.tileOp
    if c.contract == `T.copy then
      let some srcV := c.operand? `src | throw "T.copy missing src"
      let some dstV := c.operand? `dst | throw "T.copy missing dst"
      let src ← resolveBufferOperand f srcV
      let dst ← resolveBufferOperand f dstV
      match (Ops.copyContract R (.cta cta) src dst).run f.memory with
      | some σ' => return { f with memory := σ' }
      | none => throw "T.copy contract precondition failed"
    else
      match TileOpCall.run Ops.reduceLibrary (.cta cta) f.names c f.memory with
      | some σ' => return { f with memory := σ' }
      | none => throw s!"tile op {c.contract} contract failed"
  if let .loop _ _ _ _ := stmt then
    let lf ← stmt.loopForm
    unless lf.schedule == .parallel do throw "expected T.Parallel loop"
    let [rng] := lf.ranges | throw "expected 1D T.Parallel loop"
    let .integer 0 := rng.start | throw "expected 0-based unit-stride T.Parallel loop"
    let .integer 1 := rng.step | throw "expected 0-based unit-stride T.Parallel loop"
    let .integer bound ← Expr.eval f rng.stop | throw "expected integer loop bound"
    unless 0 ≤ bound do throw "negative loop bound"
    return (← execParallelLoop rng.binder lf.body bound.toNat f)
  Expr.step f stmt

/-- Execute an admitted direct TileLang `Program` for one CTA `cta` on `s : DistState`
under `RoundingModel R`, reading all statements directly from the AST. -/
def execTileLangCta (R : RoundingModel) (p : Program) (cta : Cta) (s : DistState) :
    Except String DistState := do
  unless p.mode == .tileLang && p.accepted do throw "program outside the admitted TileLang syntax"
  let .direct proc := p.definition | throw "specialize the kernel factory first"
  let pre := Params.preludeOf proc.body
  let [.kernel _ _ body, .ret (.ident result)] := proc.body.drop pre.length
    | throw "expected a direct TileLang kernel"
  let declarations ← Params.readPrelude {} pre
  let decls := declarations.annotations
  unless (declarations.created.lookup result).isSome do
    throw "return requires a tensor created by T.empty"
  let ctx ← p.kernelContext
  let allocs ← p.allocations
  unless cta.pid.length == ctx.grid.length && cta.rank < s.numRanks do throw "CTA outside launch"
  let params ← proc.params.mapM fun
    | .required n => do
        let some (sh, ty) := decls.lookup n | throw s!"missing tensor declaration {n}"
        return (n, .region (← mkRegion ⟨.global cta.rank, ⟨n.toString⟩, 0⟩ sh ty))
    | _ => throw "specialize kernel parameters first"
  let outputs ← declarations.created.mapM fun (n, sh, ty) => do
    return (n, .region (← mkRegion ⟨.global cta.rank, ⟨n.toString⟩, 0⟩ sh ty))
  let mut names := params ++ outputs
  let fixed := names.map Prod.fst ++ ctx.binders
  unless fixed.Nodup do throw "duplicate buffer or grid binder"
  for ((b, e), i) in (ctx.binders.zip ctx.grid).zip cta.pid do
    let .integer extent := e | throw "grid needs specialization"
    unless i < extent && extent ≤ 2 ^ 31 do throw "CTA outside int32 grid"
    names := (b, .integer i) :: names
  let fInit : Expr.Frame := ⟨s, names, fixed, some (.real R)⟩
  let fFinal ← body.foldlM (execTileLangStmt R allocs cta) fInit
  return fFinal.memory

/-- Execute a 1D CTA schedule `sched` sequentially over `p` under `RoundingModel R`. -/
def runSchedule {m : Nat} (R : RoundingModel) (p : Program) (sched : List (Fin m))
    (s : DistState) : Except String DistState :=
  sched.foldlM (fun acc row => execTileLangCta R p ⟨0, [row.val]⟩ acc) s

/-! ## 3. Exact real arithmetic, `Expr.eval`/`Expr.step`, and A5.2 / A5.5 building blocks -/

private theorem exp2_mul_log2e (x : ℝ) :
    Real.exp (x * log2e * Real.log 2) = Real.exp x := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  unfold log2e; congr 1; field_simp [hlog]

private theorem log2_mul_ln2 (x : ℝ) :
    (Real.log x / Real.log 2) * ln2 = Real.log x := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  unfold ln2; field_simp [hlog]

private theorem ofSci_0_0 : (OfScientific.ofScientific 0 Bool.true 1 : ℝ) = 0 := by norm_num
private theorem ofSci_0_5 : (OfScientific.ofScientific 5 Bool.true 1 : ℝ) = (1 / 2 : ℝ) := by norm_num
private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num
private theorem ofSci_2_0 : (OfScientific.ofScientific 20 Bool.true 1 : ℝ) = 2 := by norm_num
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

private theorem select_2d_row_slice_0n (name : Name) (m n : Nat) (r : Fin m) :
    Expr.Region.select { base := addr name 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }
      [.point (r.val : Int), .range (some 0) (some (n : Int))] =
      .ok { base := addr name (r.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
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

private theorem eval_fp32_sub (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .sub x y) = .ok (.float .fp32 (some (a - b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_add (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .add x y) = .ok (.float .fp32 (some (a + b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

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

private theorem eval_real_log2 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ)
    (hx : Expr.eval f x = .ok (.float .real (some a))) :
    Expr.eval f (.call `T.log2 [.pos x]) = .ok (.float .fp32 (some (Real.log a / Real.log 2))) := by
  rw [Expr.eval, hx]
  simp only [bind, Except.bind, unary, floats, hfl]
  with_unfolding_all rfl

private theorem eval_real_fp32_mul (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x y : Value) (a b : ℝ)
    (hx : Expr.eval f x = .ok (.float .real (some a)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some b))) :
    Expr.eval f (.binary .mul x y) = .ok (.float .fp32 (some (a * b))) := by
  rw [Expr.eval, hx, hy, hfl]; · with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_fp32_cmp_ge_dec (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (x : Value) (a : ℝ) (s : String) (b : ℝ)
    (hx : Expr.eval f x = .ok (.float .fp32 (some a)))
    (hs : Expr.eval f (.decimal s) = .ok (.float .real (some b))) :
    Expr.eval f (.binary .ge x (.decimal s)) = .ok (.boolean (!@decide (a < b) (Classical.propDecidable _))) := by
  rw [Expr.eval, hx, hs, hfl]
  · simp only [bind, Except.bind]
    have hstep : binary (some (.real R)) .ge (.float .fp32 (some a)) (.float .real (some b)) =
        .ok (.boolean (!((Expr.Floats.real R).lt (some a) (some b)))) := by
      with_unfolding_all rfl
    rw [hstep]
    simp only [Expr.Floats.real]
    by_cases h : a < b
    · have hw : (↑a : WithBot ℝ) < (↑b : WithBot ℝ) := WithBot.coe_lt_coe.mpr h
      change Except.ok (Expr.Scalar.boolean (!decide ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)))) = _
      simp [h, hw]
    · have hw : ¬ ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)) := fun hc => h (WithBot.coe_lt_coe.mp hc)
      change Except.ok (Expr.Scalar.boolean (!decide ((↑a : WithBot ℝ) < (↑b : WithBot ℝ)))) = _
      simp [h, hw]
  all_goals intro h; cases h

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

private theorem eval_dec_1_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 Bool.true 1 : ℝ))) = _
  rw [ofSci_1_0]

private theorem eval_dec_2_0 (f : Expr.Frame) (R : RoundingModel) (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "2.0") = .ok (.float .real (some 2)) := by
  rw [Expr.eval]; simp only [floats, hfl, bind, pure, Except.bind, Except.pure]
  change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 20 Bool.true 1 : ℝ))) = _
  rw [ofSci_2_0]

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

private theorem step_store_global1_bf16 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (m : Nat)
    (idxExpr rhs : Value) (r : Fin m) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := addr buf 0, axes := [⟨m, 1⟩], dtype := .bf16 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer r.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (addr buf r.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some v)) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hidx hrhs; subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := addr buf 0, axes := [⟨m, 1⟩], dtype := .bf16 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (r.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  have hsel := select_1d (addr buf 0) m .bf16 r
  rw [Expr.step, hrhs]
  simp only [bind, Except.bind, assign, hlk, hsub, hsel]
  simp only [addr, Nat.zero_add]
  with_unfolding_all rfl

end ExprEvalHelpers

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

/-- Signed A5.2 `T.copy` lemma: copies a 1D global row slice `[n]` into a CTA-private `fp32`
fragment `[n]` with exact cell preservation and full exterior frame preservation. -/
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

private theorem fold_max_range {n : Nat} (hn : 0 < n) (xs : Fin n → ℝ) :
    Ops.ReduceKind.max.fold ((List.range n).map fun j => (some (if h : j < n then xs ⟨j, h⟩ else 0) : WithBot ℝ)) =
      some (rowMax hn xs) := by
  cases n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ k =>
    let g : Nat → ℝ := fun j => if h : j < k + 1 then xs ⟨j, h⟩ else 0
    change Ops.ReduceKind.max.fold ((List.range (k + 1)).map fun j => (some (g j) : WithBot ℝ)) = _
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    unfold Ops.ReduceKind.fold
    have hfold : ∀ (init : ℝ) (l : List ℝ),
        (l.map fun r => (some r : WithBot ℝ)).foldl
          (fun acc y => Ops.lift₂ Max.max acc (y.map id)) (some init) =
          some (l.foldl Max.max init) := by
      intro init l
      induction l generalizing init with
      | nil => rfl
      | cons a rest ih =>
        simp only [List.map_cons, List.foldl_cons]
        have hstep : Ops.lift₂ Max.max (some init) ((some a : WithBot ℝ).map id) =
            some (max init a) := rfl
        rw [hstep, ih (max init a)]
    have hmap : ((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))) =
        ((List.range k).map fun j => g (j + 1)).map (fun r => (some r : WithBot ℝ)) := by
      rw [List.map_map]; rfl
    change (((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))).foldl
      (fun acc y => Ops.lift₂ Max.max acc (y.map id)) (some (g 0))) = _
    rw [hmap, hfold]
    congr 1
    have hle_init : ∀ (init : ℝ) (l : List ℝ), init ≤ l.foldl Max.max init := by
      intro init l
      induction l generalizing init with
      | nil => exact le_rfl
      | cons x rest ih => exact le_trans (le_max_left init x) (ih (max init x))
    have hmem_le : ∀ (init : ℝ) (l : List ℝ) (x : ℝ), x ∈ l → x ≤ l.foldl Max.max init := by
      intro init l x hx
      induction l generalizing init with
      | nil => cases hx
      | cons y rest ih =>
        rcases List.mem_cons.mp hx with rfl | hrest
        · exact le_trans (le_max_right init x) (hle_init (max init x) rest)
        · exact ih (max init y) hrest
    have hfold_le : ∀ (init : ℝ) (l : List ℝ) (M : ℝ),
        init ≤ M → (∀ x ∈ l, x ≤ M) → l.foldl Max.max init ≤ M := by
      intro init l M hi hl
      induction l generalizing init with
      | nil => exact hi
      | cons y rest ih =>
        exact ih (max init y) (max_le hi (hl y (List.mem_cons_self ..)))
          (fun x hx => hl x (List.mem_cons_of_mem y hx))
    apply le_antisymm
    · apply hfold_le
      · have hg0 : g 0 = xs ⟨0, Nat.zero_lt_succ k⟩ := dif_pos (Nat.zero_lt_succ k)
        rw [hg0]; exact le_rowMax hn xs ⟨0, Nat.zero_lt_succ k⟩
      · intro x hx
        rw [List.mem_map] at hx
        obtain ⟨j, hj, rfl⟩ := hx
        have hlt : j + 1 < k + 1 := Nat.succ_lt_succ (List.mem_range.mp hj)
        have hgj : g (j + 1) = xs ⟨j + 1, hlt⟩ := dif_pos hlt
        rw [hgj]; exact le_rowMax hn xs ⟨j + 1, hlt⟩
    · obtain ⟨j, hj⟩ := exists_eq_rowMax hn xs
      rw [hj]
      rcases j with ⟨jv, hlt⟩
      cases jv with
      | zero =>
        have hg0 : g 0 = xs ⟨0, hlt⟩ := dif_pos hlt
        rw [← hg0]; exact hle_init _ _
      | succ j' =>
        have hj' : j' < k := Nat.lt_of_succ_lt_succ hlt
        have hgj : g (j' + 1) = xs ⟨j' + 1, hlt⟩ := dif_pos hlt
        rw [← hgj]
        exact hmem_le _ _ _ (List.mem_map.mpr ⟨j', List.mem_range.mpr hj', rfl⟩)

open private regionOperand dimOperand boolOperand from VeriTile.TileLang.Ops.Reduce in
/-- Signed A5.5 `T.reduce_sum` lemma with `dim=-1, clear=True` on a 1D `fp32` fragment `[n]`. -/
private theorem reduceSum_frag1D_neg1 (cta : Cta) (srcName dstName : Name)
    (n : Nat) (hn : 0 < n) (names : List (Name × Expr.Scalar)) (σ : DistState)
    (vals : Fin n → ℝ)
    (hsrcReg : names.lookup srcName =
      some (.region { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hdstReg : names.lookup dstName =
      some (.region { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hvals : ∀ j : Fin n, σ.cell (fragAddr cta srcName j.val) = .of .fp32 (some (vals j))) :
    let call : TileOpCall :=
      ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
        (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some (∑ j : Fin n, vals j)) ∧
      (∀ a : Addr, a ≠ fragAddr cta dstName 0 → σ'.cell a = σ.cell a) := by
  intro call
  let src : Expr.Region := { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
  let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hbuild : Ops.reduceBuilder .sum (.cta cta) names call =
      .ok (Ops.reduceContract .sum (.cta cta) src dst 0 Bool.true) := by
    have hop1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hop2 : call.operand? `out = some (.ident dstName) := rfl
    have hop3 : call.operand? `dim = some (.neg (.integer 1)) := rfl
    have hop4 : call.operand? `clear = some (.boolean Bool.true) := rfl
    unfold Ops.reduceBuilder
    rw [hop1, hop2, hop3, hop4]
    simp only [regionOperand, hsrcReg, hdstReg, dimOperand, boolOperand,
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
    unfold Ops.reduceValue Ops.reduceInputs
    simp only [src, dst, Ops.floatDType?, Option.getD_some, Expr.Region.extents,
      List.map_cons, List.map_nil, List.getD_cons_zero, ↓reduceIte, Ops.reduceSrcIdx,
      List.length_cons, List.length_nil, lt_self_iff_false, List.set_cons_zero]
    let g : Nat → ℝ := fun j => if h : j < n then vals ⟨j, h⟩ else 0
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
      rw [hpa, hvals ⟨j, hlt⟩]; simp only [g, hlt, ↓reduceDIte]; rfl
    change Ops.floatCell .fp32 (Ops.ReduceKind.sum.fold _) = _
    rw [hmap]
    have hfold := fold_sum_range hn g
    have hsum : (∑ j : Fin n, g j.val) = ∑ j : Fin n, vals j := by
      apply Finset.sum_congr rfl; intro j _; simp [g, j.isLt]
    rw [hsum] at hfold
    exact congrArg (Ops.floatCell .fp32) hfold
  · intro a ha
    refine (Ops.reduceContract_sound .sum (.cta cta) src dst 0 Bool.true).frame hrun ?_
    intro hmem
    obtain ⟨o, ho, rfl⟩ := hmem
    have ho0 : o = [0] := by simpa [dst, Expr.Region.extents, Expr.indices] using ho
    subst ho0
    exact ha (by simp [dst, pointAddr_1d, fragAddr])

open private regionOperand dimOperand boolOperand from VeriTile.TileLang.Ops.Reduce in
/-- Signed A5.5 `T.reduce_max` lemma with `dim=-1, clear=True` on a 1D `fp32` fragment `[n]`. -/
private theorem reduceMax_frag1D_neg1 (cta : Cta) (srcName dstName : Name)
    (n : Nat) (hn : 0 < n) (names : List (Name × Expr.Scalar)) (σ : DistState)
    (vals : Fin n → ℝ)
    (hsrcReg : names.lookup srcName =
      some (.region { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hdstReg : names.lookup dstName =
      some (.region { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hvals : ∀ j : Fin n, σ.cell (fragAddr cta srcName j.val) = .of .fp32 (some (vals j))) :
    let call : TileOpCall :=
      ⟨`T.reduce_max, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
        (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some (rowMax hn vals)) ∧
      (∀ a : Addr, a ≠ fragAddr cta dstName 0 → σ'.cell a = σ.cell a) := by
  intro call
  let src : Expr.Region := { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 }
  let dst : Expr.Region := { base := fragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hbuild : Ops.reduceBuilder .max (.cta cta) names call =
      .ok (Ops.reduceContract .max (.cta cta) src dst 0 Bool.true) := by
    have hop1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hop2 : call.operand? `out = some (.ident dstName) := rfl
    have hop3 : call.operand? `dim = some (.neg (.integer 1)) := rfl
    have hop4 : call.operand? `clear = some (.boolean Bool.true) := rfl
    unfold Ops.reduceBuilder
    rw [hop1, hop2, hop3, hop4]
    simp only [regionOperand, hsrcReg, hdstReg, dimOperand, boolOperand,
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
    unfold Ops.reduceValue Ops.reduceInputs
    simp only [src, dst, Ops.floatDType?, Option.getD_some, Expr.Region.extents,
      List.map_cons, List.map_nil, List.getD_cons_zero, ↓reduceIte, Ops.reduceSrcIdx,
      List.length_cons, List.length_nil, lt_self_iff_false, List.set_cons_zero]
    have hmap : (List.range n).map (fun j =>
        Ops.readFloat .fp32 (σ.cell (Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j]))) =
        (List.range n).map (fun j => (some (if h : j < n then vals ⟨j, h⟩ else 0) : WithBot ℝ)) := by
      apply List.map_congr_left
      intro j hj
      have hlt : j < n := List.mem_range.mp hj
      have hpa : Expr.Region.pointAddr
          { base := fragAddr cta srcName 0, axes := [⟨n, 1⟩], dtype := .fp32 } [j] =
          fragAddr cta srcName j := by simp [pointAddr_1d, fragAddr]
      rw [hpa, hvals ⟨j, hlt⟩]; simp only [hlt, ↓reduceDIte]; rfl
    change Ops.floatCell .fp32 (Ops.ReduceKind.max.fold _) = _
    rw [hmap]
    exact congrArg (Ops.floatCell .fp32) (fold_max_range hn vals)
  · intro a ha
    refine (Ops.reduceContract_sound .max (.cta cta) src dst 0 Bool.true).frame hrun ?_
    intro hmem
    obtain ⟨o, ho, rfl⟩ := hmem
    have ho0 : o = [0] := by simpa [dst, Expr.Region.extents, Expr.indices] using ho
    subst ho0
    exact ha (by simp [dst, pointAddr_1d, fragAddr])

/-! ## 4. AST-driven `T.Parallel(N)` loop lemmas -/

private theorem execParallel_unshifted_exp (R : RoundingModel) (cta : Cta) (n : Nat)
    (xs : Fin n → ℝ) (f : Expr.Frame)
    (hfl : f.floats = some (.real R))
    (hxf : f.names.lookup `x_f =
      some (.region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hef : f.names.lookup `e_f =
      some (.region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hc : f.names.lookup `Consts =
      some (.region { base := addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 }))
    (hx : ∀ j : Fin n, f.memory.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)))
    (hc0 : f.memory.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∀ k, k ≤ n →
      ∃ f', execParallelLoop `j
        [.assign (.index `e_f [.atIndex (.ident `j)])
          (.call `T.exp2 [.pos (.binary .mul (.index `x_f [.atIndex (.ident `j)]) (.index `Consts [.atIndex (.integer 0)]))])]
        k f = .ok f' ∧
        f'.names = f.names ∧ f'.fixed = f.fixed ∧ f'.floats = f.floats ∧
        f'.memory.numRanks = f.memory.numRanks ∧
        (∀ j : Fin n, j.val < k → f'.memory.cell (fragAddr cta `e_f j.val) = .of .fp32 (some (Real.exp (xs j)))) ∧
        (∀ a : Addr, (∀ j : Fin n, j.val < k → a ≠ fragAddr cta `e_f j.val) → f'.memory.cell a = f.memory.cell a) := by
  intro k hk
  induction k with
  | zero =>
    exact ⟨f, rfl, rfl, rfl, rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    obtain ⟨fPrev, hprev, hnames, hfixed, hfloats, hnr, hdone, hframe⟩ := ih (Nat.le_of_succ_le hk)
    have hkn : k < n := hk
    let jk : Fin n := ⟨k, hkn⟩
    have hxf' : fPrev.names.lookup `x_f = some (.region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) := hnames ▸ hxf
    have hef' : fPrev.names.lookup `e_f = some (.region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) := hnames ▸ hef
    have hc' : fPrev.names.lookup `Consts = some (.region { base := addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 }) := hnames ▸ hc
    have hfl' : fPrev.floats = some (.real R) := hfloats ▸ hfl
    have hxk : fPrev.memory.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs jk)) := by
      rw [hframe _ (fun j _ => fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`e_f).toString))]
      exact hx jk
    have hc0' : fPrev.memory.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
      rw [hframe _ (fun j _ => global_ne_frag)]; exact hc0
    let fIter : Expr.Frame := { fPrev with names := (`j, .integer k) :: fPrev.names }
    have hj_ev : Expr.eval fIter (.ident `j) = .ok (.integer jk.val) :=
      eval_ident fIter `j (.integer k) (by simp [fIter])
    have hx_ev : Expr.eval fIter (.index `x_f [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (xs jk))) :=
      eval_index1_fp32 fIter R hfl' `x_f (fragAddr cta `x_f 0) n (.ident `j) jk (xs jk)
        (by simpa [fIter, List.lookup] using hxf') hj_ev (by simpa [fIter, fragAddr] using hxk)
    have hc_ev : Expr.eval fIter (.index `Consts [.atIndex (.integer 0)]) = .ok (.float .fp32 (some log2e)) :=
      eval_index1_fp32 fIter R hfl' `Consts (addr `Consts 0) 2 (.integer 0) ⟨0, by decide⟩ log2e
        (by simpa [fIter, List.lookup] using hc') (eval_int fIter 0 (by decide)) (by simpa [fIter, addr] using hc0')
    have hmul_ev := eval_fp32_mul fIter R hfl' _ _ _ _ hx_ev hc_ev
    have hexp_ev : Expr.eval fIter (.call `T.exp2 [.pos (.binary .mul (.index `x_f [.atIndex (.ident `j)]) (.index `Consts [.atIndex (.integer 0)]))]) =
        .ok (.float .fp32 (some (Real.exp (xs jk)))) := by
      simpa [exp2_mul_log2e] using eval_fp32_exp2 fIter R hfl' _ _ hmul_ev
    have hstep := step_store_frag1_fp32 fIter R hfl' cta `e_f n (.ident `j) _ jk (Real.exp (xs jk))
      (by simpa [fIter, List.lookup] using hef') hj_ev hexp_ev
    refine ⟨{ fPrev with memory := fPrev.memory.putCell (fragAddr cta `e_f k) (.of .fp32 (some (Real.exp (xs jk)))) },
      ?_, hnames, hfixed, hfloats, hnr, ?_, ?_⟩
    · simp only [execParallelLoop, hprev, bind, pure, Except.bind, Except.pure, List.foldlM_cons, List.foldlM_nil]
      rw [hstep]
    · intro j hj
      by_cases hjk : j.val = k
      · have hjeq : j = jk := Fin.ext hjk
        subst hjeq; simp [jk]
      · have hjlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) hjk
        rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset hjk)]
        exact hdone j hjlt
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jk (Nat.lt_succ_self k))]
      exact hframe a (fun j hj => ha j (Nat.lt_succ_of_lt hj))

private theorem execParallel_shifted_exp (R : RoundingModel) (cta : Cta) (n : Nat)
    (xs : Fin n → ℝ) (mVal : ℝ) (f : Expr.Frame)
    (hfl : f.floats = some (.real R))
    (hxf : f.names.lookup `x_f =
      some (.region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hmf : f.names.lookup `m_f =
      some (.region { base := fragAddr cta `m_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hef : f.names.lookup `e_f =
      some (.region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hc : f.names.lookup `Consts =
      some (.region { base := addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 }))
    (hx : ∀ j : Fin n, f.memory.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)))
    (hm : f.memory.cell (fragAddr cta `m_f 0) = .of .fp32 (some mVal))
    (hc0 : f.memory.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∀ k, k ≤ n →
      ∃ f', execParallelLoop `j
        [.assign (.index `e_f [.atIndex (.ident `j)])
          (.call `T.exp2 [.pos (.binary .mul
            (.binary .sub (.index `x_f [.atIndex (.ident `j)]) (.index `m_f [.atIndex (.integer 0)]))
            (.index `Consts [.atIndex (.integer 0)]))])]
        k f = .ok f' ∧
        f'.names = f.names ∧ f'.fixed = f.fixed ∧ f'.floats = f.floats ∧
        f'.memory.numRanks = f.memory.numRanks ∧
        (∀ j : Fin n, j.val < k → f'.memory.cell (fragAddr cta `e_f j.val) = .of .fp32 (some (Real.exp (xs j - mVal)))) ∧
        (∀ a : Addr, (∀ j : Fin n, j.val < k → a ≠ fragAddr cta `e_f j.val) → f'.memory.cell a = f.memory.cell a) := by
  intro k hk
  induction k with
  | zero =>
    exact ⟨f, rfl, rfl, rfl, rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
  | succ k ih =>
    obtain ⟨fPrev, hprev, hnames, hfixed, hfloats, hnr, hdone, hframe⟩ := ih (Nat.le_of_succ_le hk)
    have hkn : k < n := hk
    let jk : Fin n := ⟨k, hkn⟩
    have hxf' : fPrev.names.lookup `x_f = some (.region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) := hnames ▸ hxf
    have hmf' : fPrev.names.lookup `m_f = some (.region { base := fragAddr cta `m_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) := hnames ▸ hmf
    have hef' : fPrev.names.lookup `e_f = some (.region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) := hnames ▸ hef
    have hc' : fPrev.names.lookup `Consts = some (.region { base := addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 }) := hnames ▸ hc
    have hfl' : fPrev.floats = some (.real R) := hfloats ▸ hfl
    have hxk : fPrev.memory.cell (fragAddr cta `x_f k) = .of .fp32 (some (xs jk)) := by
      rw [hframe _ (fun j _ => fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`e_f).toString))]
      exact hx jk
    have hm' : fPrev.memory.cell (fragAddr cta `m_f 0) = .of .fp32 (some mVal) := by
      rw [hframe _ (fun j _ => fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`m_f).toString ≠ (`e_f).toString))]
      exact hm
    have hc0' : fPrev.memory.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
      rw [hframe _ (fun j _ => global_ne_frag)]; exact hc0
    let fIter : Expr.Frame := { fPrev with names := (`j, .integer k) :: fPrev.names }
    have hj_ev : Expr.eval fIter (.ident `j) = .ok (.integer jk.val) :=
      eval_ident fIter `j (.integer k) (by simp [fIter])
    have hx_ev : Expr.eval fIter (.index `x_f [.atIndex (.ident `j)]) = .ok (.float .fp32 (some (xs jk))) :=
      eval_index1_fp32 fIter R hfl' `x_f (fragAddr cta `x_f 0) n (.ident `j) jk (xs jk)
        (by simpa [fIter, List.lookup] using hxf') hj_ev (by simpa [fIter, fragAddr] using hxk)
    have hm_ev : Expr.eval fIter (.index `m_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some mVal)) :=
      eval_index1_fp32 fIter R hfl' `m_f (fragAddr cta `m_f 0) 1 (.integer 0) ⟨0, by decide⟩ mVal
        (by simpa [fIter, List.lookup] using hmf') (eval_int fIter 0 (by decide)) (by simpa [fIter, fragAddr] using hm')
    have hc_ev : Expr.eval fIter (.index `Consts [.atIndex (.integer 0)]) = .ok (.float .fp32 (some log2e)) :=
      eval_index1_fp32 fIter R hfl' `Consts (addr `Consts 0) 2 (.integer 0) ⟨0, by decide⟩ log2e
        (by simpa [fIter, List.lookup] using hc') (eval_int fIter 0 (by decide)) (by simpa [fIter, addr] using hc0')
    have hsub_ev := eval_fp32_sub fIter R hfl' _ _ _ _ hx_ev hm_ev
    have hmul_ev := eval_fp32_mul fIter R hfl' _ _ _ _ hsub_ev hc_ev
    have hexp_ev : Expr.eval fIter (.call `T.exp2 [.pos (.binary .mul
        (.binary .sub (.index `x_f [.atIndex (.ident `j)]) (.index `m_f [.atIndex (.integer 0)]))
        (.index `Consts [.atIndex (.integer 0)]))]) =
        .ok (.float .fp32 (some (Real.exp (xs jk - mVal)))) := by
      simpa [exp2_mul_log2e] using eval_fp32_exp2 fIter R hfl' _ _ hmul_ev
    have hstep := step_store_frag1_fp32 fIter R hfl' cta `e_f n (.ident `j) _ jk (Real.exp (xs jk - mVal))
      (by simpa [fIter, List.lookup] using hef') hj_ev hexp_ev
    refine ⟨{ fPrev with memory := fPrev.memory.putCell (fragAddr cta `e_f k) (.of .fp32 (some (Real.exp (xs jk - mVal)))) },
      ?_, hnames, hfixed, hfloats, hnr, ?_, ?_⟩
    · simp only [execParallelLoop, hprev, bind, pure, Except.bind, Except.pure, List.foldlM_cons, List.foldlM_nil]
      rw [hstep]
    · intro j hj
      by_cases hjk : j.val = k
      · have hjeq : j = jk := Fin.ext hjk
        subst hjeq; simp [jk]
      · have hjlt : j.val < k := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hj) hjk
        rw [putCell_cell_ne _ _ _ _ (fragAddr_ne_of_offset hjk)]
        exact hdone j hjlt
    · intro a ha
      rw [putCell_cell_ne _ _ _ _ (ha jk (Nat.lt_succ_self k))]
      exact hframe a (fun j hj => ha j (Nat.lt_succ_of_lt hj))

/-! ## 5. Shared launch entry & prefix execution -/

private def initRowNames (m n : Nat) (row : Fin m) : List (Name × Expr.Scalar) :=
  [ (`row, .integer row.val),
    (`X, .region { base := addr `X 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }),
    (`Consts, .region { base := addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 }),
    (`Y, .region { base := addr `Y 0, axes := [⟨m, 1⟩], dtype := .bf16 }) ]

private theorem exec_mkLogSumExpProgram (R : RoundingModel) (name : Name) (m n : Nat)
    (hm31 : m ≤ 2 ^ 31) (row : Fin m) (body : List Statement) (allocs : List Allocation)
    (s : DistState) (hrank : 0 < s.numRanks)
    (hacc : (mkLogSumExpProgram name m n body).accepted = Bool.true)
    (hallocs : (mkLogSumExpProgram name m n body).allocations = .ok allocs) :
    execTileLangCta R (mkLogSumExpProgram name m n body) ⟨0, [row.val]⟩ s =
      (body.foldlM (execTileLangStmt R allocs ⟨0, [row.val]⟩)
        ⟨s, initRowNames m n row, [`X, `Consts, `Y, `row], some (.real R)⟩).map (·.memory) := by
  have hctx : (mkLogSumExpProgram name m n body).kernelContext =
      .ok ⟨[.integer m], [`row], [.integer 128, .integer 1, .integer 1]⟩ := rfl
  have hpre : Params.readPrelude {}
      [.annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
       .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
       .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)])] =
      .ok { annotations := [(`X, .list [.integer m, .integer n], .ident `T.float32),
                            (`Consts, .list [.integer 2], .ident `T.float32)],
            created := [(`Y, .list [.integer m], .ident `T.bfloat16)] } := rfl
  have hrowLt : row.val < m := row.isLt
  have hnd : ([`X, `Consts, `Y, `row] : List Name).Nodup := by decide
  have hm31d : decide (m ≤ 2 ^ 31) = Bool.true := decide_eq_true hm31
  unfold execTileLangCta
  rw [hacc, hctx, hallocs]
  simp only [mkLogSumExpProgram, Params.preludeOf, hpre, mkRegion,
    List.drop, List.length, List.map, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
    List.cons_append, List.nil_append, List.prod_cons, List.prod_nil, Nat.mul_one,
    List.forIn_cons, List.forIn_nil, List.zip, List.zipWith, List.lookup,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Consts == `X) = Bool.false from rfl,
    Option.isSome_some, decide_true,
    hrank, hrowLt, hm31d, hnd, beq_self_eq_true, Bool.and_true, ↓reduceIte,
    bind, pure, Except.bind, Except.pure, initRowNames, addr, Expr.denseAxes]
  rfl

private def shiftedNames (cta : Cta) (m n : Nat) (row : Fin m) : List (Name × Expr.Scalar) :=
  [ (`s_f, .region { base := fragAddr cta `s_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
    (`m_f, .region { base := fragAddr cta `m_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
    (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }),
    (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ] ++
  initRowNames m n row

private def shiftedFixed : List Name := [`s_f, `m_f, `e_f, `x_f, `X, `Consts, `Y, `row]

private def shiftedAllocs (n : Nat) : List Allocation :=
  [ ⟨`x_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`e_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
    ⟨`m_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
    ⟨`s_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]

private theorem exec_loop_parallel_stmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (n : Nat) (hn31 : n < 2 ^ 31) (f : Expr.Frame) (body : List Statement) :
    execTileLangStmt R allocs cta f (.loop [`j] `T.Parallel [.pos (.integer n)] body) =
      execParallelLoop `j body n f := by
  have hlf : Statement.loopForm (.loop [`j] `T.Parallel [.pos (.integer n)] body) =
      .ok ⟨.parallel, [⟨`j, .integer 0, .integer n, .integer 1⟩], body⟩ := rfl
  simp only [execTileLangStmt, hlf, eval_int f n hn31,
    Int.natCast_nonneg, Int.toNat_natCast, ↓reduceIte,
    bind, pure, Except.bind, Except.pure]
  cases execParallelLoop `j body n f <;> rfl

private theorem exec_shifted_prefix (R : RoundingModel) (m n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (s : DistState)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    let cta : Cta := ⟨0, [row.val]⟩
    let f0 : Expr.Frame := ⟨s, initRowNames m n row, [`X, `Consts, `Y, `row], some (.real R)⟩
    ∃ σ', (stableLogSumExpPrefix n `T.reduce_sum).foldlM (execTileLangStmt R (shiftedAllocs n) cta) f0 =
        .ok ⟨σ', shiftedNames cta m n row, shiftedFixed, some (.real R)⟩ ∧
      σ'.numRanks = s.numRanks ∧
      σ'.cell (fragAddr cta `m_f 0) = .of .fp32 (some (rowMax hn xs)) ∧
      σ'.cell (fragAddr cta `s_f 0) = .of .fp32 (some (∑ j : Fin n, Real.exp (xs j - rowMax hn xs))) ∧
      σ'.cell (addr `Consts 0) = .of .fp32 (some log2e) ∧
      σ'.cell (addr `Consts 1) = .of .fp32 (some ln2) ∧
      (∀ a : Addr, a.space = .global 0 → σ'.cell a = s.cell a) := by
  intro cta f0
  let f4 : Expr.Frame := ⟨s, shiftedNames cta m n row, shiftedFixed, some (.real R)⟩
  obtain ⟨σ1, hcopy, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_f n (row.val * n) s
    (fun j => by rw [hx j]; rfl)
  have hxf1_val : ∀ j : Fin n, σ1.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hrmax, hnr2, hmf2, hfr2⟩ := reduceMax_frag1D_neg1 cta `x_f `m_f n hn
    (shiftedNames cta m n row) σ1 xs rfl rfl hxf1_val
  have hxf2_val : ∀ j : Fin n, σ2.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr2 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`m_f).toString))).trans (hxf1_val j)
  have hc0_2 : σ2.cell (addr `Consts 0) = .of .fp32 (some log2e) :=
    (hfr2 _ global_ne_frag).trans ((hfr1 _ (fun _ => global_ne_frag)).trans hc0)
  let f2 : Expr.Frame := ⟨σ2, shiftedNames cta m n row, shiftedFixed, some (.real R)⟩
  obtain ⟨f3, hpar, hnames3, hfixed3, hfl3, hnr3, hef3, hfr3⟩ :=
    execParallel_shifted_exp R cta n xs (rowMax hn xs) f2 rfl rfl rfl rfl rfl hxf2_val hmf2 hc0_2 n (le_refl n)
  have hmf3 : f3.memory.cell (fragAddr cta `m_f 0) = .of .fp32 (some (rowMax hn xs)) :=
    (hfr3 _ (fun _ _ => fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`m_f).toString ≠ (`e_f).toString))).trans hmf2
  obtain ⟨σ4, hrsum, hnr4, hsf4, hfr4⟩ := reduceSum_frag1D_neg1 cta `e_f `s_f n hn
    (shiftedNames cta m n row) f3.memory (fun j => Real.exp (xs j - rowMax hn xs)) rfl rfl
    (fun j => hef3 j j.isLt)
  have hmf4 : σ4.cell (fragAddr cta `m_f 0) = .of .fp32 (some (rowMax hn xs)) :=
    (hfr4 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`m_f).toString ≠ (`s_f).toString))).trans hmf3
  have hglob4 : ∀ a : Addr, a.space = .global 0 → σ4.cell a = s.cell a := by
    intro a hsp
    have hne : ∀ (nm : Name) (off : Nat), a ≠ fragAddr cta nm off := fun nm off heq => by
      have := congrArg Addr.space heq; rw [hsp] at this; cases this
    exact (hfr4 a (hne `s_f 0)).trans ((hfr3 a (fun j _ => hne `e_f j.val)).trans
      ((hfr2 a (hne `m_f 0)).trans (hfr1 a (fun j => hne `x_f j.val))))
  refine ⟨σ4, ?_, hnr4.trans (hnr3.trans (hnr2.trans hnr1)), hmf4, hsf4,
    (hglob4 _ rfl).trans hc0, (hglob4 _ rfl).trans hc1, hglob4⟩
  have hselX := select_2d_row_slice_0n `X m n row
  have hcopy_step : execTileLangStmt R (shiftedAllocs n) cta f4
      (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
      .ok { f4 with memory := σ1 } := by
    have htop : Statement.tileOp (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
        .ok ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))])), (`dst, some (.ident `x_f))]⟩ := rfl
    have hsubX : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))] =
        .ok [.point (row.val : Int), .range (some 0) (some (n : Int))] := by
      simp only [Expr.subscripts, eval_ident f4 `row (.integer row.val) rfl,
        eval_int f4 0 (by decide), eval_int f4 n hn31, bind, pure, Except.bind, Except.pure]; rfl
    have hres_src : resolveBufferOperand f4 (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]) =
        .ok { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlkX : f4.names.lookup `X = some (.region { base := addr `X 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }) := rfl
      simp only [resolveBufferOperand, hlkX, hsubX, hselX, bind, Except.bind]
    have hres_dst : resolveBufferOperand f4 (.ident `x_f) =
        .ok { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 } := rfl
    simp only [execTileLangStmt, htop, TileOpCall.operand?, List.lookup, Option.join, Option.bind_some, id,
      show (`dst == `src) = Bool.false from rfl, beq_self_eq_true, ↓reduceIte,
      hres_src, hres_dst, bind, pure, Except.bind, Except.pure]
    change (match (Ops.copyContract R (.cta cta)
        { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 }
        { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }).run s with
      | some σ' => Except.ok { f4 with memory := σ' }
      | none => Except.error "T.copy contract precondition failed") = _
    rw [hcopy]
  have hrmax_step : execTileLangStmt R (shiftedAllocs n) cta { f4 with memory := σ1 }
      (.invoke `T.reduce_max [.pos (.ident `x_f), .pos (.ident `m_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
      .ok f2 := by
    have htop : Statement.tileOp (.invoke `T.reduce_max [.pos (.ident `x_f), .pos (.ident `m_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
        .ok ⟨`T.reduce_max, [(`buffer, some (.ident `x_f)), (`out, some (.ident `m_f)),
          (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ := rfl
    simp only [execTileLangStmt, htop, bind, pure, Except.bind, Except.pure,
      show (`T.reduce_max == `T.copy) = Bool.false from rfl, Bool.false_eq_true, ↓reduceIte]
    change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (shiftedNames cta m n row) _ σ1 with
      | some σ' => Except.ok { f4 with memory := σ' }
      | none => _) = _
    rw [hrmax]
  have hpar_step := (exec_loop_parallel_stmt R (shiftedAllocs n) cta n hn31 f2 _).trans hpar
  have hf3_eq : f3 = ⟨f3.memory, shiftedNames cta m n row, shiftedFixed, some (.real R)⟩ := by
    cases f3; simp only [Expr.Frame.mk.injEq, true_and]; exact ⟨hnames3, hfixed3, hfl3⟩
  have hrsum_step : execTileLangStmt R (shiftedAllocs n) cta f3
      (.invoke `T.reduce_sum [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
      .ok ⟨σ4, shiftedNames cta m n row, shiftedFixed, some (.real R)⟩ := by
    rw [hf3_eq]
    have htop : Statement.tileOp (.invoke `T.reduce_sum [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
        .ok ⟨`T.reduce_sum, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
          (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ := rfl
    simp only [execTileLangStmt, htop, bind, pure, Except.bind, Except.pure,
      show (`T.reduce_sum == `T.copy) = Bool.false from rfl, Bool.false_eq_true, ↓reduceIte]
    change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (shiftedNames cta m n row)
        ⟨`T.reduce_sum, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
          (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ f3.memory with
      | some σ' => Except.ok ({ memory := σ', names := shiftedNames cta m n row, fixed := shiftedFixed, floats := some (.real R) } : Expr.Frame)
      | none => _) = _
    rw [hrsum]
  have ha1 : execTileLangStmt R (shiftedAllocs n) cta f0
      (.assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
      .ok ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩ := rfl
  have ha2 : execTileLangStmt R (shiftedAllocs n) cta
      ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩
      (.assign (.variable `e_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
      .ok ⟨s, (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩ := rfl
  have ha3 : execTileLangStmt R (shiftedAllocs n) cta
      ⟨s, (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩
      (.assign (.variable `m_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok ⟨s, (`m_f, .region { base := fragAddr cta `m_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
        (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `m_f :: `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩ := rfl
  have ha4 : execTileLangStmt R (shiftedAllocs n) cta
      ⟨s, (`m_f, .region { base := fragAddr cta `m_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
        (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `m_f :: `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩
      (.assign (.variable `s_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok f4 := rfl
  simp only [stableLogSumExpPrefix, List.foldlM_cons, List.foldlM_nil, bind, pure, Except.bind, Except.pure,
    ha1, ha2, ha3, ha4, hcopy_step, hrmax_step, hpar_step, hrsum_step]

/-! ## 6. Per-CTA correctness for `direct`, `stable`, and `guarded` LogSumExp -/

/-- Per-CTA correctness of `direct_logsumexp`: executes the quoted AST directly and produces
`Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec xs))` at `Y[row]` with full
global exterior frame preservation. -/
theorem direct_logsumexp_cta (R : RoundingModel) (m n : Nat) (hn : 0 < n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (s : DistState)
    (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ s', execTileLangCta R (directLogSumExpBound m n) ⟨0, [row.val]⟩ s = .ok s' ∧
      s'.numRanks = s.numRanks ∧
      s'.cell (addr `Y row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec xs)) ∧
      (∀ a : Addr, a.space = .global 0 → a ≠ addr `Y row.val → s'.cell a = s.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  let allocs : List Allocation :=
    [ ⟨`x_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
      ⟨`e_f, .fragment (.list [.integer n]) (.ident `T.float32)⟩,
      ⟨`s_f, .fragment (.list [.integer 1]) (.ident `T.float32)⟩ ]
  let names3 : List (Name × Expr.Scalar) :=
    [ (`s_f, .region { base := fragAddr cta `s_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
      (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }),
      (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ] ++ initRowNames m n row
  let fixed3 : List Name := [`s_f, `e_f, `x_f, `X, `Consts, `Y, `row]
  obtain ⟨σ1, hcopy, hnr1, hxf1, hfr1⟩ := copy_row_to_frag R cta rfl `X `x_f n (row.val * n) s
    (fun j => by rw [hx j]; rfl)
  have hxf1_val : ∀ j : Fin n, σ1.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  have hc0_1 : σ1.cell (addr `Consts 0) = .of .fp32 (some log2e) :=
    (hfr1 _ (fun _ => global_ne_frag)).trans hc0
  let f1 : Expr.Frame := ⟨σ1, names3, fixed3, some (.real R)⟩
  obtain ⟨f2, hpar, hnames2, hfixed2, hfl2, hnr2, hef2, hfr2⟩ :=
    execParallel_unshifted_exp R cta n xs f1 rfl rfl rfl rfl hxf1_val hc0_1 n (le_refl n)
  obtain ⟨σ3, hrsum, hnr3, hsf3, hfr3⟩ := reduceSum_frag1D_neg1 cta `e_f `s_f n hn names3 f2.memory
    (fun j => Real.exp (xs j)) rfl rfl (fun j => hef2 j j.isLt)
  have hglob3 : ∀ a : Addr, a.space = .global 0 → σ3.cell a = s.cell a := by
    intro a hsp
    have hne : ∀ (nm : Name) (off : Nat), a ≠ fragAddr cta nm off := fun nm off heq => by
      have := congrArg Addr.space heq; rw [hsp] at this; cases this
    exact (hfr3 a (hne `s_f 0)).trans ((hfr2 a (fun j _ => hne `e_f j.val)).trans (hfr1 a (fun j => hne `x_f j.val)))
  have hc1_3 : σ3.cell (addr `Consts 1) = .of .fp32 (some ln2) := (hglob3 _ rfl).trans hc1
  let sFinal := σ3.putCell (addr `Y row.val)
    (Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec xs)))
  refine ⟨sFinal, ?_, hnr3.trans (hnr2.trans hnr1), by simp [sFinal],
    fun a hsp hne => (putCell_cell_ne σ3 _ a _ hne).trans (hglob3 a hsp)⟩
  rw [directLogSumExpBound, exec_mkLogSumExpProgram R `direct_logsumexp m n hm31 row _ allocs s hrank
    (directLogSumExpBound_accepted m n) rfl]
  let f3 : Expr.Frame := ⟨σ3, names3, fixed3, some (.real R)⟩
  have hcopy_step : execTileLangStmt R allocs cta ⟨s, names3, fixed3, some (.real R)⟩
      (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
      .ok f1 := by
    have htop : Statement.tileOp (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
        .ok ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))])), (`dst, some (.ident `x_f))]⟩ := rfl
    have hsubX : Expr.subscripts ⟨s, names3, fixed3, some (.real R)⟩ [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))] =
        .ok [.point (row.val : Int), .range (some 0) (some (n : Int))] := by
      simp only [Expr.subscripts, eval_ident ⟨s, names3, fixed3, some (.real R)⟩ `row (.integer row.val) rfl,
        eval_int ⟨s, names3, fixed3, some (.real R)⟩ 0 (by decide),
        eval_int ⟨s, names3, fixed3, some (.real R)⟩ n hn31, bind, pure, Except.bind, Except.pure]; rfl
    have hres_src : resolveBufferOperand ⟨s, names3, fixed3, some (.real R)⟩
        (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]) =
        .ok { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
      have hlkX : names3.lookup `X = some (.region { base := addr `X 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }) := rfl
      simp only [resolveBufferOperand, hlkX, hsubX, select_2d_row_slice_0n `X m n row, bind, Except.bind]
    have hres_dst : resolveBufferOperand ⟨s, names3, fixed3, some (.real R)⟩ (.ident `x_f) =
        .ok { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 } := rfl
    simp only [execTileLangStmt, htop, TileOpCall.operand?, List.lookup, Option.join, Option.bind_some, id,
      show (`dst == `src) = Bool.false from rfl, beq_self_eq_true, ↓reduceIte,
      hres_src, hres_dst, bind, pure, Except.bind, Except.pure]
    change (match (Ops.copyContract R (.cta cta)
        { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 }
        { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }).run s with
      | some σ' => Except.ok ({ memory := σ', names := names3, fixed := fixed3, floats := some (.real R) } : Expr.Frame)
      | none => Except.error "T.copy contract precondition failed") = _
    rw [hcopy]
  have hpar_step := (exec_loop_parallel_stmt R allocs cta n hn31 f1 _).trans hpar
  have hf2_eq : f2 = ⟨f2.memory, names3, fixed3, some (.real R)⟩ := by
    cases f2; simp only [Expr.Frame.mk.injEq, true_and]; exact ⟨hnames2, hfixed2, hfl2⟩
  have hrsum_step : execTileLangStmt R allocs cta f2
      (.invoke `T.reduce_sum [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
      .ok f3 := by
    rw [hf2_eq]
    have htop : Statement.tileOp (.invoke `T.reduce_sum [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
        .ok ⟨`T.reduce_sum, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
          (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ := rfl
    simp only [execTileLangStmt, htop, bind, pure, Except.bind, Except.pure,
      show (`T.reduce_sum == `T.copy) = Bool.false from rfl, Bool.false_eq_true, ↓reduceIte]
    change (match TileOpCall.run Ops.reduceLibrary (.cta cta) names3
        ⟨`T.reduce_sum, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
          (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ f2.memory with
      | some σ' => Except.ok ({ memory := σ', names := names3, fixed := fixed3, floats := some (.real R) } : Expr.Frame)
      | none => _) = _
    rw [hrsum]
  have hsf_ev := eval_index1_fp32 f3 R rfl `s_f (fragAddr cta `s_f 0) 1 (.integer 0) ⟨0, by decide⟩
    (∑ j : Fin n, Real.exp (xs j)) rfl (eval_int f3 0 (by decide)) (by simpa [f3, fragAddr] using hsf3)
  have hc1_ev := eval_index1_fp32 f3 R rfl `Consts (addr `Consts 0) 2 (.integer 1) ⟨1, by decide⟩
    ln2 rfl (eval_int f3 1 (by decide)) (by simpa [f3, addr] using hc1_3)
  have hlog_ev := eval_fp32_log2 f3 R rfl _ _ hsf_ev
  have hrhs_ev : Expr.eval f3 (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)])) =
      .ok (.float .fp32 (some (logSumExpSpec xs))) := by
    simpa [log2_mul_ln2, logSumExpSpec] using eval_fp32_mul f3 R rfl _ _ _ _ hlog_ev hc1_ev
  have hstore_step : execTileLangStmt R allocs cta f3
      (.assign (.index `Y [.atIndex (.ident `row)])
        (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)]))) =
      .ok { f3 with memory := sFinal } :=
    step_store_global1_bf16 f3 R rfl `Y m (.ident `row) _ row (logSumExpSpec xs) rfl
      (eval_ident f3 `row (.integer row.val) rfl) hrhs_ev
  have ha1 : execTileLangStmt R allocs cta ⟨s, initRowNames m n row, [`X, `Consts, `Y, `row], some (.real R)⟩
      (.assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
      .ok ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩ := rfl
  have ha2 : execTileLangStmt R allocs cta
      ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩
      (.assign (.variable `e_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
      .ok ⟨s, (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩ := rfl
  have ha3 : execTileLangStmt R allocs cta
      ⟨s, (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
        (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
        `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real R)⟩
      (.assign (.variable `s_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok ⟨s, names3, fixed3, some (.real R)⟩ := rfl
  dsimp only [cta] at ha1 ha2 ha3 hcopy_step hpar_step hrsum_step hstore_step
  simp only [directLogSumExpBody, List.foldlM_cons, List.foldlM_nil, bind, pure, Except.bind, Except.pure,
    ha1, ha2, ha3, hcopy_step, hpar_step, hrsum_step, hstore_step]; rfl

/-- Per-CTA correctness of `stable_logsumexp`: executes the quoted AST directly (`T.reduce_max`
→ shifted `T.Parallel(N)` `T.exp2` → `T.reduce_sum` → `m + log(s)`) and matches exact
`logSumExpSpec xs` via `stable_logSumExp_identity`, with full global exterior frame preservation. -/
theorem stable_logsumexp_cta (R : RoundingModel) (m n : Nat) (hn : 0 < n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (s : DistState)
    (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ s', execTileLangCta R (stableLogSumExpBound m n) ⟨0, [row.val]⟩ s = .ok s' ∧
      s'.numRanks = s.numRanks ∧
      s'.cell (addr `Y row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec xs)) ∧
      (∀ a : Addr, a.space = .global 0 → a ≠ addr `Y row.val → s'.cell a = s.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  obtain ⟨σ', hpre, hnr, hmf, hsf, _, hc1', hglob⟩ :=
    exec_shifted_prefix R m n hn hn31 row xs s hx hc0 hc1
  let sFinal := σ'.putCell (addr `Y row.val)
    (Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec xs)))
  refine ⟨sFinal, ?_, hnr, by simp [sFinal], fun a hsp hne =>
    (putCell_cell_ne σ' _ a _ hne).trans (hglob a hsp)⟩
  rw [stableLogSumExpBound, exec_mkLogSumExpProgram R `stable_logsumexp m n hm31 row _ (shiftedAllocs n) s hrank
    (stableLogSumExpBound_accepted m n) (stableLogSumExpBound_allocations m n)]
  rw [stableLogSumExpBody, List.foldlM_append]
  simp only [bind, Except.bind]
  rw [hpre]
  let f : Expr.Frame := ⟨σ', shiftedNames cta m n row, shiftedFixed, some (.real R)⟩
  have hm_ev := eval_index1_fp32 f R rfl `m_f (fragAddr cta `m_f 0) 1 (.integer 0) ⟨0, by decide⟩
    (rowMax hn xs) rfl (eval_int f 0 (by decide)) (by simpa [f, fragAddr] using hmf)
  have hs_ev := eval_index1_fp32 f R rfl `s_f (fragAddr cta `s_f 0) 1 (.integer 0) ⟨0, by decide⟩
    (∑ j : Fin n, Real.exp (xs j - rowMax hn xs)) rfl (eval_int f 0 (by decide)) (by simpa [f, fragAddr] using hsf)
  have hc1_ev := eval_index1_fp32 f R rfl `Consts (addr `Consts 0) 2 (.integer 1) ⟨1, by decide⟩
    ln2 rfl (eval_int f 1 (by decide)) (by simpa [f, addr] using hc1')
  have hlog_ev := eval_fp32_log2 f R rfl _ _ hs_ev
  have hmul_ev : Expr.eval f (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)])) =
      .ok (.float .fp32 (some (Real.log (∑ j : Fin n, Real.exp (xs j - rowMax hn xs))))) := by
    simpa [log2_mul_ln2] using eval_fp32_mul f R rfl _ _ _ _ hlog_ev hc1_ev
  have hadd_ev : Expr.eval f (.binary .add (.index `m_f [.atIndex (.integer 0)])
      (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)]))) =
      .ok (.float .fp32 (some (logSumExpSpec xs))) := by
    simpa [stable_logSumExp_identity hn xs (rowMax hn xs)] using eval_fp32_add f R rfl _ _ _ _ hm_ev hmul_ev
  have hstore : execTileLangStmt R (shiftedAllocs n) cta f
      (.assign (.index `Y [.atIndex (.ident `row)])
        (.binary .add (.index `m_f [.atIndex (.integer 0)])
          (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)])))) =
      .ok { f with memory := sFinal } :=
    step_store_global1_bf16 f R rfl `Y m (.ident `row) _ row (logSumExpSpec xs) rfl
      (eval_ident f `row (.integer row.val) rfl) hadd_ev
  simp only [List.foldlM_cons, List.foldlM_nil, bind, pure, Except.bind, Except.pure]
  rw [hstore]; rfl

/-- Pure-real collapse of all three branches of `guarded_logsumexp` (`keep`, `simplify`,
`fallback`) to `m + Real.log s` whenever `0 < s`. -/
private theorem guarded_branches_collapse (m s : ℝ) (hs : 0 < s) :
    let p := s * Real.exp m
    let keep := if !decide (p < (1 / 2 : ℝ)) then !decide ((2 : ℝ) < p) else Bool.false
    let direct := Real.log (if keep then p else 1)
    let split_m := if keep then 0 else m
    let abs_m := if decide (split_m < 0) then -split_m else split_m
    let simplify := if decide ((1 / 2 : ℝ) < abs_m) then !decide ((80 : ℝ) < abs_m) else Bool.false
    let fallback := Real.log (Real.exp (if simplify then 0 else split_m))
    let log_em := if simplify then split_m else fallback
    let split := Real.log (if keep then 1 else s) + log_em
    (if keep then direct else split) = m + Real.log s := by
  intro p keep direct split_m abs_m simplify fallback log_em split
  cases hk : keep
  · simp only [split, log_em, fallback, split_m, hk, Bool.false_eq_true, ↓reduceIte]
    cases hsmp : simplify
    · simp [Real.log_exp]; ring
    · simp; ring
  · simp only [direct, hk, ↓reduceIte, p, Real.log_mul hs.ne' (Real.exp_pos m).ne', Real.log_exp]
    ring

/-- Per-CTA correctness of `guarded_logsumexp`: executes all 12 guarded fallback statements
directly from the quoted AST, proving exact agreement with `logSumExpSpec xs` across all three
branch regimes (`keep`, `simplify`, `fallback`) with full global exterior frame preservation. -/
theorem guarded_logsumexp_cta (R : RoundingModel) (m n : Nat) (hn : 0 < n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (s : DistState)
    (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ s', execTileLangCta R (guardedLogSumExpBound m n) ⟨0, [row.val]⟩ s = .ok s' ∧
      s'.numRanks = s.numRanks ∧
      s'.cell (addr `Y row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec xs)) ∧
      (∀ a : Addr, a.space = .global 0 → a ≠ addr `Y row.val → s'.cell a = s.cell a) := by
  let cta : Cta := ⟨0, [row.val]⟩
  obtain ⟨σ', hpre, hnr, hmf, hsf, hc0', hc1', hglob⟩ :=
    exec_shifted_prefix R m n hn hn31 row xs s hx hc0 hc1
  let mv : ℝ := rowMax hn xs
  let sv : ℝ := ∑ j : Fin n, Real.exp (xs j - mv)
  have hsv_pos : 0 < sv := sum_exp_pos hn (fun j => xs j - mv)
  let sFinal := σ'.putCell (addr `Y row.val)
    (Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec xs)))
  refine ⟨sFinal, ?_, hnr, by simp [sFinal], fun a hsp hne =>
    (putCell_cell_ne σ' _ a _ hne).trans (hglob a hsp)⟩
  rw [guardedLogSumExpBound, exec_mkLogSumExpProgram R `guarded_logsumexp m n hm31 row _ (shiftedAllocs n) s hrank
    (guardedLogSumExpBound_accepted m n) rfl]
  rw [guardedLogSumExpBody, List.foldlM_append]
  simp only [bind, Except.bind]
  rw [hpre]
  -- Step through the 12 scalar statements in `guardedLogSumExpTail` via clean `Expr` lemmas
  let p : ℝ := sv * Real.exp mv
  let keep : Bool := if !decide (p < (1 / 2 : ℝ)) then !decide ((2 : ℝ) < p) else Bool.false
  let direct : ℝ := Real.log (if keep then p else 1)
  let split_m : ℝ := if keep then 0 else mv
  let abs_m : ℝ := if decide (split_m < 0) then -split_m else split_m
  let simplify : Bool := if decide ((1 / 2 : ℝ) < abs_m) then !decide ((80 : ℝ) < abs_m) else Bool.false
  let fallback : ℝ := Real.log (Real.exp (if simplify then 0 else split_m))
  let log_em : ℝ := if simplify then split_m else fallback
  let split : ℝ := Real.log (if keep then 1 else sv) + log_em
  have hcollapse : (if keep then direct else split) = logSumExpSpec xs :=
    (guarded_branches_collapse mv sv hsv_pos).trans (stable_logSumExp_identity hn xs mv)
  let f0 : Expr.Frame := ⟨σ', shiftedNames cta m n row, shiftedFixed, some (.real R)⟩
  let f1 : Expr.Frame := { f0 with names := (`m, .float .fp32 (some mv)) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`s, .float .fp32 (some sv)) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`p, .float .fp32 (some p)) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`keep, .boolean keep) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`direct, .float .fp32 (some direct)) :: f4.names }
  let f6 : Expr.Frame := { f5 with names := (`split_m, .float .fp32 (some split_m)) :: f5.names }
  let f7 : Expr.Frame := { f6 with names := (`abs_m, .float .fp32 (some abs_m)) :: f6.names }
  let f8 : Expr.Frame := { f7 with names := (`simplify, .boolean simplify) :: f7.names }
  let f9 : Expr.Frame := { f8 with names := (`fallback, .float .fp32 (some fallback)) :: f8.names }
  let f10 : Expr.Frame := { f9 with names := (`log_em, .float .fp32 (some log_em)) :: f9.names }
  let f11 : Expr.Frame := { f10 with names := (`split, .float .fp32 (some split)) :: f10.names }
  have hs1 : execTileLangStmt R (shiftedAllocs n) cta f0 (.assign (.variable `m) (.index `m_f [.atIndex (.integer 0)])) = .ok f1 := by
    refine step_assign_var_fresh f0 `m _ (.float .fp32 (some mv)) (show `m ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    exact eval_index1_fp32 f0 R rfl `m_f (fragAddr cta `m_f 0) 1 (.integer 0) ⟨0, by decide⟩ mv
      rfl (eval_int f0 0 (by decide)) (by simpa [f0, fragAddr] using hmf)
  have hs2 : execTileLangStmt R (shiftedAllocs n) cta f1 (.assign (.variable `s) (.index `s_f [.atIndex (.integer 0)])) = .ok f2 := by
    refine step_assign_var_fresh f1 `s _ (.float .fp32 (some sv)) (show `s ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    exact eval_index1_fp32 f1 R rfl `s_f (fragAddr cta `s_f 0) 1 (.integer 0) ⟨0, by decide⟩ sv
      rfl (eval_int f1 0 (by decide)) (by simpa [f1, f0, fragAddr] using hsf)
  have hs3 : execTileLangStmt R (shiftedAllocs n) cta f2
      (.assign (.variable `p) (.binary .mul (.ident `s) (.call `T.exp2 [.pos (.binary .mul (.ident `m) (.index `Consts [.atIndex (.integer 0)]))]))) = .ok f3 := by
    refine step_assign_var_fresh f2 `p _ (.float .fp32 (some p)) (show `p ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    have hm_e := eval_ident f2 `m _ rfl
    have hs_e := eval_ident f2 `s _ rfl
    have hc0_e := eval_index1_fp32 f2 R rfl `Consts (addr `Consts 0) 2 (.integer 0) ⟨0, by decide⟩ log2e
      rfl (eval_int f2 0 (by decide)) (by simpa [f2, f1, f0, addr] using hc0')
    have hexp_e : Expr.eval f2 (.call `T.exp2 [.pos (.binary .mul (.ident `m) (.index `Consts [.atIndex (.integer 0)]))]) =
        .ok (.float .fp32 (some (Real.exp mv))) := by
      simpa [exp2_mul_log2e] using eval_fp32_exp2 f2 R rfl _ _ (eval_fp32_mul f2 R rfl _ _ _ _ hm_e hc0_e)
    exact eval_fp32_mul f2 R rfl _ _ _ _ hs_e hexp_e
  have hs4 : execTileLangStmt R (shiftedAllocs n) cta f3
      (.assign (.variable `keep) (.call `T.if_then_else [.pos (.binary .ge (.ident `p) (.decimal "0.5")),
        .pos (.binary .le (.ident `p) (.decimal "2.0")), .pos (.boolean Bool.false)])) = .ok f4 := by
    refine step_assign_var_fresh f3 `keep _ (.boolean keep) (show `keep ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    have hp_e := eval_ident f3 `p _ rfl
    have hge := eval_fp32_cmp_ge_dec f3 R rfl _ p "0.5" (1 / 2 : ℝ) hp_e (eval_dec_0_5 f3 R rfl)
    have hle := eval_fp32_cmp_le_dec f3 R rfl _ p "2.0" 2 hp_e (eval_dec_2_0 f3 R rfl)
    rw [eval_if_then_else f3 _ _ _ _ hge]
    cases hb : (!@decide (p < (1 / 2 : ℝ)) (Classical.propDecidable _))
    · simp only [keep, hb, Bool.false_eq_true, ↓reduceIte, eval_bool]
    · simp only [keep, hb, ↓reduceIte, hle]
  have hs5 : execTileLangStmt R (shiftedAllocs n) cta f4
      (.assign (.variable `direct) (.binary .mul
        (.call `T.log2 [.pos (.call `T.if_then_else [.pos (.ident `keep), .pos (.ident `p), .pos (.decimal "1.0")])])
        (.index `Consts [.atIndex (.integer 1)]))) = .ok f5 := by
    refine step_assign_var_fresh f4 `direct _ (.float .fp32 (some direct)) (show `direct ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    have hite : Expr.eval f4 (.call `T.if_then_else [.pos (.ident `keep), .pos (.ident `p), .pos (.decimal "1.0")]) =
        if keep then .ok (.float .fp32 (some p)) else .ok (.float .real (some 1)) := by
      rw [eval_if_then_else f4 _ _ _ _ (eval_ident f4 `keep _ rfl)]
      cases keep <;> simp [eval_ident f4 `p _ rfl, eval_dec_1_0 f4 R rfl]
    have hlog : Expr.eval f4 (.call `T.log2 [.pos (.call `T.if_then_else [.pos (.ident `keep), .pos (.ident `p), .pos (.decimal "1.0")])]) =
        .ok (.float .fp32 (some (Real.log (if keep then p else 1) / Real.log 2))) := by
      cases hk : keep
      · simp only [hk, Bool.false_eq_true, ↓reduceIte] at hite ⊢
        exact eval_real_log2 f4 R rfl _ 1 hite
      · simp only [hk, ↓reduceIte] at hite ⊢
        exact eval_fp32_log2 f4 R rfl _ _ hite
    have hc1_e := eval_index1_fp32 f4 R rfl `Consts (addr `Consts 0) 2 (.integer 1) ⟨1, by decide⟩ ln2
      rfl (eval_int f4 1 (by decide)) (by simpa [f4, f3, f2, f1, f0, addr] using hc1')
    simpa [direct, log2_mul_ln2] using eval_fp32_mul f4 R rfl _ _ _ _ hlog hc1_e
  have hs6 : execTileLangStmt R (shiftedAllocs n) cta f5
      (.assign (.variable `split_m) (.call `T.if_then_else [.pos (.ident `keep), .pos (.decimal "0.0"), .pos (.ident `m)])) = .ok f6 := by
    have hev : Expr.eval f5 (.call `T.if_then_else [.pos (.ident `keep), .pos (.decimal "0.0"), .pos (.ident `m)]) =
        if keep then .ok (.float .real (some 0)) else .ok (.float .fp32 (some mv)) := by
      rw [eval_if_then_else f5 _ _ _ _ (eval_ident f5 `keep _ rfl)]
      cases keep <;> simp [eval_dec_0_0 f5 R rfl, eval_ident f5 `m _ rfl]
    cases hk : keep
    · simp only [hk, Bool.false_eq_true, ↓reduceIte] at hev
      have hst := step_assign_var_fresh f5 `split_m _ (.float .fp32 (some mv)) (show `split_m ∉ shiftedFixed by decide) rfl hev (fun _ h => by cases h)
      simpa [f6, split_m, hk] using hst
    · simp only [hk, ↓reduceIte] at hev
      have hst := step_assign_var_fresh f5 `split_m _ (.float .real (some 0)) (show `split_m ∉ shiftedFixed by decide) rfl hev (fun _ h => by cases h)
      simpa [f6, split_m, hk] using hst
  have hs7 : execTileLangStmt R (shiftedAllocs n) cta f6
      (.assign (.variable `abs_m) (.call `T.if_then_else [.pos (.binary .lt (.ident `split_m) (.decimal "0.0")),
        .pos (.neg (.ident `split_m)), .pos (.ident `split_m)])) = .ok f7 := by
    refine step_assign_var_fresh f6 `abs_m _ (.float .fp32 (some abs_m)) (show `abs_m ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    have hsm := eval_ident f6 `split_m _ rfl
    have hlt := eval_fp32_cmp_lt_dec f6 R rfl _ split_m "0.0" 0 hsm (eval_dec_0_0 f6 R rfl)
    rw [eval_if_then_else f6 _ _ _ _ hlt]
    cases hb : decide (split_m < 0) <;> simp [abs_m, hb, hsm, eval_fp32_neg_ident f6 `split_m _ hsm]
  have hs8 : execTileLangStmt R (shiftedAllocs n) cta f7
      (.assign (.variable `simplify) (.call `T.if_then_else [.pos (.binary .lt (.decimal "0.5") (.ident `abs_m)),
        .pos (.binary .le (.ident `abs_m) (.decimal "80.0")), .pos (.boolean Bool.false)])) = .ok f8 := by
    refine step_assign_var_fresh f7 `simplify _ (.boolean simplify) (show `simplify ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    have ham := eval_ident f7 `abs_m _ rfl
    have hlt := eval_dec_cmp_lt_fp32 f7 R rfl "0.5" (1 / 2 : ℝ) _ abs_m (eval_dec_0_5 f7 R rfl) ham
    have hle := eval_fp32_cmp_le_dec f7 R rfl _ abs_m "80.0" 80 ham (eval_dec_80_0 f7 R rfl)
    rw [eval_if_then_else f7 _ _ _ _ hlt]
    cases hb : @decide ((1 / 2 : ℝ) < abs_m) (Classical.propDecidable _)
    · simp only [simplify, hb, Bool.false_eq_true, ↓reduceIte, eval_bool]
    · simp only [simplify, hb, ↓reduceIte, hle]
  have hs9 : execTileLangStmt R (shiftedAllocs n) cta f8
      (.assign (.variable `fallback) (.binary .mul
        (.call `T.log2 [.pos (.call `T.exp2 [.pos (.binary .mul
          (.call `T.if_then_else [.pos (.ident `simplify), .pos (.decimal "0.0"), .pos (.ident `split_m)])
          (.index `Consts [.atIndex (.integer 0)]))])])
        (.index `Consts [.atIndex (.integer 1)]))) = .ok f9 := by
    refine step_assign_var_fresh f8 `fallback _ (.float .fp32 (some fallback)) (show `fallback ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    have hc0_e := eval_index1_fp32 f8 R rfl `Consts (addr `Consts 0) 2 (.integer 0) ⟨0, by decide⟩ log2e
      rfl (eval_int f8 0 (by decide)) (by simpa [f8, f7, f6, f5, f4, f3, f2, f1, f0, addr] using hc0')
    have hc1_e := eval_index1_fp32 f8 R rfl `Consts (addr `Consts 0) 2 (.integer 1) ⟨1, by decide⟩ ln2
      rfl (eval_int f8 1 (by decide)) (by simpa [f8, f7, f6, f5, f4, f3, f2, f1, f0, addr] using hc1')
    have hite : Expr.eval f8 (.call `T.if_then_else [.pos (.ident `simplify), .pos (.decimal "0.0"), .pos (.ident `split_m)]) =
        if simplify then .ok (.float .real (some 0)) else .ok (.float .fp32 (some split_m)) := by
      rw [eval_if_then_else f8 _ _ _ _ (eval_ident f8 `simplify _ rfl)]
      cases simplify <;> simp [eval_dec_0_0 f8 R rfl, eval_ident f8 `split_m _ rfl]
    have hmul0 : Expr.eval f8 (.binary .mul
        (.call `T.if_then_else [.pos (.ident `simplify), .pos (.decimal "0.0"), .pos (.ident `split_m)])
        (.index `Consts [.atIndex (.integer 0)])) =
        .ok (.float .fp32 (some ((if simplify then 0 else split_m) * log2e))) := by
      cases hsmp : simplify
      · simp only [hsmp, Bool.false_eq_true, ↓reduceIte] at hite ⊢
        exact eval_fp32_mul f8 R rfl _ _ _ _ hite hc0_e
      · simp only [hsmp, ↓reduceIte] at hite ⊢
        exact eval_real_fp32_mul f8 R rfl _ _ 0 log2e hite hc0_e
    have hexp_e : Expr.eval f8 (.call `T.exp2 [.pos (.binary .mul
        (.call `T.if_then_else [.pos (.ident `simplify), .pos (.decimal "0.0"), .pos (.ident `split_m)])
        (.index `Consts [.atIndex (.integer 0)]))]) =
        .ok (.float .fp32 (some (Real.exp (if simplify then 0 else split_m)))) := by
      have h := eval_fp32_exp2 f8 R rfl _ _ hmul0
      rw [exp2_mul_log2e] at h; exact h
    have hlog_e := eval_fp32_log2 f8 R rfl _ _ hexp_e
    have hmul1 := eval_fp32_mul f8 R rfl _ _ _ _ hlog_e hc1_e
    rw [log2_mul_ln2] at hmul1; exact hmul1
  have hs10 : execTileLangStmt R (shiftedAllocs n) cta f9
      (.assign (.variable `log_em) (.call `T.if_then_else [.pos (.ident `simplify), .pos (.ident `split_m), .pos (.ident `fallback)])) = .ok f10 := by
    refine step_assign_var_fresh f9 `log_em _ (.float .fp32 (some log_em)) (show `log_em ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    rw [eval_if_then_else f9 _ _ _ _ (eval_ident f9 `simplify _ rfl)]
    cases hsmp : simplify <;> simp [log_em, hsmp, eval_ident f9 `split_m _ rfl, eval_ident f9 `fallback _ rfl]
  have hs11 : execTileLangStmt R (shiftedAllocs n) cta f10
      (.assign (.variable `split) (.binary .add
        (.binary .mul (.call `T.log2 [.pos (.call `T.if_then_else [.pos (.ident `keep), .pos (.decimal "1.0"), .pos (.ident `s)])])
          (.index `Consts [.atIndex (.integer 1)]))
        (.ident `log_em))) = .ok f11 := by
    refine step_assign_var_fresh f10 `split _ (.float .fp32 (some split)) (show `split ∉ shiftedFixed by decide) rfl ?_ (fun _ h => by cases h)
    have hite : Expr.eval f10 (.call `T.if_then_else [.pos (.ident `keep), .pos (.decimal "1.0"), .pos (.ident `s)]) =
        if keep then .ok (.float .real (some 1)) else .ok (.float .fp32 (some sv)) := by
      rw [eval_if_then_else f10 _ _ _ _ (eval_ident f10 `keep _ rfl)]
      cases keep <;> simp [eval_dec_1_0 f10 R rfl, eval_ident f10 `s _ rfl]
    have hlog : Expr.eval f10 (.call `T.log2 [.pos (.call `T.if_then_else [.pos (.ident `keep), .pos (.decimal "1.0"), .pos (.ident `s)])]) =
        .ok (.float .fp32 (some (Real.log (if keep then 1 else sv) / Real.log 2))) := by
      cases hk : keep
      · simp only [hk, Bool.false_eq_true, ↓reduceIte] at hite ⊢
        exact eval_fp32_log2 f10 R rfl _ _ hite
      · simp only [hk, ↓reduceIte] at hite ⊢
        exact eval_real_log2 f10 R rfl _ 1 hite
    have hc1_e := eval_index1_fp32 f10 R rfl `Consts (addr `Consts 0) 2 (.integer 1) ⟨1, by decide⟩ ln2
      rfl (eval_int f10 1 (by decide)) (by simpa [f10, f9, f8, f7, f6, f5, f4, f3, f2, f1, f0, addr] using hc1')
    have hmul : Expr.eval f10 (.binary .mul (.call `T.log2 [.pos (.call `T.if_then_else [.pos (.ident `keep), .pos (.decimal "1.0"), .pos (.ident `s)])])
        (.index `Consts [.atIndex (.integer 1)])) = .ok (.float .fp32 (some (Real.log (if keep then 1 else sv)))) := by
      simpa [log2_mul_ln2] using eval_fp32_mul f10 R rfl _ _ _ _ hlog hc1_e
    exact eval_fp32_add f10 R rfl _ _ _ _ hmul (eval_ident f10 `log_em _ rfl)
  have hs12 : execTileLangStmt R (shiftedAllocs n) cta f11
      (.assign (.index `Y [.atIndex (.ident `row)])
        (.call `T.if_then_else [.pos (.ident `keep), .pos (.ident `direct), .pos (.ident `split)])) =
      .ok { f11 with memory := sFinal } := by
    have hrhs : Expr.eval f11 (.call `T.if_then_else [.pos (.ident `keep), .pos (.ident `direct), .pos (.ident `split)]) =
        .ok (.float .fp32 (some (logSumExpSpec xs))) := by
      rw [eval_if_then_else f11 _ _ _ _ (eval_ident f11 `keep _ rfl), ← hcollapse]
      cases hk : keep <;> simp [eval_ident f11 `direct _ rfl, eval_ident f11 `split _ rfl]
    exact step_store_global1_bf16 f11 R rfl `Y m (.ident `row) _ row (logSumExpSpec xs) rfl
      (eval_ident f11 `row (.integer row.val) rfl) hrhs
  dsimp only [cta, f0] at hs1 hs2 hs3 hs4 hs5 hs6 hs7 hs8 hs9 hs10 hs11 hs12
  simp only [guardedLogSumExpTail, List.foldlM_cons, List.foldlM_nil, bind, pure, Except.bind, Except.pure,
    hs1, hs2, hs3, hs4, hs5, hs6, hs7, hs8, hs9, hs10, hs11, hs12]; rfl

/-! ## 7. Arbitrary `Nodup` covering-schedule whole-grid correctness -/

private theorem grid_of_cta (R : RoundingModel) (p : Program) (m n : Nat)
    (xs : Fin m → Fin n → ℝ)
    (hcta : ∀ (row : Fin m) (s : DistState),
      0 < s.numRanks →
      (∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs row j))) →
      s.cell (addr `Consts 0) = .of .fp32 (some log2e) →
      s.cell (addr `Consts 1) = .of .fp32 (some ln2) →
      ∃ s', execTileLangCta R p ⟨0, [row.val]⟩ s = .ok s' ∧
        s'.numRanks = s.numRanks ∧
        s'.cell (addr `Y row.val) = Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec (xs row))) ∧
        (∀ a : Addr, a.space = .global 0 → a ≠ addr `Y row.val → s'.cell a = s.cell a))
    (sched : List (Fin m)) (hnd : sched.Nodup) (s : DistState)
    (hrank : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ s', runSchedule R p sched s = .ok s' ∧
      s'.numRanks = s.numRanks ∧
      (∀ r ∈ sched, s'.cell (addr `Y r.val) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec (xs r)))) ∧
      (∀ a : Addr, a.space = .global 0 → (∀ r ∈ sched, a ≠ addr `Y r.val) → s'.cell a = s.cell a) := by
  induction sched generalizing s with
  | nil =>
    exact ⟨s, rfl, rfl, fun _ h => absurd h (List.not_mem_nil), fun _ _ _ => rfl⟩
  | cons r rest ih =>
    obtain ⟨hrNotMem, hndRest⟩ := List.nodup_cons.mp hnd
    obtain ⟨s1, hrun1, hnr1, hy1, hfr1⟩ := hcta r s hrank (hx r) hc0 hc1
    have hxy : ∀ (r' : Fin m) (j : Fin n), addr `X (r'.val * n + j.val) ≠ addr `Y r.val :=
      fun _ _ => addr_ne_of_region (DSL.atomicName_toString_ne : (`X).toString ≠ (`Y).toString)
    have hcy : ∀ k, addr `Consts k ≠ addr `Y r.val :=
      fun _ => addr_ne_of_region (DSL.atomicName_toString_ne : (`Consts).toString ≠ (`Y).toString)
    obtain ⟨s2, hrun2, hnr2, hy2, hfr2⟩ := ih hndRest s1 (hnr1 ▸ hrank)
      (fun r' j => (hfr1 _ rfl (hxy r' j)).trans (hx r' j))
      ((hfr1 _ rfl (hcy 0)).trans hc0)
      ((hfr1 _ rfl (hcy 1)).trans hc1)
    refine ⟨s2, ?_, hnr2.trans hnr1, ?_, ?_⟩
    · simp only [runSchedule, List.foldlM_cons, bind, Except.bind, hrun1]; exact hrun2
    · intro r' hr'
      rcases List.mem_cons.mp hr' with rfl | hrest
      · rw [hfr2 (addr `Y r'.val) rfl (fun r2 hr2 heq =>
          hrNotMem ((Fin.ext (congrArg Addr.offset heq)) ▸ hr2))]
        exact hy1
      · exact hy2 r' hrest
    · intro a hsp hne
      rw [hfr2 a hsp (fun r2 hr2 => hne r2 (List.mem_cons_of_mem r hr2))]
      exact hfr1 a hsp (hne r (List.mem_cons_self ..))

/-- Whole-grid correctness of `direct_logsumexp` under any `Nodup` covering CTA schedule. -/
theorem direct_logsumexp_grid (R : RoundingModel) (m n : Nat) (hn : 0 < n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (xs : Fin m → Fin n → ℝ) (sched : List (Fin m)) (hnd : sched.Nodup) (hcov : ∀ r : Fin m, r ∈ sched)
    (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ s', runSchedule R (directLogSumExpBound m n) sched s = .ok s' ∧
      (∀ r : Fin m, s'.cell (addr `Y r.val) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec (xs r)))) ∧
      (∀ a : Addr, a.space = .global 0 → (∀ r : Fin m, a ≠ addr `Y r.val) → s'.cell a = s.cell a) := by
  obtain ⟨s', hr, _, ho, hf⟩ := grid_of_cta R (directLogSumExpBound m n) m n xs
    (fun r s' hrk hx' hc0' hc1' => direct_logsumexp_cta R m n hn hm31 hn31 r (xs r) s' hrk hx' hc0' hc1')
    sched hnd s hrank hx hc0 hc1
  exact ⟨s', hr, fun r => ho r (hcov r), fun a hsp hne => hf a hsp (fun r _ => hne r)⟩

/-- Whole-grid correctness of `stable_logsumexp` under any `Nodup` covering CTA schedule. -/
theorem stable_logsumexp_grid (R : RoundingModel) (m n : Nat) (hn : 0 < n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (xs : Fin m → Fin n → ℝ) (sched : List (Fin m)) (hnd : sched.Nodup) (hcov : ∀ r : Fin m, r ∈ sched)
    (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ s', runSchedule R (stableLogSumExpBound m n) sched s = .ok s' ∧
      (∀ r : Fin m, s'.cell (addr `Y r.val) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec (xs r)))) ∧
      (∀ a : Addr, a.space = .global 0 → (∀ r : Fin m, a ≠ addr `Y r.val) → s'.cell a = s.cell a) := by
  obtain ⟨s', hr, _, ho, hf⟩ := grid_of_cta R (stableLogSumExpBound m n) m n xs
    (fun r s' hrk hx' hc0' hc1' => stable_logsumexp_cta R m n hn hm31 hn31 r (xs r) s' hrk hx' hc0' hc1')
    sched hnd s hrank hx hc0 hc1
  exact ⟨s', hr, fun r => ho r (hcov r), fun a hsp hne => hf a hsp (fun r _ => hne r)⟩

/-- Whole-grid correctness of `guarded_logsumexp` under any `Nodup` covering CTA schedule. -/
theorem guarded_logsumexp_grid (R : RoundingModel) (m n : Nat) (hn : 0 < n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (xs : Fin m → Fin n → ℝ) (sched : List (Fin m)) (hnd : sched.Nodup) (hcov : ∀ r : Fin m, r ∈ sched)
    (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ s', runSchedule R (guardedLogSumExpBound m n) sched s = .ok s' ∧
      (∀ r : Fin m, s'.cell (addr `Y r.val) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (logSumExpSpec (xs r)))) ∧
      (∀ a : Addr, a.space = .global 0 → (∀ r : Fin m, a ≠ addr `Y r.val) → s'.cell a = s.cell a) := by
  obtain ⟨s', hr, _, ho, hf⟩ := grid_of_cta R (guardedLogSumExpBound m n) m n xs
    (fun r s' hrk hx' hc0' hc1' => guarded_logsumexp_cta R m n hn hm31 hn31 r (xs r) s' hrk hx' hc0' hc1')
    sched hnd s hrank hx hc0 hc1
  exact ⟨s', hr, fun r => ho r (hcov r), fun a hsp hne => hf a hsp (fun r _ => hne r)⟩

/-- Cell-for-cell agreement across all three positive TileLang LogSumExp kernels
(`direct`, `stable`, `guarded`) over all global memory cells for every `RoundingModel R`. -/
theorem logsumexp_variants_agree_grid (R : RoundingModel) (m n : Nat) (hn : 0 < n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (xs : Fin m → Fin n → ℝ) (sched : List (Fin m)) (hnd : sched.Nodup) (hcov : ∀ r : Fin m, r ∈ sched)
    (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ (r : Fin m) (j : Fin n), s.cell (addr `X (r.val * n + j.val)) = .of .fp32 (some (xs r j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ sd ss sg,
      runSchedule R (directLogSumExpBound m n) sched s = .ok sd ∧
      runSchedule R (stableLogSumExpBound m n) sched s = .ok ss ∧
      runSchedule R (guardedLogSumExpBound m n) sched s = .ok sg ∧
      (∀ a : Addr, a.space = .global 0 → sd.cell a = ss.cell a ∧ ss.cell a = sg.cell a) := by
  obtain ⟨sd, hrd, hod, hfd⟩ := direct_logsumexp_grid R m n hn hm31 hn31 xs sched hnd hcov s hrank hx hc0 hc1
  obtain ⟨ss, hrs, hos, hfs⟩ := stable_logsumexp_grid R m n hn hm31 hn31 xs sched hnd hcov s hrank hx hc0 hc1
  obtain ⟨sg, hrg, hog, hfg⟩ := guarded_logsumexp_grid R m n hn hm31 hn31 xs sched hnd hcov s hrank hx hc0 hc1
  refine ⟨sd, ss, sg, hrd, hrs, hrg, fun a hsp => ?_⟩
  by_cases hhit : ∃ r : Fin m, a = addr `Y r.val
  · obtain ⟨r, rfl⟩ := hhit
    exact ⟨(hod r).trans (hos r).symm, (hos r).trans (hog r).symm⟩
  · push Not at hhit
    exact ⟨(hfd a hsp hhit).trans (hfs a hsp hhit).symm, (hfs a hsp hhit).trans (hfg a hsp hhit).symm⟩

/-! ## 8. Signed A5.7 `T.Parallel` permutation independence & cross-frontend Triton agreement -/

/-- Contract representing one iteration `j` of the `T.Parallel(N)` shifted-exp loop in
`stable_logsumexp` / `guarded_logsumexp`. -/
def shiftedExpContract (cta : Cta) (assign : Nat → Agent) (j : Nat) : Ops.Contract :=
  Ops.writeContract (assign j) (ViewName.Visible (assign j) (fragAddr cta `e_f j))
    {fragAddr cta `x_f j, fragAddr cta `m_f 0, addr `Consts 0}
    {fragAddr cta `e_f j}
    (fun f _ =>
      let xv := Ops.readFloat .fp32 (f (fragAddr cta `x_f j))
      let mv := Ops.readFloat .fp32 (f (fragAddr cta `m_f 0))
      let cv := Ops.readFloat .fp32 (f (addr `Consts 0))
      .of .fp32 (WithBot.realExp2 (WithBot.realMul (WithBot.realSub xv mv) cv)))

/-- Segment representing one iteration `j` of the `T.Parallel(N)` shifted-exp loop. -/
def shiftedExpSeg (cta : Cta) (assign : Nat → Agent) (j : Nat) : Segment :=
  (shiftedExpContract cta assign j).segment

private theorem shiftedExpSeg_keepsLocal (cta : Cta) (assign : Nat → Agent) (j : Nat) :
    Parallel.KeepsLocal (shiftedExpSeg cta assign j) := by
  intro σ σ' h
  obtain ⟨_, rfl⟩ := Ops.writeContract_run h
  rfl

private theorem shiftedExpSeg_footprintSound (cta : Cta) (assign : Nat → Agent)
    (hcta : ∀ j, (assign j).cta? = some cta) (j : Nat) :
    (shiftedExpSeg cta assign j).FootprintSound := by
  refine Ops.writeContract_sound (fun hv => ⟨⟨cta, hcta j⟩, fun p hp => ?_⟩) ?_
  · have hp' : p = fragAddr cta `e_f j := by simpa using hp
    exact hp' ▸ hv
  · intro f₁ f₂ hag _ _
    have hx : f₁ (fragAddr cta `x_f j) = f₂ (fragAddr cta `x_f j) := hag _ (by simp)
    have hm : f₁ (fragAddr cta `m_f 0) = f₂ (fragAddr cta `m_f 0) := hag _ (by simp)
    have hc : f₁ (addr `Consts 0) = f₂ (addr `Consts 0) := hag _ (by simp)
    simp [hx, hm, hc]

/-- Signed A5.7 non-interference and permutation independence for the `T.Parallel(N)` shifted-exp
loop of `stable_logsumexp` and `guarded_logsumexp`: any permutation `perm` of `0..n-1` under any
CTA-internal thread assignment yields the exact same `DistState`. -/
theorem stable_logsumexp_parallel_perm (cta : Cta) (n : Nat) (assign : Nat → Agent)
    (hcta : ∀ j, (assign j).cta? = some cta)
    (perm : List Nat) (hperm : perm.Perm (List.range n)) (σ : DistState) :
    Parallel.runAll (perm.map (shiftedExpSeg cta assign)) σ =
      Parallel.runAll ((List.range n).map (shiftedExpSeg cta assign)) σ := by
  have hob : Parallel.Obligation (shiftedExpSeg cta assign) (List.range n) σ := by
    refine ⟨List.nodup_range, fun i _ => shiftedExpSeg_footprintSound cta assign hcta i, ?_, ?_⟩
    · intro i _ j _ hij
      rw [Set.disjoint_left]
      intro a ha hmem
      have ha' : a = fragAddr cta `e_f i := by simpa [shiftedExpSeg, shiftedExpContract, Ops.Contract.segment, Ops.writeContract] using ha
      subst ha'
      simp only [shiftedExpSeg, shiftedExpContract, Ops.Contract.segment, Ops.writeContract,
        Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hmem
      rcases hmem with (h | h | h) | h
      · exact fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`e_f).toString ≠ (`x_f).toString) h
      · exact fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`e_f).toString ≠ (`m_f).toString) h
      · exact frag_ne_global h
      · exact hij (congrArg Addr.offset h)
    · intro i _ j _ _
      exact Or.inr ⟨shiftedExpSeg_keepsLocal cta assign i, shiftedExpSeg_keepsLocal cta assign j⟩
  exact Parallel.runAll_perm hob hperm

/-- Cross-frontend real-semantics agreement between TileLang (`direct_logsumexp`, `stable_logsumexp`,
`guarded_logsumexp`) under `RoundingModel.triv` and the existing Triton `StableLogSumExp`
specification (`bench/examples/StableLogSumExp/RealCorrect.lean`), reused UNCHANGED. -/
theorem logsumexp_agrees_with_triton_spec (n : Nat) (hn : 0 < n) (hn31 : n < 2 ^ 31)
    (xs : Fin n → ℝ) (s : DistState) (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    Spec.Real (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO n ⊨
        fun row _ => logSumExpSpec row) ∧
    Spec.Real (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO n ⊨
        fun row _ => logSumExpSpec row) ∧
    ∃ sd ss sg,
      execTileLangCta .triv (directLogSumExpBound 1 n) ⟨0, [0]⟩ s = .ok sd ∧
      execTileLangCta .triv (stableLogSumExpBound 1 n) ⟨0, [0]⟩ s = .ok ss ∧
      execTileLangCta .triv (guardedLogSumExpBound 1 n) ⟨0, [0]⟩ s = .ok sg ∧
      sd.cell (addr `Y 0) = .of .bf16 (some (logSumExpSpec xs)) ∧
      ss.cell (addr `Y 0) = .of .bf16 (some (logSumExpSpec xs)) ∧
      sg.cell (addr `Y 0) = .of .bf16 (some (logSumExpSpec xs)) := by
  have hx' : ∀ j : Fin n, s.cell (addr `X (0 * n + j.val)) = .of .fp32 (some (xs j)) := by
    simpa using hx
  obtain ⟨sd, hrd, _, hyd, _⟩ := direct_logsumexp_cta .triv 1 n hn (by decide) hn31 ⟨0, by decide⟩ xs s hrank hx' hc0 hc1
  obtain ⟨ss, hrs, _, hys, _⟩ := stable_logsumexp_cta .triv 1 n hn (by decide) hn31 ⟨0, by decide⟩ xs s hrank hx' hc0 hc1
  obtain ⟨sg, hrg, _, hyg, _⟩ := guarded_logsumexp_cta .triv 1 n hn (by decide) hn31 ⟨0, by decide⟩ xs s hrank hx' hc0 hc1
  refine ⟨VeriTile.Bench.Examples.StableLogSumExpCorrect.direct_logsumexp_correct n hn,
          VeriTile.Bench.Examples.StableLogSumExpCorrect.optimized_logsumexp_correct n hn,
          sd, ss, sg, hrd, hrs, hrg, ?_, ?_, ?_⟩
  · simpa [Expr.storeCell, RoundingModel.triv] using hyd
  · simpa [Expr.storeCell, RoundingModel.triv] using hys
  · simpa [Expr.storeCell, RoundingModel.triv] using hyg

/-! ## 9. AST-driven negative controls -/

/-- Negative control 1 (`logsumexp_missing_max`): forgetting `+ m_f[0]` produces
`logSumExpSpec xs - rowMax hn xs`, which strictly disagrees with `logSumExpSpec xs` whenever
`rowMax hn xs ≠ 0`. -/
theorem logsumexp_missing_max_disagrees (m n : Nat) (hn : 0 < n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (hmax_ne : rowMax hn xs ≠ 0) (s : DistState)
    (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    ∃ sBad, execTileLangCta .triv (logSumExpMissingMaxBound m n) ⟨0, [row.val]⟩ s = .ok sBad ∧
      sBad.cell (addr `Y row.val) = .of .bf16 (some (logSumExpSpec xs - rowMax hn xs)) ∧
      sBad.cell (addr `Y row.val) ≠ .of .bf16 (some (logSumExpSpec xs)) := by
  let cta : Cta := ⟨0, [row.val]⟩
  obtain ⟨σ', hpre, _, _, hsf, _, hc1', _⟩ :=
    exec_shifted_prefix .triv m n hn hn31 row xs s hx hc0 hc1
  have hval : Real.log (∑ j : Fin n, Real.exp (xs j - rowMax hn xs)) =
      logSumExpSpec xs - rowMax hn xs := by
    have h := stable_logSumExp_identity hn xs (rowMax hn xs); linarith
  let sBad := σ'.putCell (addr `Y row.val) (.of .bf16 (some (logSumExpSpec xs - rowMax hn xs)))
  refine ⟨sBad, ?_, by simp [sBad], ?_⟩
  · rw [logSumExpMissingMaxBound, exec_mkLogSumExpProgram .triv `logsumexp_missing_max m n hm31 row _ (shiftedAllocs n) s hrank
      (logSumExpMissingMaxBound_accepted m n) rfl]
    rw [logSumExpMissingMaxBody, List.foldlM_append]
    simp only [bind, Except.bind]
    rw [hpre]
    let f : Expr.Frame := ⟨σ', shiftedNames cta m n row, shiftedFixed, some (.real .triv)⟩
    have hs_ev := eval_index1_fp32 f .triv rfl `s_f (fragAddr cta `s_f 0) 1 (.integer 0) ⟨0, by decide⟩
      (∑ j : Fin n, Real.exp (xs j - rowMax hn xs)) rfl (eval_int f 0 (by decide)) (by simpa [f, fragAddr] using hsf)
    have hc1_ev := eval_index1_fp32 f .triv rfl `Consts (addr `Consts 0) 2 (.integer 1) ⟨1, by decide⟩
      ln2 rfl (eval_int f 1 (by decide)) (by simpa [f, addr] using hc1')
    have hlog_ev := eval_fp32_log2 f .triv rfl _ _ hs_ev
    have hrhs_ev : Expr.eval f (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)])) =
        .ok (.float .fp32 (some (logSumExpSpec xs - rowMax hn xs))) := by
      have hm := eval_fp32_mul f .triv rfl _ _ _ _ hlog_ev hc1_ev
      rw [log2_mul_ln2, hval] at hm; exact hm
    have hstore : execTileLangStmt .triv (shiftedAllocs n) cta f
        (.assign (.index `Y [.atIndex (.ident `row)])
          (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)]))) =
        .ok { f with memory := sBad } := by
      simpa [Expr.storeCell, RoundingModel.triv, sBad] using
        step_store_global1_bf16 f .triv rfl `Y m (.ident `row) _ row (logSumExpSpec xs - rowMax hn xs) rfl
          (eval_ident f `row (.integer row.val) rfl) hrhs_ev
    simp only [List.foldlM_cons, List.foldlM_nil, bind, pure, Except.bind, Except.pure]
    rw [hstore]; rfl
  · intro heq
    simp only [sBad, putCell_cell_eq] at heq
    have hval_eq : logSumExpSpec xs - rowMax hn xs = logSumExpSpec xs := by
      have hread : Ops.readFloat .bf16 (.of .bf16 (some (logSumExpSpec xs - rowMax hn xs))) =
          Ops.readFloat .bf16 (.of .bf16 (some (logSumExpSpec xs))) := congrArg (Ops.readFloat .bf16) heq
      have hopt : (some (logSumExpSpec xs - rowMax hn xs) : WithBot ℝ) = some (logSumExpSpec xs) := hread
      exact Option.some.inj hopt
    exact hmax_ne (by linarith)

/-- Negative control 2 (`logsumexp_wrong_reduce`): replacing `T.reduce_sum` with `T.reduce_max`
on `e_f` computes `m + log(1) = m`, which strictly disagrees with `logSumExpSpec xs` for EVERY
row of length `2 ≤ n`. -/
theorem logsumexp_wrong_reduce_disagrees (m n : Nat) (hn2 : 2 ≤ n)
    (hm31 : m ≤ 2 ^ 31) (hn31 : n < 2 ^ 31)
    (row : Fin m) (xs : Fin n → ℝ) (s : DistState)
    (hrank : 0 < s.numRanks)
    (hx : ∀ j : Fin n, s.cell (addr `X (row.val * n + j.val)) = .of .fp32 (some (xs j)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hc1 : s.cell (addr `Consts 1) = .of .fp32 (some ln2)) :
    let hn : 0 < n := Nat.lt_of_lt_of_le (by decide) hn2
    ∃ sBad, execTileLangCta .triv (logSumExpWrongReduceBound m n) ⟨0, [row.val]⟩ s = .ok sBad ∧
      sBad.cell (addr `Y row.val) = .of .bf16 (some (rowMax hn xs)) ∧
      sBad.cell (addr `Y row.val) ≠ .of .bf16 (some (logSumExpSpec xs)) := by
  intro hn
  let cta : Cta := ⟨0, [row.val]⟩
  let mv : ℝ := rowMax hn xs
  obtain ⟨σ1, hcopy, _, hxf1, hfr1⟩ := copy_row_to_frag .triv cta rfl `X `x_f n (row.val * n) s
    (fun j => by rw [hx j]; rfl)
  have hxf1_val : ∀ j : Fin n, σ1.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) :=
    fun j => (hxf1 j).trans (hx j)
  obtain ⟨σ2, hrmax, _, hmf2, hfr2⟩ := reduceMax_frag1D_neg1 cta `x_f `m_f n hn
    (shiftedNames cta m n row) σ1 xs rfl rfl hxf1_val
  have hxf2_val : ∀ j : Fin n, σ2.cell (fragAddr cta `x_f j.val) = .of .fp32 (some (xs j)) := fun j =>
    (hfr2 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`x_f).toString ≠ (`m_f).toString))).trans (hxf1_val j)
  have hc0_2 : σ2.cell (addr `Consts 0) = .of .fp32 (some log2e) :=
    (hfr2 _ global_ne_frag).trans ((hfr1 _ (fun _ => global_ne_frag)).trans hc0)
  let f2 : Expr.Frame := ⟨σ2, shiftedNames cta m n row, shiftedFixed, some (.real .triv)⟩
  obtain ⟨f3, hpar, hnames3, hfixed3, hfl3, _, hef3, hfr3⟩ :=
    execParallel_shifted_exp .triv cta n xs mv f2 rfl rfl rfl rfl rfl hxf2_val hmf2 hc0_2 n (le_refl n)
  have hmf3 : f3.memory.cell (fragAddr cta `m_f 0) = .of .fp32 (some mv) :=
    (hfr3 _ (fun _ _ => fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`m_f).toString ≠ (`e_f).toString))).trans hmf2
  let es : Fin n → ℝ := fun j => Real.exp (xs j - mv)
  have hmax_es : rowMax hn es = 1 := by
    apply le_antisymm
    · apply Finset.sup'_le
      intro j _
      have hle : xs j - mv ≤ 0 := sub_nonpos.mpr (le_rowMax hn xs j)
      simpa [es] using Real.exp_le_one_iff.mpr hle
    · obtain ⟨j0, hj0⟩ := exists_eq_rowMax hn xs
      have h1 : es j0 = 1 := by simp [es, mv, hj0]
      rw [← h1]; exact le_rowMax hn es j0
  obtain ⟨σ4, hrmax2, _, hsf4, hfr4⟩ := reduceMax_frag1D_neg1 cta `e_f `s_f n hn
    (shiftedNames cta m n row) f3.memory es rfl rfl (fun j => hef3 j j.isLt)
  rw [hmax_es] at hsf4
  have hmf4 : σ4.cell (fragAddr cta `m_f 0) = .of .fp32 (some mv) :=
    (hfr4 _ (fragAddr_ne_of_region (DSL.atomicName_toString_ne : (`m_f).toString ≠ (`s_f).toString))).trans hmf3
  have hc1_4 : σ4.cell (addr `Consts 1) = .of .fp32 (some ln2) :=
    (hfr4 _ global_ne_frag).trans ((hfr3 _ (fun _ _ => global_ne_frag)).trans
      ((hfr2 _ global_ne_frag).trans ((hfr1 _ (fun _ => global_ne_frag)).trans hc1)))
  let sBad := σ4.putCell (addr `Y row.val) (.of .bf16 (some mv))
  refine ⟨sBad, ?_, by simp [sBad, mv], ?_⟩
  · rw [logSumExpWrongReduceBound, exec_mkLogSumExpProgram .triv `logsumexp_wrong_reduce m n hm31 row _ (shiftedAllocs n) s hrank
      (logSumExpWrongReduceBound_accepted m n) rfl]
    let f4 : Expr.Frame := ⟨s, shiftedNames cta m n row, shiftedFixed, some (.real .triv)⟩
    let fOut : Expr.Frame := ⟨σ4, shiftedNames cta m n row, shiftedFixed, some (.real .triv)⟩
    have hcopy_step : execTileLangStmt .triv (shiftedAllocs n) cta f4
        (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
        .ok { f4 with memory := σ1 } := by
      have htop : Statement.tileOp (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]), .pos (.ident `x_f)]) =
          .ok ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))])), (`dst, some (.ident `x_f))]⟩ := rfl
      have hsubX : Expr.subscripts f4 [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))] =
          .ok [.point (row.val : Int), .range (some 0) (some (n : Int))] := by
        simp only [Expr.subscripts, eval_ident f4 `row (.integer row.val) rfl,
          eval_int f4 0 (by decide), eval_int f4 n hn31, bind, pure, Except.bind, Except.pure]; rfl
      have hres_src : resolveBufferOperand f4 (.index `X [.atIndex (.ident `row), .slice (some (.integer 0)) (some (.integer n))]) =
          .ok { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 } := by
        have hlkX : f4.names.lookup `X = some (.region { base := addr `X 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .fp32 }) := rfl
        simp only [resolveBufferOperand, hlkX, hsubX, select_2d_row_slice_0n `X m n row, bind, Except.bind]
      have hres_dst : resolveBufferOperand f4 (.ident `x_f) =
          .ok { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 } := rfl
      simp only [execTileLangStmt, htop, TileOpCall.operand?, List.lookup, Option.join, Option.bind_some, id,
        show (`dst == `src) = Bool.false from rfl, beq_self_eq_true, ↓reduceIte,
        hres_src, hres_dst, bind, pure, Except.bind, Except.pure]
      change (match (Ops.copyContract .triv (.cta cta)
          { base := addr `X (row.val * n), axes := [⟨n, 1⟩], dtype := .fp32 }
          { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }).run s with
        | some σ' => Except.ok { f4 with memory := σ' }
        | none => Except.error "T.copy contract precondition failed") = _
      rw [hcopy]
    have hrmax_step : execTileLangStmt .triv (shiftedAllocs n) cta { f4 with memory := σ1 }
        (.invoke `T.reduce_max [.pos (.ident `x_f), .pos (.ident `m_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
        .ok f2 := by
      have htop : Statement.tileOp (.invoke `T.reduce_max [.pos (.ident `x_f), .pos (.ident `m_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
          .ok ⟨`T.reduce_max, [(`buffer, some (.ident `x_f)), (`out, some (.ident `m_f)),
            (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ := rfl
      simp only [execTileLangStmt, htop, bind, pure, Except.bind, Except.pure,
        show (`T.reduce_max == `T.copy) = Bool.false from rfl, Bool.false_eq_true, ↓reduceIte]
      change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (shiftedNames cta m n row) _ σ1 with
        | some σ' => Except.ok { f4 with memory := σ' }
        | none => _) = _
      rw [hrmax]
    have hpar_step := (exec_loop_parallel_stmt .triv (shiftedAllocs n) cta n hn31 f2 _).trans hpar
    have hf3_eq : f3 = ⟨f3.memory, shiftedNames cta m n row, shiftedFixed, some (.real .triv)⟩ := by
      cases f3; simp only [Expr.Frame.mk.injEq, true_and]; exact ⟨hnames3, hfixed3, hfl3⟩
    have hrmax2_step : execTileLangStmt .triv (shiftedAllocs n) cta f3
        (.invoke `T.reduce_max [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
        .ok fOut := by
      rw [hf3_eq]
      have htop : Statement.tileOp (.invoke `T.reduce_max [.pos (.ident `e_f), .pos (.ident `s_f), .keyword `dim (.neg (.integer 1)), .keyword `clear (.boolean Bool.true)]) =
          .ok ⟨`T.reduce_max, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
            (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ := rfl
      simp only [execTileLangStmt, htop, bind, pure, Except.bind, Except.pure,
        show (`T.reduce_max == `T.copy) = Bool.false from rfl, Bool.false_eq_true, ↓reduceIte]
      change (match TileOpCall.run Ops.reduceLibrary (.cta cta) (shiftedNames cta m n row)
          ⟨`T.reduce_max, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
            (`dim, some (.neg (.integer 1))), (`clear, some (.boolean Bool.true))]⟩ f3.memory with
        | some σ' => Except.ok ({ memory := σ', names := shiftedNames cta m n row, fixed := shiftedFixed, floats := some (.real .triv) } : Expr.Frame)
        | none => _) = _
      rw [hrmax2]
    have hm_ev := eval_index1_fp32 fOut .triv rfl `m_f (fragAddr cta `m_f 0) 1 (.integer 0) ⟨0, by decide⟩
      mv rfl (eval_int fOut 0 (by decide)) (by simpa [fOut, fragAddr] using hmf4)
    have hs_ev := eval_index1_fp32 fOut .triv rfl `s_f (fragAddr cta `s_f 0) 1 (.integer 0) ⟨0, by decide⟩
      1 rfl (eval_int fOut 0 (by decide)) (by simpa [fOut, fragAddr] using hsf4)
    have hc1_ev := eval_index1_fp32 fOut .triv rfl `Consts (addr `Consts 0) 2 (.integer 1) ⟨1, by decide⟩
      ln2 rfl (eval_int fOut 1 (by decide)) (by simpa [fOut, addr] using hc1_4)
    have hmul_ev : Expr.eval fOut (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)])) =
        .ok (.float .fp32 (some 0)) := by
      simpa [log2_mul_ln2, Real.log_one] using eval_fp32_mul fOut .triv rfl _ _ _ _ (eval_fp32_log2 fOut .triv rfl _ _ hs_ev) hc1_ev
    have hadd_ev : Expr.eval fOut (.binary .add (.index `m_f [.atIndex (.integer 0)])
        (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)]))) =
        .ok (.float .fp32 (some mv)) := by
      simpa [add_zero] using eval_fp32_add fOut .triv rfl _ _ _ _ hm_ev hmul_ev
    have hstore : execTileLangStmt .triv (shiftedAllocs n) cta fOut
        (.assign (.index `Y [.atIndex (.ident `row)])
          (.binary .add (.index `m_f [.atIndex (.integer 0)])
            (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) (.index `Consts [.atIndex (.integer 1)])))) =
        .ok { fOut with memory := sBad } := by
      simpa [Expr.storeCell, RoundingModel.triv, sBad] using
        step_store_global1_bf16 fOut .triv rfl `Y m (.ident `row) _ row mv rfl
          (eval_ident fOut `row (.integer row.val) rfl) hadd_ev
    have ha1 : execTileLangStmt .triv (shiftedAllocs n) cta ⟨s, initRowNames m n row, [`X, `Consts, `Y, `row], some (.real .triv)⟩
        (.assign (.variable `x_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
        .ok ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
          `x_f :: [`X, `Consts, `Y, `row], some (.real .triv)⟩ := rfl
    have ha2 : execTileLangStmt .triv (shiftedAllocs n) cta
        ⟨s, (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
          `x_f :: [`X, `Consts, `Y, `row], some (.real .triv)⟩
        (.assign (.variable `e_f) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)])) =
        .ok ⟨s, (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
          `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real .triv)⟩ := rfl
    have ha3 : execTileLangStmt .triv (shiftedAllocs n) cta
        ⟨s, (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
          `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real .triv)⟩
        (.assign (.variable `m_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
        .ok ⟨s, (`m_f, .region { base := fragAddr cta `m_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
          `m_f :: `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real .triv)⟩ := rfl
    have ha4 : execTileLangStmt .triv (shiftedAllocs n) cta
        ⟨s, (`m_f, .region { base := fragAddr cta `m_f 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
          (`e_f, .region { base := fragAddr cta `e_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) ::
          (`x_f, .region { base := fragAddr cta `x_f 0, axes := [⟨n, 1⟩], dtype := .fp32 }) :: initRowNames m n row,
          `m_f :: `e_f :: `x_f :: [`X, `Consts, `Y, `row], some (.real .triv)⟩
        (.assign (.variable `s_f) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
        .ok f4 := rfl
    dsimp only [cta] at ha1 ha2 ha3 ha4 hcopy_step hrmax_step hpar_step hrmax2_step hstore
    simp only [logSumExpWrongReduceBody, stableLogSumExpPrefix, List.cons_append, List.nil_append,
      List.foldlM_cons, List.foldlM_nil, bind, pure, Except.bind, Except.pure,
      ha1, ha2, ha3, ha4, hcopy_step, hrmax_step, hpar_step, hrmax2_step, hstore]; rfl
  · intro heq
    simp only [sBad, putCell_cell_eq] at heq
    have hval_eq : mv = logSumExpSpec xs := by
      have hread : Ops.readFloat .bf16 (.of .bf16 (some mv)) =
          Ops.readFloat .bf16 (.of .bf16 (some (logSumExpSpec xs))) := congrArg (Ops.readFloat .bf16) heq
      have hopt : (some mv : WithBot ℝ) = some (logSumExpSpec xs) := hread
      exact Option.some.inj hopt
    obtain ⟨j0, hj0⟩ := exists_eq_rowMax hn xs
    have hexists_other : ∃ j1 : Fin n, j1 ≠ j0 := by
      by_cases h0 : j0.val = 0
      · exact ⟨⟨1, Nat.lt_of_lt_of_le (by decide) hn2⟩, fun h => by
          have hv : (1 : Nat) = j0.val := congrArg Fin.val h
          omega⟩
      · exact ⟨⟨0, hn⟩, fun h => h0 (congrArg Fin.val h).symm⟩
    obtain ⟨j1, hj1⟩ := hexists_other
    have hsum_gt : 1 < ∑ j : Fin n, Real.exp (xs j - mv) := by
      have hsub : ({j0, j1} : Finset (Fin n)) ⊆ Finset.univ := Finset.subset_univ _
      have hle := Finset.sum_le_sum_of_subset_of_nonneg hsub
        (fun j _ _ => (Real.exp_pos (xs j - mv)).le)
      rw [Finset.sum_pair hj1.symm] at hle
      have he0 : Real.exp (xs j0 - mv) = 1 := by simp [mv, hj0]
      have he1 : 0 < Real.exp (xs j1 - mv) := Real.exp_pos _
      linarith
    have hlog_pos : 0 < Real.log (∑ j : Fin n, Real.exp (xs j - mv)) := Real.log_pos hsum_gt
    have hid := stable_logSumExp_identity hn xs mv
    linarith

/-- Negative control 3 (`TL_ENABLE_FAST_MATH: True`): rejected by `fastMath = some Bool.false`. -/
theorem stable_logsumexp_fast_math_rejected :
    stableLogSumExpFastMathKernel.fastMath ≠ some Bool.false := by
  decide

/-! ## 10. Axiom and trust audits -/

#axiomsClean logSumExpSpec_shift
#axiomsClean stable_logSumExp_identity
#axiomsClean direct_logsumexp_cta
#axiomsClean stable_logsumexp_cta
#axiomsClean guarded_logsumexp_cta
#axiomsClean direct_logsumexp_grid
#axiomsClean stable_logsumexp_grid
#axiomsClean guarded_logsumexp_grid
#axiomsClean logsumexp_variants_agree_grid
#axiomsClean stable_logsumexp_parallel_perm
#axiomsClean logsumexp_agrees_with_triton_spec
#axiomsClean logsumexp_missing_max_disagrees
#axiomsClean logsumexp_wrong_reduce_disagrees
#axiomsClean stable_logsumexp_fast_math_rejected

#guard_msgs (drop info) in
#print_trust_assumptions direct_logsumexp_grid
#guard_msgs (drop info) in
#print_trust_assumptions stable_logsumexp_grid
#guard_msgs (drop info) in
#print_trust_assumptions guarded_logsumexp_grid
#guard_msgs (drop info) in
#print_trust_assumptions logsumexp_variants_agree_grid
#guard_msgs (drop info) in
#print_trust_assumptions stable_logsumexp_parallel_perm
#guard_msgs (drop info) in
#print_trust_assumptions logsumexp_agrees_with_triton_spec
#guard_msgs (drop info) in
#print_trust_assumptions logsumexp_missing_max_disagrees
#guard_msgs (drop info) in
#print_trust_assumptions logsumexp_wrong_reduce_disagrees

end
end VeriTile.Bench.TileLang.Examples.LogSumExp
