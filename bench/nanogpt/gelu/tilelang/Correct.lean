import bench.nanogpt.gelu.Spec
import bench.nanogpt.gelu.tilelang.Kernels
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Real-semantics correctness for exact-erf GELU forward and backward in
TileLang (#211) against the shared specification `bench/nanogpt/gelu/Spec.lean`.

Covers:
1. Per-CTA execution (`forward_eval`, `backward_eval`, `backward_eval_deriv`)
   through `Program.evalFloatThread` for any vector length `n ≤ 2^31`, any
   CTA index `i : Fin n`, and any `RoundingModel R` with `TL_ENABLE_FAST_MATH = False`.
2. Whole-vector, schedule-independent multi-CTA execution (`forward_grid_schedule`,
   `backward_grid_schedule`, and canonical `forward_grid`, `backward_grid`)
   proving exact output cells across `0..n-1` and complete frame preservation
   for every cell outside `Out[0..n-1]` / `DX[0..n-1]`.
3. Pre-store negative controls (`backward_drop_density_wrong`,
   `backward_pos_exponent_wrong`, `forward_preStore_ne_tanhApprox`) holding
   for every `RoundingModel R`.

Model boundary: real-number arithmetic with abstract store rounding
(`Expr.storeCell R`); `Consts[0..1]` supplies exact `[1 / Real.log 2, Real.pi]`.
No claim is made about IEEE-754 rounding of host constants or GPU execution. -/
namespace VeriTile.Bench.NanoGPT.GELU.TileLang
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.GELU
noncomputable section
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

/-- Base-2 logarithm of Euler's constant `e`: `log₂(e) = 1 / ln(2)`. -/
def log2e : ℝ := 1 / Real.log 2

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def addr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

private def vecView (n : Lean.Name) (len : Nat) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨len, 1⟩], dtype := .fp32 }

private def fwdFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`X, vecView `X n), (`Out, vecView `Out n)]
    fixed := [`X, `Out, `i]
    floats := some (.real R) }

private def bwdFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`X, vecView `X n), (`DY, vecView `DY n),
      (`Consts, vecView `Consts 2), (`DX, vecView `DX n)]
    fixed := [`X, `DY, `Consts, `DX, `i]
    floats := some (.real R) }

private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num
private theorem ofSci_2_0 : (OfScientific.ofScientific 20 Bool.true 1 : ℝ) = 2 := by norm_num
private theorem ofSci_0_5 : (OfScientific.ofScientific 5 Bool.true 1 : ℝ) = 1 / 2 := by norm_num

private theorem rpow_two_half : (2 : ℝ) ^ ((1 : ℝ) / 2) = Real.sqrt 2 := by
  rw [← Real.sqrt_eq_rpow]

private theorem rpow_two_pi_half :
    (2 * Real.pi : ℝ) ^ ((1 : ℝ) / 2) = Real.sqrt 2 * Real.sqrt Real.pi := by
  rw [← Real.sqrt_eq_rpow, Real.sqrt_mul (by norm_num)]

private theorem exp2_mul_log2e (u : ℝ) : Real.exp (u * log2e * Real.log 2) = Real.exp u := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  unfold log2e
  congr 1
  field_simp [hlog]

private theorem addr_ne_of_region (r1 r2 : Lean.Name) {o1 o2 : Nat}
    (h : r1.toString ≠ r2.toString) : addr r1 o1 ≠ addr r2 o2 := by
  intro heq
  exact h (congrArg (fun a => a.region.name) heq)

/-! ### Unfolding `Program.evalFloatThread` for arbitrary `n ≤ 2^31` and `i < n` -/

private theorem forwardBound_kernelContext (n : Nat) :
    (forwardBound n).kernelContext =
      .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl

private theorem backwardBound_kernelContext (n : Nat) :
    (backwardBound n).kernelContext =
      .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem forwardBound_allocations (n : Nat) :
    (forwardBound n).allocations = .ok [] := by
  unfold Program.allocations Alloc.mentionsAllocation
  simp only [forwardBound, Alloc.parts, Params.preludeOf, Params.statementsNames,
    Params.statementNames, List.any, List.cons_append, List.flatMap, List.map,
    Alloc.isAllocation, Bool.false_or]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem backwardBound_allocations (n : Nat) :
    (backwardBound n).allocations = .ok [] := by
  unfold Program.allocations Alloc.mentionsAllocation
  simp only [backwardBound, Alloc.parts, Params.preludeOf, Params.statementsNames,
    Params.statementNames, List.any, List.cons_append, List.flatMap, List.map,
    Alloc.isAllocation, Bool.false_or]
  with_unfolding_all rfl

private theorem forIn_singleton_except {α β : Type} (a : α) (init : β)
    (f : α → β → Except String (ForInStep β)) :
    (forIn [a] init f : Except String β) = (do
      match ← f a init with
      | .done b => pure b
      | .yield b => pure b) := by
  change List.forIn' [a] init (fun x _ b => f x b) = _
  unfold List.forIn' List.forIn'.loop
  cases h : f a init with
  | error e => simp [Bind.bind, Except.bind]
  | ok step => cases step <;> simp [List.forIn'.loop, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runForwardBody (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (_fast : (forwardBound n).fastMath = some Bool.false)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) :
    (forwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do
        let f ← forwardBody.foldlM Expr.step (fwdFrame R n i.val s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [forwardBound_accepted n, forwardBound_kernelContext n, forwardBound_allocations n]
  have hi : i.val < n := i.isLt
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < n) = Bool.true := decide_eq_true hi
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `X (.list [.integer n]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`X, .list [.integer n], .ident `T.float32)],
            created := [(`Out, .list [.integer n], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`X, `Out, `i] : List Lean.Name).Nodup := by decide
  simp only [forwardBound, forwardKernel, Params.preludeOf, hpre,
    Expr.denseAxes, Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.lookup, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runBackwardBody (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (_fast : (backwardBound n).fastMath = some Bool.false)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) :
    (backwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do
        let f ← backwardBody.foldlM Expr.step (bwdFrame R n i.val s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [backwardBound_accepted n, backwardBound_kernelContext n, backwardBound_allocations n]
  have hi : i.val < n := i.isLt
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < n) = Bool.true := decide_eq_true hi
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `X (.list [.integer n]) (.ident `T.float32),
      .annotate `DY (.list [.integer n]) (.ident `T.float32),
      .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
      .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`X, .list [.integer n], .ident `T.float32),
              (`DY, .list [.integer n], .ident `T.float32),
              (`Consts, .list [.integer 2], .ident `T.float32)],
            created := [(`DX, .list [.integer n], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`X, `DY, `Consts, `DX, `i] : List Lean.Name).Nodup := by decide
  simp only [backwardBound, backwardKernel, Params.preludeOf, hpre,
    Expr.denseAxes, Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.lookup, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`DY == `X) = Bool.false from rfl,
    show (`Consts == `X) = Bool.false from rfl,
    show (`Consts == `DY) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-! ### Helper lemmas for 1D region reads/writes and expression evaluation -/

private theorem region_select_1d (base : Addr) (len idx : Nat) (dtype : TileDType)
    (hidx : idx < len) :
    Expr.Region.select { base := base, axes := [⟨len, 1⟩], dtype := dtype }
      [.point (idx : Int)] =
      .ok { base := { base with offset := base.offset + idx }, axes := [], dtype := dtype } := by
  unfold Expr.Region.select
  have h0 : (0 : Int) ≤ (idx : Int) := Int.natCast_nonneg idx
  have hlt : (idx : Int) < (len : Int) := Int.ofNat_lt.mpr hidx
  simp [h0, hlt, Int.toNat_natCast]
  rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_vec_at_i (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (len : Nat) (i : Fin len) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer i.val))
    (hreg : f.names.lookup name = some (vecView name len))
    (hcell : f.memory.cell (addr name i.val) = .of .fp32 (some v)) :
    Expr.eval f (.index name [.atIndex (.ident `i)]) = .ok (.float .fp32 (some v)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hi, hreg, vecView,
    region_select_1d (addr name 0) len i.val .fp32 i.isLt,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr name 0 with offset := (addr name 0).offset + i.val } : Addr) =
      addr name i.val := by
    simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_consts_at (f : Expr.Frame) (R : RoundingModel)
    (k : Nat) (hk : k < 2) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `Consts = some (vecView `Consts 2))
    (hcell : f.memory.cell (addr `Consts k) = .of .fp32 (some v)) :
    Expr.eval f (.index `Consts [.atIndex (.integer k)]) = .ok (.float .fp32 (some v)) := by
  have hk31 : k < 2 ^ 31 := lt_trans hk (by decide)
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hk31, ↓reduceIte, hreg,
    vecView, region_select_1d (addr `Consts 0) 2 k .fp32 hk,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr `Consts 0 with offset := (addr `Consts 0).offset + k } : Addr) =
      addr `Consts k := by
    simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_decimal_1_0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_1_0]
  with_unfolding_all rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_decimal_2_0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "2.0") = .ok (.float .real (some 2)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_2_0]
  with_unfolding_all rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_decimal_0_5 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.5") = .ok (.float .real (some (1 / 2))) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_0_5]
  with_unfolding_all rfl

private theorem eval_sqrt2Expr (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f sqrt2Expr = .ok (.float .real (some (Real.sqrt 2))) := by
  unfold sqrt2Expr
  rw [Expr.eval]
  · rw [eval_decimal_2_0 f R hfl, eval_decimal_0_5 f R hfl]
    simp only [hfl, Bind.bind, Except.bind]
    rw [← rpow_two_half]
    with_unfolding_all rfl
  all_goals intro h; cases h

open private Expr.unary Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_cdfExpr (f : Expr.Frame) (R : RoundingModel) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hx : f.names.lookup `x = some (.float .fp32 (some v))) :
    Expr.eval f cdfExpr = .ok (.float .fp32 (some (normalCdf v))) := by
  have hdiv : Expr.eval f (.binary .div (.ident `x) sqrt2Expr) =
      .ok (.float .fp32 (some (v / Real.sqrt 2))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hx, eval_sqrt2Expr f R hfl]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have herf : Expr.eval f (.call `T.erf [.pos (.binary .div (.ident `x) sqrt2Expr)]) =
      .ok (.float .fp32 (some (VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
    rw [Expr.eval, hdiv]
    simp only [Expr.unary, Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
    with_unfolding_all rfl
  have hadd : Expr.eval f (.binary .add (.decimal "1.0")
      (.call `T.erf [.pos (.binary .div (.ident `x) sqrt2Expr)])) =
      .ok (.float .fp32 (some (1 + VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
    rw [Expr.eval]
    · rw [eval_decimal_1_0 f R hfl, herf]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  unfold cdfExpr
  rw [Expr.eval]
  · rw [hadd, eval_decimal_2_0 f R hfl]
    simp only [hfl, Bind.bind, Except.bind]
    unfold normalCdf
    with_unfolding_all rfl
  all_goals intro h; cases h

open private Expr.unary Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_densityExpr (f : Expr.Frame) (R : RoundingModel) (v : ℝ)
    (negateExp : Bool)
    (hfl : f.floats = some (.real R))
    (hx : f.names.lookup `x = some (.float .fp32 (some v)))
    (hreg : f.names.lookup `Consts = some (vecView `Consts 2))
    (hlog2e : f.memory.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hpi : f.memory.cell (addr `Consts 1) = .of .fp32 (some Real.pi)) :
    Expr.eval f (densityExpr negateExp) =
      .ok (.float .fp32 (some (if negateExp then normalDensity v
        else Real.exp (v * v / 2) / (Real.sqrt 2 * Real.sqrt Real.pi)))) := by
  have hsq : Expr.eval f (.binary .mul (.ident `x) (.ident `x)) =
      .ok (.float .fp32 (some (v * v))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hx]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hnum : Expr.eval f (if negateExp then .neg (.binary .mul (.ident `x) (.ident `x))
      else .binary .mul (.ident `x) (.ident `x)) =
      .ok (.float .fp32 (some (if negateExp then -(v * v) else v * v))) := by
    cases negateExp
    · simpa using hsq
    · rw [if_pos rfl, Expr.eval]
      · rw [hsq]
        simp only [Bind.bind, Except.bind]
        with_unfolding_all rfl
      · intro d h; cases h
  have hhalf : Expr.eval f (.binary .div
      (if negateExp then .neg (.binary .mul (.ident `x) (.ident `x))
       else .binary .mul (.ident `x) (.ident `x))
      (.decimal "2.0")) =
      .ok (.float .fp32 (some ((if negateExp then -(v * v) else v * v) / 2))) := by
    rw [Expr.eval]
    · rw [hnum, eval_decimal_2_0 f R hfl]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hc0 : Expr.eval f (.index `Consts [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some log2e)) :=
    eval_consts_at f R 0 (by decide) log2e hfl hreg hlog2e
  have harg : Expr.eval f (.binary .mul
      (.binary .div
        (if negateExp then .neg (.binary .mul (.ident `x) (.ident `x))
         else .binary .mul (.ident `x) (.ident `x))
        (.decimal "2.0"))
      (.index `Consts [.atIndex (.integer 0)])) =
      .ok (.float .fp32 (some (((if negateExp then -(v * v) else v * v) / 2) * log2e))) := by
    rw [Expr.eval]
    · rw [hhalf, hc0]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hexp : Expr.eval f (.call `T.exp2 [.pos (.binary .mul
      (.binary .div
        (if negateExp then .neg (.binary .mul (.ident `x) (.ident `x))
         else .binary .mul (.ident `x) (.ident `x))
        (.decimal "2.0"))
      (.index `Consts [.atIndex (.integer 0)]))]) =
      .ok (.float .fp32 (some (Real.exp ((if negateExp then -(v * v) else v * v) / 2)))) := by
    rw [Expr.eval, harg]
    simp only [Expr.unary, Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [← exp2_mul_log2e]
    with_unfolding_all rfl
  have hc1 : Expr.eval f (.index `Consts [.atIndex (.integer 1)]) =
      .ok (.float .fp32 (some Real.pi)) :=
    eval_consts_at f R 1 (by decide) Real.pi hfl hreg hpi
  have h2pi : Expr.eval f (.binary .mul (.decimal "2.0")
      (.index `Consts [.atIndex (.integer 1)])) =
      .ok (.float .fp32 (some (2 * Real.pi))) := by
    rw [Expr.eval]
    · rw [eval_decimal_2_0 f R hfl, hc1]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hden : Expr.eval f (.binary .pow
      (.binary .mul (.decimal "2.0") (.index `Consts [.atIndex (.integer 1)]))
      (.decimal "0.5")) =
      .ok (.float .fp32 (some (Real.sqrt 2 * Real.sqrt Real.pi))) := by
    rw [Expr.eval]
    · rw [h2pi, eval_decimal_0_5 f R hfl]
      simp only [hfl, Bind.bind, Except.bind]
      rw [← rpow_two_pi_half]
      with_unfolding_all rfl
    all_goals intro h; cases h
  unfold densityExpr
  dsimp only
  rw [Expr.eval]
  · rw [hexp, hden]
    simp only [hfl, Bind.bind, Except.bind]
    cases negateExp <;> unfold normalDensity <;> with_unfolding_all rfl
  all_goals intro h; cases h

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem assign_vec_at_i (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (len : Nat) (i : Fin len) (val : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer i.val))
    (hreg : f.names.lookup name = some (vecView name len)) :
    Expr.assign f (.index name [.atIndex (.ident `i)]) (.float .fp32 (some val)) =
      .ok { f with memory := (f.memory.putCell (addr name i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some val))) } := by
  unfold Expr.assign
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, Expr.floats,
    hi, hreg, hfl, vecView,
    region_select_1d (addr name 0) len i.val .fp32 i.isLt,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  simp only [List.isEmpty_nil, ↓reduceIte, addr, Nat.zero_add]
  with_unfolding_all rfl

/-! ### Per-CTA correctness: forward and backward -/

/-- **Headline (TileLang, Forward, per-CTA).** For any vector length `n ≤ 2^31`,
any CTA `i : Fin n`, any rounding model `R`, and any state `s` with rank 0 present
and `X[i] = v`, executing `(forwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s`
stores `forward v` to `Out[i]` (through `Expr.storeCell R`) and leaves every other
memory cell unchanged. -/
theorem forward_eval (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (forwardBound n).fastMath = some Bool.false)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) (v : ℝ)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some v)) :
    (forwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward v)))) := by
  rw [runForwardBody R n hn fast s hr i]
  unfold forwardBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  let f0 := fwdFrame R n i.val s
  let f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some v)) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`cdf, .float .fp32 (some (normalCdf v))) :: f1.names }
  have hstep1 : Expr.step (fwdFrame R n i.val s)
      (.assign (.variable `x) (.index `X [.atIndex (.ident `i)])) = .ok f1 := by
    rw [Expr.step, eval_vec_at_i f0 R `X n i v rfl rfl rfl hx]
    rfl
  have hstep2 : Expr.step f1 (.assign (.variable `cdf) cdfExpr) = .ok f2 := by
    rw [Expr.step, eval_cdfExpr f1 R v rfl rfl]
    rfl
  have hmul : Expr.eval f2 forwardOutExpr = .ok (.float .fp32 (some (forward v))) := by
    unfold forwardOutExpr
    rw [Expr.eval]
    · rw [Expr.eval, Expr.eval]
      simp only [f2, f1, f0, fwdFrame, Bind.bind, Except.bind, Pure.pure, Except.pure,
        forward_eq]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hstep3 : Expr.step f2 (.assign (.index `Out [.atIndex (.ident `i)]) forwardOutExpr) =
      .ok { f2 with memory := (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward v)))) } := by
    rw [Expr.step, hmul]
    exact assign_vec_at_i f2 R `Out n i (forward v) rfl rfl rfl
  rw [hstep1]
  simp only [Bind.bind, Except.bind]
  rw [hstep2]
  dsimp only
  rw [hstep3]
  rfl

/-- **Headline (TileLang, Backward, per-CTA).** For any vector length `n ≤ 2^31`,
any CTA `i : Fin n`, any rounding model `R`, and any state `s` with rank 0 present,
`X[i] = v`, `DY[i] = g`, and `Consts[0..1] = [1 / Real.log 2, Real.pi]`, executing
`(backwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s` stores `backward v g` to
`DX[i]` (through `Expr.storeCell R`) and leaves every other memory cell unchanged. -/
theorem backward_eval (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (backwardBound n).fastMath = some Bool.false)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) (v g : ℝ)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some v))
    (hdy : s.cell (addr `DY i.val) = .of .fp32 (some g))
    (hlog2e : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hpi : s.cell (addr `Consts 1) = .of .fp32 (some Real.pi)) :
    (backwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `DX i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward v g)))) := by
  rw [runBackwardBody R n hn fast s hr i]
  unfold backwardBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  let f0 := bwdFrame R n i.val s
  let f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some v)) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`dy, .float .fp32 (some g)) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`cdf, .float .fp32 (some (normalCdf v))) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`density, .float .fp32 (some (normalDensity v))) :: f3.names }
  have hstep1 : Expr.step (bwdFrame R n i.val s)
      (.assign (.variable `x) (.index `X [.atIndex (.ident `i)])) = .ok f1 := by
    rw [Expr.step, eval_vec_at_i f0 R `X n i v rfl rfl rfl hx]
    rfl
  have hstep2 : Expr.step f1 (.assign (.variable `dy) (.index `DY [.atIndex (.ident `i)])) = .ok f2 := by
    rw [Expr.step, eval_vec_at_i f1 R `DY n i g rfl rfl rfl hdy]
    rfl
  have hstep3 : Expr.step f2 (.assign (.variable `cdf) cdfExpr) = .ok f3 := by
    rw [Expr.step, eval_cdfExpr f2 R v rfl rfl]
    rfl
  have hstep4 : Expr.step f3 (.assign (.variable `density) (densityExpr Bool.true)) = .ok f4 := by
    rw [Expr.step, eval_densityExpr f3 R v Bool.true rfl rfl rfl hlog2e hpi]
    rfl
  have hxd : Expr.eval f4 (.binary .mul (.ident `x) (.ident `density)) =
      .ok (.float .fp32 (some (v * normalDensity v))) := by
    rw [Expr.eval]
    · rw [Expr.eval, Expr.eval]
      simp only [f4, f3, f2, f1, f0, bwdFrame, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hsum : Expr.eval f4 (.binary .add (.ident `cdf) (.binary .mul (.ident `x) (.ident `density))) =
      .ok (.float .fp32 (some (normalCdf v + v * normalDensity v))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hxd]
      simp only [f4, f3, f2, f1, f0, bwdFrame, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hout : Expr.eval f4 (backwardOutExpr Bool.true) = .ok (.float .fp32 (some (backward v g))) := by
    unfold backwardOutExpr
    rw [if_pos rfl, Expr.eval]
    · rw [Expr.eval, hsum]
      simp only [f4, f3, f2, f1, f0, bwdFrame, Bind.bind, Except.bind, Pure.pure,
        Except.pure, backward]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hstep5 : Expr.step f4 (.assign (.index `DX [.atIndex (.ident `i)]) (backwardOutExpr Bool.true)) =
      .ok { f4 with memory := (s.putCell (addr `DX i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward v g)))) } := by
    rw [Expr.step, hout]
    exact assign_vec_at_i f4 R `DX n i (backward v g) rfl rfl rfl
  rw [hstep1]
  simp only [Bind.bind, Except.bind]
  rw [hstep2]
  dsimp only
  rw [hstep3]
  dsimp only
  rw [hstep4]
  dsimp only
  rw [hstep5]
  rfl

/-- Corollary tying `backward_eval` directly to `dy * deriv forward x`. -/
theorem backward_eval_deriv (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (backwardBound n).fastMath = some Bool.false)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) (v g : ℝ)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some v))
    (hdy : s.cell (addr `DY i.val) = .of .fp32 (some g))
    (hlog2e : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hpi : s.cell (addr `Consts 1) = .of .fp32 (some Real.pi)) :
    (backwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `DX i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (g * deriv forward v)))) := by
  rw [← backward_eq_deriv v g]
  exact backward_eval R n hn fast s hr i v g hx hdy hlog2e hpi

/-! ### Whole-vector, schedule-independent multi-CTA execution -/

/-- Execute `forwardBound n` across an arbitrary list of CTA indices `sched`. -/
def runForwardSchedule (R : RoundingModel) (n : Nat) (sched : List (Fin n))
    (s : DistState) : Except String DistState :=
  sched.foldlM (fun st j => (forwardBound n).evalFloatThread R ⟨0, [j.val]⟩ 0 st) s

/-- Execute `backwardBound n` across an arbitrary list of CTA indices `sched`. -/
def runBackwardSchedule (R : RoundingModel) (n : Nat) (sched : List (Fin n))
    (s : DistState) : Except String DistState :=
  sched.foldlM (fun st j => (backwardBound n).evalFloatThread R ⟨0, [j.val]⟩ 0 st) s

private theorem runForwardSchedule_aux (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (forwardBound n).fastMath = some Bool.false)
    (hXOut : (`X).toString ≠ (`Out).toString)
    (xs : Fin n → ℝ) :
    ∀ (sched : List (Fin n)) (s : DistState),
      0 < s.numRanks →
      (∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j))) →
      ∃ sFinal, runForwardSchedule R n sched s = .ok sFinal ∧
        sFinal.numRanks = s.numRanks ∧
        (∀ j : Fin n, j ∈ sched →
          sFinal.cell (addr `Out j.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward (xs j)))) ∧
        (∀ a, (∀ j : Fin n, j ∈ sched → a ≠ addr `Out j.val) → sFinal.cell a = s.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro s _ _
    exact ⟨s, rfl, rfl, fun _ h => absurd h (List.not_mem_nil), fun _ _ => rfl⟩
  | cons k ks ih =>
    intro s hr hx
    have hstep := forward_eval R n hn fast s hr k (xs k) (hx k)
    let s1 := s.putCell (addr `Out k.val)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward (xs k))))
    have hr1 : 0 < s1.numRanks := hr
    have hx1 : ∀ j : Fin n, s1.cell (addr `X j.val) = .of .fp32 (some (xs j)) := by
      intro j
      have hne : addr `X j.val ≠ addr `Out k.val := addr_ne_of_region `X `Out hXOut
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hx j
    obtain ⟨sFinal, hks, hrank, hout, hframe⟩ := ih s1 hr1 hx1
    refine ⟨sFinal, ?_, hrank, ?_, ?_⟩
    · unfold runForwardSchedule at hks ⊢
      simp only [List.foldlM_cons, hstep, Bind.bind, Except.bind]
      exact hks
    · intro j hj
      rcases List.mem_cons.mp hj with rfl | hjk
      · by_cases hmem : j ∈ ks
        · exact hout j hmem
        · rw [hframe (addr `Out j.val) (fun m hm heq =>
            hmem (Fin.ext (congrArg Addr.offset heq) ▸ hm))]
          simp [s1, DistState.putCell]
      · exact hout j hjk
    · intro a ha
      rw [hframe a (fun m hm => ha m (List.mem_cons_of_mem k hm))]
      have hne : a ≠ addr `Out k.val := ha k (List.mem_cons_self)
      simp [s1, DistState.putCell, hne]

/-- **Headline (TileLang, Forward, whole-grid / arbitrary CTA schedule).**
For any `n ≤ 2^31`, any CTA schedule `sched : List (Fin n)` covering every index
`j : Fin n`, any rounding model `R`, and any state `s` with `X[0..n-1] = xs`,
`runForwardSchedule` succeeds and yields `Out[j] = storeCell(forward (xs j))` for
every `j : Fin n`, preserving every cell outside `Out[0..n-1]`.
The no-aliasing premise `hXOut : (`X).toString ≠ (`Out).toString` is checked
executably by `#guard` (Lean 4's `Name.toString` calls `partial` escaping helpers). -/
theorem forward_grid_schedule (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (forwardBound n).fastMath = some Bool.false)
    (hXOut : (`X).toString ≠ (`Out).toString)
    (sched : List (Fin n)) (hcover : ∀ j : Fin n, j ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks) (xs : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j))) :
    ∃ sFinal, runForwardSchedule R n sched s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `Out j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward (xs j)))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `Out j.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runForwardSchedule_aux R n hn fast hXOut xs sched s hr hx
  exact ⟨sFinal, hrun, fun j => hout j (hcover j), fun a ha => hframe a (fun j _ => ha j)⟩

/-- Canonical 1D whole-grid forward execution over `0..n-1`. -/
theorem forward_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (forwardBound n).fastMath = some Bool.false)
    (hXOut : (`X).toString ≠ (`Out).toString)
    (s : DistState) (hr : 0 < s.numRanks) (xs : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j))) :
    ∃ sFinal, runForwardSchedule R n (List.finRange n) s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `Out j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward (xs j)))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `Out j.val) → sFinal.cell a = s.cell a) :=
  forward_grid_schedule R n hn fast hXOut (List.finRange n) List.mem_finRange s hr xs hx

private theorem runBackwardSchedule_aux (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (backwardBound n).fastMath = some Bool.false)
    (hXDX : (`X).toString ≠ (`DX).toString)
    (hDYDX : (`DY).toString ≠ (`DX).toString)
    (hCDX : (`Consts).toString ≠ (`DX).toString)
    (xs dys : Fin n → ℝ) :
    ∀ (sched : List (Fin n)) (s : DistState),
      0 < s.numRanks →
      (∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j))) →
      (∀ j : Fin n, s.cell (addr `DY j.val) = .of .fp32 (some (dys j))) →
      s.cell (addr `Consts 0) = .of .fp32 (some log2e) →
      s.cell (addr `Consts 1) = .of .fp32 (some Real.pi) →
      ∃ sFinal, runBackwardSchedule R n sched s = .ok sFinal ∧
        sFinal.numRanks = s.numRanks ∧
        (∀ j : Fin n, j ∈ sched →
          sFinal.cell (addr `DX j.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward (xs j) (dys j)))) ∧
        (∀ a, (∀ j : Fin n, j ∈ sched → a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro s _ _ _ _ _
    exact ⟨s, rfl, rfl, fun _ h => absurd h (List.not_mem_nil), fun _ _ => rfl⟩
  | cons k ks ih =>
    intro s hr hx hdy hlog2e hpi
    have hstep := backward_eval R n hn fast s hr k (xs k) (dys k) (hx k) (hdy k) hlog2e hpi
    let s1 := s.putCell (addr `DX k.val)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward (xs k) (dys k))))
    have hr1 : 0 < s1.numRanks := hr
    have hx1 : ∀ j : Fin n, s1.cell (addr `X j.val) = .of .fp32 (some (xs j)) := by
      intro j
      have hne : addr `X j.val ≠ addr `DX k.val := addr_ne_of_region `X `DX hXDX
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hx j
    have hdy1 : ∀ j : Fin n, s1.cell (addr `DY j.val) = .of .fp32 (some (dys j)) := by
      intro j
      have hne : addr `DY j.val ≠ addr `DX k.val := addr_ne_of_region `DY `DX hDYDX
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hdy j
    have hlog2e1 : s1.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
      have hne : addr `Consts 0 ≠ addr `DX k.val := addr_ne_of_region `Consts `DX hCDX
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hlog2e
    have hpi1 : s1.cell (addr `Consts 1) = .of .fp32 (some Real.pi) := by
      have hne : addr `Consts 1 ≠ addr `DX k.val := addr_ne_of_region `Consts `DX hCDX
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hpi
    obtain ⟨sFinal, hks, hrank, hout, hframe⟩ := ih s1 hr1 hx1 hdy1 hlog2e1 hpi1
    refine ⟨sFinal, ?_, hrank, ?_, ?_⟩
    · unfold runBackwardSchedule at hks ⊢
      simp only [List.foldlM_cons, hstep, Bind.bind, Except.bind]
      exact hks
    · intro j hj
      rcases List.mem_cons.mp hj with rfl | hjk
      · by_cases hmem : j ∈ ks
        · exact hout j hmem
        · rw [hframe (addr `DX j.val) (fun m hm heq =>
            hmem (Fin.ext (congrArg Addr.offset heq) ▸ hm))]
          simp [s1, DistState.putCell]
      · exact hout j hjk
    · intro a ha
      rw [hframe a (fun m hm => ha m (List.mem_cons_of_mem k hm))]
      have hne : a ≠ addr `DX k.val := ha k (List.mem_cons_self)
      simp [s1, DistState.putCell, hne]

/-- **Headline (TileLang, Backward, whole-grid / arbitrary CTA schedule).**
For any `n ≤ 2^31`, any CTA schedule `sched : List (Fin n)` covering every index
`j : Fin n`, any rounding model `R`, and any state `s` with `X[0..n-1] = xs`,
`DY[0..n-1] = dys`, and `Consts[0..1] = [1 / Real.log 2, Real.pi]`,
`runBackwardSchedule` succeeds and yields `DX[j] = storeCell(backward (xs j) (dys j))`
for every `j : Fin n`, preserving every cell outside `DX[0..n-1]`.
The no-aliasing premises `hXDX`, `hDYDX`, `hCDX` are checked executably by `#guard`. -/
theorem backward_grid_schedule (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (backwardBound n).fastMath = some Bool.false)
    (hXDX : (`X).toString ≠ (`DX).toString)
    (hDYDX : (`DY).toString ≠ (`DX).toString)
    (hCDX : (`Consts).toString ≠ (`DX).toString)
    (sched : List (Fin n)) (hcover : ∀ j : Fin n, j ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks) (xs dys : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hdy : ∀ j : Fin n, s.cell (addr `DY j.val) = .of .fp32 (some (dys j)))
    (hlog2e : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hpi : s.cell (addr `Consts 1) = .of .fp32 (some Real.pi)) :
    ∃ sFinal, runBackwardSchedule R n sched s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `DX j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward (xs j) (dys j)))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runBackwardSchedule_aux R n hn fast hXDX hDYDX hCDX xs dys sched s hr hx hdy hlog2e hpi
  exact ⟨sFinal, hrun, fun j => hout j (hcover j), fun a ha => hframe a (fun j _ => ha j)⟩

/-- Canonical 1D whole-grid backward execution over `0..n-1`. -/
theorem backward_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (fast : (backwardBound n).fastMath = some Bool.false)
    (hXDX : (`X).toString ≠ (`DX).toString)
    (hDYDX : (`DY).toString ≠ (`DX).toString)
    (hCDX : (`Consts).toString ≠ (`DX).toString)
    (s : DistState) (hr : 0 < s.numRanks) (xs dys : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hdy : ∀ j : Fin n, s.cell (addr `DY j.val) = .of .fp32 (some (dys j)))
    (hlog2e : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hpi : s.cell (addr `Consts 1) = .of .fp32 (some Real.pi)) :
    ∃ sFinal, runBackwardSchedule R n (List.finRange n) s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `DX j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward (xs j) (dys j)))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) :=
  backward_grid_schedule R n hn fast hXDX hDYDX hCDX (List.finRange n) List.mem_finRange s hr xs dys hx hdy hlog2e hpi

/-! ### Negative controls (pre-store, for every `RoundingModel R`) -/

private def bwdEvalFrame (R : RoundingModel) (s : DistState) (v g : ℝ) : Expr.Frame :=
  { bwdFrame R 1 0 s with
    names := [(`density, .float .fp32 (some (normalDensity v))),
      (`cdf, .float .fp32 (some (normalCdf v))),
      (`dy, .float .fp32 (some g)),
      (`x, .float .fp32 (some v))] ++ (bwdFrame R 1 0 s).names }

/-- Negative control 1: dropping the `x * density` derivative term in the actual
backward kernel RHS (`dy * cdf` instead of `dy * (cdf + x * density)`) disagrees
with `backward v g` whenever `v ≠ 0` and `g ≠ 0`, before any lossy global store,
for every `RoundingModel R`. -/
theorem backward_drop_density_wrong (R : RoundingModel)
    (_fast : (backwardBound 1).fastMath = some Bool.false)
    (s : DistState) (v g : ℝ) (hv : v ≠ 0) (hg : g ≠ 0) :
    Expr.eval (bwdEvalFrame R s v g) (backwardOutExpr Bool.true) =
      .ok (.float .fp32 (some (backward v g))) ∧
    Expr.eval (bwdEvalFrame R s v g) (backwardOutExpr Bool.false) =
      .ok (.float .fp32 (some (g * normalCdf v))) ∧
    g * normalCdf v ≠ backward v g := by
  have hxd : Expr.eval (bwdEvalFrame R s v g) (.binary .mul (.ident `x) (.ident `density)) =
      .ok (.float .fp32 (some (v * normalDensity v))) := by
    rw [Expr.eval]
    · rw [Expr.eval, Expr.eval]
      simp only [bwdEvalFrame, bwdFrame, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hsum : Expr.eval (bwdEvalFrame R s v g)
      (.binary .add (.ident `cdf) (.binary .mul (.ident `x) (.ident `density))) =
      .ok (.float .fp32 (some (normalCdf v + v * normalDensity v))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hxd]
      simp only [bwdEvalFrame, bwdFrame, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  refine ⟨?_, ?_, ?_⟩
  · unfold backwardOutExpr
    rw [if_pos rfl, Expr.eval]
    · rw [Expr.eval, hsum]
      simp only [bwdEvalFrame, bwdFrame, Bind.bind, Except.bind, Pure.pure,
        Except.pure, backward]
      with_unfolding_all rfl
    all_goals intro h; cases h
  · unfold backwardOutExpr
    rw [if_neg Bool.false_ne_true, Expr.eval]
    · rw [Expr.eval, Expr.eval]
      simp only [bwdEvalFrame, bwdFrame, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  · intro heq
    unfold backward at heq
    have hd_pos : 0 < normalDensity v := by
      unfold normalDensity
      positivity
    have hprod : g * (v * normalDensity v) = 0 := by linarith
    exact mul_ne_zero hg (mul_ne_zero hv hd_pos.ne') hprod

/-- Negative control 2: omitting the minus sign in the Gaussian exponent
(`+(x * x) / 2.0` instead of `-(x * x) / 2.0`) in the actual `densityExpr`
disagrees with `normalDensity v` whenever `v ≠ 0`, before any lossy global store,
for every `RoundingModel R`. -/
theorem backward_pos_exponent_wrong (R : RoundingModel)
    (_fast : (backwardBound 1).fastMath = some Bool.false)
    (s : DistState) (v g : ℝ) (hv : v ≠ 0)
    (hlog2e : s.cell (addr `Consts 0) = .of .fp32 (some log2e))
    (hpi : s.cell (addr `Consts 1) = .of .fp32 (some Real.pi)) :
    Expr.eval (bwdEvalFrame R s v g) (densityExpr Bool.true) =
      .ok (.float .fp32 (some (normalDensity v))) ∧
    Expr.eval (bwdEvalFrame R s v g) (densityExpr Bool.false) =
      .ok (.float .fp32 (some (Real.exp (v * v / 2) / (Real.sqrt 2 * Real.sqrt Real.pi)))) ∧
    Real.exp (v * v / 2) / (Real.sqrt 2 * Real.sqrt Real.pi) ≠ normalDensity v := by
  refine ⟨?_, ?_, ?_⟩
  · simpa using eval_densityExpr (bwdEvalFrame R s v g) R v Bool.true rfl rfl rfl hlog2e hpi
  · simpa using eval_densityExpr (bwdEvalFrame R s v g) R v Bool.false rfl rfl rfl hlog2e hpi
  · intro heq
    unfold normalDensity at heq
    have hden : Real.sqrt 2 * Real.sqrt Real.pi ≠ 0 := by positivity
    have hexp : Real.exp (v * v / 2) = Real.exp (-(v * v) / 2) :=
      (div_left_inj' hden).mp heq
    have harg : v * v / 2 = -(v * v) / 2 := Real.exp_injective hexp
    have hsq : v * v = 0 := by linarith
    exact hv (mul_self_eq_zero.mp hsq)

/-- Negative control 3: the forward TileLang kernel's exact pre-store function
cannot equal the cubic-tanh approximation for any real constants `(c, k)`
(including PyTorch's `nn.GELU(approximate='tanh')` and `VeriTile.Examples.approxGeLUScalar`). -/
theorem forward_preStore_ne_tanhApprox (c k : ℝ) :
    tanhApprox c k ≠ fun x => x * normalCdf x := by
  intro heq
  apply tanhApprox_ne_forward c k
  rw [heq]
  funext x
  exact (forward_eq x).symm

#axiomsClean forwardKernel_bind
#axiomsClean backwardKernel_bind
#axiomsClean forwardBound_accepted
#axiomsClean backwardBound_accepted
#axiomsClean forward_eval
#axiomsClean backward_eval
#axiomsClean backward_eval_deriv
#axiomsClean forward_grid_schedule
#axiomsClean forward_grid
#axiomsClean backward_grid_schedule
#axiomsClean backward_grid
#axiomsClean backward_drop_density_wrong
#axiomsClean backward_pos_exponent_wrong
#axiomsClean forward_preStore_ne_tanhApprox

#print_trust_assumptions forward_eval
#print_trust_assumptions backward_eval
#print_trust_assumptions backward_eval_deriv
#print_trust_assumptions forward_grid_schedule
#print_trust_assumptions backward_grid_schedule
#print_trust_assumptions backward_drop_density_wrong
#print_trust_assumptions backward_pos_exponent_wrong

end
end VeriTile.Bench.NanoGPT.GELU.TileLang
