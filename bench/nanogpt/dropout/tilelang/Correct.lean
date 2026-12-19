import bench.nanogpt.dropout.Spec
import bench.nanogpt.dropout.triton.Grid
import bench.nanogpt.dropout.tilelang.Kernels
import VeriTile.TileLang.DSL.RegionName
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Real-semantics correctness, cross-frontend (`Triton ≡ TileLang`) equivalence
given the same mask, and negative controls for nanoGPT dropout with `p > 0`
in TileLang (K-N.28, #225).

Covers:
1. **Per-CTA execution** (`forward_eval`, `backward_eval`, `backwardShifted_eval`)
   through `Program.evalFloatThread` for any vector length `n ≤ 2^31`
   (`n + 1 ≤ 2^31` and `n + 1 ≤ m` for shifted), any CTA index `i : Fin n`,
   any dropout probability `p : ℝ`, any real or boolean mask (`maskFloat`),
   and any `RoundingModel R` with `TL_ENABLE_FAST_MATH = False`.
2. **Whole-vector, schedule-independent multi-CTA execution**
   (`forward_grid_schedule`, `forward_grid`, `backward_grid_schedule`,
   `backward_grid`, `backwardShifted_grid_schedule`, `backwardShifted_grid`),
   proving exact output cells across `0..n-1` and complete frame preservation
   outside `Out[0..n-1]` / `DX[0..n-1]`, with zero region-name premises
   (discharged in-kernel via `VeriTile.TileLang.DSL.atomicName_toString_ne`).
3. **Specialization to Triton's Philox4x32-10 mask** (`forward_grid_philox_spec`,
   `backward_grid_philox_spec`, `forward_backward_same_mask_and_deriv`):
   when `Mask[i] = maskFloat (Spec.keepMask p seed i)`, TileLang forward and
   backward match `Spec.forward`, `Spec.backward`, exact partial derivative
   `Spec.backwardCell_eq_deriv`, and identical nonzero support.
4. **Cross-frontend equivalence (`Triton ≡ TileLang` given the same mask)**
   (`triton_tilelang_forward_equiv`, `triton_tilelang_forward_equiv_exact`,
   `triton_tilelang_backward_equiv`, `triton_tilelang_backward_equiv_exact`,
   `triton_tilelang_forward_equiv_cdiv`, `triton_tilelang_backward_equiv_cdiv`):
   on any `n`, `numBlocks`, power-of-two `B` (`ArangeSizeDomain B`), `p`,
   `seed`, inputs `xs`/`dys`, and covering TileLang CTA schedule `sched`,
   every completed Triton `GridLaunchedOrdinary` run and the TileLang grid run
   produce identical outputs on `0..n-1` (up to `Expr.storeCell R` for arbitrary
   `RoundingModel R`, and exact `.of .fp32` cell-value equality under
   `RoundingModel.triv`).
5. **Negative controls** (`backwardShifted_breaks_triton_tilelang_equiv`,
   `invertedMask_breaks_triton_tilelang_equiv`):
   - `dropout_backward_shifted` (`Mask[i + 1]`) strictly disagrees with
     `Spec.backward` and breaks `Triton ≡ TileLang` equivalence whenever
     `keepMask p seed i ≠ keepMask p seed (i + 1)` and `dy[i] ≠ 0` (`p < 1`).
   - Passing an inverted mask (`!keepMask p seed i`) to `dropout_forward`
     strictly disagrees with `Spec.forward` and breaks `Triton ≡ TileLang`
     equivalence whenever `x[i] ≠ 0` and `p < 1`.

Explicit non-claims:
1. Does NOT claim equality with PyTorch's `torch.nn.Dropout` random stream.
2. Makes NO probabilistic or distributional claim.
3. Exact real arithmetic inside CTAs with abstract store rounding
   (`Expr.storeCell R`, exact at `RoundingModel.triv`); no IEEE-754 rounding or
   GPU claim. -/
namespace VeriTile.Bench.NanoGPT.Dropout.TileLang
open VeriTile VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.Bench.NanoGPT.Dropout
noncomputable section
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def addr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

/-- Standard 0/1 real encoding of a boolean keep mask (`true ↦ 1`, `false ↦ 0`). -/
def maskFloat (keep : Bool) : ℝ := if keep then 1 else 0

/-- Exact-real inverted dropout cell parameterized by an explicit boolean keep mask. -/
def maskDropoutCell (p : ℝ) (keep : Bool) (x : ℝ) : ℝ :=
  if keep then x / (1 - p) else 0

/-- Exact-real vector dropout parameterized by an explicit boolean keep mask. -/
def maskDropoutVec {n : Nat} (p : ℝ) (mask : Fin n → Bool) (xs : Fin n → ℝ) (i : Fin n) : ℝ :=
  maskDropoutCell p (mask i) (xs i)

theorem maskFloat_pos_iff (b : Bool) : (0 : ℝ) < maskFloat b ↔ b = Bool.true := by
  cases b <;> simp [maskFloat]

theorem decide_maskFloat_pos (b : Bool) : decide ((0 : ℝ) < maskFloat b) = b := by
  cases b <;> simp [maskFloat]

theorem maskDropoutCell_keepMask_eq_forwardCell (p : ℝ) (seed : Int) (offset : Nat) (x : ℝ) :
    maskDropoutCell p (keepMask p seed offset) x = forwardCell p seed offset x := rfl

theorem maskDropoutCell_keepMask_eq_backwardCell (p : ℝ) (seed : Int) (offset : Nat) (dy : ℝ) :
    maskDropoutCell p (keepMask p seed offset) dy = backwardCell p seed offset dy := rfl

/-- Exact derivative of `maskDropoutCell p keep` with respect to `x`. -/
theorem maskDropoutCell_hasDerivAt (p : ℝ) (keep : Bool) (x : ℝ) :
    HasDerivAt (maskDropoutCell p keep) (if keep then 1 / (1 - p) else 0) x := by
  unfold maskDropoutCell
  cases keep
  · simpa using hasDerivAt_const x (0 : ℝ)
  · simpa [one_div] using (hasDerivAt_id x).div_const (1 - p)

/-- Exact partial derivative agreement for arbitrary boolean keep mask `keep`. -/
theorem maskDropoutCell_eq_deriv (p : ℝ) (keep : Bool) (x dy : ℝ) :
    maskDropoutCell p keep dy = dy * deriv (maskDropoutCell p keep) x := by
  rw [(maskDropoutCell_hasDerivAt p keep x).deriv]
  unfold maskDropoutCell
  cases keep
  · simp
  · simp [div_eq_mul_inv]

/-- Identical nonzero support of forward and backward for any shared boolean mask. -/
theorem maskDropoutCell_same_support (p : ℝ) (hp : p < 1) (keep : Bool)
    (x dy : ℝ) (hx : x ≠ 0) (hdy : dy ≠ 0) :
    maskDropoutCell p keep x ≠ 0 ↔ maskDropoutCell p keep dy ≠ 0 := by
  have hden : 1 - p ≠ 0 := sub_ne_zero.mpr (ne_of_gt hp)
  unfold maskDropoutCell
  cases keep <;> simp [div_eq_zero_iff, hx, hdy, hden]

private def vecView (n : Lean.Name) (len : Nat) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨len, 1⟩], dtype := .fp32 }

private def fwdFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`X, vecView `X n), (`Mask, vecView `Mask n),
      (`Cfg, vecView `Cfg 1), (`Out, vecView `Out n)]
    fixed := [`X, `Mask, `Cfg, `Out, `i]
    floats := some (.real R) }

private def bwdFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`DY, vecView `DY n), (`Mask, vecView `Mask n),
      (`Cfg, vecView `Cfg 1), (`DX, vecView `DX n)]
    fixed := [`DY, `Mask, `Cfg, `DX, `i]
    floats := some (.real R) }

private def bwdShiftedFrame (R : RoundingModel) (n m i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`DY, vecView `DY n), (`Mask, vecView `Mask m),
      (`Cfg, vecView `Cfg 1), (`DX, vecView `DX n)]
    fixed := [`DY, `Mask, `Cfg, `DX, `i]
    floats := some (.real R) }

private theorem ofSci_0_0 : (OfScientific.ofScientific 0 Bool.true 1 : ℝ) = 0 := by norm_num
private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num

private theorem addr_ne_of_region (r1 r2 : Lean.Name) {o1 o2 : Nat}
    (h : r1.toString ≠ r2.toString) : addr r1 o1 ≠ addr r2 o2 := by
  intro heq
  exact h (congrArg (fun a => a.region.name) heq)

private theorem addr_ne_of_offset_any {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : o1 ≠ o2) : addr r1 o1 ≠ addr r2 o2 := by
  intro heq
  exact h (congrArg Addr.offset heq)

/-! ### Unfolding `Program.evalFloatThread` for arbitrary `n ≤ 2^31` and `i < n` -/

private theorem forwardBound_kernelContext (n : Nat) :
    (forwardBound n).kernelContext =
      .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl

private theorem backwardBound_kernelContext (n : Nat) :
    (backwardBound n).kernelContext =
      .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl

private theorem backwardShiftedBound_kernelContext (n m : Nat) :
    (backwardShiftedBound n m).kernelContext =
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

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem backwardShiftedBound_allocations (n m : Nat) :
    (backwardShiftedBound n m).allocations = .ok [] := by
  unfold Program.allocations Alloc.mentionsAllocation
  simp only [backwardShiftedBound, Alloc.parts, Params.preludeOf, Params.statementsNames,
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
      .annotate `Mask (.list [.integer n]) (.ident `T.float32),
      .annotate `Cfg (.list [.integer 1]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`X, .list [.integer n], .ident `T.float32),
              (`Mask, .list [.integer n], .ident `T.float32),
              (`Cfg, .list [.integer 1], .ident `T.float32)],
            created := [(`Out, .list [.integer n], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`X, `Mask, `Cfg, `Out, `i] : List Lean.Name).Nodup := by decide
  simp only [forwardBound, forwardKernel, Params.preludeOf, hpre,
    Expr.denseAxes, Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.lookup, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Mask == `X) = Bool.false from rfl,
    show (`Cfg == `X) = Bool.false from rfl,
    show (`Cfg == `Mask) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runBackwardBody (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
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
      .annotate `DY (.list [.integer n]) (.ident `T.float32),
      .annotate `Mask (.list [.integer n]) (.ident `T.float32),
      .annotate `Cfg (.list [.integer 1]) (.ident `T.float32),
      .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`DY, .list [.integer n], .ident `T.float32),
              (`Mask, .list [.integer n], .ident `T.float32),
              (`Cfg, .list [.integer 1], .ident `T.float32)],
            created := [(`DX, .list [.integer n], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`DY, `Mask, `Cfg, `DX, `i] : List Lean.Name).Nodup := by decide
  simp only [backwardBound, backwardKernel, Params.preludeOf, hpre,
    Expr.denseAxes, Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.lookup, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Mask == `DY) = Bool.false from rfl,
    show (`Cfg == `DY) = Bool.false from rfl,
    show (`Cfg == `Mask) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runBackwardShiftedBody (R : RoundingModel) (n m : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) :
    (backwardShiftedBound n m).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do
        let f ← backwardShiftedBody.foldlM Expr.step (bwdShiftedFrame R n m i.val s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [backwardShiftedBound_accepted n m, backwardShiftedBound_kernelContext n m,
    backwardShiftedBound_allocations n m]
  have hi : i.val < n := i.isLt
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < n) = Bool.true := decide_eq_true hi
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `DY (.list [.integer n]) (.ident `T.float32),
      .annotate `Mask (.list [.integer m]) (.ident `T.float32),
      .annotate `Cfg (.list [.integer 1]) (.ident `T.float32),
      .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`DY, .list [.integer n], .ident `T.float32),
              (`Mask, .list [.integer m], .ident `T.float32),
              (`Cfg, .list [.integer 1], .ident `T.float32)],
            created := [(`DX, .list [.integer n], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`DY, `Mask, `Cfg, `DX, `i] : List Lean.Name).Nodup := by decide
  simp only [backwardShiftedBound, backwardShiftedKernel, Params.preludeOf, hpre,
    Expr.denseAxes, Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.lookup, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Mask == `DY) = Bool.false from rfl,
    show (`Cfg == `DY) = Bool.false from rfl,
    show (`Cfg == `Mask) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-! ### Helper lemmas for 1D region reads/writes and `T.if_then_else` evaluation -/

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

private theorem except_bind_ok {α β : Type} (a : α) (g : α → Except String β) :
    (Except.ok a >>= g) = g a := rfl

private theorem eval_int1 (f : Expr.Frame) :
    Expr.eval f (.integer 1) = .ok (.integer 1) := by
  have h1_lt : (1 : Nat) < 2 ^ 31 := Nat.one_lt_pow (by decide) (by decide)
  rw [Expr.eval]
  simp only [h1_lt, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

private theorem eval_ident_scalar (f : Expr.Frame) (n : Lean.Name) (v : Expr.Scalar)
    (h : f.names.lookup n = some v) :
    Expr.eval f (.ident n) = .ok v := by
  rw [Expr.eval]
  simp only [h, Pure.pure, Except.pure]

open private Expr.binary from VeriTile.TileLang.DSL.Expr in
private theorem eval_binary_add_eq (f : Expr.Frame) (x y : Value) :
    Expr.eval f (.binary .add x y) =
      (do Expr.binary f.floats .add (← Expr.eval f x) (← Expr.eval f y)) := by
  rw [Expr.eval]
  all_goals intro h; cases h

open private Expr.binary Expr.signed Expr.int32 Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem binary_add_nat_one (fl : Option Expr.Floats) (idx : Nat) (h31 : idx + 1 < 2 ^ 31) :
    Expr.binary fl .add (.integer idx) (.integer 1) = .ok (.integer ((idx + 1 : Nat) : Int)) := by
  have hneg : -(2 ^ 31 : Int) ≤ 0 := by norm_num
  have hlo : decide (-(2 ^ 31 : Int) ≤ (idx : Int) + (1 : Int)) = Bool.true :=
    decide_eq_true (le_trans hneg (Int.add_nonneg (Int.natCast_nonneg idx) (by decide)))
  have hhi : decide ((idx : Int) + (1 : Int) < (2 ^ 31 : Int)) = Bool.true :=
    decide_eq_true (by exact_mod_cast h31)
  unfold Expr.binary Expr.intOf Expr.signed Expr.int32
  simp only [Bool.or_self, Bool.false_eq_true, ↓reduceIte, hlo, hhi, Bool.and_true,
    Int.natCast_add, Int.natCast_one]
  rfl

open private Expr.binary from VeriTile.TileLang.DSL.Expr in
private theorem eval_add_i_one (f : Expr.Frame) (idx : Nat) (h31 : idx + 1 < 2 ^ 31)
    (hi : f.names.lookup `i = some (.integer idx)) :
    Expr.eval f (.binary .add (.ident `i) (.integer 1)) =
      .ok (.integer ((idx + 1 : Nat) : Int)) := by
  calc Expr.eval f (.binary .add (.ident `i) (.integer 1))
      = (do Expr.binary f.floats .add (← Expr.eval f (.ident `i)) (← Expr.eval f (.integer 1))) :=
        eval_binary_add_eq f (.ident `i) (.integer 1)
    _ = (do Expr.binary f.floats .add (← .ok (.integer idx)) (← .ok (.integer 1))) := by
        rw [eval_ident_scalar f `i _ hi, eval_int1 f]
    _ = Expr.binary f.floats .add (.integer idx) (.integer 1) := by
        rw [except_bind_ok, except_bind_ok]
    _ = .ok (.integer ((idx + 1 : Nat) : Int)) :=
        binary_add_nat_one f.floats idx h31

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_vec_at_i_plus_1 (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (len idx : Nat) (hidx : idx + 1 < len) (h31 : idx + 1 < 2 ^ 31) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer idx))
    (hreg : f.names.lookup name = some (vecView name len))
    (hcell : f.memory.cell (addr name (idx + 1)) = .of .fp32 (some v)) :
    Expr.eval f (.index name [.atIndex (.binary .add (.ident `i) (.integer 1))]) =
      .ok (.float .fp32 (some v)) := by
  have hadd := eval_add_i_one f idx h31 hi
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, hadd, Expr.integer, hreg, vecView,
    region_select_1d (addr name 0) len (idx + 1) .fp32 hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr name 0 with offset := (addr name 0).offset + (idx + 1) } : Addr) =
      addr name (idx + 1) := by
    simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_cfg_zero (f : Expr.Frame) (R : RoundingModel) (pVal : ℝ)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `Cfg = some (vecView `Cfg 1))
    (hcell : f.memory.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    Expr.eval f (.index `Cfg [.atIndex (.integer 0)]) = .ok (.float .fp32 (some pVal)) := by
  have h031 : (0 : Nat) < 2 ^ 31 := by decide
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, h031, ↓reduceIte, hreg,
    vecView, region_select_1d (addr `Cfg 0) 1 0 .fp32 (by decide),
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr `Cfg 0 with offset := (addr `Cfg 0).offset + 0 } : Addr) =
      addr `Cfg 0 := by
    simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.floats Expr.scientific Expr.digits Expr.binary Expr.floatBinary Expr.floatPair
    Expr.target Expr.wider Expr.castTo Expr.boolean from VeriTile.TileLang.DSL.Expr in
private theorem eval_dropoutSelectExpr (f : Expr.Frame) (R : RoundingModel)
    (valVar : Lean.Name) (v mVal pVal : ℝ)
    (hfl : f.floats = some (.real R))
    (hv : f.names.lookup valVar = some (.float .fp32 (some v)))
    (hm : f.names.lookup `m = some (.float .fp32 (some mVal)))
    (hp : f.names.lookup `p = some (.float .fp32 (some pVal))) :
    Expr.eval f (dropoutSelectExpr valVar) =
      if decide ((0 : ℝ) < mVal) then
        .ok (.float .fp32 (some (v / (1 - pVal))))
      else
        .ok (.float .real (some 0)) := by
  have h0 : Expr.eval f (.decimal "0.0") = .ok (.float .real (some 0)) := by
    rw [Expr.eval]
    simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
    change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 0 Bool.true 1))) = _
    rw [ofSci_0_0]
  have h1 : Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
    rw [Expr.eval]
    simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
    change Except.ok (Expr.Scalar.float .real (some (OfScientific.ofScientific 10 Bool.true 1))) = _
    rw [ofSci_1_0]
  have hlt_eq : (Expr.Floats.real R).lt (some (0 : ℝ)) (some mVal) = decide ((0 : ℝ) < mVal) := by
    classical
    change decide (((0 : ℝ) : WithBot ℝ) < ((mVal : ℝ) : WithBot ℝ)) = decide ((0 : ℝ) < mVal)
    simp
  have hcond : Expr.eval f (.binary .gt (.ident `m) (.decimal "0.0")) =
      .ok (.boolean (decide ((0 : ℝ) < mVal))) := by
    rw [Expr.eval]
    · rw [h0, Expr.eval]
      simp only [hm, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure,
        Expr.binary, Expr.floatBinary, Expr.floatPair, Expr.target, Expr.wider, Expr.castTo,
        beq_self_eq_true, Bool.true_or, Bool.or_true, ↓reduceIte, hlt_eq]
    all_goals intro h; cases h
  have hsub : Expr.eval f (.binary .sub (.decimal "1.0") (.ident `p)) =
      .ok (.float .fp32 (some (1 - pVal))) := by
    rw [Expr.eval]
    · rw [h1, Expr.eval]
      simp only [hp, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure,
        Expr.binary, Expr.floatBinary, Expr.floatPair, Expr.target, Expr.wider, Expr.castTo,
        Expr.Floats.real, beq_self_eq_true, Bool.or_true, ↓reduceIte]
      rfl
    all_goals intro h; cases h
  have hdiv : Expr.eval f (.binary .div (.ident valVar) (.binary .sub (.decimal "1.0") (.ident `p))) =
      .ok (.float .fp32 (some (v / (1 - pVal)))) := by
    rw [Expr.eval]
    · rw [hsub, Expr.eval]
      simp only [hv, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure,
        Expr.binary, Expr.floatBinary, Expr.floatPair, Expr.target, Expr.wider, Expr.castTo,
        Expr.Floats.real, beq_self_eq_true, Bool.true_or, ↓reduceIte]
      rfl
    all_goals intro h; cases h
  unfold dropoutSelectExpr
  rw [Expr.eval]
  simp only [hcond, Expr.boolean, Bind.bind, Except.bind]
  split_ifs with h
  · exact hdiv
  · exact h0

open private Expr.assign Expr.lookupView Expr.integer Expr.floats Expr.floatOfTile
    from VeriTile.TileLang.DSL.Expr in
private theorem assign_vec_at_i (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (len : Nat) (i : Fin len) (src : FloatDType) (val : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer i.val))
    (hreg : f.names.lookup name = some (vecView name len)) :
    Expr.assign f (.index name [.atIndex (.ident `i)]) (.float src (some val)) =
      .ok { f with memory := (f.memory.putCell (addr name i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some val))) } := by
  unfold Expr.assign
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hi, hreg, vecView,
    region_select_1d (addr name 0) len i.val .fp32 i.isLt,
    Bind.bind, Except.bind, Pure.pure, Except.pure, List.isEmpty_nil,
    Expr.floatOfTile, Expr.floats, hfl]
  have haddr : ({ addr name 0 with offset := (addr name 0).offset + i.val } : Addr) =
      addr name i.val := by
    simp [addr]
  rw [haddr]
  rfl

/-! ### Per-CTA correctness theorems (for arbitrary `RoundingModel R` and arbitrary `n ≤ 2^31`) -/

/-- **Headline (TileLang, Forward, per-CTA, real mask).**
Executing `forwardBound n` at CTA `i : Fin n` with `X[i] = v`, `Mask[i] = mVal`,
and `Cfg[0] = pVal` writes `Out[i] = storeCell R (if 0 < mVal then v / (1 - pVal) else 0)`
and preserves every other cell, for every `RoundingModel R` and `n ≤ 2^31`. -/
theorem forward_eval_real (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) (v mVal pVal : ℝ)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some v))
    (hm : s.cell (addr `Mask i.val) = .of .fp32 (some mVal))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    (forwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32
          (some (maskDropoutCell pVal (decide ((0 : ℝ) < mVal)) v)))) := by
  rw [runForwardBody R n hn s hr i]
  unfold forwardBody
  simp only [List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  let f0 := fwdFrame R n i.val s
  let f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some v)) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`m, .float .fp32 (some mVal)) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`p, .float .fp32 (some pVal)) :: f2.names }
  have hstep1 : Expr.step f0 (.assign (.variable `x) (.index `X [.atIndex (.ident `i)])) = .ok f1 := by
    rw [Expr.step, eval_vec_at_i f0 R `X n i v rfl rfl rfl hx]; rfl
  have hstep2 : Expr.step f1 (.assign (.variable `m) (.index `Mask [.atIndex (.ident `i)])) = .ok f2 := by
    rw [Expr.step, eval_vec_at_i f1 R `Mask n i mVal rfl rfl rfl hm]; rfl
  have hstep3 : Expr.step f2 (.assign (.variable `p) (.index `Cfg [.atIndex (.integer 0)])) = .ok f3 := by
    rw [Expr.step, eval_cfg_zero f2 R pVal rfl rfl hp]; rfl
  have hsel := eval_dropoutSelectExpr f3 R `x v mVal pVal rfl rfl rfl rfl
  rw [hstep1]; dsimp only
  rw [hstep2]; dsimp only
  rw [hstep3]; dsimp only
  rw [Expr.step, hsel]
  unfold maskDropoutCell
  split_ifs with h
  · simp only [Bind.bind, Except.bind]
    rw [assign_vec_at_i f3 R `Out n i .fp32 (v / (1 - pVal)) rfl rfl rfl]; rfl
  · simp only [Bind.bind, Except.bind]
    rw [assign_vec_at_i f3 R `Out n i .real 0 rfl rfl rfl]; rfl

/-- **Headline (TileLang, Forward, per-CTA, boolean mask).** -/
theorem forward_eval (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) (v pVal : ℝ) (keep : Bool)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some v))
    (hm : s.cell (addr `Mask i.val) = .of .fp32 (some (maskFloat keep)))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    (forwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal keep v)))) := by
  simpa only [decide_maskFloat_pos] using
    forward_eval_real R n hn s hr i v (maskFloat keep) pVal hx hm hp

/-- **Headline (TileLang, Backward, per-CTA, real mask).** -/
theorem backward_eval_real (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) (g mVal pVal : ℝ)
    (hdy : s.cell (addr `DY i.val) = .of .fp32 (some g))
    (hm : s.cell (addr `Mask i.val) = .of .fp32 (some mVal))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    (backwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `DX i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32
          (some (maskDropoutCell pVal (decide ((0 : ℝ) < mVal)) g)))) := by
  rw [runBackwardBody R n hn s hr i]
  unfold backwardBody
  simp only [List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  let f0 := bwdFrame R n i.val s
  let f1 : Expr.Frame := { f0 with names := (`dy, .float .fp32 (some g)) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`m, .float .fp32 (some mVal)) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`p, .float .fp32 (some pVal)) :: f2.names }
  have hstep1 : Expr.step f0 (.assign (.variable `dy) (.index `DY [.atIndex (.ident `i)])) = .ok f1 := by
    rw [Expr.step, eval_vec_at_i f0 R `DY n i g rfl rfl rfl hdy]; rfl
  have hstep2 : Expr.step f1 (.assign (.variable `m) (.index `Mask [.atIndex (.ident `i)])) = .ok f2 := by
    rw [Expr.step, eval_vec_at_i f1 R `Mask n i mVal rfl rfl rfl hm]; rfl
  have hstep3 : Expr.step f2 (.assign (.variable `p) (.index `Cfg [.atIndex (.integer 0)])) = .ok f3 := by
    rw [Expr.step, eval_cfg_zero f2 R pVal rfl rfl hp]; rfl
  have hsel := eval_dropoutSelectExpr f3 R `dy g mVal pVal rfl rfl rfl rfl
  rw [hstep1]; dsimp only
  rw [hstep2]; dsimp only
  rw [hstep3]; dsimp only
  rw [Expr.step, hsel]
  unfold maskDropoutCell
  split_ifs with h
  · simp only [Bind.bind, Except.bind]
    rw [assign_vec_at_i f3 R `DX n i .fp32 (g / (1 - pVal)) rfl rfl rfl]; rfl
  · simp only [Bind.bind, Except.bind]
    rw [assign_vec_at_i f3 R `DX n i .real 0 rfl rfl rfl]; rfl

/-- **Headline (TileLang, Backward, per-CTA, boolean mask).** -/
theorem backward_eval (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) (g pVal : ℝ) (keep : Bool)
    (hdy : s.cell (addr `DY i.val) = .of .fp32 (some g))
    (hm : s.cell (addr `Mask i.val) = .of .fp32 (some (maskFloat keep)))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    (backwardBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `DX i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal keep g)))) := by
  simpa only [decide_maskFloat_pos] using
    backward_eval_real R n hn s hr i g (maskFloat keep) pVal hdy hm hp

/-- **Per-CTA execution of the shifted-mask negative control (`dropout_backward_shifted`).**
Reads `Mask[i + 1]` instead of `Mask[i]`. -/
theorem backwardShifted_eval (R : RoundingModel) (n m : Nat) (hn : n + 1 ≤ 2 ^ 31) (hmLen : n + 1 ≤ m)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) (g pVal : ℝ) (keepShift : Bool)
    (hdy : s.cell (addr `DY i.val) = .of .fp32 (some g))
    (hm : s.cell (addr `Mask (i.val + 1)) = .of .fp32 (some (maskFloat keepShift)))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    (backwardShiftedBound n m).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `DX i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal keepShift g)))) := by
  have hn31 : n ≤ 2 ^ 31 := Nat.le_of_succ_le hn
  have hi_m : i.val + 1 < m := Nat.lt_of_le_of_lt (Nat.succ_le_of_lt i.isLt) (Nat.lt_of_succ_le hmLen)
  have hi_31 : i.val + 1 < 2 ^ 31 := Nat.lt_of_le_of_lt (Nat.succ_le_of_lt i.isLt) (Nat.lt_of_succ_le hn)
  rw [runBackwardShiftedBody R n m hn31 s hr i]
  unfold backwardShiftedBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  let f0 := bwdShiftedFrame R n m i.val s
  let f1 : Expr.Frame := { f0 with names := (`dy, .float .fp32 (some g)) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`m, .float .fp32 (some (maskFloat keepShift))) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`p, .float .fp32 (some pVal)) :: f2.names }
  have hstep1 : Expr.step f0 (.assign (.variable `dy) (.index `DY [.atIndex (.ident `i)])) = .ok f1 := by
    rw [Expr.step, eval_vec_at_i f0 R `DY n i g rfl rfl rfl hdy, except_bind_ok]; rfl
  have hstep2 : Expr.step f1
      (.assign (.variable `m) (.index `Mask [.atIndex (.binary .add (.ident `i) (.integer 1))])) =
      .ok f2 := by
    rw [Expr.step,
      eval_vec_at_i_plus_1 f1 R `Mask m i.val hi_m hi_31 (maskFloat keepShift) rfl rfl rfl hm,
      except_bind_ok]
    rfl
  have hstep3 : Expr.step f2 (.assign (.variable `p) (.index `Cfg [.atIndex (.integer 0)])) = .ok f3 := by
    rw [Expr.step, eval_cfg_zero f2 R pVal rfl rfl hp, except_bind_ok]; rfl
  have hsel := eval_dropoutSelectExpr f3 R `dy g (maskFloat keepShift) pVal rfl rfl rfl rfl
  rw [decide_maskFloat_pos] at hsel
  rw [hstep1, except_bind_ok, hstep2, except_bind_ok, hstep3, except_bind_ok]
  rw [Expr.step, hsel]
  unfold maskDropoutCell
  split_ifs with h
  · rw [except_bind_ok, assign_vec_at_i f3 R `DX n i .fp32 (g / (1 - pVal)) rfl rfl rfl,
      except_bind_ok]
    rfl
  · rw [except_bind_ok, assign_vec_at_i f3 R `DX n i .real 0 rfl rfl rfl,
      except_bind_ok]
    rfl

/-! ### Whole-vector, schedule-independent multi-CTA execution -/

/-- Execute `forwardBound n` across an arbitrary list of CTA indices `sched`. -/
def runForwardSchedule (R : RoundingModel) (n : Nat) (sched : List (Fin n))
    (s : DistState) : Except String DistState :=
  sched.foldlM (fun st j => (forwardBound n).evalFloatThread R ⟨0, [j.val]⟩ 0 st) s

/-- Execute `backwardBound n` across an arbitrary list of CTA indices `sched`. -/
def runBackwardSchedule (R : RoundingModel) (n : Nat) (sched : List (Fin n))
    (s : DistState) : Except String DistState :=
  sched.foldlM (fun st j => (backwardBound n).evalFloatThread R ⟨0, [j.val]⟩ 0 st) s

/-- Execute `backwardShiftedBound n m` across an arbitrary list of CTA indices `sched`. -/
def runBackwardShiftedSchedule (R : RoundingModel) (n m : Nat) (sched : List (Fin n))
    (s : DistState) : Except String DistState :=
  sched.foldlM (fun st j => (backwardShiftedBound n m).evalFloatThread R ⟨0, [j.val]⟩ 0 st) s

private theorem runForwardSchedule_aux (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (pVal : ℝ) (mask : Fin n → Bool) (xs : Fin n → ℝ) :
    ∀ (sched : List (Fin n)), sched.Nodup →
      ∀ (s : DistState),
      0 < s.numRanks →
      (∀ j ∈ sched, s.cell (addr `X j.val) = .of .fp32 (some (xs j))) →
      (∀ j ∈ sched, s.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (mask j)))) →
      s.cell (addr `Cfg 0) = .of .fp32 (some pVal) →
      ∃ sFinal, runForwardSchedule R n sched s = .ok sFinal ∧
        sFinal.numRanks = s.numRanks ∧
        (∀ j ∈ sched,
          sFinal.cell (addr `Out j.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutVec pVal mask xs j))) ∧
        (∀ a, (∀ j ∈ sched, a ≠ addr `Out j.val) → sFinal.cell a = s.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro _ s _ _ _ _
    exact ⟨s, rfl, rfl, fun _ h => absurd h (List.not_mem_nil), fun _ _ => rfl⟩
  | cons k ks ih =>
    intro hnodup s hr hx hm hp
    rcases List.nodup_cons.mp hnodup with ⟨hknot, hnodup_ks⟩
    have hstep := forward_eval R n hn s hr k (xs k) pVal (mask k)
      (hx k List.mem_cons_self) (hm k List.mem_cons_self) hp
    let s1 := s.putCell (addr `Out k.val)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal (mask k) (xs k))))
    have hx1 : ∀ j ∈ ks, s1.cell (addr `X j.val) = .of .fp32 (some (xs j)) := by
      intro j hj
      have hne : addr `X j.val ≠ addr `Out k.val :=
        addr_ne_of_region `X `Out DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hx j (List.mem_cons_of_mem k hj)
    have hm1 : ∀ j ∈ ks, s1.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (mask j))) := by
      intro j hj
      have hne : addr `Mask j.val ≠ addr `Out k.val :=
        addr_ne_of_region `Mask `Out DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hm j (List.mem_cons_of_mem k hj)
    have hp1 : s1.cell (addr `Cfg 0) = .of .fp32 (some pVal) := by
      have hne : addr `Cfg 0 ≠ addr `Out k.val :=
        addr_ne_of_region `Cfg `Out DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hp
    obtain ⟨sFinal, hks, hrank, hout, hframe⟩ := ih hnodup_ks s1 hr hx1 hm1 hp1
    refine ⟨sFinal, ?_, hrank, ?_, ?_⟩
    · unfold runForwardSchedule at hks ⊢
      simp only [List.foldlM_cons, hstep, Bind.bind, Except.bind]
      exact hks
    · intro j hj
      rcases List.mem_cons.mp hj with rfl | hjk
      · rw [hframe (addr `Out j.val) (fun m hm heq =>
            hknot (Fin.ext (congrArg Addr.offset heq) ▸ hm))]
        simp [s1, DistState.putCell, maskDropoutVec]
      · exact hout j hjk
    · intro a ha
      rw [hframe a (fun m hm => ha m (List.mem_cons_of_mem k hm))]
      have hne : a ≠ addr `Out k.val := ha k List.mem_cons_self
      simp [s1, DistState.putCell, hne]

/-- **Headline (TileLang, Forward, whole-grid / arbitrary CTA schedule).**
For any `n ≤ 2^31`, any duplicate-free covering CTA schedule `sched : List (Fin n)`,
any rounding model `R`, any `pVal : ℝ`, and any boolean mask `mask : Fin n → Bool`
encoded via `maskFloat`, `runForwardSchedule` succeeds and yields
`Out[j] = storeCell(maskDropoutVec pVal mask xs j)` for every `j : Fin n`,
preserving every cell outside `Out[0..n-1]`. Zero region-name premises. -/
theorem forward_grid_schedule (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcover : ∀ j : Fin n, j ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks) (pVal : ℝ) (mask : Fin n → Bool) (xs : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hm : ∀ j : Fin n, s.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (mask j))))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    ∃ sFinal, runForwardSchedule R n sched s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `Out j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutVec pVal mask xs j))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `Out j.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runForwardSchedule_aux R n hn pVal mask xs sched hnodup s hr
      (fun j _ => hx j) (fun j _ => hm j) hp
  exact ⟨sFinal, hrun, fun j => hout j (hcover j), fun a ha => hframe a (fun j _ => ha j)⟩

/-- Canonical 1D whole-grid forward execution over `0..n-1`. -/
theorem forward_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (pVal : ℝ) (mask : Fin n → Bool) (xs : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hm : ∀ j : Fin n, s.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (mask j))))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    ∃ sFinal, runForwardSchedule R n (List.finRange n) s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `Out j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutVec pVal mask xs j))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `Out j.val) → sFinal.cell a = s.cell a) :=
  forward_grid_schedule R n hn (List.finRange n) (List.nodup_finRange n) List.mem_finRange
    s hr pVal mask xs hx hm hp

private theorem runBackwardSchedule_aux (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (pVal : ℝ) (mask : Fin n → Bool) (dys : Fin n → ℝ) :
    ∀ (sched : List (Fin n)), sched.Nodup →
      ∀ (s : DistState),
      0 < s.numRanks →
      (∀ j ∈ sched, s.cell (addr `DY j.val) = .of .fp32 (some (dys j))) →
      (∀ j ∈ sched, s.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (mask j)))) →
      s.cell (addr `Cfg 0) = .of .fp32 (some pVal) →
      ∃ sFinal, runBackwardSchedule R n sched s = .ok sFinal ∧
        sFinal.numRanks = s.numRanks ∧
        (∀ j ∈ sched,
          sFinal.cell (addr `DX j.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutVec pVal mask dys j))) ∧
        (∀ a, (∀ j ∈ sched, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro _ s _ _ _ _
    exact ⟨s, rfl, rfl, fun _ h => absurd h (List.not_mem_nil), fun _ _ => rfl⟩
  | cons k ks ih =>
    intro hnodup s hr hdy hm hp
    rcases List.nodup_cons.mp hnodup with ⟨hknot, hnodup_ks⟩
    have hstep := backward_eval R n hn s hr k (dys k) pVal (mask k)
      (hdy k List.mem_cons_self) (hm k List.mem_cons_self) hp
    let s1 := s.putCell (addr `DX k.val)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal (mask k) (dys k))))
    have hdy1 : ∀ j ∈ ks, s1.cell (addr `DY j.val) = .of .fp32 (some (dys j)) := by
      intro j hj
      have hne : addr `DY j.val ≠ addr `DX k.val :=
        addr_ne_of_region `DY `DX DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hdy j (List.mem_cons_of_mem k hj)
    have hm1 : ∀ j ∈ ks, s1.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (mask j))) := by
      intro j hj
      have hne : addr `Mask j.val ≠ addr `DX k.val :=
        addr_ne_of_region `Mask `DX DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hm j (List.mem_cons_of_mem k hj)
    have hp1 : s1.cell (addr `Cfg 0) = .of .fp32 (some pVal) := by
      have hne : addr `Cfg 0 ≠ addr `DX k.val :=
        addr_ne_of_region `Cfg `DX DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hp
    obtain ⟨sFinal, hks, hrank, hdx, hframe⟩ := ih hnodup_ks s1 hr hdy1 hm1 hp1
    refine ⟨sFinal, ?_, hrank, ?_, ?_⟩
    · unfold runBackwardSchedule at hks ⊢
      simp only [List.foldlM_cons, hstep, Bind.bind, Except.bind]
      exact hks
    · intro j hj
      rcases List.mem_cons.mp hj with rfl | hjk
      · rw [hframe (addr `DX j.val) (fun m hm heq =>
            hknot (Fin.ext (congrArg Addr.offset heq) ▸ hm))]
        simp [s1, DistState.putCell, maskDropoutVec]
      · exact hdx j hjk
    · intro a ha
      rw [hframe a (fun m hm => ha m (List.mem_cons_of_mem k hm))]
      have hne : a ≠ addr `DX k.val := ha k List.mem_cons_self
      simp [s1, DistState.putCell, hne]

/-- **Headline (TileLang, Backward, whole-grid / arbitrary CTA schedule).** -/
theorem backward_grid_schedule (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcover : ∀ j : Fin n, j ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks) (pVal : ℝ) (mask : Fin n → Bool) (dys : Fin n → ℝ)
    (hdy : ∀ j : Fin n, s.cell (addr `DY j.val) = .of .fp32 (some (dys j)))
    (hm : ∀ j : Fin n, s.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (mask j))))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    ∃ sFinal, runBackwardSchedule R n sched s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `DX j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutVec pVal mask dys j))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hdx, hframe⟩ :=
    runBackwardSchedule_aux R n hn pVal mask dys sched hnodup s hr
      (fun j _ => hdy j) (fun j _ => hm j) hp
  exact ⟨sFinal, hrun, fun j => hdx j (hcover j), fun a ha => hframe a (fun j _ => ha j)⟩

/-- Canonical 1D whole-grid backward execution over `0..n-1`. -/
theorem backward_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (pVal : ℝ) (mask : Fin n → Bool) (dys : Fin n → ℝ)
    (hdy : ∀ j : Fin n, s.cell (addr `DY j.val) = .of .fp32 (some (dys j)))
    (hm : ∀ j : Fin n, s.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (mask j))))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    ∃ sFinal, runBackwardSchedule R n (List.finRange n) s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `DX j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutVec pVal mask dys j))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) :=
  backward_grid_schedule R n hn (List.finRange n) (List.nodup_finRange n) List.mem_finRange
    s hr pVal mask dys hdy hm hp

private theorem runBackwardShiftedSchedule_aux (R : RoundingModel) (n m : Nat)
    (hn : n + 1 ≤ 2 ^ 31) (hmLen : n + 1 ≤ m)
    (pVal : ℝ) (mask : Nat → Bool) (dys : Fin n → ℝ) :
    ∀ (sched : List (Fin n)), sched.Nodup →
      ∀ (s : DistState),
      0 < s.numRanks →
      (∀ j ∈ sched, s.cell (addr `DY j.val) = .of .fp32 (some (dys j))) →
      (∀ j ∈ sched, s.cell (addr `Mask (j.val + 1)) = .of .fp32 (some (maskFloat (mask (j.val + 1))))) →
      s.cell (addr `Cfg 0) = .of .fp32 (some pVal) →
      ∃ sFinal, runBackwardShiftedSchedule R n m sched s = .ok sFinal ∧
        sFinal.numRanks = s.numRanks ∧
        (∀ j ∈ sched,
          sFinal.cell (addr `DX j.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal (mask (j.val + 1)) (dys j)))) ∧
        (∀ a, (∀ j ∈ sched, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro _ s _ _ _ _
    exact ⟨s, rfl, rfl, fun _ h => absurd h (List.not_mem_nil), fun _ _ => rfl⟩
  | cons k ks ih =>
    intro hnodup s hr hdy hm hp
    rcases List.nodup_cons.mp hnodup with ⟨hknot, hnodup_ks⟩
    have hstep := backwardShifted_eval R n m hn hmLen s hr k (dys k) pVal (mask (k.val + 1))
      (hdy k List.mem_cons_self) (hm k List.mem_cons_self) hp
    let s1 := s.putCell (addr `DX k.val)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal (mask (k.val + 1)) (dys k))))
    have hdy1 : ∀ j ∈ ks, s1.cell (addr `DY j.val) = .of .fp32 (some (dys j)) := by
      intro j hj
      have hne : addr `DY j.val ≠ addr `DX k.val :=
        addr_ne_of_region `DY `DX DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hdy j (List.mem_cons_of_mem k hj)
    have hm1 : ∀ j ∈ ks, s1.cell (addr `Mask (j.val + 1)) = .of .fp32 (some (maskFloat (mask (j.val + 1)))) := by
      intro j hj
      have hne : addr `Mask (j.val + 1) ≠ addr `DX k.val :=
        addr_ne_of_region `Mask `DX DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hm j (List.mem_cons_of_mem k hj)
    have hp1 : s1.cell (addr `Cfg 0) = .of .fp32 (some pVal) := by
      have hne : addr `Cfg 0 ≠ addr `DX k.val :=
        addr_ne_of_region `Cfg `DX DSL.atomicName_toString_ne
      simp only [s1, DistState.putCell, Function.update_of_ne hne]
      exact hp
    obtain ⟨sFinal, hks, hrank, hdx, hframe⟩ := ih hnodup_ks s1 hr hdy1 hm1 hp1
    refine ⟨sFinal, ?_, hrank, ?_, ?_⟩
    · unfold runBackwardShiftedSchedule at hks ⊢
      simp only [List.foldlM_cons, hstep, Bind.bind, Except.bind]
      exact hks
    · intro j hj
      rcases List.mem_cons.mp hj with rfl | hjk
      · rw [hframe (addr `DX j.val) (fun m hm heq =>
            hknot (Fin.ext (congrArg Addr.offset heq) ▸ hm))]
        simp [s1, DistState.putCell]
      · exact hdx j hjk
    · intro a ha
      rw [hframe a (fun m hm => ha m (List.mem_cons_of_mem k hm))]
      have hne : a ≠ addr `DX k.val := ha k List.mem_cons_self
      simp [s1, DistState.putCell, hne]

/-- Whole-grid execution of the shifted-mask negative control `dropout_backward_shifted`. -/
theorem backwardShifted_grid_schedule (R : RoundingModel) (n m : Nat)
    (hn : n + 1 ≤ 2 ^ 31) (hmLen : n + 1 ≤ m)
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcover : ∀ j : Fin n, j ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks) (pVal : ℝ) (mask : Nat → Bool) (dys : Fin n → ℝ)
    (hdy : ∀ j : Fin n, s.cell (addr `DY j.val) = .of .fp32 (some (dys j)))
    (hm : ∀ j : Fin n, s.cell (addr `Mask (j.val + 1)) = .of .fp32 (some (maskFloat (mask (j.val + 1)))))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    ∃ sFinal, runBackwardShiftedSchedule R n m sched s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `DX j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal (mask (j.val + 1)) (dys j)))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hdx, hframe⟩ :=
    runBackwardShiftedSchedule_aux R n m hn hmLen pVal mask dys sched hnodup s hr
      (fun j _ => hdy j) (fun j _ => hm j) hp
  exact ⟨sFinal, hrun, fun j => hdx j (hcover j), fun a ha => hframe a (fun j _ => ha j)⟩

/-- Canonical 1D whole-grid execution of `dropout_backward_shifted`. -/
theorem backwardShifted_grid (R : RoundingModel) (n m : Nat)
    (hn : n + 1 ≤ 2 ^ 31) (hmLen : n + 1 ≤ m)
    (s : DistState) (hr : 0 < s.numRanks) (pVal : ℝ) (mask : Nat → Bool) (dys : Fin n → ℝ)
    (hdy : ∀ j : Fin n, s.cell (addr `DY j.val) = .of .fp32 (some (dys j)))
    (hm : ∀ j : Fin n, s.cell (addr `Mask (j.val + 1)) = .of .fp32 (some (maskFloat (mask (j.val + 1)))))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some pVal)) :
    ∃ sFinal, runBackwardShiftedSchedule R n m (List.finRange n) s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `DX j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskDropoutCell pVal (mask (j.val + 1)) (dys j)))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) :=
  backwardShifted_grid_schedule R n m hn hmLen (List.finRange n) (List.nodup_finRange n)
    List.mem_finRange s hr pVal mask dys hdy hm hp

/-! ### Specialization to Triton's deterministic Philox4x32-10 keep mask (`Spec.lean`) -/

/-- When `Mask` carries Triton's deterministic Philox4x32-10 keep mask
`keepMask p seed`, TileLang `dropout_forward` computes `Spec.forward p seed xs`
across any duplicate-free covering CTA schedule and preserves every exterior cell. -/
theorem forward_grid_philox_spec (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcover : ∀ j : Fin n, j ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks) (p : ℝ) (seed : Int) (xs : Fin n → ℝ)
    (hx : ∀ j : Fin n, s.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hm : ∀ j : Fin n, s.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (keepMask p seed j.val))))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some p)) :
    ∃ sFinal, runForwardSchedule R n sched s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `Out j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (forward p seed xs j))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `Out j.val) → sFinal.cell a = s.cell a) :=
  forward_grid_schedule R n hn sched hnodup hcover s hr p (fun j => keepMask p seed j.val) xs hx hm hp

/-- When `Mask` carries Triton's deterministic Philox4x32-10 keep mask
`keepMask p seed`, TileLang `dropout_backward` computes `Spec.backward p seed dys`
(= `dys j * deriv (forwardCell p seed j) (xs j)`) across any duplicate-free
covering CTA schedule and preserves every exterior cell. -/
theorem backward_grid_philox_spec (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcover : ∀ j : Fin n, j ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks) (p : ℝ) (seed : Int) (xs dys : Fin n → ℝ)
    (hdy : ∀ j : Fin n, s.cell (addr `DY j.val) = .of .fp32 (some (dys j)))
    (hm : ∀ j : Fin n, s.cell (addr `Mask j.val) = .of .fp32 (some (maskFloat (keepMask p seed j.val))))
    (hp : s.cell (addr `Cfg 0) = .of .fp32 (some p)) :
    ∃ sFinal, runBackwardSchedule R n sched s = .ok sFinal ∧
      (∀ j : Fin n, sFinal.cell (addr `DX j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward p seed dys j))) ∧
      (∀ j : Fin n, sFinal.cell (addr `DX j.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some (dys j * deriv (forwardCell p seed j.val) (xs j)))) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `DX j.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, hdx, hframe⟩ :=
    backward_grid_schedule R n hn sched hnodup hcover s hr p (fun j => keepMask p seed j.val) dys
      hdy hm hp
  refine ⟨sFinal, hrun, hdx, fun j => ?_, hframe⟩
  rw [hdx j]
  exact congrArg (fun r => Expr.storeCell R (.global 0) .fp32 .fp32 (some r))
    (backwardCell_eq_deriv p seed j.val (xs j) (dys j))

/-! ### Cross-frontend equivalence (`Triton ≡ TileLang` given the same mask) -/

private theorem storeCell_triv_fp32 (x : ℝ) :
    Expr.storeCell RoundingModel.triv (.global 0) .fp32 .fp32 (some x) =
      MemCell.of .fp32 (some x) := rfl

/-- **Cross-frontend forward equivalence (arbitrary `RoundingModel R`).**
For any `n`, `numBlocks`, power-of-two `B` (`ArangeSizeDomain B`) covering `n`
(`n ≤ numBlocks * B ≤ 2^31`), any `p : ℝ`, any valid Triton `seed`, any input
`xs : Fin n → ℝ`, and any duplicate-free covering TileLang CTA schedule `sched`:
when TileLang receives the same keep mask `keepMask p (Source.seedInt seed)` in `Mask`
and `p` in `Cfg[0]`, an ordinary Triton grid launch exists and for EVERY completed
ordinary Triton grid launch `sFinalTr`, the TileLang forward grid run succeeds with
`sFinalTl` whose `Out[i]` equals `Expr.storeCell R (.global 0) .fp32 .fp32` applied
to Triton's exact output `sFinalTr.readMemValue .real out_ptr i.val`. -/
theorem triton_tilelang_forward_equiv
    (R : RoundingModel)
    (x_ptr out_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Triton.Source.seedValid seed)
    (xs : Fin n → ℝ)
    (sTr : BlockState)
    (hxTr : ∀ i : Fin n, sTr.readMemValue .real x_ptr i.val = some (xs i))
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcoverTl : ∀ i : Fin n, i ∈ sched)
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hxTl : ∀ i : Fin n, sTl.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hmTl : ∀ i : Fin n, sTl.cell (addr `Mask i.val) =
      .of .fp32 (some (maskFloat (keepMask p (Triton.Source.seedInt seed) i.val))))
    (hpTl : sTl.cell (addr `Cfg 0) = .of .fp32 (some p)) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr sFinalTr →
      ∃ sFinalTl, runForwardSchedule R n sched sTl = .ok sFinalTl ∧
        ∀ i : Fin n,
          sFinalTr.readMemValue .real out_ptr i.val =
            some (forward p (Triton.Source.seedInt seed) xs i) ∧
          sFinalTl.cell (addr `Out i.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (sFinalTr.readMemValue .real out_ptr i.val) := by
  have hn31 : n ≤ 2 ^ 31 := le_trans hCover hBound
  obtain ⟨hexTr, hallTr⟩ :=
    Triton.forward_grid x_ptr out_ptr n numBlocks B hBlock hCover hBound p seed hSeed sTr xs hxTr
  obtain ⟨sFinalTl, hRunTl, hOutTl, _⟩ :=
    forward_grid_philox_spec R n hn31 sched hnodup hcoverTl sTl hrTl
      p (Triton.Source.seedInt seed) xs hxTl hmTl hpTl
  refine ⟨hexTr, fun sFinalTr hLaunch => ⟨sFinalTl, hRunTl, fun i => ?_⟩⟩
  have hTr := (hallTr sFinalTr hLaunch).2.1 i
  refine ⟨hTr, ?_⟩
  rw [hTr]
  exact hOutTl i

/-- **Cross-frontend forward equivalence (exact cell-for-cell under `RoundingModel.triv`).**
Every completed Triton `GridLaunchedOrdinary` run and the TileLang `dropout_forward`
grid run under `RoundingModel.triv` agree identically on every element `0..n-1`:
`sFinalTl.cell (addr `Out i.val) = .of .fp32 (sFinalTr.readMemValue .real out_ptr i.val)`. -/
theorem triton_tilelang_forward_equiv_exact
    (x_ptr out_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Triton.Source.seedValid seed)
    (xs : Fin n → ℝ)
    (sTr : BlockState)
    (hxTr : ∀ i : Fin n, sTr.readMemValue .real x_ptr i.val = some (xs i))
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcoverTl : ∀ i : Fin n, i ∈ sched)
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hxTl : ∀ i : Fin n, sTl.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hmTl : ∀ i : Fin n, sTl.cell (addr `Mask i.val) =
      .of .fp32 (some (maskFloat (keepMask p (Triton.Source.seedInt seed) i.val))))
    (hpTl : sTl.cell (addr `Cfg 0) = .of .fp32 (some p)) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr sFinalTr →
      ∃ sFinalTl, runForwardSchedule RoundingModel.triv n sched sTl = .ok sFinalTl ∧
        ∀ i : Fin n,
          sFinalTr.readMemValue .real out_ptr i.val =
            some (forward p (Triton.Source.seedInt seed) xs i) ∧
          sFinalTl.cell (addr `Out i.val) =
            .of .fp32 (sFinalTr.readMemValue .real out_ptr i.val) := by
  obtain ⟨hex, hall⟩ :=
    triton_tilelang_forward_equiv RoundingModel.triv x_ptr out_ptr n numBlocks B hBlock hCover
      hBound p seed hSeed xs sTr hxTr sched hnodup hcoverTl sTl hrTl hxTl hmTl hpTl
  refine ⟨hex, fun sFinalTr hLaunch => ?_⟩
  obtain ⟨sFinalTl, hRunTl, hEq⟩ := hall sFinalTr hLaunch
  refine ⟨sFinalTl, hRunTl, fun i => ?_⟩
  obtain ⟨hTr, hTl⟩ := hEq i
  refine ⟨hTr, ?_⟩
  rw [hTr] at hTl ⊢
  rw [storeCell_triv_fp32] at hTl
  exact hTl

/-- **Cross-frontend backward equivalence (arbitrary `RoundingModel R`).**
Given the same keep mask `keepMask p (Source.seedInt seed)`, Triton's
`dropout_backward_kernel` and TileLang's `dropout_backward` agree on every lane
`0..n-1` (up to `Expr.storeCell R`) and match the exact partial derivative of
`Spec.forwardCell`. -/
theorem triton_tilelang_backward_equiv
    (R : RoundingModel)
    (dy_ptr dx_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Triton.Source.seedValid seed)
    (xs dys : Fin n → ℝ)
    (sTr : BlockState)
    (hdyTr : ∀ i : Fin n, sTr.readMemValue .real dy_ptr i.val = some (dys i))
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcoverTl : ∀ i : Fin n, i ∈ sched)
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hdyTl : ∀ i : Fin n, sTl.cell (addr `DY i.val) = .of .fp32 (some (dys i)))
    (hmTl : ∀ i : Fin n, sTl.cell (addr `Mask i.val) =
      .of .fp32 (some (maskFloat (keepMask p (Triton.Source.seedInt seed) i.val))))
    (hpTl : sTl.cell (addr `Cfg 0) = .of .fp32 (some p)) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr sFinalTr →
      ∃ sFinalTl, runBackwardSchedule R n sched sTl = .ok sFinalTl ∧
        ∀ i : Fin n,
          sFinalTr.readMemValue .real dx_ptr i.val =
            some (backward p (Triton.Source.seedInt seed) dys i) ∧
          sFinalTl.cell (addr `DX i.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (sFinalTr.readMemValue .real dx_ptr i.val) ∧
          sFinalTl.cell (addr `DX i.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (some (dys i * deriv (forwardCell p (Triton.Source.seedInt seed) i.val) (xs i))) := by
  have hn31 : n ≤ 2 ^ 31 := le_trans hCover hBound
  obtain ⟨hexTr, hallTr⟩ :=
    Triton.backward_grid dy_ptr dx_ptr n numBlocks B hBlock hCover hBound p seed hSeed sTr dys hdyTr
  obtain ⟨sFinalTl, hRunTl, hDxTl, hDerivTl, _⟩ :=
    backward_grid_philox_spec R n hn31 sched hnodup hcoverTl sTl hrTl
      p (Triton.Source.seedInt seed) xs dys hdyTl hmTl hpTl
  refine ⟨hexTr, fun sFinalTr hLaunch => ⟨sFinalTl, hRunTl, fun i => ?_⟩⟩
  have hTr := (hallTr sFinalTr hLaunch).2.1 i
  refine ⟨hTr, ?_, hDerivTl i⟩
  rw [hTr]
  exact hDxTl i

/-- **Cross-frontend backward equivalence (exact cell-for-cell under `RoundingModel.triv`).** -/
theorem triton_tilelang_backward_equiv_exact
    (dy_ptr dx_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Triton.Source.seedValid seed)
    (xs dys : Fin n → ℝ)
    (sTr : BlockState)
    (hdyTr : ∀ i : Fin n, sTr.readMemValue .real dy_ptr i.val = some (dys i))
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcoverTl : ∀ i : Fin n, i ∈ sched)
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hdyTl : ∀ i : Fin n, sTl.cell (addr `DY i.val) = .of .fp32 (some (dys i)))
    (hmTl : ∀ i : Fin n, sTl.cell (addr `Mask i.val) =
      .of .fp32 (some (maskFloat (keepMask p (Triton.Source.seedInt seed) i.val))))
    (hpTl : sTl.cell (addr `Cfg 0) = .of .fp32 (some p)) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr sFinalTr →
      ∃ sFinalTl, runBackwardSchedule RoundingModel.triv n sched sTl = .ok sFinalTl ∧
        ∀ i : Fin n,
          sFinalTr.readMemValue .real dx_ptr i.val =
            some (backward p (Triton.Source.seedInt seed) dys i) ∧
          sFinalTl.cell (addr `DX i.val) =
            .of .fp32 (sFinalTr.readMemValue .real dx_ptr i.val) ∧
          sFinalTl.cell (addr `DX i.val) =
            .of .fp32 (some (dys i * deriv (forwardCell p (Triton.Source.seedInt seed) i.val) (xs i))) := by
  obtain ⟨hex, hall⟩ :=
    triton_tilelang_backward_equiv RoundingModel.triv dy_ptr dx_ptr n numBlocks B hBlock hCover
      hBound p seed hSeed xs dys sTr hdyTr sched hnodup hcoverTl sTl hrTl hdyTl hmTl hpTl
  refine ⟨hex, fun sFinalTr hLaunch => ?_⟩
  obtain ⟨sFinalTl, hRunTl, hEq⟩ := hall sFinalTr hLaunch
  refine ⟨sFinalTl, hRunTl, fun i => ?_⟩
  obtain ⟨hTr, hTl, hDeriv⟩ := hEq i
  refine ⟨hTr, ?_, ?_⟩
  · rw [hTr] at hTl ⊢
    rw [storeCell_triv_fp32] at hTl
    exact hTl
  · rw [storeCell_triv_fp32] at hDeriv
    exact hDeriv

private theorem gridCount_covers (n B : Nat) (hB : 0 < B) :
    n ≤ Triton.Source.gridCount n B * B := by
  unfold Triton.Source.gridCount
  have h := Nat.div_add_mod (n + B - 1) B
  have hmod : (n + B - 1) % B < B := Nat.mod_lt _ hB
  rw [Nat.mul_comm] at h
  omega

/-- Canonical host-grid (`cdiv(n, B)` × `List.finRange n`) forward equivalence. -/
theorem triton_tilelang_forward_equiv_cdiv
    (x_ptr out_ptr : RegionName)
    (n B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hBound : Triton.Source.gridCount n B * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Triton.Source.seedValid seed)
    (xs : Fin n → ℝ)
    (sTr : BlockState)
    (hxTr : ∀ i : Fin n, sTr.readMemValue .real x_ptr i.val = some (xs i))
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hxTl : ∀ i : Fin n, sTl.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hmTl : ∀ i : Fin n, sTl.cell (addr `Mask i.val) =
      .of .fp32 (some (maskFloat (keepMask p (Triton.Source.seedInt seed) i.val))))
    (hpTl : sTl.cell (addr `Cfg 0) = .of .fp32 (some p)) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[Triton.Source.gridCount n B]⟩ sTr finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[Triton.Source.gridCount n B]⟩ sTr sFinalTr →
      ∃ sFinalTl, runForwardSchedule RoundingModel.triv n (List.finRange n) sTl = .ok sFinalTl ∧
        ∀ i : Fin n,
          sFinalTr.readMemValue .real out_ptr i.val =
            some (forward p (Triton.Source.seedInt seed) xs i) ∧
          sFinalTl.cell (addr `Out i.val) =
            .of .fp32 (sFinalTr.readMemValue .real out_ptr i.val) :=
  triton_tilelang_forward_equiv_exact x_ptr out_ptr n (Triton.Source.gridCount n B) B hBlock
    (gridCount_covers n B hBlock.1) hBound p seed hSeed xs sTr hxTr
    (List.finRange n) (List.nodup_finRange n) List.mem_finRange sTl hrTl hxTl hmTl hpTl

/-- Canonical host-grid (`cdiv(n, B)` × `List.finRange n`) backward equivalence. -/
theorem triton_tilelang_backward_equiv_cdiv
    (dy_ptr dx_ptr : RegionName)
    (n B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hBound : Triton.Source.gridCount n B * B ≤ 2 ^ 31)
    (p : ℝ) (seed : IntegerArgument) (hSeed : Triton.Source.seedValid seed)
    (xs dys : Fin n → ℝ)
    (sTr : BlockState)
    (hdyTr : ∀ i : Fin n, sTr.readMemValue .real dy_ptr i.val = some (dys i))
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hdyTl : ∀ i : Fin n, sTl.cell (addr `DY i.val) = .of .fp32 (some (dys i)))
    (hmTl : ∀ i : Fin n, sTl.cell (addr `Mask i.val) =
      .of .fp32 (some (maskFloat (keepMask p (Triton.Source.seedInt seed) i.val))))
    (hpTl : sTl.cell (addr `Cfg 0) = .of .fp32 (some p)) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[Triton.Source.gridCount n B]⟩ sTr finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[Triton.Source.gridCount n B]⟩ sTr sFinalTr →
      ∃ sFinalTl, runBackwardSchedule RoundingModel.triv n (List.finRange n) sTl = .ok sFinalTl ∧
        ∀ i : Fin n,
          sFinalTr.readMemValue .real dx_ptr i.val =
            some (backward p (Triton.Source.seedInt seed) dys i) ∧
          sFinalTl.cell (addr `DX i.val) =
            .of .fp32 (sFinalTr.readMemValue .real dx_ptr i.val) ∧
          sFinalTl.cell (addr `DX i.val) =
            .of .fp32 (some (dys i * deriv (forwardCell p (Triton.Source.seedInt seed) i.val) (xs i))) :=
  triton_tilelang_backward_equiv_exact dy_ptr dx_ptr n (Triton.Source.gridCount n B) B hBlock
    (gridCount_covers n B hBlock.1) hBound p seed hSeed xs dys sTr hdyTr
    (List.finRange n) (List.nodup_finRange n) List.mem_finRange sTl hrTl hdyTl hmTl hpTl

/-! ### Negative controls (shifted mask & inverted mask) -/

private theorem memCell_fp32_inj {a b : ℝ}
    (h : MemCell.of .fp32 (some a) = MemCell.of .fp32 (some b)) : a = b := by
  have hread := congrArg (fun c => c.readAs .fp32) h
  simp only [MemCell.readAs, MemCell.of] at hread
  exact Option.some.inj (Option.some.inj hread)

/-- **Negative control 1 (shifted mask `Mask[i + 1]`):**
Executing `dropout_backward_shifted` (`Mask[i + 1]`) on `Mask[0..n]` carrying
`keepMask p (Source.seedInt seed)` strictly disagrees with `Spec.backward` AND
breaks `Triton ≡ TileLang` equivalence (under `RoundingModel.triv`) at every
index `i : Fin n` where `keepMask p seed i ≠ keepMask p seed (i + 1)` and
`dys i ≠ 0` (`p < 1`). -/
theorem backwardShifted_breaks_triton_tilelang_equiv
    (dy_ptr dx_ptr : RegionName)
    (n m numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (hnShift : n + 1 ≤ 2 ^ 31) (hmLen : n + 1 ≤ m)
    (p : ℝ) (hp_lt : p < 1) (seed : IntegerArgument) (hSeed : Triton.Source.seedValid seed)
    (dys : Fin n → ℝ)
    (sTr : BlockState)
    (hdyTr : ∀ j : Fin n, sTr.readMemValue .real dy_ptr j.val = some (dys j))
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcoverTl : ∀ j : Fin n, j ∈ sched)
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hdyTl : ∀ j : Fin n, sTl.cell (addr `DY j.val) = .of .fp32 (some (dys j)))
    (hmTl : ∀ j : Fin n, sTl.cell (addr `Mask (j.val + 1)) =
      .of .fp32 (some (maskFloat (keepMask p (Triton.Source.seedInt seed) (j.val + 1)))))
    (hpTl : sTl.cell (addr `Cfg 0) = .of .fp32 (some p))
    (i : Fin n) (hdy_ne : dys i ≠ 0)
    (hMaskNe : keepMask p (Triton.Source.seedInt seed) i.val ≠
      keepMask p (Triton.Source.seedInt seed) (i.val + 1)) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.backwardKernel dy_ptr dx_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr sFinalTr →
      ∃ sFinalTl, runBackwardShiftedSchedule RoundingModel.triv n m sched sTl = .ok sFinalTl ∧
        sFinalTl.cell (addr `DX i.val) ≠
          .of .fp32 (some (backward p (Triton.Source.seedInt seed) dys i)) ∧
        sFinalTl.cell (addr `DX i.val) ≠
          .of .fp32 (sFinalTr.readMemValue .real dx_ptr i.val) := by
  obtain ⟨hexTr, hallTr⟩ :=
    Triton.backward_grid dy_ptr dx_ptr n numBlocks B hBlock hCover hBound p seed hSeed sTr dys hdyTr
  obtain ⟨sFinalTl, hRunTl, hDxTl, _⟩ :=
    backwardShifted_grid_schedule RoundingModel.triv n m hnShift hmLen sched hnodup hcoverTl
      sTl hrTl p (keepMask p (Triton.Source.seedInt seed)) dys hdyTl hmTl hpTl
  refine ⟨hexTr, fun sFinalTr hLaunch => ⟨sFinalTl, hRunTl, ?_, ?_⟩⟩
  · have hcell := hDxTl i
    rw [storeCell_triv_fp32] at hcell
    rw [hcell]
    intro heq
    exact shifted_backward_disagrees_of_mask_ne p hp_lt (Triton.Source.seedInt seed) dys i
      hdy_ne hMaskNe (memCell_fp32_inj heq)
  · have hTr := (hallTr sFinalTr hLaunch).2.1 i
    have hcell := hDxTl i
    rw [storeCell_triv_fp32] at hcell
    rw [hTr, hcell]
    intro heq
    exact shifted_backward_disagrees_of_mask_ne p hp_lt (Triton.Source.seedInt seed) dys i
      hdy_ne hMaskNe (memCell_fp32_inj heq)

/-- **Negative control 2 (mismatched / inverted mask):**
Supplying the inverted mask `!(keepMask p seed i)` to TileLang `dropout_forward`
strictly disagrees with `Spec.forward` AND breaks `Triton ≡ TileLang` equivalence
at every index `i : Fin n` where `xs i ≠ 0` and `p < 1`. -/
theorem invertedMask_breaks_triton_tilelang_equiv
    (x_ptr out_ptr : RegionName)
    (n numBlocks B : Nat) (hBlock : Random.ArangeSizeDomain B)
    (hCover : n ≤ numBlocks * B) (hBound : numBlocks * B ≤ 2 ^ 31)
    (p : ℝ) (hp_lt : p < 1) (seed : IntegerArgument) (hSeed : Triton.Source.seedValid seed)
    (xs : Fin n → ℝ)
    (sTr : BlockState)
    (hxTr : ∀ j : Fin n, sTr.readMemValue .real x_ptr j.val = some (xs j))
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcoverTl : ∀ j : Fin n, j ∈ sched)
    (sTl : DistState) (hrTl : 0 < sTl.numRanks)
    (hxTl : ∀ j : Fin n, sTl.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hmTl : ∀ j : Fin n, sTl.cell (addr `Mask j.val) =
      .of .fp32 (some (maskFloat (!(keepMask p (Triton.Source.seedInt seed) j.val)))))
    (hpTl : sTl.cell (addr `Cfg 0) = .of .fp32 (some p))
    (i : Fin n) (hx_ne : xs i ≠ 0) :
    (∃ finalTr, Nonempty (Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr finalTr)) ∧
    ∀ sFinalTr, Kernel.GridLaunchedOrdinary
        (Triton.Source.forwardKernel x_ptr out_ptr n p seed B hBlock).toAlgKernel
        ⟨[numBlocks]⟩ sTr sFinalTr →
      ∃ sFinalTl, runForwardSchedule RoundingModel.triv n sched sTl = .ok sFinalTl ∧
        sFinalTl.cell (addr `Out i.val) ≠
          .of .fp32 (some (forward p (Triton.Source.seedInt seed) xs i)) ∧
        sFinalTl.cell (addr `Out i.val) ≠
          .of .fp32 (sFinalTr.readMemValue .real out_ptr i.val) := by
  have hn31 : n ≤ 2 ^ 31 := le_trans hCover hBound
  obtain ⟨hexTr, hallTr⟩ :=
    Triton.forward_grid x_ptr out_ptr n numBlocks B hBlock hCover hBound p seed hSeed sTr xs hxTr
  obtain ⟨sFinalTl, hRunTl, hOutTl, _⟩ :=
    forward_grid_schedule RoundingModel.triv n hn31 sched hnodup hcoverTl sTl hrTl p
      (fun j => !(keepMask p (Triton.Source.seedInt seed) j.val)) xs hxTl hmTl hpTl
  have hne_val : maskDropoutCell p (!(keepMask p (Triton.Source.seedInt seed) i.val)) (xs i) ≠
      forward p (Triton.Source.seedInt seed) xs i := by
    have hden : 1 - p ≠ 0 := sub_ne_zero.mpr (ne_of_gt hp_lt)
    have hdiv : xs i / (1 - p) ≠ 0 := div_ne_zero hx_ne hden
    unfold maskDropoutCell forward forwardCell
    cases keepMask p (Triton.Source.seedInt seed) i.val
    · simpa using hdiv
    · simpa using hdiv.symm
  refine ⟨hexTr, fun sFinalTr hLaunch => ⟨sFinalTl, hRunTl, ?_, ?_⟩⟩
  · have hcell := hOutTl i
    rw [storeCell_triv_fp32] at hcell
    rw [hcell]
    intro heq
    exact hne_val (memCell_fp32_inj heq)
  · have hTr := (hallTr sFinalTr hLaunch).2.1 i
    have hcell := hOutTl i
    rw [storeCell_triv_fp32] at hcell
    rw [hTr, hcell]
    intro heq
    exact hne_val (memCell_fp32_inj heq)

#axiomsClean forwardKernel_bind
#axiomsClean backwardKernel_bind
#axiomsClean backwardShiftedKernel_bind
#axiomsClean forwardBound_accepted
#axiomsClean backwardBound_accepted
#axiomsClean backwardShiftedBound_accepted
#axiomsClean forwardBound_fastMath
#axiomsClean backwardBound_fastMath
#axiomsClean backwardShiftedBound_fastMath
#axiomsClean forward_eval_real
#axiomsClean forward_eval
#axiomsClean backward_eval_real
#axiomsClean backward_eval
#axiomsClean backwardShifted_eval
#axiomsClean forward_grid_schedule
#axiomsClean forward_grid
#axiomsClean backward_grid_schedule
#axiomsClean backward_grid
#axiomsClean backwardShifted_grid_schedule
#axiomsClean backwardShifted_grid
#axiomsClean forward_grid_philox_spec
#axiomsClean backward_grid_philox_spec
#axiomsClean triton_tilelang_forward_equiv
#axiomsClean triton_tilelang_forward_equiv_exact
#axiomsClean triton_tilelang_backward_equiv
#axiomsClean triton_tilelang_backward_equiv_exact
#axiomsClean triton_tilelang_forward_equiv_cdiv
#axiomsClean triton_tilelang_backward_equiv_cdiv
#axiomsClean backwardShifted_breaks_triton_tilelang_equiv
#axiomsClean invertedMask_breaks_triton_tilelang_equiv

#print_trust_assumptions forward_eval
#print_trust_assumptions backward_eval
#print_trust_assumptions backwardShifted_eval
#print_trust_assumptions forward_grid_schedule
#print_trust_assumptions backward_grid_schedule
#print_trust_assumptions forward_grid_philox_spec
#print_trust_assumptions backward_grid_philox_spec
#print_trust_assumptions triton_tilelang_forward_equiv
#print_trust_assumptions triton_tilelang_forward_equiv_exact
#print_trust_assumptions triton_tilelang_backward_equiv
#print_trust_assumptions triton_tilelang_backward_equiv_exact
#print_trust_assumptions backwardShifted_breaks_triton_tilelang_equiv
#print_trust_assumptions invertedMask_breaks_triton_tilelang_equiv

end
end VeriTile.Bench.NanoGPT.Dropout.TileLang
