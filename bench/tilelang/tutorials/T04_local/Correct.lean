import bench.tilelang.tutorials.T04_local.Kernels
import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.Exec.Cta
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.GroupTheory.Perm.Basic

/-! Exact TileLang correctness proofs and negative controls for T04 single-GPU local kernels
K5 (`ceil_div_kernel`), K7 (`gather_index_kernel`), K8 (`quant_kernel`), and K9 (`dequant_kernel`)
(#2587).

- **K5 (`ceil_div_kernel`)**: exact signed int32 CTA and arbitrary `Nodup` covering-schedule
  whole-grid correctness via `Program.evalExprThread` (`floats := none`, pure integer layer),
  plus negative control `k5_ceil_div_neg_off_by_one_disagrees` (`(a + b) // b` overcounts by 1
  whenever `b ∣ a`). No floating-point claim.
- **K7 (`gather_index_kernel`)**: exact signed int32 CTA and arbitrary `Nodup` covering-schedule
  whole-grid correctness via `Program.execCta` (`VeriTile.TileLang.Exec.prepare` + `execStmts`),
  matching the host sort specification `k7GatherIndexSpec` (proved definitionally equal to
  `bench/dist/tutorials/T04/Proofs/LocalHelpers.lean`'s `gatherIndexSpec` by
  `Check.lean::k7GatherIndexSpec_eq_tritonDist`), plus negative controls
  `k7_gather_index_neg_drop_row_start_disagrees` (on a widened output buffer `rowEnd ≤ outLen`; in
  the kernel's own `outLen = rowEnd - rowStart` geometry that control writes out of bounds) and
  `k7_gather_index_neg_no_topk_div_disagrees`.
  No floating-point claim.
- **K8 (`quant_kernel`)**: repaired 2-D groupwise absmax quantizer CTA (`k8_quant_cta`,
  `k8_quant_cta_oob_row_preserves_global`) and arbitrary `Nodup` covering-schedule whole-grid
  correctness (`k8_quant_grid`, `k8_quant_grid_triv`) restricted to `0 < fp8Gsize` and
  `numGroups * fp8Gsize = n` (`N % FP8_GSIZE = 0`), via `Program.execCta` using signed A5.2
  `T.copy` (`BF16 -> FP32` fragment) and signed A5.5 `T.clear` / `T.reduce_absmax` in exact
  reals (`ℝ`) with abstract cast/store rounding (`RoundingModel`), preserving all guard rows
  `m ≤ row < scaleRows` and all exterior global cells; plus negative controls
  `k8_quant_neg_drop_scale_row_guard_oob_fails` (OOB error when `scaleRows = m`),
  `k8_quant_neg_drop_scale_row_guard_clobbers_guard` (clobbers guard sentinel with `0` when
  `gridM ≤ scaleRows`, mirroring T04's unrepaired `scale_mask` omission), and
  `k8_quant_neg_no_fp8_max_inv_disagrees` (omitting `* (1 / 448)` disagrees on both `OutScale`
  and `Out`). Exact reals / dtype-erased; no claim about IEEE-754/BF16/FP8 E4M3 rounding,
  clamping, subnormals, or all-zero group `0 / 0` NaN behavior (`ℝ` division by `0` yields `0`).
- **K9 (`dequant_kernel`)**: 2-D CTA and arbitrary `Nodup` covering-schedule whole-grid
  correctness restricted to `numGroups * fp8Gsize = n` (`N % FP8_GSIZE = 0`, matching Tutorial 04's
  non-partial-tail regime; when `N % FP8_GSIZE != 0` the tutorial masks tail scales to `0` while
  this port indexes `Scales[m, n // FP8_GSIZE]` directly) via `Program.evalFloatThread R` in exact
  reals (`ℝ`) with abstract store rounding
  `Expr.storeCell R (.global 0) .bf16 .fp32`, plus negative controls
  `k9_dequant_neg_wrong_group_disagrees` and `k9_dequant_neg_no_scale_disagrees`.
  Exact reals / dtype-erased; no floating-point claim about IEEE-754/BF16 or FP8 bit-decoding. -/
namespace VeriTile.Bench.TileLang.Tutorials.T04Local
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton

noncomputable section
set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def addr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

private def vecView (n : Lean.Name) (len : Nat) (dt : TileDType) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨len, 1⟩], dtype := dt }

private def matView (n : Lean.Name) (rows cols : Nat) (dt : TileDType) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨rows, cols⟩, ⟨cols, 1⟩], dtype := dt }

private theorem addr_ne_of_offset_any {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : o1 ≠ o2) : addr r1 o1 ≠ addr r2 o2 := fun heq => h (congrArg Addr.offset heq)

private theorem addr_ne_of_reg {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : r1.toString ≠ r2.toString) : addr r1 o1 ≠ addr r2 o2 :=
  fun heq => h (congrArg (fun a => a.region.name) heq)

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

private theorem forIn_pair_except {α β : Type} (a b : α) (init : β)
    (f : α → β → Except String (ForInStep β)) :
    (forIn [a, b] init f : Except String β) = (do
      match ← f a init with
      | .done x => pure x
      | .yield x =>
        match ← f b x with
        | .done y => pure y
        | .yield y => pure y) := by
  change List.forIn' [a, b] init (fun x _ acc => f x acc) = _
  unfold List.forIn' List.forIn'.loop
  cases h1 : f a init with
  | error e => simp [Bind.bind, Except.bind]
  | ok s1 =>
    cases s1 with
    | done x => simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
    | yield x =>
      simp only [Bind.bind, Except.bind]
      unfold List.forIn'.loop
      cases h2 : f b x with
      | error e => simp [Bind.bind, Except.bind]
      | ok s2 =>
        cases s2 with
        | done y => simp [Bind.bind, Except.bind, Pure.pure, Except.pure]
        | yield y => simp [List.forIn'.loop, Bind.bind, Except.bind, Pure.pure, Except.pure]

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

private theorem region_select_2d (base : Addr) (rows cols r c : Nat) (dtype : TileDType)
    (hr : r < rows) (hc : c < cols) :
    Expr.Region.select { base := base, axes := [⟨rows, cols⟩, ⟨cols, 1⟩], dtype := dtype }
      [.point (r : Int), .point (c : Int)] =
      .ok { base := { base with offset := base.offset + r * cols + c }, axes := [], dtype := dtype } := by
  unfold Expr.Region.select
  have hr0 : (0 : Int) ≤ (r : Int) := Int.natCast_nonneg r
  have hrlt : (r : Int) < (rows : Int) := Int.ofNat_lt.mpr hr
  have hc0 : (0 : Int) ≤ (c : Int) := Int.natCast_nonneg c
  have hclt : (c : Int) < (cols : Int) := Int.ofNat_lt.mpr hc
  simp [List.zip, List.zipWith, hr0, hrlt, hc0, hclt, Int.toNat_natCast,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.narrow from VeriTile.TileLang.DSL.Expr in
private theorem narrow_of_nat_lt {v : Nat} (hv : v < 2 ^ 31) :
    Expr.narrow (v : Int) = (v : Int) := by
  unfold Expr.narrow
  rw [Int32.toInt_ofInt]
  have hsize : (Int32.size : Int) = 2 ^ 32 := by decide
  exact Int.bmod_eq_of_le_mul_two (by omega) (by omega)

open private Expr.int32 from VeriTile.TileLang.DSL.Expr in
private theorem int32_of_nat_lt {v : Nat} (hv : v < 2 ^ 31) :
    Expr.int32 (v : Int) = .ok (.integer (v : Int)) := by
  unfold Expr.int32
  have hlt : v < 2147483648 := hv
  simp [hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.signed from VeriTile.TileLang.DSL.Expr in
private theorem signed_false_of_nat_lt {v : Nat} (hv : v < 2 ^ 31) :
    Expr.signed false (v : Int) = .ok (.integer (v : Int)) := by
  change (if false = true then _ else _) = _
  rw [if_neg Bool.false_ne_true]
  exact int32_of_nat_lt hv

/-! ## K5: `ceil_div_kernel` exact int32 correctness & negative control -/

/-- Plain Lean specification of K5 (`T04:78-79`): `(a + b - 1) / b` on natural numbers (`0 < b`). -/
def k5CeilDivSpec (a b : Nat) : Nat := (a + b - 1) / b

/-- Execute a 1-D integer `Program` along a CTA schedule `sched` via `Program.evalExprThread`. -/
def runScheduleExpr {n : Nat} (p : Program) (sched : List (Fin n)) (s : DistState) :
    Except String DistState :=
  sched.foldlM (fun st i => p.evalExprThread ⟨0, [i.val]⟩ 0 st) s

private def k5Frame (n idx : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer idx), (`A, vecView `A n .int), (`B, vecView `B n .int),
              (`Out, vecView `Out n .int)]
    fixed := [`A, `B, `Out, `i]
    floats := none }

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem k5CeilDivBound_allocations (n : Nat) :
    (k5CeilDivBound n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [k5CeilDivBound, k5CeilDivBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem k5CeilDivNegOffByOneBound_allocations (n : Nat) :
    (k5CeilDivNegOffByOneBound n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [k5CeilDivNegOffByOneBound, k5CeilDivNegOffByOneBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runK5LikeBody (p : Program) (fname : Lean.Name) (body : List Statement)
    (n : Nat) (hn : n ≤ 2 ^ 31) (s : DistState) (hr : 0 < s.numRanks) (i : Fin n)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `A, .required `B],
      body := [
        .annotate `A (.list [.integer n]) (.ident `T.int32),
        .annotate `B (.list [.integer n]) (.ident `T.int32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.int32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] body,
        .ret (.ident `Out)] })
    (halloc : p.allocations = .ok []) :
    p.evalExprThread ⟨0, [i.val]⟩ 0 s =
      (do let f ← body.foldlM Expr.step (k5Frame n i.val s); pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  unfold Program.evalExprThread
  rw [hmode, hacc, hctx, halloc, hp]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < n) = Bool.true := decide_eq_true i.isLt
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `A (.list [.integer n]) (.ident `T.int32),
      .annotate `B (.list [.integer n]) (.ident `T.int32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.int32)])] =
      .ok { annotations := [(`A, .list [.integer n], .ident `T.int32),
              (`B, .list [.integer n], .ident `T.int32)],
            created := [(`Out, .list [.integer n], .ident `T.int32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`A, `B, `Out, `i] : List Lean.Name).Nodup := by decide
  simp only [Params.preludeOf, hpre, Expr.denseAxes, Expr.parameter, Expr.globalTensor,
    Expr.region, Expr.dims, hdev, List.length, List.drop, List.all, List.filterMap,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.zip, List.zipWith,
    List.lookup, List.map, List.prod, List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`B == `A) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.read Expr.lookupView Expr.integer Expr.assign Expr.narrow
    from VeriTile.TileLang.DSL.Expr in
private theorem eval_vec_1d_i32 (f : Expr.Frame) (idxName bufName : Lean.Name)
    (len idx v : Nat) (hidx : idx < len) (hv : v < 2 ^ 31)
    (hi : f.names.lookup idxName = some (.integer idx))
    (hreg : f.names.lookup bufName = some (vecView bufName len .int))
    (hcell : f.memory.cell (addr bufName idx) = .of .int (v : Int)) :
    Expr.eval f (.index bufName [.atIndex (.ident idxName)]) = .ok (.integer (v : Int)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hi, hreg, vecView,
    region_select_1d (addr bufName 0) len idx .int hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr bufName 0 with offset := (addr bufName 0).offset + idx } : Addr) =
      addr bufName idx := by simp [addr]
  rw [haddr]
  unfold Expr.read
  change (do
    unless ([] : List Expr.Axis).isEmpty do throw "vector-valued slice load is unsupported"
    let cell := f.memory.cell (addr bufName idx)
    let some i := cell.readAs .int | throw "buffer cell is not an integer"
    return if false then Expr.Scalar.int64 (Int64.ofInt i).toInt else Expr.Scalar.integer (Expr.narrow i)) = _
  rw [hcell]
  simp only [MemCell.readAs, MemCell.of, List.isEmpty_nil, Bind.bind, Except.bind,
    Pure.pure, Except.pure, ↓reduceIte, ↓reduceDIte, cast_eq, Bool.false_eq_true, narrow_of_nat_lt hv]

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem step_var_int (f : Expr.Frame) (vname : Lean.Name) (rhs : Value) (v : Int)
    (hnotfixed : f.fixed.elem vname = Bool.false)
    (hnotold : f.names.lookup vname = none)
    (hrhs : Expr.eval f rhs = .ok (.integer v)) :
    Expr.step f (.assign (.variable vname) rhs) =
      .ok { f with names := (vname, .integer v) :: f.names } := by
  have hnf : vname ∉ f.fixed := by simpa [List.elem_eq_mem] using hnotfixed
  simp only [Expr.step, hrhs, Expr.assign, hnf, hnotold, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.assign Expr.lookupView Expr.integer Expr.narrow from VeriTile.TileLang.DSL.Expr in
private theorem step_store_1d_i32 (f : Expr.Frame) (outName : Lean.Name)
    (len idx v : Nat) (idxExpr rhs : Value) (hidx : idx < len) (hv : v < 2 ^ 31)
    (hidxEval : Expr.eval f idxExpr = .ok (.integer idx))
    (hreg : f.names.lookup outName = some (vecView outName len .int))
    (hrhs : Expr.eval f rhs = .ok (.integer (v : Int))) :
    Expr.step f (.assign (.index outName [.atIndex idxExpr]) rhs) =
      .ok { f with memory := f.memory.putCell (addr outName idx) (.of .int (v : Int)) } := by
  have haddr : ({ addr outName 0 with offset := (addr outName 0).offset + idx } : Addr) =
      addr outName idx := by simp [addr]
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, hidxEval,
    Expr.integer, hreg, vecView, region_select_1d (addr outName 0) len idx .int hidx,
    List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure, ↓reduceIte]
  rw [haddr, narrow_of_nat_lt hv]
  rfl

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_nat_lit (f : Expr.Frame) (k : Nat) (hk : k < 2 ^ 31) :
    Expr.eval f (.integer k) = .ok (.integer (k : Int)) := by
  rw [Expr.eval]
  simp only [hk, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_k5_rhs (f : Expr.Frame) (a b : Nat) (hb : 0 < b) (hab : a + b < 2 ^ 31)
    (ha : f.names.lookup `a = some (.integer (a : Int)))
    (hbv : f.names.lookup `b = some (.integer (b : Int))) :
    Expr.eval f (.binary .floorDiv
      (.binary .sub (.binary .add (.ident `a) (.ident `b)) (.integer 1)) (.ident `b)) =
      .ok (.integer ((k5CeilDivSpec a b : Nat) : Int)) := by
  have hadd : Expr.eval f (.binary .add (.ident `a) (.ident `b)) =
      .ok (.integer (((a + b : Nat) : Int))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, ha, hbv, Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold Expr.binary
      simp only [Expr.intOf, Bool.or_self]
      have : (a : Int) + (b : Int) = ((a + b : Nat) : Int) := by omega
      rw [this]
      exact signed_false_of_nat_lt hab
    all_goals intro h; cases h
  have h1eval : Expr.eval f (.integer 1) = .ok (.integer (1 : Int)) :=
    eval_nat_lit f 1 (by decide)
  have hsub : Expr.eval f (.binary .sub (.binary .add (.ident `a) (.ident `b)) (.integer 1)) =
      .ok (.integer (((a + b - 1 : Nat) : Int))) := by
    rw [Expr.eval]
    · simp only [hadd, h1eval, Bind.bind, Except.bind]
      unfold Expr.binary
      simp only [Expr.intOf, Bool.or_self]
      have : ((a + b : Nat) : Int) - (1 : Int) = ((a + b - 1 : Nat) : Int) := by omega
      rw [this]
      exact signed_false_of_nat_lt (by omega)
    all_goals intro h; cases h
  rw [Expr.eval]
  · simp only [hsub, Expr.eval, hbv, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Bool.or_self]
    have hbne : ((b : Int) == 0) = false := beq_false_of_ne (by omega)
    have hbpos : (0 : Int) < (b : Int) := by omega
    have hq : ((a + b - 1 : Nat) : Int) / (b : Int) = ((k5CeilDivSpec a b : Nat) : Int) := by
      unfold k5CeilDivSpec
      exact (Int.natCast_ediv (a + b - 1) b).symm
    have hqlt : k5CeilDivSpec a b < 2 ^ 31 := by
      unfold k5CeilDivSpec
      have : (a + b - 1) / b ≤ a + b - 1 := Nat.div_le_self _ _
      omega
    simp only [hbne, Bool.false_eq_true, ↓reduceIte, hbpos, hq,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    exact signed_false_of_nat_lt hqlt
  all_goals intro h; cases h

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_k5_neg_rhs (f : Expr.Frame) (a b : Nat) (hb : 0 < b) (hab : a + b < 2 ^ 31)
    (ha : f.names.lookup `a = some (.integer (a : Int)))
    (hbv : f.names.lookup `b = some (.integer (b : Int))) :
    Expr.eval f (.binary .floorDiv (.binary .add (.ident `a) (.ident `b)) (.ident `b)) =
      .ok (.integer ((((a + b) / b : Nat) : Int))) := by
  have hadd : Expr.eval f (.binary .add (.ident `a) (.ident `b)) =
      .ok (.integer (((a + b : Nat) : Int))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, ha, hbv, Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold Expr.binary
      simp only [Expr.intOf, Bool.or_self]
      have : (a : Int) + (b : Int) = ((a + b : Nat) : Int) := by omega
      rw [this]
      exact signed_false_of_nat_lt hab
    all_goals intro h; cases h
  rw [Expr.eval]
  · simp only [hadd, Expr.eval, hbv, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Bool.or_self]
    have hbne : ((b : Int) == 0) = false := beq_false_of_ne (by omega)
    have hbpos : (0 : Int) < (b : Int) := by omega
    have hq : ((a + b : Nat) : Int) / (b : Int) = (((a + b) / b : Nat) : Int) :=
      (Int.natCast_ediv (a + b) b).symm
    have hqlt : (a + b) / b < 2 ^ 31 := by
      have : (a + b) / b ≤ a + b := Nat.div_le_self _ _
      omega
    simp only [hbne, Bool.false_eq_true, ↓reduceIte, hbpos, hq,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    exact signed_false_of_nat_lt hqlt
  all_goals intro h; cases h

private theorem foldlM_three_except {α β : Type} (g : β → α → Except String β)
    (a b c : α) (f0 f1 f2 f3 : β)
    (h1 : g f0 a = .ok f1) (h2 : g f1 b = .ok f2) (h3 : g f2 c = .ok f3) :
    ([a, b, c].foldlM g f0 : Except String β) = .ok f3 := by
  simp only [List.foldlM_cons, List.foldlM_nil, h1, h2, h3, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- Per-CTA correctness of K5 `ceil_div_kernel`: for any `a b : Nat` with `0 < b` and
`a + b < 2^31`, CTA `i` computes `(a + b - 1) / b` and stores it at `Out[i]`. -/
theorem k5_ceil_div_cta (n : Nat) (hn : n ≤ 2 ^ 31) (s : DistState) (hr : 0 < s.numRanks)
    (a b : Nat) (hb : 0 < b) (hab : a + b < 2 ^ 31) (i : Fin n)
    (hA : s.cell (addr `A i.val) = .of .int (a : Int))
    (hB : s.cell (addr `B i.val) = .of .int (b : Int)) :
    (k5CeilDivBound n).evalExprThread ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val) (.of .int ((k5CeilDivSpec a b : Nat) : Int))) := by
  have _ := k5CeilDivBound_fastMath n
  rw [runK5LikeBody (k5CeilDivBound n) `ceil_div_kernel k5CeilDivBody
    n hn s hr i rfl (k5CeilDivBound_accepted n) rfl (k5CeilDivBound_allocations n)]
  let f0 := k5Frame n i.val s
  have ha_eval : Expr.eval f0 (.index `A [.atIndex (.ident `i)]) = .ok (.integer (a : Int)) :=
    eval_vec_1d_i32 f0 `i `A n i.val a i.isLt (by omega) rfl rfl hA
  have hst1 : Expr.step f0 (.assign (.variable `a) (.index `A [.atIndex (.ident `i)])) =
      .ok { f0 with names := (`a, .integer a) :: f0.names } :=
    step_var_int f0 `a _ (a : Int) rfl rfl ha_eval
  let f1 : Expr.Frame := { f0 with names := (`a, .integer a) :: f0.names }
  have hb_eval : Expr.eval f1 (.index `B [.atIndex (.ident `i)]) = .ok (.integer (b : Int)) :=
    eval_vec_1d_i32 f1 `i `B n i.val b i.isLt (by omega) rfl rfl hB
  have hst2 : Expr.step f1 (.assign (.variable `b) (.index `B [.atIndex (.ident `i)])) =
      .ok { f1 with names := (`b, .integer b) :: f1.names } :=
    step_var_int f1 `b _ (b : Int) rfl rfl hb_eval
  let f2 : Expr.Frame := { f1 with names := (`b, .integer b) :: f1.names }
  have hrhs := eval_k5_rhs f2 a b hb hab rfl rfl
  have hqlt : k5CeilDivSpec a b < 2 ^ 31 := by
    unfold k5CeilDivSpec; have := Nat.div_le_self (a + b - 1) b; omega
  have hi_eval : Expr.eval f2 (.ident `i) = .ok (.integer i.val) := by
    rw [Expr.eval]; rfl
  have hst3 : Expr.step f2 (.assign (.index `Out [.atIndex (.ident `i)])
      (.binary .floorDiv (.binary .sub (.binary .add (.ident `a) (.ident `b)) (.integer 1)) (.ident `b))) =
      .ok { f2 with memory := f2.memory.putCell (addr `Out i.val) (.of .int ((k5CeilDivSpec a b : Nat) : Int)) } :=
    step_store_1d_i32 f2 `Out n i.val (k5CeilDivSpec a b) (.ident `i) _ i.isLt hqlt hi_eval rfl hrhs
  have hfold := foldlM_three_except Expr.step _ _ _ f0 f1 f2 _ hst1 hst2 hst3
  unfold k5CeilDivBody
  rw [hfold]
  rfl

private theorem runScheduleExpr_pointwise {n : Nat} (p : Program)
    (outName : Lean.Name) (val : Fin n → MemCell) (P : DistState → Fin n → Prop)
    (hstep : ∀ st (i : Fin n), 0 < st.numRanks → P st i →
      p.evalExprThread ⟨0, [i.val]⟩ 0 st = .ok (st.putCell (addr outName i.val) (val i)))
    (hpres : ∀ st (i j : Fin n), j ≠ i → P st j →
      P (st.putCell (addr outName i.val) (val i)) j)
    (sched : List (Fin n)) (hnodup : sched.Nodup)
    (s : DistState) (hr : 0 < s.numRanks) (hP : ∀ j ∈ sched, P s j) :
    ∃ sFinal, runScheduleExpr p sched s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ i ∈ sched, sFinal.cell (addr outName i.val) = val i) ∧
      (∀ a : Addr, (∀ i ∈ sched, a ≠ addr outName i.val) → sFinal.cell a = s.cell a) := by
  induction sched generalizing s with
  | nil => exact ⟨s, rfl, rfl, (fun _ h => by cases h), fun _ _ => rfl⟩
  | cons i rest ih =>
    rw [List.nodup_cons] at hnodup
    have hstepi := hstep s i hr (hP i (List.mem_cons_self ..))
    let s1 := s.putCell (addr outName i.val) (val i)
    have hP1 : ∀ j ∈ rest, P s1 j := fun j hj =>
      hpres s i j (fun h => hnodup.1 (h ▸ hj)) (hP j (List.mem_cons_of_mem i hj))
    obtain ⟨sFinal, hrun, hrF, hout, hframe⟩ := ih hnodup.2 s1 hr hP1
    refine ⟨sFinal, ?_, hrF, ?_, ?_⟩
    · simp only [runScheduleExpr, List.foldlM_cons, hstepi, Bind.bind, Except.bind]
      exact hrun
    · intro k hk
      rcases List.mem_cons.mp hk with hk_eq | hkr
      · rw [hk_eq]
        rw [hframe (addr outName i.val) (fun j hj heq =>
          hnodup.1 (Fin.ext (by simpa [addr] using congrArg Addr.offset heq) ▸ hj))]
        simp [s1, DistState.putCell]
      · exact hout k hkr
    · intro a ha
      rw [hframe a (fun j hj => ha j (List.mem_cons_of_mem i hj))]
      simp [s1, DistState.putCell, ha i (List.mem_cons_self ..)]

/-- Whole-grid correctness of K5 `ceil_div_kernel` for every `Nodup` covering CTA schedule:
every lane `i < n` stores `(as i + bs i - 1) / bs i` at `Out[i]`, and every exterior address
is preserved unchanged. -/
theorem k5_ceil_div_grid (n : Nat) (hn : n ≤ 2 ^ 31)
    (as bs : Fin n → Nat) (hbs : ∀ i, 0 < bs i) (habs : ∀ i, as i + bs i < 2 ^ 31)
    (sched : List (Fin n)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin n, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hA : ∀ i : Fin n, s.cell (addr `A i.val) = .of .int (as i : Int))
    (hB : ∀ i : Fin n, s.cell (addr `B i.val) = .of .int (bs i : Int)) :
    ∃ sFinal, runScheduleExpr (k5CeilDivBound n) sched s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        .of .int ((k5CeilDivSpec (as i) (bs i) : Nat) : Int)) ∧
      (∀ a : Addr, (∀ i : Fin n, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runScheduleExpr_pointwise (k5CeilDivBound n) `Out
      (fun i => .of .int ((k5CeilDivSpec (as i) (bs i) : Nat) : Int))
      (fun st j => st.cell (addr `A j.val) = .of .int (as j : Int) ∧
                   st.cell (addr `B j.val) = .of .int (bs j : Int))
      (fun st i hri ⟨hAi, hBi⟩ => k5_ceil_div_cta n hn st hri (as i) (bs i) (hbs i) (habs i) i hAi hBi)
      (fun st i j hji ⟨hAj, hBj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, hAj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, hBj]⟩)
      sched hnodup s hr (fun j _ => ⟨hA j, hB j⟩)
  exact ⟨sFinal, hrun, fun i => hout i (hcov i), fun a ha => hframe a (fun i _ => ha i)⟩

/-- Negative control for K5: `ceil_div_neg_off_by_one` computes `(a + b) / b`, which
overcounts `k5CeilDivSpec a b` by 1 whenever `b` divides `a` (`a % b = 0`). -/
theorem k5_ceil_div_neg_off_by_one_disagrees (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (a b : Nat) (hb : 0 < b) (hab : a + b < 2 ^ 31)
    (hdvd : a % b = 0) (i : Fin n)
    (hA : s.cell (addr `A i.val) = .of .int (a : Int))
    (hB : s.cell (addr `B i.val) = .of .int (b : Int)) :
    ∃ sBad, (k5CeilDivNegOffByOneBound n).evalExprThread ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out i.val) = .of .int (((a + b) / b : Nat) : Int) ∧
      sBad.cell (addr `Out i.val) ≠ .of .int ((k5CeilDivSpec a b : Nat) : Int) := by
  have _ := k5CeilDivNegOffByOneBound_fastMath n
  have hrun : (k5CeilDivNegOffByOneBound n).evalExprThread ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val) (.of .int (((a + b) / b : Nat) : Int))) := by
    rw [runK5LikeBody (k5CeilDivNegOffByOneBound n) `ceil_div_neg_off_by_one
      k5CeilDivNegOffByOneBody n hn s hr i rfl (k5CeilDivNegOffByOneBound_accepted n) rfl
      (k5CeilDivNegOffByOneBound_allocations n)]
    let f0 := k5Frame n i.val s
    have ha_eval : Expr.eval f0 (.index `A [.atIndex (.ident `i)]) = .ok (.integer (a : Int)) :=
      eval_vec_1d_i32 f0 `i `A n i.val a i.isLt (by omega) rfl rfl hA
    have hst1 : Expr.step f0 (.assign (.variable `a) (.index `A [.atIndex (.ident `i)])) =
        .ok { f0 with names := (`a, .integer a) :: f0.names } :=
      step_var_int f0 `a _ (a : Int) rfl rfl ha_eval
    let f1 : Expr.Frame := { f0 with names := (`a, .integer a) :: f0.names }
    have hb_eval : Expr.eval f1 (.index `B [.atIndex (.ident `i)]) = .ok (.integer (b : Int)) :=
      eval_vec_1d_i32 f1 `i `B n i.val b i.isLt (by omega) rfl rfl hB
    have hst2 : Expr.step f1 (.assign (.variable `b) (.index `B [.atIndex (.ident `i)])) =
        .ok { f1 with names := (`b, .integer b) :: f1.names } :=
      step_var_int f1 `b _ (b : Int) rfl rfl hb_eval
    let f2 : Expr.Frame := { f1 with names := (`b, .integer b) :: f1.names }
    have hrhs := eval_k5_neg_rhs f2 a b hb hab rfl rfl
    have hqlt : (a + b) / b < 2 ^ 31 := by have := Nat.div_le_self (a + b) b; omega
    have hi_eval : Expr.eval f2 (.ident `i) = .ok (.integer i.val) := by
      rw [Expr.eval]; rfl
    have hst3 : Expr.step f2 (.assign (.index `Out [.atIndex (.ident `i)])
        (.binary .floorDiv (.binary .add (.ident `a) (.ident `b)) (.ident `b))) =
        .ok { f2 with memory := f2.memory.putCell (addr `Out i.val) (.of .int (((a + b) / b : Nat) : Int)) } :=
      step_store_1d_i32 f2 `Out n i.val ((a + b) / b) (.ident `i) _ i.isLt hqlt hi_eval rfl hrhs
    have hfold := foldlM_three_except Expr.step _ _ _ f0 f1 f2 _ hst1 hst2 hst3
    unfold k5CeilDivNegOffByOneBody
    rw [hfold]
    rfl
  refine ⟨_, hrun, by simp [DistState.putCell], ?_⟩
  simp only [DistState.putCell, Function.update_self]
  intro heq
  have hval := congrArg (fun c : MemCell => c.readAs .int) heq
  simp [MemCell.readAs, MemCell.of, k5CeilDivSpec] at hval
  have hq1 : (a + b) / b = a / b + 1 := Nat.add_div_right a hb
  have hq2 : (a + b - 1) / b = a / b := by
    have hmul : a = b * (a / b) := by
      have hdm := Nat.div_add_mod a b
      omega
    rcases Nat.eq_zero_or_pos a with rfl | hapos
    · simp [Nat.div_eq_of_lt (show b - 1 < b by omega)]
    · have h1 : a + b - 1 = b * (a / b) + (b - 1) := by omega
      rw [h1, Nat.mul_add_div hb, Nat.div_eq_of_lt (show b - 1 < b by omega), Nat.add_zero]
  have hnat : (a + b) / b = (a + b - 1) / b := Int.ofNat.inj hval
  omega

/-! ## K7: `gather_index_kernel` exact int32 correctness & negative controls -/

/-- Plain Lean specification of K7's output written from the host sort permutation
(`T04:315-316`), matching `bench/dist/tutorials/T04/Proofs/LocalHelpers.lean`:
sorted position `rowStart + j` originates from flat `(token, k)` index `sortedPos (rowStart + j)`,
whose token index is `(sortedPos (rowStart + j)).val / topk`. -/
def k7GatherIndexSpec {ntokens topk : Nat}
    (sortedPos : Equiv.Perm (Fin (ntokens * topk)))
    (rowStart : Nat) (j : Nat) (hj : rowStart + j < ntokens * topk) : Nat :=
  (sortedPos ⟨rowStart + j, hj⟩).val / topk

/-- Execute a 1-D `Program` along a CTA schedule `sched` via `Program.execCta`. -/
def runExecSchedule {n : Nat} (R : RoundingModel) (support : Ops.GemmSupport)
    (p : Program) (sched : List (Fin n)) (s : DistState) : Except String DistState :=
  sched.foldlM (fun st i => p.execCta R support ⟨0, [i.val]⟩ st) s

private theorem execStmt_branch (ctx : Exec.Context) (f : Expr.Frame)
    (cond : Value) (yes no : List Statement) :
    Exec.execStmt ctx f (.branch cond yes no) = (do
      let .boolean b ← Expr.eval f cond | throw "expected a boolean condition"
      if b then Exec.execStmts ctx f yes else Exec.execStmts ctx f no) := by
  unfold Exec.execStmt
  rw [Exec.Runtime.runStmt]
  rfl

private def k7Frame (R : RoundingModel) (total outLen off : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`offset, .integer off), (`ScatterIndex, vecView `ScatterIndex total .int),
              (`GatherIndex, vecView `GatherIndex outLen .int)]
    fixed := [`ScatterIndex, `GatherIndex, `offset]
    floats := some (.real R) }

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem k7GatherIndexBound_allocations (total topk rowStart rowEnd outLen : Nat) :
    (k7GatherIndexBound total topk rowStart rowEnd outLen).allocations = .ok [] := by
  unfold Program.allocations
  simp only [k7GatherIndexBound, k7GatherIndexBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem k7GatherIndexNegDropRowStartBound_allocations (total topk rowStart rowEnd outLen : Nat) :
    (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen).allocations = .ok [] := by
  unfold Program.allocations
  simp only [k7GatherIndexNegDropRowStartBound, k7GatherIndexNegDropRowStartBody, Alloc.parts,
    Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames,
    Alloc.isAllocation, Alloc.form, List.any, List.cons_append, List.flatMap, List.map,
    List.append_nil, List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem k7GatherIndexNegNoTopkDivBound_allocations (total rowStart rowEnd outLen : Nat) :
    (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen).allocations = .ok [] := by
  unfold Program.allocations
  simp only [k7GatherIndexNegNoTopkDivBound, k7GatherIndexNegNoTopkDivBody, Alloc.parts,
    Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames,
    Alloc.isAllocation, Alloc.form, List.any, List.cons_append, List.flatMap, List.map,
    List.append_nil, List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Exec.tensorsAt Exec.runCta from VeriTile.TileLang.Exec.Cta in
private theorem runK7LikeExec (p : Program) (fname : Lean.Name) (body : List Statement)
    (R : RoundingModel) (support : Ops.GemmSupport)
    (total outLen : Nat) (htPos : 0 < total) (htLe : total ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (offset : Fin total)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `ScatterIndex],
      body := [
        .annotate `ScatterIndex (.list [.integer total]) (.ident `T.int32),
        .assign (.variable `GatherIndex) (.call `T.empty [.pos (.list [.integer outLen]), .pos (.ident `T.int32)]),
        .kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset] body,
        .ret (.ident `GatherIndex)] })
    (halloc : p.allocations = .ok [])
    (harm : Scale.checkArmBindings [`ScatterIndex, `GatherIndex, `offset] body = .ok ()) :
    p.execCta R support ⟨0, [offset.val]⟩ s =
      (do let f ← Exec.execStmts ⟨.tileLang, R, support, [], ⟨0, [offset.val]⟩, fun n => n.toString, []⟩
            (k7Frame R total outLen offset.val s) body
          pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer total], [`offset], [.integer 1, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  have hpre : Params.readPrelude {} [
      .annotate `ScatterIndex (.list [.integer total]) (.ident `T.int32),
      .assign (.variable `GatherIndex) (.call `T.empty [.pos (.list [.integer outLen]), .pos (.ident `T.int32)])] =
      .ok { annotations := [(`ScatterIndex, .list [.integer total], .ident `T.int32)],
            created := [(`GatherIndex, .list [.integer outLen], .ident `T.int32)] } := rfl
  have hnodup : ([`ScatterIndex, `GatherIndex, `offset] : List Lean.Name).Nodup := by decide
  have hgridOK : decide (0 < total) = Bool.true ∧ decide (total ≤ 2 ^ 31) = Bool.true :=
    ⟨decide_eq_true htPos, decide_eq_true htLe⟩
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hoff : decide (offset.val < total) = Bool.true := decide_eq_true offset.isLt
  have hprep : Exec.prepare p 0 = .ok ⟨[total], [`offset],
      [(`ScatterIndex, vecView `ScatterIndex total .int),
       (`GatherIndex, vecView `GatherIndex outLen .int)], [], body⟩ := by
    unfold Exec.prepare
    rw [hacc, hp, hctx, halloc]
    simp only [Params.preludeOf, Exec.tensorsAt, hpre, Exec.region, Expr.denseAxes,
      List.length, List.all, List.filterMap, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, List.drop, List.lookup, List.map, List.nil_append, List.cons_append,
      hgridOK.1, hgridOK.2, Bool.and_true, ↓reduceIte,
      Bind.bind, Except.bind, Pure.pure, Except.pure, beq_self_eq_true,
      harm]
    rfl
  unfold Program.execCta
  rw [hmode, hprep]
  simp only [Bind.bind, Except.bind, Exec.runCta, List.length, List.zip, List.zipWith, List.all,
    hrank, hoff, beq_self_eq_true, Bool.and_true, ↓reduceIte]
  rfl

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_s_ge (f : Expr.Frame) (sVal k : Nat) (hk : k < 2 ^ 31)
    (hs : f.names.lookup `s = some (.integer (sVal : Int))) :
    Expr.eval f (.binary .ge (.ident `s) (.integer k)) = .ok (.boolean (decide (k ≤ sVal))) := by
  rw [Expr.eval]
  · simp only [Expr.eval, hs, hk, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, ge_iff_le, Int.ofNat_le, Pure.pure, Except.pure]
  all_goals intro h; cases h

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_s_lt (f : Expr.Frame) (sVal k : Nat) (hk : k < 2 ^ 31)
    (hs : f.names.lookup `s = some (.integer (sVal : Int))) :
    Expr.eval f (.binary .lt (.ident `s) (.integer k)) = .ok (.boolean (decide (sVal < k))) := by
  rw [Expr.eval]
  · simp only [Expr.eval, hs, hk, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Int.ofNat_lt, Pure.pure, Except.pure]
  all_goals intro h; cases h

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_s_sub (f : Expr.Frame) (sVal rowStart : Nat)
    (hle : rowStart ≤ sVal) (hs31 : sVal < 2 ^ 31)
    (hs : f.names.lookup `s = some (.integer (sVal : Int))) :
    Expr.eval f (.binary .sub (.ident `s) (.integer rowStart)) =
      .ok (.integer (((sVal - rowStart : Nat) : Int))) := by
  rw [Expr.eval]
  · simp only [Expr.eval, hs, show rowStart < 2 ^ 31 by omega, ↓reduceIte,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Bool.or_self]
    have : (sVal : Int) - (rowStart : Int) = ((sVal - rowStart : Nat) : Int) := by omega
    rw [this]
    exact signed_false_of_nat_lt (by omega)
  all_goals intro h; cases h

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_var_fdiv_nat (f : Expr.Frame) (vname : Lean.Name) (v d : Nat)
    (hd : 0 < d) (hd31 : d < 2 ^ 31) (hv31 : v < 2 ^ 31)
    (hv : f.names.lookup vname = some (.integer (v : Int))) :
    Expr.eval f (.binary .floorDiv (.ident vname) (.integer d)) =
      .ok (.integer (((v / d : Nat) : Int))) := by
  have hd_eval : Expr.eval f (.integer d) = .ok (.integer (d : Int)) := eval_nat_lit f d hd31
  rw [Expr.eval]
  · simp only [Expr.eval, hv, hd_eval, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Bool.or_self]
    have hdne : ((d : Int) == 0) = false := beq_false_of_ne (by omega)
    have hdpos : (0 : Int) < (d : Int) := by omega
    have hq : (v : Int) / (d : Int) = ((v / d : Nat) : Int) := (Int.natCast_ediv v d).symm
    have hqlt : v / d < 2 ^ 31 := by have := Nat.div_le_self v d; omega
    simp only [hdne, Bool.false_eq_true, ↓reduceIte, hdpos, hq,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    exact signed_false_of_nat_lt hqlt
  all_goals intro h; cases h

/-- Per-CTA correctness of K7 `gather_index_kernel`: CTA `offset` reads `sVal = ScatterIndex[offset]`
and, if `rowStart ≤ sVal < rowEnd`, writes `offset / topk` into `GatherIndex[sVal - rowStart]`;
otherwise leaves memory unchanged. -/
theorem k7_gather_index_cta (R : RoundingModel) (support : Ops.GemmSupport)
    (total topk rowStart rowEnd outLen : Nat)
    (htPos : 0 < total) (htLt : total < 2 ^ 31) (htkPos : 0 < topk) (htkLt : topk < 2 ^ 31)
    (hrs : rowStart ≤ rowEnd) (hreLt : rowEnd < 2 ^ 31) (hout : outLen = rowEnd - rowStart)
    (s : DistState) (hr : 0 < s.numRanks) (offset : Fin total)
    (sVal : Nat) (hsLt : sVal < 2 ^ 31)
    (hScat : s.cell (addr `ScatterIndex offset.val) = .of .int (sVal : Int)) :
    (k7GatherIndexBound total topk rowStart rowEnd outLen).execCta R support ⟨0, [offset.val]⟩ s =
      .ok (if rowStart ≤ sVal ∧ sVal < rowEnd then
             s.putCell (addr `GatherIndex (sVal - rowStart)) (.of .int ((offset.val / topk : Nat) : Int))
           else s) := by
  have _ := k7GatherIndexBound_fastMath total topk rowStart rowEnd outLen
  rw [runK7LikeExec (k7GatherIndexBound total topk rowStart rowEnd outLen)
    `gather_index_kernel (k7GatherIndexBody topk rowStart rowEnd) R support
    total outLen htPos (Nat.le_of_lt htLt) s hr offset rfl
    (k7GatherIndexBound_accepted total topk rowStart rowEnd outLen) rfl
    (k7GatherIndexBound_allocations total topk rowStart rowEnd outLen)
    (Scale.checkArmBindings_of_noBranchPlainBinds _ rfl)]
  unfold k7GatherIndexBody
  rw [Exec.execStmts_cons, Exec.execStmt_assign]
  have hs_eval : Expr.eval (k7Frame R total outLen offset.val s)
      (.index `ScatterIndex [.atIndex (.ident `offset)]) = .ok (.integer (sVal : Int)) :=
    eval_vec_1d_i32 _ `offset `ScatterIndex total offset.val sVal offset.isLt hsLt rfl rfl hScat
  rw [step_var_int _ `s _ (sVal : Int) rfl rfl hs_eval]
  simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { k7Frame R total outLen offset.val s with
    names := (`s, .integer sVal) :: (k7Frame R total outLen offset.val s).names }
  rw [Exec.execStmts_cons, execStmt_branch]
  have hge := eval_s_ge f1 sVal rowStart (by omega) rfl
  rw [hge]
  simp only [Bind.bind, Except.bind]
  by_cases h1 : rowStart ≤ sVal
  · simp only [h1, decide_true, ↓reduceIte]
    rw [Exec.execStmts_cons, execStmt_branch]
    have hlt := eval_s_lt f1 sVal rowEnd hreLt rfl
    rw [hlt]
    simp only [Bind.bind, Except.bind]
    by_cases h2 : sVal < rowEnd
    · simp only [h2, decide_true, ↓reduceIte]
      rw [Exec.execStmts_cons, Exec.execStmt_assign]
      have hidxEval := eval_s_sub f1 sVal rowStart h1 hsLt rfl
      have hrhs := eval_var_fdiv_nat f1 `offset offset.val topk htkPos htkLt (by omega) rfl
      have hqlt : offset.val / topk < 2 ^ 31 := by
        have := Nat.div_le_self offset.val topk; omega
      rw [step_store_1d_i32 f1 `GatherIndex outLen (sVal - rowStart) (offset.val / topk) _ _
        (by omega) hqlt hidxEval rfl hrhs]
      simp only [Bind.bind, Except.bind, Exec.execStmts_nil, Pure.pure, Except.pure,
        and_self, ↓reduceIte, f1, k7Frame]
    · simp only [h2, decide_false, Bool.false_eq_true, ↓reduceIte, Exec.execStmts_nil,
        Pure.pure, Except.pure, and_false]
      rfl
  · simp only [h1, decide_false, Bool.false_eq_true, ↓reduceIte, Exec.execStmts_nil,
      Pure.pure, Except.pure, false_and]
    rfl

private theorem runExecSchedule_k7 {total : Nat}
    (R : RoundingModel) (support : Ops.GemmSupport) (p : Program)
    (s0_cell : Fin total → MemCell)
    (active : Fin total → Prop) [DecidablePred active]
    (dst : Fin total → Nat) (val : Fin total → Int)
    (hstep : ∀ st (i : Fin total), 0 < st.numRanks →
      (∀ k : Fin total, st.cell (addr `ScatterIndex k.val) = s0_cell k) →
      p.execCta R support ⟨0, [i.val]⟩ st =
        .ok (if active i then st.putCell (addr `GatherIndex (dst i)) (.of .int (val i)) else st))
    (hinj : ∀ i j : Fin total, active i → active j → dst i = dst j → i = j)
    (sched : List (Fin total)) (hnodup : sched.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hSc : ∀ k : Fin total, s.cell (addr `ScatterIndex k.val) = s0_cell k) :
    ∃ sFinal, runExecSchedule R support p sched s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ i ∈ sched, active i → sFinal.cell (addr `GatherIndex (dst i)) = .of .int (val i)) ∧
      (∀ a : Addr, (∀ i ∈ sched, active i → a ≠ addr `GatherIndex (dst i)) →
        sFinal.cell a = s.cell a) := by
  induction sched generalizing s with
  | nil => exact ⟨s, rfl, rfl, (fun _ h => by cases h), fun _ _ => rfl⟩
  | cons i rest ih =>
    rw [List.nodup_cons] at hnodup
    have hsi := hstep s i hr hSc
    let s1 := if active i then s.putCell (addr `GatherIndex (dst i)) (.of .int (val i)) else s
    have hSc1 : ∀ k : Fin total, s1.cell (addr `ScatterIndex k.val) = s0_cell k := by
      intro k
      by_cases hai : active i
      · simp only [s1, hai, ↓reduceIte, DistState.putCell]
        rw [Function.update_of_ne (addr_ne_of_reg (DSL.atomicName_toString_ne : (`ScatterIndex).toString ≠ (`GatherIndex).toString))]
        exact hSc k
      · simp only [s1, hai, ↓reduceIte]; exact hSc k
    have hr1 : 0 < s1.numRanks := by
      by_cases hai : active i <;> simp [s1, hai, DistState.putCell, hr]
    obtain ⟨sFinal, hrun, hrF, hout, hframe⟩ := ih hnodup.2 s1 hr1 hSc1
    refine ⟨sFinal, ?_, ?_, ?_, ?_⟩
    · simp only [runExecSchedule, List.foldlM_cons, hsi, Bind.bind, Except.bind]
      exact hrun
    · exact hrF.trans (by by_cases hai : active i <;> simp [s1, hai, DistState.putCell])
    · intro k hk hak
      rcases List.mem_cons.mp hk with hk_eq | hkr
      · rw [hk_eq]
        rw [hframe (addr `GatherIndex (dst i)) (fun j hj haj heq => by
          have hdeq : dst i = dst j := by simpa [addr] using congrArg Addr.offset heq
          exact hnodup.1 ((hinj i j (hk_eq ▸ hak) haj hdeq) ▸ hj))]
        simp [s1, hk_eq ▸ hak, DistState.putCell]
      · exact hout k hkr hak
    · intro a ha
      rw [hframe a (fun j hj haj => ha j (List.mem_cons_of_mem i hj) haj)]
      by_cases hai : active i
      · simp [s1, hai, DistState.putCell, ha i (List.mem_cons_self ..) hai]
      · simp [s1, hai]

/-- Whole-grid correctness of K7 `gather_index_kernel` for every `Nodup` covering CTA schedule:
given any host sort permutation `sortedPos : Equiv.Perm (Fin (ntokens * topk))` with
`ScatterIndex[offset] = sortedPos.symm offset`, every output cell `GatherIndex[j]` holds
`k7GatherIndexSpec sortedPos rowStart j = (sortedPos (rowStart + j)).val / topk`, and every
exterior address is untouched. -/
theorem k7_gather_index_grid (R : RoundingModel) (support : Ops.GemmSupport)
    (ntokens topk rowStart rowEnd outLen : Nat)
    (htPos : 0 < ntokens * topk) (htLt : ntokens * topk < 2 ^ 31)
    (htkPos : 0 < topk) (htkLt : topk < 2 ^ 31)
    (hrs : rowStart ≤ rowEnd) (hre : rowEnd ≤ ntokens * topk) (hout : outLen = rowEnd - rowStart)
    (sortedPos : Equiv.Perm (Fin (ntokens * topk)))
    (sched : List (Fin (ntokens * topk))) (hnodup : sched.Nodup)
    (hcov : ∀ i : Fin (ntokens * topk), i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hScat : ∀ i : Fin (ntokens * topk),
      s.cell (addr `ScatterIndex i.val) = .of .int ((sortedPos.symm i).val : Int)) :
    ∃ sFinal, runExecSchedule R support
        (k7GatherIndexBound (ntokens * topk) topk rowStart rowEnd outLen) sched s = .ok sFinal ∧
      (∀ j : Fin outLen,
        sFinal.cell (addr `GatherIndex j.val) =
          .of .int ((k7GatherIndexSpec sortedPos rowStart j.val (by omega) : Nat) : Int)) ∧
      (∀ a : Addr, (∀ j : Fin outLen, a ≠ addr `GatherIndex j.val) → sFinal.cell a = s.cell a) := by
  let total := ntokens * topk
  let active : Fin total → Prop := fun i => rowStart ≤ (sortedPos.symm i).val ∧ (sortedPos.symm i).val < rowEnd
  let dst : Fin total → Nat := fun i => (sortedPos.symm i).val - rowStart
  let val : Fin total → Int := fun i => ((i.val / topk : Nat) : Int)
  have hstep : ∀ st (i : Fin total), 0 < st.numRanks →
      (∀ k : Fin total, st.cell (addr `ScatterIndex k.val) = .of .int ((sortedPos.symm k).val : Int)) →
      (k7GatherIndexBound total topk rowStart rowEnd outLen).execCta R support ⟨0, [i.val]⟩ st =
        .ok (if active i then st.putCell (addr `GatherIndex (dst i)) (.of .int (val i)) else st) := by
    intro st i hri hSc
    exact k7_gather_index_cta R support total topk rowStart rowEnd outLen
      htPos htLt htkPos htkLt hrs (by omega) hout st hri i (sortedPos.symm i).val
      (Nat.lt_trans (sortedPos.symm i).isLt htLt) (hSc i)
  have hinj : ∀ i j : Fin total, active i → active j → dst i = dst j → i = j := by
    intro i j hai haj hdeq
    have hval : (sortedPos.symm i).val = (sortedPos.symm j).val := by
      dsimp only [active, dst] at hai haj hdeq; omega
    exact sortedPos.symm.injective (Fin.ext hval)
  obtain ⟨sFinal, hrun, _, hout', hframe⟩ :=
    runExecSchedule_k7 R support (k7GatherIndexBound total topk rowStart rowEnd outLen)
      (fun k => .of .int ((sortedPos.symm k).val : Int))
      active dst val hstep hinj sched hnodup s hr hScat
  refine ⟨sFinal, hrun, ?_, ?_⟩
  · intro j
    let rIdx : Fin total := ⟨rowStart + j.val, by omega⟩
    let off : Fin total := sortedPos rIdx
    have hsymm : sortedPos.symm off = rIdx := sortedPos.symm_apply_apply rIdx
    have hact : active off := by simp [active, hsymm, rIdx]; omega
    have hdst : dst off = j.val := by simp [dst, hsymm, rIdx]
    have hcell := hout' off (hcov off) hact
    rw [hdst] at hcell
    simpa [val, off, rIdx, k7GatherIndexSpec] using hcell
  · intro a ha
    exact hframe a (fun i _ hai => ha ⟨dst i, by dsimp only [active, dst] at hai ⊢; omega⟩)

/-- Negative control 1 for K7: `gather_index_neg_drop_row_start` writes to `GatherIndex[s]`
instead of `GatherIndex[s - rowStart]`, leaving `GatherIndex[0]` unchanged when `0 < rowStart`
and `s = rowStart`. -/
theorem k7_gather_index_neg_drop_row_start_disagrees (R : RoundingModel) (support : Ops.GemmSupport)
    (total topk rowStart rowEnd outLen : Nat)
    (htPos : 0 < total) (htLt : total < 2 ^ 31) (htkPos : 0 < topk) (htkLt : topk < 2 ^ 31)
    (hrsPos : 0 < rowStart) (hrs : rowStart < rowEnd) (hreLt : rowEnd < 2 ^ 31)
    (hreOut : rowEnd ≤ outLen) (s : DistState) (hr : 0 < s.numRanks) (offset : Fin total)
    (hScat : s.cell (addr `ScatterIndex offset.val) = .of .int (rowStart : Int))
    (hInit0 : s.cell (addr `GatherIndex 0) ≠ .of .int ((offset.val / topk : Nat) : Int)) :
    ∃ sBad, (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen).execCta R support
        ⟨0, [offset.val]⟩ s = .ok sBad ∧
      sBad.cell (addr `GatherIndex rowStart) = .of .int ((offset.val / topk : Nat) : Int) ∧
      sBad.cell (addr `GatherIndex 0) ≠ .of .int ((offset.val / topk : Nat) : Int) := by
  have _ := k7GatherIndexNegDropRowStartBound_fastMath total topk rowStart rowEnd outLen
  have hrun : (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen).execCta R support
      ⟨0, [offset.val]⟩ s =
      .ok (s.putCell (addr `GatherIndex rowStart) (.of .int ((offset.val / topk : Nat) : Int))) := by
    rw [runK7LikeExec (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen)
      `gather_index_neg_drop_row_start (k7GatherIndexNegDropRowStartBody topk rowStart rowEnd) R support
      total outLen htPos (Nat.le_of_lt htLt) s hr offset rfl
      (k7GatherIndexNegDropRowStartBound_accepted total topk rowStart rowEnd outLen) rfl
      (k7GatherIndexNegDropRowStartBound_allocations total topk rowStart rowEnd outLen)
      (Scale.checkArmBindings_of_noBranchPlainBinds _ rfl)]
    unfold k7GatherIndexNegDropRowStartBody
    rw [Exec.execStmts_cons, Exec.execStmt_assign]
    have hs_eval : Expr.eval (k7Frame R total outLen offset.val s)
        (.index `ScatterIndex [.atIndex (.ident `offset)]) = .ok (.integer (rowStart : Int)) :=
      eval_vec_1d_i32 _ `offset `ScatterIndex total offset.val rowStart offset.isLt (by omega) rfl rfl hScat
    rw [step_var_int _ `s _ (rowStart : Int) rfl rfl hs_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { k7Frame R total outLen offset.val s with
      names := (`s, .integer rowStart) :: (k7Frame R total outLen offset.val s).names }
    rw [Exec.execStmts_cons, execStmt_branch]
    rw [eval_s_ge f1 rowStart rowStart (by omega) rfl]
    simp only [le_refl, decide_true, ↓reduceIte, Bind.bind, Except.bind]
    rw [Exec.execStmts_cons, execStmt_branch]
    rw [eval_s_lt f1 rowStart rowEnd hreLt rfl]
    simp only [hrs, decide_true, ↓reduceIte, Bind.bind, Except.bind]
    rw [Exec.execStmts_cons, Exec.execStmt_assign]
    have hs_id : Expr.eval f1 (.ident `s) = .ok (.integer rowStart) := by rw [Expr.eval]; rfl
    have hrhs := eval_var_fdiv_nat f1 `offset offset.val topk htkPos htkLt (by omega) rfl
    have hqlt : offset.val / topk < 2 ^ 31 := by have := Nat.div_le_self offset.val topk; omega
    rw [step_store_1d_i32 f1 `GatherIndex outLen rowStart (offset.val / topk) _ _
      (by omega) hqlt hs_id rfl hrhs]
    simp only [Bind.bind, Except.bind, Exec.execStmts_nil, Pure.pure, Except.pure]
    rfl
  refine ⟨_, hrun, by simp [DistState.putCell], ?_⟩
  simp only [DistState.putCell]
  rw [Function.update_of_ne (addr_ne_of_offset_any (by omega))]
  exact hInit0

/-- Negative control 2 for K7 (memory-safe GPU control): `gather_index_neg_no_topk_div` omits
`// TOPK`, storing `offset` instead of `offset / topk` into `GatherIndex[s - rowStart]`, which
disagrees whenever `2 ≤ topk` and `1 ≤ offset`. -/
theorem k7_gather_index_neg_no_topk_div_disagrees (R : RoundingModel) (support : Ops.GemmSupport)
    (total topk rowStart rowEnd outLen : Nat)
    (htPos : 0 < total) (htLt : total < 2 ^ 31) (htk2 : 2 ≤ topk)
    (hrs : rowStart ≤ rowEnd) (hreLt : rowEnd < 2 ^ 31) (hout : outLen = rowEnd - rowStart)
    (s : DistState) (hr : 0 < s.numRanks) (offset : Fin total) (hoffPos : 1 ≤ offset.val)
    (sVal : Nat) (hlo : rowStart ≤ sVal) (hhi : sVal < rowEnd)
    (hScat : s.cell (addr `ScatterIndex offset.val) = .of .int (sVal : Int)) :
    ∃ sBad, (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen).execCta R support
        ⟨0, [offset.val]⟩ s = .ok sBad ∧
      sBad.cell (addr `GatherIndex (sVal - rowStart)) = .of .int (offset.val : Int) ∧
      sBad.cell (addr `GatherIndex (sVal - rowStart)) ≠ .of .int ((offset.val / topk : Nat) : Int) := by
  have _ := k7GatherIndexNegNoTopkDivBound_fastMath total rowStart rowEnd outLen
  have hrun : (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen).execCta R support
      ⟨0, [offset.val]⟩ s =
      .ok (s.putCell (addr `GatherIndex (sVal - rowStart)) (.of .int (offset.val : Int))) := by
    rw [runK7LikeExec (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen)
      `gather_index_neg_no_topk_div (k7GatherIndexNegNoTopkDivBody rowStart rowEnd) R support
      total outLen htPos (Nat.le_of_lt htLt) s hr offset rfl
      (k7GatherIndexNegNoTopkDivBound_accepted total rowStart rowEnd outLen) rfl
      (k7GatherIndexNegNoTopkDivBound_allocations total rowStart rowEnd outLen)
      (Scale.checkArmBindings_of_noBranchPlainBinds _ rfl)]
    unfold k7GatherIndexNegNoTopkDivBody
    rw [Exec.execStmts_cons, Exec.execStmt_assign]
    have hs_eval : Expr.eval (k7Frame R total outLen offset.val s)
        (.index `ScatterIndex [.atIndex (.ident `offset)]) = .ok (.integer (sVal : Int)) :=
      eval_vec_1d_i32 _ `offset `ScatterIndex total offset.val sVal offset.isLt (by omega) rfl rfl hScat
    rw [step_var_int _ `s _ (sVal : Int) rfl rfl hs_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { k7Frame R total outLen offset.val s with
      names := (`s, .integer sVal) :: (k7Frame R total outLen offset.val s).names }
    rw [Exec.execStmts_cons, execStmt_branch]
    rw [eval_s_ge f1 sVal rowStart (by omega) rfl]
    simp only [hlo, decide_true, ↓reduceIte, Bind.bind, Except.bind]
    rw [Exec.execStmts_cons, execStmt_branch]
    rw [eval_s_lt f1 sVal rowEnd hreLt rfl]
    simp only [hhi, decide_true, ↓reduceIte, Bind.bind, Except.bind]
    rw [Exec.execStmts_cons, Exec.execStmt_assign]
    have hidxEval := eval_s_sub f1 sVal rowStart hlo (by omega) rfl
    have hoffEval : Expr.eval f1 (.ident `offset) = .ok (.integer offset.val) := by
      rw [Expr.eval]; rfl
    rw [step_store_1d_i32 f1 `GatherIndex outLen (sVal - rowStart) offset.val _ _
      (by omega) (by omega) hidxEval rfl hoffEval]
    simp only [Bind.bind, Except.bind, Exec.execStmts_nil, Pure.pure, Except.pure]
    rfl
  refine ⟨_, hrun, by simp [DistState.putCell], ?_⟩
  simp only [DistState.putCell, Function.update_self]
  intro heq
  have hval := congrArg (fun c : MemCell => c.readAs .int) heq
  simp [MemCell.readAs, MemCell.of] at hval
  have hnat : offset.val = offset.val / topk := Int.ofNat.inj hval
  have hlt : offset.val / topk < offset.val := Nat.div_lt_self (by omega) (by omega)
  omega

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem step_var_fp32 (f : Expr.Frame) (vname : Lean.Name) (rhs : Value) (v : ℝ)
    (hnotfixed : f.fixed.elem vname = Bool.false)
    (hnotold : f.names.lookup vname = none)
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.variable vname) rhs) =
      .ok { f with names := (vname, .float .fp32 (some v)) :: f.names } := by
  have hnf : vname ∉ f.fixed := by simpa [List.elem_eq_mem] using hnotfixed
  simp only [Expr.step, hrhs, Expr.assign, hnf, hnotold, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- Helper: exact divisibility `numGroups * fp8Gsize = n` implies every column group index is in bounds. -/
private theorem k9_div_lt_of_exact {n numGroups fp8Gsize : Nat}
    (hdivExact : numGroups * fp8Gsize = n) (col : Fin n) :
    col.val / fp8Gsize < numGroups := by
  exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hdivExact]; exact col.isLt)

private theorem offset2d_inj {m n : Nat} (a b : Fin m × Fin n)
    (h : a.1.val * n + a.2.val = b.1.val * n + b.2.val) : a = b := by
  have hq : a.1.val = b.1.val := by
    have h1 : (a.1.val * n + a.2.val) / n = (b.1.val * n + b.2.val) / n := congrArg (· / n) h
    have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) a.2.isLt
    rw [Nat.mul_comm a.1.val n, Nat.mul_add_div hn, Nat.div_eq_of_lt a.2.isLt, Nat.add_zero,
        Nat.mul_comm b.1.val n, Nat.mul_add_div hn, Nat.div_eq_of_lt b.2.isLt, Nat.add_zero] at h1
    exact h1
  have hr : a.2.val = b.2.val := by rw [hq] at h; omega
  exact Prod.ext (Fin.ext hq) (Fin.ext hr)

/-! ## K8: `quant_kernel` exact-real correctness, row-bound guard & negative controls (no FP8 claim) -/

/-- Exact inverse FP8 E4M3 maximum (`1 / 448`), matching `FP8_MAX_INV` in T04:347. -/
def k8Fp8MaxInv : ℝ := 1 / 448

/-- Groupwise maximum absolute value over a nonempty group of length `G`. -/
def k8GroupAbsmax {G : Nat} (hG : 0 < G) (xs : Fin G → ℝ) : ℝ :=
  (Finset.univ : Finset (Fin G)).sup' ⟨⟨0, hG⟩, Finset.mem_univ _⟩ (fun j => |xs j|)

/-- Plain Lean specification of K8's groupwise scale (`absmax * (1 / 448)`) in exact reals (`ℝ`;
no floating-point or FP8 E4M3 rounding/clamping claim). -/
def k8QuantScaleSpec {G : Nat} (hG : 0 < G) (xs : Fin G → ℝ) : ℝ :=
  k8GroupAbsmax hG xs * k8Fp8MaxInv

/-- Plain Lean specification of K8's pre-FP8 quantized output (`xs j / scale`) in exact reals (`ℝ`;
no floating-point or FP8 E4M3 rounding/clamping claim; on an all-zero group Lean's `ℝ` yields
`0 / 0 = 0` where hardware yields NaN). -/
def k8QuantOutSpec {G : Nat} (hG : 0 < G) (xs : Fin G → ℝ) (j : Fin G) : ℝ :=
  xs j / k8QuantScaleSpec hG xs

private theorem k8_col_lt_of_exact {n numGroups fp8Gsize : Nat}
    (hdivExact : numGroups * fp8Gsize = n) (g : Fin numGroups) (j : Fin fp8Gsize) :
    g.val * fp8Gsize + j.val < n := by
  have hg1 : g.val + 1 ≤ numGroups := g.isLt
  have hmul : (g.val + 1) * fp8Gsize ≤ numGroups * fp8Gsize := Nat.mul_le_mul_right fp8Gsize hg1
  rw [Nat.add_mul, Nat.one_mul, hdivExact] at hmul
  omega

/-- Rounded `BF16 -> FP32` group values seen by CTA `(row, g)` under `RoundingModel R`. -/
def k8RoundedGroup {m n numGroups fp8Gsize : Nat} (R : RoundingModel)
    (hdivExact : numGroups * fp8Gsize = n) (inp : Fin m → Fin n → ℝ)
    (row : Fin m) (g : Fin numGroups) (j : Fin fp8Gsize) : ℝ :=
  R.round .fp32 (inp row ⟨g.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact g j⟩)

/-- Execute a 2-D `Program` along a CTA schedule `sched` via `Program.execCta`. -/
def runExecSchedule2D {gridM numGroups : Nat} (R : RoundingModel) (support : Ops.GemmSupport)
    (p : Program) (sched : List (Fin gridM × Fin numGroups)) (s : DistState) :
    Except String DistState :=
  sched.foldlM (fun st rg => p.execCta R support ⟨0, [rg.1.val, rg.2.val]⟩ st) s

private def fragAddr (cta : Cta) (n : Lean.Name) (off : Nat) : Addr :=
  ⟨.fragment cta, ⟨n.toString⟩, off⟩

private def fragRegion (cta : Cta) (n : Lean.Name) (len : Nat) : Expr.Region :=
  { base := fragAddr cta n 0, axes := [⟨len, 1⟩], dtype := .fp32 }

private def k8Allocs (fp8Gsize : Nat) : List Allocation :=
  [⟨`group_frag, .fragment (.list [.integer fp8Gsize]) (.ident `T.float32)⟩,
   ⟨`absmax_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩]

private def k8Ctx (R : RoundingModel) (support : Ops.GemmSupport) (fp8Gsize r c : Nat) :
    Exec.Context :=
  ⟨.tileLang, R, support, k8Allocs fp8Gsize, ⟨0, [r, c]⟩, fun n => n.toString, []⟩

private def k8Frame0 (R : RoundingModel) (m n numGroups scaleRows r c : Nat) (s : DistState) :
    Expr.Frame :=
  { memory := s
    names := [(`row, .integer r), (`g, .integer c),
              (`Input, matView `Input m n .bf16),
              (`OutScale, matView `OutScale scaleRows numGroups .fp32),
              (`Out, matView `Out m n .fp32)]
    fixed := [`Input, `OutScale, `Out, `row, `g]
    floats := some (.real R) }

private def k8FrameAlloc (R : RoundingModel) (m n numGroups fp8Gsize scaleRows r c : Nat)
    (s : DistState) : Expr.Frame :=
  let cta : Cta := ⟨0, [r, c]⟩
  { memory := s
    names := [(`absmax_frag, .region (fragRegion cta `absmax_frag 1)),
              (`group_frag, .region (fragRegion cta `group_frag fp8Gsize)),
              (`row, .integer r), (`g, .integer c),
              (`Input, matView `Input m n .bf16),
              (`OutScale, matView `OutScale scaleRows numGroups .fp32),
              (`Out, matView `Out m n .fp32)]
    fixed := [`absmax_frag, `group_frag, `Input, `OutScale, `Out, `row, `g]
    floats := some (.real R) }

open private Alloc.mentionsAllocation Alloc.isAllocation
    from VeriTile.TileLang.DSL.Alloc in
private theorem k8QuantBound_allocations (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantBound m n numGroups fp8Gsize gridM scaleRows).allocations = .ok (k8Allocs fp8Gsize) := by
  unfold Program.allocations
  simp only [k8QuantBound, k8QuantBody, k8Allocs, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Params.writtenList,
    Params.writtenNames, Params.placeTargets, Params.placeCoords, Params.valueCoords,
    Params.valuesCoords, Params.argumentsCoords, Alloc.isAllocation, Alloc.form,
    List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation
    from VeriTile.TileLang.DSL.Alloc in
private theorem k8QuantNegDropScaleRowGuardBound_allocations
    (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM scaleRows).allocations =
      .ok (k8Allocs fp8Gsize) := by
  unfold Program.allocations
  simp only [k8QuantNegDropScaleRowGuardBound, k8QuantNegDropScaleRowGuardBody, k8Allocs,
    Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames,
    Params.statementNames, Params.writtenList, Params.writtenNames, Params.placeTargets,
    Params.placeCoords, Params.valueCoords, Params.valuesCoords, Params.argumentsCoords,
    Alloc.isAllocation, Alloc.form, List.any, List.cons_append,
    List.flatMap, List.map, List.append_nil, List.nil_append, Bool.false_or,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation
    from VeriTile.TileLang.DSL.Alloc in
private theorem k8QuantNegNoFp8MaxInvBound_allocations
    (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantNegNoFp8MaxInvBound m n numGroups fp8Gsize gridM scaleRows).allocations =
      .ok (k8Allocs fp8Gsize) := by
  unfold Program.allocations
  simp only [k8QuantNegNoFp8MaxInvBound, k8QuantNegNoFp8MaxInvBody, k8Allocs,
    Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames,
    Params.statementNames, Params.writtenList, Params.writtenNames, Params.placeTargets,
    Params.placeCoords, Params.valueCoords, Params.valuesCoords, Params.argumentsCoords,
    Alloc.isAllocation, Alloc.form, List.any, List.cons_append,
    List.flatMap, List.map, List.append_nil, List.nil_append, Bool.false_or,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Exec.tensorsAt Exec.runCta from VeriTile.TileLang.Exec.Cta in
private theorem runK8LikeExec (p : Program) (fname : Lean.Name) (body : List Statement)
    (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM scaleRows : Nat)
    (hgmPos : 0 < gridM) (hgmLe : gridM ≤ 2 ^ 31)
    (hngPos : 0 < numGroups) (hngLe : numGroups ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (row : Fin gridM) (g : Fin numGroups)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `Input, .required `OutScale],
      body := [
        .annotate `Input (.list [.integer m, .integer n]) (.ident `T.bfloat16),
        .annotate `OutScale (.list [.integer scaleRows, .integer numGroups]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)] [`row, `g] body,
        .ret (.ident `Out)] })
    (halloc : p.allocations = .ok (k8Allocs fp8Gsize)) :
    p.execCta R support ⟨0, [row.val, g.val]⟩ s =
      (do let f ← Exec.execStmts (k8Ctx R support fp8Gsize row.val g.val)
            (k8Frame0 R m n numGroups scaleRows row.val g.val s) body
          pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer gridM, .integer numGroups], [`row, `g],
      [.integer 128, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  have hpre : Params.readPrelude {} [
      .annotate `Input (.list [.integer m, .integer n]) (.ident `T.bfloat16),
      .annotate `OutScale (.list [.integer scaleRows, .integer numGroups]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`Input, .list [.integer m, .integer n], .ident `T.bfloat16),
                            (`OutScale, .list [.integer scaleRows, .integer numGroups], .ident `T.float32)],
            created := [(`Out, .list [.integer m, .integer n], .ident `T.float32)] } := rfl
  have hgm1 : decide (0 < gridM) = Bool.true := decide_eq_true hgmPos
  have hgm2 : decide (gridM ≤ 2 ^ 31) = Bool.true := decide_eq_true hgmLe
  have hng1 : decide (0 < numGroups) = Bool.true := decide_eq_true hngPos
  have hng2 : decide (numGroups ≤ 2 ^ 31) = Bool.true := decide_eq_true hngLe
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hrb : decide (row.val < gridM) = Bool.true := decide_eq_true row.isLt
  have hgb : decide (g.val < numGroups) = Bool.true := decide_eq_true g.isLt
  have hprep : Exec.prepare p 0 = .ok ⟨[gridM, numGroups], [`row, `g],
      [(`Input, matView `Input m n .bf16),
       (`OutScale, matView `OutScale scaleRows numGroups .fp32),
       (`Out, matView `Out m n .fp32)],
      k8Allocs fp8Gsize, body⟩ := by
    unfold Exec.prepare
    rw [hacc, hp, hctx, halloc]
    simp only [Params.preludeOf, Exec.tensorsAt, hpre, Exec.region, Expr.denseAxes,
      List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, List.lookup, List.map, List.prod, List.foldr, List.nil_append,
      List.cons_append, Nat.mul_one, hgm1, hgm2, hng1, hng2, Bool.and_true, ↓reduceIte,
      Bind.bind, Except.bind, Pure.pure, Except.pure, beq_self_eq_true,
      show decide (128 > 0) = Bool.true from rfl,
      show decide (1 > 0) = Bool.true from rfl,
      show (`OutScale == `Input) = Bool.false from rfl]
    rfl
  unfold Program.execCta
  rw [hmode, hprep]
  simp only [Bind.bind, Except.bind, Exec.runCta, List.length, List.zip, List.zipWith, List.all,
    hrank, hrb, hgb, beq_self_eq_true, Bool.and_true, ↓reduceIte]
  rfl

private theorem k8_step_allocs (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize scaleRows r c : Nat) (s : DistState) :
    let ctx := k8Ctx R support fp8Gsize r c
    let f0 := k8Frame0 R m n numGroups scaleRows r c s
    Exec.execStmt ctx f0
      (.assign (.variable `group_frag)
        (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)])) =
      .ok { f0 with
        names := (`group_frag, .region (fragRegion ⟨0, [r, c]⟩ `group_frag fp8Gsize)) :: f0.names
        fixed := `group_frag :: f0.fixed } := by
  simp only [k8Ctx, k8Allocs, Exec.execStmt_assign, List.find?, beq_self_eq_true, Exec.allocate,
    Exec.region, Expr.denseAxes, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
    List.prod, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

private theorem k8_step_alloc_absmax (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize scaleRows r c : Nat) (s : DistState) :
    let ctx := k8Ctx R support fp8Gsize r c
    let f0 := k8Frame0 R m n numGroups scaleRows r c s
    let f1 : Expr.Frame := { f0 with
      names := (`group_frag, .region (fragRegion ⟨0, [r, c]⟩ `group_frag fp8Gsize)) :: f0.names
      fixed := `group_frag :: f0.fixed }
    Exec.execStmt ctx f1
      (.assign (.variable `absmax_frag)
        (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok (k8FrameAlloc R m n numGroups fp8Gsize scaleRows r c s) := by
  simp only [k8Ctx, k8Allocs, Exec.execStmt_assign, List.find?, beq_self_eq_true,
    show (`group_frag == `absmax_frag) = Bool.false from rfl, Exec.allocate,
    Exec.region, Expr.denseAxes, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
    List.prod, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

private theorem frag_mem_cells_iff (cta : Cta) (name : Lean.Name) (len : Nat) (p : Addr) :
    p ∈ (fragRegion cta name len).cells ↔ ∃ j < len, p = fragAddr cta name j := by
  rw [Expr.mem_cells, Expr.Region.addrs, List.mem_map]
  constructor
  · rintro ⟨idx, hidx, rfl⟩
    have hb := Expr.mem_indices.1 hidx
    cases idx with
    | nil => simp [Expr.inBounds, Expr.Region.extents, fragRegion] at hb
    | cons j rest =>
      cases rest with
      | nil =>
        simp [Expr.inBounds, Expr.Region.extents, fragRegion] at hb
        exact ⟨j, hb, by simp [Expr.Region.addrAt, Expr.offsetOf, fragAddr, fragRegion]⟩
      | cons _ _ => simp [Expr.inBounds, Expr.Region.extents, fragRegion] at hb
  · rintro ⟨j, hj, rfl⟩
    refine ⟨[j], Expr.mem_indices.2 ?_, ?_⟩
    · simp [Expr.inBounds, Expr.Region.extents, fragRegion, hj]
    · simp [Expr.Region.addrAt, Expr.offsetOf, fragAddr, fragRegion]

private theorem k8_step_clear (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize scaleRows r c : Nat) (s : DistState) :
    let ctx := k8Ctx R support fp8Gsize r c
    let f := k8FrameAlloc R m n numGroups fp8Gsize scaleRows r c s
    let cta : Cta := ⟨0, [r, c]⟩
    ∃ s1, Exec.execStmt ctx f (.invoke `T.clear [.pos (.ident `group_frag)]) = .ok { f with memory := s1 } ∧
      s1.numRanks = s.numRanks ∧
      (∀ j < fp8Gsize, s1.cell (fragAddr cta `group_frag j) = .of .fp32 (some 0)) ∧
      (∀ a : Addr, a.space ≠ .fragment cta → s1.cell a = s.cell a) := by
  intro ctx f cta
  have hcon : Exec.contractFor ctx f (.invoke `T.clear [.pos (.ident `group_frag)]) =
      .ok (Ops.clearContract (.cta cta) (fragRegion cta `group_frag fp8Gsize)) := by
    simp only [Exec.contractFor, Statement.tileOpAt_tileLang, ctx, k8Ctx, f, k8FrameAlloc]
    with_unfolding_all rfl
  have hok : Ops.FillOk (.cta cta) (fragRegion cta `group_frag fp8Gsize) (.of .fp32 (some 0)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible]
    simp [fragRegion, fragAddr, Accessible, Agent.within, Agent.cta?]
  have hrun : ∃ s1, (Ops.clearContract (.cta cta) (fragRegion cta `group_frag fp8Gsize)).run s = some s1 :=
    Option.isSome_iff_exists.1 (by simp [Ops.Contract.run, Ops.clearContract, Ops.fillContract, Ops.writeContract]; exact hok)
  obtain ⟨s1, hs1⟩ := hrun
  have hnr : s1.numRanks = s.numRanks := by
    have ⟨_, heq⟩ := (Ops.Contract.run_eq_some_iff _).1 hs1
    rw [← heq]; rfl
  refine ⟨s1, ?_, hnr, ?_, ?_⟩
  · rw [Exec.execStmt_invoke, hcon]
    simp only [Bind.bind, Except.bind, f, k8FrameAlloc, hs1, Pure.pure, Except.pure]
  · intro j hj
    have hmem : fragAddr cta `group_frag j ∈ (fragRegion cta `group_frag fp8Gsize).cells :=
      (frag_mem_cells_iff cta `group_frag fp8Gsize _).2 ⟨j, hj, rfl⟩
    simpa [BlockState.defaultCarrier] using Ops.clearContract_read (.cta cta) hs1 hmem
  · intro a hne
    have hnotW : a ∉ (Ops.clearContract (.cta cta) (fragRegion cta `group_frag fp8Gsize)).writes s := by
      intro hmem
      have hmem' : a ∈ (fragRegion cta `group_frag fp8Gsize).cells := hmem
      obtain ⟨j, _, rfl⟩ := (frag_mem_cells_iff cta `group_frag fp8Gsize a).1 hmem'
      exact hne rfl
    exact (Ops.clearContract_sound (.cta cta) (fragRegion cta `group_frag fp8Gsize)).frame hs1 hnotW

private theorem k8_select_input_slice (m n fp8Gsize r g : Nat)
    (hr : r < m) (hhi : (g + 1) * fp8Gsize ≤ n) :
    Expr.Region.select { base := addr `Input 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .bf16 }
      [.point (r : Int), .range (some ((g : Int) * fp8Gsize)) (some (((g : Int) + 1) * fp8Gsize))] =
      .ok { base := addr `Input (r * n + g * fp8Gsize), axes := [⟨fp8Gsize, 1⟩], dtype := .bf16 } := by
  unfold Expr.Region.select
  have hr0 : (0 : Int) ≤ (r : Int) := Int.natCast_nonneg r
  have hrlt : (r : Int) < (m : Int) := Int.ofNat_lt.mpr hr
  have hg0 : (0 : Int) ≤ (g : Int) * (fp8Gsize : Int) := by positivity
  have hle : (g : Int) * (fp8Gsize : Int) ≤ ((g : Int) + 1) * (fp8Gsize : Int) := by nlinarith
  have hhi' : ((g : Int) + 1) * (fp8Gsize : Int) ≤ (n : Int) := by exact_mod_cast hhi
  have hsub : (((g : Int) + 1) * (fp8Gsize : Int) - (g : Int) * (fp8Gsize : Int)).toNat = fp8Gsize := by
    have : ((g : Int) + 1) * (fp8Gsize : Int) - (g : Int) * (fp8Gsize : Int) = (fp8Gsize : Int) := by ring
    rw [this, Int.toNat_natCast]
  have htoNat : ((g : Int) * (fp8Gsize : Int)).toNat = g * fp8Gsize := by
    rw [← Int.natCast_mul, Int.toNat_natCast]
  simp [List.zip, List.zipWith, hr0, hrlt, hg0, hle, hhi', hsub, htoNat, Int.toNat_natCast,
    addr, Bind.bind, Except.bind, Pure.pure, Except.pure]

private theorem k8_copy_admits (cta : Cta) (hcr : cta.rank = 0) (baseOff fp8Gsize : Nat) :
    Ops.copyAdmits (.cta cta)
      { base := addr `Input baseOff, axes := [⟨fp8Gsize, 1⟩], dtype := .bf16 }
      (fragRegion cta `group_frag fp8Gsize) = Bool.true := by
  unfold Ops.copyAdmits
  have hsp : Ops.copySpace cta (addr `Input baseOff).space = Bool.true := by
    simp [Ops.copySpace, addr, hcr]
  have hsp2 : Ops.copySpace cta (fragRegion cta `group_frag fp8Gsize).base.space = Bool.true := by
    simp [Ops.copySpace, fragRegion, fragAddr]
  have hdis : ({ base := addr `Input baseOff, axes := [⟨fp8Gsize, 1⟩], dtype := .bf16 } : Expr.Region).addrs.all
      (fun p => !(fragRegion cta `group_frag fp8Gsize).addrs.contains p) = Bool.true := by
    rw [List.all_eq_true]
    intro p hp
    rw [Bool.not_eq_true']
    cases hcont : (fragRegion cta `group_frag fp8Gsize).addrs.contains p with
    | false => rfl
    | true =>
      have hq : p ∈ (fragRegion cta `group_frag fp8Gsize).addrs := List.contains_iff_mem.mp hcont
      have hs1 := Expr.space_of_mem_addrs hp
      have hs2 := Expr.space_of_mem_addrs hq
      rw [hs1] at hs2
      simp [addr, fragRegion, fragAddr] at hs2
  have hnd : ((Ops.copyIndices (fragRegion cta `group_frag fp8Gsize)).map
      (fun j => (fragRegion cta `group_frag fp8Gsize).addrAt
        (Expr.expand (fragRegion cta `group_frag fp8Gsize).extents j))).Nodup := by
    by_cases h1 : fp8Gsize = 1
    · subst h1
      simp [Ops.copyIndices, Expr.Region.extents, fragRegion, Expr.squeeze, Expr.indices]
    · have hsq : Expr.squeeze (fragRegion cta `group_frag fp8Gsize).extents = [fp8Gsize] := by
        simp [Expr.Region.extents, fragRegion, Expr.squeeze, h1]
      have hind : Ops.copyIndices (fragRegion cta `group_frag fp8Gsize) =
          (List.range fp8Gsize).map (fun j => [j]) := by
        simp only [Ops.copyIndices, hsq, Expr.indices, List.map_cons, List.map_nil]
        induction (List.range fp8Gsize) with
        | nil => rfl
        | cons x xs ih => simp [ih]
      rw [hind, List.map_map]
      have hfn : ((fun j => (fragRegion cta `group_frag fp8Gsize).addrAt
          (Expr.expand (fragRegion cta `group_frag fp8Gsize).extents j)) ∘ (fun j => [j])) =
          (fun j => fragAddr cta `group_frag j) := by
        funext j
        simp [Expr.Region.extents, fragRegion, Expr.expand, h1, Expr.Region.addrAt,
          Expr.offsetOf, fragAddr]
      rw [hfn]
      exact List.Nodup.map (fun a b hab => by simpa [fragAddr] using congrArg Addr.offset hab)
        List.nodup_range
  dsimp only [Agent.cta?]
  rw [hsp, hsp2, hdis, decide_eq_true hnd]
  simp only [Ops.copyDTypes, Ops.castDType, Expr.Region.extents, fragRegion, Ops.isFragment,
    addr, fragAddr, Bool.and_true, Bool.or_true, Bool.true_or, Bool.not_false,
    beq_self_eq_true]

open private Ops.copyOperand from VeriTile.TileLang.Exec.Library in
private theorem k8_step_copy (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize scaleRows : Nat)
    (hdivExact : numGroups * fp8Gsize = n)
    (row : Fin m) (g : Fin numGroups) (s : DistState)
    (inp : Fin m → Fin n → ℝ)
    (hIn : ∀ j : Fin fp8Gsize,
      s.cell (addr `Input (row.val * n + g.val * fp8Gsize + j.val)) =
        .of .bf16 (some (inp row ⟨g.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact g j⟩))) :
    let ctx := k8Ctx R support fp8Gsize row.val g.val
    let f := k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s
    let cta : Cta := ⟨0, [row.val, g.val]⟩
    ∃ s2, Exec.execStmt ctx f
        (.invoke `T.copy
          [.pos (.index `Input [.atIndex (.ident `row),
            .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                   (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
           .pos (.ident `group_frag)]) = .ok { f with memory := s2 } ∧
      s2.numRanks = s.numRanks ∧
      (∀ j : Fin fp8Gsize,
        s2.cell (fragAddr cta `group_frag j.val) =
          .of .fp32 (some (k8RoundedGroup R hdivExact inp row g j))) ∧
      (∀ a : Addr, a.space ≠ .fragment cta → s2.cell a = s.cell a) := by
  intro ctx f cta
  have hhi : (g.val + 1) * fp8Gsize ≤ n := by
    have h1 : (g.val + 1) * fp8Gsize ≤ numGroups * fp8Gsize := Nat.mul_le_mul_right fp8Gsize g.isLt
    omega
  let srcR : Expr.Region :=
    { base := addr `Input (row.val * n + g.val * fp8Gsize), axes := [⟨fp8Gsize, 1⟩], dtype := .bf16 }
  let dstR : Expr.Region := fragRegion cta `group_frag fp8Gsize
  have hcon : Exec.contractFor ctx f
      (.invoke `T.copy
        [.pos (.index `Input [.atIndex (.ident `row),
          .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                 (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
         .pos (.ident `group_frag)]) =
      .ok (Ops.copyContract R (.cta cta) srcR dstR) := by
    have hsel := k8_select_input_slice m n fp8Gsize row.val g.val row.isLt hhi
    let srcVal : Value := .index `Input [.atIndex (.ident `row),
      .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
             (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]
    let callVal : TileOpCall := {
      contract := `T.copy,
      operands := [(`src, some srcVal), (`dst, some (.ident `group_frag))] }
    have hcall : (Statement.invoke `T.copy [.pos srcVal, .pos (.ident `group_frag)]).tileOpAt .tileLang =
        .ok callVal := by
      rw [Statement.tileOpAt_tileLang]
      with_unfolding_all rfl
    have hev : Ops.evalSubscripts f.names [.atIndex (.ident `row),
        .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
               (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))] =
        .ok [.point (row.val : Int),
             .range (some ((g.val : Int) * fp8Gsize)) (some (((g.val : Int) + 1) * fp8Gsize))] := by
      with_unfolding_all rfl
    have hsrc : Ops.copySide .tileLang f.names (callVal.operand? `src) (callVal.operand? `dst) = .ok srcR := by
      have h1 : Ops.copySide .tileLang f.names (callVal.operand? `src) (callVal.operand? `dst) =
          Ops.copyOperand f.names (some srcVal) := by with_unfolding_all rfl
      rw [h1]
      have h2 : Ops.copyOperand f.names (some srcVal) =
          (do let subs ← Ops.evalSubscripts f.names [.atIndex (.ident `row),
                .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                       (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]
              ({ base := addr `Input 0, axes := [⟨m, n⟩, ⟨n, 1⟩], dtype := .bf16 } : Expr.Region).select subs) := by
        with_unfolding_all rfl
      rw [h2, hev]
      exact hsel
    have hdst : Ops.copySide .tileLang f.names (callVal.operand? `dst) (callVal.operand? `src) = .ok dstR := by
      with_unfolding_all rfl
    unfold Exec.contractFor
    dsimp only [ctx, k8Ctx]
    rw [hcall]
    have hpe : ((callVal.operand? `src_pe).isSome || (callVal.operand? `dst_pe).isSome) = Bool.false := by
      with_unfolding_all rfl
    have hct : callVal.contract = `T.copy := rfl
    simp only [hct, Ops.libraryAt, Ops.copyBuilder, hpe, Bool.false_eq_true, ↓reduceIte,
      hsrc, hdst, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hadm : Ops.copyAdmits (.cta cta) srcR dstR = Bool.true :=
    k8_copy_admits cta rfl (row.val * n + g.val * fp8Gsize) fp8Gsize
  obtain ⟨s2, hs2⟩ := Option.isSome_iff_exists.1
    (by rw [Ops.copyContract_run_isSome R (.cta cta) srcR dstR s]; exact hadm)
  have hnr : s2.numRanks = s.numRanks := by
    have ⟨_, heq⟩ := (Ops.Contract.run_eq_some_iff _).1 hs2
    rw [← heq]; rfl
  refine ⟨s2, ?_, hnr, ?_, ?_⟩
  · rw [Exec.execStmt_invoke, hcon]
    simp only [Bind.bind, Except.bind, f, k8FrameAlloc, Pure.pure, Except.pure]
    rw [hs2]
  · intro j
    have hss : srcR.select [.point (j.val : Int)] =
        .ok { base := addr `Input (row.val * n + g.val * fp8Gsize + j.val), axes := [], dtype := .bf16 } := by
      simpa [srcR, addr] using region_select_1d (addr `Input (row.val * n + g.val * fp8Gsize)) fp8Gsize j.val .bf16 j.isLt
    have hds : dstR.select [.point (j.val : Int)] =
        .ok { base := fragAddr cta `group_frag j.val, axes := [], dtype := .fp32 } := by
      simpa [dstR, fragRegion, fragAddr] using region_select_1d (fragAddr cta `group_frag 0) fp8Gsize j.val .fp32 j.isLt
    have hrc := Ops.copyContract_read_cast R (.cta cta) (sf := .bf16) (df := .fp32)
      rfl rfl (by simp [srcR, dstR, fragRegion]) rfl hs2 (idx := [j.val]) hss hds
    rw [hIn j] at hrc
    simpa [Ops.readFloat, Ops.floatCell, MemCell.readAs, MemCell.of, FloatDType.toWithBot,
      FloatDType.ofWithBot, RoundingModel.roundW, k8RoundedGroup] using hrc
  · intro a hne
    have hnotW : a ∉ (Ops.copyContract R (.cta cta) srcR dstR).writes s := by
      intro hw
      have hsub := Ops.copyContract_writes_subset R (.cta cta) srcR dstR s hw
      obtain ⟨j, _, rfl⟩ := (frag_mem_cells_iff cta `group_frag fp8Gsize a).1 hsub
      exact hne rfl
    exact (Ops.copyContract_sound R (.cta cta) srcR dstR).frame hs2 hnotW

private theorem foldl_absmax_some (l : List ℝ) (acc : ℝ) :
    (l.map (fun x => (some x : WithBot ℝ))).foldl
        (fun a y => Ops.lift₂ Max.max a (WithBot.map (fun x : ℝ => |x|) y)) (some acc)
      = some (l.foldl (fun a y => max a |y|) acc) := by
  induction l generalizing acc with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.foldl_cons, Ops.lift₂]
    exact ih (max acc |x|)

private theorem foldl_max_eq_sup'_aux :
    ∀ (k : Nat) (f : Nat → ℝ),
      ((List.range k).map (fun i => f (i + 1))).foldl (fun a y => max a |y|) |f 0| =
        (Finset.univ : Finset (Fin (k + 1))).sup' ⟨⟨0, Nat.zero_lt_succ k⟩, Finset.mem_univ _⟩
          (fun j => |f j.val|)
  | 0, f => by simp
  | k + 1, f => by
    rw [List.range_succ, List.map_append, List.foldl_append, List.map_singleton, List.foldl_cons,
      List.foldl_nil, foldl_max_eq_sup'_aux k f]
    apply le_antisymm
    · apply max_le
      · apply Finset.sup'_le
        intro j _
        exact Finset.le_sup' (fun i : Fin (k + 2) => |f i.val|)
          (Finset.mem_univ ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩)
      · exact Finset.le_sup' (fun i : Fin (k + 2) => |f i.val|)
          (Finset.mem_univ ⟨k + 1, Nat.lt_succ_self _⟩)
    · apply Finset.sup'_le
      intro i _
      by_cases hlast : i.val = k + 1
      · rw [hlast]; exact le_max_right _ _
      · have hlt : i.val < k + 1 := by omega
        exact le_trans (Finset.le_sup' (fun j : Fin (k + 1) => |f j.val|)
          (Finset.mem_univ ⟨i.val, hlt⟩)) (le_max_left _ _)

private theorem reduceKind_absmax_fold_eq_sup' {G : Nat} (hG : 0 < G) (xs : Fin G → ℝ) :
    Ops.ReduceKind.absmax.fold
      ((List.range G).map (fun j => (if h : j < G then some (xs ⟨j, h⟩) else ⊥ : WithBot ℝ))) =
      some (k8GroupAbsmax hG xs) := by
  cases G with
  | zero => exact absurd hG (Nat.lt_irrefl 0)
  | succ k =>
    let f : Nat → ℝ := fun j => if h : j < k + 1 then xs ⟨j, h⟩ else 0
    have hmap : ((List.range (k + 1)).map
          (fun j => (if h : j < k + 1 then some (xs ⟨j, h⟩) else ⊥ : WithBot ℝ))) =
        (some (f 0) : WithBot ℝ) :: ((List.range k).map (fun i => (some (f (i + 1)) : WithBot ℝ))) := by
      rw [List.range_succ_eq_map, List.map_cons, List.map_map]
      refine congrArg₂ List.cons ?_ ?_
      · simp [f]
      · apply List.map_congr_left
        intro i hi
        have hik : i < k := List.mem_range.1 hi
        simp [f, hik]
    rw [hmap]
    unfold Ops.ReduceKind.fold
    have hpre : Ops.ReduceKind.absmax.pre = fun x : ℝ => |x| := rfl
    have hop : Ops.ReduceKind.absmax.op = Max.max := rfl
    rw [hpre, hop]
    have hfold : ((List.range k).map (fun i => (some (f (i + 1)) : WithBot ℝ))).foldl
        (fun acc y => Ops.lift₂ Max.max acc (WithBot.map (fun x : ℝ => |x|) y)) (some |f 0|) =
        some (((List.range k).map (fun i => f (i + 1))).foldl (fun a y => max a |y|) |f 0|) := by
      have h1 := foldl_absmax_some ((List.range k).map (fun i => f (i + 1))) |f 0|
      rw [List.map_map] at h1
      exact h1
    change ((List.range k).map (fun i => (some (f (i + 1)) : WithBot ℝ))).foldl
        (fun acc y => Ops.lift₂ Max.max acc (WithBot.map (fun x : ℝ => |x|) y)) (some |f 0|) =
        some (k8GroupAbsmax hG xs)
    rw [hfold, foldl_max_eq_sup'_aux k f]
    congr 1
    unfold k8GroupAbsmax
    apply Finset.sup'_congr _ rfl
    intro j _
    simp [f, Nat.le_of_lt_succ j.isLt]

private theorem k8_step_reduce_absmax (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize scaleRows r c : Nat) (hgPos : 0 < fp8Gsize)
    (s : DistState) (xs : Fin fp8Gsize → ℝ)
    (hFrag : ∀ j : Fin fp8Gsize, s.cell (fragAddr ⟨0, [r, c]⟩ `group_frag j.val) = .of .fp32 (some (xs j))) :
    let ctx := k8Ctx R support fp8Gsize r c
    let f := k8FrameAlloc R m n numGroups fp8Gsize scaleRows r c s
    let cta : Cta := ⟨0, [r, c]⟩
    ∃ s3, Exec.execStmt ctx f
        (.invoke `T.reduce_absmax
          [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
           .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
        .ok { f with memory := s3 } ∧
      s3.numRanks = s.numRanks ∧
      s3.cell (fragAddr cta `absmax_frag 0) = .of .fp32 (some (k8GroupAbsmax hgPos xs)) ∧
      (∀ j : Fin fp8Gsize, s3.cell (fragAddr cta `group_frag j.val) = .of .fp32 (some (xs j))) ∧
      (∀ a : Addr, a.space ≠ .fragment cta → s3.cell a = s.cell a) := by
  intro ctx f cta
  let srcR : Expr.Region := fragRegion cta `group_frag fp8Gsize
  let dstR : Expr.Region := fragRegion cta `absmax_frag 1
  have hcon : Exec.contractFor ctx f
      (.invoke `T.reduce_absmax
        [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
         .keyword `dim (.integer 0), .keyword `clear (.boolean true)]) =
      .ok (Ops.reduceContract .absmax (.cta cta) srcR dstR 0 true) := by
    unfold Exec.contractFor
    dsimp only [ctx, k8Ctx]
    rw [Statement.tileOpAt_tileLang]
    simp only [f, k8FrameAlloc]
    with_unfolding_all rfl
  have hok : Ops.ReduceOk (.cta cta) srcR dstR 0 := by
    refine ⟨by simp [srcR, fragRegion], Or.inr (by simp [srcR, dstR, fragRegion]),
      by simpa [srcR, fragRegion, Expr.Region.extents] using hgPos,
      by simp [srcR, fragRegion, Ops.floatDType?], by simp [dstR, fragRegion, Ops.floatDType?],
      by simp [srcR, dstR, fragRegion, fragAddr, Ops.reduceSpaces],
      rfl, ?_, ?_, ?_⟩
    · rw [ViewName.visible_iff_accessible]; simp [srcR, fragRegion, fragAddr, Accessible, Agent.within, Agent.cta?]
    · rw [ViewName.visible_iff_accessible]; simp [dstR, fragRegion, fragAddr, Accessible, Agent.within, Agent.cta?]
    · simp [dstR, fragRegion, Expr.Region.extents, Expr.indices]
  obtain ⟨s3, hs3⟩ := Option.isSome_iff_exists.1
    ((Ops.reduceContract_run_isSome .absmax (.cta cta) srcR dstR 0 true s).2 hok)
  have hnr : s3.numRanks = s.numRanks := by
    have ⟨_, heq⟩ := (Ops.Contract.run_eq_some_iff _).1 hs3
    rw [← heq]; rfl
  refine ⟨s3, ?_, hnr, ?_, ?_, ?_⟩
  · rw [Exec.execStmt_invoke, hcon]
    simp only [Bind.bind, Except.bind, f, k8FrameAlloc, hs3, Pure.pure, Except.pure]
  · have hmem0 : ([0] : List Nat) ∈ Expr.indices dstR.extents := by
      simp [dstR, fragRegion, Expr.Region.extents, Expr.indices]
    have hrd := Ops.reduceContract_read .absmax (.cta cta) hs3 hmem0
    have hpt : dstR.pointAddr [0] = fragAddr cta `absmax_frag 0 := by
      simp [dstR, fragRegion, Expr.Region.pointAddr, fragAddr]
    rw [hpt] at hrd
    rw [hrd]
    unfold Ops.reduceValue Ops.reduceInputs
    have hext0 : srcR.extents.getD 0 0 = fp8Gsize := rfl
    have haxSrc : (fragRegion cta `group_frag fp8Gsize).axes.length = 1 := rfl
    have haxDst : (fragRegion cta `absmax_frag 1).axes.length = 1 := rfl
    simp only [hext0, srcR, dstR, Ops.floatDType?, Option.getD_some,
      ↓reduceIte, Ops.reduceSrcIdx, haxSrc, haxDst, Nat.lt_irrefl, List.set_cons_zero,
      show (fragRegion cta `group_frag fp8Gsize).dtype = .fp32 from rfl,
      show (fragRegion cta `absmax_frag 1).dtype = .fp32 from rfl]
    have hmapEq : (List.range fp8Gsize).map
        (fun j => Ops.readFloat .fp32 (s.cell ((fragRegion cta `group_frag fp8Gsize).pointAddr [j]))) =
        (List.range fp8Gsize).map (fun j => (if h : j < fp8Gsize then some (xs ⟨j, h⟩) else ⊥ : WithBot ℝ)) := by
      apply List.map_congr_left
      intro j hj
      have hjlt : j < fp8Gsize := List.mem_range.1 hj
      have hpa : (fragRegion cta `group_frag fp8Gsize).pointAddr [j] = fragAddr cta `group_frag j := by
        simp [fragRegion, Expr.Region.pointAddr, fragAddr]
      rw [hpa, hFrag ⟨j, hjlt⟩]
      simp [hjlt, Ops.readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
    rw [hmapEq, reduceKind_absmax_fold_eq_sup' hgPos xs]
    rfl
  · intro j
    have hnotW : fragAddr cta `group_frag j.val ∉ (Ops.reduceContract .absmax (.cta cta) srcR dstR 0 true).writes s := by
      rintro ⟨o, ho, heq⟩
      have hreg := congrArg (fun a => a.region.name) heq
      simp [dstR, fragRegion, Expr.Region.pointAddr, fragAddr] at hreg
      exact absurd hreg (DSL.atomicName_toString_ne : (`absmax_frag).toString ≠ (`group_frag).toString)
    rw [(Ops.reduceContract_sound .absmax (.cta cta) srcR dstR 0 true).frame hs3 hnotW]
    exact hFrag j
  · intro a hne
    have hnotW : a ∉ (Ops.reduceContract .absmax (.cta cta) srcR dstR 0 true).writes s := by
      rintro ⟨o, _, rfl⟩
      exact hne rfl
    exact (Ops.reduceContract_sound .absmax (.cta cta) srcR dstR 0 true).frame hs3 hnotW

private theorem k8GroupAbsmax_zero {G : Nat} (hG : 0 < G) :
    k8GroupAbsmax hG (fun _ => (0 : ℝ)) = 0 := by
  unfold k8GroupAbsmax
  apply le_antisymm
  · apply Finset.sup'_le; intro _ _; simp
  · exact le_trans (by simp) (Finset.le_sup' (f := fun _ : Fin G => |(0 : ℝ)|) (Finset.mem_univ ⟨0, hG⟩))

open private Expr.read Expr.lookupView Expr.integer Expr.floats Expr.scientific
    from VeriTile.TileLang.DSL.Expr in
private theorem eval_frag_1d_fp32 (f : Expr.Frame) (R : RoundingModel) (cta : Cta)
    (name : Lean.Name) (len idx : Nat) (idxExpr : Value) (hidx : idx < len) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hidxEval : Expr.eval f idxExpr = .ok (.integer idx))
    (hreg : f.names.lookup name = some (.region (fragRegion cta name len)))
    (hcell : f.memory.cell (fragAddr cta name idx) = .of .fp32 (some v)) :
    Expr.eval f (.index name [.atIndex idxExpr]) = .ok (.float .fp32 (some v)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, hidxEval, Expr.integer, hreg, fragRegion,
    region_select_1d (fragAddr cta name 0) len idx .fp32 hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ fragAddr cta name 0 with offset := (fragAddr cta name 0).offset + idx } : Addr) =
      fragAddr cta name idx := by simp [fragAddr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.floats Expr.scientific from VeriTile.TileLang.DSL.Expr in
private theorem eval_k8_fp8_max_inv (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.binary .div (.decimal "1.0") (.decimal "448.0")) =
      .ok (.float .real (some k8Fp8MaxInv)) := by
  have h1 : Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
    rw [Expr.eval]
    simp only [Expr.floats, hfl, show Expr.scientific "1.0" = some (10, true, 1) by decide,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    congr 3
    show OfScientific.ofScientific 10 true 1 = (1 : ℝ)
    norm_num
  have h448 : Expr.eval f (.decimal "448.0") = .ok (.float .real (some 448)) := by
    rw [Expr.eval]
    simp only [Expr.floats, hfl, show Expr.scientific "448.0" = some (4480, true, 1) by decide,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    congr 3
    show OfScientific.ofScientific 4480 true 1 = (448 : ℝ)
    norm_num
  rw [Expr.eval]
  · rw [h1, h448]
    simp only [hfl, Bind.bind, Except.bind]
    with_unfolding_all rfl
  all_goals intro h; cases h

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_k8_scale_mul (f : Expr.Frame) (R : RoundingModel) (a : ℝ)
    (hfl : f.floats = some (.real R))
    (ha : Expr.eval f (.index `absmax_frag [.atIndex (.integer 0)]) = .ok (.float .fp32 (some a))) :
    Expr.eval f (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
        (.binary .div (.decimal "1.0") (.decimal "448.0"))) =
      .ok (.float .fp32 (some (a * k8Fp8MaxInv))) := by
  rw [Expr.eval]
  · rw [ha, eval_k8_fp8_max_inv f R hfl]
    simp only [hfl, Bind.bind, Except.bind]
    with_unfolding_all rfl
  all_goals intro h; cases h

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_fp32_div_real (f : Expr.Frame) (R : RoundingModel) (x y : Value) (vx vy : ℝ)
    (hfl : f.floats = some (.real R))
    (hx : Expr.eval f x = .ok (.float .fp32 (some vx)))
    (hy : Expr.eval f y = .ok (.float .fp32 (some vy))) :
    Expr.eval f (.binary .div x y) = .ok (.float .fp32 (some (vx / vy))) := by
  rw [Expr.eval]
  · rw [hx, hy]
    simp only [hfl, Bind.bind, Except.bind]
    with_unfolding_all rfl
  all_goals intro h; cases h

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store_2d_fp32 (f : Expr.Frame) (R : RoundingModel)
    (outName : Lean.Name) (rows cols r c : Nat) (rExpr cExpr rhs : Value)
    (hr : r < rows) (hc : c < cols) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hrEval : Expr.eval f rExpr = .ok (.integer r))
    (hcEval : Expr.eval f cExpr = .ok (.integer c))
    (hreg : f.names.lookup outName = some (matView outName rows cols .fp32))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index outName [.atIndex rExpr, .atIndex cExpr]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr outName (r * cols + c))
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some v))) } := by
  have haddr : ({ addr outName 0 with offset := (addr outName 0).offset + r * cols + c } : Addr) =
      addr outName (r * cols + c) := by simp [addr]
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, hrEval, hcEval,
    Expr.integer, hreg, matView,
    region_select_2d (addr outName 0) rows cols r c .fp32 hr hc,
    haddr, Expr.floats, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.assign Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem step_store_2d_fp32_oob_row (f : Expr.Frame)
    (outName : Lean.Name) (rows cols r c : Nat) (rExpr cExpr rhs : Value)
    (hr : rows ≤ r) (v : ℝ)
    (hrEval : Expr.eval f rExpr = .ok (.integer r))
    (hcEval : Expr.eval f cExpr = .ok (.integer c))
    (hreg : f.names.lookup outName = some (matView outName rows cols .fp32))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index outName [.atIndex rExpr, .atIndex cExpr]) rhs) =
      .error "element index outside region" := by
  have hsel : Expr.Region.select { base := addr outName 0, axes := [⟨rows, cols⟩, ⟨cols, 1⟩], dtype := .fp32 }
      [.point (r : Int), .point (c : Int)] = .error "element index outside region" := by
    unfold Expr.Region.select
    have hnot : ¬ ((r : Int) < (rows : Int)) := by omega
    simp only [List.length, beq_self_eq_true, ↓reduceIte, List.zip, List.zipWith,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [forIn_pair_except]
    simp [hnot, Bind.bind, Except.bind]
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, hrEval, hcEval,
    Expr.integer, hreg, matView, hsel, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_row_lt (f : Expr.Frame) (r m : Nat) (hm : m < 2 ^ 31)
    (hr : f.names.lookup `row = some (.integer (r : Int))) :
    Expr.eval f (.binary .lt (.ident `row) (.integer m)) = .ok (.boolean (decide (r < m))) := by
  rw [Expr.eval]
  · simp only [Expr.eval, hr, hm, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Int.ofNat_lt, Pure.pure, Except.pure]
  all_goals intro h; cases h

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_g_mul_add_j (f : Expr.Frame) (g fp8Gsize j : Nat)
    (hgLt : fp8Gsize < 2 ^ 31) (hsum : g * fp8Gsize + j < 2 ^ 31)
    (hgv : f.names.lookup `g = some (.integer (g : Int)))
    (hjv : f.names.lookup `j = some (.integer (j : Int))) :
    Expr.eval f (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j)) =
      .ok (.integer (((g * fp8Gsize + j : Nat) : Int))) := by
  have hmul : Expr.eval f (.binary .mul (.ident `g) (.integer fp8Gsize)) =
      .ok (.integer (((g * fp8Gsize : Nat) : Int))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, hgv, hgLt, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold Expr.binary
      simp only [Expr.intOf, Bool.or_self]
      have : (g : Int) * (fp8Gsize : Int) = ((g * fp8Gsize : Nat) : Int) := by exact_mod_cast rfl
      rw [this]
      exact signed_false_of_nat_lt (by omega)
    all_goals intro h; cases h
  rw [Expr.eval]
  · simp only [hmul, Expr.eval, hjv, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Bool.or_self]
    have : ((g * fp8Gsize : Nat) : Int) + (j : Int) = ((g * fp8Gsize + j : Nat) : Int) := by omega
    rw [this]
    exact signed_false_of_nat_lt hsum
  all_goals intro h; cases h

private theorem k8_parallel_loop_aux (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize scaleRows : Nat)
    (hn : n < 2 ^ 31) (hgLt : fp8Gsize < 2 ^ 31) (hdivExact : numGroups * fp8Gsize = n)
    (row : Fin m) (g : Fin numGroups) (xs : Fin fp8Gsize → ℝ) (sc : ℝ) :
    ∀ (k : Nat), k ≤ fp8Gsize → ∀ (s : DistState),
      (∀ j : Fin fp8Gsize, s.cell (fragAddr ⟨0, [row.val, g.val]⟩ `group_frag j.val) = .of .fp32 (some (xs j))) →
      let ctx := k8Ctx R support fp8Gsize row.val g.val
      let base := k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s
      let f : Expr.Frame := { base with names := (`scale, .float .fp32 (some sc)) :: base.names }
      let body : List Statement :=
        [.assign (.index `Out [.atIndex (.ident `row),
            .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
          (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]
      ∃ s', Exec.runParallel (Exec.execStmts ctx · body) [`j] f ((List.range k).map (fun j => [j])) =
          .ok { f with memory := s' } ∧
        s'.numRanks = s.numRanks ∧
        (∀ j : Fin fp8Gsize, j.val < k →
          s'.cell (addr `Out (row.val * n + g.val * fp8Gsize + j.val)) =
            Expr.storeCell R (.global 0) .fp32 .fp32 (some (xs j / sc))) ∧
        (∀ a : Addr, (∀ j : Fin fp8Gsize, j.val < k →
            a ≠ addr `Out (row.val * n + g.val * fp8Gsize + j.val)) → s'.cell a = s.cell a) := by
  intro k
  induction k with
  | zero =>
    intro _ s _
    exact ⟨s, rfl, rfl, (fun _ h => by omega), fun _ _ => rfl⟩
  | succ k ih =>
    intro hk s hFrag
    obtain ⟨s1, hrun1, hnr1, hout1, hfr1⟩ := ih (Nat.le_of_succ_le hk) s hFrag
    let jFin : Fin fp8Gsize := ⟨k, hk⟩
    have hFrag1 : s1.cell (fragAddr ⟨0, [row.val, g.val]⟩ `group_frag k) = .of .fp32 (some (xs jFin)) := by
      rw [hfr1 _ (fun _ _ heq => by have := congrArg Addr.space heq; cases this)]
      exact hFrag jFin
    let ctx := k8Ctx R support fp8Gsize row.val g.val
    let base := k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s
    let f : Expr.Frame := { base with names := (`scale, .float .fp32 (some sc)) :: base.names }
    let f1 : Expr.Frame := { f with memory := s1 }
    let fIter : Expr.Frame := { f1 with names := (`j, .integer k) :: f1.names, fixed := `j :: f1.fixed }
    have hcol : g.val * fp8Gsize + k < n := k8_col_lt_of_exact hdivExact g jFin
    have hj_eval : Expr.eval fIter (.ident `j) = .ok (.integer k) := by rw [Expr.eval]; rfl
    have hr_eval : Expr.eval fIter (.ident `row) = .ok (.integer row.val) := by rw [Expr.eval]; rfl
    have hc_eval : Expr.eval fIter (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j)) =
        .ok (.integer (((g.val * fp8Gsize + k : Nat) : Int))) :=
      eval_g_mul_add_j fIter g.val fp8Gsize k hgLt (by omega) rfl rfl
    have hgrp_eval : Expr.eval fIter (.index `group_frag [.atIndex (.ident `j)]) =
        .ok (.float .fp32 (some (xs jFin))) :=
      eval_frag_1d_fp32 fIter R ⟨0, [row.val, g.val]⟩ `group_frag fp8Gsize k (.ident `j) hk (xs jFin)
        rfl hj_eval rfl hFrag1
    have hsc_eval : Expr.eval fIter (.ident `scale) = .ok (.float .fp32 (some sc)) := by
      rw [Expr.eval]; rfl
    have hdiv_eval : Expr.eval fIter (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale)) =
        .ok (.float .fp32 (some (xs jFin / sc))) :=
      eval_fp32_div_real fIter R _ _ (xs jFin) sc rfl hgrp_eval hsc_eval
    have hst := step_store_2d_fp32 fIter R `Out m n row.val (g.val * fp8Gsize + k)
      (.ident `row) (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j)) _
      row.isLt hcol (xs jFin / sc) rfl hr_eval hc_eval rfl hdiv_eval
    let s2 := s1.putCell (addr `Out (row.val * n + (g.val * fp8Gsize + k)))
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (xs jFin / sc)))
    refine ⟨s2, ?_, ?_, ?_, ?_⟩
    · simp only [Exec.runParallel, List.range_succ, List.map_append, List.map_singleton,
        List.foldlM_append, List.foldlM_cons, List.foldlM_nil]
      dsimp only [Exec.runParallel] at hrun1
      rw [hrun1]
      simp only [Bind.bind, Except.bind, Exec.iteration, List.flatMap, List.flatten, List.append,
        List.map, List.zip, List.zipWith, List.cons_append, List.nil_append, Exec.execStmts_cons,
        Exec.execStmt_assign, Exec.execStmts_nil, Pure.pure, Except.pure]
      rw [show Expr.step
          { memory := s1,
            names := (`j, .integer k) :: (`scale, .float .fp32 (some sc)) :: base.names,
            fixed := `j :: base.fixed, floats := base.floats }
          (.assign (.index `Out [.atIndex (.ident `row),
              .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
            (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))) =
          .ok { fIter with memory := s2 } from hst]
    · simpa [s2, DistState.putCell] using hnr1
    · intro j hj
      by_cases hjk : j.val = k
      · have hjEq : j = jFin := Fin.ext hjk
        rw [hjEq]
        simp [jFin, s2, DistState.putCell, Nat.add_assoc]
      · have hne : row.val * n + g.val * fp8Gsize + j.val ≠ row.val * n + (g.val * fp8Gsize + k) := by omega
        simp only [s2, DistState.putCell]
        rw [Function.update_of_ne (addr_ne_of_offset_any hne)]
        exact hout1 j (by omega)
    · intro a ha
      have hnek : a ≠ addr `Out (row.val * n + (g.val * fp8Gsize + k)) := by
        simpa [Nat.add_assoc] using ha jFin (Nat.lt_succ_self k)
      simp only [s2, DistState.putCell]
      rw [Function.update_of_ne hnek]
      exact hfr1 a (fun j hj => ha j (Nat.lt_succ_of_lt hj))

private theorem k8_exec_common_prefix (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM scaleRows : Nat)
    (hmLt : m < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hdivExact : numGroups * fp8Gsize = n)
    (row : Fin gridM) (g : Fin numGroups) (s : DistState)
    (inp : Fin m → Fin n → ℝ)
    (hIn : ∀ hr : row.val < m, ∀ j : Fin fp8Gsize,
      s.cell (addr `Input (row.val * n + g.val * fp8Gsize + j.val)) =
        .of .bf16 (some (inp ⟨row.val, hr⟩ ⟨g.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact g j⟩))) :
    let ctx := k8Ctx R support fp8Gsize row.val g.val
    let f0 := k8Frame0 R m n numGroups scaleRows row.val g.val s
    let cta : Cta := ⟨0, [row.val, g.val]⟩
    let xs : Fin fp8Gsize → ℝ :=
      if hr : row.val < m then k8RoundedGroup R hdivExact inp ⟨row.val, hr⟩ g else fun _ => 0
    ∃ s3, Exec.execStmts ctx f0
        [.assign (.variable `group_frag)
           (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)]),
         .assign (.variable `absmax_frag)
           (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
         .invoke `T.clear [.pos (.ident `group_frag)],
         .branch (.binary .lt (.ident `row) (.integer m))
           [.invoke `T.copy
              [.pos (.index `Input [.atIndex (.ident `row),
                .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                       (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
               .pos (.ident `group_frag)]]
           [],
         .invoke `T.reduce_absmax
           [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
            .keyword `dim (.integer 0), .keyword `clear (.boolean true)]] =
        .ok (k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s3) ∧
      s3.numRanks = s.numRanks ∧
      s3.cell (fragAddr cta `absmax_frag 0) = .of .fp32 (some (k8GroupAbsmax hgPos xs)) ∧
      (∀ j : Fin fp8Gsize, s3.cell (fragAddr cta `group_frag j.val) = .of .fp32 (some (xs j))) ∧
      (∀ a : Addr, a.space ≠ .fragment cta → s3.cell a = s.cell a) := by
  intro ctx f0 cta xs
  rw [Exec.execStmts_cons, k8_step_allocs]
  simp only [Bind.bind, Except.bind]
  rw [Exec.execStmts_cons, k8_step_alloc_absmax]
  simp only [Bind.bind, Except.bind]
  obtain ⟨s1, hcl, hnr1, hfrag1, hgl1⟩ := k8_step_clear R support m n numGroups fp8Gsize scaleRows row.val g.val s
  rw [Exec.execStmts_cons, hcl]
  simp only [Bind.bind, Except.bind]
  have hf1eq : { k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s with memory := s1 } =
      k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s1 := rfl
  rw [hf1eq, Exec.execStmts_cons, execStmt_branch]
  have hlt := eval_row_lt (k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s1) row.val m hmLt rfl
  rw [hlt]
  simp only [Bind.bind, Except.bind]
  have hs2ex : ∃ s2,
      (if decide (row.val < m) = Bool.true then
        Exec.execStmts ctx (k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s1)
          [.invoke `T.copy
            [.pos (.index `Input [.atIndex (.ident `row),
              .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                     (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
             .pos (.ident `group_frag)]]
       else Exec.execStmts ctx (k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s1) []) =
        .ok (k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s2) ∧
      s2.numRanks = s.numRanks ∧
      (∀ j : Fin fp8Gsize, s2.cell (fragAddr cta `group_frag j.val) = .of .fp32 (some (xs j))) ∧
      (∀ a : Addr, a.space ≠ .fragment cta → s2.cell a = s.cell a) := by
    by_cases hr : row.val < m
    · simp only [hr, decide_true, ↓reduceIte, Exec.execStmts_cons, Exec.execStmts_nil]
      have hIn1 : ∀ j : Fin fp8Gsize,
          s1.cell (addr `Input (row.val * n + g.val * fp8Gsize + j.val)) =
            .of .bf16 (some (inp ⟨row.val, hr⟩ ⟨g.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact g j⟩)) := by
        intro j
        rw [hgl1 _ (by simp [addr])]
        exact hIn hr j
      obtain ⟨s2, hcp, hnr2, hfrag2, hgl2⟩ :=
        k8_step_copy R support m n numGroups fp8Gsize scaleRows hdivExact ⟨row.val, hr⟩ g s1 inp hIn1
      refine ⟨s2, ?_, hnr2.trans hnr1, ?_, fun a ha => (hgl2 a ha).trans (hgl1 a ha)⟩
      · rw [hcp]; rfl
      · intro j; simpa [xs, hr] using hfrag2 j
    · simp only [hr, decide_false, Bool.false_eq_true, ↓reduceIte, Exec.execStmts_nil]
      refine ⟨s1, rfl, hnr1, ?_, hgl1⟩
      intro j; simpa [xs, hr] using hfrag1 j.val j.isLt
  obtain ⟨s2, hs2, hnr2, hfrag2, hgl2⟩ := hs2ex
  rw [hs2]
  simp only [Bind.bind, Except.bind, Exec.execStmts_cons, Exec.execStmts_nil]
  obtain ⟨s3, hred, hnr3, habs3, hfrag3, hgl3⟩ :=
    k8_step_reduce_absmax R support m n numGroups fp8Gsize scaleRows row.val g.val hgPos s2 xs hfrag2
  refine ⟨s3, ?_, hnr3.trans hnr2, habs3, hfrag3, fun a ha => (hgl3 a ha).trans (hgl2 a ha)⟩
  rw [hred]; rfl

private theorem execStmts_append (ctx : Exec.Context) (f : Expr.Frame) (l1 l2 : List Statement) :
    Exec.execStmts ctx f (l1 ++ l2) = (do Exec.execStmts ctx (← Exec.execStmts ctx f l1) l2) := by
  induction l1 generalizing f with
  | nil => simp [Exec.execStmts_nil, Bind.bind, Except.bind]
  | cons s rest ih =>
    simp only [List.cons_append, Exec.execStmts_cons, Bind.bind, Except.bind]
    cases Exec.execStmt ctx f s with
    | error e => rfl
    | ok f1 => exact ih f1

open private Exec.intBound from VeriTile.TileLang.Exec.Stmt in
private theorem k8_step_out_loop (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize scaleRows : Nat)
    (hmLt : m < 2 ^ 31) (hn : n < 2 ^ 31) (hgLt : fp8Gsize < 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (r : Nat) (g : Fin numGroups) (s3 : DistState)
    (xs : Fin fp8Gsize → ℝ) (sc : ℝ)
    (hFrag : ∀ j : Fin fp8Gsize, s3.cell (fragAddr ⟨0, [r, g.val]⟩ `group_frag j.val) = .of .fp32 (some (xs j))) :
    let ctx := k8Ctx R support fp8Gsize r g.val
    let base := k8FrameAlloc R m n numGroups fp8Gsize scaleRows r g.val s3
    let f3 : Expr.Frame := { base with names := (`scale, .float .fp32 (some sc)) :: base.names }
    ∃ s4, Exec.execStmt ctx f3
        (.branch (.binary .lt (.ident `row) (.integer m))
          [.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
            [.assign (.index `Out [.atIndex (.ident `row),
                .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
              (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]]
          []) = .ok { f3 with memory := s4 } ∧
      s4.numRanks = s3.numRanks ∧
      (r < m → ∀ j : Fin fp8Gsize,
        s4.cell (addr `Out (r * n + g.val * fp8Gsize + j.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some (xs j / sc))) ∧
      (∀ a : Addr, (r < m → ∀ j : Fin fp8Gsize, a ≠ addr `Out (r * n + g.val * fp8Gsize + j.val)) →
        s4.cell a = s3.cell a) := by
  intro ctx base f3
  rw [execStmt_branch]
  have hlt := eval_row_lt f3 r m hmLt rfl
  rw [hlt]
  simp only [Bind.bind, Except.bind]
  by_cases hr : r < m
  · simp only [decide_eq_true hr, ↓reduceIte]
    rw [Exec.execStmts_cons, Exec.execStmt_loopForm]
    have hlf : (Statement.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
        [.assign (.index `Out [.atIndex (.ident `row),
            .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
          (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]).loopForm =
        .ok ⟨.parallel, [⟨`j, .integer 0, .integer fp8Gsize, .integer 1⟩],
          [.assign (.index `Out [.atIndex (.ident `row),
              .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
            (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]⟩ := rfl
    rw [hlf]
    have hfixj : f3.fixed.elem `j = Bool.false := rfl
    have hbd : Exec.intBound f3 (.integer fp8Gsize) = .ok (fp8Gsize : Int) := by
      unfold Exec.intBound
      rw [eval_nat_lit f3 fp8Gsize hgLt]
      rfl
    have hneg : ¬ ((fp8Gsize : Int) < 0) := by omega
    have hind : Expr.indices [fp8Gsize] = (List.range fp8Gsize).map (fun j => [j]) := by
      simp only [Expr.indices, List.map_cons, List.map_nil]
      induction (List.range fp8Gsize) with
      | nil => rfl
      | cons x xs ih => simp [ih]
    obtain ⟨s4, hpar, hnr4, hout4, hfr4⟩ :=
      k8_parallel_loop_aux R support m n numGroups fp8Gsize scaleRows hn hgLt hdivExact
        ⟨r, hr⟩ g xs sc fp8Gsize (Nat.le_refl _) s3 hFrag
    refine ⟨s4, ?_, hnr4, fun _ j => hout4 j j.isLt, fun a ha => hfr4 a (fun j _ => ha hr j)⟩
    simp only [Bind.bind, Except.bind, Exec.runLoop, List.map, List.all, List.contains,
      hfixj, Bool.not_false, Bool.and_true, List.mapM, List.mapM.loop, hbd, hneg,
      ↓reduceIte, Int.toNat_natCast, List.reverse, List.reverseAux, hind, Pure.pure, Except.pure]
    rw [hpar]
    rfl
  · simp only [decide_eq_false hr, Bool.false_eq_true, ↓reduceIte, Exec.execStmts_nil]
    exact ⟨s3, rfl, rfl, fun h => absurd h hr, fun _ _ => rfl⟩

/-- Per-CTA correctness of repaired K8 `quant_kernel` in exact reals (`ℝ`) with abstract
cast/store rounding `R` (no floating-point or FP8 E4M3 rounding/clamping claim), restricted to
`0 < fp8Gsize` and `numGroups * fp8Gsize = n` (`N % FP8_GSIZE = 0`):
- When `row < m`: CTA `(row, g)` stores `k8QuantOutSpec` at `Out[row, g*G + j]` (`j < G`) and
  `k8QuantScaleSpec` at `OutScale[row, g]`, preserving every other non-fragment address.
- When `m ≤ row < gridM`: CTA `(row, g)` succeeds and leaves EVERY non-fragment address (including
  all `Out` cells and all `OutScale` guard rows `m ≤ r < scaleRows`) completely unchanged. -/
theorem k8_quant_cta (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM scaleRows : Nat)
    (_hmLe : m ≤ gridM) (hmSc : m ≤ scaleRows) (hmLt : m < 2 ^ 31)
    (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hgmPos : 0 < gridM) (hgmLe : gridM ≤ 2 ^ 31)
    (hngPos : 0 < numGroups) (hngLe : numGroups ≤ 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (s : DistState) (hr : 0 < s.numRanks)
    (inp : Fin m → Fin n → ℝ)
    (row : Fin gridM) (g : Fin numGroups)
    (hIn : ∀ hrm : row.val < m, ∀ j : Fin fp8Gsize,
      s.cell (addr `Input (row.val * n + g.val * fp8Gsize + j.val)) =
        .of .bf16 (some (inp ⟨row.val, hrm⟩ ⟨g.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact g j⟩))) :
    ∃ s', (k8QuantBound m n numGroups fp8Gsize gridM scaleRows).execCta R support ⟨0, [row.val, g.val]⟩ s =
        .ok s' ∧
      s'.numRanks = s.numRanks ∧
      (∀ hrm : row.val < m, ∀ j : Fin fp8Gsize,
        s'.cell (addr `Out (row.val * n + g.val * fp8Gsize + j.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (k8QuantOutSpec hgPos (k8RoundedGroup R hdivExact inp ⟨row.val, hrm⟩ g) j))) ∧
      (∀ hrm : row.val < m,
        s'.cell (addr `OutScale (row.val * numGroups + g.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (k8QuantScaleSpec hgPos (k8RoundedGroup R hdivExact inp ⟨row.val, hrm⟩ g)))) ∧
      (∀ a : Addr, a.space ≠ .fragment ⟨0, [row.val, g.val]⟩ →
        (row.val < m → ∀ j : Fin fp8Gsize, a ≠ addr `Out (row.val * n + g.val * fp8Gsize + j.val)) →
        (row.val < m → a ≠ addr `OutScale (row.val * numGroups + g.val)) →
        s'.cell a = s.cell a) := by
  have _ := k8QuantBound_fastMath m n numGroups fp8Gsize gridM scaleRows
  rw [runK8LikeExec (k8QuantBound m n numGroups fp8Gsize gridM scaleRows)
    `quant_kernel (k8QuantBody m fp8Gsize) R support m n numGroups fp8Gsize gridM scaleRows
    hgmPos hgmLe hngPos hngLe s hr row g rfl
    (k8QuantBound_accepted m n numGroups fp8Gsize gridM scaleRows) rfl
    (k8QuantBound_allocations m n numGroups fp8Gsize gridM scaleRows)]
  have hsplit : k8QuantBody m fp8Gsize =
      [.assign (.variable `group_frag)
         (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)]),
       .assign (.variable `absmax_frag)
         (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
       .invoke `T.clear [.pos (.ident `group_frag)],
       .branch (.binary .lt (.ident `row) (.integer m))
         [.invoke `T.copy
            [.pos (.index `Input [.atIndex (.ident `row),
              .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                     (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
             .pos (.ident `group_frag)]]
         [],
       .invoke `T.reduce_absmax
         [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]] ++
      [.assign (.variable `scale)
         (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
           (.binary .div (.decimal "1.0") (.decimal "448.0"))),
       .branch (.binary .lt (.ident `row) (.integer m))
         [.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
           [.assign (.index `Out [.atIndex (.ident `row),
               .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
             (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]]
         [],
       .branch (.binary .lt (.ident `row) (.integer m))
         [.assign (.index `OutScale [.atIndex (.ident `row), .atIndex (.ident `g)]) (.ident `scale)]
         []] := rfl
  rw [hsplit, execStmts_append]
  obtain ⟨s3, hpre3, hnr3, habs3, hfrag3, hgl3⟩ :=
    k8_exec_common_prefix R support m n numGroups fp8Gsize gridM scaleRows hmLt hgPos hdivExact
      row g s inp hIn
  rw [hpre3]
  simp only [Bind.bind, Except.bind]
  let xs : Fin fp8Gsize → ℝ :=
    if hrm : row.val < m then k8RoundedGroup R hdivExact inp ⟨row.val, hrm⟩ g else fun _ => 0
  let sc : ℝ := k8QuantScaleSpec hgPos xs
  let f2 := k8FrameAlloc R m n numGroups fp8Gsize scaleRows row.val g.val s3
  have habsEval : Expr.eval f2 (.index `absmax_frag [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (k8GroupAbsmax hgPos xs))) :=
    eval_frag_1d_fp32 f2 R ⟨0, [row.val, g.val]⟩ `absmax_frag 1 0 (.integer 0) (by decide)
      (k8GroupAbsmax hgPos xs) rfl (eval_nat_lit f2 0 (by decide)) rfl habs3
  have hscEval : Expr.eval f2 (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
      (.binary .div (.decimal "1.0") (.decimal "448.0"))) = .ok (.float .fp32 (some sc)) :=
    eval_k8_scale_mul f2 R (k8GroupAbsmax hgPos xs) rfl habsEval
  rw [Exec.execStmts_cons, Exec.execStmt_assign]
  rw [step_var_fp32 f2 `scale _ sc rfl rfl hscEval]
  simp only [Bind.bind, Except.bind]
  obtain ⟨s4, houtStep, hnr4, hout4, hfr4⟩ :=
    k8_step_out_loop R support m n numGroups fp8Gsize scaleRows hmLt hn hgLt hdivExact
      row.val g s3 xs sc hfrag3
  rw [Exec.execStmts_cons, houtStep]
  simp only [Bind.bind, Except.bind, Exec.execStmts_cons, Exec.execStmts_nil, execStmt_branch]
  let f4 : Expr.Frame := { f2 with names := (`scale, .float .fp32 (some sc)) :: f2.names, memory := s4 }
  have hlt4 := eval_row_lt f4 row.val m hmLt rfl
  rw [hlt4]
  by_cases hrm : row.val < m
  · simp only [decide_eq_true hrm, ↓reduceIte, Exec.execStmt_assign]
    have hr4 : Expr.eval f4 (.ident `row) = .ok (.integer row.val) := by rw [Expr.eval]; rfl
    have hg4 : Expr.eval f4 (.ident `g) = .ok (.integer g.val) := by rw [Expr.eval]; rfl
    have hsc4 : Expr.eval f4 (.ident `scale) = .ok (.float .fp32 (some sc)) := by rw [Expr.eval]; rfl
    have hstSc := step_store_2d_fp32 f4 R `OutScale scaleRows numGroups row.val g.val
      (.ident `row) (.ident `g) (.ident `scale) (by omega) g.isLt sc rfl hr4 hg4 rfl hsc4
    rw [hstSc]
    let s5 := s4.putCell (addr `OutScale (row.val * numGroups + g.val))
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some sc))
    have hnr5 : s5.numRanks = s.numRanks := hnr4.trans hnr3
    refine ⟨s5, rfl, hnr5, ?_, ?_, ?_⟩
    · intro _ j
      simp only [s5, DistState.putCell]
      rw [Function.update_of_ne (addr_ne_of_reg (DSL.atomicName_toString_ne : (`Out).toString ≠ (`OutScale).toString))]
      simpa [xs, sc, hrm, k8QuantOutSpec] using hout4 hrm j
    · intro _
      simp [s5, DistState.putCell, sc, xs, hrm]
    · intro a hsp hnoOut hnoSc
      simp only [s5, DistState.putCell]
      rw [Function.update_of_ne (hnoSc hrm), hfr4 a (fun _ => hnoOut hrm), hgl3 a hsp]
  · simp only [decide_eq_false hrm, Bool.false_eq_true, ↓reduceIte]
    refine ⟨s4, rfl, hnr4.trans hnr3, fun h => absurd h hrm, fun h => absurd h hrm, ?_⟩
    intro a hsp _ _
    rw [hfr4 a (fun h => absurd h hrm), hgl3 a hsp]

/-- Row-bound guard preservation corollary for repaired K8 `quant_kernel`: any padded CTA `(row, g)`
with `m ≤ row < gridM` succeeds and leaves every global address (including all `Out` cells and
all `OutScale` guard rows `m ≤ r < scaleRows`) completely unchanged. -/
theorem k8_quant_cta_oob_row_preserves_global (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM scaleRows : Nat)
    (hmLe : m ≤ gridM) (hmSc : m ≤ scaleRows) (hmLt : m < 2 ^ 31)
    (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hgmPos : 0 < gridM) (hgmLe : gridM ≤ 2 ^ 31)
    (hngPos : 0 < numGroups) (hngLe : numGroups ≤ 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (s : DistState) (hr : 0 < s.numRanks)
    (row : Fin gridM) (hOob : m ≤ row.val) (g : Fin numGroups) :
    ∃ s', (k8QuantBound m n numGroups fp8Gsize gridM scaleRows).execCta R support ⟨0, [row.val, g.val]⟩ s =
        .ok s' ∧
      ∀ a : Addr, a.space = .global 0 → s'.cell a = s.cell a := by
  obtain ⟨s', hrun, _, _, _, hfr⟩ :=
    k8_quant_cta R support m n numGroups fp8Gsize gridM scaleRows hmLe hmSc hmLt hn hgPos hgLt
      hgmPos hgmLe hngPos hngLe hdivExact s hr (fun _ _ => 0) row g (fun hrm => absurd hrm (by omega))
  refine ⟨s', hrun, fun a hga => hfr a (by rw [hga]; intro h; cases h)
    (fun hrm => absurd hrm (by omega)) (fun hrm => absurd hrm (by omega))⟩

private theorem runExecSchedule2D_k8 {m n numGroups fp8Gsize gridM : Nat}
    (R : RoundingModel) (support : Ops.GemmSupport) (p : Program)
    (hdivExact : numGroups * fp8Gsize = n)
    (inp : Fin m → Fin n → ℝ)
    (outVal : Fin m → Fin numGroups → Fin fp8Gsize → MemCell)
    (scaleVal : Fin m → Fin numGroups → MemCell)
    (hstep : ∀ st (rg : Fin gridM × Fin numGroups), 0 < st.numRanks →
      (∀ hrm : rg.1.val < m, ∀ j : Fin fp8Gsize,
        st.cell (addr `Input (rg.1.val * n + rg.2.val * fp8Gsize + j.val)) =
          .of .bf16 (some (inp ⟨rg.1.val, hrm⟩ ⟨rg.2.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact rg.2 j⟩))) →
      ∃ st', p.execCta R support ⟨0, [rg.1.val, rg.2.val]⟩ st = .ok st' ∧
        st'.numRanks = st.numRanks ∧
        (∀ hrm : rg.1.val < m, ∀ j : Fin fp8Gsize,
          st'.cell (addr `Out (rg.1.val * n + rg.2.val * fp8Gsize + j.val)) = outVal ⟨rg.1.val, hrm⟩ rg.2 j) ∧
        (∀ hrm : rg.1.val < m,
          st'.cell (addr `OutScale (rg.1.val * numGroups + rg.2.val)) = scaleVal ⟨rg.1.val, hrm⟩ rg.2) ∧
        (∀ a : Addr, a.space = .global 0 →
          (rg.1.val < m → ∀ j : Fin fp8Gsize, a ≠ addr `Out (rg.1.val * n + rg.2.val * fp8Gsize + j.val)) →
          (rg.1.val < m → a ≠ addr `OutScale (rg.1.val * numGroups + rg.2.val)) →
          st'.cell a = st.cell a))
    (sched : List (Fin gridM × Fin numGroups)) (hnodup : sched.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hIn : ∀ r : Fin m, ∀ c : Fin n, s.cell (addr `Input (r.val * n + c.val)) = .of .bf16 (some (inp r c))) :
    ∃ sFinal, runExecSchedule2D R support p sched s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ rg ∈ sched, ∀ hrm : rg.1.val < m, ∀ j : Fin fp8Gsize,
        sFinal.cell (addr `Out (rg.1.val * n + rg.2.val * fp8Gsize + j.val)) = outVal ⟨rg.1.val, hrm⟩ rg.2 j) ∧
      (∀ rg ∈ sched, ∀ hrm : rg.1.val < m,
        sFinal.cell (addr `OutScale (rg.1.val * numGroups + rg.2.val)) = scaleVal ⟨rg.1.val, hrm⟩ rg.2) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ rg ∈ sched, rg.1.val < m → ∀ j : Fin fp8Gsize, a ≠ addr `Out (rg.1.val * n + rg.2.val * fp8Gsize + j.val)) →
        (∀ rg ∈ sched, rg.1.val < m → a ≠ addr `OutScale (rg.1.val * numGroups + rg.2.val)) →
        sFinal.cell a = s.cell a) := by
  induction sched generalizing s with
  | nil =>
    exact ⟨s, rfl, rfl, (fun _ h => by cases h), (fun _ h => by cases h), fun _ _ _ _ => rfl⟩
  | cons rg rest ih =>
    rw [List.nodup_cons] at hnodup
    obtain ⟨s1, hrun1, hnr1, hout1, hsc1, hfr1⟩ :=
      hstep s rg hr (fun hrm j => by
        simpa [Nat.add_assoc] using hIn ⟨rg.1.val, hrm⟩ ⟨rg.2.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact rg.2 j⟩)
    have hIn1 : ∀ r : Fin m, ∀ c : Fin n, s1.cell (addr `Input (r.val * n + c.val)) = .of .bf16 (some (inp r c)) := by
      intro r c
      rw [hfr1 _ rfl
        (fun _ _ => addr_ne_of_reg (DSL.atomicName_toString_ne : (`Input).toString ≠ (`Out).toString))
        (fun _ => addr_ne_of_reg (DSL.atomicName_toString_ne : (`Input).toString ≠ (`OutScale).toString))]
      exact hIn r c
    obtain ⟨sFinal, hrunF, hnrF, houtF, hscF, hfrF⟩ :=
      ih hnodup.2 s1 (hnr1.symm ▸ hr) hIn1
    refine ⟨sFinal, ?_, hnrF.trans hnr1, ?_, ?_, ?_⟩
    · simp only [runExecSchedule2D, List.foldlM_cons, hrun1, Bind.bind, Except.bind]
      exact hrunF
    · intro rg' hmem hrm' j
      rcases List.mem_cons.mp hmem with rfl | hrest
      · rw [hfrF (addr `Out (rg'.1.val * n + rg'.2.val * fp8Gsize + j.val)) rfl
          (fun rg2 hmem2 hrm2 j2 heq => by
            have hoff : rg'.1.val * n + (rg'.2.val * fp8Gsize + j.val) =
                rg2.1.val * n + (rg2.2.val * fp8Gsize + j2.val) := by
              have := congrArg Addr.offset heq; simp [addr] at this; omega
            have hc1 := k8_col_lt_of_exact hdivExact rg'.2 j
            have hc2 := k8_col_lt_of_exact hdivExact rg2.2 j2
            have hrc := offset2d_inj (m := gridM) (n := n)
              (rg'.1, ⟨rg'.2.val * fp8Gsize + j.val, hc1⟩)
              (rg2.1, ⟨rg2.2.val * fp8Gsize + j2.val, hc2⟩) hoff
            have hrEq : rg'.1 = rg2.1 := (Prod.mk.inj hrc).1
            have hcolEq : rg'.2.val * fp8Gsize + j.val = rg2.2.val * fp8Gsize + j2.val :=
              congrArg Fin.val (Prod.mk.inj hrc).2
            have hgEq : rg'.2 = rg2.2 :=
              congrArg Prod.fst (offset2d_inj (m := numGroups) (n := fp8Gsize) (rg'.2, j) (rg2.2, j2) hcolEq)
            exact hnodup.1 ((Prod.ext hrEq hgEq) ▸ hmem2))
          (fun _ _ _ => addr_ne_of_reg (DSL.atomicName_toString_ne : (`Out).toString ≠ (`OutScale).toString))]
        exact hout1 hrm' j
      · exact houtF rg' hrest hrm' j
    · intro rg' hmem hrm'
      rcases List.mem_cons.mp hmem with rfl | hrest
      · rw [hfrF (addr `OutScale (rg'.1.val * numGroups + rg'.2.val)) rfl
          (fun _ _ _ _ => addr_ne_of_reg (DSL.atomicName_toString_ne : (`OutScale).toString ≠ (`Out).toString))
          (fun rg2 hmem2 _ heq => by
            have hoff : rg'.1.val * numGroups + rg'.2.val = rg2.1.val * numGroups + rg2.2.val := by
              simpa [addr] using congrArg Addr.offset heq
            exact hnodup.1 ((offset2d_inj rg' rg2 hoff) ▸ hmem2))]
        exact hsc1 hrm'
      · exact hscF rg' hrest hrm'
    · intro a hga hnoOut hnoSc
      rw [hfrF a hga (fun rg2 hmem2 => hnoOut rg2 (List.mem_cons_of_mem rg hmem2))
        (fun rg2 hmem2 => hnoSc rg2 (List.mem_cons_of_mem rg hmem2))]
      exact hfr1 a hga (hnoOut rg (List.mem_cons_self ..)) (hnoSc rg (List.mem_cons_self ..))

/-- Whole-grid correctness of repaired K8 `quant_kernel` in exact reals (`ℝ`) with abstract
cast/store rounding `R` (no floating-point or FP8 E4M3 rounding/clamping claim), for every `Nodup`
covering 2-D CTA schedule over `(gridM, numGroups)` with `m ≤ gridM`, `m ≤ scaleRows`,
`0 < fp8Gsize`, and `numGroups * fp8Gsize = n`:
1. Every `Out[row, col]` (`row < m`, `col < n`) holds `k8QuantOutSpec` on group `col / fp8Gsize`.
2. Every `OutScale[row, g]` (`row < m`, `g < numGroups`) holds `k8QuantScaleSpec` on group `g`.
3. Every other global address — specifically including all guard rows `OutScale[r, g]` for
   `m ≤ r < scaleRows`, all exterior `Out` addresses, `Input`, and unrelated regions — is
   preserved unchanged. -/
theorem k8_quant_grid (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM scaleRows : Nat)
    (hmLe : m ≤ gridM) (hmSc : m ≤ scaleRows) (hmLt : m < 2 ^ 31)
    (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hgmPos : 0 < gridM) (hgmLe : gridM ≤ 2 ^ 31)
    (hngPos : 0 < numGroups) (hngLe : numGroups ≤ 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (inp : Fin m → Fin n → ℝ)
    (sched : List (Fin gridM × Fin numGroups)) (hnodup : sched.Nodup)
    (hcov : ∀ rg : Fin gridM × Fin numGroups, rg ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hIn : ∀ row : Fin m, ∀ col : Fin n,
      s.cell (addr `Input (row.val * n + col.val)) = .of .bf16 (some (inp row col))) :
    ∃ sFinal, runExecSchedule2D R support
        (k8QuantBound m n numGroups fp8Gsize gridM scaleRows) sched s = .ok sFinal ∧
      (∀ row : Fin m, ∀ col : Fin n,
        sFinal.cell (addr `Out (row.val * n + col.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (k8QuantOutSpec hgPos
              (k8RoundedGroup R hdivExact inp row ⟨col.val / fp8Gsize, k9_div_lt_of_exact hdivExact col⟩)
              ⟨col.val % fp8Gsize, Nat.mod_lt col.val hgPos⟩))) ∧
      (∀ row : Fin m, ∀ g : Fin numGroups,
        sFinal.cell (addr `OutScale (row.val * numGroups + g.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (k8QuantScaleSpec hgPos (k8RoundedGroup R hdivExact inp row g)))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ row : Fin m, ∀ col : Fin n, a ≠ addr `Out (row.val * n + col.val)) →
        (∀ row : Fin m, ∀ g : Fin numGroups, a ≠ addr `OutScale (row.val * numGroups + g.val)) →
        sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout, hsc, hfr⟩ :=
    runExecSchedule2D_k8 R support (k8QuantBound m n numGroups fp8Gsize gridM scaleRows) hdivExact inp
      (fun row g j => Expr.storeCell R (.global 0) .fp32 .fp32
        (some (k8QuantOutSpec hgPos (k8RoundedGroup R hdivExact inp row g) j)))
      (fun row g => Expr.storeCell R (.global 0) .fp32 .fp32
        (some (k8QuantScaleSpec hgPos (k8RoundedGroup R hdivExact inp row g))))
      (fun st rg hri hIni => by
        obtain ⟨st', hst', hnr', ho', hs', hf'⟩ :=
          k8_quant_cta R support m n numGroups fp8Gsize gridM scaleRows hmLe hmSc hmLt hn hgPos hgLt
            hgmPos hgmLe hngPos hngLe hdivExact st hri inp rg.1 rg.2 hIni
        exact ⟨st', hst', hnr', ho', hs', fun a hga => hf' a (by rw [hga]; intro h; cases h)⟩)
      sched hnodup s hr hIn
  refine ⟨sFinal, hrun, ?_, ?_, ?_⟩
  · intro row col
    let rg : Fin gridM × Fin numGroups :=
      (⟨row.val, Nat.lt_of_lt_of_le row.isLt hmLe⟩, ⟨col.val / fp8Gsize, k9_div_lt_of_exact hdivExact col⟩)
    let j : Fin fp8Gsize := ⟨col.val % fp8Gsize, Nat.mod_lt col.val hgPos⟩
    have hcell := hout rg (hcov rg) row.isLt j
    have hdm : col.val / fp8Gsize * fp8Gsize + col.val % fp8Gsize = col.val := by
      have := Nat.div_add_mod col.val fp8Gsize; rw [Nat.mul_comm] at this; exact this
    simpa [rg, j, Nat.add_assoc, hdm] using hcell
  · intro row g
    let rg : Fin gridM × Fin numGroups := (⟨row.val, Nat.lt_of_lt_of_le row.isLt hmLe⟩, g)
    exact hsc rg (hcov rg) row.isLt
  · intro a hga hnoOut hnoSc
    exact hfr a hga
      (fun rg _ hrm j => by
        simpa [Nat.add_assoc] using hnoOut ⟨rg.1.val, hrm⟩ ⟨rg.2.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact rg.2 j⟩)
      (fun rg _ hrm => hnoSc ⟨rg.1.val, hrm⟩ rg.2)

/-- Exact-real (`RoundingModel.triv`) whole-grid corollary for repaired K8 `quant_kernel`:
all rounding casts simplify away, so `Out` holds `k8QuantOutSpec` and `OutScale` holds
`k8QuantScaleSpec` directly on `inp`, while all guard rows and exterior global cells are
preserved unchanged. -/
theorem k8_quant_grid_triv (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM scaleRows : Nat)
    (hmLe : m ≤ gridM) (hmSc : m ≤ scaleRows) (hmLt : m < 2 ^ 31)
    (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hgmPos : 0 < gridM) (hgmLe : gridM ≤ 2 ^ 31)
    (hngPos : 0 < numGroups) (hngLe : numGroups ≤ 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (inp : Fin m → Fin n → ℝ)
    (sched : List (Fin gridM × Fin numGroups)) (hnodup : sched.Nodup)
    (hcov : ∀ rg : Fin gridM × Fin numGroups, rg ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hIn : ∀ row : Fin m, ∀ col : Fin n,
      s.cell (addr `Input (row.val * n + col.val)) = .of .bf16 (some (inp row col))) :
    ∃ sFinal, runExecSchedule2D .triv support
        (k8QuantBound m n numGroups fp8Gsize gridM scaleRows) sched s = .ok sFinal ∧
      (∀ row : Fin m, ∀ col : Fin n,
        sFinal.cell (addr `Out (row.val * n + col.val)) =
          .of .fp32 (some (k8QuantOutSpec hgPos
            (fun j : Fin fp8Gsize => inp row ⟨(col.val / fp8Gsize) * fp8Gsize + j.val,
              k8_col_lt_of_exact hdivExact ⟨col.val / fp8Gsize, k9_div_lt_of_exact hdivExact col⟩ j⟩)
            ⟨col.val % fp8Gsize, Nat.mod_lt col.val hgPos⟩))) ∧
      (∀ row : Fin m, ∀ g : Fin numGroups,
        sFinal.cell (addr `OutScale (row.val * numGroups + g.val)) =
          .of .fp32 (some (k8QuantScaleSpec hgPos
            (fun j : Fin fp8Gsize => inp row ⟨g.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact g j⟩)))) ∧
      (∀ a : Addr, a.space = .global 0 →
        (∀ row : Fin m, ∀ col : Fin n, a ≠ addr `Out (row.val * n + col.val)) →
        (∀ row : Fin m, ∀ g : Fin numGroups, a ≠ addr `OutScale (row.val * numGroups + g.val)) →
        sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, hout, hsc, hfr⟩ :=
    k8_quant_grid .triv support m n numGroups fp8Gsize gridM scaleRows hmLe hmSc hmLt hn hgPos hgLt
      hgmPos hgmLe hngPos hngLe hdivExact inp sched hnodup hcov s hr hIn
  refine ⟨sFinal, hrun, ?_, ?_, hfr⟩
  · intro row col
    simpa [Expr.storeCell, RoundingModel.triv, k8RoundedGroup] using hout row col
  · intro row g
    simpa [Expr.storeCell, RoundingModel.triv, k8RoundedGroup] using hsc row g

/-- Negative control 1a for K8: dropping `if row < M:` around `OutScale[row, g] = scale`
(`quant_neg_drop_scale_row_guard`) fails with `"element index outside region"` on any padded CTA
`m ≤ row < gridM` when `scaleRows = m`. -/
theorem k8_quant_neg_drop_scale_row_guard_oob_fails (R : RoundingModel) (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM : Nat)
    (hmLt : m < 2 ^ 31) (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hgmPos : 0 < gridM) (hgmLe : gridM ≤ 2 ^ 31)
    (hngPos : 0 < numGroups) (hngLe : numGroups ≤ 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (s : DistState) (hr : 0 < s.numRanks)
    (row : Fin gridM) (hOob : m ≤ row.val) (g : Fin numGroups) :
    (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM m).execCta R support
        ⟨0, [row.val, g.val]⟩ s = .error "element index outside region" := by
  have _ := k8QuantNegDropScaleRowGuardBound_fastMath m n numGroups fp8Gsize gridM m
  rw [runK8LikeExec (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM m)
    `quant_neg_drop_scale_row_guard (k8QuantNegDropScaleRowGuardBody m fp8Gsize) R support
    m n numGroups fp8Gsize gridM m hgmPos hgmLe hngPos hngLe s hr row g rfl
    (k8QuantNegDropScaleRowGuardBound_accepted m n numGroups fp8Gsize gridM m) rfl
    (k8QuantNegDropScaleRowGuardBound_allocations m n numGroups fp8Gsize gridM m)]
  have hsplit : k8QuantNegDropScaleRowGuardBody m fp8Gsize =
      [.assign (.variable `group_frag)
         (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)]),
       .assign (.variable `absmax_frag)
         (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
       .invoke `T.clear [.pos (.ident `group_frag)],
       .branch (.binary .lt (.ident `row) (.integer m))
         [.invoke `T.copy
            [.pos (.index `Input [.atIndex (.ident `row),
              .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                     (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
             .pos (.ident `group_frag)]]
         [],
       .invoke `T.reduce_absmax
         [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]] ++
      [.assign (.variable `scale)
         (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
           (.binary .div (.decimal "1.0") (.decimal "448.0"))),
       .branch (.binary .lt (.ident `row) (.integer m))
         [.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
           [.assign (.index `Out [.atIndex (.ident `row),
               .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
             (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]]
         [],
       .assign (.index `OutScale [.atIndex (.ident `row), .atIndex (.ident `g)]) (.ident `scale)] := rfl
  rw [hsplit, execStmts_append]
  obtain ⟨s3, hpre3, _, habs3, hfrag3, _⟩ :=
    k8_exec_common_prefix R support m n numGroups fp8Gsize gridM m hmLt hgPos hdivExact
      row g s (fun _ _ => 0) (fun hrm => absurd hrm (by omega))
  rw [hpre3]
  simp only [Bind.bind, Except.bind]
  have hnotlt : ¬ row.val < m := by omega
  let xs : Fin fp8Gsize → ℝ :=
    if hrm : row.val < m then k8RoundedGroup R hdivExact (fun _ _ => 0) ⟨row.val, hrm⟩ g else fun _ => 0
  let sc : ℝ := k8QuantScaleSpec hgPos xs
  let f2 := k8FrameAlloc R m n numGroups fp8Gsize m row.val g.val s3
  have habsEval : Expr.eval f2 (.index `absmax_frag [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (k8GroupAbsmax hgPos xs))) :=
    eval_frag_1d_fp32 f2 R ⟨0, [row.val, g.val]⟩ `absmax_frag 1 0 (.integer 0) (by decide)
      (k8GroupAbsmax hgPos xs) rfl (eval_nat_lit f2 0 (by decide)) rfl habs3
  have hscEval := eval_k8_scale_mul f2 R (k8GroupAbsmax hgPos xs) rfl habsEval
  rw [Exec.execStmts_cons, Exec.execStmt_assign]
  rw [step_var_fp32 f2 `scale _ sc rfl rfl hscEval]
  simp only [Bind.bind, Except.bind]
  obtain ⟨s4, houtStep, _, _, _⟩ :=
    k8_step_out_loop R support m n numGroups fp8Gsize m hmLt hn hgLt hdivExact
      row.val g s3 xs sc hfrag3
  rw [Exec.execStmts_cons, houtStep]
  simp only [Bind.bind, Except.bind, Exec.execStmts_cons, Exec.execStmt_assign]
  let f4 : Expr.Frame := { f2 with names := (`scale, .float .fp32 (some sc)) :: f2.names, memory := s4 }
  have hr4 : Expr.eval f4 (.ident `row) = .ok (.integer row.val) := by rw [Expr.eval]; rfl
  have hg4 : Expr.eval f4 (.ident `g) = .ok (.integer g.val) := by rw [Expr.eval]; rfl
  have hsc4 : Expr.eval f4 (.ident `scale) = .ok (.float .fp32 (some sc)) := by rw [Expr.eval]; rfl
  rw [step_store_2d_fp32_oob_row f4 `OutScale m numGroups row.val g.val
    (.ident `row) (.ident `g) (.ident `scale) hOob sc hr4 hg4 rfl hsc4]

private theorem storeCell_triv_fp32 (v : ℝ) :
    Expr.storeCell .triv (.global 0) .fp32 .fp32 (some v) = .of .fp32 (some v) := rfl

/-- Negative control 1b for K8 (guard-padded buffer `gridM ≤ scaleRows`, mirroring T04's
`t04-fp8-001` guard rows): dropping `if row < M:` around `OutScale[row, g] = scale` causes a
padded CTA `m ≤ row < gridM` to overwrite the guard cell `OutScale[row, g]` with `0`, breaking
frame preservation whenever the guard sentinel is not `0`. -/
theorem k8_quant_neg_drop_scale_row_guard_clobbers_guard (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM scaleRows : Nat)
    (hmLt : m < 2 ^ 31) (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hgmPos : 0 < gridM) (hgmLe : gridM ≤ 2 ^ 31) (hgmSc : gridM ≤ scaleRows)
    (hngPos : 0 < numGroups) (hngLe : numGroups ≤ 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (s : DistState) (hr : 0 < s.numRanks)
    (row : Fin gridM) (hOob : m ≤ row.val) (g : Fin numGroups)
    (hGuard : s.cell (addr `OutScale (row.val * numGroups + g.val)) ≠ .of .fp32 (some 0)) :
    ∃ sBad, (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM scaleRows).execCta .triv support
        ⟨0, [row.val, g.val]⟩ s = .ok sBad ∧
      sBad.cell (addr `OutScale (row.val * numGroups + g.val)) = .of .fp32 (some 0) ∧
      sBad.cell (addr `OutScale (row.val * numGroups + g.val)) ≠
        s.cell (addr `OutScale (row.val * numGroups + g.val)) := by
  have _ := k8QuantNegDropScaleRowGuardBound_fastMath m n numGroups fp8Gsize gridM scaleRows
  rw [runK8LikeExec (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM scaleRows)
    `quant_neg_drop_scale_row_guard (k8QuantNegDropScaleRowGuardBody m fp8Gsize) .triv support
    m n numGroups fp8Gsize gridM scaleRows hgmPos hgmLe hngPos hngLe s hr row g rfl
    (k8QuantNegDropScaleRowGuardBound_accepted m n numGroups fp8Gsize gridM scaleRows) rfl
    (k8QuantNegDropScaleRowGuardBound_allocations m n numGroups fp8Gsize gridM scaleRows)]
  have hsplit : k8QuantNegDropScaleRowGuardBody m fp8Gsize =
      [.assign (.variable `group_frag)
         (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)]),
       .assign (.variable `absmax_frag)
         (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
       .invoke `T.clear [.pos (.ident `group_frag)],
       .branch (.binary .lt (.ident `row) (.integer m))
         [.invoke `T.copy
            [.pos (.index `Input [.atIndex (.ident `row),
              .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                     (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
             .pos (.ident `group_frag)]]
         [],
       .invoke `T.reduce_absmax
         [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]] ++
      [.assign (.variable `scale)
         (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
           (.binary .div (.decimal "1.0") (.decimal "448.0"))),
       .branch (.binary .lt (.ident `row) (.integer m))
         [.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
           [.assign (.index `Out [.atIndex (.ident `row),
               .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
             (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]]
         [],
       .assign (.index `OutScale [.atIndex (.ident `row), .atIndex (.ident `g)]) (.ident `scale)] := rfl
  rw [hsplit, execStmts_append]
  obtain ⟨s3, hpre3, _, habs3, hfrag3, _⟩ :=
    k8_exec_common_prefix .triv support m n numGroups fp8Gsize gridM scaleRows hmLt hgPos hdivExact
      row g s (fun _ _ => 0) (fun hrm => absurd hrm (by omega))
  rw [hpre3]
  simp only [Bind.bind, Except.bind]
  have hnotlt : ¬ row.val < m := by omega
  let xs : Fin fp8Gsize → ℝ :=
    if hrm : row.val < m then k8RoundedGroup .triv hdivExact (fun _ _ => 0) ⟨row.val, hrm⟩ g else fun _ => 0
  have hxs0 : xs = fun _ => 0 := by funext _; simp [xs, hnotlt]
  have hsc0 : k8QuantScaleSpec hgPos xs = 0 := by
    rw [hxs0, k8QuantScaleSpec, k8GroupAbsmax_zero hgPos, zero_mul]
  let f2 := k8FrameAlloc .triv m n numGroups fp8Gsize scaleRows row.val g.val s3
  have habsEval : Expr.eval f2 (.index `absmax_frag [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some (k8GroupAbsmax hgPos xs))) :=
    eval_frag_1d_fp32 f2 .triv ⟨0, [row.val, g.val]⟩ `absmax_frag 1 0 (.integer 0) (by decide)
      (k8GroupAbsmax hgPos xs) rfl (eval_nat_lit f2 0 (by decide)) rfl habs3
  have hscEval : Expr.eval f2 (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
      (.binary .div (.decimal "1.0") (.decimal "448.0"))) = .ok (.float .fp32 (some 0)) := by
    have h := eval_k8_scale_mul f2 .triv (k8GroupAbsmax hgPos xs) rfl habsEval
    rwa [show k8GroupAbsmax hgPos xs * k8Fp8MaxInv = 0 from hsc0] at h
  rw [Exec.execStmts_cons, Exec.execStmt_assign]
  rw [step_var_fp32 f2 `scale _ 0 rfl rfl hscEval]
  simp only [Bind.bind, Except.bind]
  obtain ⟨s4, houtStep, _, _, _⟩ :=
    k8_step_out_loop .triv support m n numGroups fp8Gsize scaleRows hmLt hn hgLt hdivExact
      row.val g s3 xs 0 hfrag3
  rw [Exec.execStmts_cons, houtStep]
  simp only [Bind.bind, Except.bind, Exec.execStmts_cons, Exec.execStmt_assign, Exec.execStmts_nil]
  let f4 : Expr.Frame := { f2 with names := (`scale, .float .fp32 (some 0)) :: f2.names, memory := s4 }
  have hr4 : Expr.eval f4 (.ident `row) = .ok (.integer row.val) := by rw [Expr.eval]; rfl
  have hg4 : Expr.eval f4 (.ident `g) = .ok (.integer g.val) := by rw [Expr.eval]; rfl
  have hsc4 : Expr.eval f4 (.ident `scale) = .ok (.float .fp32 (some 0)) := by rw [Expr.eval]; rfl
  have hstSc := step_store_2d_fp32 f4 .triv `OutScale scaleRows numGroups row.val g.val
    (.ident `row) (.ident `g) (.ident `scale) (Nat.lt_of_lt_of_le row.isLt hgmSc) g.isLt 0
    rfl hr4 hg4 rfl hsc4
  rw [hstSc]
  let sBad := s4.putCell (addr `OutScale (row.val * numGroups + g.val))
    (Expr.storeCell .triv (.global 0) .fp32 .fp32 (some 0))
  refine ⟨sBad, rfl, by simp [sBad, DistState.putCell, storeCell_triv_fp32], ?_⟩
  simp only [sBad, DistState.putCell, Function.update_self, storeCell_triv_fp32]
  exact hGuard.symm

/-- Negative control 2 for K8: dropping `* (1.0 / 448.0)` (`quant_neg_no_fp8_max_inv`) stores
`absmax` instead of `absmax * (1 / 448)`, disagreeing with `k8QuantScaleSpec` on `OutScale[row, g]`
and with `k8QuantOutSpec` on `Out[row, g * fp8Gsize + j0]` whenever `inp row (g * fp8Gsize + j0) ≠ 0`. -/
theorem k8_quant_neg_no_fp8_max_inv_disagrees (support : Ops.GemmSupport)
    (m n numGroups fp8Gsize gridM scaleRows : Nat)
    (hmLe : m ≤ gridM) (hmSc : m ≤ scaleRows) (hmLt : m < 2 ^ 31)
    (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hgmPos : 0 < gridM) (hgmLe : gridM ≤ 2 ^ 31)
    (hngPos : 0 < numGroups) (hngLe : numGroups ≤ 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (s : DistState) (hr : 0 < s.numRanks)
    (inp : Fin m → Fin n → ℝ)
    (row : Fin m) (g : Fin numGroups) (j0 : Fin fp8Gsize)
    (hNz : inp row ⟨g.val * fp8Gsize + j0.val, k8_col_lt_of_exact hdivExact g j0⟩ ≠ 0)
    (hIn : ∀ j : Fin fp8Gsize,
      s.cell (addr `Input (row.val * n + g.val * fp8Gsize + j.val)) =
        .of .bf16 (some (inp row ⟨g.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact g j⟩))) :
    let xs : Fin fp8Gsize → ℝ := fun j => inp row ⟨g.val * fp8Gsize + j.val, k8_col_lt_of_exact hdivExact g j⟩
    ∃ sBad, (k8QuantNegNoFp8MaxInvBound m n numGroups fp8Gsize gridM scaleRows).execCta .triv support
        ⟨0, [row.val, g.val]⟩ s = .ok sBad ∧
      sBad.cell (addr `OutScale (row.val * numGroups + g.val)) =
        .of .fp32 (some (k8GroupAbsmax hgPos xs)) ∧
      sBad.cell (addr `OutScale (row.val * numGroups + g.val)) ≠
        .of .fp32 (some (k8QuantScaleSpec hgPos xs)) ∧
      sBad.cell (addr `Out (row.val * n + g.val * fp8Gsize + j0.val)) =
        .of .fp32 (some (xs j0 / k8GroupAbsmax hgPos xs)) ∧
      sBad.cell (addr `Out (row.val * n + g.val * fp8Gsize + j0.val)) ≠
        .of .fp32 (some (k8QuantOutSpec hgPos xs j0)) := by
  intro xs
  have _ := k8QuantNegNoFp8MaxInvBound_fastMath m n numGroups fp8Gsize gridM scaleRows
  let rowG : Fin gridM := ⟨row.val, Nat.lt_of_lt_of_le row.isLt hmLe⟩
  rw [runK8LikeExec (k8QuantNegNoFp8MaxInvBound m n numGroups fp8Gsize gridM scaleRows)
    `quant_neg_no_fp8_max_inv (k8QuantNegNoFp8MaxInvBody m fp8Gsize) .triv support
    m n numGroups fp8Gsize gridM scaleRows hgmPos hgmLe hngPos hngLe s hr rowG g rfl
    (k8QuantNegNoFp8MaxInvBound_accepted m n numGroups fp8Gsize gridM scaleRows) rfl
    (k8QuantNegNoFp8MaxInvBound_allocations m n numGroups fp8Gsize gridM scaleRows)]
  have hsplit : k8QuantNegNoFp8MaxInvBody m fp8Gsize =
      [.assign (.variable `group_frag)
         (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)]),
       .assign (.variable `absmax_frag)
         (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
       .invoke `T.clear [.pos (.ident `group_frag)],
       .branch (.binary .lt (.ident `row) (.integer m))
         [.invoke `T.copy
            [.pos (.index `Input [.atIndex (.ident `row),
              .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                     (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
             .pos (.ident `group_frag)]]
         [],
       .invoke `T.reduce_absmax
         [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
          .keyword `dim (.integer 0), .keyword `clear (.boolean true)]] ++
      [.assign (.variable `scale) (.index `absmax_frag [.atIndex (.integer 0)]),
       .branch (.binary .lt (.ident `row) (.integer m))
         [.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
           [.assign (.index `Out [.atIndex (.ident `row),
               .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
             (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]]
         [],
       .branch (.binary .lt (.ident `row) (.integer m))
         [.assign (.index `OutScale [.atIndex (.ident `row), .atIndex (.ident `g)]) (.ident `scale)]
         []] := rfl
  rw [hsplit, execStmts_append]
  obtain ⟨s3, hpre3, _, habs3, hfrag3, _⟩ :=
    k8_exec_common_prefix .triv support m n numGroups fp8Gsize gridM scaleRows hmLt hgPos hdivExact
      rowG g s inp (fun _ j => hIn j)
  rw [hpre3]
  simp only [Bind.bind, Except.bind]
  have hxsEq : (if hrm : rowG.val < m then k8RoundedGroup .triv hdivExact inp ⟨rowG.val, hrm⟩ g else fun _ => 0) = xs := by
    funext j; simp [rowG, row.isLt, k8RoundedGroup, RoundingModel.triv, xs]
  rw [hxsEq] at habs3 hfrag3
  let a : ℝ := k8GroupAbsmax hgPos xs
  let f2 := k8FrameAlloc .triv m n numGroups fp8Gsize scaleRows row.val g.val s3
  have habsEval : Expr.eval f2 (.index `absmax_frag [.atIndex (.integer 0)]) = .ok (.float .fp32 (some a)) :=
    eval_frag_1d_fp32 f2 .triv ⟨0, [row.val, g.val]⟩ `absmax_frag 1 0 (.integer 0) (by decide)
      a rfl (eval_nat_lit f2 0 (by decide)) rfl habs3
  rw [Exec.execStmts_cons, Exec.execStmt_assign]
  rw [step_var_fp32 f2 `scale _ a rfl rfl habsEval]
  simp only [Bind.bind, Except.bind]
  obtain ⟨s4, houtStep, _, hout4, _⟩ :=
    k8_step_out_loop .triv support m n numGroups fp8Gsize scaleRows hmLt hn hgLt hdivExact
      row.val g s3 xs a hfrag3
  rw [Exec.execStmts_cons, houtStep]
  simp only [Bind.bind, Except.bind, Exec.execStmts_cons, Exec.execStmts_nil, execStmt_branch]
  let f4 : Expr.Frame := { f2 with names := (`scale, .float .fp32 (some a)) :: f2.names, memory := s4 }
  have hlt4 := eval_row_lt f4 row.val m hmLt rfl
  rw [hlt4]
  simp only [row.isLt, decide_true, ↓reduceIte, Exec.execStmt_assign]
  have hr4 : Expr.eval f4 (.ident `row) = .ok (.integer row.val) := by rw [Expr.eval]; rfl
  have hg4 : Expr.eval f4 (.ident `g) = .ok (.integer g.val) := by rw [Expr.eval]; rfl
  have hsc4 : Expr.eval f4 (.ident `scale) = .ok (.float .fp32 (some a)) := by rw [Expr.eval]; rfl
  have hstSc := step_store_2d_fp32 f4 .triv `OutScale scaleRows numGroups row.val g.val
    (.ident `row) (.ident `g) (.ident `scale) (Nat.lt_of_lt_of_le row.isLt hmSc) g.isLt a
    rfl hr4 hg4 rfl hsc4
  rw [hstSc]
  let sBad := s4.putCell (addr `OutScale (row.val * numGroups + g.val))
    (Expr.storeCell .triv (.global 0) .fp32 .fp32 (some a))
  have haPos : 0 < a := by
    have h0 : 0 < |xs j0| := abs_pos.2 hNz
    exact lt_of_lt_of_le h0 (Finset.le_sup' (f := fun j : Fin fp8Gsize => |xs j|) (Finset.mem_univ j0))
  refine ⟨sBad, rfl, by simp [sBad, DistState.putCell, storeCell_triv_fp32, a], ?_, ?_, ?_⟩
  · simp only [sBad, DistState.putCell, Function.update_self, storeCell_triv_fp32]
    intro heq
    have hval := congrArg (fun c : MemCell => c.readAs .fp32) heq
    simp [MemCell.readAs, MemCell.of, k8QuantScaleSpec, k8Fp8MaxInv, a] at hval
    have hval' : k8GroupAbsmax hgPos xs = k8GroupAbsmax hgPos xs * 448⁻¹ := Option.some.inj hval
    linarith
  · simp only [sBad, DistState.putCell]
    rw [Function.update_of_ne (addr_ne_of_reg (DSL.atomicName_toString_ne : (`Out).toString ≠ (`OutScale).toString))]
    simpa [storeCell_triv_fp32, a] using hout4 row.isLt j0
  · simp only [sBad, DistState.putCell]
    rw [Function.update_of_ne (addr_ne_of_reg (DSL.atomicName_toString_ne : (`Out).toString ≠ (`OutScale).toString))]
    rw [hout4 row.isLt j0]
    simp only [storeCell_triv_fp32]
    intro heq
    have hval := congrArg (fun c : MemCell => c.readAs .fp32) heq
    simp [MemCell.readAs, MemCell.of, k8QuantOutSpec, k8QuantScaleSpec, k8Fp8MaxInv, a] at hval
    have h1 : xs j0 / a = xs j0 / (a * 448⁻¹) := Option.some.inj hval
    have hne0 : a ≠ 0 := haPos.ne'
    have hmul : xs j0 * (1 / 448 : ℝ) = xs j0 := by
      field_simp [hne0] at h1
      linarith
    have : xs j0 = 0 := by linarith
    exact hNz this

/-! ## K9: `dequant_kernel` exact-real correctness & negative controls (no floating-point claim) -/

/-- Plain Lean specification of K9 (`T04:375-408`) in exact reals (`ℝ`; no floating-point claim):
`inp row col * scales row (col / fp8Gsize)`. -/
def k9DequantSpec {m n numGroups : Nat} (fp8Gsize : Nat)
    (hdiv : ∀ col : Fin n, col.val / fp8Gsize < numGroups)
    (inp : Fin m → Fin n → ℝ) (scales : Fin m → Fin numGroups → ℝ)
    (row : Fin m) (col : Fin n) : ℝ :=
  inp row col * scales row ⟨col.val / fp8Gsize, hdiv col⟩

/-- Execute a 2-D floating `Program` along a CTA schedule `sched` via `Program.evalFloatThread`. -/
def runScheduleFloat2D {m n : Nat} (R : RoundingModel) (p : Program)
    (sched : List (Fin m × Fin n)) (s : DistState) : Except String DistState :=
  sched.foldlM (fun st rc => p.evalFloatThread R ⟨0, [rc.1.val, rc.2.val]⟩ 0 st) s

private def k9Frame (R : RoundingModel) (m n numGroups r c : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`n, .integer c), (`m, .integer r),
              (`Input, matView `Input m n .fp32),
              (`Scales, matView `Scales m numGroups .fp32),
              (`Out, matView `Out m n .bf16)]
    fixed := [`Input, `Scales, `Out, `m, `n]
    floats := some (.real R) }

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem k9DequantBound_allocations (m n numGroups fp8Gsize : Nat) :
    (k9DequantBound m n numGroups fp8Gsize).allocations = .ok [] := by
  unfold Program.allocations
  simp only [k9DequantBound, k9DequantBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem k9DequantNegWrongGroupBound_allocations (m n numGroups : Nat) :
    (k9DequantNegWrongGroupBound m n numGroups).allocations = .ok [] := by
  unfold Program.allocations
  simp only [k9DequantNegWrongGroupBound, k9DequantNegWrongGroupBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem k9DequantNegNoScaleBound_allocations (m n numGroups : Nat) :
    (k9DequantNegNoScaleBound m n numGroups).allocations = .ok [] := by
  unfold Program.allocations
  simp only [k9DequantNegNoScaleBound, k9DequantNegNoScaleBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runK9LikeBody (p : Program) (fname : Lean.Name) (body : List Statement)
    (R : RoundingModel) (m n numGroups : Nat) (hm : m ≤ 2 ^ 31) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (row : Fin m) (col : Fin n)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `Input, .required `Scales],
      body := [
        .annotate `Input (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `Scales (.list [.integer m, .integer numGroups]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n] body,
        .ret (.ident `Out)] })
    (halloc : p.allocations = .ok []) :
    p.evalFloatThread R ⟨0, [row.val, col.val]⟩ 0 s =
      (do let f ← body.foldlM Expr.step (k9Frame R m n numGroups row.val col.val s)
          pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer m, .integer n], [`m, `n],
      [.integer 1, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [hmode, hacc, hctx, halloc, hp]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hrb : decide (row.val < m) = Bool.true := decide_eq_true row.isLt
  have hcb : decide (col.val < n) = Bool.true := decide_eq_true col.isLt
  have hmle : decide (m ≤ 2 ^ 31) = Bool.true := decide_eq_true hm
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `Input (.list [.integer m, .integer n]) (.ident `T.float32),
      .annotate `Scales (.list [.integer m, .integer numGroups]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.bfloat16)])] =
      .ok { annotations := [(`Input, .list [.integer m, .integer n], .ident `T.float32),
              (`Scales, .list [.integer m, .integer numGroups], .ident `T.float32)],
            created := [(`Out, .list [.integer m, .integer n], .ident `T.bfloat16)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [row.val, col.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`Input, `Scales, `Out, `m, `n] : List Lean.Name).Nodup := by decide
  simp only [Params.preludeOf, hpre, Expr.denseAxes, Expr.parameter, Expr.globalTensor,
    Expr.region, Expr.dims, hdev, List.length, List.drop, List.all, List.filterMap,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.zip, List.zipWith,
    List.lookup, List.map, List.prod, List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Scales == `Input) = Bool.false from rfl]
  rw [forIn_pair_except]
  simp only [hrb, hcb, hmle, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_mat_2d_fp32 (f : Expr.Frame) (R : RoundingModel) (name : Lean.Name)
    (rows cols r c : Nat) (rExpr cExpr : Value) (hr : r < rows) (hc : c < cols) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hrEval : Expr.eval f rExpr = .ok (.integer r))
    (hcEval : Expr.eval f cExpr = .ok (.integer c))
    (hreg : f.names.lookup name = some (matView name rows cols .fp32))
    (hcell : f.memory.cell (addr name (r * cols + c)) = .of .fp32 (some v)) :
    Expr.eval f (.index name [.atIndex rExpr, .atIndex cExpr]) = .ok (.float .fp32 (some v)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, hrEval, hcEval, Expr.integer, hreg, matView,
    region_select_2d (addr name 0) rows cols r c .fp32 hr hc,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr name 0 with offset := (addr name 0).offset + r * cols + c } : Addr) =
      addr name (r * cols + c) := by simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store_2d_bf16 (f : Expr.Frame) (R : RoundingModel)
    (outName : Lean.Name) (rows cols r c : Nat) (hr : r < rows) (hc : c < cols)
    (rhs : Value) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hmv : f.names.lookup `m = some (.integer r))
    (hnv : f.names.lookup `n = some (.integer c))
    (hreg : f.names.lookup outName = some (matView outName rows cols .bf16))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index outName [.atIndex (.ident `m), .atIndex (.ident `n)]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr outName (r * cols + c))
        (Expr.storeCell R (.global 0) .bf16 .fp32 (some v))) } := by
  have haddr : ({ addr outName 0 with offset := (addr outName 0).offset + r * cols + c } : Addr) =
      addr outName (r * cols + c) := by simp [addr]
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, Expr.eval,
    Expr.integer, hmv, hnv, hreg, matView,
    region_select_2d (addr outName 0) rows cols r c .bf16 hr hc,
    haddr, Expr.floats, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-- Per-CTA correctness of K9 `dequant_kernel` in exact reals (`ℝ`) with abstract store rounding
`R` (no floating-point claim), restricted to the divisible regime `numGroups * fp8Gsize = n`
(`N % FP8_GSIZE = 0`, matching Tutorial 04's non-partial-tail behavior; when `N % FP8_GSIZE != 0`,
Tutorial 04 masks tail scales to `0` while this port indexes `Scales[m, n // FP8_GSIZE]` directly):
CTA `(row, col)` writes `inp row col * scales row (col / fp8Gsize)` through
`Expr.storeCell R (.global 0) .bf16 .fp32` at `Out[row * n + col]`. -/
theorem k9_dequant_cta (R : RoundingModel) (m n numGroups fp8Gsize : Nat)
    (hm : m ≤ 2 ^ 31) (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (s : DistState) (hr : 0 < s.numRanks)
    (inp : Fin m → Fin n → ℝ) (scales : Fin m → Fin numGroups → ℝ)
    (row : Fin m) (col : Fin n)
    (hIn : s.cell (addr `Input (row.val * n + col.val)) = .of .fp32 (some (inp row col)))
    (hSc : s.cell (addr `Scales (row.val * numGroups + col.val / fp8Gsize)) =
      .of .fp32 (some (scales row ⟨col.val / fp8Gsize, k9_div_lt_of_exact hdivExact col⟩))) :
    (k9DequantBound m n numGroups fp8Gsize).evalFloatThread R ⟨0, [row.val, col.val]⟩ 0 s =
      .ok (s.putCell (addr `Out (row.val * n + col.val))
        (Expr.storeCell R (.global 0) .bf16 .fp32
          (some (k9DequantSpec fp8Gsize (k9_div_lt_of_exact hdivExact) inp scales row col)))) := by
  let hdiv : ∀ c : Fin n, c.val / fp8Gsize < numGroups := k9_div_lt_of_exact hdivExact
  have _ := k9DequantBound_fastMath m n numGroups fp8Gsize
  rw [runK9LikeBody (k9DequantBound m n numGroups fp8Gsize) `dequant_kernel (k9DequantBody fp8Gsize)
    R m n numGroups hm (Nat.le_of_lt hn) s hr row col rfl
    (k9DequantBound_accepted m n numGroups fp8Gsize) rfl
    (k9DequantBound_allocations m n numGroups fp8Gsize)]
  unfold k9DequantBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hm0 : Expr.eval (k9Frame R m n numGroups row.val col.val s) (.ident `m) = .ok (.integer row.val) := by
    rw [Expr.eval]; rfl
  have hn0 : Expr.eval (k9Frame R m n numGroups row.val col.val s) (.ident `n) = .ok (.integer col.val) := by
    rw [Expr.eval]; rfl
  have hval_eval := eval_mat_2d_fp32 (k9Frame R m n numGroups row.val col.val s) R `Input m n
    row.val col.val (.ident `m) (.ident `n) row.isLt col.isLt (inp row col) rfl hm0 hn0 rfl hIn
  rw [step_var_fp32 _ `val _ (inp row col) rfl rfl hval_eval]
  simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { k9Frame R m n numGroups row.val col.val s with
    names := (`val, .float .fp32 (some (inp row col))) :: (k9Frame R m n numGroups row.val col.val s).names }
  have hm1 : Expr.eval f1 (.ident `m) = .ok (.integer row.val) := by rw [Expr.eval]; rfl
  have hgrp : Expr.eval f1 (.binary .floorDiv (.ident `n) (.integer fp8Gsize)) =
      .ok (.integer ((col.val / fp8Gsize : Nat) : Int)) :=
    eval_var_fdiv_nat f1 `n col.val fp8Gsize hgPos hgLt (Nat.lt_trans col.isLt hn) rfl
  have hsc_eval := eval_mat_2d_fp32 f1 R `Scales m numGroups row.val (col.val / fp8Gsize)
    (.ident `m) (.binary .floorDiv (.ident `n) (.integer fp8Gsize)) row.isLt (hdiv col)
    (scales row ⟨col.val / fp8Gsize, hdiv col⟩) rfl hm1 hgrp rfl hSc
  rw [step_var_fp32 f1 `scale _ (scales row ⟨col.val / fp8Gsize, hdiv col⟩) rfl rfl hsc_eval]
  dsimp only
  set f2 : Expr.Frame := { f1 with
    names := (`scale, .float .fp32 (some (scales row ⟨col.val / fp8Gsize, hdiv col⟩))) :: f1.names }
  have hmul : Expr.eval f2 (.binary .mul (.ident `val) (.ident `scale)) =
      .ok (.float .fp32 (some (k9DequantSpec fp8Gsize hdiv inp scales row col))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, k9Frame, List.lookup, beq_self_eq_true,
        show (`val == `scale) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_2d_bf16 f2 R `Out m n row.val col.val row.isLt col.isLt _ _ rfl rfl rfl rfl hmul]
  simp only [Pure.pure, Except.pure, f2, f1, k9Frame]

private theorem runScheduleFloat2D_pointwise {m n : Nat} (R : RoundingModel) (p : Program)
    (val : Fin m × Fin n → MemCell) (P : DistState → Fin m × Fin n → Prop)
    (hstep : ∀ st (rc : Fin m × Fin n), 0 < st.numRanks → P st rc →
      p.evalFloatThread R ⟨0, [rc.1.val, rc.2.val]⟩ 0 st =
        .ok (st.putCell (addr `Out (rc.1.val * n + rc.2.val)) (val rc)))
    (hpres : ∀ st (rc1 rc2 : Fin m × Fin n), rc2 ≠ rc1 → P st rc2 →
      P (st.putCell (addr `Out (rc1.1.val * n + rc1.2.val)) (val rc1)) rc2)
    (sched : List (Fin m × Fin n)) (hnodup : sched.Nodup)
    (s : DistState) (hr : 0 < s.numRanks) (hP : ∀ rc ∈ sched, P s rc) :
    ∃ sFinal, runScheduleFloat2D R p sched s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ rc ∈ sched, sFinal.cell (addr `Out (rc.1.val * n + rc.2.val)) = val rc) ∧
      (∀ a : Addr, (∀ rc ∈ sched, a ≠ addr `Out (rc.1.val * n + rc.2.val)) → sFinal.cell a = s.cell a) := by
  induction sched generalizing s with
  | nil => exact ⟨s, rfl, rfl, (fun _ h => by cases h), fun _ _ => rfl⟩
  | cons rc rest ih =>
    rw [List.nodup_cons] at hnodup
    have hstep0 := hstep s rc hr (hP rc (List.mem_cons_self ..))
    let s1 := s.putCell (addr `Out (rc.1.val * n + rc.2.val)) (val rc)
    have hP1 : ∀ rc2 ∈ rest, P s1 rc2 := fun rc2 hrc2 =>
      hpres s rc rc2 (fun h => hnodup.1 (h ▸ hrc2)) (hP rc2 (List.mem_cons_of_mem rc hrc2))
    obtain ⟨sFinal, hrun, hrF, hout, hframe⟩ := ih hnodup.2 s1 hr hP1
    refine ⟨sFinal, ?_, hrF, ?_, ?_⟩
    · simp only [runScheduleFloat2D, List.foldlM_cons, hstep0, Bind.bind, Except.bind]
      exact hrun
    · intro k hk
      rcases List.mem_cons.mp hk with hk_eq | hkr
      · rw [hk_eq]
        rw [hframe (addr `Out (rc.1.val * n + rc.2.val)) (fun j hj heq => by
          have hoff : rc.1.val * n + rc.2.val = j.1.val * n + j.2.val := by
            simpa [addr] using congrArg Addr.offset heq
          exact hnodup.1 ((offset2d_inj rc j hoff) ▸ hj))]
        simp [s1, DistState.putCell]
      · exact hout k hkr
    · intro a ha
      rw [hframe a (fun j hj => ha j (List.mem_cons_of_mem rc hj))]
      simp [s1, DistState.putCell, ha rc (List.mem_cons_self ..)]

/-- Whole-grid correctness of K9 `dequant_kernel` in exact reals (`ℝ`) with abstract store
rounding `R` (no floating-point claim), for every `Nodup` covering 2-D CTA schedule. -/
theorem k9_dequant_grid (R : RoundingModel) (m n numGroups fp8Gsize : Nat)
    (hm : m ≤ 2 ^ 31) (hn : n < 2 ^ 31) (hgPos : 0 < fp8Gsize) (hgLt : fp8Gsize < 2 ^ 31)
    (hdivExact : numGroups * fp8Gsize = n)
    (inp : Fin m → Fin n → ℝ) (scales : Fin m → Fin numGroups → ℝ)
    (sched : List (Fin m × Fin n)) (hnodup : sched.Nodup) (hcov : ∀ rc : Fin m × Fin n, rc ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hIn : ∀ row : Fin m, ∀ col : Fin n,
      s.cell (addr `Input (row.val * n + col.val)) = .of .fp32 (some (inp row col)))
    (hSc : ∀ row : Fin m, ∀ g : Fin numGroups,
      s.cell (addr `Scales (row.val * numGroups + g.val)) = .of .fp32 (some (scales row g))) :
    ∃ sFinal, runScheduleFloat2D R (k9DequantBound m n numGroups fp8Gsize) sched s = .ok sFinal ∧
      (∀ row : Fin m, ∀ col : Fin n,
        sFinal.cell (addr `Out (row.val * n + col.val)) =
          Expr.storeCell R (.global 0) .bf16 .fp32
            (some (k9DequantSpec fp8Gsize (k9_div_lt_of_exact hdivExact) inp scales row col))) ∧
      (∀ a : Addr, (∀ row : Fin m, ∀ col : Fin n, a ≠ addr `Out (row.val * n + col.val)) →
        sFinal.cell a = s.cell a) := by
  let hdiv : ∀ c : Fin n, c.val / fp8Gsize < numGroups := k9_div_lt_of_exact hdivExact
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runScheduleFloat2D_pointwise R (k9DequantBound m n numGroups fp8Gsize)
      (fun rc => Expr.storeCell R (.global 0) .bf16 .fp32
        (some (k9DequantSpec fp8Gsize hdiv inp scales rc.1 rc.2)))
      (fun st rc =>
        st.cell (addr `Input (rc.1.val * n + rc.2.val)) = .of .fp32 (some (inp rc.1 rc.2)) ∧
        st.cell (addr `Scales (rc.1.val * numGroups + rc.2.val / fp8Gsize)) =
          .of .fp32 (some (scales rc.1 ⟨rc.2.val / fp8Gsize, hdiv rc.2⟩)))
      (fun st rc hri ⟨hIni, hSci⟩ =>
        k9_dequant_cta R m n numGroups fp8Gsize hm hn hgPos hgLt hdivExact st hri inp scales rc.1 rc.2 hIni hSci)
      (fun st rc1 rc2 _ ⟨hIn2, hSc2⟩ =>
        ⟨by simp [DistState.putCell, addr_ne_of_reg (DSL.atomicName_toString_ne : (`Input).toString ≠ (`Out).toString), hIn2],
         by simp [DistState.putCell, addr_ne_of_reg (DSL.atomicName_toString_ne : (`Scales).toString ≠ (`Out).toString), hSc2]⟩)
      sched hnodup s hr (fun rc _ => ⟨hIn rc.1 rc.2, hSc rc.1 ⟨rc.2.val / fp8Gsize, hdiv rc.2⟩⟩)
  exact ⟨sFinal, hrun, fun r c => hout (r, c) (hcov (r, c)), fun a ha => hframe a (fun rc _ => ha rc.1 rc.2)⟩

/-- Negative control 1 for K9: `dequant_neg_wrong_group` always reads `Scales[m, 0]`,
disagreeing with `k9DequantSpec` whenever `inp row col ≠ 0` and
`scales row 0 ≠ scales row (col / fp8Gsize)`. -/
theorem k9_dequant_neg_wrong_group_disagrees (m n numGroups fp8Gsize : Nat)
    (hm : m ≤ 2 ^ 31) (hn : n < 2 ^ 31) (hngPos : 0 < numGroups)
    (hdiv : ∀ col : Fin n, col.val / fp8Gsize < numGroups)
    (s : DistState) (hr : 0 < s.numRanks)
    (inp : Fin m → Fin n → ℝ) (scales : Fin m → Fin numGroups → ℝ)
    (row : Fin m) (col : Fin n)
    (hinNz : inp row col ≠ 0)
    (hScNe : scales row ⟨0, hngPos⟩ ≠ scales row ⟨col.val / fp8Gsize, hdiv col⟩)
    (hIn : s.cell (addr `Input (row.val * n + col.val)) = .of .fp32 (some (inp row col)))
    (hSc0 : s.cell (addr `Scales (row.val * numGroups + 0)) =
      .of .fp32 (some (scales row ⟨0, hngPos⟩))) :
    ∃ sBad, (k9DequantNegWrongGroupBound m n numGroups).evalFloatThread .triv
        ⟨0, [row.val, col.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out (row.val * n + col.val)) =
        .of .bf16 (some (inp row col * scales row ⟨0, hngPos⟩)) ∧
      sBad.cell (addr `Out (row.val * n + col.val)) ≠
        .of .bf16 (some (k9DequantSpec fp8Gsize hdiv inp scales row col)) := by
  have _ := k9DequantNegWrongGroupBound_fastMath m n numGroups
  have hrun : (k9DequantNegWrongGroupBound m n numGroups).evalFloatThread .triv
      ⟨0, [row.val, col.val]⟩ 0 s =
      .ok (s.putCell (addr `Out (row.val * n + col.val))
        (.of .bf16 (some (inp row col * scales row ⟨0, hngPos⟩)))) := by
    rw [runK9LikeBody (k9DequantNegWrongGroupBound m n numGroups) `dequant_neg_wrong_group
      k9DequantNegWrongGroupBody .triv m n numGroups hm (Nat.le_of_lt hn) s hr row col rfl
      (k9DequantNegWrongGroupBound_accepted m n numGroups) rfl
      (k9DequantNegWrongGroupBound_allocations m n numGroups)]
    unfold k9DequantNegWrongGroupBody
    simp only [List.foldlM_cons, List.foldlM_nil]
    have hm0 : Expr.eval (k9Frame .triv m n numGroups row.val col.val s) (.ident `m) = .ok (.integer row.val) := by
      rw [Expr.eval]; rfl
    have hn0 : Expr.eval (k9Frame .triv m n numGroups row.val col.val s) (.ident `n) = .ok (.integer col.val) := by
      rw [Expr.eval]; rfl
    have hval_eval := eval_mat_2d_fp32 (k9Frame .triv m n numGroups row.val col.val s) .triv `Input
      m n row.val col.val (.ident `m) (.ident `n) row.isLt col.isLt (inp row col) rfl hm0 hn0 rfl hIn
    rw [step_var_fp32 _ `val _ (inp row col) rfl rfl hval_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { k9Frame .triv m n numGroups row.val col.val s with
      names := (`val, .float .fp32 (some (inp row col))) :: (k9Frame .triv m n numGroups row.val col.val s).names }
    have hm1 : Expr.eval f1 (.ident `m) = .ok (.integer row.val) := by rw [Expr.eval]; rfl
    have h0 : Expr.eval f1 (.integer 0) = .ok (.integer 0) := eval_nat_lit f1 0 (by decide)
    have hsc_eval := eval_mat_2d_fp32 f1 .triv `Scales m numGroups row.val 0 (.ident `m) (.integer 0)
      row.isLt hngPos (scales row ⟨0, hngPos⟩) rfl hm1 h0 rfl hSc0
    rw [step_var_fp32 f1 `scale _ (scales row ⟨0, hngPos⟩) rfl rfl hsc_eval]
    dsimp only
    set f2 : Expr.Frame := { f1 with
      names := (`scale, .float .fp32 (some (scales row ⟨0, hngPos⟩))) :: f1.names }
    have hmul : Expr.eval f2 (.binary .mul (.ident `val) (.ident `scale)) =
        .ok (.float .fp32 (some (inp row col * scales row ⟨0, hngPos⟩))) := by
      rw [Expr.eval]
      · simp only [Expr.eval, f2, f1, k9Frame, List.lookup, beq_self_eq_true,
          show (`val == `scale) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
        with_unfolding_all rfl
      all_goals intro h; cases h
    rw [step_store_2d_bf16 f2 .triv `Out m n row.val col.val row.isLt col.isLt _ _ rfl rfl rfl rfl hmul]
    simp only [Pure.pure, Except.pure, Expr.storeCell, RoundingModel.triv,
      f2, f1, k9Frame]
    rfl
  refine ⟨_, hrun, by simp [DistState.putCell], ?_⟩
  simp only [DistState.putCell, Function.update_self]
  intro heq
  have hval := congrArg (fun c : MemCell => c.readAs .bf16) heq
  simp [MemCell.readAs, MemCell.of, k9DequantSpec] at hval
  injection hval with hval
  exact hScNe (mul_left_cancel₀ hinNz hval)

/-- Negative control 2 for K9: `dequant_neg_no_scale` drops the scale factor (`Out[m, n] = val`),
disagreeing with `k9DequantSpec` whenever `inp row col ≠ 0` and
`scales row (col / fp8Gsize) ≠ 1`. -/
theorem k9_dequant_neg_no_scale_disagrees (m n numGroups fp8Gsize : Nat)
    (hm : m ≤ 2 ^ 31) (hn : n < 2 ^ 31)
    (hdiv : ∀ col : Fin n, col.val / fp8Gsize < numGroups)
    (s : DistState) (hr : 0 < s.numRanks)
    (inp : Fin m → Fin n → ℝ) (scales : Fin m → Fin numGroups → ℝ)
    (row : Fin m) (col : Fin n)
    (hinNz : inp row col ≠ 0)
    (hScNe1 : scales row ⟨col.val / fp8Gsize, hdiv col⟩ ≠ 1)
    (hIn : s.cell (addr `Input (row.val * n + col.val)) = .of .fp32 (some (inp row col))) :
    ∃ sBad, (k9DequantNegNoScaleBound m n numGroups).evalFloatThread .triv
        ⟨0, [row.val, col.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out (row.val * n + col.val)) = .of .bf16 (some (inp row col)) ∧
      sBad.cell (addr `Out (row.val * n + col.val)) ≠
        .of .bf16 (some (k9DequantSpec fp8Gsize hdiv inp scales row col)) := by
  have _ := k9DequantNegNoScaleBound_fastMath m n numGroups
  have hrun : (k9DequantNegNoScaleBound m n numGroups).evalFloatThread .triv
      ⟨0, [row.val, col.val]⟩ 0 s =
      .ok (s.putCell (addr `Out (row.val * n + col.val)) (.of .bf16 (some (inp row col)))) := by
    rw [runK9LikeBody (k9DequantNegNoScaleBound m n numGroups) `dequant_neg_no_scale
      k9DequantNegNoScaleBody .triv m n numGroups hm (Nat.le_of_lt hn) s hr row col rfl
      (k9DequantNegNoScaleBound_accepted m n numGroups) rfl
      (k9DequantNegNoScaleBound_allocations m n numGroups)]
    unfold k9DequantNegNoScaleBody
    simp only [List.foldlM_cons, List.foldlM_nil]
    have hm0 : Expr.eval (k9Frame .triv m n numGroups row.val col.val s) (.ident `m) = .ok (.integer row.val) := by
      rw [Expr.eval]; rfl
    have hn0 : Expr.eval (k9Frame .triv m n numGroups row.val col.val s) (.ident `n) = .ok (.integer col.val) := by
      rw [Expr.eval]; rfl
    have hval_eval := eval_mat_2d_fp32 (k9Frame .triv m n numGroups row.val col.val s) .triv `Input
      m n row.val col.val (.ident `m) (.ident `n) row.isLt col.isLt (inp row col) rfl hm0 hn0 rfl hIn
    rw [step_var_fp32 _ `val _ (inp row col) rfl rfl hval_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { k9Frame .triv m n numGroups row.val col.val s with
      names := (`val, .float .fp32 (some (inp row col))) :: (k9Frame .triv m n numGroups row.val col.val s).names }
    have hval1 : Expr.eval f1 (.ident `val) = .ok (.float .fp32 (some (inp row col))) := by
      rw [Expr.eval]; rfl
    rw [step_store_2d_bf16 f1 .triv `Out m n row.val col.val row.isLt col.isLt _ _ rfl rfl rfl rfl hval1]
    simp only [Pure.pure, Except.pure, Expr.storeCell, RoundingModel.triv,
      f1, k9Frame]
    rfl
  refine ⟨_, hrun, by simp [DistState.putCell], ?_⟩
  simp only [DistState.putCell, Function.update_self]
  intro heq
  have hval := congrArg (fun c : MemCell => c.readAs .bf16) heq
  simp [MemCell.readAs, MemCell.of, k9DequantSpec] at hval
  injection hval with hval
  have h1 : inp row col * 1 = inp row col * scales row ⟨col.val / fp8Gsize, hdiv col⟩ := by
    simpa [mul_one] using hval
  exact hScNe1 (mul_left_cancel₀ hinNz h1).symm

/-! ### Axiom and trust-assumption audits -/

#axiomsClean k5_ceil_div_cta
#axiomsClean k5_ceil_div_grid
#axiomsClean k5_ceil_div_neg_off_by_one_disagrees
#axiomsClean k7_gather_index_cta
#axiomsClean k7_gather_index_grid
#axiomsClean k7_gather_index_neg_drop_row_start_disagrees
#axiomsClean k7_gather_index_neg_no_topk_div_disagrees
#axiomsClean k8_quant_cta
#axiomsClean k8_quant_cta_oob_row_preserves_global
#axiomsClean k8_quant_grid
#axiomsClean k8_quant_grid_triv
#axiomsClean k8_quant_neg_drop_scale_row_guard_oob_fails
#axiomsClean k8_quant_neg_drop_scale_row_guard_clobbers_guard
#axiomsClean k8_quant_neg_no_fp8_max_inv_disagrees
#axiomsClean k9_dequant_cta
#axiomsClean k9_dequant_grid
#axiomsClean k9_dequant_neg_wrong_group_disagrees
#axiomsClean k9_dequant_neg_no_scale_disagrees

/--
info: Trust assumptions used by k5_ceil_div_cta:
  none
-/
#guard_msgs in #print_trust_assumptions k5_ceil_div_cta

/--
info: Trust assumptions used by k5_ceil_div_grid:
  none
-/
#guard_msgs in #print_trust_assumptions k5_ceil_div_grid

/--
info: Trust assumptions used by k5_ceil_div_neg_off_by_one_disagrees:
  none
-/
#guard_msgs in #print_trust_assumptions k5_ceil_div_neg_off_by_one_disagrees

/--
info: Trust assumptions used by k7_gather_index_cta:
  none
-/
#guard_msgs in #print_trust_assumptions k7_gather_index_cta

/--
info: Trust assumptions used by k7_gather_index_grid:
  none
-/
#guard_msgs in #print_trust_assumptions k7_gather_index_grid

/--
info: Trust assumptions used by k7_gather_index_neg_drop_row_start_disagrees:
  none
-/
#guard_msgs in #print_trust_assumptions k7_gather_index_neg_drop_row_start_disagrees

/--
info: Trust assumptions used by k7_gather_index_neg_no_topk_div_disagrees:
  none
-/
#guard_msgs in #print_trust_assumptions k7_gather_index_neg_no_topk_div_disagrees

/--
info: Trust assumptions used by k8_quant_cta:
  none
-/
#guard_msgs in #print_trust_assumptions k8_quant_cta

/--
info: Trust assumptions used by k8_quant_cta_oob_row_preserves_global:
  none
-/
#guard_msgs in #print_trust_assumptions k8_quant_cta_oob_row_preserves_global

/--
info: Trust assumptions used by k8_quant_grid:
  none
-/
#guard_msgs in #print_trust_assumptions k8_quant_grid

/--
info: Trust assumptions used by k8_quant_grid_triv:
  none
-/
#guard_msgs in #print_trust_assumptions k8_quant_grid_triv

/--
info: Trust assumptions used by k8_quant_neg_drop_scale_row_guard_oob_fails:
  none
-/
#guard_msgs in #print_trust_assumptions k8_quant_neg_drop_scale_row_guard_oob_fails

/--
info: Trust assumptions used by k8_quant_neg_drop_scale_row_guard_clobbers_guard:
  none
-/
#guard_msgs in #print_trust_assumptions k8_quant_neg_drop_scale_row_guard_clobbers_guard

/--
info: Trust assumptions used by k8_quant_neg_no_fp8_max_inv_disagrees:
  none
-/
#guard_msgs in #print_trust_assumptions k8_quant_neg_no_fp8_max_inv_disagrees

/--
info: Trust assumptions used by k9_dequant_cta:
  none
-/
#guard_msgs in #print_trust_assumptions k9_dequant_cta

/--
info: Trust assumptions used by k9_dequant_grid:
  none
-/
#guard_msgs in #print_trust_assumptions k9_dequant_grid

/--
info: Trust assumptions used by k9_dequant_neg_wrong_group_disagrees:
  none
-/
#guard_msgs in #print_trust_assumptions k9_dequant_neg_wrong_group_disagrees

/--
info: Trust assumptions used by k9_dequant_neg_no_scale_disagrees:
  none
-/
#guard_msgs in #print_trust_assumptions k9_dequant_neg_no_scale_disagrees

end
end VeriTile.Bench.TileLang.Tutorials.T04Local
