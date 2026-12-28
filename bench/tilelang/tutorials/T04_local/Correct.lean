import bench.tilelang.tutorials.T04_local.Kernels
import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.Exec.Cta
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.GroupTheory.Perm.Basic

/-! Exact TileLang correctness proofs and negative controls for T04 single-GPU local kernels
K5 (`ceil_div_kernel`), K7 (`gather_index_kernel`), and K9 (`dequant_kernel`) (#2587 Part 3B).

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
      show (`GatherIndex == `ScatterIndex) = Bool.false from rfl,
      show decide ([`ScatterIndex, `GatherIndex, `offset] : List Lean.Name).Nodup = Bool.true from rfl,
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

/-- Helper: exact divisibility `numGroups * fp8Gsize = n` implies every column group index is in bounds. -/
private theorem k9_div_lt_of_exact {n numGroups fp8Gsize : Nat}
    (hdivExact : numGroups * fp8Gsize = n) (col : Fin n) :
    col.val / fp8Gsize < numGroups := by
  exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hdivExact]; exact col.isLt)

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
