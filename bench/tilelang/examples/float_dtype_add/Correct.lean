import bench.tilelang.examples.float_dtype_add.Kernels
import bench.examples.FloatDTypeAdd.RealCorrect
import VeriTile.TileLang.DSL.RegionName
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Real-semantics correctness proofs for TileLang FloatDTypeAdd (#2585, Part A),
matching `bench/examples/FloatDTypeAdd/RealCorrect.lean` (unchanged).

Proves:
- Per-CTA and arbitrary `Nodup` covering-schedule whole-grid correctness for `float_add`
  and `float_add_commuted`, tracking the explicit FP32 fragment register `out_fp32` and
  global FP32 store through `Program.evalFloatThread`.
- Full global frame preservation on all global addresses outside `Out[0..n-1]`.
- Cell-for-cell agreement between `float_add` and `float_add_commuted` for every
  `RoundingModel R`.
- Negative control (`float_sub_disagrees_spec`): `x - y` disagrees with `x + y` whenever
  `ys i ≠ 0`.

Model boundary: real-number semantics with abstract rounding (`RoundingModel R`);
floating-point precision bounds remain separate from this exact-real proof. -/
namespace VeriTile.Bench.TileLang.Examples.FloatDTypeAdd
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def addr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

/-- CTA fragment-memory address for `out_fp32[0]`. -/
def outFragAddr (i : Nat) : Addr :=
  ⟨.fragment ⟨0, [i]⟩, ⟨(`out_fp32).toString⟩, 0⟩

/-- Specification (matching `bench/examples/FloatDTypeAdd/RealCorrect.lean`). -/
def floatAddSpec {n : Nat} (xs ys : Fin n → ℝ) (i : Fin n) : ℝ := xs i + ys i

private def vecView (n : Lean.Name) (len : Nat) (dt : TileDType := .fp32) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨len, 1⟩], dtype := dt }

private def outFragView (cta : Cta) : Expr.Scalar :=
  .region { base := ⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩, axes := [⟨1, 1⟩], dtype := .fp32 }

private def outFp32Alloc : Allocation :=
  ⟨`out_fp32, .fragment (.list [.integer 1]) (.ident `T.float32)⟩

private theorem addr_ne_frag (r : Lean.Name) (o : Nat) (j : Nat) :
    addr r o ≠ outFragAddr j := by
  intro h
  have := congrArg Addr.space h
  simp [addr, outFragAddr] at this

private theorem addr_ne_of_offset_any {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : o1 ≠ o2) : addr r1 o1 ≠ addr r2 o2 := fun heq => h (congrArg Addr.offset heq)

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
private theorem eval_vec_at_i_fp32 (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (len idx : Nat) (hidx : idx < len) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer idx))
    (hreg : f.names.lookup name = some (vecView name len .fp32))
    (hcell : f.memory.cell (addr name idx) = .of .fp32 (some v)) :
    Expr.eval f (.index name [.atIndex (.ident `i)]) = .ok (.float .fp32 (some v)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hi, hreg, vecView,
    region_select_1d (addr name 0) len idx .fp32 hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr name 0 with offset := (addr name 0).offset + idx } : Addr) =
      addr name idx := by simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem step_var_float (f : Expr.Frame) (vname : Lean.Name) (rhs : Value)
    (v : ℝ)
    (hnotfixed : f.fixed.elem vname = Bool.false)
    (hnotold : f.names.lookup vname = none)
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.variable vname) rhs) =
      .ok { f with names := (vname, .float .fp32 (some v)) :: f.names } := by
  have hnf : vname ∉ f.fixed := by simpa [List.elem_eq_mem] using hnotfixed
  simp only [Expr.step, hrhs, Expr.assign, hnf, hnotold, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store_out_fp32_frag (f : Expr.Frame) (R : RoundingModel) (cta : Cta)
    (rhs : Value) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `out_fp32 = some (outFragView cta))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index `out_fp32 [.atIndex (.integer 0)]) rhs) =
      .ok { f with memory := (f.memory.putCell ⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩
        (.of .fp32 (some v))) } := by
  have h031 : (0 : Nat) < 2 ^ 31 := by decide
  have haddr : ({ (⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ : Addr) with
      offset := (⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ : Addr).offset + 0 } : Addr) =
      ⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ := by simp
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, Expr.eval,
    Expr.integer, h031, ↓reduceIte, hreg, outFragView,
    region_select_1d ⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ 1 0 .fp32 (by decide),
    haddr, Expr.floats, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_out_fp32_frag (f : Expr.Frame) (R : RoundingModel) (cta : Cta) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `out_fp32 = some (outFragView cta))
    (hcell : f.memory.cell ⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ = .of .fp32 (some v)) :
    Expr.eval f (.index `out_fp32 [.atIndex (.integer 0)]) = .ok (.float .fp32 (some v)) := by
  have h031 : (0 : Nat) < 2 ^ 31 := by decide
  have haddr : ({ (⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ : Addr) with
      offset := (⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ : Addr).offset + 0 } : Addr) =
      ⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ := by simp
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, h031, ↓reduceIte, hreg,
    outFragView, region_select_1d ⟨.fragment cta, ⟨(`out_fp32).toString⟩, 0⟩ 1 0 .fp32 (by decide),
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store_1d_fp32 (f : Expr.Frame) (R : RoundingModel)
    (outName : Lean.Name) (len idx : Nat) (hidx : idx < len) (src : FloatDType)
    (rhs : Value) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer idx))
    (hreg : f.names.lookup outName = some (vecView outName len .fp32))
    (hrhs : Expr.eval f rhs = .ok (.float src (some v))) :
    Expr.step f (.assign (.index outName [.atIndex (.ident `i)]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr outName idx)
        (Expr.storeCell R (.global 0) .fp32 src (some v))) } := by
  have haddr : ({ addr outName 0 with offset := (addr outName 0).offset + idx } : Addr) =
      addr outName idx := by simp [addr]
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, Expr.eval,
    Expr.integer, hi, hreg, vecView, region_select_1d (addr outName 0) len idx .fp32 hidx,
    haddr, Expr.floats, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

private def faddFrame0 (R : RoundingModel) (n idx : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer idx), (`X, vecView `X n .fp32), (`Y, vecView `Y n .fp32),
              (`Out, vecView `Out n .fp32)]
    fixed := [`X, `Y, `Out, `i]
    floats := some (.real R) }

private def faddFrame1 (R : RoundingModel) (n idx : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := (`out_fp32, outFragView ⟨0, [idx]⟩) :: (faddFrame0 R n idx s).names
    fixed := `out_fp32 :: (faddFrame0 R n idx s).fixed
    floats := some (.real R) }

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem floatAddBound_allocations (n : Nat) :
    (floatAddBound n).allocations = .ok [outFp32Alloc] := by
  unfold Program.allocations
  simp only [floatAddBound, floatAddBody, outFp32Alloc, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem floatAddCommutedBound_allocations (n : Nat) :
    (floatAddCommutedBound n).allocations = .ok [outFp32Alloc] := by
  unfold Program.allocations
  simp only [floatAddCommutedBound, floatAddCommutedBody, outFp32Alloc, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem floatSubBound_allocations (n : Nat) :
    (floatSubBound n).allocations = .ok [outFp32Alloc] := by
  unfold Program.allocations
  simp only [floatSubBound, floatSubBody, outFp32Alloc, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runFloatAddLikeBody (p : Program) (fname : Lean.Name) (rest : List Statement)
    (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31) (s : DistState) (hr : 0 < s.numRanks) (i : Fin n)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `X, .required `Y],
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i]
          (.assign (.variable `out_fp32) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]) :: rest),
        .ret (.ident `Out)] })
    (halloc : p.allocations = .ok [outFp32Alloc])
    (hnoalloc : ∀ st ∈ rest, ∀ f, Expr.deviceStep [outFp32Alloc] ⟨0, [i.val]⟩ 0 f st = Expr.step f st) :
    p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← rest.foldlM Expr.step (faddFrame1 R n i.val s); pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [hmode, hacc, hctx, halloc, hp]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < n) = Bool.true := decide_eq_true i.isLt
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `X (.list [.integer n]) (.ident `T.float32),
      .annotate `Y (.list [.integer n]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`X, .list [.integer n], .ident `T.float32),
              (`Y, .list [.integer n], .ident `T.float32)],
            created := [(`Out, .list [.integer n], .ident `T.float32)] } := rfl
  have hnodup : ([`X, `Y, `Out, `i] : List Lean.Name).Nodup := by decide
  simp only [Params.preludeOf, hpre, Expr.denseAxes, Expr.parameter, Expr.globalTensor,
    Expr.region, Expr.dims, List.length, List.drop, List.all, List.filterMap,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.zip, List.zipWith,
    List.lookup, List.map, List.prod, List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Y == `X) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, List.foldlM_cons, Bind.bind, Except.bind,
    Pure.pure, Except.pure]
  have halloc_step : Expr.deviceStep [outFp32Alloc] ⟨0, [i.val]⟩ 0
      (faddFrame0 R n i.val s)
      (.assign (.variable `out_fp32) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok (faddFrame1 R n i.val s) := by
    unfold Expr.deviceStep
    simp only [outFp32Alloc, List.find?, beq_self_eq_true, Allocation.addr, AllocForm.space,
      Expr.region, Expr.dims, Expr.denseAxes, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, List.prod, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hfold : ∀ (l : List Statement) (f0 : Expr.Frame),
      (∀ st ∈ l, ∀ f, Expr.deviceStep [outFp32Alloc] ⟨0, [i.val]⟩ 0 f st = Expr.step f st) →
      l.foldlM (Expr.deviceStep [outFp32Alloc] ⟨0, [i.val]⟩ 0) f0 = l.foldlM Expr.step f0 := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons hd tl ih =>
      intro f0 hall
      simp only [List.foldlM_cons, hall hd List.mem_cons_self]
      cases Expr.step f0 hd with
      | error e => rfl
      | ok f1 => exact ih f1 (fun st hst f => hall st (List.mem_cons_of_mem hd hst) f)
  have halloc_step' : Expr.deviceStep [outFp32Alloc] ⟨0, [i.val]⟩ 0
      { memory := s,
        names := [(`i, .integer i.val),
          (`X, .region { base := { space := .global 0, region := ⟨(`X).toString⟩, offset := 0 }, axes := [⟨n, 1⟩], dtype := .fp32 }),
          (`Y, .region { base := { space := .global 0, region := ⟨(`Y).toString⟩, offset := 0 }, axes := [⟨n, 1⟩], dtype := .fp32 }),
          (`Out, .region { base := { space := .global 0, region := ⟨(`Out).toString⟩, offset := 0 }, axes := [⟨n, 1⟩], dtype := .fp32 })],
        fixed := [`X, `Y, `Out, `i],
        floats := some (.real R) }
      (.assign (.variable `out_fp32) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
      .ok (faddFrame1 R n i.val s) := halloc_step
  rw [halloc_step']
  simp only [hfold rest (faddFrame1 R n i.val s) hnoalloc]

open private Expr.deviceStep from VeriTile.TileLang.DSL.Expr in
/-- Per-CTA correctness of `float_add` for any `n ≤ 2^31`, `i : Fin n`, and `RoundingModel R`. -/
theorem float_add_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    (floatAddBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok ((s.putCell (outFragAddr i.val) (.of .fp32 (some (floatAddSpec xs ys i)))).putCell
        (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (floatAddSpec xs ys i)))) := by
  have _ := floatAddBound_fastMath n
  rw [runFloatAddLikeBody (floatAddBound n) `float_add floatAddBody.tail R n hn s hr i rfl
    (floatAddBound_accepted n) rfl (floatAddBound_allocations n)
    (fun st hst f => by
      simp only [floatAddBody, List.tail_cons, List.mem_cons, List.not_mem_nil, or_false] at hst
      rcases hst with rfl | rfl | rfl | rfl <;> (unfold Expr.deviceStep; simp [outFp32Alloc]))]
  unfold floatAddBody
  simp only [List.tail_cons, List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (faddFrame1 R n i.val s) `x (.index `X [.atIndex (.ident `i)]) (xs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `X n i.val i.isLt (xs i) rfl rfl rfl hx)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { faddFrame1 R n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (faddFrame1 R n i.val s).names }
  have hs2 := step_var_float f1 `y (.index `Y [.atIndex (.ident `i)]) (ys i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Y n i.val i.isLt (ys i) rfl rfl rfl hy)
  rw [hs2]; simp only [Bind.bind, Except.bind]
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys i))) :: f1.names }
  have hsum : Expr.eval f2 (.binary .add (.ident `x) (.ident `y)) =
      .ok (.float .fp32 (some (floatAddSpec xs ys i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, faddFrame1, faddFrame0, List.lookup, beq_self_eq_true,
        show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold floatAddSpec; with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_out_fp32_frag f2 R ⟨0, [i.val]⟩ _ (floatAddSpec xs ys i) rfl rfl hsum]
  simp only [Bind.bind, Except.bind]
  set f3 : Expr.Frame := { f2 with memory := f2.memory.putCell ⟨.fragment ⟨0, [i.val]⟩, ⟨(`out_fp32).toString⟩, 0⟩ (.of .fp32 (some (floatAddSpec xs ys i))) }
  have hread := eval_out_fp32_frag f3 R ⟨0, [i.val]⟩ (floatAddSpec xs ys i) rfl rfl
    (by simp [f3, DistState.putCell])
  rw [step_store_1d_fp32 f3 R `Out n i.val i.isLt .fp32 _ (floatAddSpec xs ys i) rfl rfl rfl hread]
  rfl

open private Expr.deviceStep from VeriTile.TileLang.DSL.Expr in
/-- Per-CTA correctness of `float_add_commuted` (`y + x`), matching `float_add`. -/
theorem float_add_commuted_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    (floatAddCommutedBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok ((s.putCell (outFragAddr i.val) (.of .fp32 (some (floatAddSpec xs ys i)))).putCell
        (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (floatAddSpec xs ys i)))) := by
  have _ := floatAddCommutedBound_fastMath n
  rw [runFloatAddLikeBody (floatAddCommutedBound n) `float_add_commuted floatAddCommutedBody.tail
    R n hn s hr i rfl (floatAddCommutedBound_accepted n) rfl (floatAddCommutedBound_allocations n)
    (fun st hst f => by
      simp only [floatAddCommutedBody, List.tail_cons, List.mem_cons, List.not_mem_nil, or_false] at hst
      rcases hst with rfl | rfl | rfl | rfl <;> (unfold Expr.deviceStep; simp [outFp32Alloc]))]
  unfold floatAddCommutedBody
  simp only [List.tail_cons, List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (faddFrame1 R n i.val s) `x (.index `X [.atIndex (.ident `i)]) (xs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `X n i.val i.isLt (xs i) rfl rfl rfl hx)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { faddFrame1 R n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (faddFrame1 R n i.val s).names }
  have hs2 := step_var_float f1 `y (.index `Y [.atIndex (.ident `i)]) (ys i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Y n i.val i.isLt (ys i) rfl rfl rfl hy)
  rw [hs2]; simp only [Bind.bind, Except.bind]
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys i))) :: f1.names }
  have hsum : Expr.eval f2 (.binary .add (.ident `y) (.ident `x)) =
      .ok (.float .fp32 (some (floatAddSpec xs ys i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, faddFrame1, faddFrame0, List.lookup, beq_self_eq_true,
        show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold floatAddSpec; rw [add_comm (xs i) (ys i)]; with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_out_fp32_frag f2 R ⟨0, [i.val]⟩ _ (floatAddSpec xs ys i) rfl rfl hsum]
  simp only [Bind.bind, Except.bind]
  set f3 : Expr.Frame := { f2 with memory := f2.memory.putCell ⟨.fragment ⟨0, [i.val]⟩, ⟨(`out_fp32).toString⟩, 0⟩ (.of .fp32 (some (floatAddSpec xs ys i))) }
  have hread := eval_out_fp32_frag f3 R ⟨0, [i.val]⟩ (floatAddSpec xs ys i) rfl rfl
    (by simp [f3, DistState.putCell])
  rw [step_store_1d_fp32 f3 R `Out n i.val i.isLt .fp32 _ (floatAddSpec xs ys i) rfl rfl rfl hread]
  rfl

/-- Execute a 1-D schedule of CTAs sequentially on `DistState`. -/
def runSchedule (R : RoundingModel) (p : Program) {n : Nat} :
    List (Fin n) → DistState → Except String DistState
  | [], s => .ok s
  | i :: rest, s => do
      let s' ← p.evalFloatThread R ⟨0, [i.val]⟩ 0 s
      runSchedule R p rest s'

private theorem runSchedule_pointwise_frag (R : RoundingModel) (p : Program) {n : Nat}
    (outName : Lean.Name) (fragVal : Fin n → MemCell) (val : Fin n → MemCell)
    (inv : DistState → Fin n → Prop)
    (hstep : ∀ s i, 0 < s.numRanks → inv s i →
      p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
        .ok ((s.putCell (outFragAddr i.val) (fragVal i)).putCell (addr outName i.val) (val i)))
    (hpres : ∀ s i j, j ≠ i → inv s j →
      inv ((s.putCell (outFragAddr i.val) (fragVal i)).putCell (addr outName i.val) (val i)) j)
    (sched : List (Fin n)) (hnodup : sched.Nodup)
    (s : DistState) (hr : 0 < s.numRanks) (hinv : ∀ j ∈ sched, inv s j) :
    ∃ sFinal, runSchedule R p sched s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ i ∈ sched, sFinal.cell (addr outName i.val) = val i) ∧
      (∀ (r : Lean.Name) (o : Nat), (∀ i ∈ sched, addr r o ≠ addr outName i.val) →
        sFinal.cell (addr r o) = s.cell (addr r o)) := by
  induction sched generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, by simp⟩
  | cons b rest ih =>
      rcases List.nodup_cons.mp hnodup with ⟨hbnot, hnodup_rest⟩
      have hb := hstep s b hr (hinv b List.mem_cons_self)
      let s' := (s.putCell (outFragAddr b.val) (fragVal b)).putCell (addr outName b.val) (val b)
      have hinv' : ∀ j ∈ rest, inv s' j := fun j hj =>
        hpres s b j (fun heq => hbnot (heq ▸ hj)) (hinv j (List.mem_cons_of_mem b hj))
      obtain ⟨sFinal, hrun, hranks, hout, hframe⟩ := ih hnodup_rest s' hr hinv'
      refine ⟨sFinal, ?_, hranks, ?_, ?_⟩
      · simp only [runSchedule, hb, Bind.bind, Except.bind]; exact hrun
      · intro i hi
        by_cases hmem : i ∈ rest
        · exact hout i hmem
        · have heq : i = b := (List.mem_cons.mp hi).resolve_right hmem
          subst heq
          have hno : ∀ j ∈ rest, addr outName i.val ≠ addr outName j.val := fun j hj hEq =>
            hmem (Fin.ext (congrArg Addr.offset hEq) ▸ hj)
          rw [hframe outName i.val hno]
          simp [s', DistState.putCell]
      · intro r o ha
        rw [hframe r o (fun j hj => ha j (List.mem_cons_of_mem b hj))]
        simp [s', DistState.putCell, ha b List.mem_cons_self, addr_ne_frag]

/-- Whole-grid schedule-independent correctness of `float_add` + full global frame preservation. -/
theorem float_add_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (xs ys : Fin n → ℝ) (sched : List (Fin n)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin n, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sFinal, runSchedule R (floatAddBound n) sched s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (floatAddSpec xs ys i))) ∧
      (∀ (r : Lean.Name) (o : Nat), (∀ i : Fin n, addr r o ≠ addr `Out i.val) →
        sFinal.cell (addr r o) = s.cell (addr r o)) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runSchedule_pointwise_frag R (floatAddBound n) `Out
      (fun i => .of .fp32 (some (floatAddSpec xs ys i)))
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (floatAddSpec xs ys i)))
      (fun st j => st.cell (addr `X j.val) = .of .fp32 (some (xs j)) ∧
                   st.cell (addr `Y j.val) = .of .fp32 (some (ys j)))
      (fun st i hri ⟨hxi, hyi⟩ => float_add_cta R n hn st hri xs ys i hxi hyi)
      (fun st i j hji ⟨hxj, hyj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, addr_ne_frag, hxj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, addr_ne_frag, hyj]⟩)
      sched hnodup s hr (fun j _ => ⟨hx j, hy j⟩)
  exact ⟨sFinal, hrun, fun i => hout i (hcov i), fun r o ha => hframe r o (fun i _ => ha i)⟩

/-- Whole-grid schedule-independent correctness of `float_add_commuted` + full global frame preservation. -/
theorem float_add_commuted_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (xs ys : Fin n → ℝ) (sched : List (Fin n)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin n, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sFinal, runSchedule R (floatAddCommutedBound n) sched s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (floatAddSpec xs ys i))) ∧
      (∀ (r : Lean.Name) (o : Nat), (∀ i : Fin n, addr r o ≠ addr `Out i.val) →
        sFinal.cell (addr r o) = s.cell (addr r o)) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runSchedule_pointwise_frag R (floatAddCommutedBound n) `Out
      (fun i => .of .fp32 (some (floatAddSpec xs ys i)))
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (floatAddSpec xs ys i)))
      (fun st j => st.cell (addr `X j.val) = .of .fp32 (some (xs j)) ∧
                   st.cell (addr `Y j.val) = .of .fp32 (some (ys j)))
      (fun st i hri ⟨hxi, hyi⟩ => float_add_commuted_cta R n hn st hri xs ys i hxi hyi)
      (fun st i j hji ⟨hxj, hyj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, addr_ne_frag, hxj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, addr_ne_frag, hyj]⟩)
      sched hnodup s hr (fun j _ => ⟨hx j, hy j⟩)
  exact ⟨sFinal, hrun, fun i => hout i (hcov i), fun r o ha => hframe r o (fun i _ => ha i)⟩

/-! ### Negative control -/

open private Expr.deviceStep from VeriTile.TileLang.DSL.Expr in
/-- Negative control: `float_sub` computes `xs i - ys i`, disagreeing with `floatAddSpec xs ys i`
whenever `ys i ≠ 0`. -/
theorem float_sub_disagrees_spec (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin n)
    (hy_nz : ys i ≠ 0)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sBad, (floatSubBound n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out i.val) = .of .fp32 (some (xs i - ys i)) ∧
      sBad.cell (addr `Out i.val) ≠ .of .fp32 (some (floatAddSpec xs ys i)) := by
  have _ := floatSubBound_fastMath n
  have hrun : (floatSubBound n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s =
      .ok ((s.putCell (outFragAddr i.val) (.of .fp32 (some (xs i - ys i)))).putCell
        (addr `Out i.val) (.of .fp32 (some (xs i - ys i)))) := by
    rw [runFloatAddLikeBody (floatSubBound n) `float_sub floatSubBody.tail .triv n hn s hr i rfl
      (floatSubBound_accepted n) rfl (floatSubBound_allocations n)
      (fun st hst f => by
        simp only [floatSubBody, List.tail_cons, List.mem_cons, List.not_mem_nil, or_false] at hst
        rcases hst with rfl | rfl | rfl | rfl <;> (unfold Expr.deviceStep; simp [outFp32Alloc]))]
    unfold floatSubBody
    simp only [List.tail_cons, List.foldlM_cons, List.foldlM_nil]
    have hs1 := step_var_float (faddFrame1 .triv n i.val s) `x (.index `X [.atIndex (.ident `i)]) (xs i)
      rfl rfl (eval_vec_at_i_fp32 _ .triv `X n i.val i.isLt (xs i) rfl rfl rfl hx)
    rw [hs1]; simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { faddFrame1 .triv n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (faddFrame1 .triv n i.val s).names }
    have hs2 := step_var_float f1 `y (.index `Y [.atIndex (.ident `i)]) (ys i)
      rfl rfl (eval_vec_at_i_fp32 f1 .triv `Y n i.val i.isLt (ys i) rfl rfl rfl hy)
    rw [hs2]; simp only [Bind.bind, Except.bind]
    set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys i))) :: f1.names }
    have hsub : Expr.eval f2 (.binary .sub (.ident `x) (.ident `y)) =
        .ok (.float .fp32 (some (xs i - ys i))) := by
      rw [Expr.eval]
      · simp only [Expr.eval, f2, f1, faddFrame1, faddFrame0, List.lookup, beq_self_eq_true,
          show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
        with_unfolding_all rfl
      all_goals intro h; cases h
    rw [step_store_out_fp32_frag f2 .triv ⟨0, [i.val]⟩ _ (xs i - ys i) rfl rfl hsub]
    simp only [Bind.bind, Except.bind]
    set f3 : Expr.Frame := { f2 with memory := f2.memory.putCell ⟨.fragment ⟨0, [i.val]⟩, ⟨(`out_fp32).toString⟩, 0⟩ (.of .fp32 (some (xs i - ys i))) }
    have hread := eval_out_fp32_frag f3 .triv ⟨0, [i.val]⟩ (xs i - ys i) rfl rfl
      (by simp [f3, DistState.putCell])
    rw [step_store_1d_fp32 f3 .triv `Out n i.val i.isLt .fp32 _ (xs i - ys i) rfl rfl rfl hread]
    rfl
  refine ⟨_, hrun, by simp [DistState.putCell], ?_⟩
  simp only [DistState.putCell, Function.update_self]
  intro heq
  have hval := congrArg (fun c : MemCell => c.readAs .fp32) heq
  simp [MemCell.readAs, MemCell.of, floatAddSpec] at hval
  injection hval with hval
  exact hy_nz (by linarith)

#axiomsClean float_add_cta
#axiomsClean float_add_commuted_cta
#axiomsClean float_add_grid
#axiomsClean float_add_commuted_grid
#axiomsClean float_sub_disagrees_spec

#print_trust_assumptions float_add_grid
#print_trust_assumptions float_add_commuted_grid
#print_trust_assumptions float_sub_disagrees_spec

end
end VeriTile.Bench.TileLang.Examples.FloatDTypeAdd
