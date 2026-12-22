import bench.tilelang.examples.flat_vector_add.Kernels
import bench.examples.FlatVectorAdd.RealCorrect
import VeriTile.TileLang.DSL.RegionName
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Real-semantics correctness proofs for TileLang FlatVectorAdd (#2585, Part A),
matching `bench/examples/FlatVectorAdd/RealCorrect.lean` (unchanged).

**Tail-handling contract difference vs Triton (`bench/examples/FlatVectorAdd/FlatVectorAdd.py`):**
- Triton (`bench/examples/FlatVectorAdd/FlatVectorAdd.py`) executes hardware-masked vector
  loads (`tl.load(ptr + offsets, mask=mask)`) producing undefined/masked values on inactive
  tail lanes `i ≥ nElements`, and a masked store (`tl.store(outReg + offsets, output,
  mask=mask)`) that skips inactive tail lanes altogether (neither reading nor writing
  `out[i]`, so tail cells do not need to carry `.real`/`.fp32`).
- TileLang (`bench/tilelang/examples/flat_vector_add/kernels.py`) has no hardware-masked
  vector load/store primitive in the admitted scalar/expression DSL; instead, tail lanes
  `n ≤ i < m` are handled by short-circuiting `T.if_then_else(i < N, ...)` guards:
  1. `x = T.if_then_else(i < N, X[i], 0.0)` and `y = T.if_then_else(i < N, Y[i], 0.0)`
     never index `X[i]` or `Y[i]` when `i ≥ n`, evaluating to `0.0` instead of undefined.
  2. `Out[i] = T.if_then_else(i < N, x + y, Out[i])` reads back and rewrites `Out[i]` on
     inactive tail lanes `n ≤ i < m`, passing the initial tail value `outInit i` through
     `Expr.storeCell R (.global 0) .fp32 .fp32`. Under `RoundingModel.triv`, `Out[i]` is
     preserved identically (`= .of .fp32 (some (outInit i))`), requiring initial tail cells
     `n ≤ i < m` to hold readable `.fp32` cells.

Proves:
- Per-CTA and arbitrary `Nodup` covering-schedule whole-grid correctness for
  `flat_vector_add` and `flat_vector_add_commuted` (active lanes `i < n` compute
  `xs i + ys i`; inactive tail lanes `n ≤ i < m` preserve `outInit i`; exterior addresses
  are untouched).
- Cell-for-cell agreement between `flat_vector_add` and `flat_vector_add_commuted` for
  every `RoundingModel R`.
- Negative controls:
  1. `flat_vector_add_unmasked_corrupts_tail`: dropping the store guard overwrites any
     nonzero inactive tail lane `n ≤ i < m` with `0.0 ≠ outInit i`.
  2. `flat_vector_sub_disagrees_spec`: `x - y` disagrees with `x + y` on any active lane
     `i < n` with `ys i ≠ 0`. -/
namespace VeriTile.Bench.TileLang.Examples.FlatVectorAdd
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def addr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

/-- Active-lane specification (matching `bench/examples/FlatVectorAdd/RealCorrect.lean`). -/
def flatVectorAddSpec {n : Nat} (xs ys : Fin n → ℝ) (i : Fin n) : ℝ := xs i + ys i

private def vecView (n : Lean.Name) (len : Nat) (dt : TileDType := .fp32) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨len, 1⟩], dtype := dt }

private theorem ofSci_0_0 : (OfScientific.ofScientific 0 Bool.true 1 : ℝ) = 0 := by norm_num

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

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_decimal_0_0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.0") = .ok (.float .real (some 0)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_0_0]
  with_unfolding_all rfl

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_i_lt_n (f : Expr.Frame) (idx n : Nat) (hn : n < 2 ^ 31)
    (hi : f.names.lookup `i = some (.integer idx)) :
    Expr.eval f (.binary .lt (.ident `i) (.integer n)) =
      .ok (.boolean (decide (idx < n))) := by
  rw [Expr.eval]
  · simp only [Expr.eval, hi, hn, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    unfold Expr.binary
    simp only [Expr.intOf, Int.ofNat_lt, Pure.pure, Except.pure]
  all_goals intro h; cases h

open private Expr.boolean from VeriTile.TileLang.DSL.Expr in
private theorem eval_ite_true (f : Expr.Frame) (cond yes no : Value) (v : Expr.Scalar)
    (hc : Expr.eval f cond = .ok (.boolean Bool.true))
    (hy : Expr.eval f yes = .ok v) :
    Expr.eval f (.call `T.if_then_else [.pos cond, .pos yes, .pos no]) = .ok v := by
  rw [Expr.eval, hc]
  simp only [Expr.boolean, ↓reduceIte, Bind.bind, Except.bind, hy]

open private Expr.boolean from VeriTile.TileLang.DSL.Expr in
private theorem eval_ite_false (f : Expr.Frame) (cond yes no : Value) (v : Expr.Scalar)
    (hc : Expr.eval f cond = .ok (.boolean Bool.false))
    (hn : Expr.eval f no = .ok v) :
    Expr.eval f (.call `T.if_then_else [.pos cond, .pos yes, .pos no]) = .ok v := by
  rw [Expr.eval, hc]
  simp only [Expr.boolean, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind, hn]

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem step_var_float (f : Expr.Frame) (vname : Lean.Name) (rhs : Value)
    (dt : FloatDType) (v : ℝ)
    (hdt : dt = .fp32 ∨ dt = .real)
    (hnotfixed : f.fixed.elem vname = Bool.false)
    (hnotold : f.names.lookup vname = none)
    (hrhs : Expr.eval f rhs = .ok (.float dt (some v))) :
    Expr.step f (.assign (.variable vname) rhs) =
      .ok { f with names := (vname, .float .fp32 (some v)) :: f.names } := by
  have hnf : vname ∉ f.fixed := by simpa [List.elem_eq_mem] using hnotfixed
  simp only [Expr.step, hrhs, Expr.assign, hnf, hnotold, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  rcases hdt with rfl | rfl <;> rfl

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

private def flatFrame (R : RoundingModel) (m n idx : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer idx), (`X, vecView `X n .fp32), (`Y, vecView `Y n .fp32),
              (`Out, vecView `Out m .fp32)]
    fixed := [`X, `Y, `Out, `i]
    floats := some (.real R) }

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem flatVectorAddBound_allocations (m n : Nat) :
    (flatVectorAddBound m n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [flatVectorAddBound, flatVectorAddBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem flatVectorAddCommutedBound_allocations (m n : Nat) :
    (flatVectorAddCommutedBound m n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [flatVectorAddCommutedBound, flatVectorAddCommutedBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem flatVectorAddUnmaskedBound_allocations (m n : Nat) :
    (flatVectorAddUnmaskedBound m n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [flatVectorAddUnmaskedBound, flatVectorAddUnmaskedBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem flatVectorSubBound_allocations (m n : Nat) :
    (flatVectorSubBound m n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [flatVectorSubBound, flatVectorSubBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, List.any, List.cons_append, List.flatMap, List.map, List.append_nil,
    List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runFlatLikeBody (p : Program) (fname : Lean.Name) (body : List Statement)
    (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31) (s : DistState) (hr : 0 < s.numRanks) (i : Fin m)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `X, .required `Y],
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i] body,
        .ret (.ident `Out)] })
    (halloc : p.allocations = .ok []) :
    p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← body.foldlM Expr.step (flatFrame R m n i.val s); pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer m], [`i], [.integer 1, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [hmode, hacc, hctx, halloc, hp]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < m) = Bool.true := decide_eq_true i.isLt
  have hmle : decide (m ≤ 2 ^ 31) = Bool.true := decide_eq_true hm
  have hpre : Params.readPrelude {} [
      .annotate `X (.list [.integer n]) (.ident `T.float32),
      .annotate `Y (.list [.integer n]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`X, .list [.integer n], .ident `T.float32),
              (`Y, .list [.integer n], .ident `T.float32)],
            created := [(`Out, .list [.integer m], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`X, `Y, `Out, `i] : List Lean.Name).Nodup := by decide
  simp only [Params.preludeOf, hpre, Expr.denseAxes, Expr.parameter, Expr.globalTensor,
    Expr.region, Expr.dims, hdev, List.length, List.drop, List.all, List.filterMap,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.zip, List.zipWith,
    List.lookup, List.map, List.prod, List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Y == `X) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hmle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-- Per-CTA correctness of `flat_vector_add`: on active lanes `i < n`, writes
`storeCell R (.global 0) .fp32 .fp32 (some (xs i + ys i))`; on inactive tail lanes
`n ≤ i < m`, reads and writes back `outInit i` through `storeCell`. -/
theorem flat_vector_add_cta (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (outInit : Fin m → ℝ) (i : Fin m)
    (hx : ∀ h : i.val < n, s.cell (addr `X i.val) = .of .fp32 (some (xs ⟨i.val, h⟩)))
    (hy : ∀ h : i.val < n, s.cell (addr `Y i.val) = .of .fp32 (some (ys ⟨i.val, h⟩)))
    (hout : ¬ i.val < n → s.cell (addr `Out i.val) = .of .fp32 (some (outInit i))) :
    (flatVectorAddBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32
          (some (if h : i.val < n then flatVectorAddSpec xs ys ⟨i.val, h⟩ else outInit i)))) := by
  have _ := flatVectorAddBound_fastMath m n
  have hn31 : n < 2 ^ 31 := Nat.lt_of_le_of_lt hn hm
  rw [runFlatLikeBody (flatVectorAddBound m n) `flat_vector_add (flatVectorAddBody n)
    R m n (Nat.le_of_lt hm) s hr i rfl (flatVectorAddBound_accepted m n) rfl
    (flatVectorAddBound_allocations m n)]
  unfold flatVectorAddBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  by_cases hlt : i.val < n
  · have hcond0 : Expr.eval (flatFrame R m n i.val s) (.binary .lt (.ident `i) (.integer n)) =
        .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n (flatFrame R m n i.val s) i.val n hn31 rfl
    have hx_eval : Expr.eval (flatFrame R m n i.val s)
        (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)),
          .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]) =
        .ok (.float .fp32 (some (xs ⟨i.val, hlt⟩))) :=
      eval_ite_true _ _ _ _ _ hcond0
        (eval_vec_at_i_fp32 _ R `X n i.val hlt (xs ⟨i.val, hlt⟩) rfl rfl rfl (hx hlt))
    rw [step_var_float _ `x _ .fp32 (xs ⟨i.val, hlt⟩) (Or.inl rfl) rfl rfl hx_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { flatFrame R m n i.val s with
      names := (`x, .float .fp32 (some (xs ⟨i.val, hlt⟩))) :: (flatFrame R m n i.val s).names }
    have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n f1 i.val n hn31 rfl
    have hy_eval : Expr.eval f1
        (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)),
          .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]) =
        .ok (.float .fp32 (some (ys ⟨i.val, hlt⟩))) :=
      eval_ite_true _ _ _ _ _ hcond1
        (eval_vec_at_i_fp32 f1 R `Y n i.val hlt (ys ⟨i.val, hlt⟩) rfl rfl rfl (hy hlt))
    rw [step_var_float f1 `y _ .fp32 (ys ⟨i.val, hlt⟩) (Or.inl rfl) rfl rfl hy_eval]
    dsimp only
    set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys ⟨i.val, hlt⟩))) :: f1.names }
    have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n f2 i.val n hn31 rfl
    have hsum : Expr.eval f2 (.binary .add (.ident `x) (.ident `y)) =
        .ok (.float .fp32 (some (flatVectorAddSpec xs ys ⟨i.val, hlt⟩))) := by
      rw [Expr.eval]
      · simp only [Expr.eval, f2, f1, flatFrame, List.lookup, beq_self_eq_true,
          show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
        unfold flatVectorAddSpec; with_unfolding_all rfl
      all_goals intro h; cases h
    have hrhs := eval_ite_true f2 _ _ (.index `Out [.atIndex (.ident `i)]) _ hcond2 hsum
    rw [step_store_1d_fp32 f2 R `Out m i.val i.isLt .fp32 _ _ rfl rfl rfl hrhs]
    simp only [hlt, ↓reduceDIte]; rfl
  · have hcond0 : Expr.eval (flatFrame R m n i.val s) (.binary .lt (.ident `i) (.integer n)) =
        .ok (.boolean Bool.false) := by
      simpa [hlt] using eval_i_lt_n (flatFrame R m n i.val s) i.val n hn31 rfl
    have hx_eval : Expr.eval (flatFrame R m n i.val s)
        (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)),
          .pos (.index `X [.atIndex (.ident `i)]), .pos (.decimal "0.0")]) =
        .ok (.float .real (some 0)) :=
      eval_ite_false _ _ _ _ _ hcond0 (eval_decimal_0_0 _ R rfl)
    rw [step_var_float _ `x _ .real 0 (Or.inr rfl) rfl rfl hx_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { flatFrame R m n i.val s with
      names := (`x, .float .fp32 (some 0)) :: (flatFrame R m n i.val s).names }
    have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
      simpa [hlt] using eval_i_lt_n f1 i.val n hn31 rfl
    have hy_eval : Expr.eval f1
        (.call `T.if_then_else [.pos (.binary .lt (.ident `i) (.integer n)),
          .pos (.index `Y [.atIndex (.ident `i)]), .pos (.decimal "0.0")]) =
        .ok (.float .real (some 0)) :=
      eval_ite_false _ _ _ _ _ hcond1 (eval_decimal_0_0 f1 R rfl)
    rw [step_var_float f1 `y _ .real 0 (Or.inr rfl) rfl rfl hy_eval]
    dsimp only
    set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some 0)) :: f1.names }
    have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
      simpa [hlt] using eval_i_lt_n f2 i.val n hn31 rfl
    have ho_eval := eval_vec_at_i_fp32 f2 R `Out m i.val i.isLt (outInit i) rfl rfl rfl (hout hlt)
    have hrhs := eval_ite_false f2 _ (.binary .add (.ident `x) (.ident `y)) _ _ hcond2 ho_eval
    rw [step_store_1d_fp32 f2 R `Out m i.val i.isLt .fp32 _ _ rfl rfl rfl hrhs]
    simp only [hlt, ↓reduceDIte]; rfl

/-- Per-CTA correctness of `flat_vector_add_commuted` (`y + x`), matching `flat_vector_add`. -/
theorem flat_vector_add_commuted_cta (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (outInit : Fin m → ℝ) (i : Fin m)
    (hx : ∀ h : i.val < n, s.cell (addr `X i.val) = .of .fp32 (some (xs ⟨i.val, h⟩)))
    (hy : ∀ h : i.val < n, s.cell (addr `Y i.val) = .of .fp32 (some (ys ⟨i.val, h⟩)))
    (hout : ¬ i.val < n → s.cell (addr `Out i.val) = .of .fp32 (some (outInit i))) :
    (flatVectorAddCommutedBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32
          (some (if h : i.val < n then flatVectorAddSpec xs ys ⟨i.val, h⟩ else outInit i)))) := by
  have _ := flatVectorAddCommutedBound_fastMath m n
  have hn31 : n < 2 ^ 31 := Nat.lt_of_le_of_lt hn hm
  rw [runFlatLikeBody (flatVectorAddCommutedBound m n) `flat_vector_add_commuted
    (flatVectorAddCommutedBody n) R m n (Nat.le_of_lt hm) s hr i rfl
    (flatVectorAddCommutedBound_accepted m n) rfl (flatVectorAddCommutedBound_allocations m n)]
  unfold flatVectorAddCommutedBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  by_cases hlt : i.val < n
  · have hcond0 : Expr.eval (flatFrame R m n i.val s) (.binary .lt (.ident `i) (.integer n)) =
        .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n (flatFrame R m n i.val s) i.val n hn31 rfl
    have hx_eval := eval_ite_true (flatFrame R m n i.val s) _ _ (.decimal "0.0") _ hcond0
      (eval_vec_at_i_fp32 _ R `X n i.val hlt (xs ⟨i.val, hlt⟩) rfl rfl rfl (hx hlt))
    rw [step_var_float _ `x _ .fp32 (xs ⟨i.val, hlt⟩) (Or.inl rfl) rfl rfl hx_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { flatFrame R m n i.val s with
      names := (`x, .float .fp32 (some (xs ⟨i.val, hlt⟩))) :: (flatFrame R m n i.val s).names }
    have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n f1 i.val n hn31 rfl
    have hy_eval := eval_ite_true f1 _ _ (.decimal "0.0") _ hcond1
      (eval_vec_at_i_fp32 f1 R `Y n i.val hlt (ys ⟨i.val, hlt⟩) rfl rfl rfl (hy hlt))
    rw [step_var_float f1 `y _ .fp32 (ys ⟨i.val, hlt⟩) (Or.inl rfl) rfl rfl hy_eval]
    dsimp only
    set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys ⟨i.val, hlt⟩))) :: f1.names }
    have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n f2 i.val n hn31 rfl
    have hsum : Expr.eval f2 (.binary .add (.ident `y) (.ident `x)) =
        .ok (.float .fp32 (some (flatVectorAddSpec xs ys ⟨i.val, hlt⟩))) := by
      rw [Expr.eval]
      · simp only [Expr.eval, f2, f1, flatFrame, List.lookup, beq_self_eq_true,
          show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
        unfold flatVectorAddSpec
        rw [add_comm (xs ⟨i.val, hlt⟩) (ys ⟨i.val, hlt⟩)]
        with_unfolding_all rfl
      all_goals intro h; cases h
    have hrhs := eval_ite_true f2 _ _ (.index `Out [.atIndex (.ident `i)]) _ hcond2 hsum
    rw [step_store_1d_fp32 f2 R `Out m i.val i.isLt .fp32 _ _ rfl rfl rfl hrhs]
    simp only [hlt, ↓reduceDIte]; rfl
  · have hcond0 : Expr.eval (flatFrame R m n i.val s) (.binary .lt (.ident `i) (.integer n)) =
        .ok (.boolean Bool.false) := by
      simpa [hlt] using eval_i_lt_n (flatFrame R m n i.val s) i.val n hn31 rfl
    have hx_eval := eval_ite_false (flatFrame R m n i.val s) _ (.index `X [.atIndex (.ident `i)]) _ _ hcond0 (eval_decimal_0_0 _ R rfl)
    rw [step_var_float _ `x _ .real 0 (Or.inr rfl) rfl rfl hx_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { flatFrame R m n i.val s with
      names := (`x, .float .fp32 (some 0)) :: (flatFrame R m n i.val s).names }
    have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
      simpa [hlt] using eval_i_lt_n f1 i.val n hn31 rfl
    have hy_eval := eval_ite_false f1 _ (.index `Y [.atIndex (.ident `i)]) _ _ hcond1 (eval_decimal_0_0 f1 R rfl)
    rw [step_var_float f1 `y _ .real 0 (Or.inr rfl) rfl rfl hy_eval]
    dsimp only
    set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some 0)) :: f1.names }
    have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
      simpa [hlt] using eval_i_lt_n f2 i.val n hn31 rfl
    have ho_eval := eval_vec_at_i_fp32 f2 R `Out m i.val i.isLt (outInit i) rfl rfl rfl (hout hlt)
    have hrhs := eval_ite_false f2 _ (.binary .add (.ident `y) (.ident `x)) _ _ hcond2 ho_eval
    rw [step_store_1d_fp32 f2 R `Out m i.val i.isLt .fp32 _ _ rfl rfl rfl hrhs]
    simp only [hlt, ↓reduceDIte]; rfl

/-- Execute a 1-D schedule of CTAs sequentially on `DistState`. -/
def runSchedule (R : RoundingModel) (p : Program) {m : Nat} :
    List (Fin m) → DistState → Except String DistState
  | [], s => .ok s
  | i :: rest, s => do
      let s' ← p.evalFloatThread R ⟨0, [i.val]⟩ 0 s
      runSchedule R p rest s'

private theorem runSchedule_pointwise (R : RoundingModel) (p : Program) {m : Nat}
    (outName : Lean.Name) (val : Fin m → MemCell) (inv : DistState → Fin m → Prop)
    (hstep : ∀ s i, 0 < s.numRanks → inv s i →
      p.evalFloatThread R ⟨0, [i.val]⟩ 0 s = .ok (s.putCell (addr outName i.val) (val i)))
    (hpres : ∀ s i j, j ≠ i → inv s j → inv (s.putCell (addr outName i.val) (val i)) j)
    (sched : List (Fin m)) (hnodup : sched.Nodup)
    (s : DistState) (hr : 0 < s.numRanks) (hinv : ∀ j ∈ sched, inv s j) :
    ∃ sFinal, runSchedule R p sched s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ i ∈ sched, sFinal.cell (addr outName i.val) = val i) ∧
      (∀ a : Addr, (∀ i ∈ sched, a ≠ addr outName i.val) → sFinal.cell a = s.cell a) := by
  induction sched generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, by simp⟩
  | cons b rest ih =>
      rcases List.nodup_cons.mp hnodup with ⟨hbnot, hnodup_rest⟩
      have hb := hstep s b hr (hinv b List.mem_cons_self)
      let s' := s.putCell (addr outName b.val) (val b)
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
          rw [hframe (addr outName i.val) hno]
          simp [s', DistState.putCell]
      · intro a ha
        rw [hframe a (fun j hj => ha j (List.mem_cons_of_mem b hj))]
        simp [s', DistState.putCell, ha b List.mem_cons_self]

/-- Whole-grid schedule-independent correctness of `flat_vector_add` + tail & frame preservation.
Active lanes `i < n` receive `xs i + ys i`; inactive tail lanes `n ≤ i < m` preserve `outInit i`
via `storeCell` (exact under `R = .triv`); exterior addresses are untouched. -/
theorem flat_vector_add_grid (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (xs ys : Fin n → ℝ) (outInit : Fin m → ℝ)
    (sched : List (Fin m)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin m, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i)))
    (hout : ∀ i : Fin m, ¬ i.val < n → s.cell (addr `Out i.val) = .of .fp32 (some (outInit i))) :
    ∃ sFinal, runSchedule R (flatVectorAddBound m n) sched s = .ok sFinal ∧
      (∀ i : Fin m, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some (if h : i.val < n then flatVectorAddSpec xs ys ⟨i.val, h⟩ else outInit i))) ∧
      (∀ a : Addr, (∀ i : Fin m, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout', hframe⟩ :=
    runSchedule_pointwise R (flatVectorAddBound m n) `Out
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32
        (some (if h : i.val < n then flatVectorAddSpec xs ys ⟨i.val, h⟩ else outInit i)))
      (fun st j => (∀ h : j.val < n, st.cell (addr `X j.val) = .of .fp32 (some (xs ⟨j.val, h⟩))) ∧
                   (∀ h : j.val < n, st.cell (addr `Y j.val) = .of .fp32 (some (ys ⟨j.val, h⟩))) ∧
                   (¬ j.val < n → st.cell (addr `Out j.val) = .of .fp32 (some (outInit j))))
      (fun st i hri ⟨hxi, hyi, hoi⟩ =>
        flat_vector_add_cta R m n hn hm st hri xs ys outInit i hxi hyi hoi)
      (fun st i j hji ⟨hxj, hyj, hoj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨fun h => by simp [DistState.putCell, addr_ne_of_offset_any hne, hxj h],
         fun h => by simp [DistState.putCell, addr_ne_of_offset_any hne, hyj h],
         fun h => by simp [DistState.putCell, addr_ne_of_offset_any hne, hoj h]⟩)
      sched hnodup s hr (fun j _ => ⟨fun h => hx ⟨j.val, h⟩, fun h => hy ⟨j.val, h⟩, hout j⟩)
  exact ⟨sFinal, hrun, fun i => hout' i (hcov i), fun a ha => hframe a (fun i _ => ha i)⟩

/-- Whole-grid schedule-independent correctness of `flat_vector_add_commuted` + tail & frame preservation. -/
theorem flat_vector_add_commuted_grid (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (xs ys : Fin n → ℝ) (outInit : Fin m → ℝ)
    (sched : List (Fin m)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin m, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i)))
    (hout : ∀ i : Fin m, ¬ i.val < n → s.cell (addr `Out i.val) = .of .fp32 (some (outInit i))) :
    ∃ sFinal, runSchedule R (flatVectorAddCommutedBound m n) sched s = .ok sFinal ∧
      (∀ i : Fin m, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32
          (some (if h : i.val < n then flatVectorAddSpec xs ys ⟨i.val, h⟩ else outInit i))) ∧
      (∀ a : Addr, (∀ i : Fin m, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout', hframe⟩ :=
    runSchedule_pointwise R (flatVectorAddCommutedBound m n) `Out
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32
        (some (if h : i.val < n then flatVectorAddSpec xs ys ⟨i.val, h⟩ else outInit i)))
      (fun st j => (∀ h : j.val < n, st.cell (addr `X j.val) = .of .fp32 (some (xs ⟨j.val, h⟩))) ∧
                   (∀ h : j.val < n, st.cell (addr `Y j.val) = .of .fp32 (some (ys ⟨j.val, h⟩))) ∧
                   (¬ j.val < n → st.cell (addr `Out j.val) = .of .fp32 (some (outInit j))))
      (fun st i hri ⟨hxi, hyi, hoi⟩ =>
        flat_vector_add_commuted_cta R m n hn hm st hri xs ys outInit i hxi hyi hoi)
      (fun st i j hji ⟨hxj, hyj, hoj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨fun h => by simp [DistState.putCell, addr_ne_of_offset_any hne, hxj h],
         fun h => by simp [DistState.putCell, addr_ne_of_offset_any hne, hyj h],
         fun h => by simp [DistState.putCell, addr_ne_of_offset_any hne, hoj h]⟩)
      sched hnodup s hr (fun j _ => ⟨fun h => hx ⟨j.val, h⟩, fun h => hy ⟨j.val, h⟩, hout j⟩)
  exact ⟨sFinal, hrun, fun i => hout' i (hcov i), fun a ha => hframe a (fun i _ => ha i)⟩

/-! ### Negative controls -/

/-- Negative control 1 (tail-guard violation): `flat_vector_add_unmasked` overwrites any
inactive tail lane `n ≤ i < m` with `0.0`, failing the tail-preservation contract whenever
`outInit i ≠ 0`. -/
theorem flat_vector_add_unmasked_corrupts_tail (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (outInit : Fin m → ℝ) (i : Fin m)
    (htail : ¬ i.val < n) (hnz : outInit i ≠ 0) :
    ∃ sBad, (flatVectorAddUnmaskedBound m n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out i.val) = .of .fp32 (some 0) ∧
      sBad.cell (addr `Out i.val) ≠ .of .fp32 (some (outInit i)) := by
  have _ := flatVectorAddUnmaskedBound_fastMath m n
  have hn31 : n < 2 ^ 31 := Nat.lt_of_le_of_lt hn hm
  have hrun : (flatVectorAddUnmaskedBound m n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val) (.of .fp32 (some 0))) := by
    rw [runFlatLikeBody (flatVectorAddUnmaskedBound m n) `flat_vector_add_unmasked
      (flatVectorAddUnmaskedBody n) .triv m n (Nat.le_of_lt hm) s hr i rfl
      (flatVectorAddUnmaskedBound_accepted m n) rfl (flatVectorAddUnmaskedBound_allocations m n)]
    unfold flatVectorAddUnmaskedBody
    simp only [List.foldlM_cons, List.foldlM_nil]
    have hcond0 : Expr.eval (flatFrame .triv m n i.val s) (.binary .lt (.ident `i) (.integer n)) =
        .ok (.boolean Bool.false) := by
      simpa [htail] using eval_i_lt_n (flatFrame .triv m n i.val s) i.val n hn31 rfl
    have hx_eval := eval_ite_false (flatFrame .triv m n i.val s) _ (.index `X [.atIndex (.ident `i)]) _ _ hcond0 (eval_decimal_0_0 _ .triv rfl)
    rw [step_var_float _ `x _ .real 0 (Or.inr rfl) rfl rfl hx_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { flatFrame .triv m n i.val s with
      names := (`x, .float .fp32 (some 0)) :: (flatFrame .triv m n i.val s).names }
    have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
      simpa [htail] using eval_i_lt_n f1 i.val n hn31 rfl
    have hy_eval := eval_ite_false f1 _ (.index `Y [.atIndex (.ident `i)]) _ _ hcond1 (eval_decimal_0_0 f1 .triv rfl)
    rw [step_var_float f1 `y _ .real 0 (Or.inr rfl) rfl rfl hy_eval]
    dsimp only
    set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some 0)) :: f1.names }
    have hsum : Expr.eval f2 (.binary .add (.ident `x) (.ident `y)) =
        .ok (.float .fp32 (some ((0 : ℝ) + 0))) := by
      rw [Expr.eval]
      · simp only [Expr.eval, f2, f1, flatFrame, List.lookup, beq_self_eq_true,
          show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
        with_unfolding_all rfl
      all_goals intro h; cases h
    rw [add_zero] at hsum
    rw [step_store_1d_fp32 f2 .triv `Out m i.val i.isLt .fp32 _ 0 rfl rfl rfl hsum]
    rfl
  refine ⟨s.putCell (addr `Out i.val) (.of .fp32 (some 0)), hrun, by simp [DistState.putCell], ?_⟩
  simp only [DistState.putCell, Function.update_self]
  intro heq
  have hval := congrArg (fun c : MemCell => c.readAs .fp32) heq
  simp [MemCell.readAs, MemCell.of] at hval
  injection hval with hval
  exact hnz hval.symm

/-- Negative control 2 (arithmetic violation): `flat_vector_sub` computes `xs i - ys i` on
active lanes `i < n`, disagreeing with `flatVectorAddSpec xs ys i` whenever `ys i ≠ 0`. -/
theorem flat_vector_sub_disagrees_spec (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin m)
    (hlt : i.val < n) (hy_nz : ys ⟨i.val, hlt⟩ ≠ 0)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs ⟨i.val, hlt⟩)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys ⟨i.val, hlt⟩))) :
    ∃ sBad, (flatVectorSubBound m n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out i.val) = .of .fp32 (some (xs ⟨i.val, hlt⟩ - ys ⟨i.val, hlt⟩)) ∧
      sBad.cell (addr `Out i.val) ≠ .of .fp32 (some (flatVectorAddSpec xs ys ⟨i.val, hlt⟩)) := by
  have _ := flatVectorSubBound_fastMath m n
  have hn31 : n < 2 ^ 31 := Nat.lt_of_le_of_lt hn hm
  have hrun : (flatVectorSubBound m n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val) (.of .fp32 (some (xs ⟨i.val, hlt⟩ - ys ⟨i.val, hlt⟩)))) := by
    rw [runFlatLikeBody (flatVectorSubBound m n) `flat_vector_sub (flatVectorSubBody n)
      .triv m n (Nat.le_of_lt hm) s hr i rfl (flatVectorSubBound_accepted m n) rfl
      (flatVectorSubBound_allocations m n)]
    unfold flatVectorSubBody
    simp only [List.foldlM_cons, List.foldlM_nil]
    have hcond0 : Expr.eval (flatFrame .triv m n i.val s) (.binary .lt (.ident `i) (.integer n)) =
        .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n (flatFrame .triv m n i.val s) i.val n hn31 rfl
    have hx_eval := eval_ite_true (flatFrame .triv m n i.val s) _ _ (.decimal "0.0") _ hcond0
      (eval_vec_at_i_fp32 _ .triv `X n i.val hlt (xs ⟨i.val, hlt⟩) rfl rfl rfl hx)
    rw [step_var_float _ `x _ .fp32 (xs ⟨i.val, hlt⟩) (Or.inl rfl) rfl rfl hx_eval]
    simp only [Bind.bind, Except.bind]
    set f1 : Expr.Frame := { flatFrame .triv m n i.val s with
      names := (`x, .float .fp32 (some (xs ⟨i.val, hlt⟩))) :: (flatFrame .triv m n i.val s).names }
    have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n f1 i.val n hn31 rfl
    have hy_eval := eval_ite_true f1 _ _ (.decimal "0.0") _ hcond1
      (eval_vec_at_i_fp32 f1 .triv `Y n i.val hlt (ys ⟨i.val, hlt⟩) rfl rfl rfl hy)
    rw [step_var_float f1 `y _ .fp32 (ys ⟨i.val, hlt⟩) (Or.inl rfl) rfl rfl hy_eval]
    dsimp only
    set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys ⟨i.val, hlt⟩))) :: f1.names }
    have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
      simpa [hlt] using eval_i_lt_n f2 i.val n hn31 rfl
    have hsub : Expr.eval f2 (.binary .sub (.ident `x) (.ident `y)) =
        .ok (.float .fp32 (some (xs ⟨i.val, hlt⟩ - ys ⟨i.val, hlt⟩))) := by
      rw [Expr.eval]
      · simp only [Expr.eval, f2, f1, flatFrame, List.lookup, beq_self_eq_true,
          show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
        with_unfolding_all rfl
      all_goals intro h; cases h
    have hrhs := eval_ite_true f2 _ _ (.index `Out [.atIndex (.ident `i)]) _ hcond2 hsub
    rw [step_store_1d_fp32 f2 .triv `Out m i.val i.isLt .fp32 _ _ rfl rfl rfl hrhs]
    rfl
  refine ⟨_, hrun, by simp [DistState.putCell], ?_⟩
  simp only [DistState.putCell, Function.update_self]
  intro heq
  have hval := congrArg (fun c : MemCell => c.readAs .fp32) heq
  simp [MemCell.readAs, MemCell.of, flatVectorAddSpec] at hval
  injection hval with hval
  exact hy_nz (by linarith)

#axiomsClean flat_vector_add_cta
#axiomsClean flat_vector_add_commuted_cta
#axiomsClean flat_vector_add_grid
#axiomsClean flat_vector_add_commuted_grid
#axiomsClean flat_vector_add_unmasked_corrupts_tail
#axiomsClean flat_vector_sub_disagrees_spec

#print_trust_assumptions flat_vector_add_grid
#print_trust_assumptions flat_vector_add_commuted_grid
#print_trust_assumptions flat_vector_add_unmasked_corrupts_tail
#print_trust_assumptions flat_vector_sub_disagrees_spec

end
end VeriTile.Bench.TileLang.Examples.FlatVectorAdd
