import bench.tilelang.examples.elementwise.Kernels
import bench.examples.VectorAdd.RealCorrect
import bench.examples.FusedSiLU.RealCorrect
import bench.examples.FusedSwiglu.RealCorrect
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Write
import VeriTile.TileLang.Parallel
import VeriTile.TileLang.DSL.RegionName
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Real-semantics correctness proofs for the K-L.2 TileLang element-wise examples (#229):
VectorAdd, FusedSiLU, and FusedSwiglu, reusing the existing Triton specifications under
`bench/examples/{VectorAdd,FusedSiLU,FusedSwiglu}/RealCorrect.lean` UNCHANGED.

Covers all three families:
1. **VectorAdd**:
   - Per-CTA & arbitrary `Nodup` covering-schedule whole-grid correctness for `vector_add`
     and `vector_add_commuted` (`xs i + ys i`), full frame preservation, operand-order
     agreement, and negative control (`vector_sub` disagrees whenever `ys i ≠ 0`).
   - 1-D tiled shared/fragment staging (`vector_add_tiled`, `vector_add_tiled_commuted`)
     composed from signed A5.2 `copyContract` (4 `T.copy` stages) and signed A5.7
     `ParallelObligation.parallel_eq_sequential` (arbitrary permutation & thread assignment).
   - Cross-frontend real-semantics agreement with `VeriTile.Bench.Examples.VectorAdd`
     (`add_kernel_correctness` and `add_kernel_optimized_correctness`) under `RoundingModel.triv`.
2. **FusedSiLU**:
   - Per-CTA & arbitrary `Nodup` covering-schedule whole-grid correctness for `fused_silu`
     and the composed 3-launch unfused pipeline (`silu_gate` → `silu_activation` → `silu_residual`)
     against `fun xs gs rs i => rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i)`.
   - Full frame preservation, negative control (`fused_silu_no_residual` disagrees whenever
     `rs i ≠ 0`), and cross-frontend real-semantics agreement with
     `VeriTile.Bench.Examples.FusedSiLUCorrect` (`fused_silu_correct`, `unfused_silu_correct`).
3. **FusedSwiglu**:
   - Per-CTA & arbitrary `Nodup` covering-schedule whole-grid correctness for `fused_swiglu`
     (with `T.alloc_fragment([1], T.bfloat16)` intermediate rounding) and the composed 2-launch
     unfused pipeline (`swiglu_silu_step` → `swiglu_mul_step`) WITH exact boundary-mask
     preservation (`i < n` writes `(xs i * Real.sigmoid (xs i)) * ys i`, `n ≤ i < m` preserves
     initial memory).
   - Cell-for-cell agreement between fused and 2-launch unfused for EVERY `RoundingModel R`,
     negative controls (`fused_swiglu_unmasked` corrupts nonzero tail cells; dropping `sigmoid`
     disagrees whenever `x ≠ 0 ∧ y ≠ 0`), and cross-frontend real-semantics agreement with
     `VeriTile.Bench.Examples.FusedSwigluCorrect` (`fused_swiglu_correct`, `unfused_swiglu_correct`).

Model boundaries:
- Real-number semantics with abstract store/cast rounding (`RoundingModel R`); no claim is made
  about IEEE-754 rounding error of host constants or GPU runtime execution.
- `T.float64` is outside the admitted 6-dtype TileLang subset (`VeriTile/TileLang/DSL/Accepted.lean`),
  so FusedSiLU uses `T.float32` inputs/scratch and `T.bfloat16` output; `Consts[0]` supplies exact
  `log₂(e) = 1 / Real.log 2` for sigmoid via `T.exp2`. -/
namespace VeriTile.Bench.TileLang.Examples.Elementwise
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 0: Shared mathematical specs, addresses, and evaluator helpers -/

/-- Base-2 logarithm of Euler's constant `e`: `log₂(e) = 1 / ln(2)`. -/
def log2e : ℝ := 1 / Real.log 2

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def addr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

/-- CTA shared-memory address for buffer `name` at offset `off`. -/
def sharedAddr (cta : Cta) (name : String) (off : Nat) : Addr := ⟨.shared cta, ⟨name⟩, off⟩

/-- CTA fragment-memory address for buffer `name` at offset `off`. -/
def fragAddr (cta : Cta) (name : String) (off : Nat) : Addr := ⟨.fragment cta, ⟨name⟩, off⟩

/-- Existing VectorAdd specification (identical to `bench/examples/VectorAdd/RealCorrect.lean`). -/
def vectorAddSpec {n : Nat} (xs ys : Fin n → ℝ) (i : Fin n) : ℝ := xs i + ys i

/-- Existing FusedSiLU specification (identical to `bench/examples/FusedSiLU/RealCorrect.lean`). -/
def fusedSiLUSpec {n : Nat} (xs gs rs : Fin n → ℝ) (i : Fin n) : ℝ :=
  rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i)

/-- Existing FusedSwiglu specification (identical to `bench/examples/FusedSwiglu/RealCorrect.lean`). -/
def fusedSwigluSpec {n : Nat} (xs ys : Fin n → ℝ) (i : Fin n) : ℝ :=
  (xs i * Real.sigmoid (xs i)) * ys i

private def vecView (n : Lean.Name) (len : Nat) (dt : TileDType := .fp32) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨len, 1⟩], dtype := dt }

private theorem ofSci_0_0 : (OfScientific.ofScientific 0 Bool.true 1 : ℝ) = 0 := by norm_num
private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num

private theorem exp2_neg_mul_log2e (z : ℝ) :
    Real.exp ((-z) * log2e * Real.log 2) = Real.exp (-z) := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  unfold log2e
  congr 1
  field_simp [hlog]

private theorem one_div_one_add_exp_neg (z : ℝ) :
    (1 : ℝ) / (1 + Real.exp (-z)) = Real.sigmoid z := by
  rw [Real.sigmoid, one_div]

private theorem addr_ne_of_region (r1 r2 : Lean.Name) {o1 o2 : Nat}
    (h : r1.toString ≠ r2.toString) : addr r1 o1 ≠ addr r2 o2 := by
  intro heq
  exact h (congrArg (fun a => a.region.name) heq)

private theorem addr_ne_of_offset_any {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : o1 ≠ o2) : addr r1 o1 ≠ addr r2 o2 := by
  intro heq
  exact h (congrArg Addr.offset heq)

private theorem addr_ne_frag (r : Lean.Name) (o : Nat) (cta : Cta) (fn : String) (fo : Nat) :
    addr r o ≠ fragAddr cta fn fo := by
  intro h
  have := congrArg Addr.space h
  simp [addr, fragAddr] at this

private theorem addr_ne_shared (r : Lean.Name) (o : Nat) (cta : Cta) (sn : String) (so : Nat) :
    addr r o ≠ sharedAddr cta sn so := by
  intro h
  have := congrArg Addr.space h
  simp [addr, sharedAddr] at this

private theorem storeCell_triv_global_fp32 (v : ℝ) :
    Expr.storeCell .triv (.global 0) .fp32 .fp32 (some v) = .of .fp32 (some v) := rfl

private theorem storeCell_triv_global_bf16 (src : FloatDType) (v : ℝ) :
    Expr.storeCell .triv (.global 0) .bf16 src (some v) = .of .bf16 (some v) := rfl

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

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_vec_at_i_bf16 (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (len idx : Nat) (hidx : idx < len) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer idx))
    (hreg : f.names.lookup name = some (vecView name len .bf16))
    (hcell : f.memory.cell (addr name idx) = .of .bf16 (some v)) :
    Expr.eval f (.index name [.atIndex (.ident `i)]) = .ok (.float .bf16 (some v)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hi, hreg, vecView,
    region_select_1d (addr name 0) len idx .bf16 hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr name 0 with offset := (addr name 0).offset + idx } : Addr) =
      addr name idx := by simp [addr]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_consts0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `Consts = some (vecView `Consts 1 .fp32))
    (hcell : f.memory.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    Expr.eval f (.index `Consts [.atIndex (.integer 0)]) = .ok (.float .fp32 (some log2e)) := by
  have h031 : (0 : Nat) < 2 ^ 31 := by decide
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, h031, ↓reduceIte, hreg,
    vecView, region_select_1d (addr `Consts 0) 1 0 .fp32 (by decide),
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr `Consts 0 with offset := (addr `Consts 0).offset + 0 } : Addr) =
      addr `Consts 0 := by simp [addr]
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

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_decimal_1_0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_1_0]
  with_unfolding_all rfl

open private Expr.unary Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_sigmoidExpr (f : Expr.Frame) (R : RoundingModel)
    (vname : Lean.Name) (z : ℝ)
    (hfl : f.floats = some (.real R))
    (hv : f.names.lookup vname = some (.float .fp32 (some z)))
    (hreg : f.names.lookup `Consts = some (vecView `Consts 1 .fp32))
    (hc0 : f.memory.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    Expr.eval f (sigmoidExpr vname) = .ok (.float .fp32 (some (Real.sigmoid z))) := by
  have hneg : Expr.eval f (.neg (.ident vname)) = .ok (.float .fp32 (some (-z))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hv]; simp only [Bind.bind, Except.bind]; with_unfolding_all rfl
    · intro d h; cases h
  have hc := eval_consts0 f R hfl hreg hc0
  have hmul : Expr.eval f (.binary .mul (.neg (.ident vname))
      (.index `Consts [.atIndex (.integer 0)])) = .ok (.float .fp32 (some ((-z) * log2e))) := by
    rw [Expr.eval]
    · rw [hneg, hc]; simp only [hfl, Bind.bind, Except.bind]; with_unfolding_all rfl
    all_goals intro h; cases h
  have hexp : Expr.eval f (.call `T.exp2 [.pos (.binary .mul (.neg (.ident vname))
      (.index `Consts [.atIndex (.integer 0)]))]) = .ok (.float .fp32 (some (Real.exp (-z)))) := by
    rw [Expr.eval, hmul]
    simp only [Expr.unary, Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rw [← exp2_neg_mul_log2e z]
    with_unfolding_all rfl
  have h1 := eval_decimal_1_0 f R hfl
  have hden : Expr.eval f (.binary .add (.decimal "1.0")
      (.call `T.exp2 [.pos (.binary .mul (.neg (.ident vname))
        (.index `Consts [.atIndex (.integer 0)]))])) =
      .ok (.float .fp32 (some (1 + Real.exp (-z)))) := by
    rw [Expr.eval]
    · rw [h1, hexp]; simp only [hfl, Bind.bind, Except.bind]; with_unfolding_all rfl
    all_goals intro h; cases h
  unfold sigmoidExpr
  rw [Expr.eval]
  · rw [h1, hden]
    simp only [hfl, Bind.bind, Except.bind]
    rw [← one_div_one_add_exp_neg z]
    with_unfolding_all rfl
  all_goals intro h; cases h

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store_1d (f : Expr.Frame) (R : RoundingModel)
    (outName : Lean.Name) (len idx : Nat) (hidx : idx < len)
    (outDt : FloatDType) (srcDt : FloatDType) (rhs : Value) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hi : f.names.lookup `i = some (.integer idx))
    (hout : f.names.lookup outName = some (vecView outName len outDt.toTileDType))
    (hrhs : Expr.eval f rhs = .ok (.float srcDt (some v)))
    (houtDt : outDt = .fp32 ∨ outDt = .bf16 := by simp) :
    Expr.step f (.assign (.index outName [.atIndex (.ident `i)]) rhs) =
      .ok { f with memory := (f.memory.putCell (addr outName idx)
        (Expr.storeCell R (.global 0) outDt srcDt (some v))) } := by
  have haddr : ({ addr outName 0 with offset := (addr outName 0).offset + idx } : Addr) =
      addr outName idx := by simp [addr]
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer,
    hi, hout, vecView, region_select_1d (addr outName 0) len idx outDt.toTileDType hidx, haddr,
    Expr.floats, hfl, List.isEmpty_nil, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rcases houtDt with rfl | rfl <;> rfl

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem step_var_float (f : Expr.Frame) (name : Lean.Name) (rhs : Value)
    (d : FloatDType) (v : ℝ)
    (hnotfixed : f.fixed.elem name = Bool.false)
    (hnotbound : f.names.lookup name = none)
    (hrhs : Expr.eval f rhs = .ok (.float d (some v)))
    (hd : d ≠ .real := by decide) :
    Expr.step f (.assign (.variable name) rhs) =
      .ok { f with names := (name, .float d (some v)) :: f.names } := by
  have hnf : name ∉ f.fixed := by
    simpa [List.elem_eq_mem] using hnotfixed
  simp only [Expr.step, hrhs, Expr.assign, hnf, hnotbound, ↓reduceIte, Bind.bind,
    Except.bind, Pure.pure, Except.pure]
  cases d with
  | real => exact absurd rfl hd
  | fp32 | fp16 | bf16 | f8e4 | f8e5 => rfl

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem step_var_real (f : Expr.Frame) (name : Lean.Name) (rhs : Value)
    (v : ℝ)
    (hnotfixed : f.fixed.elem name = Bool.false)
    (hnotbound : f.names.lookup name = none)
    (hrhs : Expr.eval f rhs = .ok (.float .real (some v))) :
    Expr.step f (.assign (.variable name) rhs) =
      .ok { f with names := (name, .float .fp32 (some v)) :: f.names } := by
  have hnf : name ∉ f.fixed := by
    simpa [List.elem_eq_mem] using hnotfixed
  simp only [Expr.step, hrhs, Expr.assign, hnf, hnotbound, ↓reduceIte, Bind.bind,
    Except.bind, Pure.pure, Except.pure]

/-! ## Section 1: Family 1 — VectorAdd (direct, commuted, negative, tiled A5.2+A5.7, Triton link) -/

private def vaddFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`X, vecView `X n), (`Y, vecView `Y n), (`Out, vecView `Out n)]
    fixed := [`X, `Y, `Out, `i]
    floats := some (.real R) }

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem vectorAddBound_allocations (n : Nat) : (vectorAddBound n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [vectorAddBound, vectorAddBody, Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation,
    Params.statementsNames, Params.statementNames, List.any, List.cons_append, List.flatMap,
    List.map, Alloc.isAllocation, Bool.false_or]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem vectorAddCommutedBound_allocations (n : Nat) :
    (vectorAddCommutedBound n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [vectorAddCommutedBound, vectorAddCommutedBody, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, List.any,
    List.cons_append, List.flatMap, List.map, Alloc.isAllocation, Bool.false_or]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem vectorSubBound_allocations (n : Nat) : (vectorSubBound n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [vectorSubBound, vectorSubBody, Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation,
    Params.statementsNames, Params.statementNames, List.any, List.cons_append, List.flatMap,
    List.map, Alloc.isAllocation, Bool.false_or]
  with_unfolding_all rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runVAddLikeBody (p : Program) (fname : Lean.Name) (body : List Statement)
    (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31) (s : DistState) (hr : 0 < s.numRanks) (i : Fin n)
    (hm : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `X, .required `Y],
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] body,
        .ret (.ident `Out)] })
    (halloc : p.allocations = .ok []) :
    p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← body.foldlM Expr.step (vaddFrame R n i.val s); pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [hm, hacc, hctx, halloc, hp]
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
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-- Per-CTA correctness of `vector_add` for any `n ≤ 2^31`, `i : Fin n`, and `RoundingModel R`. -/
theorem vector_add_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    (vectorAddBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (vectorAddSpec xs ys i)))) := by
  have _ := vectorAddBound_fastMath n
  have halloc : (vectorAddBound n).allocations = .ok [] := vectorAddBound_allocations n
  rw [runVAddLikeBody (vectorAddBound n) `vector_add vectorAddBody R n hn s hr i rfl
    (vectorAddBound_accepted n) rfl halloc]
  unfold vectorAddBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (vaddFrame R n i.val s) `x (.index `X [.atIndex (.ident `i)]) .fp32 (xs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `X n i.val i.isLt (xs i) rfl rfl rfl hx)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { vaddFrame R n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (vaddFrame R n i.val s).names }
  have hs2 := step_var_float f1 `y (.index `Y [.atIndex (.ident `i)]) .fp32 (ys i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Y n i.val i.isLt (ys i) rfl rfl rfl hy)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys i))) :: f1.names }
  have hrhs : Expr.eval f2 (.binary .add (.ident `x) (.ident `y)) =
      .ok (.float .fp32 (some (vectorAddSpec xs ys i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, vaddFrame, List.lookup, beq_self_eq_true,
        show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold vectorAddSpec; with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_1d f2 R `Out n i.val i.isLt .fp32 .fp32 _ (vectorAddSpec xs ys i) rfl rfl rfl hrhs]
  rfl

/-- Per-CTA correctness of `vector_add_commuted` (`y + x`), matching `vectorAddSpec xs ys i`. -/
theorem vector_add_commuted_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    (vectorAddCommutedBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (vectorAddSpec xs ys i)))) := by
  have _ := vectorAddCommutedBound_fastMath n
  have halloc : (vectorAddCommutedBound n).allocations = .ok [] := vectorAddCommutedBound_allocations n
  rw [runVAddLikeBody (vectorAddCommutedBound n) `vector_add_commuted vectorAddCommutedBody R n hn s hr i rfl
    (vectorAddCommutedBound_accepted n) rfl halloc]
  unfold vectorAddCommutedBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (vaddFrame R n i.val s) `x (.index `X [.atIndex (.ident `i)]) .fp32 (xs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `X n i.val i.isLt (xs i) rfl rfl rfl hx)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { vaddFrame R n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (vaddFrame R n i.val s).names }
  have hs2 := step_var_float f1 `y (.index `Y [.atIndex (.ident `i)]) .fp32 (ys i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Y n i.val i.isLt (ys i) rfl rfl rfl hy)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys i))) :: f1.names }
  have hrhs : Expr.eval f2 (.binary .add (.ident `y) (.ident `x)) =
      .ok (.float .fp32 (some (vectorAddSpec xs ys i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, vaddFrame, List.lookup, beq_self_eq_true,
        show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold vectorAddSpec
      rw [add_comm (xs i) (ys i)]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_1d f2 R `Out n i.val i.isLt .fp32 .fp32 _ (vectorAddSpec xs ys i) rfl rfl rfl hrhs]
  rfl

/-- Per-CTA execution of negative control `vector_sub` (`x - y`). -/
theorem vector_sub_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    (vectorSubBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (xs i - ys i)))) := by
  have _ := vectorSubBound_fastMath n
  have halloc : (vectorSubBound n).allocations = .ok [] := vectorSubBound_allocations n
  rw [runVAddLikeBody (vectorSubBound n) `vector_sub vectorSubBody R n hn s hr i rfl
    (vectorSubBound_accepted n) rfl halloc]
  unfold vectorSubBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (vaddFrame R n i.val s) `x (.index `X [.atIndex (.ident `i)]) .fp32 (xs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `X n i.val i.isLt (xs i) rfl rfl rfl hx)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { vaddFrame R n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (vaddFrame R n i.val s).names }
  have hs2 := step_var_float f1 `y (.index `Y [.atIndex (.ident `i)]) .fp32 (ys i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Y n i.val i.isLt (ys i) rfl rfl rfl hy)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys i))) :: f1.names }
  have hrhs : Expr.eval f2 (.binary .sub (.ident `x) (.ident `y)) =
      .ok (.float .fp32 (some (xs i - ys i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, vaddFrame, List.lookup, beq_self_eq_true,
        show (`x == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_1d f2 R `Out n i.val i.isLt .fp32 .fp32 _ (xs i - ys i) rfl rfl rfl hrhs]
  rfl

/-- Execute a schedule of 1-D CTAs of any `Program` sequentially on `DistState`. -/
def runSchedule (R : RoundingModel) (p : Program) {n : Nat} :
    List (Fin n) → DistState → Except String DistState
  | [], s => .ok s
  | i :: rest, s => do
      let s' ← p.evalFloatThread R ⟨0, [i.val]⟩ 0 s
      runSchedule R p rest s'

private theorem runSchedule_pointwise (R : RoundingModel) (p : Program) {n : Nat}
    (outName : Lean.Name) (val : Fin n → MemCell) (inv : DistState → Fin n → Prop)
    (hstep : ∀ s i, 0 < s.numRanks → inv s i →
      p.evalFloatThread R ⟨0, [i.val]⟩ 0 s = .ok (s.putCell (addr outName i.val) (val i)))
    (hpres : ∀ s i j, j ≠ i → inv s j → inv (s.putCell (addr outName i.val) (val i)) j)
    (sched : List (Fin n)) (hnodup : sched.Nodup)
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

/-- Whole-grid schedule-independent correctness of `vector_add` + full frame preservation. -/
theorem vector_add_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (xs ys : Fin n → ℝ) (sched : List (Fin n)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin n, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sFinal, runSchedule R (vectorAddBound n) sched s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (vectorAddSpec xs ys i))) ∧
      (∀ a : Addr, (∀ i : Fin n, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runSchedule_pointwise R (vectorAddBound n) `Out
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (vectorAddSpec xs ys i)))
      (fun st j => st.cell (addr `X j.val) = .of .fp32 (some (xs j)) ∧
                   st.cell (addr `Y j.val) = .of .fp32 (some (ys j)))
      (fun st i hri ⟨hxi, hyi⟩ => vector_add_cta R n hn st hri xs ys i hxi hyi)
      (fun st i j hji ⟨hxj, hyj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, hxj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, hyj]⟩)
      sched hnodup s hr (fun j _ => ⟨hx j, hy j⟩)
  exact ⟨sFinal, hrun, fun i => hout i (hcov i), fun a ha => hframe a (fun i _ => ha i)⟩

/-- Whole-grid schedule-independent correctness of `vector_add_commuted` + full frame preservation. -/
theorem vector_add_commuted_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (xs ys : Fin n → ℝ) (sched : List (Fin n)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin n, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sFinal, runSchedule R (vectorAddCommutedBound n) sched s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (vectorAddSpec xs ys i))) ∧
      (∀ a : Addr, (∀ i : Fin n, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runSchedule_pointwise R (vectorAddCommutedBound n) `Out
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (vectorAddSpec xs ys i)))
      (fun st j => st.cell (addr `X j.val) = .of .fp32 (some (xs j)) ∧
                   st.cell (addr `Y j.val) = .of .fp32 (some (ys j)))
      (fun st i hri ⟨hxi, hyi⟩ => vector_add_commuted_cta R n hn st hri xs ys i hxi hyi)
      (fun st i j hji ⟨hxj, hyj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, hxj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, hyj]⟩)
      sched hnodup s hr (fun j _ => ⟨hx j, hy j⟩)
  exact ⟨sFinal, hrun, fun i => hout i (hcov i), fun a ha => hframe a (fun i _ => ha i)⟩

/-- Negative control (`vector_sub`): under `RoundingModel.triv`, `vector_sub` strictly disagrees
with `vectorAddSpec xs ys i` whenever `ys i ≠ 0`. -/
theorem vector_sub_disagrees_spec (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin n)
    (hyne : ys i ≠ 0)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys i))) :
    ∃ sBad, (vectorSubBound n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out i.val) = .of .fp32 (some (xs i - ys i)) ∧
      sBad.cell (addr `Out i.val) ≠ .of .fp32 (some (vectorAddSpec xs ys i)) := by
  refine ⟨_, vector_sub_cta .triv n hn s hr xs ys i hx hy, by simp [DistState.putCell, storeCell_triv_global_fp32], ?_⟩
  simp only [DistState.putCell, Function.update_self, storeCell_triv_global_fp32, vectorAddSpec]
  intro h
  have hread := congrArg (fun c => c.readAs .fp32) h
  simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq] at hread
  have heq : xs i - ys i = xs i + ys i := Option.some.inj (Option.some.inj hread)
  apply hyne; linarith

/-! ### 1-D Tiled Shared/Fragment VectorAdd via Signed A5.2 `copyContract` + A5.7 `Parallel` -/

/-- Global 1-D slice region `[lo, lo + block)` of buffer `name` in FP32. -/
def tiledGlobalRegion (name : Lean.Name) (lo block : Nat) : Expr.Region :=
  { base := addr name lo, axes := [⟨block, 1⟩], dtype := .fp32 }

/-- CTA shared 1-D region `[0, block)` of `name` in FP32. -/
def tiledSharedRegion (cta : Cta) (name : String) (block : Nat) : Expr.Region :=
  { base := sharedAddr cta name 0, axes := [⟨block, 1⟩], dtype := .fp32 }

/-- CTA fragment 1-D region `[0, block)` of `name` in FP32. -/
def tiledFragRegion (cta : Cta) (name : String) (block : Nat) : Expr.Region :=
  { base := fragAddr cta name 0, axes := [⟨block, 1⟩], dtype := .fp32 }

/-- Cell addition for one `T.Parallel(block)` iteration `C_local[j] = A_shared[j] + B_shared[j]`
(or commuted `B_shared[j] + A_shared[j]`). -/
def tiledAddCell (R : RoundingModel) (commuted : Bool) (cta : Cta) (j : Nat)
    (mem : Addr → MemCell) : MemCell :=
  let a := readFloat .fp32 (mem (sharedAddr cta "A_shared" j))
  let b := readFloat .fp32 (mem (sharedAddr cta "B_shared" j))
  let sum := if commuted then WithBot.realAdd b a else WithBot.realAdd a b
  Expr.storeCell R (.fragment cta) .fp32 .fp32 sum

/-- One iteration `is = [j]` of `for j in T.Parallel(block): C_local[j] = ...` as an S3 segment
via `Ops.writeContract` (automatically `FootprintSound` and `KeepsLocal`). -/
def tiledAddIter (R : RoundingModel) (commuted : Bool) (cta : Cta) (a : Agent)
    (is : List Nat) : Segment :=
  let j := is.headD 0
  (Ops.writeContract a True
    {sharedAddr cta "A_shared" j, sharedAddr cta "B_shared" j}
    {fragAddr cta "C_local" j}
    (fun mem _ => tiledAddCell R commuted cta j mem)).segment

private theorem tiledAddIter_sound (R : RoundingModel) (commuted : Bool) (cta : Cta) (a : Agent)
    (ha : a.cta? = some cta) (is : List Nat) :
    (tiledAddIter R commuted cta a is).FootprintSound := by
  unfold tiledAddIter
  apply Ops.writeContract_sound
  · intro _
    refine ⟨⟨cta, ha⟩, fun p hp => ?_⟩
    rw [Set.mem_singleton_iff] at hp; subst hp
    rw [ViewName.visible_iff_accessible]
    cases a <;> simp_all [Accessible, Agent.within, Agent.cta?, fragAddr]
  · intro f f' hag p _
    unfold tiledAddCell
    rw [hag _ (Set.mem_insert _ _), hag _ (Set.mem_insert_of_mem _ rfl)]

private theorem tiledAddIter_keepsLocal (R : RoundingModel) (commuted : Bool) (cta : Cta)
    (a : Agent) (is : List Nat) :
    Parallel.KeepsLocal (tiledAddIter R commuted cta a is) := by
  intro σ σ' h
  change (Ops.writeContract a True
    {sharedAddr cta "A_shared" (is.headD 0), sharedAddr cta "B_shared" (is.headD 0)}
    {fragAddr cta "C_local" (is.headD 0)}
    (fun mem _ => tiledAddCell R commuted cta (is.headD 0) mem)).run σ = some σ' at h
  obtain ⟨_, rfl⟩ := Ops.writeContract_run h
  rfl

private theorem flatMap_singleton_list (l : List Nat) :
    l.flatMap (fun i => [[i]]) = l.map (fun j => [j]) := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [ih]

private theorem tiledParallelHook_iterations (block : Nat) (commuted : Bool) :
    (vectorAddTiledParallelHook block commuted).iterations =
      some ((List.range block).map (fun j => [j])) := by
  simp only [ParallelObligation.iterations, vectorAddTiledParallelHook, List.foldr,
    List.map_cons, List.map_nil, Option.some.injEq]
  exact flatMap_singleton_list (List.range block)

private theorem tiledParallelHook_holds (R : RoundingModel) (commuted : Bool) (cta : Cta)
    (block : Nat) (assign : List Nat → Agent)
    (hassign : ∀ is, (assign is).cta? = some cta) (σ : DistState) :
    (vectorAddTiledParallelHook block commuted).Holds
      (fun is => tiledAddIter R commuted cta (assign is) is) σ := by
  refine ⟨(List.range block).map (fun j => [j]), tiledParallelHook_iterations block commuted, ?_⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact List.nodup_range.map (fun _ _ h => List.cons.inj h |>.1)
  · intro is _; exact tiledAddIter_sound R commuted cta (assign is) (hassign is) is
  · intro is₁ his₁ is₂ his₂ hne
    obtain ⟨j₁, _, rfl⟩ := List.mem_map.1 his₁
    obtain ⟨j₂, _, rfl⟩ := List.mem_map.1 his₂
    have hjne : j₁ ≠ j₂ := fun h => hne (by subst h; rfl)
    show Disjoint {fragAddr cta "C_local" j₁}
      ({sharedAddr cta "A_shared" j₂, sharedAddr cta "B_shared" j₂} ∪ {fragAddr cta "C_local" j₂})
    rw [Set.disjoint_singleton_left]
    rintro ((h | h) | h)
    · have := congrArg Addr.space h; simp [fragAddr, sharedAddr] at this
    · have := congrArg Addr.space h; simp [fragAddr, sharedAddr] at this
    · exact hjne (by simpa [fragAddr] using congrArg Addr.offset h)
  · intro is₁ _ is₂ _ _
    exact Or.inr ⟨tiledAddIter_keepsLocal R commuted cta (assign is₁) is₁,
      tiledAddIter_keepsLocal R commuted cta (assign is₂) is₂⟩

private theorem tiledCopyAdmits_g_to_s (cta : Cta) (gName : Lean.Name) (sName : String)
    (lo block : Nat) (hcta : cta.rank = 0) :
    copyAdmits (.cta cta) (tiledGlobalRegion gName lo block) (tiledSharedRegion cta sName block) = Bool.true := by
  unfold copyAdmits
  have hsp : copySpace cta (tiledGlobalRegion gName lo block).base.space = Bool.true ∧
      copySpace cta (tiledSharedRegion cta sName block).base.space = Bool.true := by
    simp [copySpace, tiledGlobalRegion, tiledSharedRegion, addr, sharedAddr, hcta]
  have hdt : copyDTypes (tiledGlobalRegion gName lo block) (tiledSharedRegion cta sName block) = Bool.true := rfl
  have hsh : (tiledGlobalRegion gName lo block).extents == (tiledSharedRegion cta sName block).extents := by
    simp [tiledGlobalRegion, tiledSharedRegion, Expr.Region.extents]
  have hfr : isFragment (tiledGlobalRegion gName lo block).base.space = Bool.false := rfl
  have hdis : ∀ p ∈ (tiledGlobalRegion gName lo block).addrs,
      p ∉ (tiledSharedRegion cta sName block).addrs := by
    intro p hp hq
    have hsp1 : p.space = .global 0 := by
      have := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hp); simpa [tiledGlobalRegion, addr] using this
    have hsp2 : p.space = .shared cta := by
      have := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hq); simpa [tiledSharedRegion, sharedAddr] using this
    rw [hsp1] at hsp2; cases hsp2
  have hnd : ((copyIndices (tiledSharedRegion cta sName block)).map
      (fun j => (tiledSharedRegion cta sName block).addrAt (Expr.expand (tiledSharedRegion cta sName block).extents j))).Nodup := by
    unfold copyIndices Expr.squeeze Expr.Region.extents tiledSharedRegion
    by_cases hb1 : block = 1
    · subst hb1; simp [Expr.indices]
    · simp only [List.map_cons, List.map_nil, List.filter_cons, hb1, ne_eq, not_false_eq_true,
        decide_true, ↓reduceIte, List.filter_nil, Expr.indices]
      rw [flatMap_singleton_list, List.map_map]
      apply List.nodup_range.map
      intro a b hab
      have := congrArg Addr.offset hab
      simp [Expr.Region.addrAt, Expr.offsetOf, Expr.expand, hb1, sharedAddr] at this
      exact this
  simp [Agent.cta?, hsp.1, hsp.2, hdt, hsh, hfr, hnd]
  exact hdis

private theorem tiledCopyAdmits_f_to_s (cta : Cta) (fName sName : String) (block : Nat) :
    copyAdmits (.cta cta) (tiledFragRegion cta fName block) (tiledSharedRegion cta sName block) = Bool.true := by
  unfold copyAdmits
  have hsp : copySpace cta (tiledFragRegion cta fName block).base.space = Bool.true ∧
      copySpace cta (tiledSharedRegion cta sName block).base.space = Bool.true := by
    simp [copySpace, tiledFragRegion, tiledSharedRegion, fragAddr, sharedAddr]
  have hdt : copyDTypes (tiledFragRegion cta fName block) (tiledSharedRegion cta sName block) = Bool.true := rfl
  have hsh : (tiledFragRegion cta fName block).extents == (tiledSharedRegion cta sName block).extents := by
    simp [tiledFragRegion, tiledSharedRegion, Expr.Region.extents]
  have hfr : isFragment (tiledSharedRegion cta sName block).base.space = Bool.false := rfl
  have hdis : ∀ p ∈ (tiledFragRegion cta fName block).addrs,
      p ∉ (tiledSharedRegion cta sName block).addrs := by
    intro p hp hq
    have hsp1 : p.space = .fragment cta := by
      have := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hp); simpa [tiledFragRegion, fragAddr] using this
    have hsp2 : p.space = .shared cta := by
      have := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hq); simpa [tiledSharedRegion, sharedAddr] using this
    rw [hsp1] at hsp2; cases hsp2
  have hnd : ((copyIndices (tiledSharedRegion cta sName block)).map
      (fun j => (tiledSharedRegion cta sName block).addrAt (Expr.expand (tiledSharedRegion cta sName block).extents j))).Nodup := by
    unfold copyIndices Expr.squeeze Expr.Region.extents tiledSharedRegion
    by_cases hb1 : block = 1
    · subst hb1; simp [Expr.indices]
    · simp only [List.map_cons, List.map_nil, List.filter_cons, hb1, ne_eq, not_false_eq_true,
        decide_true, ↓reduceIte, List.filter_nil, Expr.indices]
      rw [flatMap_singleton_list, List.map_map]
      apply List.nodup_range.map
      intro a b hab
      have := congrArg Addr.offset hab
      simp [Expr.Region.addrAt, Expr.offsetOf, Expr.expand, hb1, sharedAddr] at this
      exact this
  simp [Agent.cta?, hsp.1, hsp.2, hdt, hsh, hfr, hnd]
  exact hdis

private theorem tiledCopyAdmits_s_to_g (cta : Cta) (sName : String) (gName : Lean.Name)
    (lo block : Nat) (hcta : cta.rank = 0) :
    copyAdmits (.cta cta) (tiledSharedRegion cta sName block) (tiledGlobalRegion gName lo block) = Bool.true := by
  unfold copyAdmits
  have hsp : copySpace cta (tiledSharedRegion cta sName block).base.space = Bool.true ∧
      copySpace cta (tiledGlobalRegion gName lo block).base.space = Bool.true := by
    simp [copySpace, tiledSharedRegion, tiledGlobalRegion, sharedAddr, addr, hcta]
  have hdt : copyDTypes (tiledSharedRegion cta sName block) (tiledGlobalRegion gName lo block) = Bool.true := rfl
  have hsh : (tiledSharedRegion cta sName block).extents == (tiledGlobalRegion gName lo block).extents := by
    simp [tiledSharedRegion, tiledGlobalRegion, Expr.Region.extents]
  have hfr : isFragment (tiledSharedRegion cta sName block).base.space = Bool.false := rfl
  have hdis : ∀ p ∈ (tiledSharedRegion cta sName block).addrs,
      p ∉ (tiledGlobalRegion gName lo block).addrs := by
    intro p hp hq
    have hsp1 : p.space = .shared cta := by
      have := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hp); simpa [tiledSharedRegion, sharedAddr] using this
    have hsp2 : p.space = .global 0 := by
      have := Expr.Region.space_of_mem_cells (Expr.mem_cells.2 hq); simpa [tiledGlobalRegion, addr] using this
    rw [hsp1] at hsp2; cases hsp2
  have hnd : ((copyIndices (tiledGlobalRegion gName lo block)).map
      (fun j => (tiledGlobalRegion gName lo block).addrAt (Expr.expand (tiledGlobalRegion gName lo block).extents j))).Nodup := by
    unfold copyIndices Expr.squeeze Expr.Region.extents tiledGlobalRegion
    by_cases hb1 : block = 1
    · subst hb1; simp [Expr.indices]
    · simp only [List.map_cons, List.map_nil, List.filter_cons, hb1, ne_eq, not_false_eq_true,
        decide_true, ↓reduceIte, List.filter_nil, Expr.indices]
      rw [flatMap_singleton_list, List.map_map]
      apply List.nodup_range.map
      intro a b hab
      have := congrArg Addr.offset hab
      simp [Expr.Region.addrAt, Expr.offsetOf, Expr.expand, hb1, addr] at this
      exact this
  simp [Agent.cta?, hsp.1, hsp.2, hdt, hsh, hfr, hnd]
  exact hdis

/-- Composed 5-stage CTA execution of `vector_add_tiled` / `vector_add_tiled_commuted`:
1. `T.copy(X[lo : lo + block], A_shared)` (A5.2 `copyContract`)
2. `T.copy(Y[lo : lo + block], B_shared)` (A5.2 `copyContract`)
3. `for j in T.Parallel(block): C_local[j] = A_shared[j] + B_shared[j]` (or commuted),
   running iterations in ANY permutation `order` on ANY thread assignment `assign` (A5.7 `Parallel`)
4. `T.copy(C_local, C_shared)` (A5.2 `copyContract`)
5. `T.copy(C_shared, Out[lo : lo + block])` (A5.2 `copyContract`). -/
def runTiledVectorAddCta (R : RoundingModel) (commuted : Bool) (cta : Cta) (lo block : Nat)
    (assign : List Nat → Agent) (order : List (List Nat)) (σ : DistState) : Option DistState :=
  let a := Agent.cta cta
  let gX := tiledGlobalRegion `X lo block
  let gY := tiledGlobalRegion `Y lo block
  let gOut := tiledGlobalRegion `Out lo block
  let sA := tiledSharedRegion cta "A_shared" block
  let sB := tiledSharedRegion cta "B_shared" block
  let rC := tiledFragRegion cta "C_local" block
  let sC := tiledSharedRegion cta "C_shared" block
  do
    let σ1 ← (copyContract R a gX sA).run σ
    let σ2 ← (copyContract R a gY sB).run σ1
    let σ3 ← Parallel.runAll (order.map fun is => tiledAddIter R commuted cta (assign is) is) σ2
    let σ4 ← (copyContract R a rC sC).run σ3
    (copyContract R a sC gOut).run σ4

private theorem runAll_tiledAdd_seq (R : RoundingModel) (commuted : Bool) (cta : Cta)
    (idxs : List Nat) (hnd : idxs.Nodup) (σ : DistState) :
    ∃ σ', Parallel.runAll ((idxs.map fun j => [j]).map (tiledAddIter R commuted cta (.cta cta))) σ = some σ' ∧
      (∀ j ∈ idxs, σ'.cell (fragAddr cta "C_local" j) = tiledAddCell R commuted cta j σ.cell) ∧
      (∀ p, (∀ j ∈ idxs, p ≠ fragAddr cta "C_local" j) → σ'.cell p = σ.cell p) := by
  induction idxs generalizing σ with
  | nil => exact ⟨σ, rfl, by simp, by simp⟩
  | cons k rest ih =>
      rcases List.nodup_cons.mp hnd with ⟨hknot, hnd_rest⟩
      let σ1 := Ops.overlay σ {fragAddr cta "C_local" k}
        (fun _ => tiledAddCell R commuted cta k σ.cell)
      have hstep : (tiledAddIter R commuted cta (.cta cta) [k]).run σ = some σ1 := by
        simp [tiledAddIter, Contract.segment, Contract.run, Ops.writeContract, σ1]
      obtain ⟨σ', hrun, hval, hframe⟩ := ih hnd_rest σ1
      refine ⟨σ', ?_, ?_, ?_⟩
      · simp only [List.map_cons, Parallel.runAll, hstep, Option.bind_some]; exact hrun
      · intro j hj
        by_cases hmem : j ∈ rest
        · rw [hval j hmem]
          have ha : σ1.cell (sharedAddr cta "A_shared" j) = σ.cell (sharedAddr cta "A_shared" j) :=
            Ops.overlay_cell_of_not_mem σ _ (fun h => by
              rw [Set.mem_singleton_iff] at h
              have := congrArg Addr.space h; simp [sharedAddr, fragAddr] at this)
          have hb : σ1.cell (sharedAddr cta "B_shared" j) = σ.cell (sharedAddr cta "B_shared" j) :=
            Ops.overlay_cell_of_not_mem σ _ (fun h => by
              rw [Set.mem_singleton_iff] at h
              have := congrArg Addr.space h; simp [sharedAddr, fragAddr] at this)
          simp [tiledAddCell, ha, hb]
        · have heq : j = k := (List.mem_cons.mp hj).resolve_right hmem
          subst heq
          rw [hframe (fragAddr cta "C_local" j) (fun m hm hEq =>
            hmem ((by simpa [fragAddr] using congrArg Addr.offset hEq : j = m) ▸ hm))]
          exact Ops.overlay_cell_of_mem σ _ rfl
      · intro p hp
        rw [hframe p (fun m hm => hp m (List.mem_cons_of_mem k hm))]
        exact Ops.overlay_cell_of_not_mem σ _ (fun h => by
          rw [Set.mem_singleton_iff] at h; exact hp k List.mem_cons_self h)

/-- **Tiled VectorAdd correctness (A5.2 `copyContract` + A5.7 `ParallelObligation`).**
For both operand orders (`commuted = false` / `true`), any CTA `cta` on rank 0, any tile offset
`lo` and block size `block`, any thread assignment `assign` inside `cta`, and any permutation
`order` of `[[0], ..., [block - 1]]`, `runTiledVectorAddCta` succeeds, writes
`Out[lo + j] = .of .fp32 (some (xs j + ys j))` under `RoundingModel.triv`, and preserves every
global cell outside `Out[lo .. lo + block)`. -/
theorem vector_add_tiled_tile_correct (commuted : Bool) (cta : Cta) (hcta : cta.rank = 0)
    (lo block : Nat) (assign : List Nat → Agent) (hassign : ∀ is, (assign is).cta? = some cta)
    (order : List (List Nat)) (hperm : order.Perm ((List.range block).map fun j => [j]))
    (xs ys : Fin block → ℝ) (σ : DistState)
    (hx : ∀ j : Fin block, σ.cell (addr `X (lo + j.val)) = .of .fp32 (some (xs j)))
    (hy : ∀ j : Fin block, σ.cell (addr `Y (lo + j.val)) = .of .fp32 (some (ys j))) :
    ∃ σFinal, runTiledVectorAddCta .triv commuted cta lo block assign order σ = some σFinal ∧
      (∀ j : Fin block, σFinal.cell (addr `Out (lo + j.val)) = .of .fp32 (some (vectorAddSpec xs ys j))) ∧
      (∀ (r : Lean.Name) (off : Nat), (∀ j : Fin block, addr r off ≠ addr `Out (lo + j.val)) →
        σFinal.cell (addr r off) = σ.cell (addr r off)) := by
  let a := Agent.cta cta
  let gX := tiledGlobalRegion `X lo block
  let gY := tiledGlobalRegion `Y lo block
  let gOut := tiledGlobalRegion `Out lo block
  let sA := tiledSharedRegion cta "A_shared" block
  let sB := tiledSharedRegion cta "B_shared" block
  let rC := tiledFragRegion cta "C_local" block
  let sC := tiledSharedRegion cta "C_shared" block
  obtain ⟨σ1, h1⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome .triv a gX sA σ).trans (tiledCopyAdmits_g_to_s cta `X "A_shared" lo block hcta))
  obtain ⟨σ2, h2⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome .triv a gY sB σ1).trans (tiledCopyAdmits_g_to_s cta `Y "B_shared" lo block hcta))
  -- A5.7: permutation & arbitrary thread assignment equals sequential CTA run
  have hpar := ParallelObligation.parallel_eq_sequential (vectorAddTiledParallelHook block commuted)
    (tiledAddIter .triv commuted cta) assign a
    (tiledParallelHook_holds .triv commuted cta block assign hassign σ2)
  obtain ⟨idx, hidx, hpar_eq⟩ := hpar
  rw [tiledParallelHook_iterations block commuted, Option.some.injEq] at hidx
  subst hidx
  have huni : ∀ is ∈ (List.range block).map (fun j => [j]),
      (tiledAddIter .triv commuted cta (assign is) is).run =
      (tiledAddIter .triv commuted cta a is).run := fun _ _ => rfl
  have hrun_eq := hpar_eq huni order hperm
  obtain ⟨σ3, h3_seq, h3_val, h3_frame⟩ :=
    runAll_tiledAdd_seq .triv commuted cta (List.range block) List.nodup_range σ2
  have h3 : Parallel.runAll (order.map fun is => tiledAddIter .triv commuted cta (assign is) is) σ2 = some σ3 :=
    hrun_eq.trans h3_seq
  obtain ⟨σ4, h4⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome .triv a rC sC σ3).trans (tiledCopyAdmits_f_to_s cta "C_local" "C_shared" block))
  obtain ⟨σ5, h5⟩ := Option.isSome_iff_exists.1
    ((copyContract_run_isSome .triv a sC gOut σ4).trans (tiledCopyAdmits_s_to_g cta "C_shared" `Out lo block hcta))
  have htotal : runTiledVectorAddCta .triv commuted cta lo block assign order σ = some σ5 := by
    simp [runTiledVectorAddCta, a, gX, gY, gOut, sA, sB, rC, sC, h1, h2, h3, h4, h5]
  refine ⟨σ5, htotal, ?_, ?_⟩
  · intro j
    have hsel_gX : gX.select ([j.val].map fun k => .point (Int.ofNat k)) =
        .ok { gX with base := gX.addrAt [j.val], axes := [] } :=
      Expr.select_points.2 ⟨by simp [Expr.inBounds, gX, tiledGlobalRegion, Expr.Region.extents, j.isLt], rfl⟩
    have hsel_sA : sA.select ([j.val].map fun k => .point (Int.ofNat k)) =
        .ok { sA with base := sA.addrAt [j.val], axes := [] } :=
      Expr.select_points.2 ⟨by simp [Expr.inBounds, sA, tiledSharedRegion, Expr.Region.extents, j.isLt], rfl⟩
    have hsel_gY : gY.select ([j.val].map fun k => .point (Int.ofNat k)) =
        .ok { gY with base := gY.addrAt [j.val], axes := [] } :=
      Expr.select_points.2 ⟨by simp [Expr.inBounds, gY, tiledGlobalRegion, Expr.Region.extents, j.isLt], rfl⟩
    have hsel_sB : sB.select ([j.val].map fun k => .point (Int.ofNat k)) =
        .ok { sB with base := sB.addrAt [j.val], axes := [] } :=
      Expr.select_points.2 ⟨by simp [Expr.inBounds, sB, tiledSharedRegion, Expr.Region.extents, j.isLt], rfl⟩
    have hsel_rC : rC.select ([j.val].map fun k => .point (Int.ofNat k)) =
        .ok { rC with base := rC.addrAt [j.val], axes := [] } :=
      Expr.select_points.2 ⟨by simp [Expr.inBounds, rC, tiledFragRegion, Expr.Region.extents, j.isLt], rfl⟩
    have hsel_sC : sC.select ([j.val].map fun k => .point (Int.ofNat k)) =
        .ok { sC with base := sC.addrAt [j.val], axes := [] } :=
      Expr.select_points.2 ⟨by simp [Expr.inBounds, sC, tiledSharedRegion, Expr.Region.extents, j.isLt], rfl⟩
    have hsel_gOut : gOut.select ([j.val].map fun k => .point (Int.ofNat k)) =
        .ok { gOut with base := gOut.addrAt [j.val], axes := [] } :=
      Expr.select_points.2 ⟨by simp [Expr.inBounds, gOut, tiledGlobalRegion, Expr.Region.extents, j.isLt], rfl⟩
    have hr1 : σ1.cell (sharedAddr cta "A_shared" j.val) = .of .fp32 (some (xs j)) := by
      have h := copyContract_read_store .triv a (src := gX) (dst := sA) rfl rfl rfl h1 hsel_gX hsel_sA
      have hbaseX : gX.addrAt [j.val] = addr `X (lo + j.val) := by
        simp [gX, tiledGlobalRegion, Expr.Region.addrAt, Expr.offsetOf, addr]
      have hbaseA : sA.addrAt [j.val] = sharedAddr cta "A_shared" j.val := by
        simp [sA, tiledSharedRegion, Expr.Region.addrAt, Expr.offsetOf, sharedAddr]
      rw [hbaseX, hbaseA, hx j] at h
      simpa [readFloat, floatCell, RoundingModel.triv] using h
    have hr1_Y : σ1.cell (addr `Y (lo + j.val)) = .of .fp32 (some (ys j)) := by
      rw [(copyContract_sound .triv a gX sA).frame h1 fun hp => by
        have hsp := Expr.Region.space_of_mem_cells (copyContract_writes_subset .triv a gX sA σ hp)
        simp [addr, sA, tiledSharedRegion, sharedAddr] at hsp]
      exact hy j
    have hr2_A : σ2.cell (sharedAddr cta "A_shared" j.val) = .of .fp32 (some (xs j)) := by
      rw [(copyContract_sound .triv a gY sB).frame h2 fun hp => by
        obtain ⟨_, _, hs, hbase⟩ := copyContract_writes_subset .triv a gY sB σ1 hp
        have hreg := (Expr.Region.select_base hs).2.1
        rw [hbase] at hreg; simp [sharedAddr, sB, tiledSharedRegion] at hreg]
      exact hr1
    have hr2_B : σ2.cell (sharedAddr cta "B_shared" j.val) = .of .fp32 (some (ys j)) := by
      have h := copyContract_read_store .triv a (src := gY) (dst := sB) rfl rfl rfl h2 hsel_gY hsel_sB
      have hbaseY : gY.addrAt [j.val] = addr `Y (lo + j.val) := by
        simp [gY, tiledGlobalRegion, Expr.Region.addrAt, Expr.offsetOf, addr]
      have hbaseB : sB.addrAt [j.val] = sharedAddr cta "B_shared" j.val := by
        simp [sB, tiledSharedRegion, Expr.Region.addrAt, Expr.offsetOf, sharedAddr]
      rw [hbaseY, hbaseB, hr1_Y] at h
      simpa [readFloat, floatCell, RoundingModel.triv] using h
    have hr3_C : σ3.cell (fragAddr cta "C_local" j.val) = .of .fp32 (some (vectorAddSpec xs ys j)) := by
      rw [h3_val j.val (List.mem_range.2 j.isLt)]
      unfold tiledAddCell vectorAddSpec
      rw [hr2_A, hr2_B]
      cases commuted <;> simp [readFloat, Expr.storeCell, WithBot.realAdd, add_comm]
    have hr4_C : σ4.cell (sharedAddr cta "C_shared" j.val) = .of .fp32 (some (vectorAddSpec xs ys j)) := by
      have h := copyContract_read_store .triv a (src := rC) (dst := sC) rfl rfl rfl h4 hsel_rC hsel_sC
      have hbaseR : rC.addrAt [j.val] = fragAddr cta "C_local" j.val := by
        simp [rC, tiledFragRegion, Expr.Region.addrAt, Expr.offsetOf, fragAddr]
      have hbaseS : sC.addrAt [j.val] = sharedAddr cta "C_shared" j.val := by
        simp [sC, tiledSharedRegion, Expr.Region.addrAt, Expr.offsetOf, sharedAddr]
      rw [hbaseR, hbaseS, hr3_C] at h
      simpa [readFloat, floatCell, RoundingModel.triv] using h
    have hr5 := copyContract_read_store .triv a (src := sC) (dst := gOut) rfl rfl rfl h5 hsel_sC hsel_gOut
    have hbaseS : sC.addrAt [j.val] = sharedAddr cta "C_shared" j.val := by
      simp [sC, tiledSharedRegion, Expr.Region.addrAt, Expr.offsetOf, sharedAddr]
    have hbaseO : gOut.addrAt [j.val] = addr `Out (lo + j.val) := by
      simp [gOut, tiledGlobalRegion, Expr.Region.addrAt, Expr.offsetOf, addr]
    rw [hbaseS, hbaseO, hr4_C] at hr5
    simpa [readFloat, floatCell, RoundingModel.triv] using hr5
  · intro r off hmiss
    have hf5 : σ5.cell (addr r off) = σ4.cell (addr r off) :=
      (copyContract_sound .triv a sC gOut).frame h5 fun hp => by
        obtain ⟨idx, d, hs, hbase⟩ := copyContract_writes_subset .triv a sC gOut σ4 hp
        obtain ⟨hb, rfl⟩ := Expr.select_points.1 hs
        cases idx with
        | nil => simp [Expr.inBounds, gOut, tiledGlobalRegion, Expr.Region.extents] at hb
        | cons k rest =>
          cases rest with
          | nil =>
            simp [Expr.inBounds, gOut, tiledGlobalRegion, Expr.Region.extents] at hb
            have hEq : addr r off = addr `Out (lo + k) := by
              simpa [Expr.Region.addrAt, Expr.offsetOf, gOut, tiledGlobalRegion, addr] using hbase.symm
            exact hmiss ⟨k, hb⟩ hEq
          | cons _ _ => simp [Expr.inBounds, gOut, tiledGlobalRegion, Expr.Region.extents] at hb
    have hf4 : σ4.cell (addr r off) = σ3.cell (addr r off) :=
      (copyContract_sound .triv a rC sC).frame h4 fun hp => by
        have hsp := Expr.Region.space_of_mem_cells (copyContract_writes_subset .triv a rC sC σ3 hp)
        simp [addr, sC, tiledSharedRegion, sharedAddr] at hsp
    have hf3 : σ3.cell (addr r off) = σ2.cell (addr r off) :=
      h3_frame (addr r off) (fun k _ => addr_ne_frag r off cta "C_local" k)
    have hf2 : σ2.cell (addr r off) = σ1.cell (addr r off) :=
      (copyContract_sound .triv a gY sB).frame h2 fun hp => by
        have hsp := Expr.Region.space_of_mem_cells (copyContract_writes_subset .triv a gY sB σ1 hp)
        simp [addr, sB, tiledSharedRegion, sharedAddr] at hsp
    have hf1 : σ1.cell (addr r off) = σ.cell (addr r off) :=
      (copyContract_sound .triv a gX sA).frame h1 fun hp => by
        have hsp := Expr.Region.space_of_mem_cells (copyContract_writes_subset .triv a gX sA σ hp)
        simp [addr, sA, tiledSharedRegion, sharedAddr] at hsp
    rw [hf5, hf4, hf3, hf2, hf1]

/-- **Cross-frontend real-semantics agreement (VectorAdd: TileLang ↔ Triton).**
Reuses `VeriTile.Bench.Examples.VectorAdd.add_kernel_correctness` and
`add_kernel_optimized_correctness` UNCHANGED: on any aligned tile `B > 0` (`B ≤ 2^31`) with
matching inputs `xs, ys : Fin B → ℝ`, Triton `add_kernel`, Triton `add_commuted_kernel`,
TileLang `vector_add`, and TileLang `vector_add_commuted` (on any covering CTA schedule under
`RoundingModel.triv`) all produce the exact same real value `xs j + ys j` at every `j : Fin B`. -/
theorem vector_add_cross_frontend_agreement (B : Nat) (hB : 0 < B) (hBle : B ≤ 2 ^ 31)
    (A : FlatAlloc) (hDisj : A.Disjoint)
    (hRegs : A.regions = [(VeriTile.Bench.Examples.VectorAdd.addIO B).in1,
                          (VeriTile.Bench.Examples.VectorAdd.addIO B).in2,
                          (VeriTile.Bench.Examples.VectorAdd.addIO B).out])
    (hZero : ∀ r, r ∉ A.regions → A.extent r = 0)
    (hExtX : B ≤ A.extent (VeriTile.Bench.Examples.VectorAdd.addIO B).in1)
    (hExtY : B ≤ A.extent (VeriTile.Bench.Examples.VectorAdd.addIO B).in2)
    (hExtO : B ≤ A.extent (VeriTile.Bench.Examples.VectorAdd.addIO B).out)
    (xs ys : Fin B → ℝ) (sTr : BlockState)
    (hPid : sTr.pid = 0) (hUndef : sTr.undef = fun _ _ => 0)
    (hTrX : ∀ j : Fin B, sTr.readMem ⟨"x"⟩ j.val = xs j)
    (hTrY : ∀ j : Fin B, sTr.readMem ⟨"y"⟩ j.val = ys j)
    (sched : List (Fin B)) (hnodup : sched.Nodup) (hcov : ∀ j : Fin B, j ∈ sched)
    (sTL : DistState) (hr : 0 < sTL.numRanks)
    (hTLX : ∀ j : Fin B, sTL.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hTLY : ∀ j : Fin B, sTL.cell (addr `Y j.val) = .of .fp32 (some (ys j))) :
    ∃ sTr1 sTr2 sTL1 sTL2,
      exec (A.flattenKernel (VeriTile.Bench.Examples.VectorAdd.addIO B).kernel.toAlgKernel) (A.flattenState sTr) = some sTr1 ∧
      exec (A.flattenKernel (VeriTile.Bench.Examples.VectorAdd.optimizedIO B).kernel.toAlgKernel) (A.flattenState sTr) = some sTr2 ∧
      runSchedule .triv (vectorAddBound B) sched sTL = .ok sTL1 ∧
      runSchedule .triv (vectorAddCommutedBound B) sched sTL = .ok sTL2 ∧
      (∀ j : Fin B,
        sTr1.readMem A.flat (A.addr ⟨"out"⟩ j.val) = xs j + ys j ∧
        sTr2.readMem A.flat (A.addr ⟨"out"⟩ j.val) = xs j + ys j ∧
        sTL1.cell (addr `Out j.val) = .of .fp32 (some (sTr1.readMem A.flat (A.addr ⟨"out"⟩ j.val))) ∧
        sTL2.cell (addr `Out j.val) = .of .fp32 (some (sTr2.readMem A.flat (A.addr ⟨"out"⟩ j.val)))) := by
  have h1 := VeriTile.Bench.Examples.VectorAdd.add_kernel_correctness B hB
    A hDisj hRegs hZero 0 (by simpa [VeriTile.Bench.Examples.VectorAdd.addIO] using hExtX)
    (by simpa [VeriTile.Bench.Examples.VectorAdd.addIO] using hExtY)
    (by simpa [VeriTile.Bench.Examples.VectorAdd.addIO] using hExtO)
    xs ys sTr hPid hUndef
    (by simpa [VeriTile.Bench.Examples.VectorAdd.addIO] using hTrX)
    (by simpa [VeriTile.Bench.Examples.VectorAdd.addIO] using hTrY)
  have h2 := VeriTile.Bench.Examples.VectorAdd.add_kernel_optimized_correctness B
    A hDisj (by simpa [VeriTile.Bench.Examples.VectorAdd.optimizedIO] using hRegs) hZero 0
    (by simpa [VeriTile.Bench.Examples.VectorAdd.optimizedIO, VeriTile.Bench.Examples.VectorAdd.addIO] using hExtX)
    (by simpa [VeriTile.Bench.Examples.VectorAdd.optimizedIO, VeriTile.Bench.Examples.VectorAdd.addIO] using hExtY)
    (by simpa [VeriTile.Bench.Examples.VectorAdd.optimizedIO, VeriTile.Bench.Examples.VectorAdd.addIO] using hExtO)
    xs ys sTr hPid hUndef
    (by simpa [VeriTile.Bench.Examples.VectorAdd.optimizedIO, VeriTile.Bench.Examples.VectorAdd.addIO] using hTrX)
    (by simpa [VeriTile.Bench.Examples.VectorAdd.optimizedIO, VeriTile.Bench.Examples.VectorAdd.addIO] using hTrY)
  obtain ⟨sTr1, he1, hv1, _⟩ := h1
  obtain ⟨sTr2, he2, hv2, _⟩ := h2
  obtain ⟨sTL1, ht1, htl1, _⟩ := vector_add_grid .triv B hBle xs ys sched hnodup hcov sTL hr hTLX hTLY
  obtain ⟨sTL2, ht2, htl2, _⟩ := vector_add_commuted_grid .triv B hBle xs ys sched hnodup hcov sTL hr hTLX hTLY
  refine ⟨sTr1, sTr2, sTL1, sTL2, he1, he2, ht1, ht2, fun j => ?_⟩
  have hj1 : sTr1.readMem A.flat (A.addr ⟨"out"⟩ j.val) = xs j + ys j := by
    simpa [VeriTile.Bench.Examples.VectorAdd.addIO] using hv1 j
  have hj2 : sTr2.readMem A.flat (A.addr ⟨"out"⟩ j.val) = xs j + ys j := by
    simpa [VeriTile.Bench.Examples.VectorAdd.optimizedIO, VeriTile.Bench.Examples.VectorAdd.addIO] using hv2 j
  refine ⟨hj1, hj2, ?_, ?_⟩
  · rw [hj1, htl1 j]; rfl
  · rw [hj2, htl2 j]; rfl

/-! ## Section 2: Family 2 — FusedSiLU (fused, 3-launch unfused, negative, Triton link) -/

private def fusedSiLUFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`X, vecView `X n), (`Gate, vecView `Gate n),
      (`Residual, vecView `Residual n), (`Consts, vecView `Consts 1), (`Out, vecView `Out n .bf16)]
    fixed := [`X, `Gate, `Residual, `Consts, `Out, `i]
    floats := some (.real R) }

private def siluGateFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`X, vecView `X n), (`Gate, vecView `Gate n), (`Z, vecView `Z n)]
    fixed := [`X, `Gate, `Z, `i]
    floats := some (.real R) }

private def siluActFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`Z, vecView `Z n), (`Consts, vecView `Consts 1), (`Silu, vecView `Silu n)]
    fixed := [`Z, `Consts, `Silu, `i]
    floats := some (.real R) }

private def siluResFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`Silu, vecView `Silu n), (`Residual, vecView `Residual n),
      (`Out, vecView `Out n .bf16)]
    fixed := [`Silu, `Residual, `Out, `i]
    floats := some (.real R) }

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem fusedSiLUBound_allocations (n : Nat) : (fusedSiLUBound n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [fusedSiLUBound, fusedSiLUBody, sigmoidExpr, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, List.any,
    List.cons_append, List.flatMap, List.map, Alloc.isAllocation, Bool.false_or]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem fusedSiLUNoResidualBound_allocations (n : Nat) :
    (fusedSiLUNoResidualBound n).allocations = .ok [] := by
  unfold Program.allocations
  simp only [fusedSiLUNoResidualBound, fusedSiLUNoResidualBody, sigmoidExpr, Alloc.parts,
    Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames,
    List.any, List.cons_append, List.flatMap, List.map, Alloc.isAllocation, Bool.false_or]
  with_unfolding_all rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runFusedSiLULike (p : Program) (fname : Lean.Name) (body : List Statement)
    (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31) (s : DistState) (hr : 0 < s.numRanks) (i : Fin n)
    (hm : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `X, .required `Gate, .required `Residual, .required `Consts],
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Gate (.list [.integer n]) (.ident `T.float32),
        .annotate `Residual (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] body,
        .ret (.ident `Out)] })
    (halloc : p.allocations = .ok []) :
    p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← body.foldlM Expr.step (fusedSiLUFrame R n i.val s); pure f.memory : Except String DistState) := by
  have hctx : p.kernelContext = .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := by
    unfold Program.kernelContext Alloc.parts; rw [hp]; rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [hm, hacc, hctx, halloc, hp]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < n) = Bool.true := decide_eq_true i.isLt
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `X (.list [.integer n]) (.ident `T.float32),
      .annotate `Gate (.list [.integer n]) (.ident `T.float32),
      .annotate `Residual (.list [.integer n]) (.ident `T.float32),
      .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.bfloat16)])] =
      .ok { annotations := [(`X, .list [.integer n], .ident `T.float32),
              (`Gate, .list [.integer n], .ident `T.float32),
              (`Residual, .list [.integer n], .ident `T.float32),
              (`Consts, .list [.integer 1], .ident `T.float32)],
            created := [(`Out, .list [.integer n], .ident `T.bfloat16)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`X, `Gate, `Residual, `Consts, `Out, `i] : List Lean.Name).Nodup := by decide
  simp only [Params.preludeOf, hpre, Expr.denseAxes, Expr.parameter, Expr.globalTensor,
    Expr.region, Expr.dims, hdev, List.length, List.drop, List.all, List.filterMap,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.zip, List.zipWith,
    List.lookup, List.map, List.prod, List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Gate == `X) = Bool.false from rfl, show (`Residual == `X) = Bool.false from rfl,
    show (`Residual == `Gate) = Bool.false from rfl, show (`Consts == `X) = Bool.false from rfl,
    show (`Consts == `Gate) = Bool.false from rfl, show (`Consts == `Residual) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-- Per-CTA correctness of `fused_silu` for any `n ≤ 2^31`, `i : Fin n`, and `RoundingModel R`. -/
theorem fused_silu_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs gs rs : Fin n → ℝ) (i : Fin n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hg : s.cell (addr `Gate i.val) = .of .fp32 (some (gs i)))
    (hres : s.cell (addr `Residual i.val) = .of .fp32 (some (rs i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    (fusedSiLUBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .bf16 .fp32 (some (fusedSiLUSpec xs gs rs i)))) := by
  have _ := fusedSiLUBound_fastMath n
  rw [runFusedSiLULike (fusedSiLUBound n) `fused_silu fusedSiLUBody R n hn s hr i rfl
    (fusedSiLUBound_accepted n) rfl (fusedSiLUBound_allocations n)]
  unfold fusedSiLUBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (fusedSiLUFrame R n i.val s) `x (.index `X [.atIndex (.ident `i)]) .fp32 (xs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `X n i.val i.isLt (xs i) rfl rfl rfl hx)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { fusedSiLUFrame R n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (fusedSiLUFrame R n i.val s).names }
  have hs2 := step_var_float f1 `gate (.index `Gate [.atIndex (.ident `i)]) .fp32 (gs i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Gate n i.val i.isLt (gs i) rfl rfl rfl hg)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`gate, .float .fp32 (some (gs i))) :: f1.names }
  have hs3 := step_var_float f2 `residual (.index `Residual [.atIndex (.ident `i)]) .fp32 (rs i)
    rfl rfl (eval_vec_at_i_fp32 f2 R `Residual n i.val i.isLt (rs i) rfl rfl rfl hres)
  rw [hs3]; dsimp only
  set f3 : Expr.Frame := { f2 with names := (`residual, .float .fp32 (some (rs i))) :: f2.names }
  have hz_eval : Expr.eval f3 (.binary .mul (.ident `x) (.ident `gate)) =
      .ok (.float .fp32 (some (xs i * gs i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f3, f2, f1, fusedSiLUFrame, List.lookup, beq_self_eq_true,
        show (`x == `residual) = Bool.false from rfl, show (`x == `gate) = Bool.false from rfl,
        show (`gate == `residual) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hs4 := step_var_float f3 `z (.binary .mul (.ident `x) (.ident `gate)) .fp32 (xs i * gs i)
    rfl rfl hz_eval
  rw [hs4]; dsimp only
  set f4 : Expr.Frame := { f3 with names := (`z, .float .fp32 (some (xs i * gs i))) :: f3.names }
  have hsig_eval := eval_sigmoidExpr f4 R `z (xs i * gs i) rfl rfl rfl hc0
  have hs5 := step_var_float f4 `sig (sigmoidExpr `z) .fp32 (Real.sigmoid (xs i * gs i))
    rfl rfl hsig_eval
  rw [hs5]; dsimp only
  set f5 : Expr.Frame := { f4 with names := (`sig, .float .fp32 (some (Real.sigmoid (xs i * gs i)))) :: f4.names }
  have hsilu_eval : Expr.eval f5 (.binary .mul (.ident `z) (.ident `sig)) =
      .ok (.float .fp32 (some ((xs i * gs i) * Real.sigmoid (xs i * gs i)))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f5, f4, f3, f2, f1, fusedSiLUFrame, List.lookup, beq_self_eq_true,
        show (`z == `sig) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hs6 := step_var_float f5 `silu (.binary .mul (.ident `z) (.ident `sig)) .fp32
    ((xs i * gs i) * Real.sigmoid (xs i * gs i)) rfl rfl hsilu_eval
  rw [hs6]; dsimp only
  set f6 : Expr.Frame := { f5 with names := (`silu, .float .fp32 (some ((xs i * gs i) * Real.sigmoid (xs i * gs i)))) :: f5.names }
  have hout_eval : Expr.eval f6 (.binary .add (.ident `residual) (.ident `silu)) =
      .ok (.float .fp32 (some (fusedSiLUSpec xs gs rs i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f6, f5, f4, f3, f2, f1, fusedSiLUFrame, List.lookup, beq_self_eq_true,
        show (`residual == `silu) = Bool.false from rfl, show (`residual == `sig) = Bool.false from rfl,
        show (`residual == `z) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      unfold fusedSiLUSpec; with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_1d f6 R `Out n i.val i.isLt .bf16 .fp32 _ (fusedSiLUSpec xs gs rs i) rfl rfl rfl hout_eval]
  rfl

/-- Per-CTA execution of negative control `fused_silu_no_residual` (drops `+ residual`). -/
theorem fused_silu_no_residual_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs gs rs : Fin n → ℝ) (i : Fin n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hg : s.cell (addr `Gate i.val) = .of .fp32 (some (gs i)))
    (hres : s.cell (addr `Residual i.val) = .of .fp32 (some (rs i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    (fusedSiLUNoResidualBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .bf16 .fp32 (some ((xs i * gs i) * Real.sigmoid (xs i * gs i))))) := by
  have _ := fusedSiLUNoResidualBound_fastMath n
  rw [runFusedSiLULike (fusedSiLUNoResidualBound n) `fused_silu_no_residual fusedSiLUNoResidualBody
    R n hn s hr i rfl (fusedSiLUNoResidualBound_accepted n) rfl (fusedSiLUNoResidualBound_allocations n)]
  unfold fusedSiLUNoResidualBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (fusedSiLUFrame R n i.val s) `x (.index `X [.atIndex (.ident `i)]) .fp32 (xs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `X n i.val i.isLt (xs i) rfl rfl rfl hx)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { fusedSiLUFrame R n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (fusedSiLUFrame R n i.val s).names }
  have hs2 := step_var_float f1 `gate (.index `Gate [.atIndex (.ident `i)]) .fp32 (gs i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Gate n i.val i.isLt (gs i) rfl rfl rfl hg)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`gate, .float .fp32 (some (gs i))) :: f1.names }
  have hs3 := step_var_float f2 `residual (.index `Residual [.atIndex (.ident `i)]) .fp32 (rs i)
    rfl rfl (eval_vec_at_i_fp32 f2 R `Residual n i.val i.isLt (rs i) rfl rfl rfl hres)
  rw [hs3]; dsimp only
  set f3 : Expr.Frame := { f2 with names := (`residual, .float .fp32 (some (rs i))) :: f2.names }
  have hz_eval : Expr.eval f3 (.binary .mul (.ident `x) (.ident `gate)) =
      .ok (.float .fp32 (some (xs i * gs i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f3, f2, f1, fusedSiLUFrame, List.lookup, beq_self_eq_true,
        show (`x == `residual) = Bool.false from rfl, show (`x == `gate) = Bool.false from rfl,
        show (`gate == `residual) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hs4 := step_var_float f3 `z (.binary .mul (.ident `x) (.ident `gate)) .fp32 (xs i * gs i)
    rfl rfl hz_eval
  rw [hs4]; dsimp only
  set f4 : Expr.Frame := { f3 with names := (`z, .float .fp32 (some (xs i * gs i))) :: f3.names }
  have hs5 := step_var_float f4 `sig (sigmoidExpr `z) .fp32 (Real.sigmoid (xs i * gs i))
    rfl rfl (eval_sigmoidExpr f4 R `z (xs i * gs i) rfl rfl rfl hc0)
  rw [hs5]; dsimp only
  set f5 : Expr.Frame := { f4 with names := (`sig, .float .fp32 (some (Real.sigmoid (xs i * gs i)))) :: f4.names }
  have hsilu_eval : Expr.eval f5 (.binary .mul (.ident `z) (.ident `sig)) =
      .ok (.float .fp32 (some ((xs i * gs i) * Real.sigmoid (xs i * gs i)))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f5, f4, f3, f2, f1, fusedSiLUFrame, List.lookup, beq_self_eq_true,
        show (`z == `sig) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hs6 := step_var_float f5 `silu (.binary .mul (.ident `z) (.ident `sig)) .fp32
    ((xs i * gs i) * Real.sigmoid (xs i * gs i)) rfl rfl hsilu_eval
  rw [hs6]; dsimp only
  set f6 : Expr.Frame := { f5 with names := (`silu, .float .fp32 (some ((xs i * gs i) * Real.sigmoid (xs i * gs i)))) :: f5.names }
  have hout_eval : Expr.eval f6 (.ident `silu) =
      .ok (.float .fp32 (some ((xs i * gs i) * Real.sigmoid (xs i * gs i)))) := by
    simp [Expr.eval, f6]; rfl
  rw [step_store_1d f6 R `Out n i.val i.isLt .bf16 .fp32 _ ((xs i * gs i) * Real.sigmoid (xs i * gs i)) rfl rfl rfl hout_eval]
  rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
/-- Per-CTA correctness of unfused stage 1 (`silu_gate`): `Z[i] = x * gate`. -/
theorem silu_gate_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs gs : Fin n → ℝ) (i : Fin n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hg : s.cell (addr `Gate i.val) = .of .fp32 (some (gs i))) :
    (siluGateBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Z i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (xs i * gs i)))) := by
  have _ := siluGateBound_fastMath n
  have hctx : (siluGateBound n).kernelContext = .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl
  have halloc : (siluGateBound n).allocations = .ok [] := by
    unfold Program.allocations
    simp only [siluGateBound, Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation,
      Params.statementsNames, Params.statementNames, List.any, List.cons_append, List.flatMap,
      List.map, Alloc.isAllocation, Bool.false_or]
    with_unfolding_all rfl
  have hrun : (siluGateBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← siluGateBody.foldlM Expr.step (siluGateFrame R n i.val s); pure f.memory) := by
    unfold Program.evalFloatThread Program.evalExprThread
    rw [siluGateBound_accepted n, hctx, halloc]
    have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
    have hbound : decide (i.val < n) = Bool.true := decide_eq_true i.isLt
    have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
    have hpre : Params.readPrelude {} [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Gate (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Z) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
        .ok { annotations := [(`X, .list [.integer n], .ident `T.float32), (`Gate, .list [.integer n], .ident `T.float32)],
              created := [(`Z, .list [.integer n], .ident `T.float32)] } := rfl
    have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
      funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
    have hnodup : ([`X, `Gate, `Z, `i] : List Lean.Name).Nodup := by decide
    simp only [siluGateBound, siluGateKernel, Params.preludeOf, hpre, Expr.denseAxes,
      Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev, List.length, List.drop,
      List.all, List.filterMap, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
      List.zip, List.zipWith, List.lookup, List.map, List.prod, List.foldr, List.nil_append,
      List.cons_append, hnodup, hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind,
      Pure.pure, Except.pure, beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
      show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl, show (`Gate == `X) = Bool.false from rfl]
    rw [forIn_singleton_except]
    simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  rw [hrun]
  unfold siluGateBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (siluGateFrame R n i.val s) `x (.index `X [.atIndex (.ident `i)]) .fp32 (xs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `X n i.val i.isLt (xs i) rfl rfl rfl hx)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { siluGateFrame R n i.val s with names := (`x, .float .fp32 (some (xs i))) :: (siluGateFrame R n i.val s).names }
  have hs2 := step_var_float f1 `gate (.index `Gate [.atIndex (.ident `i)]) .fp32 (gs i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Gate n i.val i.isLt (gs i) rfl rfl rfl hg)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`gate, .float .fp32 (some (gs i))) :: f1.names }
  have hrhs : Expr.eval f2 (.binary .mul (.ident `x) (.ident `gate)) = .ok (.float .fp32 (some (xs i * gs i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, siluGateFrame, List.lookup, beq_self_eq_true,
        show (`x == `gate) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_1d f2 R `Z n i.val i.isLt .fp32 .fp32 _ (xs i * gs i) rfl rfl rfl hrhs]
  rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
/-- Per-CTA correctness of unfused stage 2 (`silu_activation`): `Silu[i] = z * sigmoid(z)`. -/
theorem silu_activation_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (zs : Fin n → ℝ) (i : Fin n)
    (hz : s.cell (addr `Z i.val) = .of .fp32 (some (zs i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    (siluActivationBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Silu i.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (zs i * Real.sigmoid (zs i))))) := by
  have _ := siluActivationBound_fastMath n
  have hctx : (siluActivationBound n).kernelContext = .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl
  have halloc : (siluActivationBound n).allocations = .ok [] := by
    unfold Program.allocations
    simp only [siluActivationBound, Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation,
      Params.statementsNames, Params.statementNames, List.any, List.cons_append, List.flatMap,
      List.map, Alloc.isAllocation, Bool.false_or]
    with_unfolding_all rfl
  have hrun : (siluActivationBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← siluActivationBody.foldlM Expr.step (siluActFrame R n i.val s); pure f.memory) := by
    unfold Program.evalFloatThread Program.evalExprThread
    rw [siluActivationBound_accepted n, hctx, halloc]
    have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
    have hbound : decide (i.val < n) = Bool.true := decide_eq_true i.isLt
    have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
    have hpre : Params.readPrelude {} [
        .annotate `Z (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Silu) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
        .ok { annotations := [(`Z, .list [.integer n], .ident `T.float32), (`Consts, .list [.integer 1], .ident `T.float32)],
              created := [(`Silu, .list [.integer n], .ident `T.float32)] } := rfl
    have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
      funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
    have hnodup : ([`Z, `Consts, `Silu, `i] : List Lean.Name).Nodup := by decide
    simp only [siluActivationBound, siluActivationKernel, Params.preludeOf, hpre, Expr.denseAxes,
      Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev, List.length, List.drop,
      List.all, List.filterMap, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
      List.zip, List.zipWith, List.lookup, List.map, List.prod, List.foldr, List.nil_append,
      List.cons_append, hnodup, hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind,
      Pure.pure, Except.pure, beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
      show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl, show (`Consts == `Z) = Bool.false from rfl]
    rw [forIn_singleton_except]
    simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  rw [hrun]
  unfold siluActivationBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (siluActFrame R n i.val s) `z (.index `Z [.atIndex (.ident `i)]) .fp32 (zs i)
    rfl rfl (eval_vec_at_i_fp32 _ R `Z n i.val i.isLt (zs i) rfl rfl rfl hz)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { siluActFrame R n i.val s with names := (`z, .float .fp32 (some (zs i))) :: (siluActFrame R n i.val s).names }
  have hs2 := step_var_float f1 `sig (sigmoidExpr `z) .fp32 (Real.sigmoid (zs i))
    rfl rfl (eval_sigmoidExpr f1 R `z (zs i) rfl rfl rfl hc0)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`sig, .float .fp32 (some (Real.sigmoid (zs i)))) :: f1.names }
  have hrhs : Expr.eval f2 (.binary .mul (.ident `z) (.ident `sig)) =
      .ok (.float .fp32 (some (zs i * Real.sigmoid (zs i)))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, siluActFrame, List.lookup, beq_self_eq_true,
        show (`z == `sig) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_1d f2 R `Silu n i.val i.isLt .fp32 .fp32 _ (zs i * Real.sigmoid (zs i)) rfl rfl rfl hrhs]
  rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
/-- Per-CTA correctness of unfused stage 3 (`silu_residual`): `Out[i] = residual + silu`. -/
theorem silu_residual_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (silus rs : Fin n → ℝ) (i : Fin n)
    (hsilu : s.cell (addr `Silu i.val) = .of .fp32 (some (silus i)))
    (hres : s.cell (addr `Residual i.val) = .of .fp32 (some (rs i))) :
    (siluResidualBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .bf16 .fp32 (some (rs i + silus i)))) := by
  have _ := siluResidualBound_fastMath n
  have hctx : (siluResidualBound n).kernelContext = .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl
  have halloc : (siluResidualBound n).allocations = .ok [] := by
    unfold Program.allocations
    simp only [siluResidualBound, Alloc.parts, Params.preludeOf, Alloc.mentionsAllocation,
      Params.statementsNames, Params.statementNames, List.any, List.cons_append, List.flatMap,
      List.map, Alloc.isAllocation, Bool.false_or]
    with_unfolding_all rfl
  have hrun : (siluResidualBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← siluResidualBody.foldlM Expr.step (siluResFrame R n i.val s); pure f.memory) := by
    unfold Program.evalFloatThread Program.evalExprThread
    rw [siluResidualBound_accepted n, hctx, halloc]
    have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
    have hbound : decide (i.val < n) = Bool.true := decide_eq_true i.isLt
    have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
    have hpre : Params.readPrelude {} [
        .annotate `Silu (.list [.integer n]) (.ident `T.float32),
        .annotate `Residual (.list [.integer n]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.bfloat16)])] =
        .ok { annotations := [(`Silu, .list [.integer n], .ident `T.float32), (`Residual, .list [.integer n], .ident `T.float32)],
              created := [(`Out, .list [.integer n], .ident `T.bfloat16)] } := rfl
    have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
      funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
    have hnodup : ([`Silu, `Residual, `Out, `i] : List Lean.Name).Nodup := by decide
    simp only [siluResidualBound, siluResidualKernel, Params.preludeOf, hpre, Expr.denseAxes,
      Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev, List.length, List.drop,
      List.all, List.filterMap, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
      List.zip, List.zipWith, List.lookup, List.map, List.prod, List.foldr, List.nil_append,
      List.cons_append, hnodup, hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind,
      Pure.pure, Except.pure, beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
      show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl, show (`Residual == `Silu) = Bool.false from rfl]
    rw [forIn_singleton_except]
    simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  rw [hrun]
  unfold siluResidualBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hs1 := step_var_float (siluResFrame R n i.val s) `silu (.index `Silu [.atIndex (.ident `i)]) .fp32 (silus i)
    rfl rfl (eval_vec_at_i_fp32 _ R `Silu n i.val i.isLt (silus i) rfl rfl rfl hsilu)
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { siluResFrame R n i.val s with names := (`silu, .float .fp32 (some (silus i))) :: (siluResFrame R n i.val s).names }
  have hs2 := step_var_float f1 `residual (.index `Residual [.atIndex (.ident `i)]) .fp32 (rs i)
    rfl rfl (eval_vec_at_i_fp32 f1 R `Residual n i.val i.isLt (rs i) rfl rfl rfl hres)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`residual, .float .fp32 (some (rs i))) :: f1.names }
  have hrhs : Expr.eval f2 (.binary .add (.ident `residual) (.ident `silu)) =
      .ok (.float .fp32 (some (rs i + silus i))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, siluResFrame, List.lookup, beq_self_eq_true,
        show (`silu == `residual) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_1d f2 R `Out n i.val i.isLt .bf16 .fp32 _ (rs i + silus i) rfl rfl rfl hrhs]
  rfl

/-- Whole-grid schedule-independent correctness of `fused_silu` + full frame preservation. -/
theorem fused_silu_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (xs gs rs : Fin n → ℝ) (sched : List (Fin n)) (hnodup : sched.Nodup) (hcov : ∀ i : Fin n, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hg : ∀ i : Fin n, s.cell (addr `Gate i.val) = .of .fp32 (some (gs i)))
    (hres : ∀ i : Fin n, s.cell (addr `Residual i.val) = .of .fp32 (some (rs i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ sFinal, runSchedule R (fusedSiLUBound n) sched s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (fusedSiLUSpec xs gs rs i))) ∧
      (∀ a : Addr, (∀ i : Fin n, a ≠ addr `Out i.val) → sFinal.cell a = s.cell a) := by
  have hco : ∀ k : Nat, addr `Consts 0 ≠ addr `Out k := fun _ =>
    addr_ne_of_region `Consts `Out DSL.atomicName_toString_ne
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runSchedule_pointwise R (fusedSiLUBound n) `Out
      (fun i => Expr.storeCell R (.global 0) .bf16 .fp32 (some (fusedSiLUSpec xs gs rs i)))
      (fun st j => st.cell (addr `X j.val) = .of .fp32 (some (xs j)) ∧
                   st.cell (addr `Gate j.val) = .of .fp32 (some (gs j)) ∧
                   st.cell (addr `Residual j.val) = .of .fp32 (some (rs j)) ∧
                   st.cell (addr `Consts 0) = .of .fp32 (some log2e))
      (fun st i hri ⟨hxi, hgi, hri', hc⟩ => fused_silu_cta R n hn st hri xs gs rs i hxi hgi hri' hc)
      (fun st i j hji ⟨hxj, hgj, hrj, hc⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, hxj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, hgj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, hrj],
         by simp [DistState.putCell, hco i.val, hc]⟩)
      sched hnodup s hr (fun j _ => ⟨hx j, hg j, hres j, hc0⟩)
  exact ⟨sFinal, hrun, fun i => hout i (hcov i), fun a ha => hframe a (fun i _ => ha i)⟩

/-- Composed 3-launch unfused FusedSiLU execution (`silu_gate` → `silu_activation` → `silu_residual`). -/
def runUnfusedSiLUPipeline (R : RoundingModel) (n : Nat)
    (sched1 sched2 sched3 : List (Fin n)) (s : DistState) : Except String DistState := do
  let s1 ← runSchedule R (siluGateBound n) sched1 s
  let s2 ← runSchedule R (siluActivationBound n) sched2 s1
  runSchedule R (siluResidualBound n) sched3 s2

/-- Whole-grid schedule-independent correctness of the composed 3-launch unfused FusedSiLU pipeline
for EVERY `RoundingModel R` (exact intermediate rounding tracked, collapsing to `fusedSiLUSpec`
under `RoundingModel.triv`), plus full frame preservation outside `Z`, `Silu`, `Out`. -/
theorem unfused_silu_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (xs gs rs : Fin n → ℝ)
    (sched1 sched2 sched3 : List (Fin n))
    (hnd1 : sched1.Nodup) (hcov1 : ∀ i : Fin n, i ∈ sched1)
    (hnd2 : sched2.Nodup) (hcov2 : ∀ i : Fin n, i ∈ sched2)
    (hnd3 : sched3.Nodup) (hcov3 : ∀ i : Fin n, i ∈ sched3)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hg : ∀ i : Fin n, s.cell (addr `Gate i.val) = .of .fp32 (some (gs i)))
    (hres : ∀ i : Fin n, s.cell (addr `Residual i.val) = .of .fp32 (some (rs i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    let zs : Fin n → ℝ := fun i => R.round .fp32 (xs i * gs i)
    let silus : Fin n → ℝ := fun i => R.round .fp32 (zs i * Real.sigmoid (zs i))
    ∃ sFinal, runUnfusedSiLUPipeline R n sched1 sched2 sched3 s = .ok sFinal ∧
      (∀ i : Fin n, sFinal.cell (addr `Out i.val) =
        Expr.storeCell R (.global 0) .bf16 .fp32 (some (rs i + silus i))) ∧
      (∀ a : Addr,
        (∀ i : Fin n, a ≠ addr `Z i.val) →
        (∀ i : Fin n, a ≠ addr `Silu i.val) →
        (∀ i : Fin n, a ≠ addr `Out i.val) →
        sFinal.cell a = s.cell a) := by
  intro zs silus
  -- Stage 1: silu_gate
  obtain ⟨s1, hr1, hranks1, hz1, hf1⟩ :=
    runSchedule_pointwise R (siluGateBound n) `Z
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (xs i * gs i)))
      (fun st j => st.cell (addr `X j.val) = .of .fp32 (some (xs j)) ∧
                   st.cell (addr `Gate j.val) = .of .fp32 (some (gs j)))
      (fun st i hri ⟨hxi, hgi⟩ => silu_gate_cta R n hn st hri xs gs i hxi hgi)
      (fun st i j hji ⟨hxj, hgj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, hxj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, hgj]⟩)
      sched1 hnd1 s hr (fun j _ => ⟨hx j, hg j⟩)
  have hz1' : ∀ i : Fin n, s1.cell (addr `Z i.val) = .of .fp32 (some (zs i)) := fun i => by
    have := hz1 i (hcov1 i); simpa [zs, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
      FloatDType.ofReal, FloatDType.ofWithBot] using this
  have hc1 : s1.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
    rw [hf1 (addr `Consts 0) (fun i _ => addr_ne_of_region `Consts `Z DSL.atomicName_toString_ne)]; exact hc0
  have hres1 : ∀ i : Fin n, s1.cell (addr `Residual i.val) = .of .fp32 (some (rs i)) := fun i => by
    rw [hf1 (addr `Residual i.val) (fun j _ => addr_ne_of_region `Residual `Z DSL.atomicName_toString_ne)]; exact hres i
  -- Stage 2: silu_activation
  have hcsilu : ∀ k : Nat, addr `Consts 0 ≠ addr `Silu k := fun _ =>
    addr_ne_of_region `Consts `Silu DSL.atomicName_toString_ne
  obtain ⟨s2, hr2, hranks2, hsilu2, hf2⟩ :=
    runSchedule_pointwise R (siluActivationBound n) `Silu
      (fun i => Expr.storeCell R (.global 0) .fp32 .fp32 (some (zs i * Real.sigmoid (zs i))))
      (fun st j => st.cell (addr `Z j.val) = .of .fp32 (some (zs j)) ∧
                   st.cell (addr `Consts 0) = .of .fp32 (some log2e))
      (fun st i hri ⟨hzi, hc⟩ => silu_activation_cta R n hn st hri zs i hzi hc)
      (fun st i j hji ⟨hzj, hc⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, hzj],
         by simp [DistState.putCell, hcsilu i.val, hc]⟩)
      sched2 hnd2 s1 (hranks1 ▸ hr) (fun j _ => ⟨hz1' j, hc1⟩)
  have hsilu2' : ∀ i : Fin n, s2.cell (addr `Silu i.val) = .of .fp32 (some (silus i)) := fun i => by
    have := hsilu2 i (hcov2 i); simpa [silus, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
      FloatDType.ofReal, FloatDType.ofWithBot] using this
  have hres2 : ∀ i : Fin n, s2.cell (addr `Residual i.val) = .of .fp32 (some (rs i)) := fun i => by
    rw [hf2 (addr `Residual i.val) (fun j _ => addr_ne_of_region `Residual `Silu DSL.atomicName_toString_ne)]; exact hres1 i
  -- Stage 3: silu_residual
  obtain ⟨s3, hr3, _, hout3, hf3⟩ :=
    runSchedule_pointwise R (siluResidualBound n) `Out
      (fun i => Expr.storeCell R (.global 0) .bf16 .fp32 (some (rs i + silus i)))
      (fun st j => st.cell (addr `Silu j.val) = .of .fp32 (some (silus j)) ∧
                   st.cell (addr `Residual j.val) = .of .fp32 (some (rs j)))
      (fun st i hri ⟨hsilui, hresi⟩ => silu_residual_cta R n hn st hri silus rs i hsilui hresi)
      (fun st i j hji ⟨hsiluj, hresj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨by simp [DistState.putCell, addr_ne_of_offset_any hne, hsiluj],
         by simp [DistState.putCell, addr_ne_of_offset_any hne, hresj]⟩)
      sched3 hnd3 s2 (hranks2 ▸ hranks1 ▸ hr) (fun j _ => ⟨hsilu2' j, hres2 j⟩)
  refine ⟨s3, ?_, fun i => hout3 i (hcov3 i), ?_⟩
  · simp only [runUnfusedSiLUPipeline, hr1, hr2, Bind.bind, Except.bind]; exact hr3
  · intro a hZ hSilu hOut
    rw [hf3 a (fun i _ => hOut i), hf2 a (fun i _ => hSilu i), hf1 a (fun i _ => hZ i)]

/-- Negative control (`fused_silu_no_residual`): dropping `+ residual` strictly disagrees with
`fusedSiLUSpec xs gs rs i` whenever `rs i ≠ 0` under `RoundingModel.triv`. -/
theorem fused_silu_no_residual_disagrees_spec (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs gs rs : Fin n → ℝ) (i : Fin n)
    (hrne : rs i ≠ 0)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hg : s.cell (addr `Gate i.val) = .of .fp32 (some (gs i)))
    (hres : s.cell (addr `Residual i.val) = .of .fp32 (some (rs i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ sBad, (fusedSiLUNoResidualBound n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out i.val) = .of .bf16 (some ((xs i * gs i) * Real.sigmoid (xs i * gs i))) ∧
      sBad.cell (addr `Out i.val) ≠ .of .bf16 (some (fusedSiLUSpec xs gs rs i)) := by
  refine ⟨_, fused_silu_no_residual_cta .triv n hn s hr xs gs rs i hx hg hres hc0,
    by simp [DistState.putCell, storeCell_triv_global_bf16], ?_⟩
  simp only [DistState.putCell, Function.update_self, storeCell_triv_global_bf16, fusedSiLUSpec]
  intro h
  have hread := congrArg (fun c => c.readAs .bf16) h
  simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq] at hread
  have heq : (xs i * gs i) * Real.sigmoid (xs i * gs i) =
      rs i + (xs i * gs i) * Real.sigmoid (xs i * gs i) := Option.some.inj (Option.some.inj hread)
  apply hrne; linarith

/-- **Cross-frontend real-semantics agreement (FusedSiLU: TileLang ↔ Triton).**
Reuses `VeriTile.Bench.Examples.FusedSiLUCorrect.fused_silu_correct` and `unfused_silu_correct`
UNCHANGED: on any tile `B ≤ 2^31`, Triton fused, Triton 3-stage unfused, TileLang `fused_silu`,
and TileLang 3-launch `silu_gate → silu_activation → silu_residual` (under `RoundingModel.triv`)
all compute the exact same real value `rs j + (xs j * gs j) * Real.sigmoid (xs j * gs j)`. -/
theorem fused_silu_cross_frontend_agreement (B : Nat) (hBle : B ≤ 2 ^ 31)
    (AF AU : FlatAlloc)
    (hDisjF : AF.Disjoint)
    (hRegsF : AF.regions = [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B |>.in1,
                            VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B |>.in2,
                            VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B |>.in3,
                            VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B |>.out] ++
                            (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B).scratch.map (·.buf))
    (hZeroF : ∀ r, r ∉ AF.regions → AF.extent r = 0)
    (hExtFX : B ≤ AF.extent ⟨"x"⟩) (hExtFG : B ≤ AF.extent ⟨"gate"⟩)
    (hExtFR : B ≤ AF.extent ⟨"residual"⟩) (hExtFO : B ≤ AF.extent ⟨"out"⟩)
    (hDisjU : AU.Disjoint)
    (hRegsU : AU.regions = [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO B |>.in1,
                            VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO B |>.in2,
                            VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO B |>.in3,
                            VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO B |>.out] ++
                            (VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO B).scratch.map (·.buf))
    (hZeroU : ∀ r, r ∉ AU.regions → AU.extent r = 0)
    (hExtUX : B ≤ AU.extent ⟨"x"⟩) (hExtUG : B ≤ AU.extent ⟨"gate"⟩)
    (hExtUR : B ≤ AU.extent ⟨"residual"⟩) (hExtUO : B ≤ AU.extent ⟨"out"⟩)
    (hExtUZ : B ≤ AU.extent ⟨"z"⟩) (hExtUS : B ≤ AU.extent ⟨"silu"⟩)
    (xs gs rs : Fin B → ℝ) (sTr : BlockState)
    (hPid : sTr.pid = 0) (hUndef : sTr.undef = fun _ _ => 0)
    (hTrX : ∀ j : Fin B, sTr.readMem ⟨"x"⟩ j.val = xs j)
    (hTrG : ∀ j : Fin B, sTr.readMem ⟨"gate"⟩ j.val = gs j)
    (hTrR : ∀ j : Fin B, sTr.readMem ⟨"residual"⟩ j.val = rs j)
    (sched sched1 sched2 sched3 : List (Fin B))
    (hnd : sched.Nodup) (hcov : ∀ j : Fin B, j ∈ sched)
    (hnd1 : sched1.Nodup) (hcov1 : ∀ j : Fin B, j ∈ sched1)
    (hnd2 : sched2.Nodup) (hcov2 : ∀ j : Fin B, j ∈ sched2)
    (hnd3 : sched3.Nodup) (hcov3 : ∀ j : Fin B, j ∈ sched3)
    (sTL : DistState) (hr : 0 < sTL.numRanks)
    (hTLX : ∀ j : Fin B, sTL.cell (addr `X j.val) = .of .fp32 (some (xs j)))
    (hTLG : ∀ j : Fin B, sTL.cell (addr `Gate j.val) = .of .fp32 (some (gs j)))
    (hTLR : ∀ j : Fin B, sTL.cell (addr `Residual j.val) = .of .fp32 (some (rs j)))
    (hTLC : sTL.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ sTrF sTrU sTLF sTLU,
      exec (AF.flattenKernel (VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO B).kernel.toAlgKernel) (AF.flattenState sTr) = some sTrF ∧
      exec (AU.flattenKernel (VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO B).kernel.toAlgKernel) (AU.flattenState sTr) = some sTrU ∧
      runSchedule .triv (fusedSiLUBound B) sched sTL = .ok sTLF ∧
      runUnfusedSiLUPipeline .triv B sched1 sched2 sched3 sTL = .ok sTLU ∧
      (∀ j : Fin B,
        sTrF.readMem AF.flat (AF.addr ⟨"out"⟩ j.val) = fusedSiLUSpec xs gs rs j ∧
        sTrU.readMem AU.flat (AU.addr ⟨"out"⟩ j.val) = fusedSiLUSpec xs gs rs j ∧
        sTLF.cell (addr `Out j.val) = .of .bf16 (some (sTrF.readMem AF.flat (AF.addr ⟨"out"⟩ j.val))) ∧
        sTLU.cell (addr `Out j.val) = .of .bf16 (some (sTrU.readMem AU.flat (AU.addr ⟨"out"⟩ j.val)))) := by
  obtain ⟨sTrF, heF, hvF, _⟩ := VeriTile.Bench.Examples.FusedSiLUCorrect.fused_silu_correct B
    AF hDisjF hRegsF hZeroF 0
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO] using hExtFX)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO] using hExtFG)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO] using hExtFR)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO] using hExtFO)
    (by simp [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO])
    xs gs rs sTr hPid hUndef
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO] using hTrX)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO] using hTrG)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO] using hTrR)
  obtain ⟨sTrU, heU, hvU, _⟩ := VeriTile.Bench.Examples.FusedSiLUCorrect.unfused_silu_correct B
    AU hDisjU hRegsU hZeroU 0
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO] using hExtUX)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO] using hExtUG)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO] using hExtUR)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO] using hExtUO)
    (by
      intro p hp
      simp [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO] at hp
      rcases hp with rfl | rfl <;> simpa using ‹_›)
    xs gs rs sTr hPid hUndef
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO] using hTrX)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO] using hTrG)
    (by simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO] using hTrR)
  obtain ⟨sTLF, htF, htlF, _⟩ := fused_silu_grid .triv B hBle xs gs rs sched hnd hcov sTL hr hTLX hTLG hTLR hTLC
  obtain ⟨sTLU, htU, htlU, _⟩ := unfused_silu_grid .triv B hBle xs gs rs sched1 sched2 sched3 hnd1 hcov1 hnd2 hcov2 hnd3 hcov3 sTL hr hTLX hTLG hTLR hTLC
  refine ⟨sTrF, sTrU, sTLF, sTLU, heF, heU, htF, htU, fun j => ?_⟩
  have hjF : sTrF.readMem AF.flat (AF.addr ⟨"out"⟩ j.val) = fusedSiLUSpec xs gs rs j := by
    simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.fusedIO, fusedSiLUSpec] using hvF j
  have hjU : sTrU.readMem AU.flat (AU.addr ⟨"out"⟩ j.val) = fusedSiLUSpec xs gs rs j := by
    simpa [VeriTile.Bench.Examples.FusedSiLUCorrect.unfusedIO, fusedSiLUSpec] using hvU j
  refine ⟨hjF, hjU, ?_, ?_⟩
  · rw [hjF, htlF j]; rfl
  · rw [hjU, htlU j]; rfl

/-! ## Section 3: Family 3 — FusedSwiglu (fused masked, 2-launch unfused masked, negatives, Triton link) -/

/-- Exact BF16-staged SwiGLU scalar formula for any `RoundingModel R`:
`sil = round_bf16(x * sigmoid(x))`, `z = round_fp32(sil)`, `out = store_bf16(z * y)`.
Both `fused_swiglu` (via `T.alloc_fragment([1], T.bfloat16)`) and the 2-launch unfused pipeline
(`swiglu_silu_step` → `swiglu_mul_step` via `S: T.Tensor([M], T.bfloat16)`) produce this exact cell. -/
def swigluRoundedCell (R : RoundingModel) (x y : ℝ) : MemCell :=
  Expr.storeCell R (.global 0) .bf16 .fp32
    (some (R.round .fp32 (R.round .bf16 (x * Real.sigmoid x)) * y))

private theorem swigluRoundedCell_triv (x y : ℝ) :
    swigluRoundedCell .triv x y = .of .bf16 (some ((x * Real.sigmoid x) * y)) := rfl

private def swigluFusedAlloc : Allocation :=
  ⟨`sil_bf16, .fragment (.list [.integer 1]) (.ident `T.bfloat16)⟩

private def swigluFusedFrame0 (R : RoundingModel) (m n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`X, vecView `X n), (`Y, vecView `Y n),
      (`Consts, vecView `Consts 1), (`Out, vecView `Out m .bf16)]
    fixed := [`X, `Y, `Consts, `Out, `i]
    floats := some (.real R) }

private def swigluFragView (cta : Cta) : Expr.Scalar :=
  .region { base := ⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩, axes := [⟨1, 1⟩], dtype := .bf16 }

private def swigluFusedFrame1 (R : RoundingModel) (m n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := (`sil_bf16, swigluFragView ⟨0, [i]⟩) :: (swigluFusedFrame0 R m n i s).names
    fixed := `sil_bf16 :: (swigluFusedFrame0 R m n i s).fixed
    floats := some (.real R) }

private def swigluSiluFrame (R : RoundingModel) (m n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`X, vecView `X n), (`Consts, vecView `Consts 1),
      (`S, vecView `S m .bf16)]
    fixed := [`X, `Consts, `S, `i]
    floats := some (.real R) }

private def swigluMulFrame (R : RoundingModel) (m n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`S, vecView `S m .bf16), (`Y, vecView `Y n),
      (`Out, vecView `Out m .bf16)]
    fixed := [`S, `Y, `Out, `i]
    floats := some (.real R) }

open private Expr.binary Expr.intOf from VeriTile.TileLang.DSL.Expr in
private theorem eval_cond_i_lt_n (f : Expr.Frame) (i n : Nat) (hn31 : n < 2 ^ 31)
    (hi : f.names.lookup `i = some (.integer i)) :
    Expr.eval f (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean (decide (i < n))) := by
  rw [Expr.eval]
  · simp only [Expr.eval, hi, hn31, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
      Expr.binary, Expr.intOf]
    by_cases h : i < n
    · have hint : ((i : Int) < (n : Int)) := Int.ofNat_lt.mpr h
      simp [h, hint]
    · have hint : ¬ ((i : Int) < (n : Int)) := fun hc => h (Int.ofNat_lt.mp hc)
      simp [h, hint]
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

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store_sil_bf16 (f : Expr.Frame) (R : RoundingModel) (cta : Cta)
    (rhs : Value) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `sil_bf16 = some (swigluFragView cta))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index `sil_bf16 [.atIndex (.integer 0)]) rhs) =
      .ok { f with memory := (f.memory.putCell ⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩
        (.of .bf16 (some (R.round .bf16 v)))) } := by
  have h031 : (0 : Nat) < 2 ^ 31 := by decide
  have haddr : ({ (⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ : Addr) with
      offset := (⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ : Addr).offset + 0 } : Addr) =
      ⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ := by simp
  simp only [Expr.step, hrhs, Expr.assign, Expr.lookupView, Expr.subscripts, Expr.eval,
    Expr.integer, h031, ↓reduceIte, hreg, swigluFragView,
    region_select_1d ⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ 1 0 .bf16 (by decide),
    haddr, Expr.floats, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_sil_bf16 (f : Expr.Frame) (R : RoundingModel) (cta : Cta) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `sil_bf16 = some (swigluFragView cta))
    (hcell : f.memory.cell ⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ = .of .bf16 (some v)) :
    Expr.eval f (.index `sil_bf16 [.atIndex (.integer 0)]) = .ok (.float .bf16 (some v)) := by
  have h031 : (0 : Nat) < 2 ^ 31 := by decide
  have haddr : ({ (⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ : Addr) with
      offset := (⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ : Addr).offset + 0 } : Addr) =
      ⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ := by simp
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, h031, ↓reduceIte, hreg,
    swigluFragView, region_select_1d ⟨.fragment cta, ⟨(`sil_bf16).toString⟩, 0⟩ 1 0 .bf16 (by decide),
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  unfold Expr.read
  simp only [Expr.floats, haddr, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation
    from VeriTile.TileLang.DSL.Alloc in
private theorem fusedSwigluBound_allocations (m n : Nat) :
    (fusedSwigluBound m n).allocations = .ok [swigluFusedAlloc] := by
  unfold Program.allocations
  simp only [fusedSwigluBound, fusedSwigluBody, swigluFusedAlloc, Alloc.parts, Params.preludeOf,
    Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, Alloc.isAllocation,
    Alloc.form, sigmoidExpr, List.any, List.cons_append, List.flatMap, List.map,
    List.append_nil, List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation
    from VeriTile.TileLang.DSL.Alloc in
private theorem fusedSwigluUnmaskedBound_allocations (m n : Nat) :
    (fusedSwigluUnmaskedBound m n).allocations = .ok [swigluFusedAlloc] := by
  unfold Program.allocations
  simp only [fusedSwigluUnmaskedBound, fusedSwigluUnmaskedBody, swigluFusedAlloc, Alloc.parts,
    Params.preludeOf, Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames,
    Alloc.isAllocation, Alloc.form, sigmoidExpr, List.any, List.cons_append, List.flatMap, List.map,
    List.append_nil, List.nil_append, Bool.false_or, Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runFusedSwigluTailSteps (p : Program) (fname : Lean.Name) (rest : List Statement)
    (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31) (s : DistState) (hr : 0 < s.numRanks) (i : Fin m)
    (hmode : p.mode = .tileLang) (hacc : p.accepted = Bool.true)
    (hp : p.definition = .direct {
      name := fname, params := [.required `X, .required `Y, .required `Consts],
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `Y (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 1)] [`i]
          (.assign (.variable `sil_bf16) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.bfloat16)]) :: rest),
        .ret (.ident `Out)] })
    (halloc : p.allocations = .ok [swigluFusedAlloc])
    (hnoalloc_rest : ∀ st ∈ rest, ∀ f, Expr.deviceStep [swigluFusedAlloc] ⟨0, [i.val]⟩ 0 f st = Expr.step f st) :
    p.evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← rest.foldlM Expr.step (swigluFusedFrame1 R m n i.val s); pure f.memory : Except String DistState) := by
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
      .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)])] =
      .ok { annotations := [(`X, .list [.integer n], .ident `T.float32),
              (`Y, .list [.integer n], .ident `T.float32),
              (`Consts, .list [.integer 1], .ident `T.float32)],
            created := [(`Out, .list [.integer m], .ident `T.bfloat16)] } := rfl
  have hnodup : ([`X, `Y, `Consts, `Out, `i] : List Lean.Name).Nodup := by decide
  simp only [Params.preludeOf, hpre, Expr.denseAxes, Expr.parameter, Expr.globalTensor,
    Expr.region, Expr.dims, List.length, List.drop, List.all, List.filterMap,
    List.mapM, List.mapM.loop, List.reverse, List.reverseAux, List.zip, List.zipWith,
    List.lookup, List.map, List.prod, List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`Y == `X) = Bool.false from rfl, show (`Consts == `X) = Bool.false from rfl,
    show (`Consts == `Y) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hmle, Bool.and_true, ↓reduceIte, List.foldlM_cons, Bind.bind, Except.bind,
    Pure.pure, Except.pure]
  have halloc_step : Expr.deviceStep [swigluFusedAlloc] ⟨0, [i.val]⟩ 0
      (swigluFusedFrame0 R m n i.val s)
      (.assign (.variable `sil_bf16) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.bfloat16)])) =
      .ok (swigluFusedFrame1 R m n i.val s) := by
    unfold Expr.deviceStep
    simp only [swigluFusedAlloc, List.find?, beq_self_eq_true, Allocation.addr, AllocForm.space,
      Expr.region, Expr.dims, Expr.denseAxes, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, List.prod, Bind.bind, Except.bind, Pure.pure, Except.pure]
    rfl
  have hfold : ∀ (l : List Statement) (f0 : Expr.Frame),
      (∀ st ∈ l, ∀ f, Expr.deviceStep [swigluFusedAlloc] ⟨0, [i.val]⟩ 0 f st = Expr.step f st) →
      l.foldlM (Expr.deviceStep [swigluFusedAlloc] ⟨0, [i.val]⟩ 0) f0 = l.foldlM Expr.step f0 := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons hd tl ih =>
      intro f0 hall
      simp only [List.foldlM_cons, hall hd List.mem_cons_self]
      cases Expr.step f0 hd with
      | error e => rfl
      | ok f1 => exact ih f1 (fun st hst f => hall st (List.mem_cons_of_mem hd hst) f)
  have halloc_step' : Expr.deviceStep [swigluFusedAlloc] ⟨0, [i.val]⟩ 0
      { memory := s,
        names := [(`i, .integer i.val),
          (`X, .region { base := { space := .global 0, region := ⟨(`X).toString⟩, offset := 0 }, axes := [⟨n, 1⟩], dtype := .fp32 }),
          (`Y, .region { base := { space := .global 0, region := ⟨(`Y).toString⟩, offset := 0 }, axes := [⟨n, 1⟩], dtype := .fp32 }),
          (`Consts, .region { base := { space := .global 0, region := ⟨(`Consts).toString⟩, offset := 0 }, axes := [⟨1, 1⟩], dtype := .fp32 }),
          (`Out, .region { base := { space := .global 0, region := ⟨(`Out).toString⟩, offset := 0 }, axes := [⟨m, 1⟩], dtype := .bf16 })],
        fixed := [`X, `Y, `Consts, `Out, `i],
        floats := some (.real R) }
      (.assign (.variable `sil_bf16) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.bfloat16)])) =
      .ok (swigluFusedFrame1 R m n i.val s) := halloc_step
  rw [halloc_step']
  simp only [hfold rest (swigluFusedFrame1 R m n i.val s) hnoalloc_rest]

open private Expr.deviceStep from VeriTile.TileLang.DSL.Expr in
private theorem runFusedSwigluBody (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) :
    (fusedSwigluBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← (fusedSwigluBody n).tail.foldlM Expr.step (swigluFusedFrame1 R m n i.val s); pure f.memory) :=
  runFusedSwigluTailSteps (fusedSwigluBound m n) `fused_swiglu (fusedSwigluBody n).tail
    R m n hm s hr i rfl (fusedSwigluBound_accepted m n) rfl (fusedSwigluBound_allocations m n)
    (fun st hst f => by
      simp only [fusedSwigluBody, List.tail_cons, List.mem_cons, List.not_mem_nil, or_false] at hst
      rcases hst with rfl | rfl | rfl | rfl | rfl <;> (unfold Expr.deviceStep; simp [swigluFusedAlloc, sigmoidExpr]))

open private Expr.deviceStep from VeriTile.TileLang.DSL.Expr in
private theorem runFusedSwigluUnmaskedBody (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) :
    (fusedSwigluUnmaskedBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← (fusedSwigluUnmaskedBody n).tail.foldlM Expr.step (swigluFusedFrame1 R m n i.val s); pure f.memory) :=
  runFusedSwigluTailSteps (fusedSwigluUnmaskedBound m n) `fused_swiglu_unmasked
    (fusedSwigluUnmaskedBody n).tail R m n hm s hr i rfl
    (fusedSwigluUnmaskedBound_accepted m n) rfl (fusedSwigluUnmaskedBound_allocations m n)
    (fun st hst f => by
      simp only [fusedSwigluUnmaskedBody, List.tail_cons, List.mem_cons, List.not_mem_nil, or_false] at hst
      rcases hst with rfl | rfl | rfl | rfl | rfl <;> (unfold Expr.deviceStep; simp [swigluFusedAlloc, sigmoidExpr]))

private def silFragAddr (i : Nat) : Addr :=
  ⟨.fragment ⟨0, [i]⟩, ⟨(`sil_bf16).toString⟩, 0⟩

private theorem silFragAddr_ne_global (i : Nat) (r : Lean.Name) (o : Nat) :
    silFragAddr i ≠ addr r o := by
  intro h; have := congrArg Addr.space h; simp [silFragAddr, addr] at this

private theorem silFragAddr_ne_other (i j : Nat) (h : i ≠ j) :
    silFragAddr i ≠ silFragAddr j := by
  intro heq; have := congrArg Addr.space heq; simp [silFragAddr] at this; exact h this

/-- Per-CTA correctness of `fused_swiglu` on an **active** lane `i < n`:
writes `swigluRoundedCell R (xs i) (ys i)` to `Out[i]` (and updates CTA-private fragment `sil_bf16`). -/
theorem fused_swiglu_cta_active (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs ys : Fin n → ℝ) (i : Fin m) (hi : i.val < n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs ⟨i.val, hi⟩)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys ⟨i.val, hi⟩)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    (fusedSwigluBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok ((s.putCell (silFragAddr i.val) (.of .bf16 (some (R.round .bf16 (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩))))))
        |>.putCell (addr `Out i.val) (swigluRoundedCell R (xs ⟨i.val, hi⟩) (ys ⟨i.val, hi⟩))) := by
  have _ := fusedSwigluBound_fastMath m n
  have hn31 : n < 2 ^ 31 := lt_of_le_of_lt hn hm
  rw [runFusedSwigluBody R m n (Nat.le_of_lt hm) s hr i]
  unfold fusedSwigluBody
  simp only [List.tail_cons, List.foldlM_cons, List.foldlM_nil]
  set f0 := swigluFusedFrame1 R m n i.val s
  have hcond0 : Expr.eval f0 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
    simpa [hi] using eval_cond_i_lt_n f0 i.val n hn31 rfl
  have hx_eval := eval_ite_true f0 _ _ (.decimal "0.0") _ hcond0
    (eval_vec_at_i_fp32 f0 R `X n i.val hi (xs ⟨i.val, hi⟩) rfl rfl rfl hx)
  have hs1 := step_var_float f0 `x _ .fp32 (xs ⟨i.val, hi⟩) rfl rfl hx_eval
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some (xs ⟨i.val, hi⟩))) :: f0.names }
  have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
    simpa [hi] using eval_cond_i_lt_n f1 i.val n hn31 rfl
  have hy_eval := eval_ite_true f1 _ _ (.decimal "0.0") _ hcond1
    (eval_vec_at_i_fp32 f1 R `Y n i.val hi (ys ⟨i.val, hi⟩) rfl rfl rfl hy)
  have hs2 := step_var_float f1 `y _ .fp32 (ys ⟨i.val, hi⟩) rfl rfl hy_eval
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys ⟨i.val, hi⟩))) :: f1.names }
  have hsig_eval := eval_sigmoidExpr f2 R `x (xs ⟨i.val, hi⟩) rfl rfl rfl hc0
  have hs3 := step_var_float f2 `sig (sigmoidExpr `x) .fp32 (Real.sigmoid (xs ⟨i.val, hi⟩))
    rfl rfl hsig_eval
  rw [hs3]; dsimp only
  set f3 : Expr.Frame := { f2 with names := (`sig, .float .fp32 (some (Real.sigmoid (xs ⟨i.val, hi⟩)))) :: f2.names }
  have hxsig : Expr.eval f3 (.binary .mul (.ident `x) (.ident `sig)) =
      .ok (.float .fp32 (some (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩)))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f3, f2, f1, f0, swigluFusedFrame1, swigluFusedFrame0, List.lookup,
        beq_self_eq_true, show (`x == `sig) = Bool.false from rfl, show (`x == `y) = Bool.false from rfl,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_sil_bf16 f3 R ⟨0, [i.val]⟩ _ (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩)) rfl rfl hxsig]
  dsimp only
  set f4 : Expr.Frame := { f3 with memory := (f3.memory.putCell ⟨.fragment ⟨0, [i.val]⟩, ⟨(`sil_bf16).toString⟩, 0⟩
      (.of .bf16 (some (R.round .bf16 (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩)))))) }
  have hcond4 : Expr.eval f4 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
    simpa [hi] using eval_cond_i_lt_n f4 i.val n hn31 rfl
  have hsil_read := eval_sil_bf16 f4 R ⟨0, [i.val]⟩
    (R.round .bf16 (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩))) rfl rfl
    (by simp [f4, DistState.putCell])
  have hmul : Expr.eval f4 (.binary .mul (.index `sil_bf16 [.atIndex (.integer 0)]) (.ident `y)) =
      .ok (.float .fp32 (some (R.round .fp32 (R.round .bf16 (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩))) * ys ⟨i.val, hi⟩))) := by
    rw [Expr.eval]
    · rw [hsil_read]
      simp only [Expr.eval, f4, f3, f2, f1, f0, swigluFusedFrame1, swigluFusedFrame0, List.lookup,
        beq_self_eq_true, show (`y == `sig) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hout_eval := eval_ite_true f4 _ _ (.index `Out [.atIndex (.ident `i)]) _ hcond4 hmul
  rw [step_store_1d f4 R `Out m i.val i.isLt .bf16 .fp32 _ _ rfl rfl rfl hout_eval]
  rfl

/-- Per-CTA correctness of `fused_swiglu` on an **inactive tail** lane `n ≤ i < m`:
never reads `X[i]` or `Y[i]`, preserves `Out[i]` (up to `R.round .bf16`, exact under `R.triv`). -/
theorem fused_swiglu_cta_tail (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) (hi : ¬ i.val < n) (tailVal : ℝ)
    (hout_init : s.cell (addr `Out i.val) = .of .bf16 (some tailVal))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    (fusedSwigluBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok ((s.putCell (silFragAddr i.val) (.of .bf16 (some (R.round .bf16 0))))
        |>.putCell (addr `Out i.val) (Expr.storeCell R (.global 0) .bf16 .bf16 (some tailVal))) := by
  have _ := fusedSwigluBound_fastMath m n
  have hn31 : n < 2 ^ 31 := lt_of_le_of_lt hn hm
  rw [runFusedSwigluBody R m n (Nat.le_of_lt hm) s hr i]
  unfold fusedSwigluBody
  simp only [List.tail_cons, List.foldlM_cons, List.foldlM_nil]
  set f0 := swigluFusedFrame1 R m n i.val s
  have hcond0 : Expr.eval f0 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f0 i.val n hn31 rfl
  have hx_eval := eval_ite_false f0 _ (.index `X [.atIndex (.ident `i)]) _ _ hcond0 (eval_decimal_0_0 f0 R rfl)
  have hs1 := step_var_real f0 `x _ 0 rfl rfl hx_eval
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some 0)) :: f0.names }
  have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f1 i.val n hn31 rfl
  have hy_eval := eval_ite_false f1 _ (.index `Y [.atIndex (.ident `i)]) _ _ hcond1 (eval_decimal_0_0 f1 R rfl)
  have hs2 := step_var_real f1 `y _ 0 rfl rfl hy_eval
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some 0)) :: f1.names }
  have hsig_eval := eval_sigmoidExpr f2 R `x 0 rfl rfl rfl hc0
  have hs3 := step_var_float f2 `sig (sigmoidExpr `x) .fp32 (Real.sigmoid 0) rfl rfl hsig_eval
  rw [hs3]; dsimp only
  set f3 : Expr.Frame := { f2 with names := (`sig, .float .fp32 (some (Real.sigmoid 0))) :: f2.names }
  have hxsig : Expr.eval f3 (.binary .mul (.ident `x) (.ident `sig)) = .ok (.float .fp32 (some 0)) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f3, f2, f1, f0, swigluFusedFrame1, swigluFusedFrame0, List.lookup,
        beq_self_eq_true, show (`x == `sig) = Bool.false from rfl, show (`x == `y) = Bool.false from rfl,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
      have h0 : (0 : ℝ) * Real.sigmoid 0 = 0 := zero_mul _
      conv_rhs => rw [← h0]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_sil_bf16 f3 R ⟨0, [i.val]⟩ _ 0 rfl rfl hxsig]
  dsimp only
  set f4 : Expr.Frame := { f3 with memory := (f3.memory.putCell ⟨.fragment ⟨0, [i.val]⟩, ⟨(`sil_bf16).toString⟩, 0⟩ (.of .bf16 (some (R.round .bf16 0)))) }
  have hcond4 : Expr.eval f4 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f4 i.val n hn31 rfl
  have hout_cell : f4.memory.cell (addr `Out i.val) = .of .bf16 (some tailVal) := by
    simpa [f4, f3, f2, f1, f0, swigluFusedFrame1, swigluFusedFrame0, DistState.putCell, addr] using hout_init
  have hout_eval := eval_ite_false f4 _ (.binary .mul (.index `sil_bf16 [.atIndex (.integer 0)]) (.ident `y)) _ _ hcond4
    (eval_vec_at_i_bf16 f4 R `Out m i.val i.isLt tailVal rfl rfl rfl hout_cell)
  rw [step_store_1d f4 R `Out m i.val i.isLt .bf16 .bf16 _ tailVal rfl rfl rfl hout_eval]
  rfl

/-- Per-CTA negative control (`fused_swiglu_unmasked`) on a tail lane `n ≤ i < m`:
without the store mask, overwrites `Out[i]` with `0`! -/
theorem fused_swiglu_unmasked_cta_tail (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) (hi : ¬ i.val < n)
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    (fusedSwigluUnmaskedBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok ((s.putCell (silFragAddr i.val) (.of .bf16 (some (R.round .bf16 0))))
        |>.putCell (addr `Out i.val) (Expr.storeCell R (.global 0) .bf16 .fp32 (some (R.round .fp32 (R.round .bf16 0) * 0)))) := by
  have _ := fusedSwigluUnmaskedBound_fastMath m n
  have hn31 : n < 2 ^ 31 := lt_of_le_of_lt hn hm
  rw [runFusedSwigluUnmaskedBody R m n (Nat.le_of_lt hm) s hr i]
  unfold fusedSwigluUnmaskedBody
  simp only [List.tail_cons, List.foldlM_cons, List.foldlM_nil]
  set f0 := swigluFusedFrame1 R m n i.val s
  have hcond0 : Expr.eval f0 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f0 i.val n hn31 rfl
  have hx_eval := eval_ite_false f0 _ (.index `X [.atIndex (.ident `i)]) _ _ hcond0 (eval_decimal_0_0 f0 R rfl)
  have hs1 := step_var_real f0 `x _ 0 rfl rfl hx_eval
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some 0)) :: f0.names }
  have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f1 i.val n hn31 rfl
  have hy_eval := eval_ite_false f1 _ (.index `Y [.atIndex (.ident `i)]) _ _ hcond1 (eval_decimal_0_0 f1 R rfl)
  have hs2 := step_var_real f1 `y _ 0 rfl rfl hy_eval
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some 0)) :: f1.names }
  have hsig_eval := eval_sigmoidExpr f2 R `x 0 rfl rfl rfl hc0
  have hs3 := step_var_float f2 `sig (sigmoidExpr `x) .fp32 (Real.sigmoid 0) rfl rfl hsig_eval
  rw [hs3]; dsimp only
  set f3 : Expr.Frame := { f2 with names := (`sig, .float .fp32 (some (Real.sigmoid 0))) :: f2.names }
  have hxsig : Expr.eval f3 (.binary .mul (.ident `x) (.ident `sig)) = .ok (.float .fp32 (some 0)) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f3, f2, f1, f0, swigluFusedFrame1, swigluFusedFrame0, List.lookup,
        beq_self_eq_true, show (`x == `sig) = Bool.false from rfl, show (`x == `y) = Bool.false from rfl,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
      have h0 : (0 : ℝ) * Real.sigmoid 0 = 0 := zero_mul _
      conv_rhs => rw [← h0]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_sil_bf16 f3 R ⟨0, [i.val]⟩ _ 0 rfl rfl hxsig]
  dsimp only
  set f4 : Expr.Frame := { f3 with memory := (f3.memory.putCell ⟨.fragment ⟨0, [i.val]⟩, ⟨(`sil_bf16).toString⟩, 0⟩ (.of .bf16 (some (R.round .bf16 0)))) }
  have hsil_read := eval_sil_bf16 f4 R ⟨0, [i.val]⟩ (R.round .bf16 0) rfl rfl
    (by simp [f4, DistState.putCell])
  have hmul : Expr.eval f4 (.binary .mul (.index `sil_bf16 [.atIndex (.integer 0)]) (.ident `y)) =
      .ok (.float .fp32 (some (R.round .fp32 (R.round .bf16 0) * 0))) := by
    rw [Expr.eval]
    · rw [hsil_read]
      simp only [Expr.eval, f4, f3, f2, f1, f0, swigluFusedFrame1, swigluFusedFrame0, List.lookup,
        beq_self_eq_true, show (`y == `sig) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  rw [step_store_1d f4 R `Out m i.val i.isLt .bf16 .fp32 _ _ rfl rfl rfl hmul]
  rfl

/-- Negative control (`fused_swiglu_unmasked`): dropping the boundary mask corrupts any nonzero
tail cell `Out[i]` (`n ≤ i < m`) by overwriting it with `0` under `RoundingModel.triv`. -/
theorem fused_swiglu_unmasked_corrupts_tail (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) (hi : ¬ i.val < n) (tailVal : ℝ)
    (htailNe : tailVal ≠ 0)
    (hout_init : s.cell (addr `Out i.val) = .of .bf16 (some tailVal))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ sBad, (fusedSwigluUnmaskedBound m n).evalFloatThread .triv ⟨0, [i.val]⟩ 0 s = .ok sBad ∧
      sBad.cell (addr `Out i.val) = .of .bf16 (some 0) ∧
      sBad.cell (addr `Out i.val) ≠ s.cell (addr `Out i.val) := by
  have h := fused_swiglu_unmasked_cta_tail .triv m n hn hm s hr i hi hc0
  refine ⟨_, h, by simp [DistState.putCell, storeCell_triv_global_bf16], ?_⟩
  simp only [DistState.putCell, Function.update_self, storeCell_triv_global_bf16, hout_init]
  intro heq
  have hread := congrArg (fun c => c.readAs .bf16) heq
  simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq] at hread
  exact htailNe (by simpa [RoundingModel.triv] using (Option.some.inj (Option.some.inj hread)).symm)

/-- Algebraic negative control: dropping `Real.sigmoid` in SwiGLU (`x * y`) strictly disagrees
with `(x * Real.sigmoid x) * y` whenever `x ≠ 0 ∧ y ≠ 0`, since `Real.sigmoid x < 1` for all `x`. -/
theorem swiglu_no_sigmoid_disagrees_spec (x y : ℝ) (hx : x ≠ 0) (hy : y ≠ 0) :
    x * y ≠ (x * Real.sigmoid x) * y := by
  have hlt : Real.sigmoid x < 1 := Real.sigmoid_lt_one x
  intro h
  have h1 : x = x * Real.sigmoid x := mul_right_cancel₀ hy h
  have h2 : x * (1 - Real.sigmoid x) = 0 := by linarith
  rcases mul_eq_zero.mp h2 with rfl | hsig
  · exact hx rfl
  · linarith

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runSwigluSiluStep (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) :
    (swigluSiluStepBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← (swigluSiluStepBody n).foldlM Expr.step (swigluSiluFrame R m n i.val s); pure f.memory) := by
  have hctx : (swigluSiluStepBound m n).kernelContext = .ok ⟨[.integer m], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl
  have halloc : (swigluSiluStepBound m n).allocations = .ok [] := by
    unfold Program.allocations
    simp only [swigluSiluStepBound, swigluSiluStepBody, sigmoidExpr, Alloc.parts, Params.preludeOf,
      Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, List.any,
      List.cons_append, List.flatMap, List.map, Alloc.isAllocation, Bool.false_or]
    with_unfolding_all rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [swigluSiluStepBound_accepted m n, hctx, halloc]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < m) = Bool.true := decide_eq_true i.isLt
  have hmle : decide (m ≤ 2 ^ 31) = Bool.true := decide_eq_true hm
  have hpre : Params.readPrelude {} [
      .annotate `X (.list [.integer n]) (.ident `T.float32),
      .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
      .assign (.variable `S) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)])] =
      .ok { annotations := [(`X, .list [.integer n], .ident `T.float32), (`Consts, .list [.integer 1], .ident `T.float32)],
            created := [(`S, .list [.integer m], .ident `T.bfloat16)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`X, `Consts, `S, `i] : List Lean.Name).Nodup := by decide
  simp only [swigluSiluStepBound, swigluSiluStepKernel, Params.preludeOf, hpre, Expr.denseAxes,
    Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev, List.length, List.drop,
    List.all, List.filterMap, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
    List.zip, List.zipWith, List.lookup, List.map, List.prod, List.foldr, List.nil_append,
    List.cons_append, hnodup, hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind,
    Pure.pure, Except.pure, beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl, show (`Consts == `X) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hmle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-- Per-CTA correctness of `swiglu_silu_step` on an active lane `i < n`. -/
theorem swiglu_silu_step_cta_active (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (xs : Fin n → ℝ) (i : Fin m) (hi : i.val < n)
    (hx : s.cell (addr `X i.val) = .of .fp32 (some (xs ⟨i.val, hi⟩)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    (swigluSiluStepBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `S i.val)
        (Expr.storeCell R (.global 0) .bf16 .fp32 (some (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩))))) := by
  have _ := swigluSiluStepBound_fastMath m n
  have hn31 : n < 2 ^ 31 := lt_of_le_of_lt hn hm
  rw [runSwigluSiluStep R m n (Nat.le_of_lt hm) s hr i]
  unfold swigluSiluStepBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  set f0 := swigluSiluFrame R m n i.val s
  have hcond0 : Expr.eval f0 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
    simpa [hi] using eval_cond_i_lt_n f0 i.val n hn31 rfl
  have hx_eval := eval_ite_true f0 _ _ (.decimal "0.0") _ hcond0
    (eval_vec_at_i_fp32 f0 R `X n i.val hi (xs ⟨i.val, hi⟩) rfl rfl rfl hx)
  have hs1 := step_var_float f0 `x _ .fp32 (xs ⟨i.val, hi⟩) rfl rfl hx_eval
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some (xs ⟨i.val, hi⟩))) :: f0.names }
  have hs2 := step_var_float f1 `sig (sigmoidExpr `x) .fp32 (Real.sigmoid (xs ⟨i.val, hi⟩))
    rfl rfl (eval_sigmoidExpr f1 R `x (xs ⟨i.val, hi⟩) rfl rfl rfl hc0)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`sig, .float .fp32 (some (Real.sigmoid (xs ⟨i.val, hi⟩)))) :: f1.names }
  have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
    simpa [hi] using eval_cond_i_lt_n f2 i.val n hn31 rfl
  have hmul : Expr.eval f2 (.binary .mul (.ident `x) (.ident `sig)) =
      .ok (.float .fp32 (some (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩)))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, f0, swigluSiluFrame, List.lookup, beq_self_eq_true,
        show (`x == `sig) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hstore_rhs := eval_ite_true f2 _ _ (.index `S [.atIndex (.ident `i)]) _ hcond2 hmul
  rw [step_store_1d f2 R `S m i.val i.isLt .bf16 .fp32 _ _ rfl rfl rfl hstore_rhs]
  rfl

/-- Per-CTA correctness of `swiglu_silu_step` on a tail lane `n ≤ i < m`: preserves `S[i]`. -/
theorem swiglu_silu_step_cta_tail (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) (hi : ¬ i.val < n) (sTail : ℝ)
    (hs_init : s.cell (addr `S i.val) = .of .bf16 (some sTail))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    (swigluSiluStepBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `S i.val) (Expr.storeCell R (.global 0) .bf16 .bf16 (some sTail))) := by
  have _ := swigluSiluStepBound_fastMath m n
  have hn31 : n < 2 ^ 31 := lt_of_le_of_lt hn hm
  rw [runSwigluSiluStep R m n (Nat.le_of_lt hm) s hr i]
  unfold swigluSiluStepBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  set f0 := swigluSiluFrame R m n i.val s
  have hcond0 : Expr.eval f0 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f0 i.val n hn31 rfl
  have hs1 := step_var_real f0 `x _ 0 rfl rfl
    (eval_ite_false f0 _ (.index `X [.atIndex (.ident `i)]) _ _ hcond0 (eval_decimal_0_0 f0 R rfl))
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some 0)) :: f0.names }
  have hs2 := step_var_float f1 `sig (sigmoidExpr `x) .fp32 (Real.sigmoid 0)
    rfl rfl (eval_sigmoidExpr f1 R `x 0 rfl rfl rfl hc0)
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`sig, .float .fp32 (some (Real.sigmoid 0))) :: f1.names }
  have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f2 i.val n hn31 rfl
  have hstore_rhs := eval_ite_false f2 _ (.binary .mul (.ident `x) (.ident `sig)) _ _ hcond2
    (eval_vec_at_i_bf16 f2 R `S m i.val i.isLt sTail rfl rfl rfl hs_init)
  rw [step_store_1d f2 R `S m i.val i.isLt .bf16 .bf16 _ sTail rfl rfl rfl hstore_rhs]
  rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runSwigluMulStep (R : RoundingModel) (m n : Nat) (hm : m ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) :
    (swigluMulStepBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do let f ← (swigluMulStepBody n).foldlM Expr.step (swigluMulFrame R m n i.val s); pure f.memory) := by
  have hctx : (swigluMulStepBound m n).kernelContext = .ok ⟨[.integer m], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl
  have halloc : (swigluMulStepBound m n).allocations = .ok [] := by
    unfold Program.allocations
    simp only [swigluMulStepBound, swigluMulStepBody, Alloc.parts, Params.preludeOf,
      Alloc.mentionsAllocation, Params.statementsNames, Params.statementNames, List.any,
      List.cons_append, List.flatMap, List.map, Alloc.isAllocation, Bool.false_or]
    with_unfolding_all rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [swigluMulStepBound_accepted m n, hctx, halloc]
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < m) = Bool.true := decide_eq_true i.isLt
  have hmle : decide (m ≤ 2 ^ 31) = Bool.true := decide_eq_true hm
  have hpre : Params.readPrelude {} [
      .annotate `S (.list [.integer m]) (.ident `T.bfloat16),
      .annotate `Y (.list [.integer n]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m]), .pos (.ident `T.bfloat16)])] =
      .ok { annotations := [(`S, .list [.integer m], .ident `T.bfloat16), (`Y, .list [.integer n], .ident `T.float32)],
            created := [(`Out, .list [.integer m], .ident `T.bfloat16)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`S, `Y, `Out, `i] : List Lean.Name).Nodup := by decide
  simp only [swigluMulStepBound, swigluMulStepKernel, Params.preludeOf, hpre, Expr.denseAxes,
    Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev, List.length, List.drop,
    List.all, List.filterMap, List.mapM, List.mapM.loop, List.reverse, List.reverseAux,
    List.zip, List.zipWith, List.lookup, List.map, List.prod, List.foldr, List.nil_append,
    List.cons_append, hnodup, hrank, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind,
    Pure.pure, Except.pure, beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl, show (`Y == `S) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hmle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-- Per-CTA correctness of `swiglu_mul_step` on an active lane `i < n`. -/
theorem swiglu_mul_step_cta_active (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (ss ys : Fin n → ℝ) (i : Fin m) (hi : i.val < n)
    (hs : s.cell (addr `S i.val) = .of .bf16 (some (ss ⟨i.val, hi⟩)))
    (hy : s.cell (addr `Y i.val) = .of .fp32 (some (ys ⟨i.val, hi⟩))) :
    (swigluMulStepBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val)
        (Expr.storeCell R (.global 0) .bf16 .fp32 (some (R.round .fp32 (ss ⟨i.val, hi⟩) * ys ⟨i.val, hi⟩)))) := by
  have _ := swigluMulStepBound_fastMath m n
  have hn31 : n < 2 ^ 31 := lt_of_le_of_lt hn hm
  rw [runSwigluMulStep R m n (Nat.le_of_lt hm) s hr i]
  unfold swigluMulStepBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  set f0 := swigluMulFrame R m n i.val s
  have hcond0 : Expr.eval f0 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
    simpa [hi] using eval_cond_i_lt_n f0 i.val n hn31 rfl
  have hz_eval := eval_ite_true f0 _ _ (.decimal "0.0") _ hcond0
    (eval_vec_at_i_bf16 f0 R `S m i.val i.isLt (ss ⟨i.val, hi⟩) rfl rfl rfl hs)
  have hs1 := step_var_float f0 `z _ .bf16 (ss ⟨i.val, hi⟩) rfl rfl hz_eval
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { f0 with names := (`z, .float .bf16 (some (ss ⟨i.val, hi⟩))) :: f0.names }
  have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
    simpa [hi] using eval_cond_i_lt_n f1 i.val n hn31 rfl
  have hy_eval := eval_ite_true f1 _ _ (.decimal "0.0") _ hcond1
    (eval_vec_at_i_fp32 f1 R `Y n i.val hi (ys ⟨i.val, hi⟩) rfl rfl rfl hy)
  have hs2 := step_var_float f1 `y _ .fp32 (ys ⟨i.val, hi⟩) rfl rfl hy_eval
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some (ys ⟨i.val, hi⟩))) :: f1.names }
  have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.true) := by
    simpa [hi] using eval_cond_i_lt_n f2 i.val n hn31 rfl
  have hmul : Expr.eval f2 (.binary .mul (.ident `z) (.ident `y)) =
      .ok (.float .fp32 (some (R.round .fp32 (ss ⟨i.val, hi⟩) * ys ⟨i.val, hi⟩))) := by
    rw [Expr.eval]
    · simp only [Expr.eval, f2, f1, f0, swigluMulFrame, List.lookup, beq_self_eq_true,
        show (`z == `y) = Bool.false from rfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hstore_rhs := eval_ite_true f2 _ _ (.index `Out [.atIndex (.ident `i)]) _ hcond2 hmul
  rw [step_store_1d f2 R `Out m i.val i.isLt .bf16 .fp32 _ _ rfl rfl rfl hstore_rhs]
  rfl

/-- Per-CTA correctness of `swiglu_mul_step` on a tail lane `n ≤ i < m`: preserves `Out[i]`. -/
theorem swiglu_mul_step_cta_tail (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin m) (hi : ¬ i.val < n) (outTail : ℝ)
    (hout_init : s.cell (addr `Out i.val) = .of .bf16 (some outTail)) :
    (swigluMulStepBound m n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (s.putCell (addr `Out i.val) (Expr.storeCell R (.global 0) .bf16 .bf16 (some outTail))) := by
  have _ := swigluMulStepBound_fastMath m n
  have hn31 : n < 2 ^ 31 := lt_of_le_of_lt hn hm
  rw [runSwigluMulStep R m n (Nat.le_of_lt hm) s hr i]
  unfold swigluMulStepBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  set f0 := swigluMulFrame R m n i.val s
  have hcond0 : Expr.eval f0 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f0 i.val n hn31 rfl
  have hs1 := step_var_real f0 `z _ 0 rfl rfl
    (eval_ite_false f0 _ (.index `S [.atIndex (.ident `i)]) _ _ hcond0 (eval_decimal_0_0 f0 R rfl))
  rw [hs1]; simp only [Bind.bind, Except.bind]
  set f1 : Expr.Frame := { f0 with names := (`z, .float .fp32 (some 0)) :: f0.names }
  have hcond1 : Expr.eval f1 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f1 i.val n hn31 rfl
  have hs2 := step_var_real f1 `y _ 0 rfl rfl
    (eval_ite_false f1 _ (.index `Y [.atIndex (.ident `i)]) _ _ hcond1 (eval_decimal_0_0 f1 R rfl))
  rw [hs2]; dsimp only
  set f2 : Expr.Frame := { f1 with names := (`y, .float .fp32 (some 0)) :: f1.names }
  have hcond2 : Expr.eval f2 (.binary .lt (.ident `i) (.integer n)) = .ok (.boolean Bool.false) := by
    simpa [hi] using eval_cond_i_lt_n f2 i.val n hn31 rfl
  have hstore_rhs := eval_ite_false f2 _ (.binary .mul (.ident `z) (.ident `y)) _ _ hcond2
    (eval_vec_at_i_bf16 f2 R `Out m i.val i.isLt outTail rfl rfl rfl hout_init)
  rw [step_store_1d f2 R `Out m i.val i.isLt .bf16 .bf16 _ outTail rfl rfl rfl hstore_rhs]
  rfl

private theorem runSchedule_fusedSwiglu_prefix (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (xs ys : Fin n → ℝ) (outInit : Fin m → ℝ)
    (sched : List (Fin m)) (hnd : sched.Nodup)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i ∈ sched, ∀ hi : i.val < n, s.cell (addr `X i.val) = .of .fp32 (some (xs ⟨i.val, hi⟩)))
    (hy : ∀ i ∈ sched, ∀ hi : i.val < n, s.cell (addr `Y i.val) = .of .fp32 (some (ys ⟨i.val, hi⟩)))
    (hout : ∀ i ∈ sched, ¬ i.val < n → s.cell (addr `Out i.val) = .of .bf16 (some (outInit i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ sFinal, runSchedule R (fusedSwigluBound m n) sched s = .ok sFinal ∧
      sFinal.numRanks = s.numRanks ∧
      (∀ i ∈ sched,
        if hi : i.val < n then
          sFinal.cell (addr `Out i.val) = swigluRoundedCell R (xs ⟨i.val, hi⟩) (ys ⟨i.val, hi⟩)
        else
          sFinal.cell (addr `Out i.val) = Expr.storeCell R (.global 0) .bf16 .bf16 (some (outInit i))) ∧
      (∀ a : Addr,
        (∀ i ∈ sched, a ≠ addr `Out i.val) →
        (∀ i ∈ sched, a ≠ silFragAddr i.val) →
        sFinal.cell a = s.cell a) := by
  have hco : ∀ k : Nat, addr `Consts 0 ≠ addr `Out k := fun _ =>
    addr_ne_of_region `Consts `Out DSL.atomicName_toString_ne
  induction sched generalizing s with
  | nil => exact ⟨s, rfl, rfl, by simp, by simp⟩
  | cons b rest ih =>
      rcases List.nodup_cons.mp hnd with ⟨hbnot, hnd_rest⟩
      by_cases hbi : b.val < n
      · have hstep := fused_swiglu_cta_active R m n hn hm s hr xs ys b hbi
          (hx b List.mem_cons_self hbi) (hy b List.mem_cons_self hbi) hc0
        set s' := (s.putCell (silFragAddr b.val) (.of .bf16 (some (R.round .bf16 (xs ⟨b.val, hbi⟩ * Real.sigmoid (xs ⟨b.val, hbi⟩))))))
          |>.putCell (addr `Out b.val) (swigluRoundedCell R (xs ⟨b.val, hbi⟩) (ys ⟨b.val, hbi⟩))
        have hx' : ∀ i ∈ rest, ∀ hi : i.val < n, s'.cell (addr `X i.val) = .of .fp32 (some (xs ⟨i.val, hi⟩)) := by
          intro i hi hlt
          have hne : i.val ≠ b.val := fun h => hbnot (Fin.ext h ▸ hi)
          simp [s', DistState.putCell, addr_ne_of_offset_any hne, (silFragAddr_ne_global b.val `X i.val).symm,
            hx i (List.mem_cons_of_mem b hi) hlt]
        have hy' : ∀ i ∈ rest, ∀ hi : i.val < n, s'.cell (addr `Y i.val) = .of .fp32 (some (ys ⟨i.val, hi⟩)) := by
          intro i hi hlt
          have hne : i.val ≠ b.val := fun h => hbnot (Fin.ext h ▸ hi)
          simp [s', DistState.putCell, addr_ne_of_offset_any hne, (silFragAddr_ne_global b.val `Y i.val).symm,
            hy i (List.mem_cons_of_mem b hi) hlt]
        have hout' : ∀ i ∈ rest, ¬ i.val < n → s'.cell (addr `Out i.val) = .of .bf16 (some (outInit i)) := by
          intro i hi hlt
          have hne : i.val ≠ b.val := fun h => hbnot (Fin.ext h ▸ hi)
          simp [s', DistState.putCell, addr_ne_of_offset_any hne, (silFragAddr_ne_global b.val `Out i.val).symm,
            hout i (List.mem_cons_of_mem b hi) hlt]
        have hc' : s'.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
          simp [s', DistState.putCell, hco b.val, (silFragAddr_ne_global b.val `Consts 0).symm, hc0]
        obtain ⟨sFinal, hrun, hranks, houtF, hframeF⟩ := ih hnd_rest s' hr hx' hy' hout' hc'
        refine ⟨sFinal, ?_, hranks, ?_, ?_⟩
        · simp only [runSchedule, hstep, Bind.bind, Except.bind]; exact hrun
        · intro i hi
          by_cases hmem : i ∈ rest
          · exact houtF i hmem
          · have heq : i = b := (List.mem_cons.mp hi).resolve_right hmem
            subst heq
            simp only [hbi, ↓reduceDIte]
            rw [hframeF (addr `Out i.val)
              (fun j hj hEq => hmem (Fin.ext (congrArg Addr.offset hEq) ▸ hj))
              (fun j _ => (silFragAddr_ne_global j.val `Out i.val).symm)]
            simp [s', DistState.putCell]
        · intro a haO haF
          rw [hframeF a (fun j hj => haO j (List.mem_cons_of_mem b hj))
            (fun j hj => haF j (List.mem_cons_of_mem b hj))]
          simp [s', DistState.putCell, haO b List.mem_cons_self, haF b List.mem_cons_self]
      · have hstep := fused_swiglu_cta_tail R m n hn hm s hr b hbi (outInit b)
          (hout b List.mem_cons_self hbi) hc0
        set s' := (s.putCell (silFragAddr b.val) (.of .bf16 (some (R.round .bf16 0))))
          |>.putCell (addr `Out b.val) (Expr.storeCell R (.global 0) .bf16 .bf16 (some (outInit b)))
        have hx' : ∀ i ∈ rest, ∀ hi : i.val < n, s'.cell (addr `X i.val) = .of .fp32 (some (xs ⟨i.val, hi⟩)) := by
          intro i hi hlt
          have hne : i.val ≠ b.val := fun h => hbnot (Fin.ext h ▸ hi)
          simp [s', DistState.putCell, addr_ne_of_offset_any hne, (silFragAddr_ne_global b.val `X i.val).symm,
            hx i (List.mem_cons_of_mem b hi) hlt]
        have hy' : ∀ i ∈ rest, ∀ hi : i.val < n, s'.cell (addr `Y i.val) = .of .fp32 (some (ys ⟨i.val, hi⟩)) := by
          intro i hi hlt
          have hne : i.val ≠ b.val := fun h => hbnot (Fin.ext h ▸ hi)
          simp [s', DistState.putCell, addr_ne_of_offset_any hne, (silFragAddr_ne_global b.val `Y i.val).symm,
            hy i (List.mem_cons_of_mem b hi) hlt]
        have hout' : ∀ i ∈ rest, ¬ i.val < n → s'.cell (addr `Out i.val) = .of .bf16 (some (outInit i)) := by
          intro i hi hlt
          have hne : i.val ≠ b.val := fun h => hbnot (Fin.ext h ▸ hi)
          simp [s', DistState.putCell, addr_ne_of_offset_any hne, (silFragAddr_ne_global b.val `Out i.val).symm,
            hout i (List.mem_cons_of_mem b hi) hlt]
        have hc' : s'.cell (addr `Consts 0) = .of .fp32 (some log2e) := by
          simp [s', DistState.putCell, hco b.val, (silFragAddr_ne_global b.val `Consts 0).symm, hc0]
        obtain ⟨sFinal, hrun, hranks, houtF, hframeF⟩ := ih hnd_rest s' hr hx' hy' hout' hc'
        refine ⟨sFinal, ?_, hranks, ?_, ?_⟩
        · simp only [runSchedule, hstep, Bind.bind, Except.bind]; exact hrun
        · intro i hi
          by_cases hmem : i ∈ rest
          · exact houtF i hmem
          · have heq : i = b := (List.mem_cons.mp hi).resolve_right hmem
            subst heq
            simp only [hbi, ↓reduceDIte]
            rw [hframeF (addr `Out i.val)
              (fun j hj hEq => hmem (Fin.ext (congrArg Addr.offset hEq) ▸ hj))
              (fun j _ => (silFragAddr_ne_global j.val `Out i.val).symm)]
            simp [s', DistState.putCell]
        · intro a haO haF
          rw [hframeF a (fun j hj => haO j (List.mem_cons_of_mem b hj))
            (fun j hj => haF j (List.mem_cons_of_mem b hj))]
          simp [s', DistState.putCell, haO b List.mem_cons_self, haF b List.mem_cons_self]

/-- Whole-grid schedule-independent correctness of `fused_swiglu` with exact boundary-mask
preservation and full global frame preservation. -/
theorem fused_swiglu_grid (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (xs ys : Fin n → ℝ) (outInit : Fin m → ℝ)
    (sched : List (Fin m)) (hnd : sched.Nodup) (hcov : ∀ i : Fin m, i ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i)))
    (hout : ∀ i : Fin m, ¬ i.val < n → s.cell (addr `Out i.val) = .of .bf16 (some (outInit i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ sFinal, runSchedule R (fusedSwigluBound m n) sched s = .ok sFinal ∧
      (∀ i : Fin m,
        if hi : i.val < n then
          sFinal.cell (addr `Out i.val) = swigluRoundedCell R (xs ⟨i.val, hi⟩) (ys ⟨i.val, hi⟩)
        else
          sFinal.cell (addr `Out i.val) = Expr.storeCell R (.global 0) .bf16 .bf16 (some (outInit i))) ∧
      (∀ (r : Lean.Name) (off : Nat), (∀ i : Fin m, addr r off ≠ addr `Out i.val) →
        sFinal.cell (addr r off) = s.cell (addr r off)) := by
  obtain ⟨sFinal, hrun, _, houtF, hframeF⟩ :=
    runSchedule_fusedSwiglu_prefix R m n hn hm xs ys outInit sched hnd s hr
      (fun i _ hi => hx ⟨i.val, hi⟩) (fun i _ hi => hy ⟨i.val, hi⟩)
      (fun i _ hni => hout i hni) hc0
  exact ⟨sFinal, hrun, fun i => houtF i (hcov i), fun r off hmiss =>
    hframeF (addr r off) (fun i _ => hmiss i) (fun i _ => (silFragAddr_ne_global i.val r off).symm)⟩

/-- Composed 2-launch unfused FusedSwiglu execution (`swiglu_silu_step` → `swiglu_mul_step`). -/
def runUnfusedSwigluPipeline (R : RoundingModel) (m n : Nat)
    (sched1 sched2 : List (Fin m)) (s : DistState) : Except String DistState := do
  let s1 ← runSchedule R (swigluSiluStepBound m n) sched1 s
  runSchedule R (swigluMulStepBound m n) sched2 s1

/-- Whole-grid schedule-independent correctness of the composed 2-launch unfused FusedSwiglu
pipeline (`swiglu_silu_step` → `swiglu_mul_step`). Produces the **exact same** `Out[0..m)` cells
as `fused_swiglu_grid` for **every** `RoundingModel R` (both active `i < n` and tail `n ≤ i < m`),
and preserves every global cell outside `S[0..m) ∪ Out[0..m)`. -/
theorem unfused_swiglu_grid (R : RoundingModel) (m n : Nat) (hn : n ≤ m) (hm : m < 2 ^ 31)
    (xs ys : Fin n → ℝ) (sInit outInit : Fin m → ℝ)
    (sched1 sched2 : List (Fin m))
    (hnd1 : sched1.Nodup) (hcov1 : ∀ i : Fin m, i ∈ sched1)
    (hnd2 : sched2.Nodup) (hcov2 : ∀ i : Fin m, i ∈ sched2)
    (s : DistState) (hr : 0 < s.numRanks)
    (hx : ∀ i : Fin n, s.cell (addr `X i.val) = .of .fp32 (some (xs i)))
    (hy : ∀ i : Fin n, s.cell (addr `Y i.val) = .of .fp32 (some (ys i)))
    (hsInit : ∀ i : Fin m, ¬ i.val < n → s.cell (addr `S i.val) = .of .bf16 (some (sInit i)))
    (houtInit : ∀ i : Fin m, ¬ i.val < n → s.cell (addr `Out i.val) = .of .bf16 (some (outInit i)))
    (hc0 : s.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ sFinal, runUnfusedSwigluPipeline R m n sched1 sched2 s = .ok sFinal ∧
      (∀ i : Fin m,
        if hi : i.val < n then
          sFinal.cell (addr `Out i.val) = swigluRoundedCell R (xs ⟨i.val, hi⟩) (ys ⟨i.val, hi⟩)
        else
          sFinal.cell (addr `Out i.val) = Expr.storeCell R (.global 0) .bf16 .bf16 (some (outInit i))) ∧
      (∀ i : Fin m, ¬ i.val < n →
        sFinal.cell (addr `S i.val) = Expr.storeCell R (.global 0) .bf16 .bf16 (some (sInit i))) ∧
      (∀ a : Addr,
        (∀ i : Fin m, a ≠ addr `S i.val) →
        (∀ i : Fin m, a ≠ addr `Out i.val) →
        sFinal.cell a = s.cell a) := by
  have hcs : ∀ k : Nat, addr `Consts 0 ≠ addr `S k := fun _ =>
    addr_ne_of_region `Consts `S DSL.atomicName_toString_ne
  let sVal : Fin m → MemCell := fun i =>
    if hi : i.val < n then
      Expr.storeCell R (.global 0) .bf16 .fp32 (some (xs ⟨i.val, hi⟩ * Real.sigmoid (xs ⟨i.val, hi⟩)))
    else
      Expr.storeCell R (.global 0) .bf16 .bf16 (some (sInit i))
  obtain ⟨s1, hr1, hranks1, hs1, hf1⟩ :=
    runSchedule_pointwise R (swigluSiluStepBound m n) `S sVal
      (fun st j =>
        (∀ hj : j.val < n, st.cell (addr `X j.val) = .of .fp32 (some (xs ⟨j.val, hj⟩))) ∧
        (¬ j.val < n → st.cell (addr `S j.val) = .of .bf16 (some (sInit j))) ∧
        st.cell (addr `Consts 0) = .of .fp32 (some log2e))
      (fun st i hri ⟨hxi, hsi, hc⟩ => by
        by_cases hi : i.val < n
        · simpa [sVal, hi] using swiglu_silu_step_cta_active R m n hn hm st hri xs i hi (hxi hi) hc
        · simpa [sVal, hi] using swiglu_silu_step_cta_tail R m n hn hm st hri i hi (sInit i) (hsi hi) hc)
      (fun st i j hji ⟨hxj, hsj, hc⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨fun hj => by simp [DistState.putCell, addr_ne_of_offset_any hne, hxj hj],
         fun hnj => by simp [DistState.putCell, addr_ne_of_offset_any hne, hsj hnj],
         by simp [DistState.putCell, hcs i.val, hc]⟩)
      sched1 hnd1 s hr (fun j _ => ⟨fun hj => hx ⟨j.val, hj⟩, fun hnj => hsInit j hnj, hc0⟩)
  let ss : Fin n → ℝ := fun i => R.round .bf16 (xs i * Real.sigmoid (xs i))
  have hs1_active : ∀ i : Fin m, ∀ hi : i.val < n, s1.cell (addr `S i.val) = .of .bf16 (some (ss ⟨i.val, hi⟩)) := by
    intro i hi
    have := hs1 i (hcov1 i)
    simpa [sVal, hi, ss, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
      FloatDType.ofReal, FloatDType.ofWithBot] using this
  have hy1 : ∀ i : Fin n, s1.cell (addr `Y i.val) = .of .fp32 (some (ys i)) := fun i => by
    rw [hf1 (addr `Y i.val) (fun j _ => addr_ne_of_region `Y `S DSL.atomicName_toString_ne)]; exact hy i
  have hout1 : ∀ i : Fin m, ¬ i.val < n → s1.cell (addr `Out i.val) = .of .bf16 (some (outInit i)) := fun i hni => by
    rw [hf1 (addr `Out i.val) (fun j _ => addr_ne_of_region `Out `S DSL.atomicName_toString_ne)]; exact houtInit i hni
  let outVal : Fin m → MemCell := fun i =>
    if hi : i.val < n then
      swigluRoundedCell R (xs ⟨i.val, hi⟩) (ys ⟨i.val, hi⟩)
    else
      Expr.storeCell R (.global 0) .bf16 .bf16 (some (outInit i))
  obtain ⟨s2, hr2, _, hout2, hf2⟩ :=
    runSchedule_pointwise R (swigluMulStepBound m n) `Out outVal
      (fun st j =>
        (∀ hj : j.val < n, st.cell (addr `S j.val) = .of .bf16 (some (ss ⟨j.val, hj⟩))) ∧
        (∀ hj : j.val < n, st.cell (addr `Y j.val) = .of .fp32 (some (ys ⟨j.val, hj⟩))) ∧
        (¬ j.val < n → st.cell (addr `Out j.val) = .of .bf16 (some (outInit j))))
      (fun st i hri ⟨hsi, hyi, hoi⟩ => by
        by_cases hi : i.val < n
        · simpa [outVal, hi, swigluRoundedCell, ss] using
            swiglu_mul_step_cta_active R m n hn hm st hri ss ys i hi (hsi hi) (hyi hi)
        · simpa [outVal, hi] using swiglu_mul_step_cta_tail R m n hn hm st hri i hi (outInit i) (hoi hi))
      (fun st i j hji ⟨hsj, hyj, hoj⟩ =>
        have hne : j.val ≠ i.val := fun h => hji (Fin.ext h)
        ⟨fun hj => by simp [DistState.putCell, addr_ne_of_offset_any hne, hsj hj],
         fun hj => by simp [DistState.putCell, addr_ne_of_offset_any hne, hyj hj],
         fun hnj => by simp [DistState.putCell, addr_ne_of_offset_any hne, hoj hnj]⟩)
      sched2 hnd2 s1 (hranks1 ▸ hr)
      (fun j _ => ⟨fun hj => hs1_active j hj, fun hj => hy1 ⟨j.val, hj⟩, fun hnj => hout1 j hnj⟩)
  refine ⟨s2, ?_, ?_, ?_, ?_⟩
  · simp only [runUnfusedSwigluPipeline, hr1, Bind.bind, Except.bind]; exact hr2
  · intro i
    have := hout2 i (hcov2 i)
    by_cases hi : i.val < n <;> simpa [outVal, hi] using this
  · intro i hni
    rw [hf2 (addr `S i.val) (fun j _ => addr_ne_of_region `S `Out DSL.atomicName_toString_ne)]
    have := hs1 i (hcov1 i)
    simpa [sVal, hni] using this
  · intro a hS hOut
    rw [hf2 a (fun i _ => hOut i), hf1 a (fun i _ => hS i)]

/-- **Cross-frontend real-semantics agreement (FusedSwiglu: TileLang ↔ Triton, with tail masks).**
Reuses `VeriTile.Bench.Examples.FusedSwigluCorrect.fused_swiglu_correct` and `unfused_swiglu_correct`
UNCHANGED: on any tile `B < 2^31` with active count `n ≤ B`, Triton fused, Triton 2-stage unfused,
TileLang `fused_swiglu`, and TileLang 2-launch `swiglu_silu_step → swiglu_mul_step` (under
`RoundingModel.triv`) ALL compute `(xs j * Real.sigmoid (xs j)) * ys j` on every active lane `j < n`
AND preserve the initial output cell on every inactive tail lane `n ≤ j < B`! -/
theorem fused_swiglu_cross_frontend_agreement (n B : Nat) (hn : n ≤ B) (hBlt : B < 2 ^ 31)
    (AF AU : FlatAlloc)
    (hDisjF : AF.Disjoint)
    (hRegsF : AF.regions = [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B |>.in1,
                            VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B |>.in2,
                            VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B |>.out] ++
                            (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B).scratch.map Prod.fst)
    (hZeroF : ∀ r, r ∉ AF.regions → AF.extent r = 0)
    (hExtFX : n ≤ AF.extent ⟨"x"⟩) (hExtFY : n ≤ AF.extent ⟨"y"⟩) (hExtFO : B ≤ AF.extent ⟨"out"⟩)
    (hDisjU : AU.Disjoint)
    (hRegsU : AU.regions = [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO n B |>.in1,
                            VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO n B |>.in2,
                            VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO n B |>.out] ++
                            (VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO n B).scratch.map Prod.fst)
    (hZeroU : ∀ r, r ∉ AU.regions → AU.extent r = 0)
    (hExtUX : n ≤ AU.extent ⟨"x"⟩) (hExtUY : n ≤ AU.extent ⟨"y"⟩)
    (hExtUO : B ≤ AU.extent ⟨"out"⟩) (hExtUS : n ≤ AU.extent ⟨"s"⟩)
    (xsB ysB : Fin B → ℝ) (sInit outInit : Fin B → ℝ) (sTr : BlockState)
    (hPid : sTr.pid = 0) (hUndef : sTr.undef = fun _ _ => 0)
    (hTrX : ∀ j : Fin B, j.val < n → sTr.readMem ⟨"x"⟩ j.val = xsB j)
    (hTrY : ∀ j : Fin B, j.val < n → sTr.readMem ⟨"y"⟩ j.val = ysB j)
    (sched sched1 sched2 : List (Fin B))
    (hnd : sched.Nodup) (hcov : ∀ j : Fin B, j ∈ sched)
    (hnd1 : sched1.Nodup) (hcov1 : ∀ j : Fin B, j ∈ sched1)
    (hnd2 : sched2.Nodup) (hcov2 : ∀ j : Fin B, j ∈ sched2)
    (sTL : DistState) (hr : 0 < sTL.numRanks)
    (hTLX : ∀ j : Fin n, sTL.cell (addr `X j.val) = .of .fp32 (some (xsB ⟨j.val, lt_of_lt_of_le j.isLt hn⟩)))
    (hTLY : ∀ j : Fin n, sTL.cell (addr `Y j.val) = .of .fp32 (some (ysB ⟨j.val, lt_of_lt_of_le j.isLt hn⟩)))
    (hTLS : ∀ j : Fin B, ¬ j.val < n → sTL.cell (addr `S j.val) = .of .bf16 (some (sInit j)))
    (hTLO : ∀ j : Fin B, ¬ j.val < n → sTL.cell (addr `Out j.val) = .of .bf16 (some (outInit j)))
    (hTLC : sTL.cell (addr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ sTrF sTrU sTLF sTLU,
      exec (AF.flattenKernel (VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO n B).kernel.toAlgKernel) (AF.flattenState sTr) = some sTrF ∧
      exec (AU.flattenKernel (VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO n B).kernel.toAlgKernel) (AU.flattenState sTr) = some sTrU ∧
      runSchedule .triv (fusedSwigluBound B n) sched sTL = .ok sTLF ∧
      runUnfusedSwigluPipeline .triv B n sched1 sched2 sTL = .ok sTLU ∧
      (∀ j : Fin B, j.val < n →
        sTrF.readMem AF.flat (AF.addr ⟨"out"⟩ j.val) = (xsB j * Real.sigmoid (xsB j)) * ysB j ∧
        sTrU.readMem AU.flat (AU.addr ⟨"out"⟩ j.val) = (xsB j * Real.sigmoid (xsB j)) * ysB j ∧
        sTLF.cell (addr `Out j.val) = .of .bf16 (some (sTrF.readMem AF.flat (AF.addr ⟨"out"⟩ j.val))) ∧
        sTLU.cell (addr `Out j.val) = .of .bf16 (some (sTrU.readMem AU.flat (AU.addr ⟨"out"⟩ j.val)))) ∧
      (∀ j : Fin B, ¬ j.val < n →
        sTrF.mem AF.flat (AF.addr ⟨"out"⟩ j.val) = (AF.flattenState sTr).mem AF.flat (AF.addr ⟨"out"⟩ j.val) ∧
        sTrU.mem AU.flat (AU.addr ⟨"out"⟩ j.val) = (AU.flattenState sTr).mem AU.flat (AU.addr ⟨"out"⟩ j.val) ∧
        sTLF.cell (addr `Out j.val) = sTL.cell (addr `Out j.val) ∧
        sTLU.cell (addr `Out j.val) = sTL.cell (addr `Out j.val)) := by
  let xs : Fin n → ℝ := fun k => xsB ⟨k.val, lt_of_lt_of_le k.isLt hn⟩
  let ys : Fin n → ℝ := fun k => ysB ⟨k.val, lt_of_lt_of_le k.isLt hn⟩
  obtain ⟨sTrF, heF, hvF, hfrF⟩ := VeriTile.Bench.Examples.FusedSwigluCorrect.fused_swiglu_correct n B
    AF hDisjF hRegsF hZeroF 0
    (fun j hj => lt_of_lt_of_le (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO] using hj) hExtFX)
    (fun j hj => lt_of_lt_of_le (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO] using hj) hExtFY)
    (fun j _ => lt_of_lt_of_le (by simp [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO]) hExtFO)
    (by simp [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO])
    xsB ysB sTr hPid hUndef
    (fun j hj => by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO] using hTrX j (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO] using hj))
    (fun j hj => by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO] using hTrY j (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO] using hj))
  obtain ⟨sTrU, heU, hvU, hfrU⟩ := VeriTile.Bench.Examples.FusedSwigluCorrect.unfused_swiglu_correct n B
    AU hDisjU hRegsU hZeroU 0
    (fun j hj => lt_of_lt_of_le (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hj) hExtUX)
    (fun j hj => lt_of_lt_of_le (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hj) hExtUY)
    (fun j _ => lt_of_lt_of_le (by simp [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO]) hExtUO)
    (fun p hp j hj => by
      simp [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] at hp
      subst hp
      exact lt_of_lt_of_le (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hj) hExtUS)
    xsB ysB sTr hPid hUndef
    (fun j hj => by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hTrX j (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hj))
    (fun j hj => by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hTrY j (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hj))
  obtain ⟨sTLF, htF, htlF, _⟩ := fused_swiglu_grid .triv B n hn hBlt xs ys outInit sched hnd hcov sTL hr hTLX hTLY hTLO hTLC
  obtain ⟨sTLU, htU, htlU, _, _⟩ := unfused_swiglu_grid .triv B n hn hBlt xs ys sInit outInit sched1 sched2 hnd1 hcov1 hnd2 hcov2 sTL hr hTLX hTLY hTLS hTLO hTLC
  refine ⟨sTrF, sTrU, sTLF, sTLU, heF, heU, htF, htU, ?_, ?_⟩
  · intro j hj
    have hjF : sTrF.readMem AF.flat (AF.addr ⟨"out"⟩ j.val) = (xsB j * Real.sigmoid (xsB j)) * ysB j := by
      simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO] using hvF j (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO] using hj)
    have hjU : sTrU.readMem AU.flat (AU.addr ⟨"out"⟩ j.val) = (xsB j * Real.sigmoid (xsB j)) * ysB j := by
      simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hvU j (by simpa [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO] using hj)
    have htlFj := htlF j; simp only [hj, ↓reduceDIte, swigluRoundedCell_triv] at htlFj
    have htlUj := htlU j; simp only [hj, ↓reduceDIte, swigluRoundedCell_triv] at htlUj
    refine ⟨hjF, hjU, ?_, ?_⟩
    · rw [hjF, htlFj]
    · rw [hjU, htlUj]
  · intro j hnj
    have htrF_tail : sTrF.mem AF.flat (AF.addr ⟨"out"⟩ j.val) = (AF.flattenState sTr).mem AF.flat (AF.addr ⟨"out"⟩ j.val) := by
      apply hfrF AF.flat (AF.addr ⟨"out"⟩ j.val)
      right
      refine ⟨fun k hk heq => ?_, by simp [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO]⟩
      simp only [VeriTile.Bench.Examples.FusedSwigluCorrect.fusedIO, Nat.zero_mul, Nat.zero_add] at hk heq
      have hkj : j.val = k.val := by
        have := congrArg (fun x => x - AF.base ⟨"out"⟩) heq
        simpa [FlatAlloc.addr] using this
      exact hnj (hkj ▸ hk)
    have htrU_tail : sTrU.mem AU.flat (AU.addr ⟨"out"⟩ j.val) = (AU.flattenState sTr).mem AU.flat (AU.addr ⟨"out"⟩ j.val) := by
      apply hfrU AU.flat (AU.addr ⟨"out"⟩ j.val)
      right
      refine ⟨fun k hk heq => ?_, fun p hp k hk heq => ?_⟩
      · simp only [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO, Nat.zero_mul, Nat.zero_add] at hk heq
        have hkj : j.val = k.val := by
          have := congrArg (fun x => x - AU.base ⟨"out"⟩) heq
          simpa [FlatAlloc.addr] using this
        exact hnj (hkj ▸ hk)
      · simp only [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO, List.mem_singleton] at hp
        subst hp
        simp only [VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO, Nat.zero_mul, Nat.zero_add] at hk heq
        have hdis := hDisjU ⟨"out"⟩ (by simp [hRegsU, VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO])
          ⟨"s"⟩ (by simp [hRegsU, VeriTile.Bench.Examples.FusedSwigluCorrect.unfusedIO]) (by decide)
        have h1 : AU.base ⟨"out"⟩ + j.val < AU.base ⟨"out"⟩ + AU.extent ⟨"out"⟩ :=
          Nat.add_lt_add_left (lt_of_lt_of_le j.isLt hExtUO) _
        have h2 : AU.base ⟨"s"⟩ + k.val < AU.base ⟨"s"⟩ + AU.extent ⟨"s"⟩ :=
          Nat.add_lt_add_left (lt_of_lt_of_le hk hExtUS) _
        simp only [FlatAlloc.addr] at heq
        rcases hdis with hlt | hlt <;> omega
    have htlFj := htlF j; simp only [hnj, ↓reduceDIte, storeCell_triv_global_bf16] at htlFj
    have htlUj := htlU j; simp only [hnj, ↓reduceDIte, storeCell_triv_global_bf16] at htlUj
    exact ⟨htrF_tail, htrU_tail, htlFj.trans (hTLO j hnj).symm, htlUj.trans (hTLO j hnj).symm⟩

/-! ## Section 4: Axiom and Trust Audits -/

#axiomsClean vector_add_cta
#axiomsClean vector_add_commuted_cta
#axiomsClean vector_sub_cta
#axiomsClean vector_add_grid
#axiomsClean vector_add_commuted_grid
#axiomsClean vector_sub_disagrees_spec
#axiomsClean vector_add_tiled_tile_correct
#axiomsClean vector_add_cross_frontend_agreement

#axiomsClean fused_silu_cta
#axiomsClean fused_silu_no_residual_cta
#axiomsClean silu_gate_cta
#axiomsClean silu_activation_cta
#axiomsClean silu_residual_cta
#axiomsClean fused_silu_grid
#axiomsClean unfused_silu_grid
#axiomsClean fused_silu_no_residual_disagrees_spec
#axiomsClean fused_silu_cross_frontend_agreement

#axiomsClean fused_swiglu_cta_active
#axiomsClean fused_swiglu_cta_tail
#axiomsClean fused_swiglu_unmasked_cta_tail
#axiomsClean fused_swiglu_unmasked_corrupts_tail
#axiomsClean swiglu_no_sigmoid_disagrees_spec
#axiomsClean swiglu_silu_step_cta_active
#axiomsClean swiglu_silu_step_cta_tail
#axiomsClean swiglu_mul_step_cta_active
#axiomsClean swiglu_mul_step_cta_tail
#axiomsClean fused_swiglu_grid
#axiomsClean unfused_swiglu_grid
#axiomsClean fused_swiglu_cross_frontend_agreement

#print_trust_assumptions vector_add_grid
#print_trust_assumptions vector_add_tiled_tile_correct
#print_trust_assumptions vector_add_cross_frontend_agreement
#print_trust_assumptions fused_silu_grid
#print_trust_assumptions unfused_silu_grid
#print_trust_assumptions fused_silu_cross_frontend_agreement
#print_trust_assumptions fused_swiglu_grid
#print_trust_assumptions unfused_swiglu_grid
#print_trust_assumptions fused_swiglu_cross_frontend_agreement

end
end VeriTile.Bench.TileLang.Examples.Elementwise
