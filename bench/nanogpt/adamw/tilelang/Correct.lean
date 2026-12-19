import bench.nanogpt.adamw.Spec
import bench.nanogpt.adamw.tilelang.Kernels
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit
import Mathlib.Tactic.Ring

/-! Real-semantics correctness for nanoGPT grouped AdamW in TileLang (#217)
against the shared specification `bench/nanogpt/adamw/Spec.lean`, together with
the required coupled-L2 weight-decay negative example.

Covers:
1. Per-CTA execution (`adamw_eval`, `adamw_eval_no_decay`) through
   `Program.evalFloatThread` for any vector length `n ≤ 2^31`, any CTA index
   `i : Fin n`, any `RoundingModel R` with `TL_ENABLE_FAST_MATH = False`, and
   arbitrary `Options`, `step`, `rank`, `old : Cell`, and `g : ℝ`.
2. Whole-vector, schedule-independent multi-CTA execution (`adamw_grid_schedule`
   for any permutation / duplicate-free covering schedule `sched : List (Fin n)`,
   and canonical `adamw_grid`), proving exact output cells across `P[0..n-1]`,
   `M[0..n-1]`, `V[0..n-1]` and complete frame preservation outside those three
   regions.
3. Required negative example: coupled L2 weight decay (`coupledL2Kernel` /
   `coupledL2Bound`, `g_eff = g + wd * p`, no decoupled `p * (1 - lr * wd)`)
   fails the shared `Spec.lean` AdamW specification — proved symbolically on
   `first` (`coupledL2_first_ne_adamw`), `second` (`coupledL2_second_ne_adamw`),
   and `parameter` (`coupledL2_param_ne_adamw`), pre-store for every
   `RoundingModel R` (`coupledL2_preStore_eval_fails_spec`), and end-to-end
   through `(coupledL2Bound n).evalFloatThread` (`coupledL2_eval`,
   `coupledL2_eval_fails_spec`).

Model boundary: real-number arithmetic with abstract store rounding
(`Expr.storeCell R`); `Cfg[0..6]` supplies exact `[lr, groupDecay o rank, beta1,
beta2, 1 - beta1 ^ step, 1 - beta2 ^ step, eps]`. No claim is made about
IEEE-754 rounding of host scalars or GPU execution. -/
namespace VeriTile.Bench.NanoGPT.AdamW.TileLang
open VeriTile.Dist VeriTile.TileLang VeriTile.Triton
open VeriTile.NanoGPT.AdamW
noncomputable section
set_option maxRecDepth 16384
set_option maxHeartbeats 2500000

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def addr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

private def vecView (n : Lean.Name) (len : Nat) : Expr.Scalar :=
  .region { base := addr n 0, axes := [⟨len, 1⟩], dtype := .fp32 }

private def adamwFrame (R : RoundingModel) (n i : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`i, .integer i), (`P_in, vecView `P_in n), (`G, vecView `G n),
      (`M, vecView `M n), (`V, vecView `V n), (`Cfg, vecView `Cfg 7), (`P, vecView `P n)]
    fixed := [`P_in, `G, `M, `V, `Cfg, `P, `i]
    floats := some (.real R) }

/-- `Cfg[0..6]` holds the seven runtime optimizer scalars for `(o, step, rank)`. -/
def CfgMatches (s : DistState) (o : Options) (step rank : Nat) : Prop :=
  s.cell (addr `Cfg 0) = .of .fp32 (some o.lr) ∧
  s.cell (addr `Cfg 1) = .of .fp32 (some (groupDecay o rank)) ∧
  s.cell (addr `Cfg 2) = .of .fp32 (some o.beta1) ∧
  s.cell (addr `Cfg 3) = .of .fp32 (some o.beta2) ∧
  s.cell (addr `Cfg 4) = .of .fp32 (some (1 - o.beta1 ^ step)) ∧
  s.cell (addr `Cfg 5) = .of .fp32 (some (1 - o.beta2 ^ step)) ∧
  s.cell (addr `Cfg 6) = .of .fp32 (some o.eps)

/-- State after writing `P[idx]`, `M[idx]`, and `V[idx]` from `c : Cell` via `Expr.storeCell R`. -/
def writeCell (R : RoundingModel) (s : DistState) (idx : Nat) (c : Cell) : DistState :=
  let s1 := s.putCell (addr `P idx) (Expr.storeCell R (.global 0) .fp32 .fp32 (some c.parameter))
  let s2 := s1.putCell (addr `M idx) (Expr.storeCell R (.global 0) .fp32 .fp32 (some c.first))
  s2.putCell (addr `V idx) (Expr.storeCell R (.global 0) .fp32 .fp32 (some c.second))

/-- Minimal pairwise distinctness of the written regions `{P, M, V}` from each other
and from `Cfg` (the only regions that can share offsets with `{P[i], M[i], V[i]}` during
a `Nodup` CTA schedule; `P_in` and `G` are separated from earlier stores by offset
distinctness). Every field is checked executably by `#guard` in `Check.lean`
(compiled evaluation only; Lean 4's kernel cannot reduce `Name.toString`). -/
structure RegionDisjoint : Prop where
  PM : (`P).toString ≠ (`M).toString
  PV : (`P).toString ≠ (`V).toString
  MV : (`M).toString ≠ (`V).toString
  CfgP : (`Cfg).toString ≠ (`P).toString
  CfgM : (`Cfg).toString ≠ (`M).toString
  CfgV : (`Cfg).toString ≠ (`V).toString

/-- Coupled L2 weight decay (negative control): adds `decay * p` to the gradient
before updating moments and omits decoupled parameter decay `p * (1 - lr * decay)`. -/
def coupledL2Update (options : Options) (step : Nat) (rank : Nat)
    (old : Cell) (gradient : ℝ) : Cell :=
  let gEff := gradient + groupDecay options rank * old.parameter
  let m := options.beta1 * old.first + (1 - options.beta1) * gEff
  let v := options.beta2 * old.second + (1 - options.beta2) * gEff ^ 2
  let mHat := m / (1 - options.beta1 ^ step)
  let vHat := v / (1 - options.beta2 ^ step)
  ⟨old.parameter - options.lr * mHat / (Real.sqrt vHat + options.eps), m, v⟩

private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num
private theorem ofSci_0_5 : (OfScientific.ofScientific 5 Bool.true 1 : ℝ) = 1 / 2 := by norm_num

private theorem addr_ne_of_region (r1 r2 : Lean.Name) {o1 o2 : Nat}
    (h : r1.toString ≠ r2.toString) : addr r1 o1 ≠ addr r2 o2 := by
  intro heq
  exact h (congrArg (fun a => a.region.name) heq)

private theorem addr_ne_of_offset (r : Lean.Name) {o1 o2 : Nat}
    (h : o1 ≠ o2) : addr r o1 ≠ addr r o2 := by
  intro heq
  exact h (congrArg Addr.offset heq)

private theorem addr_ne_of_offset_any {r1 r2 : Lean.Name} {o1 o2 : Nat}
    (h : o1 ≠ o2) : addr r1 o1 ≠ addr r2 o2 := by
  intro heq
  exact h (congrArg Addr.offset heq)

/-! ### Unfolding `Program.evalFloatThread` for arbitrary `n ≤ 2^31` and `i < n` -/

private theorem adamwBound_kernelContext (n : Nat) :
    (adamwBound n).kernelContext =
      .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl

private theorem coupledL2Bound_kernelContext (n : Nat) :
    (coupledL2Bound n).kernelContext =
      .ok ⟨[.integer n], [`i], [.integer 1, .integer 1, .integer 1]⟩ := rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem adamwBound_allocations (n : Nat) :
    (adamwBound n).allocations = .ok [] := by
  unfold Program.allocations Alloc.mentionsAllocation
  simp only [adamwBound, Alloc.parts, Params.preludeOf, Params.statementsNames,
    Params.statementNames, List.any, List.cons_append, List.flatMap, List.map,
    Alloc.isAllocation, Bool.false_or]
  with_unfolding_all rfl

open private Alloc.mentionsAllocation Alloc.isAllocation from VeriTile.TileLang.DSL.Alloc in
private theorem coupledL2Bound_allocations (n : Nat) :
    (coupledL2Bound n).allocations = .ok [] := by
  unfold Program.allocations Alloc.mentionsAllocation
  simp only [coupledL2Bound, Alloc.parts, Params.preludeOf, Params.statementsNames,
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
private theorem runAdamWBody (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) :
    (adamwBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do
        let f ← adamwBody.foldlM Expr.step (adamwFrame R n i.val s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [adamwBound_accepted n, adamwBound_kernelContext n, adamwBound_allocations n]
  have hi : i.val < n := i.isLt
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < n) = Bool.true := decide_eq_true hi
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `P_in (.list [.integer n]) (.ident `T.float32),
      .annotate `G (.list [.integer n]) (.ident `T.float32),
      .annotate `M (.list [.integer n]) (.ident `T.float32),
      .annotate `V (.list [.integer n]) (.ident `T.float32),
      .annotate `Cfg (.list [.integer 7]) (.ident `T.float32),
      .assign (.variable `P) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`P_in, .list [.integer n], .ident `T.float32),
              (`G, .list [.integer n], .ident `T.float32),
              (`M, .list [.integer n], .ident `T.float32),
              (`V, .list [.integer n], .ident `T.float32),
              (`Cfg, .list [.integer 7], .ident `T.float32)],
            created := [(`P, .list [.integer n], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`P_in, `G, `M, `V, `Cfg, `P, `i] : List Lean.Name).Nodup := by decide
  simp only [adamwBound, adamwKernel, Params.preludeOf, hpre,
    Expr.denseAxes, Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.lookup, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`G == `P_in) = Bool.false from rfl,
    show (`M == `P_in) = Bool.false from rfl,
    show (`M == `G) = Bool.false from rfl,
    show (`V == `P_in) = Bool.false from rfl,
    show (`V == `G) = Bool.false from rfl,
    show (`V == `M) = Bool.false from rfl,
    show (`Cfg == `P_in) = Bool.false from rfl,
    show (`Cfg == `G) = Bool.false from rfl,
    show (`Cfg == `M) = Bool.false from rfl,
    show (`Cfg == `V) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

open private Expr.deviceStep Expr.parameter Expr.globalTensor Expr.region Expr.dims
    from VeriTile.TileLang.DSL.Expr in
private theorem runCoupledL2Body (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n) :
    (coupledL2Bound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      (do
        let f ← coupledL2Body.foldlM Expr.step (adamwFrame R n i.val s)
        pure f.memory : Except String DistState) := by
  unfold Program.evalFloatThread Program.evalExprThread
  rw [coupledL2Bound_accepted n, coupledL2Bound_kernelContext n, coupledL2Bound_allocations n]
  have hi : i.val < n := i.isLt
  have hrank : decide (0 < s.numRanks) = Bool.true := decide_eq_true hr
  have hbound : decide (i.val < n) = Bool.true := decide_eq_true hi
  have hnle : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  have hpre : Params.readPrelude {} [
      .annotate `P_in (.list [.integer n]) (.ident `T.float32),
      .annotate `G (.list [.integer n]) (.ident `T.float32),
      .annotate `M (.list [.integer n]) (.ident `T.float32),
      .annotate `V (.list [.integer n]) (.ident `T.float32),
      .annotate `Cfg (.list [.integer 7]) (.ident `T.float32),
      .assign (.variable `P) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])] =
      .ok { annotations := [(`P_in, .list [.integer n], .ident `T.float32),
              (`G, .list [.integer n], .ident `T.float32),
              (`M, .list [.integer n], .ident `T.float32),
              (`V, .list [.integer n], .ident `T.float32),
              (`Cfg, .list [.integer 7], .ident `T.float32)],
            created := [(`P, .list [.integer n], .ident `T.float32)] } := rfl
  have hdev : Expr.deviceStep [] ⟨0, [i.val]⟩ 0 = Expr.step :=
    funext fun _ => funext fun _ => by unfold Expr.deviceStep; split <;> rfl
  have hnodup : ([`P_in, `G, `M, `V, `Cfg, `P, `i] : List Lean.Name).Nodup := by decide
  simp only [coupledL2Bound, coupledL2Kernel, Params.preludeOf, hpre,
    Expr.denseAxes, Expr.parameter, Expr.globalTensor, Expr.region, Expr.dims, hdev,
    List.length, List.drop, List.all, List.filterMap, List.mapM, List.mapM.loop,
    List.reverse, List.reverseAux, List.zip, List.zipWith, List.lookup, List.map, List.prod,
    List.foldr, List.nil_append, List.cons_append, hnodup,
    hrank, Bool.and_true, ↓reduceIte,
    Bind.bind, Except.bind, Pure.pure, Except.pure,
    beq_self_eq_true, Option.isSome_some, Nat.mul_one, Nat.zero_lt_one,
    show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
    show (`G == `P_in) = Bool.false from rfl,
    show (`M == `P_in) = Bool.false from rfl,
    show (`M == `G) = Bool.false from rfl,
    show (`V == `P_in) = Bool.false from rfl,
    show (`V == `G) = Bool.false from rfl,
    show (`V == `M) = Bool.false from rfl,
    show (`Cfg == `P_in) = Bool.false from rfl,
    show (`Cfg == `G) = Bool.false from rfl,
    show (`Cfg == `M) = Bool.false from rfl,
    show (`Cfg == `V) = Bool.false from rfl]
  rw [forIn_singleton_except]
  simp only [hbound, hnle, Bool.and_true, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rfl

/-! ### Helper lemmas for 1D region reads/writes and scalar expression evaluation -/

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
private theorem eval_cfg_at (f : Expr.Frame) (R : RoundingModel)
    (k : Nat) (hk : k < 7) (v : ℝ)
    (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup `Cfg = some (vecView `Cfg 7))
    (hcell : f.memory.cell (addr `Cfg k) = .of .fp32 (some v)) :
    Expr.eval f (cfgAt k) = .ok (.float .fp32 (some v)) := by
  have hk31 : k < 2 ^ 31 := lt_trans hk (by decide)
  unfold cfgAt
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.eval, Expr.integer, hk31, ↓reduceIte, hreg,
    vecView, region_select_1d (addr `Cfg 0) 7 k .fp32 hk,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  have haddr : ({ addr `Cfg 0 with offset := (addr `Cfg 0).offset + k } : Addr) =
      addr `Cfg k := by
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
private theorem eval_decimal_0_5 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.5") = .ok (.float .real (some (1 / 2))) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_0_5]
  with_unfolding_all rfl

private theorem eval_m1Expr (f : Expr.Frame) (R : RoundingModel)
    (gradVar : Lean.Name) (beta1 mVal gVal : ℝ)
    (hfl : f.floats = some (.real R))
    (hcfg : f.names.lookup `Cfg = some (vecView `Cfg 7))
    (hb1 : f.memory.cell (addr `Cfg 2) = .of .fp32 (some beta1))
    (hm : f.names.lookup `m = some (.float .fp32 (some mVal)))
    (hg : f.names.lookup gradVar = some (.float .fp32 (some gVal))) :
    Expr.eval f (m1Expr gradVar) =
      .ok (.float .fp32 (some (beta1 * mVal + (1 - beta1) * gVal))) := by
  have hc2 := eval_cfg_at f R 2 (by decide) beta1 hfl hcfg hb1
  have hbm : Expr.eval f (.binary .mul (cfgAt 2) (.ident `m)) =
      .ok (.float .fp32 (some (beta1 * mVal))) := by
    rw [Expr.eval]
    · rw [hc2, Expr.eval, hm]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have h1mb : Expr.eval f (.binary .sub (.decimal "1.0") (cfgAt 2)) =
      .ok (.float .fp32 (some (1 - beta1))) := by
    rw [Expr.eval]
    · rw [eval_decimal_1_0 f R hfl, hc2]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hbg : Expr.eval f (.binary .mul (.binary .sub (.decimal "1.0") (cfgAt 2)) (.ident gradVar)) =
      .ok (.float .fp32 (some ((1 - beta1) * gVal))) := by
    rw [Expr.eval]
    · rw [h1mb, Expr.eval, hg]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  unfold m1Expr
  rw [Expr.eval]
  · rw [hbm, hbg]
    simp only [hfl, Bind.bind, Except.bind]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_v1Expr (f : Expr.Frame) (R : RoundingModel)
    (gradVar : Lean.Name) (beta2 vVal gVal : ℝ)
    (hfl : f.floats = some (.real R))
    (hcfg : f.names.lookup `Cfg = some (vecView `Cfg 7))
    (hb2 : f.memory.cell (addr `Cfg 3) = .of .fp32 (some beta2))
    (hv : f.names.lookup `v = some (.float .fp32 (some vVal)))
    (hg : f.names.lookup gradVar = some (.float .fp32 (some gVal))) :
    Expr.eval f (v1Expr gradVar) =
      .ok (.float .fp32 (some (beta2 * vVal + (1 - beta2) * gVal ^ 2))) := by
  have hc3 := eval_cfg_at f R 3 (by decide) beta2 hfl hcfg hb2
  have hbv : Expr.eval f (.binary .mul (cfgAt 3) (.ident `v)) =
      .ok (.float .fp32 (some (beta2 * vVal))) := by
    rw [Expr.eval]
    · rw [hc3, Expr.eval, hv]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have h1mb : Expr.eval f (.binary .sub (.decimal "1.0") (cfgAt 3)) =
      .ok (.float .fp32 (some (1 - beta2))) := by
    rw [Expr.eval]
    · rw [eval_decimal_1_0 f R hfl, hc3]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hgg : Expr.eval f (.binary .mul (.ident gradVar) (.ident gradVar)) =
      .ok (.float .fp32 (some (gVal ^ 2))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hg]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure, pow_two]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hbg2 : Expr.eval f (.binary .mul (.binary .sub (.decimal "1.0") (cfgAt 3))
      (.binary .mul (.ident gradVar) (.ident gradVar))) =
      .ok (.float .fp32 (some ((1 - beta2) * gVal ^ 2))) := by
    rw [Expr.eval]
    · rw [h1mb, hgg]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  unfold v1Expr
  rw [Expr.eval]
  · rw [hbv, hbg2]
    simp only [hfl, Bind.bind, Except.bind]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_stepTermExpr (f : Expr.Frame) (R : RoundingModel)
    (lr corr1 corr2 eps m1Val v1Val : ℝ)
    (hfl : f.floats = some (.real R))
    (hcfg : f.names.lookup `Cfg = some (vecView `Cfg 7))
    (hlr : f.memory.cell (addr `Cfg 0) = .of .fp32 (some lr))
    (hc1 : f.memory.cell (addr `Cfg 4) = .of .fp32 (some corr1))
    (hc2 : f.memory.cell (addr `Cfg 5) = .of .fp32 (some corr2))
    (heps : f.memory.cell (addr `Cfg 6) = .of .fp32 (some eps))
    (hm1 : f.names.lookup `m1 = some (.float .fp32 (some m1Val)))
    (hv1 : f.names.lookup `v1 = some (.float .fp32 (some v1Val))) :
    Expr.eval f stepTermExpr =
      .ok (.float .fp32 (some (lr * (m1Val / corr1) / (Real.sqrt (v1Val / corr2) + eps)))) := by
  have h0 := eval_cfg_at f R 0 (by decide) lr hfl hcfg hlr
  have h4 := eval_cfg_at f R 4 (by decide) corr1 hfl hcfg hc1
  have h5 := eval_cfg_at f R 5 (by decide) corr2 hfl hcfg hc2
  have h6 := eval_cfg_at f R 6 (by decide) eps hfl hcfg heps
  have hmHat : Expr.eval f (.binary .div (.ident `m1) (cfgAt 4)) =
      .ok (.float .fp32 (some (m1Val / corr1))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hm1, h4]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hnum : Expr.eval f (.binary .mul (cfgAt 0) (.binary .div (.ident `m1) (cfgAt 4))) =
      .ok (.float .fp32 (some (lr * (m1Val / corr1)))) := by
    rw [Expr.eval]
    · rw [h0, hmHat]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hvHat : Expr.eval f (.binary .div (.ident `v1) (cfgAt 5)) =
      .ok (.float .fp32 (some (v1Val / corr2))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hv1, h5]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hsqrt : Expr.eval f (.binary .pow (.binary .div (.ident `v1) (cfgAt 5)) (.decimal "0.5")) =
      .ok (.float .fp32 (some (Real.sqrt (v1Val / corr2)))) := by
    rw [Expr.eval]
    · rw [hvHat, eval_decimal_0_5 f R hfl]
      simp only [hfl, Bind.bind, Except.bind]
      rw [Real.sqrt_eq_rpow]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hden : Expr.eval f (.binary .add
      (.binary .pow (.binary .div (.ident `v1) (cfgAt 5)) (.decimal "0.5")) (cfgAt 6)) =
      .ok (.float .fp32 (some (Real.sqrt (v1Val / corr2) + eps))) := by
    rw [Expr.eval]
    · rw [hsqrt, h6]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  unfold stepTermExpr
  rw [Expr.eval]
  · rw [hnum, hden]
    simp only [hfl, Bind.bind, Except.bind]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_adamwP1Expr (f : Expr.Frame) (R : RoundingModel)
    (lr decay corr1 corr2 eps pVal m1Val v1Val : ℝ)
    (hfl : f.floats = some (.real R))
    (hcfg : f.names.lookup `Cfg = some (vecView `Cfg 7))
    (hlr : f.memory.cell (addr `Cfg 0) = .of .fp32 (some lr))
    (hdec : f.memory.cell (addr `Cfg 1) = .of .fp32 (some decay))
    (hc1 : f.memory.cell (addr `Cfg 4) = .of .fp32 (some corr1))
    (hc2 : f.memory.cell (addr `Cfg 5) = .of .fp32 (some corr2))
    (heps : f.memory.cell (addr `Cfg 6) = .of .fp32 (some eps))
    (hp : f.names.lookup `p = some (.float .fp32 (some pVal)))
    (hm1 : f.names.lookup `m1 = some (.float .fp32 (some m1Val)))
    (hv1 : f.names.lookup `v1 = some (.float .fp32 (some v1Val))) :
    Expr.eval f adamwP1Expr =
      .ok (.float .fp32 (some (pVal - lr * decay * pVal -
        lr * (m1Val / corr1) / (Real.sqrt (v1Val / corr2) + eps)))) := by
  have h0 := eval_cfg_at f R 0 (by decide) lr hfl hcfg hlr
  have h1 := eval_cfg_at f R 1 (by decide) decay hfl hcfg hdec
  have hprod : Expr.eval f (.binary .mul (cfgAt 0) (cfgAt 1)) =
      .ok (.float .fp32 (some (lr * decay))) := by
    rw [Expr.eval]
    · rw [h0, h1]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hfactor : Expr.eval f (.binary .sub (.decimal "1.0") (.binary .mul (cfgAt 0) (cfgAt 1))) =
      .ok (.float .fp32 (some (1 - lr * decay))) := by
    rw [Expr.eval]
    · rw [eval_decimal_1_0 f R hfl, hprod]
      simp only [hfl, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hdecayed : Expr.eval f (.binary .mul (.ident `p)
      (.binary .sub (.decimal "1.0") (.binary .mul (cfgAt 0) (cfgAt 1)))) =
      .ok (.float .fp32 (some (pVal - lr * decay * pVal))) := by
    rw [Expr.eval]
    · rw [Expr.eval, hp, hfactor]
      simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hring : pVal * (1 - lr * decay) = pVal - lr * decay * pVal := by ring
      rw [← hring]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have hterm := eval_stepTermExpr f R lr corr1 corr2 eps m1Val v1Val hfl hcfg hlr hc1 hc2 heps hm1 hv1
  unfold adamwP1Expr
  rw [Expr.eval]
  · rw [hdecayed, hterm]
    simp only [hfl, Bind.bind, Except.bind]
    with_unfolding_all rfl
  all_goals intro h; cases h

private theorem eval_coupledL2P1Expr (f : Expr.Frame) (R : RoundingModel)
    (lr corr1 corr2 eps pVal m1Val v1Val : ℝ)
    (hfl : f.floats = some (.real R))
    (hcfg : f.names.lookup `Cfg = some (vecView `Cfg 7))
    (hlr : f.memory.cell (addr `Cfg 0) = .of .fp32 (some lr))
    (hc1 : f.memory.cell (addr `Cfg 4) = .of .fp32 (some corr1))
    (hc2 : f.memory.cell (addr `Cfg 5) = .of .fp32 (some corr2))
    (heps : f.memory.cell (addr `Cfg 6) = .of .fp32 (some eps))
    (hp : f.names.lookup `p = some (.float .fp32 (some pVal)))
    (hm1 : f.names.lookup `m1 = some (.float .fp32 (some m1Val)))
    (hv1 : f.names.lookup `v1 = some (.float .fp32 (some v1Val))) :
    Expr.eval f coupledL2P1Expr =
      .ok (.float .fp32 (some (pVal -
        lr * (m1Val / corr1) / (Real.sqrt (v1Val / corr2) + eps)))) := by
  have hterm := eval_stepTermExpr f R lr corr1 corr2 eps m1Val v1Val hfl hcfg hlr hc1 hc2 heps hm1 hv1
  unfold coupledL2P1Expr
  rw [Expr.eval]
  · rw [Expr.eval, hp, hterm]
    simp only [hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
    with_unfolding_all rfl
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

/-! ### Per-CTA correctness: decoupled AdamW -/

/-- **Headline (TileLang, AdamW, per-CTA).** For any vector length `n ≤ 2^31`,
any CTA `i : Fin n`, any rounding model `R`, any optimizer options `o`, step
`step`, tensor rank `rank`, cell `old`, and gradient `g`, executing
`(adamwBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s` (where `adamwBound_fastMath n`
proves `fastMath = some false`) stores `update o step rank old g` to `P[i]`, `M[i]`,
and `V[i]` (through `Expr.storeCell R`) and leaves every other memory cell unchanged. -/
theorem adamw_eval (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n)
    (o : Options) (step rank : Nat) (old : Cell) (g : ℝ)
    (hp : s.cell (addr `P_in i.val) = .of .fp32 (some old.parameter))
    (hg : s.cell (addr `G i.val) = .of .fp32 (some g))
    (hm : s.cell (addr `M i.val) = .of .fp32 (some old.first))
    (hv : s.cell (addr `V i.val) = .of .fp32 (some old.second))
    (hcfg : CfgMatches s o step rank) :
    (adamwBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (writeCell R s i.val (update o step rank old g)) := by
  have _ := adamwBound_fastMath n
  obtain ⟨hlr, hdec, hb1, hb2, hc1, hc2, heps⟩ := hcfg
  rw [runAdamWBody R n hn s hr i]
  unfold adamwBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  let m1Val : ℝ := o.beta1 * old.first + (1 - o.beta1) * g
  let v1Val : ℝ := o.beta2 * old.second + (1 - o.beta2) * g ^ 2
  let p1Val : ℝ := old.parameter - o.lr * groupDecay o rank * old.parameter -
    o.lr * (m1Val / (1 - o.beta1 ^ step)) / (Real.sqrt (v1Val / (1 - o.beta2 ^ step)) + o.eps)
  let f0 := adamwFrame R n i.val s
  let f1 : Expr.Frame := { f0 with names := (`p, .float .fp32 (some old.parameter)) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`g, .float .fp32 (some g)) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`m, .float .fp32 (some old.first)) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`v, .float .fp32 (some old.second)) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`m1, .float .fp32 (some m1Val)) :: f4.names }
  let f6 : Expr.Frame := { f5 with names := (`v1, .float .fp32 (some v1Val)) :: f5.names }
  let f7 : Expr.Frame := { f6 with names := (`p1, .float .fp32 (some p1Val)) :: f6.names }
  let s1 := s.putCell (addr `P i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some p1Val))
  let s2 := s1.putCell (addr `M i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some m1Val))
  let s3 := s2.putCell (addr `V i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some v1Val))
  have h1 : Expr.step (adamwFrame R n i.val s) (.assign (.variable `p) (.index `P_in [.atIndex (.ident `i)])) = .ok f1 := by
    rw [Expr.step, eval_vec_at_i f0 R `P_in n i old.parameter rfl rfl rfl hp]; rfl
  have h2 : Expr.step f1 (.assign (.variable `g) (.index `G [.atIndex (.ident `i)])) = .ok f2 := by
    rw [Expr.step, eval_vec_at_i f1 R `G n i g rfl rfl rfl hg]; rfl
  have h3 : Expr.step f2 (.assign (.variable `m) (.index `M [.atIndex (.ident `i)])) = .ok f3 := by
    rw [Expr.step, eval_vec_at_i f2 R `M n i old.first rfl rfl rfl hm]; rfl
  have h4 : Expr.step f3 (.assign (.variable `v) (.index `V [.atIndex (.ident `i)])) = .ok f4 := by
    rw [Expr.step, eval_vec_at_i f3 R `V n i old.second rfl rfl rfl hv]; rfl
  have h5 : Expr.step f4 (.assign (.variable `m1) (m1Expr `g)) = .ok f5 := by
    rw [Expr.step, eval_m1Expr f4 R `g o.beta1 old.first g rfl rfl hb1 rfl rfl]; rfl
  have h6 : Expr.step f5 (.assign (.variable `v1) (v1Expr `g)) = .ok f6 := by
    rw [Expr.step, eval_v1Expr f5 R `g o.beta2 old.second g rfl rfl hb2 rfl rfl]; rfl
  have h7 : Expr.step f6 (.assign (.variable `p1) adamwP1Expr) = .ok f7 := by
    rw [Expr.step, eval_adamwP1Expr f6 R o.lr (groupDecay o rank) (1 - o.beta1 ^ step)
      (1 - o.beta2 ^ step) o.eps old.parameter m1Val v1Val rfl rfl hlr hdec hc1 hc2 heps rfl rfl rfl]
    rfl
  have h8 : Expr.step f7 (.assign (.index `P [.atIndex (.ident `i)]) (.ident `p1)) =
      .ok { f7 with memory := s1 } := by
    rw [Expr.step, Expr.eval]
    exact assign_vec_at_i f7 R `P n i p1Val rfl rfl rfl
  have h9 : Expr.step { f7 with memory := s1 }
      (.assign (.index `M [.atIndex (.ident `i)]) (.ident `m1)) =
      .ok { f7 with memory := s2 } := by
    rw [Expr.step, Expr.eval]
    exact assign_vec_at_i { f7 with memory := s1 } R `M n i m1Val rfl rfl rfl
  have h10 : Expr.step { f7 with memory := s2 }
      (.assign (.index `V [.atIndex (.ident `i)]) (.ident `v1)) =
      .ok { f7 with memory := s3 } := by
    rw [Expr.step, Expr.eval]
    exact assign_vec_at_i { f7 with memory := s2 } R `V n i v1Val rfl rfl rfl
  rw [h1]; simp only [Bind.bind, Except.bind]
  rw [h2]; dsimp only
  rw [h3]; dsimp only
  rw [h4]; dsimp only
  rw [h5]; dsimp only
  rw [h6]; dsimp only
  rw [h7]; dsimp only
  rw [h8]; dsimp only
  rw [h9]; dsimp only
  rw [h10]
  rfl

/-- No-decay group corollary (`rank < 2`): executing `adamwBound n` matches
`Spec.update` with `weightDecay := 0`. -/
theorem adamw_eval_no_decay (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n)
    (o : Options) (step : Nat) {rank : Nat} (hrank : rank < 2) (old : Cell) (g : ℝ)
    (hp : s.cell (addr `P_in i.val) = .of .fp32 (some old.parameter))
    (hg : s.cell (addr `G i.val) = .of .fp32 (some g))
    (hm : s.cell (addr `M i.val) = .of .fp32 (some old.first))
    (hv : s.cell (addr `V i.val) = .of .fp32 (some old.second))
    (hcfg : CfgMatches s o step rank) :
    (adamwBound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (writeCell R s i.val (update { o with weightDecay := 0 } step rank old g)) := by
  rw [adamw_eval R n hn s hr i o step rank old g hp hg hm hv hcfg, no_decay o hrank]

/-! ### Whole-vector, schedule-independent multi-CTA execution -/

/-- Execute `adamwBound n` across an arbitrary list of CTA indices `sched`. -/
def runAdamWSchedule (R : RoundingModel) (n : Nat) (sched : List (Fin n))
    (s : DistState) : Except String DistState :=
  sched.foldlM (fun st j => (adamwBound n).evalFloatThread R ⟨0, [j.val]⟩ 0 st) s

private theorem writeCell_cell_other (R : RoundingModel) (s : DistState) (idx : Nat) (c : Cell)
    (a : Addr) (hp : a ≠ addr `P idx) (hm : a ≠ addr `M idx) (hv : a ≠ addr `V idx) :
    (writeCell R s idx c).cell a = s.cell a := by
  simp only [writeCell, DistState.putCell, Function.update_of_ne hv, Function.update_of_ne hm,
    Function.update_of_ne hp]

private theorem writeCell_cell_P (R : RoundingModel) (s : DistState) (idx : Nat) (c : Cell)
    (hd : RegionDisjoint) :
    (writeCell R s idx c).cell (addr `P idx) =
      Expr.storeCell R (.global 0) .fp32 .fp32 (some c.parameter) := by
  have hPV : addr `P idx ≠ addr `V idx := addr_ne_of_region `P `V hd.PV
  have hPM : addr `P idx ≠ addr `M idx := addr_ne_of_region `P `M hd.PM
  simp only [writeCell, DistState.putCell, Function.update_of_ne hPV, Function.update_of_ne hPM,
    Function.update_self]

private theorem writeCell_cell_M (R : RoundingModel) (s : DistState) (idx : Nat) (c : Cell)
    (hd : RegionDisjoint) :
    (writeCell R s idx c).cell (addr `M idx) =
      Expr.storeCell R (.global 0) .fp32 .fp32 (some c.first) := by
  have hMV : addr `M idx ≠ addr `V idx := addr_ne_of_region `M `V hd.MV
  simp only [writeCell, DistState.putCell, Function.update_of_ne hMV, Function.update_self]

private theorem writeCell_cell_V (R : RoundingModel) (s : DistState) (idx : Nat) (c : Cell) :
    (writeCell R s idx c).cell (addr `V idx) =
      Expr.storeCell R (.global 0) .fp32 .fp32 (some c.second) := by
  simp only [writeCell, DistState.putCell, Function.update_self]

private theorem runAdamWSchedule_aux (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (hd : RegionDisjoint)
    (o : Options) (step rank : Nat) (old : Fin n → Cell) (grad : Fin n → ℝ) :
    ∀ (sched : List (Fin n)) (s : DistState),
      sched.Nodup →
      0 < s.numRanks →
      (∀ j : Fin n, j ∈ sched → s.cell (addr `P_in j.val) = .of .fp32 (some (old j).parameter)) →
      (∀ j : Fin n, j ∈ sched → s.cell (addr `G j.val) = .of .fp32 (some (grad j))) →
      (∀ j : Fin n, j ∈ sched → s.cell (addr `M j.val) = .of .fp32 (some (old j).first)) →
      (∀ j : Fin n, j ∈ sched → s.cell (addr `V j.val) = .of .fp32 (some (old j).second)) →
      CfgMatches s o step rank →
      ∃ sFinal, runAdamWSchedule R n sched s = .ok sFinal ∧
        sFinal.numRanks = s.numRanks ∧
        (∀ j : Fin n, j ∈ sched →
          sFinal.cell (addr `P j.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (some (tensorStep o step rank old grad j).parameter) ∧
          sFinal.cell (addr `M j.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (some (tensorStep o step rank old grad j).first) ∧
          sFinal.cell (addr `V j.val) =
            Expr.storeCell R (.global 0) .fp32 .fp32
              (some (tensorStep o step rank old grad j).second)) ∧
        (∀ a, (∀ j : Fin n, j ∈ sched →
          a ≠ addr `P j.val ∧ a ≠ addr `M j.val ∧ a ≠ addr `V j.val) →
          sFinal.cell a = s.cell a) := by
  intro sched
  induction sched with
  | nil =>
    intro s _ _ _ _ _ _ _
    exact ⟨s, rfl, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl⟩
  | cons k ks ih =>
    intro s hnd hr hp hg hm hv hcfg
    obtain ⟨hkNotMem, hndKs⟩ := List.nodup_cons.mp hnd
    have hstep := adamw_eval R n hn s hr k o step rank (old k) (grad k)
      (hp k List.mem_cons_self) (hg k List.mem_cons_self)
      (hm k List.mem_cons_self) (hv k List.mem_cons_self) hcfg
    let s1 := writeCell R s k.val (update o step rank (old k) (grad k))
    have hr1 : 0 < s1.numRanks := hr
    have hneK : ∀ j : Fin n, j ∈ ks → j.val ≠ k.val := by
      intro j hj heq
      exact hkNotMem (Fin.ext heq ▸ hj)
    have hp1 : ∀ j : Fin n, j ∈ ks → s1.cell (addr `P_in j.val) = .of .fp32 (some (old j).parameter) := by
      intro j hj
      rw [writeCell_cell_other R s k.val _ _
        (addr_ne_of_offset_any (hneK j hj))
        (addr_ne_of_offset_any (hneK j hj))
        (addr_ne_of_offset_any (hneK j hj))]
      exact hp j (List.mem_cons_of_mem k hj)
    have hg1 : ∀ j : Fin n, j ∈ ks → s1.cell (addr `G j.val) = .of .fp32 (some (grad j)) := by
      intro j hj
      rw [writeCell_cell_other R s k.val _ _
        (addr_ne_of_offset_any (hneK j hj))
        (addr_ne_of_offset_any (hneK j hj))
        (addr_ne_of_offset_any (hneK j hj))]
      exact hg j (List.mem_cons_of_mem k hj)
    have hm1 : ∀ j : Fin n, j ∈ ks → s1.cell (addr `M j.val) = .of .fp32 (some (old j).first) := by
      intro j hj
      rw [writeCell_cell_other R s k.val _ _
        (addr_ne_of_offset_any (hneK j hj))
        (addr_ne_of_offset_any (hneK j hj))
        (addr_ne_of_offset_any (hneK j hj))]
      exact hm j (List.mem_cons_of_mem k hj)
    have hv1 : ∀ j : Fin n, j ∈ ks → s1.cell (addr `V j.val) = .of .fp32 (some (old j).second) := by
      intro j hj
      rw [writeCell_cell_other R s k.val _ _
        (addr_ne_of_offset_any (hneK j hj))
        (addr_ne_of_offset_any (hneK j hj))
        (addr_ne_of_offset_any (hneK j hj))]
      exact hv j (List.mem_cons_of_mem k hj)
    have hcfg1 : CfgMatches s1 o step rank := by
      have hcell : ∀ c : Nat, s1.cell (addr `Cfg c) = s.cell (addr `Cfg c) := fun c =>
        writeCell_cell_other R s k.val _ _
          (addr_ne_of_region `Cfg `P hd.CfgP)
          (addr_ne_of_region `Cfg `M hd.CfgM)
          (addr_ne_of_region `Cfg `V hd.CfgV)
      obtain ⟨h0, h1, h2, h3, h4, h5, h6⟩ := hcfg
      exact ⟨by rw [hcell]; exact h0, by rw [hcell]; exact h1, by rw [hcell]; exact h2,
        by rw [hcell]; exact h3, by rw [hcell]; exact h4, by rw [hcell]; exact h5,
        by rw [hcell]; exact h6⟩
    obtain ⟨sFinal, hks, hrank, hout, hframe⟩ := ih s1 hndKs hr1 hp1 hg1 hm1 hv1 hcfg1
    refine ⟨sFinal, ?_, hrank, ?_, ?_⟩
    · unfold runAdamWSchedule at hks ⊢
      simp only [List.foldlM_cons, hstep, Bind.bind, Except.bind]
      exact hks
    · intro j hj
      rcases List.mem_cons.mp hj with rfl | hjk
      · refine ⟨?_, ?_, ?_⟩
        · rw [hframe (addr `P j.val) (fun m hm => ⟨addr_ne_of_offset_any (hneK m hm).symm,
            addr_ne_of_offset_any (hneK m hm).symm, addr_ne_of_offset_any (hneK m hm).symm⟩)]
          exact writeCell_cell_P R s j.val _ hd
        · rw [hframe (addr `M j.val) (fun m hm => ⟨addr_ne_of_offset_any (hneK m hm).symm,
            addr_ne_of_offset_any (hneK m hm).symm, addr_ne_of_offset_any (hneK m hm).symm⟩)]
          exact writeCell_cell_M R s j.val _ hd
        · rw [hframe (addr `V j.val) (fun m hm => ⟨addr_ne_of_offset_any (hneK m hm).symm,
            addr_ne_of_offset_any (hneK m hm).symm, addr_ne_of_offset_any (hneK m hm).symm⟩)]
          exact writeCell_cell_V R s j.val _
      · exact hout j hjk
    · intro a ha
      rw [hframe a (fun m hm => ha m (List.mem_cons_of_mem k hm))]
      obtain ⟨hP, hM, hV⟩ := ha k List.mem_cons_self
      exact writeCell_cell_other R s k.val _ a hP hM hV

/-- **Headline (TileLang, AdamW, whole-grid / arbitrary CTA schedule).**
For any `n ≤ 2^31`, any duplicate-free CTA schedule `sched : List (Fin n)`
covering every index `j : Fin n`, any rounding model `R`, and any state `s`
matching `old`, `grad`, and `CfgMatches s o step rank`, `runAdamWSchedule`
succeeds and writes `tensorStep o step rank old grad j` to `P[j]`, `M[j]`, and
`V[j]` for every `j : Fin n`, preserving every cell outside `P[0..n-1]`,
`M[0..n-1]`, and `V[0..n-1]`. `sched.Nodup` eliminates region-name premises for
`P_in` and `G`; `hd : RegionDisjoint` retains only the six offset-overlapping
pairs (`{P, M, V}` pairwise and `Cfg` vs `{P, M, V}`), checked by `#guard`. -/
theorem adamw_grid_schedule (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (hd : RegionDisjoint)
    (sched : List (Fin n)) (hnd : sched.Nodup) (hcover : ∀ j : Fin n, j ∈ sched)
    (s : DistState) (hr : 0 < s.numRanks)
    (o : Options) (step rank : Nat) (old : Fin n → Cell) (grad : Fin n → ℝ)
    (hp : ∀ j : Fin n, s.cell (addr `P_in j.val) = .of .fp32 (some (old j).parameter))
    (hg : ∀ j : Fin n, s.cell (addr `G j.val) = .of .fp32 (some (grad j)))
    (hm : ∀ j : Fin n, s.cell (addr `M j.val) = .of .fp32 (some (old j).first))
    (hv : ∀ j : Fin n, s.cell (addr `V j.val) = .of .fp32 (some (old j).second))
    (hcfg : CfgMatches s o step rank) :
    ∃ sFinal, runAdamWSchedule R n sched s = .ok sFinal ∧
      (∀ j : Fin n,
        sFinal.cell (addr `P j.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (tensorStep o step rank old grad j).parameter) ∧
        sFinal.cell (addr `M j.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (tensorStep o step rank old grad j).first) ∧
        sFinal.cell (addr `V j.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (tensorStep o step rank old grad j).second)) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `P j.val ∧ a ≠ addr `M j.val ∧ a ≠ addr `V j.val) →
        sFinal.cell a = s.cell a) := by
  obtain ⟨sFinal, hrun, _, hout, hframe⟩ :=
    runAdamWSchedule_aux R n hn hd o step rank old grad sched s hnd hr
      (fun j _ => hp j) (fun j _ => hg j) (fun j _ => hm j) (fun j _ => hv j) hcfg
  exact ⟨sFinal, hrun, fun j => hout j (hcover j), fun a ha => hframe a (fun j _ => ha j)⟩

/-- Canonical 1D whole-grid AdamW execution over `0..n-1`. -/
theorem adamw_grid (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (hd : RegionDisjoint)
    (s : DistState) (hr : 0 < s.numRanks)
    (o : Options) (step rank : Nat) (old : Fin n → Cell) (grad : Fin n → ℝ)
    (hp : ∀ j : Fin n, s.cell (addr `P_in j.val) = .of .fp32 (some (old j).parameter))
    (hg : ∀ j : Fin n, s.cell (addr `G j.val) = .of .fp32 (some (grad j)))
    (hm : ∀ j : Fin n, s.cell (addr `M j.val) = .of .fp32 (some (old j).first))
    (hv : ∀ j : Fin n, s.cell (addr `V j.val) = .of .fp32 (some (old j).second))
    (hcfg : CfgMatches s o step rank) :
    ∃ sFinal, runAdamWSchedule R n (List.finRange n) s = .ok sFinal ∧
      (∀ j : Fin n,
        sFinal.cell (addr `P j.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (tensorStep o step rank old grad j).parameter) ∧
        sFinal.cell (addr `M j.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (tensorStep o step rank old grad j).first) ∧
        sFinal.cell (addr `V j.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (tensorStep o step rank old grad j).second)) ∧
      (∀ a, (∀ j : Fin n, a ≠ addr `P j.val ∧ a ≠ addr `M j.val ∧ a ≠ addr `V j.val) →
        sFinal.cell a = s.cell a) :=
  adamw_grid_schedule R n hn hd (List.finRange n) (List.nodup_finRange n)
    List.mem_finRange s hr o step rank old grad hp hg hm hv hcfg

/-! ### Required negative example: coupled L2 decay fails the AdamW specification -/

/-- Exact per-CTA execution of the coupled-L2 TileLang kernel (`coupledL2Bound n`, where
`coupledL2Bound_fastMath n` proves `fastMath = some false`): computes
`coupledL2Update o step rank old g` and writes `P[i]`, `M[i]`, `V[i]`. -/
theorem coupledL2_eval (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n)
    (o : Options) (step rank : Nat) (old : Cell) (g : ℝ)
    (hp : s.cell (addr `P_in i.val) = .of .fp32 (some old.parameter))
    (hg : s.cell (addr `G i.val) = .of .fp32 (some g))
    (hm : s.cell (addr `M i.val) = .of .fp32 (some old.first))
    (hv : s.cell (addr `V i.val) = .of .fp32 (some old.second))
    (hcfg : CfgMatches s o step rank) :
    (coupledL2Bound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s =
      .ok (writeCell R s i.val (coupledL2Update o step rank old g)) := by
  have _ := coupledL2Bound_fastMath n
  obtain ⟨hlr, hdec, hb1, hb2, hc1, hc2, heps⟩ := hcfg
  rw [runCoupledL2Body R n hn s hr i]
  unfold coupledL2Body
  simp only [List.foldlM_cons, List.foldlM_nil]
  let gEffVal : ℝ := g + groupDecay o rank * old.parameter
  let m1Val : ℝ := o.beta1 * old.first + (1 - o.beta1) * gEffVal
  let v1Val : ℝ := o.beta2 * old.second + (1 - o.beta2) * gEffVal ^ 2
  let p1Val : ℝ := old.parameter -
    o.lr * (m1Val / (1 - o.beta1 ^ step)) / (Real.sqrt (v1Val / (1 - o.beta2 ^ step)) + o.eps)
  let f0 := adamwFrame R n i.val s
  let f1 : Expr.Frame := { f0 with names := (`p, .float .fp32 (some old.parameter)) :: f0.names }
  let f2 : Expr.Frame := { f1 with names := (`g_eff, .float .fp32 (some gEffVal)) :: f1.names }
  let f3 : Expr.Frame := { f2 with names := (`m, .float .fp32 (some old.first)) :: f2.names }
  let f4 : Expr.Frame := { f3 with names := (`v, .float .fp32 (some old.second)) :: f3.names }
  let f5 : Expr.Frame := { f4 with names := (`m1, .float .fp32 (some m1Val)) :: f4.names }
  let f6 : Expr.Frame := { f5 with names := (`v1, .float .fp32 (some v1Val)) :: f5.names }
  let f7 : Expr.Frame := { f6 with names := (`p1, .float .fp32 (some p1Val)) :: f6.names }
  let s1 := s.putCell (addr `P i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some p1Val))
  let s2 := s1.putCell (addr `M i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some m1Val))
  let s3 := s2.putCell (addr `V i.val) (Expr.storeCell R (.global 0) .fp32 .fp32 (some v1Val))
  have h1 : Expr.step (adamwFrame R n i.val s) (.assign (.variable `p) (.index `P_in [.atIndex (.ident `i)])) = .ok f1 := by
    rw [Expr.step, eval_vec_at_i f0 R `P_in n i old.parameter rfl rfl rfl hp]; rfl
  have hgeff : Expr.eval f1 gEffExpr = .ok (.float .fp32 (some gEffVal)) := by
    have hgAt := eval_vec_at_i f1 R `G n i g rfl rfl rfl hg
    have hc1At := eval_cfg_at f1 R 1 (by decide) (groupDecay o rank) rfl rfl hdec
    have hmul : Expr.eval f1 (.binary .mul (cfgAt 1) (.ident `p)) =
        .ok (.float .fp32 (some (groupDecay o rank * old.parameter))) := by
      rw [Expr.eval]
      · rw [hc1At, Expr.eval]
        simp only [f1, f0, adamwFrame, Bind.bind, Except.bind, Pure.pure, Except.pure]
        with_unfolding_all rfl
      all_goals intro h; cases h
    unfold gEffExpr
    rw [Expr.eval]
    · rw [hgAt, hmul]
      simp only [f1, f0, adamwFrame, Bind.bind, Except.bind]
      with_unfolding_all rfl
    all_goals intro h; cases h
  have h2 : Expr.step f1 (.assign (.variable `g_eff) gEffExpr) = .ok f2 := by
    rw [Expr.step, hgeff]; rfl
  have h3 : Expr.step f2 (.assign (.variable `m) (.index `M [.atIndex (.ident `i)])) = .ok f3 := by
    rw [Expr.step, eval_vec_at_i f2 R `M n i old.first rfl rfl rfl hm]; rfl
  have h4 : Expr.step f3 (.assign (.variable `v) (.index `V [.atIndex (.ident `i)])) = .ok f4 := by
    rw [Expr.step, eval_vec_at_i f3 R `V n i old.second rfl rfl rfl hv]; rfl
  have h5 : Expr.step f4 (.assign (.variable `m1) (m1Expr `g_eff)) = .ok f5 := by
    rw [Expr.step, eval_m1Expr f4 R `g_eff o.beta1 old.first gEffVal rfl rfl hb1 rfl rfl]; rfl
  have h6 : Expr.step f5 (.assign (.variable `v1) (v1Expr `g_eff)) = .ok f6 := by
    rw [Expr.step, eval_v1Expr f5 R `g_eff o.beta2 old.second gEffVal rfl rfl hb2 rfl rfl]; rfl
  have h7 : Expr.step f6 (.assign (.variable `p1) coupledL2P1Expr) = .ok f7 := by
    rw [Expr.step, eval_coupledL2P1Expr f6 R o.lr (1 - o.beta1 ^ step) (1 - o.beta2 ^ step) o.eps
      old.parameter m1Val v1Val rfl rfl hlr hc1 hc2 heps rfl rfl rfl]
    rfl
  have h8 : Expr.step f7 (.assign (.index `P [.atIndex (.ident `i)]) (.ident `p1)) =
      .ok { f7 with memory := s1 } := by
    rw [Expr.step, Expr.eval]
    exact assign_vec_at_i f7 R `P n i p1Val rfl rfl rfl
  have h9 : Expr.step { f7 with memory := s1 }
      (.assign (.index `M [.atIndex (.ident `i)]) (.ident `m1)) =
      .ok { f7 with memory := s2 } := by
    rw [Expr.step, Expr.eval]
    exact assign_vec_at_i { f7 with memory := s1 } R `M n i m1Val rfl rfl rfl
  have h10 : Expr.step { f7 with memory := s2 }
      (.assign (.index `V [.atIndex (.ident `i)]) (.ident `v1)) =
      .ok { f7 with memory := s3 } := by
    rw [Expr.step, Expr.eval]
    exact assign_vec_at_i { f7 with memory := s2 } R `V n i v1Val rfl rfl rfl
  rw [h1]; simp only [Bind.bind, Except.bind]
  rw [h2]; dsimp only
  rw [h3]; dsimp only
  rw [h4]; dsimp only
  rw [h5]; dsimp only
  rw [h6]; dsimp only
  rw [h7]; dsimp only
  rw [h8]; dsimp only
  rw [h9]; dsimp only
  rw [h10]
  rfl

/-- **Symbolic negative control (first moment):** for any decayed parameter group
(`2 ≤ rank`) with `beta1 ≠ 1`, `weightDecay ≠ 0`, and `old.parameter ≠ 0`,
coupled L2 decay strictly contaminates the first moment `m1` relative to
`Spec.update` (and hence `coupledL2Update ≠ update`). -/
theorem coupledL2_first_ne_adamw (o : Options) (step : Nat) {rank : Nat} (hrank : 2 ≤ rank)
    (old : Cell) (g : ℝ)
    (hb1 : o.beta1 ≠ 1) (hwd : o.weightDecay ≠ 0) (hp : old.parameter ≠ 0) :
    (coupledL2Update o step rank old g).first ≠ (update o step rank old g).first ∧
    coupledL2Update o step rank old g ≠ update o step rank old g := by
  have hfirst : (coupledL2Update o step rank old g).first ≠ (update o step rank old g).first := by
    intro heq
    simp only [coupledL2Update, update, groupDecay, hrank, ↓reduceIte] at heq
    have hdiff : (1 - o.beta1) * (o.weightDecay * old.parameter) = 0 := by linarith
    have h1mb1 : 1 - o.beta1 ≠ 0 := sub_ne_zero.mpr hb1.symm
    exact mul_ne_zero h1mb1 (mul_ne_zero hwd hp) hdiff
  exact ⟨hfirst, fun heq => hfirst (congrArg Cell.first heq)⟩

/-- **Symbolic negative control (second moment):** for any decayed parameter group
(`2 ≤ rank`) with `beta2 ≠ 1`, `weightDecay ≠ 0`, `old.parameter ≠ 0`, and
`2 * g + weightDecay * old.parameter ≠ 0`, coupled L2 decay strictly contaminates
the second moment `v1` relative to `Spec.update`. -/
theorem coupledL2_second_ne_adamw (o : Options) (step : Nat) {rank : Nat} (hrank : 2 ≤ rank)
    (old : Cell) (g : ℝ)
    (hb2 : o.beta2 ≠ 1) (hwd : o.weightDecay ≠ 0) (hp : old.parameter ≠ 0)
    (hsum : 2 * g + o.weightDecay * old.parameter ≠ 0) :
    (coupledL2Update o step rank old g).second ≠ (update o step rank old g).second := by
  intro heq
  simp only [coupledL2Update, update, groupDecay, hrank, ↓reduceIte] at heq
  have hdiff : (1 - o.beta2) * (o.weightDecay * old.parameter) *
      (2 * g + o.weightDecay * old.parameter) = 0 := by linarith
  have h1mb2 : 1 - o.beta2 ≠ 0 := sub_ne_zero.mpr hb2.symm
  exact mul_ne_zero (mul_ne_zero h1mb2 (mul_ne_zero hwd hp)) hsum hdiff

/-- **Symbolic negative control (parameter):** even on the parameter update alone,
for any decayed group (`2 ≤ rank`) with `lr > 0`, `weightDecay > 0`, `p > 0`,
`beta1 ≠ 1`, `beta2 ≠ 1`, `eps ≥ 0`, and `weightDecay * p + eps ≠ 1` at `step = 1`
from zero moments and zero gradient, coupled L2 decay yields a strictly different
parameter than decoupled AdamW (`Spec.update`). -/
theorem coupledL2_param_ne_adamw (o : Options) {rank : Nat} (hrank : 2 ≤ rank)
    (p : ℝ) (hlr : 0 < o.lr) (hwd : 0 < o.weightDecay) (hp : 0 < p)
    (hb1 : o.beta1 ≠ 1) (hb2 : o.beta2 ≠ 1) (heps : 0 ≤ o.eps)
    (hscale : o.weightDecay * p + o.eps ≠ 1) :
    (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).parameter ≠
      (update o 1 rank ⟨p, 0, 0⟩ 0).parameter := by
  have h1mb1 : 1 - o.beta1 ≠ 0 := sub_ne_zero.mpr hb1.symm
  have h1mb2 : 1 - o.beta2 ≠ 0 := sub_ne_zero.mpr hb2.symm
  have hwp_pos : 0 < o.weightDecay * p := mul_pos hwd hp
  have hden_pos : 0 < o.weightDecay * p + o.eps := by linarith
  have hden_ne : o.weightDecay * p + o.eps ≠ 0 := hden_pos.ne'
  have hsqrt : Real.sqrt ((1 - o.beta2) * (o.weightDecay * p) ^ 2 / (1 - o.beta2)) =
      o.weightDecay * p := by
    rw [mul_div_cancel_left₀ _ h1mb2, Real.sqrt_sq hwp_pos.le]
  have hmHat : (1 - o.beta1) * (o.weightDecay * p) / (1 - o.beta1) = o.weightDecay * p :=
    mul_div_cancel_left₀ _ h1mb1
  intro heq
  simp only [coupledL2Update, update, groupDecay, hrank, ↓reduceIte, pow_one, mul_zero,
    zero_add, zero_pow (by decide : 2 ≠ 0), zero_div, sub_zero, hsqrt, hmHat] at heq
  have hcancel : o.lr * (o.weightDecay * p) / (o.weightDecay * p + o.eps) =
      o.lr * (o.weightDecay * p) := by linarith
  have hmul : o.lr * (o.weightDecay * p) =
      o.lr * (o.weightDecay * p) * (o.weightDecay * p + o.eps) := by
    exact (div_eq_iff hden_ne).mp hcancel
  have hprod_ne : o.lr * (o.weightDecay * p) ≠ 0 := (mul_pos hlr hwp_pos).ne'
  have h1 : (1 : ℝ) = o.weightDecay * p + o.eps := by
    apply mul_left_cancel₀ hprod_ne
    linarith
  exact hscale h1.symm

/-- **Pre-store negative control (every `RoundingModel R`):** before any lossy
global store, the coupled-L2 kernel's expressions (`m1Expr `g_eff` and
`coupledL2P1Expr`) evaluate to values strictly different from `Spec.update`
under the decoupled-vs-coupled separation premises. -/
theorem coupledL2_preStore_eval_fails_spec (R : RoundingModel)
    (s : DistState) (o : Options) {rank : Nat} (hrank : 2 ≤ rank) (p : ℝ)
    (hlr : 0 < o.lr) (hwd : 0 < o.weightDecay) (hp : 0 < p)
    (hb1 : o.beta1 ≠ 1) (hb2 : o.beta2 ≠ 1) (heps : 0 ≤ o.eps)
    (hscale : o.weightDecay * p + o.eps ≠ 1)
    (hcfg : CfgMatches s o 1 rank) :
    let old : Cell := ⟨p, 0, 0⟩
    let l2 := coupledL2Update o 1 rank old 0
    let aw := update o 1 rank old 0
    let fBase := adamwFrame R 1 0 s
    let fM : Expr.Frame :=
      { fBase with
        names := [(`v, .float .fp32 (some 0)), (`m, .float .fp32 (some 0)),
          (`g_eff, .float .fp32 (some (groupDecay o rank * p))),
          (`p, .float .fp32 (some p))] ++ fBase.names }
    let fP : Expr.Frame :=
      { fM with
        names := [(`v1, .float .fp32 (some l2.second)),
          (`m1, .float .fp32 (some l2.first))] ++ fM.names }
    Expr.eval fM (m1Expr `g_eff) = .ok (.float .fp32 (some l2.first)) ∧
    Expr.eval fP coupledL2P1Expr = .ok (.float .fp32 (some l2.parameter)) ∧
    l2.first ≠ aw.first ∧
    l2.parameter ≠ aw.parameter := by
  obtain ⟨hlrC, _, hb1C, _, hc1C, hc2C, hepsC⟩ := hcfg
  dsimp only
  have hmEval : Expr.eval
      { adamwFrame R 1 0 s with
        names := [(`v, Expr.Scalar.float .fp32 (some 0)), (`m, Expr.Scalar.float .fp32 (some 0)),
          (`g_eff, Expr.Scalar.float .fp32 (some (groupDecay o rank * p))),
          (`p, Expr.Scalar.float .fp32 (some p))] ++ (adamwFrame R 1 0 s).names }
      (m1Expr `g_eff) =
      .ok (.float .fp32 (some (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).first)) := by
    have h := eval_m1Expr
      { adamwFrame R 1 0 s with
        names := [(`v, Expr.Scalar.float .fp32 (some 0)), (`m, Expr.Scalar.float .fp32 (some 0)),
          (`g_eff, Expr.Scalar.float .fp32 (some (groupDecay o rank * p))),
          (`p, Expr.Scalar.float .fp32 (some p))] ++ (adamwFrame R 1 0 s).names }
      R `g_eff o.beta1 0 (groupDecay o rank * p) rfl rfl hb1C rfl rfl
    simpa [coupledL2Update] using h
  have hpEval : Expr.eval
      { { adamwFrame R 1 0 s with
          names := [(`v, Expr.Scalar.float .fp32 (some 0)), (`m, Expr.Scalar.float .fp32 (some 0)),
            (`g_eff, Expr.Scalar.float .fp32 (some (groupDecay o rank * p))),
            (`p, Expr.Scalar.float .fp32 (some p))] ++ (adamwFrame R 1 0 s).names } with
        names := [(`v1, Expr.Scalar.float .fp32 (some (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).second)),
          (`m1, Expr.Scalar.float .fp32 (some (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).first))] ++
          ([(`v, Expr.Scalar.float .fp32 (some 0)), (`m, Expr.Scalar.float .fp32 (some 0)),
            (`g_eff, Expr.Scalar.float .fp32 (some (groupDecay o rank * p))),
            (`p, Expr.Scalar.float .fp32 (some p))] ++ (adamwFrame R 1 0 s).names) }
      coupledL2P1Expr =
      .ok (.float .fp32 (some (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).parameter)) := by
    have h := eval_coupledL2P1Expr
      { { adamwFrame R 1 0 s with
          names := [(`v, Expr.Scalar.float .fp32 (some 0)), (`m, Expr.Scalar.float .fp32 (some 0)),
            (`g_eff, Expr.Scalar.float .fp32 (some (groupDecay o rank * p))),
            (`p, Expr.Scalar.float .fp32 (some p))] ++ (adamwFrame R 1 0 s).names } with
        names := [(`v1, Expr.Scalar.float .fp32 (some (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).second)),
          (`m1, Expr.Scalar.float .fp32 (some (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).first))] ++
          ([(`v, Expr.Scalar.float .fp32 (some 0)), (`m, Expr.Scalar.float .fp32 (some 0)),
            (`g_eff, Expr.Scalar.float .fp32 (some (groupDecay o rank * p))),
            (`p, Expr.Scalar.float .fp32 (some p))] ++ (adamwFrame R 1 0 s).names) }
      R o.lr (1 - o.beta1 ^ 1) (1 - o.beta2 ^ 1) o.eps p
      (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).first
      (coupledL2Update o 1 rank ⟨p, 0, 0⟩ 0).second
      rfl rfl hlrC hc1C hc2C hepsC rfl rfl rfl
    simpa [coupledL2Update] using h
  exact ⟨hmEval, hpEval,
    (coupledL2_first_ne_adamw o 1 hrank ⟨p, 0, 0⟩ 0 hb1 hwd.ne' hp.ne').1,
    coupledL2_param_ne_adamw o hrank p hlr hwd hp hb1 hb2 heps hscale⟩

private theorem memCell_fp32_ne {x y : ℝ} (h : x ≠ y) :
    MemCell.of .fp32 (some x) ≠ MemCell.of .fp32 (some y) := by
  intro heq
  simp only [MemCell.of, Sigma.mk.inj_iff, heq_eq_eq, true_and] at heq
  exact h (Option.some_injective _ heq)

/-- **End-to-end kernel negative theorem (`evalFloatThread`):** directly executing
`(coupledL2Bound n).evalFloatThread` on any state satisfying the coupled-vs-decoupled
separation premises succeeds, and its stored `P[i]`, `M[i]`, and `V[i]` cells
strictly fail to satisfy the `Spec.update` AdamW specification whenever `R.round .fp32`
preserves those inequalities (in particular for `RoundingModel.triv` or any rounding
model exact on those values). -/
theorem coupledL2_eval_fails_spec (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (hd : RegionDisjoint)
    (s : DistState) (hr : 0 < s.numRanks) (i : Fin n)
    (o : Options) (step rank : Nat) (old : Cell) (g : ℝ)
    (hp : s.cell (addr `P_in i.val) = .of .fp32 (some old.parameter))
    (hg : s.cell (addr `G i.val) = .of .fp32 (some g))
    (hm : s.cell (addr `M i.val) = .of .fp32 (some old.first))
    (hv : s.cell (addr `V i.val) = .of .fp32 (some old.second))
    (hcfg : CfgMatches s o step rank)
    (hsepP : R.round .fp32 (coupledL2Update o step rank old g).parameter ≠
      R.round .fp32 (update o step rank old g).parameter)
    (hsepM : R.round .fp32 (coupledL2Update o step rank old g).first ≠
      R.round .fp32 (update o step rank old g).first)
    (hsepV : R.round .fp32 (coupledL2Update o step rank old g).second ≠
      R.round .fp32 (update o step rank old g).second) :
    ∃ sFinal, (coupledL2Bound n).evalFloatThread R ⟨0, [i.val]⟩ 0 s = .ok sFinal ∧
      sFinal.cell (addr `P i.val) ≠
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (update o step rank old g).parameter) ∧
      sFinal.cell (addr `M i.val) ≠
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (update o step rank old g).first) ∧
      sFinal.cell (addr `V i.val) ≠
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (update o step rank old g).second) := by
  have heval := coupledL2_eval R n hn s hr i o step rank old g hp hg hm hv hcfg
  refine ⟨writeCell R s i.val (coupledL2Update o step rank old g), heval, ?_, ?_, ?_⟩
  · rw [writeCell_cell_P R s i.val _ hd]
    exact memCell_fp32_ne hsepP
  · rw [writeCell_cell_M R s i.val _ hd]
    exact memCell_fp32_ne hsepM
  · rw [writeCell_cell_V R s i.val _]
    exact memCell_fp32_ne hsepV

#axiomsClean adamwKernel_bind
#axiomsClean coupledL2Kernel_bind
#axiomsClean adamwBound_accepted
#axiomsClean coupledL2Bound_accepted
#axiomsClean adamwBound_fastMath
#axiomsClean coupledL2Bound_fastMath
#axiomsClean adamw_eval
#axiomsClean adamw_eval_no_decay
#axiomsClean adamw_grid_schedule
#axiomsClean adamw_grid
#axiomsClean coupledL2_eval
#axiomsClean coupledL2_first_ne_adamw
#axiomsClean coupledL2_second_ne_adamw
#axiomsClean coupledL2_param_ne_adamw
#axiomsClean coupledL2_preStore_eval_fails_spec
#axiomsClean coupledL2_eval_fails_spec

#print_trust_assumptions adamw_eval
#print_trust_assumptions adamw_eval_no_decay
#print_trust_assumptions adamw_grid_schedule
#print_trust_assumptions adamw_grid
#print_trust_assumptions coupledL2_eval
#print_trust_assumptions coupledL2_first_ne_adamw
#print_trust_assumptions coupledL2_second_ne_adamw
#print_trust_assumptions coupledL2_param_ne_adamw
#print_trust_assumptions coupledL2_preStore_eval_fails_spec
#print_trust_assumptions coupledL2_eval_fails_spec

end
end VeriTile.Bench.NanoGPT.AdamW.TileLang
