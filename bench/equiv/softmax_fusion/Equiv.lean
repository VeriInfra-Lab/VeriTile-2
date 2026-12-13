import bench.equiv.softmax_fusion.Frames
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Whole-Grid Softmax Fusion Equivalence and Negative Control (V3.1 / #249)

Proves the whole-grid equivalence between the four-pass unfused softmax pipeline
(`maxKernel` → `expKernel` → `sumKernel` → `divKernel`) and the single-pass fused
stable softmax kernel (`fusedKernel`) over every legal block order of `rowGrid M`
for an arbitrary `RoundingModel R`:

1. `fourPassStaged_gridEquiv_fused` and `four_pass_equiv_fused`:
   All-orders totality, block independence, whole-grid `GridEquiv` (via
   `GridEquiv.of_tiles`), and exact equivalence of `FourPassOutput` and `GridOutput`
   for every `R : RoundingModel`, `M : Nat`, `0 < B`, and initial state `s`.
2. `fused_equiv_softmaxStable_and_onlineSoftmax`:
   At `R = .triv`, `fusedKernel` and the four-pass pipeline agree cell-for-cell over
   all legal block orders with the reused `SoftmaxStable` and `OnlineSoftmax` kernels.
3. `concrete_two_row_softmax_readback`:
   Non-vacuous concrete 2-row (`M = 2, B = 2`) readback producing exact softmax
   entries `(1/2, 1/2)` and `(1/4, 3/4)` under both `RoundingModel.triv` and the
   monotone/odd/grid-nested FP16 overflow model `fp16OverflowModel`.
4. `fused_no_max_not_equiv_under_overflow` and `fused_no_max_equiv_at_triv`:
   Negative example showing that omitting max subtraction (`fusedNoMaxKernel`)
   remains equivalent at `R = .triv` (by `TiledSoftmax.naive_eq_stable`), yet fails
   equivalence against both `fusedKernel` and the four-pass pipeline under
   `fp16OverflowModel` on concrete input row `[17, 16]` where unshifted `exp`
   saturates at `65504`.
-/

namespace VeriTile.Bench.Equiv.SoftmaxFusion

open VeriTile.Triton
open VeriTile.Triton.TiledSoftmax
open VeriTile.Equiv

noncomputable section

/-! ## Four-pass whole-grid output relation -/

/-- Whole-grid output of four sequential kernel launches (`k1` → `k2` → `k3` → `k4`)
on `g`, each executed in any legal `BlockOrder (.grid g)` with memory threaded
from each launch to the next. -/
def FourPassOutput (R : RoundingModel) (k1 k2 k3 k4 : AlgKernel) (g : Grid)
    (s : BlockState) (observe : Memory → O) (out : O) : Prop :=
  ∃ (o1 o2 o3 o4 : BlockOrder (.grid g)) (s1 s2 s3 s4 : BlockState),
    runPartition R k1 o1 s = some s1 ∧
    runPartition R k2 o2 { s with mem := s1.mem } = some s2 ∧
    runPartition R k3 o3 { s with mem := s2.mem } = some s3 ∧
    runPartition R k4 o4 { s with mem := s3.mem } = some s4 ∧
    observe s4.mem = out

/-- Expected observed output table of rounded max-subtracted softmax on `rowGrid M`. -/
def expectedStableRows (R : RoundingModel) (xReg : RegionName) (M : Nat) {B : Nat}
    (hB : 0 < B) (mem : Memory) : Fin M → Fin B → MemCell :=
  fun r c => MemCell.real (roundedStableSoftmaxRow R hB (readRowReal mem xReg r.val B) c)

/-- Expected observed output table of rounded unshifted softmax on `rowGrid M`. -/
def expectedNoMaxRows (R : RoundingModel) (xReg : RegionName) (M B : Nat)
    (mem : Memory) : Fin M → Fin B → MemCell :=
  fun r c => MemCell.real (roundedNoMaxSoftmaxRow R (readRowReal mem xReg r.val B) c)

/-- `observeRows` depends only on the cells in `allRowCells yReg M B`. -/
theorem observeRows_depends_only (yReg : RegionName) (M B : Nat) (m t : Memory)
    (h : ∀ r n, (r, n) ∈ allRowCells yReg M B → m r n = t r n) :
    observeRows yReg M B m = observeRows yReg M B t := by
  funext r c
  exact h yReg (r.val * B + c.val) ⟨rfl, r, c, rfl⟩

/-! ## All-orders totality for every kernel in the benchmark -/

theorem maxAlg_allOrders (R : RoundingModel) (xReg mReg : RegionName) (M : Nat)
    {B : Nat} (hB : 0 < B) (s : BlockState) :
    AllOrdersSucceed R (maxAlg xReg mReg B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total R _ _ s fun t =>
    let ⟨f, hf, _, _⟩ := maxAlg_execR R xReg mReg hB t; ⟨f, hf⟩

theorem expAlg_allOrders (R : RoundingModel) (xReg mReg eReg : RegionName) (M B : Nat)
    (s : BlockState) :
    AllOrdersSucceed R (expAlg xReg mReg eReg B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total R _ _ s fun t =>
    let ⟨f, hf, _, _⟩ := expAlg_execR R xReg mReg eReg B t; ⟨f, hf⟩

theorem sumAlg_allOrders (R : RoundingModel) (eReg sReg : RegionName) (M B : Nat)
    (s : BlockState) :
    AllOrdersSucceed R (sumAlg eReg sReg B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total R _ _ s fun t =>
    let ⟨f, hf, _, _⟩ := sumAlg_execR R eReg sReg B t; ⟨f, hf⟩

theorem divAlg_allOrders (R : RoundingModel) (eReg sReg yReg : RegionName) (M B : Nat)
    (s : BlockState) :
    AllOrdersSucceed R (divAlg eReg sReg yReg B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total R _ _ s fun t =>
    let ⟨f, hf, _, _⟩ := divAlg_execR R eReg sReg yReg B t; ⟨f, hf⟩

theorem fusedAlg_allOrders (R : RoundingModel) (xReg yReg : RegionName) (M : Nat)
    {B : Nat} (hB : 0 < B) (s : BlockState) :
    AllOrdersSucceed R (fusedAlg xReg yReg B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total R _ _ s fun t =>
    let ⟨f, hf, _, _⟩ := fusedAlg_execR R xReg yReg hB t; ⟨f, hf⟩

theorem fusedNoMaxAlg_allOrders (R : RoundingModel) (xReg yReg : RegionName) (M B : Nat)
    (s : BlockState) :
    AllOrdersSucceed R (fusedNoMaxAlg xReg yReg B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total R _ _ s fun t =>
    let ⟨f, hf, _, _⟩ := fusedNoMaxAlg_execR R xReg yReg B t; ⟨f, hf⟩

theorem fourPassStagedAlg_allOrders (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    AllOrdersSucceed R (fourPassStagedAlg "x" "m" "e" "s" "y" B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total R _ _ s fun t =>
    let ⟨f, hf, _, _⟩ := fourPassStagedAlg_execR R "x" "m" "e" "s" "y" hB t; ⟨f, hf⟩

theorem reusedBatchStableAlg_allOrders (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    AllOrdersSucceed .triv (reusedBatchStableAlg "x" "y" B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total .triv _ _ s fun t =>
    let ⟨f, hf, _⟩ := reusedBatchStable_execR_triv hB t; ⟨f, hf⟩

theorem reusedOnlineSoftmaxAlg_allOrders (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    AllOrdersSucceed .triv (reusedOnlineSoftmaxAlg "x" "y" B) (.grid (rowGrid M)) s :=
  allOrdersSucceed_of_total .triv _ _ s fun t =>
    let ⟨f, hf, _⟩ := reusedOnlineSoftmax_execR_triv hB t; ⟨f, hf⟩

/-! ## Deterministic observed-output characterization -/

/-- Any legal execution of `fusedAlg` on `rowGrid M` produces `expectedStableRows`. -/
theorem fusedAlg_runPartition_observe (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) (o : BlockOrder (.grid (rowGrid M))) {f : BlockState}
    (hf : runPartition R (fusedAlg "x" "y" B) o s = some f) :
    observeRows "y" M B f.mem = expectedStableRows R "x" M hB s.mem := by
  have hfc := (fusedFrame R "x" "y" M hB s).final_cells
    (fusedFrame_independent R (by decide : ("y" : RegionName) ≠ "x") M hB s) o hf
  funext r c
  let i : GridIndex (rowGrid M) := rowIdx r
  obtain ⟨fb, hfb, hval⟩ := hfc.2 i
  obtain ⟨fb', hfb', hmem, _⟩ := fusedAlg_execR R "x" "y" hB (s.withGridIndex i)
  have hEq : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
  subst hEq
  have hw : (("y" : RegionName), r.val * B + c.val) ∈ (fusedFrame R "x" "y" M hB s).writes i := by
    exact ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩
  have hcell := hval "y" (r.val * B + c.val) hw
  rw [observeRows, hcell, hmem]
  simp [fusedStep, withGridIndex_pids_zero, i, rowPid_rowIdx, expectedStableRows, wrRowReal_at]

/-- `GridOutput` of `fusedAlg` is uniquely `expectedStableRows`. -/
theorem fusedAlg_gridOutput_iff (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) (out : Fin M → Fin B → MemCell) :
    GridOutput R (fusedAlg "x" "y" B) (.grid (rowGrid M)) s (observeRows "y" M B) out ↔
      out = expectedStableRows R "x" M hB s.mem := by
  constructor
  · rintro ⟨o, f, hf, rfl⟩
    exact fusedAlg_runPartition_observe R M hB s o hf
  · rintro rfl
    obtain ⟨f, hf⟩ := fusedAlg_allOrders R "x" "y" M hB s (BlockOrder.canonical (rowGrid M))
    exact ⟨BlockOrder.canonical (rowGrid M), f, hf,
      fusedAlg_runPartition_observe R M hB s _ hf⟩

/-- Any legal execution of `fusedNoMaxAlg` on `rowGrid M` produces `expectedNoMaxRows`. -/
theorem fusedNoMaxAlg_runPartition_observe (R : RoundingModel) (M B : Nat)
    (s : BlockState) (o : BlockOrder (.grid (rowGrid M))) {f : BlockState}
    (hf : runPartition R (fusedNoMaxAlg "x" "y" B) o s = some f) :
    observeRows "y" M B f.mem = expectedNoMaxRows R "x" M B s.mem := by
  have hfc := (fusedNoMaxFrame R "x" "y" M B s).final_cells
    (fusedNoMaxFrame_independent R (by decide : ("y" : RegionName) ≠ "x") M B s) o hf
  funext r c
  let i : GridIndex (rowGrid M) := rowIdx r
  obtain ⟨fb, hfb, hval⟩ := hfc.2 i
  obtain ⟨fb', hfb', hmem, _⟩ := fusedNoMaxAlg_execR R "x" "y" B (s.withGridIndex i)
  have hEq : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
  subst hEq
  have hw : (("y" : RegionName), r.val * B + c.val) ∈ (fusedNoMaxFrame R "x" "y" M B s).writes i := by
    exact ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩
  have hcell := hval "y" (r.val * B + c.val) hw
  rw [observeRows, hcell, hmem]
  simp [fusedNoMaxStep, withGridIndex_pids_zero, i, rowPid_rowIdx, expectedNoMaxRows, wrRowReal_at]

/-- `GridOutput` of `fusedNoMaxAlg` is uniquely `expectedNoMaxRows`. -/
theorem fusedNoMaxAlg_gridOutput_iff (R : RoundingModel) (M B : Nat)
    (s : BlockState) (out : Fin M → Fin B → MemCell) :
    GridOutput R (fusedNoMaxAlg "x" "y" B) (.grid (rowGrid M)) s (observeRows "y" M B) out ↔
      out = expectedNoMaxRows R "x" M B s.mem := by
  constructor
  · rintro ⟨o, f, hf, rfl⟩
    exact fusedNoMaxAlg_runPartition_observe R M B s o hf
  · rintro rfl
    obtain ⟨f, hf⟩ := fusedNoMaxAlg_allOrders R "x" "y" M B s (BlockOrder.canonical (rowGrid M))
    exact ⟨BlockOrder.canonical (rowGrid M), f, hf,
      fusedNoMaxAlg_runPartition_observe R M B s _ hf⟩

/-- Any legal execution of the 4-pass pipeline on `rowGrid M` produces `expectedStableRows`. -/
theorem fourPass_runPartition_observe (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) (o1 o2 o3 o4 : BlockOrder (.grid (rowGrid M)))
    {s1 s2 s3 s4 : BlockState}
    (h1 : runPartition R (maxAlg "x" "m" B) o1 s = some s1)
    (h2 : runPartition R (expAlg "x" "m" "e" B) o2 { s with mem := s1.mem } = some s2)
    (h3 : runPartition R (sumAlg "e" "s" B) o3 { s with mem := s2.mem } = some s3)
    (h4 : runPartition R (divAlg "e" "s" "y" B) o4 { s with mem := s3.mem } = some s4) :
    observeRows "y" M B s4.mem = expectedStableRows R "x" M hB s.mem := by
  have hxm : ("x" : RegionName) ≠ "m" := by decide
  have hmx : ("m" : RegionName) ≠ "x" := by decide
  have hex : ("e" : RegionName) ≠ "x" := by decide
  have hem : ("e" : RegionName) ≠ "m" := by decide
  have hes : ("e" : RegionName) ≠ "s" := by decide
  have hse : ("s" : RegionName) ≠ "e" := by decide
  have hye : ("y" : RegionName) ≠ "e" := by decide
  have hys : ("y" : RegionName) ≠ "s" := by decide
  have hf1 := (maxFrame R "x" "m" M hB s).final_cells
    (maxFrame_independent R hmx M hB s) o1 h1
  have hf2 := (expFrame R "x" "m" "e" M B { s with mem := s1.mem }).final_cells
    (expFrame_independent R hex hem M B { s with mem := s1.mem }) o2 h2
  have hf3 := (sumFrame R "e" "s" M B { s with mem := s2.mem }).final_cells
    (sumFrame_independent R hse M B { s with mem := s2.mem }) o3 h3
  have hf4 := (divFrame R "e" "s" "y" M B { s with mem := s3.mem }).final_cells
    (divFrame_independent R hye hys M B { s with mem := s3.mem }) o4 h4
  -- Pass 1 preserves `x` and stores per-row max in `m`.
  have hx1 : ∀ r : Fin M, readRowReal s1.mem "x" r.val B = readRowReal s.mem "x" r.val B := by
    intro r; funext k
    have hcell : s1.mem "x" (r.val * B + k.val) = s.mem "x" (r.val * B + k.val) :=
      hf1.1 "x" (r.val * B + k.val) (fun i hi => by
        simp only [maxFrame, scalarCell, Set.mem_singleton_iff, Prod.mk.injEq] at hi
        exact hxm hi.1)
    simp [readRowReal, rdReal, hcell]
  have hm1 : ∀ r : Fin M, rdReal s1.mem "m" r.val =
      tileMax hB (readRowReal s.mem "x" r.val B) := by
    intro r
    let i := rowIdx r
    obtain ⟨fb, hfb, hval⟩ := hf1.2 i
    obtain ⟨fb', hfb', hmem, _⟩ := maxAlg_execR R "x" "m" hB (s.withGridIndex i)
    have hEq : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
    subst hEq
    have hw : (("m" : RegionName), r.val) ∈ (maxFrame R "x" "m" M hB s).writes i := by
      simp [maxFrame, scalarCell, i, rowPid_rowIdx]
    have hcell := hval "m" r.val hw
    simp [rdReal, hcell, hmem, maxStep, wrReal, withGridIndex_pids_zero, i, rowPid_rowIdx]
  -- Pass 2 stores rounded shifted exponentials in `e`.
  have he2 : ∀ r : Fin M, readRowFp16 s2.mem "e" r.val B =
      fun k => R.round .fp16 (Real.exp (readRowReal s.mem "x" r.val B k -
        tileMax hB (readRowReal s.mem "x" r.val B))) := by
    intro r; funext k
    let i := rowIdx r
    obtain ⟨fb, hfb, hval⟩ := hf2.2 i
    obtain ⟨fb', hfb', hmem, _⟩ := expAlg_execR R "x" "m" "e" B ({ s with mem := s1.mem }.withGridIndex i)
    have hEq : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
    subst hEq
    have hw : (("e" : RegionName), r.val * B + k.val) ∈
        (expFrame R "x" "m" "e" M B { s with mem := s1.mem }).writes i :=
      ⟨rfl, k, by simp [i, rowPid_rowIdx]⟩
    have hcell := hval "e" (r.val * B + k.val) hw
    simp [readRowFp16, rdFp16, hcell, hmem, expStep, wrRowFp16_at, withGridIndex_pids_zero,
      i, rowPid_rowIdx, hx1, hm1, FloatDType.ofReal]
  -- Pass 3 preserves `e` and stores per-row sum of exponentials in `s`.
  have he3 : ∀ r : Fin M, readRowFp16 s3.mem "e" r.val B = readRowFp16 s2.mem "e" r.val B := by
    intro r; funext k
    have hcell : s3.mem "e" (r.val * B + k.val) = s2.mem "e" (r.val * B + k.val) :=
      hf3.1 "e" (r.val * B + k.val) (fun i hi => by
        simp only [sumFrame, scalarCell, Set.mem_singleton_iff, Prod.mk.injEq] at hi
        exact hes hi.1)
    simp [readRowFp16, rdFp16, hcell]
  have hs3 : ∀ r : Fin M, rdReal s3.mem "s" r.val =
      ∑ k : Fin B, R.round .fp16 (Real.exp (readRowReal s.mem "x" r.val B k -
        tileMax hB (readRowReal s.mem "x" r.val B))) := by
    intro r
    let i := rowIdx r
    obtain ⟨fb, hfb, hval⟩ := hf3.2 i
    obtain ⟨fb', hfb', hmem, _⟩ := sumAlg_execR R "e" "s" B ({ s with mem := s2.mem }.withGridIndex i)
    have hEq : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
    subst hEq
    have hw : (("s" : RegionName), r.val) ∈ (sumFrame R "e" "s" M B { s with mem := s2.mem }).writes i := by
      simp [sumFrame, scalarCell, i, rowPid_rowIdx]
    have hcell := hval "s" r.val hw
    simp [rdReal, hcell, hmem, sumStep, wrReal, withGridIndex_pids_zero, i, rowPid_rowIdx, he2]
  -- Pass 4 computes `e / s` into `y`.
  funext r c
  let i := rowIdx r
  obtain ⟨fb, hfb, hval⟩ := hf4.2 i
  obtain ⟨fb', hfb', hmem, _⟩ := divAlg_execR R "e" "s" "y" B ({ s with mem := s3.mem }.withGridIndex i)
  have hEq : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
  subst hEq
  have hw : (("y" : RegionName), r.val * B + c.val) ∈
      (divFrame R "e" "s" "y" M B { s with mem := s3.mem }).writes i :=
    ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩
  have hcell := hval "y" (r.val * B + c.val) hw
  rw [observeRows, hcell, hmem]
  simp [divStep, wrRowReal_at, withGridIndex_pids_zero, i, rowPid_rowIdx,
    he3, he2, hs3, expectedStableRows, roundedStableSoftmaxRow]

/-- `FourPassOutput` of `max → exp → sum → div` is uniquely `expectedStableRows`. -/
theorem fourPass_output_iff (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) (out : Fin M → Fin B → MemCell) :
    FourPassOutput R (maxAlg "x" "m" B) (expAlg "x" "m" "e" B)
        (sumAlg "e" "s" B) (divAlg "e" "s" "y" B) (rowGrid M) s (observeRows "y" M B) out ↔
      out = expectedStableRows R "x" M hB s.mem := by
  constructor
  · rintro ⟨o1, o2, o3, o4, s1, s2, s3, s4, h1, h2, h3, h4, rfl⟩
    exact fourPass_runPartition_observe R M hB s o1 o2 o3 o4 h1 h2 h3 h4
  · rintro rfl
    let o := BlockOrder.canonical (rowGrid M)
    obtain ⟨s1, h1⟩ := maxAlg_allOrders R "x" "m" M hB s o
    obtain ⟨s2, h2⟩ := expAlg_allOrders R "x" "m" "e" M B { s with mem := s1.mem } o
    obtain ⟨s3, h3⟩ := sumAlg_allOrders R "e" "s" M B { s with mem := s2.mem } o
    obtain ⟨s4, h4⟩ := divAlg_allOrders R "e" "s" "y" M B { s with mem := s3.mem } o
    exact ⟨o, o, o, o, s1, s2, s3, s4, h1, h2, h3, h4,
      fourPass_runPartition_observe R M hB s o o o o h1 h2 h3 h4⟩

/-! ## Headline Theorem 1: Whole-grid 4-pass ≡ fused equivalence for arbitrary `R` -/

/-- Whole-grid `GridEquiv` (via `GridEquiv.of_tiles`) between the staged sequential
composition of all four passes (`fourPassStagedAlg`) and the register-only fused
kernel (`fusedAlg`) for an arbitrary `RoundingModel R`. This serves as the scratch-buffer
elimination step chained after `#240`'s `VeriTile.Equiv.Optimization.fusion`. -/
theorem fourPassStaged_gridEquiv_fused (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    GridEquiv R (fourPassStagedAlg "x" "m" "e" "s" "y" B) (fusedAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) := by
  apply GridEquiv.of_tiles R
    (fourPassStagedFrame R M hB s)
    (fusedFrame R "x" "y" M hB s)
    (fourPassStagedFrame_independent R M hB s)
    (fusedFrame_independent R (by decide : ("y" : RegionName) ≠ "x") M hB s)
    (fourPassStagedAlg_allOrders R M hB s)
    (fusedAlg_allOrders R "x" "y" M hB s)
    (allRowCells "y" M B)
    (observeRows "y" M B)
    (observeRows_depends_only "y" M B)
  intro r n hrn
  obtain ⟨rfl, row, c, rfl⟩ := hrn
  let i := rowIdx row
  refine ⟨i, i, Or.inr ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩,
    ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩, ?_⟩
  intro fa fb hfa hfb
  obtain ⟨fa', hfa', hma, _⟩ := fourPassStagedAlg_execR R "x" "m" "e" "s" "y" hB (s.withGridIndex i)
  obtain ⟨fb', hfb', hmb, _⟩ := fusedAlg_execR R "x" "y" hB (s.withGridIndex i)
  have hEa : fa = fa' := Option.some.inj (hfa.symm.trans hfa')
  have hEb : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
  subst hEa; subst hEb
  rw [hma, hmb]
  have hp : (s.withGridIndex i).pids 0 = row.val := by simp [withGridIndex_pids_zero, i, rowPid_rowIdx]
  rw [hp]
  exact fourPassStaged_output_eq_fused R hB row.val (s.withGridIndex i).mem c

/-- **Headline Theorem 1 (V3.1 / #249):** Whole-grid equivalence between the four-pass
unfused softmax pipeline (`max` → `exp` → `sum` → `div`) and the single-pass fused
stable softmax kernel across every legal block order of `rowGrid M` under an arbitrary
`RoundingModel R`. Establishes all-orders totality and `BlocksIndependent` for every
kernel, `GridEquiv` between `fourPassStagedAlg` and `fusedAlg`, and exact equality of
whole-launch observable output sets `FourPassOutput ↔ GridOutput`. In this semantics,
only the explicit `.to(tl.float16)` casts and the FP16 store of `e` go through `R`
(the FP32 loads, max, sum, and division are exact), and `fusedKernel` carries the same
FP16 round trip on `e`, so a fused kernel that keeps `exp(x - m)` in FP32 is not
covered. -/
theorem four_pass_equiv_fused (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    AllOrdersSucceed R (maxAlg "x" "m" B) (.grid (rowGrid M)) s ∧
    (∀ m, AllOrdersSucceed R (expAlg "x" "m" "e" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    (∀ m, AllOrdersSucceed R (sumAlg "e" "s" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    (∀ m, AllOrdersSucceed R (divAlg "e" "s" "y" B) (.grid (rowGrid M)) { s with mem := m }) ∧
    AllOrdersSucceed R (fusedAlg "x" "y" B) (.grid (rowGrid M)) s ∧
    BlocksIndependent R (maxAlg "x" "m" B) s (.grid (rowGrid M)) ∧
    (∀ m, BlocksIndependent R (expAlg "x" "m" "e" B) { s with mem := m } (.grid (rowGrid M))) ∧
    (∀ m, BlocksIndependent R (sumAlg "e" "s" B) { s with mem := m } (.grid (rowGrid M))) ∧
    (∀ m, BlocksIndependent R (divAlg "e" "s" "y" B) { s with mem := m } (.grid (rowGrid M))) ∧
    BlocksIndependent R (fusedAlg "x" "y" B) s (.grid (rowGrid M)) ∧
    GridEquiv R (fourPassStagedAlg "x" "m" "e" "s" "y" B) (fusedAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) ∧
    (∀ out,
      FourPassOutput R (maxAlg "x" "m" B) (expAlg "x" "m" "e" B)
        (sumAlg "e" "s" B) (divAlg "e" "s" "y" B) (rowGrid M) s (observeRows "y" M B) out ↔
      GridOutput R (fusedAlg "x" "y" B) (.grid (rowGrid M)) s (observeRows "y" M B) out) := by
  refine ⟨maxAlg_allOrders R "x" "m" M hB s,
    fun m => expAlg_allOrders R "x" "m" "e" M B { s with mem := m },
    fun m => sumAlg_allOrders R "e" "s" M B { s with mem := m },
    fun m => divAlg_allOrders R "e" "s" "y" M B { s with mem := m },
    fusedAlg_allOrders R "x" "y" M hB s,
    (maxFrame_independent R (by decide : ("m" : RegionName) ≠ "x") M hB s).blocks,
    fun m => (expFrame_independent R (by decide : ("e" : RegionName) ≠ "x")
      (by decide : ("e" : RegionName) ≠ "m") M B { s with mem := m }).blocks,
    fun m => (sumFrame_independent R (by decide : ("s" : RegionName) ≠ "e")
      M B { s with mem := m }).blocks,
    fun m => (divFrame_independent R (by decide : ("y" : RegionName) ≠ "e")
      (by decide : ("y" : RegionName) ≠ "s") M B { s with mem := m }).blocks,
    (fusedFrame_independent R (by decide : ("y" : RegionName) ≠ "x") M hB s).blocks,
    fourPassStaged_gridEquiv_fused R M hB s, ?_⟩
  intro out
  rw [fourPass_output_iff R M hB s out, fusedAlg_gridOutput_iff R M hB s out]

/-! ## Headline Theorem 2: Reuse of `SoftmaxStable` and `OnlineSoftmax` at `R = .triv` -/

/-- **Headline Theorem 2 (V3.1 / #249):** At `RoundingModel.triv`, the fused kernel
and the four-pass pipeline agree cell-for-cell over every legal block order of
`rowGrid M` with the reused `OnlineSoftmax` batch kernel (`reusedBatchStableAlg`),
the reused `OnlineSoftmax` online recurrence kernel (`reusedOnlineSoftmaxAlg`), and
the reused `SoftmaxStable` erased kernel (`reusedSoftmaxStableErasedAlg`). -/
theorem fused_equiv_softmaxStable_and_onlineSoftmax (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    GridEquiv .triv (fusedAlg "x" "y" B) (reusedBatchStableAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) ∧
    GridEquiv .triv (fusedAlg "x" "y" B) (reusedOnlineSoftmaxAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) ∧
    GridEquiv .triv (fusedAlg "x" "y" B) (reusedSoftmaxStableErasedAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) ∧
    (∀ out,
      FourPassOutput .triv (maxAlg "x" "m" B) (expAlg "x" "m" "e" B)
        (sumAlg "e" "s" B) (divAlg "e" "s" "y" B) (rowGrid M) s (observeRows "y" M B) out ↔
      GridOutput .triv (reusedOnlineSoftmaxAlg "x" "y" B)
        (.grid (rowGrid M)) s (observeRows "y" M B) out) := by
  have hyx : ("y" : RegionName) ≠ "x" := by decide
  have hBatch : GridEquiv .triv (fusedAlg "x" "y" B) (reusedBatchStableAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) := by
    apply GridEquiv.of_tiles .triv
      (fusedFrame .triv "x" "y" M hB s)
      (reusedBatchStableFrame M hB s)
      (fusedFrame_independent .triv hyx M hB s)
      (reusedBatchStableFrame_independent M hB s)
      (fusedAlg_allOrders .triv "x" "y" M hB s)
      (reusedBatchStableAlg_allOrders M hB s)
      (allRowCells "y" M B)
      (observeRows "y" M B)
      (observeRows_depends_only "y" M B)
    intro r n hrn
    obtain ⟨rfl, row, c, rfl⟩ := hrn
    let i := rowIdx row
    refine ⟨i, i, ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩,
      ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩, ?_⟩
    intro fa fb hfa hfb
    obtain ⟨fa', hfa', hma, _⟩ := fusedAlg_execR .triv "x" "y" hB (s.withGridIndex i)
    obtain ⟨fb', hfb', hmb⟩ := reusedBatchStable_execR_triv hB (s.withGridIndex i)
    have hEa : fa = fa' := Option.some.inj (hfa.symm.trans hfa')
    have hEb : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
    subst hEa; subst hEb
    rw [hma, hmb]
  have hOnline : GridEquiv .triv (fusedAlg "x" "y" B) (reusedOnlineSoftmaxAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) := by
    apply GridEquiv.of_tiles .triv
      (fusedFrame .triv "x" "y" M hB s)
      (reusedOnlineSoftmaxFrame M hB s)
      (fusedFrame_independent .triv hyx M hB s)
      (reusedOnlineSoftmaxFrame_independent M hB s)
      (fusedAlg_allOrders .triv "x" "y" M hB s)
      (reusedOnlineSoftmaxAlg_allOrders M hB s)
      (allRowCells "y" M B)
      (observeRows "y" M B)
      (observeRows_depends_only "y" M B)
    intro r n hrn
    obtain ⟨rfl, row, c, rfl⟩ := hrn
    let i := rowIdx row
    refine ⟨i, i, ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩,
      ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩, ?_⟩
    intro fa fb hfa hfb
    obtain ⟨fa', hfa', hma, _⟩ := fusedAlg_execR .triv "x" "y" hB (s.withGridIndex i)
    obtain ⟨fb', hfb', hmb⟩ := reusedOnlineSoftmax_execR_triv hB (s.withGridIndex i)
    have hEa : fa = fa' := Option.some.inj (hfa.symm.trans hfa')
    have hEb : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
    subst hEa; subst hEb
    rw [hma, hmb]
  have hStable : GridEquiv .triv (fusedAlg "x" "y" B) (reusedSoftmaxStableErasedAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) := by
    rw [reusedSoftmaxStableErased_eq_batchStable]
    exact hBatch
  refine ⟨hBatch, hOnline, hStable, ?_⟩
  intro out
  exact ((four_pass_equiv_fused .triv M hB s).2.2.2.2.2.2.2.2.2.2.2 out).trans (hOnline out)

/-! ## Concrete finite-range FP16 overflow rounding model -/

/-- Clamping onto the IEEE-754 FP16 finite range `[-65504, 65504]`. -/
def clampFp16 (x : ℝ) : ℝ := max (-65504 : ℝ) (min (65504 : ℝ) x)

theorem clampFp16_eq_self {x : ℝ} (hlo : -65504 ≤ x) (hhi : x ≤ 65504) :
    clampFp16 x = x := by
  unfold clampFp16
  rw [min_eq_right hhi, max_eq_right hlo]

theorem clampFp16_of_ge {x : ℝ} (hhi : 65504 ≤ x) : clampFp16 x = 65504 := by
  unfold clampFp16
  rw [min_eq_left hhi, max_eq_right (by norm_num)]

theorem clampFp16_of_le {x : ℝ} (hlo : x ≤ -65504) : clampFp16 x = -65504 := by
  unfold clampFp16
  rw [min_eq_right (by linarith), max_eq_left hlo]

theorem clampFp16_idem (x : ℝ) : clampFp16 (clampFp16 x) = clampFp16 x := by
  by_cases h1 : x ≤ 65504
  · by_cases h2 : -65504 ≤ x
    · rw [clampFp16_eq_self h2 h1, clampFp16_eq_self h2 h1]
    · push Not at h2
      rw [clampFp16_of_le (le_of_lt h2), clampFp16_of_le (le_refl _)]
  · push Not at h1
    rw [clampFp16_of_ge (le_of_lt h1), clampFp16_of_ge (le_refl _)]

theorem clampFp16_neg (x : ℝ) : clampFp16 (-x) = -clampFp16 x := by
  by_cases h1 : x ≤ 65504
  · by_cases h2 : -65504 ≤ x
    · rw [clampFp16_eq_self h2 h1, clampFp16_eq_self (by linarith) (by linarith)]
    · push Not at h2
      rw [clampFp16_of_le (le_of_lt h2), clampFp16_of_ge (by linarith)]
      norm_num
  · push Not at h1
    rw [clampFp16_of_ge (le_of_lt h1), clampFp16_of_le (by linarith)]

/-- Concrete `RoundingModel` capturing IEEE-754 FP16 finite-range saturation at `±65504`
on every non-`.real` dtype while preserving `.real` exactness. -/
def fp16OverflowModel : RoundingModel where
  round d x := match d with
    | .real => x
    | _ => clampFp16 x
  round_real := rfl
  round_idem d x := by
    cases d <;> simp [clampFp16_idem]

@[simp] theorem fp16OverflowModel_round_fp16 (x : ℝ) :
    fp16OverflowModel.round .fp16 x = clampFp16 x := rfl

instance : MonoRounding fp16OverflowModel where
  mono d a b hab := by
    cases d
    · exact hab
    all_goals exact max_le_max_left _ (min_le_min_left _ hab)

instance : OddRounding fp16OverflowModel where
  odd d x := by
    cases d
    · rfl
    all_goals exact clampFp16_neg x

instance : GridNested fp16OverflowModel where
  nest_bf16 _ h := h
  nest_fp16 _ h := h

/-! ## Headline Theorem 3: Non-vacuous concrete multi-row instance (`M = 2, B = 2`) -/

/-- Empty baseline `BlockState` (all registers empty, all memory cells `MemCell.real 0`). -/
def baseState : BlockState where
  regs _ _ _ := none
  mem _ _ := MemCell.real 0
  pids _ := 0
  undef _ _ := 0
  numPids _ := 1

/-- Build a 2-row (`M = 2, B = 2`) initial state with input buffer `"x"` holding
`[a0, a1]` in row 0 and `[b0, b1]` in row 1. -/
def mkTwoRowState (a0 a1 b0 b1 : ℝ) : BlockState :=
  { baseState with
    mem := fun r n =>
      if r = "x" then
        match n with
        | 0 => MemCell.real a0
        | 1 => MemCell.real a1
        | 2 => MemCell.real b0
        | 3 => MemCell.real b1
        | _ => MemCell.real 0
      else MemCell.real 0 }

/-- Concrete 2-row input state: row 0 = `[0, 0]`, row 1 = `[0, Real.log 3]`. -/
def twoRowState : BlockState := mkTwoRowState 0 0 0 (Real.log 3)

/-- Concrete expected softmax readback for `twoRowState`:
row 0 = `(1/2, 1/2)`, row 1 = `(1/4, 3/4)`. -/
def twoRowExpected : Fin 2 → Fin 2 → MemCell := fun r c =>
  match r.val, c.val with
  | 0, 0 => MemCell.real (1 / 2)
  | 0, 1 => MemCell.real (1 / 2)
  | 1, 0 => MemCell.real (1 / 4)
  | 1, 1 => MemCell.real (3 / 4)
  | _, _ => MemCell.real 0

private theorem blockMax_fin2 (f : Fin 2 → ℝ) :
    TiledLogSumExp.blockMax (by decide : 0 < 2) f = max (f ⟨0, by decide⟩) (f ⟨1, by decide⟩) := by
  unfold TiledLogSumExp.blockMax
  apply le_antisymm
  · refine Finset.sup'_le _ _ fun i _ => ?_
    fin_cases i
    · exact le_max_left _ _
    · exact le_max_right _ _
  · exact max_le
      (Finset.le_sup' f (Finset.mem_univ (⟨0, by decide⟩ : Fin 2)))
      (Finset.le_sup' f (Finset.mem_univ (⟨1, by decide⟩ : Fin 2)))

private theorem twoRow_expected_triv :
    expectedStableRows .triv "x" 2 (by decide : 0 < 2) twoRowState.mem = twoRowExpected := by
  have hlog3_pos : (0 : ℝ) < Real.log 3 := Real.log_pos (by norm_num)
  have hexp_neg_log3 : Real.exp (-Real.log 3) = 1 / 3 := by
    rw [Real.exp_neg, Real.exp_log (by norm_num)]
    ring
  funext r c
  fin_cases r <;> fin_cases c
  · simp [expectedStableRows, roundedStableSoftmaxRow, twoRowExpected, twoRowState,
      mkTwoRowState, readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two]
    norm_num
  · simp [expectedStableRows, roundedStableSoftmaxRow, twoRowExpected, twoRowState,
      mkTwoRowState, readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two]
    norm_num
  · simp [expectedStableRows, roundedStableSoftmaxRow, twoRowExpected, twoRowState,
      mkTwoRowState, readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two,
      max_eq_right (le_of_lt hlog3_pos), hexp_neg_log3]
    norm_num
  · simp [expectedStableRows, roundedStableSoftmaxRow, twoRowExpected, twoRowState,
      mkTwoRowState, readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two,
      max_eq_right (le_of_lt hlog3_pos), hexp_neg_log3]
    norm_num

private theorem twoRow_expected_fp16 :
    expectedStableRows fp16OverflowModel "x" 2 (by decide : 0 < 2) twoRowState.mem =
      twoRowExpected := by
  have hlog3_pos : (0 : ℝ) < Real.log 3 := Real.log_pos (by norm_num)
  have hexp_neg_log3 : Real.exp (-Real.log 3) = 3⁻¹ := by
    rw [Real.exp_neg, Real.exp_log (by norm_num)]
  have hclamp1 : clampFp16 1 = 1 := clampFp16_eq_self (by norm_num) (by norm_num)
  have hclamp_third : clampFp16 (3⁻¹) = 3⁻¹ := clampFp16_eq_self (by norm_num) (by norm_num)
  funext r c
  fin_cases r <;> fin_cases c
  · simp [expectedStableRows, roundedStableSoftmaxRow, twoRowExpected, twoRowState,
      mkTwoRowState, readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two, hclamp1]
    norm_num
  · simp [expectedStableRows, roundedStableSoftmaxRow, twoRowExpected, twoRowState,
      mkTwoRowState, readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two, hclamp1]
    norm_num
  · simp [expectedStableRows, roundedStableSoftmaxRow, twoRowExpected, twoRowState,
      mkTwoRowState, readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two,
      max_eq_right (le_of_lt hlog3_pos), hexp_neg_log3, hclamp1, hclamp_third]
    norm_num
  · simp [expectedStableRows, roundedStableSoftmaxRow, twoRowExpected, twoRowState,
      mkTwoRowState, readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two,
      max_eq_right (le_of_lt hlog3_pos), hexp_neg_log3, hclamp1, hclamp_third]
    norm_num

/-- **Headline Theorem 3 (V3.1 / #249):** Non-vacuous concrete 2-row (`M = 2, B = 2`)
softmax readback. On row 0 = `[0, 0]` and row 1 = `[0, log 3]`, the four-pass pipeline,
the fused kernel, the reused `SoftmaxStable` / `OnlineSoftmax` batch kernel, and the
reused `OnlineSoftmax` online kernel all attain the exact concrete output table
`(1/2, 1/2)` and `(1/4, 3/4)` — both at `RoundingModel.triv` and at `fp16OverflowModel`. -/
theorem concrete_two_row_softmax_readback :
    FourPassOutput .triv (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
      (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    GridOutput .triv (fusedAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    GridOutput .triv (reusedBatchStableAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    GridOutput .triv (reusedOnlineSoftmaxAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    FourPassOutput fp16OverflowModel (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
      (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    GridOutput fp16OverflowModel (fusedAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected ∧
    twoRowExpected ⟨0, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / 2) ∧
    twoRowExpected ⟨0, by decide⟩ ⟨1, by decide⟩ = MemCell.real (1 / 2) ∧
    twoRowExpected ⟨1, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / 4) ∧
    twoRowExpected ⟨1, by decide⟩ ⟨1, by decide⟩ = MemCell.real (3 / 4) := by
  have hFusedTriv : GridOutput .triv (fusedAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected :=
    (fusedAlg_gridOutput_iff .triv 2 (by decide) twoRowState twoRowExpected).mpr
      twoRow_expected_triv.symm
  have hFourTriv : FourPassOutput .triv (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
      (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) twoRowState
      (observeRows "y" 2 2) twoRowExpected :=
    (fourPass_output_iff .triv 2 (by decide) twoRowState twoRowExpected).mpr
      twoRow_expected_triv.symm
  have hReuse := fused_equiv_softmaxStable_and_onlineSoftmax 2 (by decide : 0 < 2) twoRowState
  have hBatchTriv := (hReuse.1 twoRowExpected).mp hFusedTriv
  have hOnlineTriv := (hReuse.2.1 twoRowExpected).mp hFusedTriv
  have hFusedFp16 : GridOutput fp16OverflowModel (fusedAlg "x" "y" 2) (.grid (rowGrid 2)) twoRowState
      (observeRows "y" 2 2) twoRowExpected :=
    (fusedAlg_gridOutput_iff fp16OverflowModel 2 (by decide) twoRowState twoRowExpected).mpr
      twoRow_expected_fp16.symm
  have hFourFp16 : FourPassOutput fp16OverflowModel (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
      (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) twoRowState
      (observeRows "y" 2 2) twoRowExpected :=
    (fourPass_output_iff fp16OverflowModel 2 (by decide) twoRowState twoRowExpected).mpr
      twoRow_expected_fp16.symm
  exact ⟨hFourTriv, hFusedTriv, hBatchTriv, hOnlineTriv, hFourFp16, hFusedFp16,
    rfl, rfl, rfl, rfl⟩

/-! ## Headline Theorem 4: Negative control (fused softmax without max subtraction) -/

/-- Concrete 2-row overflow witness state: row 0 = `[17, 16]`, row 1 = `[0, 0]`.
Unshifted `exp(17)` and `exp(16)` both exceed FP16 max `65504`, saturating to equal
values and collapsing row 0's unshifted softmax to `(1/2, 1/2)`. -/
def overflowState : BlockState := mkTwoRowState 17 16 0 0

private theorem exp_16_gt_65504 : (65504 : ℝ) < Real.exp 16 := by
  have he : (2 : ℝ) < Real.exp 1 := by
    linarith [Real.add_one_lt_exp (by norm_num : (1 : ℝ) ≠ 0)]
  have hpow : (2 : ℝ) ^ (16 : Nat) < (Real.exp 1) ^ (16 : Nat) :=
    pow_lt_pow_left₀ he (by norm_num) (by decide)
  have h16 : (Real.exp 1) ^ (16 : Nat) = Real.exp 16 := by
    rw [← Real.exp_nat_mul]
    norm_num
  rw [h16] at hpow
  linarith [show (65504 : ℝ) < (2 : ℝ) ^ (16 : Nat) by norm_num]

private theorem exp_17_gt_65504 : (65504 : ℝ) < Real.exp 17 :=
  lt_trans exp_16_gt_65504 (Real.exp_strictMono (by norm_num))

private theorem memCell_real_inj {a b : ℝ} (h : MemCell.real a = MemCell.real b) : a = b := by
  have h' := congrArg (fun c => c.readAs .real) h
  simp [MemCell.real, MemCell.readAs, MemCell.of] at h'
  exact Option.some.inj h'

private theorem overflow_stable_row0_col0 :
    expectedStableRows fp16OverflowModel "x" 2 (by decide : 0 < 2) overflowState.mem
      ⟨0, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / (1 + Real.exp (-1))) := by
  have hclamp1 : clampFp16 1 = 1 := clampFp16_eq_self (by norm_num) (by norm_num)
  have hexp_neg1_pos : (0 : ℝ) < Real.exp (-1) := Real.exp_pos (-1)
  have hexp_neg1_lt1 : Real.exp (-1) < 1 := by
    rw [← Real.exp_zero]
    exact Real.exp_strictMono (by norm_num)
  have hclamp_em1 : clampFp16 (Real.exp (-1)) = Real.exp (-1) :=
    clampFp16_eq_self (by linarith) (by linarith)
  simp [expectedStableRows, roundedStableSoftmaxRow, overflowState, mkTwoRowState,
    readRowReal, rdReal, tileMax, blockMax_fin2, Fin.sum_univ_two]
  have h17 : max (17 : ℝ) 16 = 17 := max_eq_left (by norm_num)
  rw [h17]
  norm_num [hclamp1, hclamp_em1]

private theorem overflow_nomax_row0_col0 :
    expectedNoMaxRows fp16OverflowModel "x" 2 2 overflowState.mem
      ⟨0, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / 2) := by
  have hc17 : clampFp16 (Real.exp 17) = 65504 := clampFp16_of_ge (le_of_lt exp_17_gt_65504)
  have hc16 : clampFp16 (Real.exp 16) = 65504 := clampFp16_of_ge (le_of_lt exp_16_gt_65504)
  simp [expectedNoMaxRows, roundedNoMaxSoftmaxRow, overflowState, mkTwoRowState,
    readRowReal, rdReal, Fin.sum_univ_two, hc17, hc16]
  norm_num

/-- **Headline Theorem 4 (V3.1 / #249 negative example):** Omitting max subtraction
(`fusedNoMaxKernel`, `exp(x) / sum(exp(x))`) is **not** equivalent to either the
max-subtracted fused kernel (`fusedKernel`) or the four-pass stable pipeline under
`fp16OverflowModel` (which satisfies `MonoRounding`, `OddRounding`, and `GridNested`).
On concrete input row `[17, 16]`, the unshifted kernel overflows both exponentials to
`65504` and outputs `1/2`, whereas the stable kernels remain in `(0, 1]` and output
`1 / (1 + exp(-1)) > 1/2`. -/
theorem fused_no_max_not_equiv_under_overflow :
    (∃ outS outN,
      GridOutput fp16OverflowModel (fusedAlg "x" "y" 2) (.grid (rowGrid 2)) overflowState
        (observeRows "y" 2 2) outS ∧
      GridOutput fp16OverflowModel (fusedNoMaxAlg "x" "y" 2) (.grid (rowGrid 2)) overflowState
        (observeRows "y" 2 2) outN ∧
      outS ⟨0, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / (1 + Real.exp (-1))) ∧
      outN ⟨0, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / 2) ∧
      outS ≠ outN) ∧
    ¬ GridEquiv fp16OverflowModel (fusedAlg "x" "y" 2) (fusedNoMaxAlg "x" "y" 2)
      (.grid (rowGrid 2)) (.grid (rowGrid 2)) overflowState (observeRows "y" 2 2) ∧
    ¬ (∀ out,
      FourPassOutput fp16OverflowModel (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
        (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) overflowState
        (observeRows "y" 2 2) out ↔
      GridOutput fp16OverflowModel (fusedNoMaxAlg "x" "y" 2) (.grid (rowGrid 2)) overflowState
        (observeRows "y" 2 2) out) := by
  let outS := expectedStableRows fp16OverflowModel "x" 2 (by decide : 0 < 2) overflowState.mem
  let outN := expectedNoMaxRows fp16OverflowModel "x" 2 2 overflowState.mem
  have hS : GridOutput fp16OverflowModel (fusedAlg "x" "y" 2) (.grid (rowGrid 2)) overflowState
      (observeRows "y" 2 2) outS :=
    (fusedAlg_gridOutput_iff fp16OverflowModel 2 (by decide) overflowState outS).mpr rfl
  have hN : GridOutput fp16OverflowModel (fusedNoMaxAlg "x" "y" 2) (.grid (rowGrid 2)) overflowState
      (observeRows "y" 2 2) outN :=
    (fusedNoMaxAlg_gridOutput_iff fp16OverflowModel 2 2 overflowState outN).mpr rfl
  have hFour : FourPassOutput fp16OverflowModel (maxAlg "x" "m" 2) (expAlg "x" "m" "e" 2)
      (sumAlg "e" "s" 2) (divAlg "e" "s" "y" 2) (rowGrid 2) overflowState
      (observeRows "y" 2 2) outS :=
    (fourPass_output_iff fp16OverflowModel 2 (by decide) overflowState outS).mpr rfl
  have hvalS : outS ⟨0, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / (1 + Real.exp (-1))) :=
    overflow_stable_row0_col0
  have hvalN : outN ⟨0, by decide⟩ ⟨0, by decide⟩ = MemCell.real (1 / 2) :=
    overflow_nomax_row0_col0
  have hneVal : (1 : ℝ) / (1 + Real.exp (-1)) ≠ 1 / 2 := by
    have hpos : (0 : ℝ) < Real.exp (-1) := Real.exp_pos (-1)
    have hlt1 : Real.exp (-1) < 1 := by
      rw [← Real.exp_zero]
      exact Real.exp_strictMono (by norm_num)
    have hden_pos : (0 : ℝ) < 1 + Real.exp (-1) := by linarith
    intro heq
    have hmul : (2 : ℝ) = 1 + Real.exp (-1) := by
      have := congrArg (fun x => x * (2 * (1 + Real.exp (-1)))) heq
      field_simp at this
      linarith
    linarith
  have hne : outS ≠ outN := by
    intro heq
    have hcell := congrFun (congrFun heq ⟨0, by decide⟩) ⟨0, by decide⟩
    rw [hvalS, hvalN] at hcell
    exact hneVal (memCell_real_inj hcell)
  refine ⟨⟨outS, outN, hS, hN, hvalS, hvalN, hne⟩, ?_, ?_⟩
  · intro hEq
    have hS' := (hEq outS).mp hS
    exact hne ((fusedNoMaxAlg_gridOutput_iff fp16OverflowModel 2 2 overflowState outS).mp hS')
  · intro hEq
    have hS' := (hEq outS).mp hFour
    exact hne ((fusedNoMaxAlg_gridOutput_iff fp16OverflowModel 2 2 overflowState outS).mp hS')

/-- Contrast theorem: at `RoundingModel.triv` (exact real arithmetic), `fusedAlg` and
`fusedNoMaxAlg` **are** equivalent over every legal block order (by
`TiledSoftmax.naive_eq_stable`), isolating finite-range rounding `R` as the exact reason
omitting max subtraction breaks equivalence. -/
theorem fused_no_max_equiv_at_triv (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    GridEquiv .triv (fusedAlg "x" "y" B) (fusedNoMaxAlg "x" "y" B)
      (.grid (rowGrid M)) (.grid (rowGrid M)) s (observeRows "y" M B) := by
  have hyx : ("y" : RegionName) ≠ "x" := by decide
  apply GridEquiv.of_tiles .triv
    (fusedFrame .triv "x" "y" M hB s)
    (fusedNoMaxFrame .triv "x" "y" M B s)
    (fusedFrame_independent .triv hyx M hB s)
    (fusedNoMaxFrame_independent .triv hyx M B s)
    (fusedAlg_allOrders .triv "x" "y" M hB s)
    (fusedNoMaxAlg_allOrders .triv "x" "y" M B s)
    (allRowCells "y" M B)
    (observeRows "y" M B)
    (observeRows_depends_only "y" M B)
  intro r n hrn
  obtain ⟨rfl, row, c, rfl⟩ := hrn
  let i := rowIdx row
  refine ⟨i, i, ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩,
    ⟨rfl, c, by simp [i, rowPid_rowIdx]⟩, ?_⟩
  intro fa fb hfa hfb
  obtain ⟨fa', hfa', hma, _⟩ := fusedAlg_execR .triv "x" "y" hB (s.withGridIndex i)
  obtain ⟨fb', hfb', hmb, _⟩ := fusedNoMaxAlg_execR .triv "x" "y" B (s.withGridIndex i)
  have hEa : fa = fa' := Option.some.inj (hfa.symm.trans hfa')
  have hEb : fb = fb' := Option.some.inj (hfb.symm.trans hfb')
  subst hEa; subst hEb
  rw [hma, hmb]
  have hp : (s.withGridIndex i).pids 0 = row.val := by simp [withGridIndex_pids_zero, i, rowPid_rowIdx]
  rw [hp]
  simp only [fusedStep, fusedNoMaxStep, wrRowReal_at, roundedStableSoftmaxRow,
    roundedNoMaxSoftmaxRow, RoundingModel.triv_round, id_eq]
  congr 1
  exact (congrFun (naive_eq_stable
    (readRowReal (s.withGridIndex i).mem "x" row.val B)
    (tileMax hB (readRowReal (s.withGridIndex i).mem "x" row.val B))) c).symm

/-! ## Axiom and trust-assumption audits on every headline theorem -/

#axiomsClean fourPassStaged_gridEquiv_fused
#axiomsClean four_pass_equiv_fused
#axiomsClean fused_equiv_softmaxStable_and_onlineSoftmax
#axiomsClean concrete_two_row_softmax_readback
#axiomsClean fused_no_max_not_equiv_under_overflow
#axiomsClean fused_no_max_equiv_at_triv

#print_trust_assumptions fourPassStaged_gridEquiv_fused
#print_trust_assumptions four_pass_equiv_fused
#print_trust_assumptions fused_equiv_softmaxStable_and_onlineSoftmax
#print_trust_assumptions concrete_two_row_softmax_readback
#print_trust_assumptions fused_no_max_not_equiv_under_overflow
#print_trust_assumptions fused_no_max_equiv_at_triv

end
end VeriTile.Bench.Equiv.SoftmaxFusion
