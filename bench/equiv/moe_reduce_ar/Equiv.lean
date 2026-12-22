import bench.tilelang.moe.moe_reduce_ar.Proofs
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled
import bench.dist.moe.moe_reduce_ar.Proofs.RepairedDistributed
import VeriTile.Equiv.CrossFrontendSegments
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.22 (`#287`): Multi-Rank Equivalence `Triton-distributed D5 ≡ TileScale moe_reduce_ar`

Establishes cross-frontend multi-rank equivalence between the Triton-distributed D5
`moe_reduce_ar` implementation (`#188`: both the compiled unified launch
`UnifiedCompiled.unifiedLaunch` and the parametric-`reach` 8-actor model
`RepairedDistributed.repLaunch`) and the TileScale `moe_reduce_ar` implementation
(`#287`), on both shared observable physical output cells (`symm_output_buffer`) and
explicit reduction order (`ReduceOrder`), across arbitrary schedules and reaches:

1. **Headline V0.1 `DistEquiv` against D5 Compiled Unified Launch
   (`tritonDist_unified_equiv_tileScale_distEquiv`):**
   Proves signed `VeriTile.Dist.DistEquiv` between Triton-distributed D5's compiled unified
   producer+consumer launch (`UnifiedCompiled.unifiedLaunch persistent inp wD`, for both
   `persistent = false` and `persistent = true`) and TileScale's 6-actor launch
   (`Proof.tsLaunch .sys Bool.true reachTS wTS inp`) on all four shared physical output
   addresses `outAddr r col = ⟨.global r.val, "symm_output_buffer", col.val⟩` (`r, col : Fin 2`),
   for arbitrary `reachTS : ShmemReach`, arbitrary `wD, wTS : CellWrites`, arbitrary real
   post-GEMM inputs `inp`, and any `s₀` satisfying `SharedUnifiedInit s₀`.
   `#print_trust_assumptions`: `none`.

2. **Headline V2.2 `DistCrossFrontendEquiv` (`tritonDist_unified_equiv_tileScale_crossFrontend`,
   `tritonDist_unified_tileScale_safe_crossFrontend`):**
   Instantiates `VeriTile.Equiv.DistFrontendSemantics` and `VeriTile.Equiv.DistSegmentProjection`
   for both frontends (with distinct PC types `UnifiedCompiled.UnifiedPC` vs
   `TileScale.MoeReduceAR.Proof.PC`), proves `DistCrossFrontendEquiv`, and bundles `Safe`
   (hence `DRF` and `¬ Fault`), `Completes`, `CanCompleteFromEveryPrefix`, static S5
   `scopeConsistent`, and explicit reduction-order agreement (`sharedRankOrder` + `tsSlotOrder`).
   *Adequacy note:* Because TileScale front-end admission (`#1606`, landed 2026-12-20 via #2375)
   has no lowering to a `Dist.Launch` yet and
   `UnifiedCompiled.unifiedLaunch` uses a guarded `UnifiedPC` wrapper over compiled Triton-dist
   bodies, both `DistFrontendSemantics.complete` relations are defined from their lowered
   `Dist.Launch`, so `DistSegmentProjection.adequate` holds by construction of the adapter.

3. **Parametric-`reach` real-value equivalence against D5 8-actor `RepairedDistributed.repLaunch`
   (`tritonDist_repaired8_agree_with_tileScale`):**
   Connects D5's 8-actor parametric-`reach` launch (`Repaired.repLaunch inp reachD wD`,
   writing `MemCell.real` to `outCell r c`) with TileScale (`tsLaunch .sys Bool.true reachTS wTS inp`,
   writing `.of .bf16 (some ...)` to `outAddr r c`) for arbitrary `reachD, reachTS : ShmemReach`:
   both are `Safe`, `Completes`, `CanCompleteFromEveryPrefix`, and every pair of completed runs
   agrees on exact real output values (`Contract.readReal` = `bf16RealVal` = `Reference.output`)
   across all 4 `(dst, col)` coordinates.

4. **Explicit BF16 exactness agreement (`tritonDist_tileScale_bf16_exact_agree`):**
   Under BF16 representability premises, every completed D5 run and every completed TileScale run
   agree on all 4 `symm_output_buffer` coordinates and match the exact software nearest-even BF16
   tree `FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1)) (FP.add .ieeeValue (words 1 0) (words 1 1))`.
-/

namespace VeriTile.Bench.Equiv.MoeReduceAR

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.MoeReduceAR VeriTile.Bench.TileScale.MoeReduceAR
open scoped BigOperators

noncomputable section

/-! ## 1. Shared Observable Output Interface and Explicit Reduction Order -/

/-- Shared post-GEMM real input specification: `[rank][slot][col]` (1 token, 2 ranks, 2 slots, 2 cols). -/
abbrev MoEInput := Proof.Inputs

/-- The four shared physical output addresses across both ranks and both hidden columns. -/
def sharedOutAddrs : List Addr :=
  [Proof.outAddr 0 0, Proof.outAddr 0 1, Proof.outAddr 1 0, Proof.outAddr 1 1]

/-- Both frontends write to the exact same physical `symm_output_buffer` addresses on every rank and column. -/
theorem sharedOutAddr_eq_d5_unified (r col : Fin 2) :
    RepairedSourceConsumer.outCell r.val col.val = Proof.outAddr r col := rfl

theorem sharedOutAddr_eq_d5_contract (r col : Fin 2) :
    Contract.outCell r.val col.val = Proof.outAddr r col := rfl

/-- Shared multi-rank observation function over the four `symm_output_buffer` cells. -/
def observeSharedOutputs (mem : Addr → MemCell) (i : Fin sharedOutAddrs.length) : MemCell :=
  mem (sharedOutAddrs.get i)

/-- Extract the real payload stored in a `.bf16` cell. -/
def bf16RealVal (c : MemCell) : ℝ :=
  match Proof.readBF16Real? c with
  | some x => x
  | none => 0

private theorem bf16RealVal_of (x : ℝ) : bf16RealVal (.of .bf16 (some x)) = x := by
  simp [bf16RealVal, Proof.readBF16Real?, MemCell.readAs, MemCell.of]

/-- Combined clean-start precondition for D5 compiled unified launch + TileScale launch. -/
def SharedUnifiedInit (s₀ : DistState) : Prop :=
  UnifiedCompiled.UnifiedValidInit s₀ ∧ Proof.ClearedTSFlags s₀

/-- Combined clean-start precondition for D5 8-actor repaired launch + TileScale launch. -/
def SharedRepairedInit (s₀ : DistState) : Prop :=
  Contract.ClearedD5Flags s₀ ∧ Proof.ClearedTSFlags s₀

/-- Explicit cross-rank all-reduce order shared by both frontends: rank `0` added before rank `1`. -/
def sharedRankOrder : Fin 2 → Fin 1 × Fin 2 → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

theorem sharedRankOrder_eq_ts : sharedRankOrder = Proof.tsRankOrder := rfl

theorem sharedRankOrder_eq_d5 : sharedRankOrder = Contract.canonOrder := rfl

theorem sharedRankOrder_covers (r : Fin 2) (c : Fin 1 × Fin 2) : (sharedRankOrder r c).Covers :=
  Proof.tsSlotOrder_covers

/-- Explicit two-level reduction value (slot `0 + slot 1` per rank, then rank `0 + rank 1`)
equals signed S7.3 `Reference.output sharedRankOrder` and D5 `RepairedSourceConsumer.expectedOutput`. -/
theorem sharedReductionTree_eq_reference (vals : MoEInput) (dst col : Fin 2) :
    (sharedRankOrder dst (0, col)).eval
      (fun src => Proof.tsSlotOrder.eval (fun slot => vals src slot col)) =
      Reference.output sharedRankOrder (Proof.toRefRows vals) dst (0, col) ∧
    Reference.output sharedRankOrder (Proof.toRefRows vals) dst (0, col) =
      RepairedSourceConsumer.expectedOutput vals dst col := by
  refine ⟨?_, rfl⟩
  unfold Reference.output allReduce sharedRankOrder Proof.toRefRows
  simp [Proof.tsSlotOrder, ReduceOrder.eval, Fin.sum_univ_two]

/-! ## 2. Headline V0.1 `DistEquiv` (Triton-Distributed D5 Compiled Unified ≡ TileScale 6-Actor) -/

/-- Completed runs of Triton-distributed D5 compiled unified launch and TileScale agree
cell-for-cell on every `symm_output_buffer[col]` (`r, col : Fin 2`) and on the explicit
two-level reduction order. -/
theorem completed_unified_runs_agree_outputs {persistent : Bool} {reachTS : ShmemReach}
    {wD wTS : CellWrites} {vals : MoEInput} {s₀ : DistState} (hClr : SharedUnifiedInit s₀)
    {schedD schedTS : Schedule}
    {fD : Config UnifiedCompiled.UnifiedPC} {fTS : Config Proof.PC}
    (hRunD : Run (UnifiedCompiled.unifiedLaunch persistent vals wD)
      ((UnifiedCompiled.unifiedLaunch persistent vals wD).initial s₀) schedD fD)
    (hDoneD : Complete fD)
    (hRunTS : Run (Proof.tsLaunch .sys Bool.true reachTS wTS vals)
      ((Proof.tsLaunch .sys Bool.true reachTS wTS vals).initial s₀) schedTS fTS)
    (hDoneTS : Complete fTS) :
    ∀ dst col : Fin 2,
      fD.mem.cell (RepairedSourceConsumer.outCell dst.val col.val) = fTS.mem.cell (Proof.outAddr dst col) ∧
      fTS.mem.cell (Proof.outAddr dst col) =
        .of .bf16 (some (Reference.output sharedRankOrder (Proof.toRefRows vals) dst (0, col))) ∧
      fTS.mem.cell (Proof.outAddr dst col) =
        .of .bf16 (some ((sharedRankOrder dst (0, col)).eval
          (fun src => Proof.tsSlotOrder.eval (fun slot => vals src slot col)))) := by
  have hPostD := ((UnifiedCompiled.unified_implements_all persistent vals wD hClr.1).2 schedD fD hRunD hDoneD).1
  have hPostTS := Proof.ts_post hClr.2 hRunTS hDoneTS
  intro dst col
  have hD := hPostD dst col
  have hT1 := hPostTS.1 dst col
  have hT2 := hPostTS.2.1 dst col
  refine ⟨?_, hT1, hT2⟩
  rw [hD, hT1]; rfl

/-- Helper: cell equality at all 4 `(dst, col)` implies equality of `observeSharedOutputs`. -/
theorem observeSharedOutputs_eq_of_cells {m1 m2 : Addr → MemCell}
    (h : ∀ dst col : Fin 2, m1 (Proof.outAddr dst col) = m2 (Proof.outAddr dst col)) :
    observeSharedOutputs m1 = observeSharedOutputs m2 := by
  funext i
  fin_cases i
  · exact h 0 0
  · exact h 0 1
  · exact h 1 0
  · exact h 1 1

/-- **Headline V0.1 `DistEquiv` theorem:**
Triton-distributed D5 compiled unified launch (`UnifiedCompiled.unifiedLaunch persistent vals wD`)
and TileScale `moe_reduce_ar` (`Proof.tsLaunch .sys Bool.true reachTS wTS vals`) satisfy signed
`VeriTile.Dist.DistEquiv` on all 4 shared physical output cells `symm_output_buffer[0..1]` across
both ranks, for both `persistent ∈ {false, true}`, arbitrary `reachTS : ShmemReach`, arbitrary
`wD, wTS : CellWrites`, arbitrary real inputs `vals`, and any `SharedUnifiedInit s₀`. -/
theorem tritonDist_unified_equiv_tileScale_distEquiv (persistent : Bool) (reachTS : ShmemReach)
    (wD wTS : CellWrites) (vals : MoEInput) (s₀ : DistState) (hClr : SharedUnifiedInit s₀) :
    DistEquiv (UnifiedCompiled.unifiedLaunch persistent vals wD)
      (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ observeSharedOutputs := by
  intro out
  constructor
  · rintro ⟨schedD, fD, hRunD, hDoneD, rfl⟩
    obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := Proof.ts_completes reachTS wTS vals s₀ hClr.2
    refine ⟨schedTS, fTS, hRunTS, hDoneTS, ?_⟩
    exact observeSharedOutputs_eq_of_cells fun dst col =>
      ((completed_unified_runs_agree_outputs hClr hRunD hDoneD hRunTS hDoneTS dst col).1).symm
  · rintro ⟨schedTS, fTS, hRunTS, hDoneTS, rfl⟩
    obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := UnifiedCompiled.unified_completes persistent vals wD hClr.1
    refine ⟨schedD, fD, hRunD, hDoneD, ?_⟩
    exact observeSharedOutputs_eq_of_cells fun dst col =>
      (completed_unified_runs_agree_outputs hClr hRunD hDoneD hRunTS hDoneTS dst col).1

/-! ## 3. V2.2 `DistCrossFrontendEquiv` Adapters and Theorem -/

/-- Observable distributed frontend interface for Triton-distributed D5 compiled unified launch.
*Adequacy note:* `complete` is defined from the lowered `UnifiedCompiled.unifiedLaunch` model
(guarded `UnifiedPC` wrapper over compiled Triton-dist bodies). -/
def tritonDistUnifiedFrontend (persistent : Bool) (w : CellWrites) :
    DistFrontendSemantics MoEInput where
  outputs _ := sharedOutAddrs
  complete vals s mem :=
    ∃ sched final,
      Run (UnifiedCompiled.unifiedLaunch persistent vals w)
        ((UnifiedCompiled.unifiedLaunch persistent vals w).initial s) sched final ∧
      Complete final ∧ final.mem.cell = mem

/-- `DistSegmentProjection` for Triton-distributed D5 compiled unified launch (adequacy by construction). -/
def tritonDistUnifiedProjection (persistent : Bool) (w : CellWrites) :
    DistSegmentProjection (P := UnifiedCompiled.UnifiedPC) (tritonDistUnifiedFrontend persistent w) where
  lower vals := some (UnifiedCompiled.unifiedLaunch persistent vals w)
  adequate vals l hl s mem := by cases hl; exact Iff.rfl

/-- Observable distributed frontend interface for TileScale `moe_reduce_ar` (6-actor model).
*Adequacy note:* `complete` is defined from the lowered `Proof.tsLaunch` model (hand-written
transcription: `#1606` TileScale front-end admission landed via #2375, but there is no lowering
from an admitted program to a `Dist.Launch`). -/
def tileScaleMoEARFrontend (crossScope : Scope) (prodRepair : Bool) (reach : ShmemReach)
    (w : CellWrites) : DistFrontendSemantics MoEInput where
  outputs _ := sharedOutAddrs
  complete vals s mem :=
    ∃ sched final,
      Run (Proof.tsLaunch crossScope prodRepair reach w vals)
        ((Proof.tsLaunch crossScope prodRepair reach w vals).initial s) sched final ∧
      Complete final ∧ final.mem.cell = mem

/-- `DistSegmentProjection` for TileScale `moe_reduce_ar` (adequacy holds by construction). -/
def tileScaleMoEARProjection (crossScope : Scope) (prodRepair : Bool) (reach : ShmemReach)
    (w : CellWrites) :
    DistSegmentProjection (P := Proof.PC) (tileScaleMoEARFrontend crossScope prodRepair reach w) where
  lower vals := some (Proof.tsLaunch crossScope prodRepair reach w vals)
  adequate vals l hl s mem := by cases hl; exact Iff.rfl

/-- **Headline V2.2 `DistCrossFrontendEquiv` theorem:**
Triton-distributed D5 compiled unified launch and TileScale `moe_reduce_ar` satisfy
`VeriTile.Equiv.DistCrossFrontendEquiv` across distinct PC types (`UnifiedCompiled.UnifiedPC`
vs `Proof.PC`), for both `persistent ∈ {false, true}`, arbitrary `reachTS`, arbitrary `CellWrites`,
arbitrary real inputs `vals`, and any `SharedUnifiedInit s₀`. -/
theorem tritonDist_unified_equiv_tileScale_crossFrontend (persistent : Bool) (reachTS : ShmemReach)
    (wD wTS : CellWrites) (vals : MoEInput) (s₀ : DistState) (hClr : SharedUnifiedInit s₀) :
    DistCrossFrontendEquiv (tritonDistUnifiedProjection persistent wD)
      (tileScaleMoEARProjection .sys Bool.true reachTS wTS) vals vals s₀ := by
  obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := UnifiedCompiled.unified_completes persistent vals wD hClr.1
  obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := Proof.ts_completes reachTS wTS vals s₀ hClr.2
  exact ⟨UnifiedCompiled.unifiedLaunch persistent vals wD,
    Proof.tsLaunch .sys Bool.true reachTS wTS vals,
    rfl, rfl, rfl,
    ⟨fD.mem.cell, schedD, fD, hRunD, hDoneD, rfl⟩,
    ⟨fTS.mem.cell, schedTS, fTS, hRunTS, hDoneTS, rfl⟩,
    tritonDist_unified_equiv_tileScale_distEquiv persistent reachTS wD wTS vals s₀ hClr⟩

/-- **Full Safe Multi-Rank Cross-Frontend Equivalence Bundle:**
Combines `Safe` (`SoundLaunch`, `DRF`, `¬ Fault`), `Completes`, `CanCompleteFromEveryPrefix`,
static S5 `scopeConsistent` on TileScale, `DistEquiv`, and `DistCrossFrontendEquiv`. -/
theorem tritonDist_unified_tileScale_safe_crossFrontend (persistent : Bool) (reachTS : ShmemReach)
    (wD wTS : CellWrites) (vals : MoEInput) (s₀ : DistState) (hClr : SharedUnifiedInit s₀) :
    Safe (UnifiedCompiled.unifiedLaunch persistent vals wD) s₀ ∧
    Safe (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    Completes (UnifiedCompiled.unifiedLaunch persistent vals wD) s₀ ∧
    Completes (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    CanCompleteFromEveryPrefix (UnifiedCompiled.unifiedLaunch persistent vals wD) s₀ ∧
    CanCompleteFromEveryPrefix (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    scopeConsistent reachTS (Proof.tsReliances .sys .sys) = Bool.true ∧
    DistEquiv (UnifiedCompiled.unifiedLaunch persistent vals wD)
      (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ observeSharedOutputs ∧
    DistCrossFrontendEquiv (tritonDistUnifiedProjection persistent wD)
      (tileScaleMoEARProjection .sys Bool.true reachTS wTS) vals vals s₀ :=
  ⟨UnifiedCompiled.unified_safe persistent vals wD hClr.1,
   Proof.ts_safe reachTS wTS vals s₀ hClr.2,
   UnifiedCompiled.unified_completes persistent vals wD hClr.1,
   Proof.ts_completes reachTS wTS vals s₀ hClr.2,
   UnifiedCompiled.unified_can_complete_from_every_prefix persistent vals wD hClr.1,
   Proof.ts_can_complete_from_every_prefix reachTS wTS vals s₀ hClr.2,
   Proof.tsScopeConsistent_sys reachTS,
   tritonDist_unified_equiv_tileScale_distEquiv persistent reachTS wD wTS vals s₀ hClr,
   tritonDist_unified_equiv_tileScale_crossFrontend persistent reachTS wD wTS vals s₀ hClr⟩

/-! ## 4. Parametric-`reach` Bridge to D5 8-Actor `RepairedDistributed.repLaunch` -/

/-- Real-valued observation of `symm_output_buffer` handling both `MemCell.real` (D5 8-actor)
and `.of .bf16 (some x)` (TileScale). -/
def readAnyReal (c : MemCell) : ℝ :=
  match c.readAs .real with
  | some (some x) => x
  | _ => bf16RealVal c

private theorem readAnyReal_real (x : ℝ) : readAnyReal (MemCell.real x) = x := by
  simp [readAnyReal, MemCell.real, MemCell.readAs, MemCell.of]

private theorem readAnyReal_bf16 (x : ℝ) : readAnyReal (.of .bf16 (some x)) = x := by
  simp [readAnyReal, bf16RealVal, Proof.readBF16Real?, MemCell.readAs, MemCell.of]

/-- Real-valued observation over all four shared `symm_output_buffer` addresses. -/
def observeSharedReals (mem : Addr → MemCell) (i : Fin sharedOutAddrs.length) : ℝ :=
  readAnyReal (mem (sharedOutAddrs.get i))

/-- **Parametric-`reach` bridge to D5 8-actor `Repaired.repLaunch`:**
For arbitrary `reachD, reachTS : ShmemReach`, arbitrary `wD, wTS : CellWrites`, arbitrary real
post-GEMM `vals`, and any `SharedRepairedInit s₀`, BOTH D5 8-actor `repLaunch` and TileScale
`tsLaunch` are `Safe`, `Completes`, `CanCompleteFromEveryPrefix`, satisfy `DistEquiv` under
real-value observation `observeSharedReals`, and agree coordinate-by-coordinate with S7.3
`Reference.output sharedRankOrder` on every completed run. -/
theorem tritonDist_repaired8_agree_with_tileScale (reachD reachTS : ShmemReach)
    (wD wTS : CellWrites) (vals : MoEInput) (s₀ : DistState) (hClr : SharedRepairedInit s₀) :
    Safe (Repaired.repLaunch vals reachD wD) s₀ ∧
    Safe (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    Completes (Repaired.repLaunch vals reachD wD) s₀ ∧
    Completes (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    CanCompleteFromEveryPrefix (Repaired.repLaunch vals reachD wD) s₀ ∧
    CanCompleteFromEveryPrefix (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    DistEquiv (Repaired.repLaunch vals reachD wD)
      (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ observeSharedReals ∧
    (∀ schedD fD schedTS fTS,
      Run (Repaired.repLaunch vals reachD wD) ((Repaired.repLaunch vals reachD wD).initial s₀) schedD fD →
      Complete fD →
      Run (Proof.tsLaunch .sys Bool.true reachTS wTS vals)
        ((Proof.tsLaunch .sys Bool.true reachTS wTS vals).initial s₀) schedTS fTS →
      Complete fTS →
      ∀ dst col : Fin 2,
        Contract.readReal (fD.mem.cell (Contract.outCell dst.val col.val)) =
          bf16RealVal (fTS.mem.cell (Proof.outAddr dst col)) ∧
        bf16RealVal (fTS.mem.cell (Proof.outAddr dst col)) =
          Reference.output sharedRankOrder (Proof.toRefRows vals) dst (0, col)) := by
  have hD := Repaired.d5_moe_reduce_ar vals reachD wD hClr.1
  have hTS := Proof.ts_moe_reduce_ar reachTS wTS vals s₀ hClr.2
  have hValAgree : ∀ schedD fD schedTS fTS,
      Run (Repaired.repLaunch vals reachD wD) ((Repaired.repLaunch vals reachD wD).initial s₀) schedD fD →
      Complete fD →
      Run (Proof.tsLaunch .sys Bool.true reachTS wTS vals)
        ((Proof.tsLaunch .sys Bool.true reachTS wTS vals).initial s₀) schedTS fTS →
      Complete fTS →
      ∀ dst col : Fin 2,
        Contract.readReal (fD.mem.cell (Contract.outCell dst.val col.val)) =
          bf16RealVal (fTS.mem.cell (Proof.outAddr dst col)) ∧
        bf16RealVal (fTS.mem.cell (Proof.outAddr dst col)) =
          Reference.output sharedRankOrder (Proof.toRefRows vals) dst (0, col) := by
    intro schedD fD schedTS fTS hRunD hDoneD hRunTS hDoneTS dst col
    have hPD := (Repaired.d5_post vals reachD wD hClr.1 hRunD hDoneD).1 dst col
    have hPTS := (Proof.ts_post hClr.2 hRunTS hDoneTS).1 dst col
    rw [hPD, hPTS, Contract.readReal_real, bf16RealVal_of]
    exact ⟨rfl, rfl⟩
  have hDistEq : DistEquiv (Repaired.repLaunch vals reachD wD)
      (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ observeSharedReals := by
    intro out
    constructor
    · rintro ⟨schedD, fD, hRunD, hDoneD, rfl⟩
      obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := hTS.2.1
      refine ⟨schedTS, fTS, hRunTS, hDoneTS, ?_⟩
      funext i
      have hPD := (Repaired.d5_post vals reachD wD hClr.1 hRunD hDoneD).1
      have hPTS := (Proof.ts_post hClr.2 hRunTS hDoneTS).1
      fin_cases i
      · change readAnyReal (fTS.mem.cell (Proof.outAddr 0 0)) =
            readAnyReal (fD.mem.cell (Contract.outCell (0 : Fin 2).val (0 : Fin 2).val))
        rw [hPD 0 0, hPTS 0 0, readAnyReal_real, readAnyReal_bf16]; rfl
      · change readAnyReal (fTS.mem.cell (Proof.outAddr 0 1)) =
            readAnyReal (fD.mem.cell (Contract.outCell (0 : Fin 2).val (1 : Fin 2).val))
        rw [hPD 0 1, hPTS 0 1, readAnyReal_real, readAnyReal_bf16]; rfl
      · change readAnyReal (fTS.mem.cell (Proof.outAddr 1 0)) =
            readAnyReal (fD.mem.cell (Contract.outCell (1 : Fin 2).val (0 : Fin 2).val))
        rw [hPD 1 0, hPTS 1 0, readAnyReal_real, readAnyReal_bf16]; rfl
      · change readAnyReal (fTS.mem.cell (Proof.outAddr 1 1)) =
            readAnyReal (fD.mem.cell (Contract.outCell (1 : Fin 2).val (1 : Fin 2).val))
        rw [hPD 1 1, hPTS 1 1, readAnyReal_real, readAnyReal_bf16]; rfl
    · rintro ⟨schedTS, fTS, hRunTS, hDoneTS, rfl⟩
      obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := hD.2.1
      refine ⟨schedD, fD, hRunD, hDoneD, ?_⟩
      funext i
      have hPD := (Repaired.d5_post vals reachD wD hClr.1 hRunD hDoneD).1
      have hPTS := (Proof.ts_post hClr.2 hRunTS hDoneTS).1
      fin_cases i
      · change readAnyReal (fD.mem.cell (Contract.outCell (0 : Fin 2).val (0 : Fin 2).val)) =
            readAnyReal (fTS.mem.cell (Proof.outAddr 0 0))
        rw [hPD 0 0, hPTS 0 0, readAnyReal_real, readAnyReal_bf16]; rfl
      · change readAnyReal (fD.mem.cell (Contract.outCell (0 : Fin 2).val (1 : Fin 2).val)) =
            readAnyReal (fTS.mem.cell (Proof.outAddr 0 1))
        rw [hPD 0 1, hPTS 0 1, readAnyReal_real, readAnyReal_bf16]; rfl
      · change readAnyReal (fD.mem.cell (Contract.outCell (1 : Fin 2).val (0 : Fin 2).val)) =
            readAnyReal (fTS.mem.cell (Proof.outAddr 1 0))
        rw [hPD 1 0, hPTS 1 0, readAnyReal_real, readAnyReal_bf16]; rfl
      · change readAnyReal (fD.mem.cell (Contract.outCell (1 : Fin 2).val (1 : Fin 2).val)) =
            readAnyReal (fTS.mem.cell (Proof.outAddr 1 1))
        rw [hPD 1 1, hPTS 1 1, readAnyReal_real, readAnyReal_bf16]; rfl
  exact ⟨hD.1.1, hTS.1.1, hD.2.1, hTS.2.1, hD.2.2, hTS.2.2.1, hDistEq, hValAgree⟩

/-! ## 5. Explicit Software Nearest-Even BF16 Agreement -/

/-- Under BF16 representability premises, every completed D5 compiled unified run and every
completed TileScale run produce identical `symm_output_buffer[col]` cells equal to the exact
software nearest-even BF16 tree
`FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1)) (FP.add .ieeeValue (words 1 0) (words 1 1))`. -/
theorem tritonDist_tileScale_bf16_exact_agree {persistent : Bool} {reachTS : ShmemReach}
    {wD wTS : CellWrites} (values : Fin 2 → Fin 2 → Fin 2 → Rat) (s₀ : DistState)
    (hClr : SharedUnifiedInit s₀)
    {schedD schedTS : Schedule}
    {fD : Config UnifiedCompiled.UnifiedPC} {fTS : Config Proof.PC}
    (hRunD : Run (UnifiedCompiled.unifiedLaunch persistent (fun r s c => (values r s c : ℝ)) wD)
      ((UnifiedCompiled.unifiedLaunch persistent (fun r s c => (values r s c : ℝ)) wD).initial s₀)
      schedD fD)
    (hDoneD : Complete fD)
    (hRunTS : Run (Proof.tsLaunch .sys Bool.true reachTS wTS (fun r s c => (values r s c : ℝ)))
      ((Proof.tsLaunch .sys Bool.true reachTS wTS (fun r s c => (values r s c : ℝ))).initial s₀)
      schedTS fTS)
    (hDoneTS : Complete fTS)
    (dst col : Fin 2)
    (words : Fin 2 → Fin 2 → T05.BF16.Word)
    (hFin : ∀ q j, (words q j).toRat? = some (values q j col))
    (hLocal : ∀ q, T05.BF16.Representable (values q 0 col + values q 1 col))
    (hRank : T05.BF16.Representable
      ((values 0 0 col + values 0 1 col) + (values 1 0 col + values 1 1 col))) :
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      fD.mem.cell (RepairedSourceConsumer.outCell dst.val col.val) = .of .bf16 (some (z : ℝ)) ∧
      fTS.mem.cell (Proof.outAddr dst col) = .of .bf16 (some (z : ℝ)) ∧
      fD.mem.cell (RepairedSourceConsumer.outCell dst.val col.val) =
        fTS.mem.cell (Proof.outAddr dst col) := by
  obtain ⟨z, hz, hTS⟩ :=
    Proof.ts_bf16_exact_coordinate values s₀ hClr.2 hRunTS hDoneTS dst col words hFin hLocal hRank
  have hAgree := (completed_unified_runs_agree_outputs hClr hRunD hDoneD hRunTS hDoneTS dst col).1
  exact ⟨z, hz, hAgree.trans hTS, hTS, hAgree⟩

#axiomsClean sharedRankOrder_covers
#axiomsClean sharedReductionTree_eq_reference
#axiomsClean completed_unified_runs_agree_outputs
#axiomsClean tritonDist_unified_equiv_tileScale_distEquiv
#axiomsClean tritonDist_unified_equiv_tileScale_crossFrontend
#axiomsClean tritonDist_unified_tileScale_safe_crossFrontend
#axiomsClean tritonDist_repaired8_agree_with_tileScale
#axiomsClean tritonDist_tileScale_bf16_exact_agree

/--
info: Trust assumptions used by tritonDist_unified_equiv_tileScale_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_unified_equiv_tileScale_distEquiv

/--
info: Trust assumptions used by tritonDist_unified_equiv_tileScale_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_unified_equiv_tileScale_crossFrontend

/--
info: Trust assumptions used by tritonDist_unified_tileScale_safe_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_unified_tileScale_safe_crossFrontend

/--
info: Trust assumptions used by tritonDist_repaired8_agree_with_tileScale:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_repaired8_agree_with_tileScale

/--
info: Trust assumptions used by tritonDist_tileScale_bf16_exact_agree:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_tileScale_bf16_exact_agree

end
end VeriTile.Bench.Equiv.MoeReduceAR
