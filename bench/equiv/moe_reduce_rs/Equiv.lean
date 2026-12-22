import bench.tilelang.moe.moe_reduce_rs_proof.Proofs
import bench.dist.moe.moe_reduce_rs.Proofs.Distributed
import bench.dist.moe.moe_reduce_rs.Proofs.ConsumerComposition
import VeriTile.Equiv.CrossFrontendSegments
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.17 (`#196`): Multi-Rank Equivalence `Triton-distributed D4 ≡ TileScale moe_reduce_rs`

Establishes cross-frontend multi-rank equivalence between the Triton-distributed D4
`moe_reduce_rs` implementation (`#187`) and the TileScale `moe_reduce_rs` implementation
(`#195` / `#196`), on both shared observable physical output cells (`outAddr r col`) and
explicit reduction order (`ReduceOrder`), across arbitrary schedules and reaches:

1. **V0.1 `DistEquiv` (`tritonDist_equiv_tileScale_distEquiv`):**
   Proves `VeriTile.Dist.DistEquiv` between Triton-distributed D4's 14-actor full-mesh launch
   (`Distributed.launch Bool.true reachD wD vals`) and TileScale's 6-actor launch
   (`tsLaunch .sys Bool.true reachTS wTS vals`) on all four shared physical output addresses
   `outAddr r col = ⟨.global r.val, "moe_out", col.val⟩` (`r, col : Fin 2`), for arbitrary
   `reachD, reachTS : ShmemReach`, arbitrary `wD, wTS : CellWrites`, arbitrary real post-GEMM
   inputs `vals`, and any initial state `s₀` satisfying `SharedClearedFlags s₀`.
   `#print_trust_assumptions`: `none`.

2. **V2.2 `DistCrossFrontendEquiv` (`tritonDist_equiv_tileScale_crossFrontend`,
   `tritonDist_tileScale_safe_crossFrontend`):**
   Instantiates `VeriTile.Equiv.DistFrontendSemantics` and `VeriTile.Equiv.DistSegmentProjection`
   for both frontends (with distinct PC types `Distributed.PC` vs `TileScale.MoeReduceRS.Proof.PC`),
   proves `DistCrossFrontendEquiv`, and bundles `Safe` (hence `DRF` and `¬ Fault`), `Completes`,
   `CanCompleteFromEveryPrefix`, and explicit reduction-order agreement (`sharedRankOrder` +
   `tsSlotOrder`).
   *Adequacy note:* Because TileScale front-end admission (`#1606`, landed 2026-12-20 via #2375)
   has no lowering to a `Dist.Launch` yet and D4's
   14-actor full-mesh launch is a hand-built abstract model, both `DistFrontendSemantics.complete`
   relations are defined from their lowered `Dist.Launch`, so `DistSegmentProjection.adequate`
   holds by construction of the adapter.

3. **Explicit BF16 exactness agreement (`tritonDist_tileScale_bf16_exact_agree`):**
   Under BF16 representability premises, every completed D4 run and every completed TileScale run
   agree cell-for-cell on all 4 `outAddr r col` cells and match the exact software nearest-even
   BF16 tree `FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1)) (FP.add .ieeeValue (words 1 0) (words 1 1))`.

4. **Bridges to signed compiled D4 consumers (`ConsumerComposition`):**
   - `tritonDist_compiled_a2a_agree_with_tileScale`: connects signed compiled D4 A2A
     (`hostLaunch Bool.true keep wD`, `reach = .global`, `N = 1`, FP16) with TileScale
     (`tsLaunch .sys Bool.true reachTS wTS`, arbitrary `reachTS`, `N = 2`, BF16) on column `0`,
     with `#print_trust_assumptions`: `none`.
   - `tritonDist_compiled_ring_agree_with_tileScale`: connects signed compiled D4 Ring
     (`hostLaunch Bool.false keep wD`, `reach = .ownRank`, `N = 1`, FP16) with TileScale
     on column `0`, transparently carrying signed D4 assumptions A21
     (`d4_ring_signal_fence_cumulative`) and A22 (`d4_ring_signal_wait_acquire`), pinned via
     `#guard_msgs in #print_trust_assumptions`.
-/

namespace VeriTile.Bench.Equiv.MoeReduceRS

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.TileScale.MoeReduceRS
open scoped BigOperators

noncomputable section

/-! ## 1. Shared Observable Output Interface and Explicit Reduction Order -/

/-- Shared post-GEMM real input specification: `[rank][token][slot][col]`. -/
abbrev MoEInput := Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ

/-- The four shared physical output addresses across both ranks and both hidden columns. -/
def sharedOutAddrs : List Addr :=
  [Proof.outAddr 0 0, Proof.outAddr 0 1, Proof.outAddr 1 0, Proof.outAddr 1 1]

/-- Both frontends write to the exact same physical `moe_out` addresses on every rank and column. -/
theorem sharedOutAddr_eq_d4 (r col : Fin 2) : Distributed.outAddr r col = Proof.outAddr r col := rfl

/-- Shared multi-rank observation function over the four `moe_out` cells. -/
def observeSharedOutputs (mem : Addr → MemCell) (i : Fin sharedOutAddrs.length) : MemCell :=
  mem (sharedOutAddrs.get i)

/-- Combined clean-start flag precondition for both Triton-distributed D4 and TileScale launches. -/
def SharedClearedFlags (s₀ : DistState) : Prop :=
  Distributed.ClearedD4Flags s₀ ∧ Proof.ClearedTSFlags s₀

/-- Explicit cross-rank reduction order shared by both frontends: rank `0` added before rank `1`. -/
def sharedRankOrder : Fin 2 → Fin 1 × Fin 2 → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

theorem sharedRankOrder_eq_ts : sharedRankOrder = Proof.tsRankOrder := rfl

theorem sharedRankOrder_covers (r : Fin 2) (c : Fin 1 × Fin 2) : (sharedRankOrder r c).Covers :=
  Proof.tsSlotOrder_covers

/-- Explicit two-level reduction value (slot `0 + slot 1` per rank, then rank `0 + rank 1`)
equals signed `Reference.output (chunk := 1) sharedRankOrder`. -/
theorem sharedReductionTree_eq_reference (vals : MoEInput) (r col : Fin 2) :
    (sharedRankOrder r (0, col)).eval
      (fun src => Proof.tsSlotOrder.eval (fun slot => vals src r slot col)) =
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder vals r (0, col) := by
  unfold VeriTile.Bench.MoeReduceRS.Reference.output sharedRankOrder
  rw [reduceScatter_twoRanks]
  simp [Proof.tsSlotOrder, ReduceOrder.eval, Fin.sum_univ_two, finProdFinEquiv]

/-! ## 2. Direct V0.1 `DistEquiv` (Triton-Distributed D4 14-Actor ≡ TileScale 6-Actor) -/

/-- Completed runs of Triton-distributed D4 and TileScale agree cell-for-cell on every
`outAddr r col` (`r, col : Fin 2`) and on the explicit two-level reduction order. -/
theorem completed_runs_agree_outputs {reachD reachTS : ShmemReach} {wD wTS : CellWrites}
    {vals : MoEInput} {s₀ : DistState} (hClr : SharedClearedFlags s₀)
    {schedD schedTS : Schedule} {fD : Config Distributed.PC} {fTS : Config Proof.PC}
    (hRunD : Run (Distributed.launch Bool.true reachD wD vals)
      ((Distributed.launch Bool.true reachD wD vals).initial s₀) schedD fD)
    (hDoneD : Complete fD)
    (hRunTS : Run (Proof.tsLaunch .sys Bool.true reachTS wTS vals)
      ((Proof.tsLaunch .sys Bool.true reachTS wTS vals).initial s₀) schedTS fTS)
    (hDoneTS : Complete fTS) :
    (∀ r col : Fin 2,
      fD.mem.cell (Distributed.outAddr r col) = fTS.mem.cell (Proof.outAddr r col) ∧
      fTS.mem.cell (Proof.outAddr r col) =
        .of .bf16 (some (VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1)
          sharedRankOrder vals r (0, col))) ∧
      fTS.mem.cell (Proof.outAddr r col) =
        .of .bf16 (some ((sharedRankOrder r (0, col)).eval
          (fun src => Proof.tsSlotOrder.eval (fun slot => vals src r slot col))))) := by
  have hPostD := (Distributed.d4_post hClr.1 hRunD hDoneD).1
  have hPostTS := Proof.ts_post hClr.2 hRunTS hDoneTS
  intro r col
  have hD := hPostD r col
  have hT1 := hPostTS.1 r col
  have hT2 := hPostTS.2.1 r col
  refine ⟨?_, hT1, hT2⟩
  rw [hD, hT1]; rfl

/-- Helper: cell equality at all 4 `(r, col)` implies equality of `observeSharedOutputs`. -/
theorem observeSharedOutputs_eq_of_cells {m1 m2 : Addr → MemCell}
    (h : ∀ r col : Fin 2, m1 (Proof.outAddr r col) = m2 (Proof.outAddr r col)) :
    observeSharedOutputs m1 = observeSharedOutputs m2 := by
  funext i
  fin_cases i
  · exact h 0 0
  · exact h 0 1
  · exact h 1 0
  · exact h 1 1

/-- **Headline V0.1 `DistEquiv` theorem:**
Triton-distributed D4 (`Distributed.launch Bool.true reachD wD vals`) and TileScale `moe_reduce_rs`
(`Proof.tsLaunch .sys Bool.true reachTS wTS vals`) satisfy signed `VeriTile.Dist.DistEquiv`
on all 4 shared physical output cells `outAddr r col` (`r, col : Fin 2`), for arbitrary
`reachD, reachTS : ShmemReach`, arbitrary `wD, wTS : CellWrites`, arbitrary `vals : MoEInput`,
and any `s₀` satisfying `SharedClearedFlags s₀`. -/
theorem tritonDist_equiv_tileScale_distEquiv (reachD reachTS : ShmemReach) (wD wTS : CellWrites)
    (vals : MoEInput) (s₀ : DistState) (hClr : SharedClearedFlags s₀) :
    DistEquiv (Distributed.launch Bool.true reachD wD vals)
      (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ observeSharedOutputs := by
  intro out
  constructor
  · rintro ⟨schedD, fD, hRunD, hDoneD, rfl⟩
    obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := Proof.ts_completes reachTS wTS vals s₀ hClr.2
    refine ⟨schedTS, fTS, hRunTS, hDoneTS, ?_⟩
    exact observeSharedOutputs_eq_of_cells fun r col =>
      ((completed_runs_agree_outputs hClr hRunD hDoneD hRunTS hDoneTS r col).1).symm
  · rintro ⟨schedTS, fTS, hRunTS, hDoneTS, rfl⟩
    obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := Distributed.d4_completes reachD wD vals s₀ hClr.1
    refine ⟨schedD, fD, hRunD, hDoneD, ?_⟩
    exact observeSharedOutputs_eq_of_cells fun r col =>
      (completed_runs_agree_outputs hClr hRunD hDoneD hRunTS hDoneTS r col).1

/-! ## 3. V2.2 `DistCrossFrontendEquiv` Adapters and Theorem -/

/-- Observable distributed frontend interface for Triton-distributed D4 (14-actor full-mesh).
*Adequacy note:* `complete` is defined from the lowered `Distributed.launch` model (hand-built abstract
model, no front-end elaboration). -/
def tritonDistMoEFrontend (reach : ShmemReach) (w : CellWrites) :
    DistFrontendSemantics MoEInput where
  outputs _ := sharedOutAddrs
  complete vals s mem :=
    ∃ sched final,
      Run (Distributed.launch Bool.true reach w vals)
        ((Distributed.launch Bool.true reach w vals).initial s) sched final ∧
      Complete final ∧ final.mem.cell = mem

/-- `DistSegmentProjection` for Triton-distributed D4 (adequacy holds by construction). -/
def tritonDistMoEProjection (reach : ShmemReach) (w : CellWrites) :
    DistSegmentProjection (P := Distributed.PC) (tritonDistMoEFrontend reach w) where
  lower vals := some (Distributed.launch Bool.true reach w vals)
  adequate vals l hl s mem := by
    cases hl
    exact Iff.rfl

/-- Observable distributed frontend interface for TileScale `moe_reduce_rs` (6-actor model).
*Adequacy note:* `complete` is defined from the lowered `Proof.tsLaunch` model (hand-written
transcription: `#1606` TileScale front-end admission landed via #2375, but there is no lowering
from an admitted program to a `Dist.Launch`). -/
def tileScaleMoEFrontend (crossScope : Scope) (prodRepair : Bool) (reach : ShmemReach)
    (w : CellWrites) : DistFrontendSemantics MoEInput where
  outputs _ := sharedOutAddrs
  complete vals s mem :=
    ∃ sched final,
      Run (Proof.tsLaunch crossScope prodRepair reach w vals)
        ((Proof.tsLaunch crossScope prodRepair reach w vals).initial s) sched final ∧
      Complete final ∧ final.mem.cell = mem

/-- `DistSegmentProjection` for TileScale `moe_reduce_rs` (adequacy holds by construction). -/
def tileScaleMoEProjection (crossScope : Scope) (prodRepair : Bool) (reach : ShmemReach)
    (w : CellWrites) :
    DistSegmentProjection (P := Proof.PC) (tileScaleMoEFrontend crossScope prodRepair reach w) where
  lower vals := some (Proof.tsLaunch crossScope prodRepair reach w vals)
  adequate vals l hl s mem := by
    cases hl
    exact Iff.rfl

/-- **Headline V2.2 `DistCrossFrontendEquiv` theorem:**
Triton-distributed D4 and TileScale `moe_reduce_rs` satisfy `VeriTile.Equiv.DistCrossFrontendEquiv`
across their distinct PC types (`Distributed.PC` vs `Proof.PC`), arbitrary reaches `reachD, reachTS`,
arbitrary `CellWrites`, arbitrary real inputs `vals`, and any `SharedClearedFlags s₀`. -/
theorem tritonDist_equiv_tileScale_crossFrontend (reachD reachTS : ShmemReach) (wD wTS : CellWrites)
    (vals : MoEInput) (s₀ : DistState) (hClr : SharedClearedFlags s₀) :
    DistCrossFrontendEquiv (tritonDistMoEProjection reachD wD)
      (tileScaleMoEProjection .sys Bool.true reachTS wTS) vals vals s₀ := by
  obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := Distributed.d4_completes reachD wD vals s₀ hClr.1
  obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := Proof.ts_completes reachTS wTS vals s₀ hClr.2
  exact ⟨Distributed.launch Bool.true reachD wD vals,
    Proof.tsLaunch .sys Bool.true reachTS wTS vals,
    rfl, rfl, rfl,
    ⟨fD.mem.cell, schedD, fD, hRunD, hDoneD, rfl⟩,
    ⟨fTS.mem.cell, schedTS, fTS, hRunTS, hDoneTS, rfl⟩,
    tritonDist_equiv_tileScale_distEquiv reachD reachTS wD wTS vals s₀ hClr⟩

/-- **Full Safe Multi-Rank Cross-Frontend Equivalence Bundle:**
Combines `Safe` (including `SoundLaunch`, `DRF`, `¬ Fault`), `Completes`,
`CanCompleteFromEveryPrefix`, `DistEquiv`, `DistCrossFrontendEquiv`, static S5
`scopeConsistent` on TileScale, and explicit reduction-order agreement (`sharedRankOrder` +
`Proof.tsSlotOrder`) for both frontends. -/
theorem tritonDist_tileScale_safe_crossFrontend (reachD reachTS : ShmemReach) (wD wTS : CellWrites)
    (vals : MoEInput) (s₀ : DistState) (hClr : SharedClearedFlags s₀) :
    Safe (Distributed.launch Bool.true reachD wD vals) s₀ ∧
    Safe (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    Completes (Distributed.launch Bool.true reachD wD vals) s₀ ∧
    Completes (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    CanCompleteFromEveryPrefix (Distributed.launch Bool.true reachD wD vals) s₀ ∧
    CanCompleteFromEveryPrefix (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ ∧
    scopeConsistent reachTS (Proof.tsReliances .sys .sys) = Bool.true ∧
    DistEquiv (Distributed.launch Bool.true reachD wD vals)
      (Proof.tsLaunch .sys Bool.true reachTS wTS vals) s₀ observeSharedOutputs ∧
    DistCrossFrontendEquiv (tritonDistMoEProjection reachD wD)
      (tileScaleMoEProjection .sys Bool.true reachTS wTS) vals vals s₀ :=
  ⟨(Distributed.d4_implements_all reachD wD vals s₀ hClr.1).1,
   Proof.ts_safe reachTS wTS vals s₀ hClr.2,
   Distributed.d4_completes reachD wD vals s₀ hClr.1,
   Proof.ts_completes reachTS wTS vals s₀ hClr.2,
   Distributed.d4_can_complete_from_every_prefix reachD wD vals s₀ hClr.1,
   Proof.ts_can_complete_from_every_prefix reachTS wTS vals s₀ hClr.2,
   Proof.tsScopeConsistent_sys reachTS,
   tritonDist_equiv_tileScale_distEquiv reachD reachTS wD wTS vals s₀ hClr,
   tritonDist_equiv_tileScale_crossFrontend reachD reachTS wD wTS vals s₀ hClr⟩

/-! ## 4. Explicit Software Nearest-Even BF16 Agreement -/

/-- Under BF16 representability premises, every completed D4 run and every completed TileScale run
produce identical `outAddr dst col` cells equal to the exact software nearest-even BF16 tree
`FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1)) (FP.add .ieeeValue (words 1 0) (words 1 1))`. -/
theorem tritonDist_tileScale_bf16_exact_agree {reachD reachTS : ShmemReach} {wD wTS : CellWrites}
    (values : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Rat) (s₀ : DistState)
    (hClr : SharedClearedFlags s₀)
    {schedD schedTS : Schedule} {fD : Config Distributed.PC} {fTS : Config Proof.PC}
    (hRunD : Run (Distributed.launch Bool.true reachD wD (fun r g s c => (values r g s c : ℝ)))
      ((Distributed.launch Bool.true reachD wD (fun r g s c => (values r g s c : ℝ))).initial s₀) schedD fD)
    (hDoneD : Complete fD)
    (hRunTS : Run (Proof.tsLaunch .sys Bool.true reachTS wTS (fun r tok s c => (values r tok s c : ℝ)))
      ((Proof.tsLaunch .sys Bool.true reachTS wTS (fun r tok s c => (values r tok s c : ℝ))).initial s₀)
      schedTS fTS)
    (hDoneTS : Complete fTS)
    (dst col : Fin 2)
    (words : Fin 2 → Fin 2 → T05.BF16.Word)
    (hFin : ∀ q j, (words q j).toRat? = some (values q dst j col))
    (hLocal : ∀ q, T05.BF16.Representable (values q dst 0 col + values q dst 1 col))
    (hRank : T05.BF16.Representable
      ((values 0 dst 0 col + values 0 dst 1 col) + (values 1 dst 0 col + values 1 dst 1 col))) :
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      fD.mem.cell (Distributed.outAddr dst col) = .of .bf16 (some (z : ℝ)) ∧
      fTS.mem.cell (Proof.outAddr dst col) = .of .bf16 (some (z : ℝ)) ∧
      fD.mem.cell (Distributed.outAddr dst col) = fTS.mem.cell (Proof.outAddr dst col) := by
  obtain ⟨z, hz, hD⟩ :=
    Distributed.d4_bf16_exact_coordinate values s₀ hClr.1 hRunD hDoneD dst col words hFin hLocal hRank
  obtain ⟨z', hz', hTS⟩ :=
    Proof.ts_bf16_exact_coordinate values s₀ hClr.2 hRunTS hDoneTS dst col words hFin hLocal hRank
  have hzz' : z = z' := Option.some.inj (hz.symm.trans hz')
  subst hzz'
  exact ⟨z, hz, hD, hTS, hD.trans hTS.symm⟩

/-! ## 5. Bridges to Signed Compiled D4 Consumers (`ConsumerComposition`) -/

/-- Embed `N = 1` compiled D4 post-GEMM rows into TileScale's `N = 2` input (column `0` holds the
compiled D4 value, column `1` is padded with `0`). -/
def embedN1 (valsN1 : Fin 2 → Fin 2 → Fin 2 → Fin 1 → ℝ) : MoEInput :=
  fun r tok slot col => if col = 0 then valsN1 r tok slot 0 else 0

/-- Extract the real payload stored in a `.bf16` cell (matching `A2AConsumerPayload.fp16Val`). -/
def bf16RealVal (c : MemCell) : ℝ :=
  match Proof.readBF16Real? c with
  | some x => x
  | none => 0

private theorem bf16RealVal_of (x : ℝ) : bf16RealVal (.of .bf16 (some x)) = x := by
  simp [bf16RealVal, Proof.readBF16Real?, MemCell.readAs, MemCell.of]

private theorem ref_embedN1_col0 (valsN1 : Fin 2 → Fin 2 → Fin 2 → Fin 1 → ℝ) (r : Fin 2) :
    VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) Proof.tsRankOrder (embedN1 valsN1) r (0, 0) =
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1)
        VeriTile.Bench.MoeReduceRS.RingConsumerImplements.canonOrder valsN1 r (0, 0) := by
  unfold VeriTile.Bench.MoeReduceRS.Reference.output Proof.tsRankOrder
    VeriTile.Bench.MoeReduceRS.RingConsumerImplements.canonOrder
  rw [reduceScatter_twoRanks, reduceScatter_twoRanks]
  simp [embedN1, Fin.sum_univ_two, finProdFinEquiv]

/-- **Bridge to Signed Compiled D4 A2A Consumer (`reach = .global`, `N = 1`, FP16, trust: `none`):**
On any shared `HostFirstCall hostMem` and clean TileScale initial state `s₀`, BOTH the signed
compiled D4 A2A host-call launch (`hostLaunch Bool.true keep wD`) and TileScale `moe_reduce_rs`
(`tsLaunch .sys Bool.true reachTS wTS (embedN1 (rowsOf hostMem))`) are `Safe` and `Completes`,
and for EVERY completed A2A run `fA` and EVERY completed TileScale run `fTS`, the A2A host output
at `RingConsumerFoot.outAddr r 0` and TileScale's output at `Proof.outAddr r 0` carry the exact same
real value `Reference.output canonOrder (rowsOf hostMem) r (0, 0)` on every rank `r : Fin 2`.
`#print_trust_assumptions`: `none`. -/
theorem tritonDist_compiled_a2a_agree_with_tileScale (keep : Bool) (reachTS : ShmemReach)
    (wD wTS : CellWrites) {hostMem s₀ : DistState}
    (hHost : ConsumerComposition.HostFirstCall hostMem) (hClr : Proof.ClearedTSFlags s₀) :
    Safe (ConsumerComposition.hostLaunch Bool.true keep wD) (ConsumerComposition.hostInstalled Bool.true hostMem) ∧
    Safe (Proof.tsLaunch .sys Bool.true reachTS wTS
      (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem))) s₀ ∧
    Completes (ConsumerComposition.hostLaunch Bool.true keep wD) (ConsumerComposition.hostInstalled Bool.true hostMem) ∧
    Completes (Proof.tsLaunch .sys Bool.true reachTS wTS
      (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem))) s₀ ∧
    (∀ schedA fA schedTS fTS,
      Run (ConsumerComposition.hostLaunch Bool.true keep wD)
        ((ConsumerComposition.hostLaunch Bool.true keep wD).initial (ConsumerComposition.hostInstalled Bool.true hostMem)) schedA fA →
      Complete fA →
      Run (Proof.tsLaunch .sys Bool.true reachTS wTS
        (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem)))
        ((Proof.tsLaunch .sys Bool.true reachTS wTS
          (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem))).initial s₀)
        schedTS fTS →
      Complete fTS →
      ∀ r : Fin 2,
        VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.fp16Val
          ((ConsumerComposition.hostOutputMem Bool.true fA.mem).cell
            (VeriTile.Bench.MoeReduceRS.RingConsumerFoot.outAddr r 0)) =
          bf16RealVal (fTS.mem.cell (Proof.outAddr r 0)) ∧
        bf16RealVal (fTS.mem.cell (Proof.outAddr r 0)) =
          VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1)
            VeriTile.Bench.MoeReduceRS.RingConsumerImplements.canonOrder
            (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem) r (0, 0)) := by
  obtain ⟨_, himpA, hcompA, _⟩ := ConsumerComposition.d4_host_call_a2a keep wD hHost
  let vals := embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem)
  refine ⟨himpA.1, Proof.ts_safe reachTS wTS vals s₀ hClr,
    hcompA, Proof.ts_completes reachTS wTS vals s₀ hClr, ?_⟩
  intro schedA fA schedTS fTS hRunA hDoneA hRunTS hDoneTS r
  have hPostA := (himpA.2 schedA fA hRunA hDoneA).2.1 r
  have hPostTS := (Proof.ts_post hClr hRunTS hDoneTS).1 r 0
  have hTSVal : bf16RealVal (fTS.mem.cell (Proof.outAddr r 0)) =
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1)
        VeriTile.Bench.MoeReduceRS.RingConsumerImplements.canonOrder
        (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem) r (0, 0) := by
    rw [hPostTS, bf16RealVal_of]
    exact ref_embedN1_col0 _ r
  exact ⟨hPostA.trans hTSVal.symm, hTSVal⟩

/-- **Bridge to Signed Compiled D4 Ring Consumer (`reach = .ownRank`, `N = 1`, FP16, trust: A21 + A22):**
Connects the signed compiled D4 Ring host-call launch (`hostLaunch Bool.false keep wD`) with
TileScale `moe_reduce_rs` (`tsLaunch .sys Bool.true reachTS wTS`) on column `0`.
Transparently inherits the two signed D4 ring trust assumptions A21
(`d4_ring_signal_fence_cumulative`) and A22 (`d4_ring_signal_wait_acquire`). -/
theorem tritonDist_compiled_ring_agree_with_tileScale (keep : Bool) (reachTS : ShmemReach)
    (wD wTS : CellWrites) {hostMem s₀ : DistState}
    (hHost : ConsumerComposition.HostFirstCall hostMem) (hClr : Proof.ClearedTSFlags s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Safe (ConsumerComposition.hostLaunch Bool.false keep wD) (ConsumerComposition.hostInstalled Bool.false hostMem) ∧
    Safe (Proof.tsLaunch .sys Bool.true reachTS wTS
      (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem))) s₀ ∧
    Completes (ConsumerComposition.hostLaunch Bool.false keep wD) (ConsumerComposition.hostInstalled Bool.false hostMem) ∧
    Completes (Proof.tsLaunch .sys Bool.true reachTS wTS
      (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem))) s₀ ∧
    (∀ schedR fR schedTS fTS,
      Run (ConsumerComposition.hostLaunch Bool.false keep wD)
        ((ConsumerComposition.hostLaunch Bool.false keep wD).initial (ConsumerComposition.hostInstalled Bool.false hostMem)) schedR fR →
      Complete fR →
      Run (Proof.tsLaunch .sys Bool.true reachTS wTS
        (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem)))
        ((Proof.tsLaunch .sys Bool.true reachTS wTS
          (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem))).initial s₀)
        schedTS fTS →
      Complete fTS →
      ∀ r : Fin 2,
        VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.fp16Val
          ((ConsumerComposition.hostOutputMem Bool.false fR.mem).cell
            (VeriTile.Bench.MoeReduceRS.RingConsumerFoot.outAddr r 0)) =
          bf16RealVal (fTS.mem.cell (Proof.outAddr r 0)) ∧
        bf16RealVal (fTS.mem.cell (Proof.outAddr r 0)) =
          VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1)
            VeriTile.Bench.MoeReduceRS.RingConsumerImplements.canonOrder
            (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem) r (0, 0)) := by
  obtain ⟨_, himpR, hcompR, _⟩ := ConsumerComposition.d4_host_call_ring keep wD hHost fsrc wsrc
  let vals := embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem)
  refine ⟨himpR.1, Proof.ts_safe reachTS wTS vals s₀ hClr,
    hcompR, Proof.ts_completes reachTS wTS vals s₀ hClr, ?_⟩
  intro schedR fR schedTS fTS hRunR hDoneR hRunTS hDoneTS r
  have hPostR := (himpR.2 schedR fR hRunR hDoneR).2.1 r
  have hPostTS := (Proof.ts_post hClr hRunTS hDoneTS).1 r 0
  have hTSVal : bf16RealVal (fTS.mem.cell (Proof.outAddr r 0)) =
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1)
        VeriTile.Bench.MoeReduceRS.RingConsumerImplements.canonOrder
        (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf hostMem) r (0, 0) := by
    rw [hPostTS, bf16RealVal_of]
    exact ref_embedN1_col0 _ r
  exact ⟨hPostR.trans hTSVal.symm, hTSVal⟩

#axiomsClean sharedRankOrder_covers
#axiomsClean sharedReductionTree_eq_reference
#axiomsClean completed_runs_agree_outputs
#axiomsClean tritonDist_equiv_tileScale_distEquiv
#axiomsClean tritonDist_equiv_tileScale_crossFrontend
#axiomsClean tritonDist_tileScale_safe_crossFrontend
#axiomsClean tritonDist_tileScale_bf16_exact_agree
#axiomsClean tritonDist_compiled_a2a_agree_with_tileScale
#axiomsClean tritonDist_compiled_ring_agree_with_tileScale

/--
info: Trust assumptions used by tritonDist_equiv_tileScale_distEquiv:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_equiv_tileScale_distEquiv

/--
info: Trust assumptions used by tritonDist_equiv_tileScale_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_equiv_tileScale_crossFrontend

/--
info: Trust assumptions used by tritonDist_tileScale_safe_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_tileScale_safe_crossFrontend

/--
info: Trust assumptions used by tritonDist_compiled_a2a_agree_with_tileScale:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonDist_compiled_a2a_agree_with_tileScale

/--
info: Trust assumptions used by tritonDist_compiled_ring_agree_with_tileScale:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions tritonDist_compiled_ring_agree_with_tileScale

end
end VeriTile.Bench.Equiv.MoeReduceRS
