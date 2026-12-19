import bench.equiv.moe_reduce_rs.Negative
import bench.tilelang.moe.moe_reduce_rs_proof.Check
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.17 (`#196`): Zero-Binder Concrete Witnesses for `Triton-distributed D4 ≡ TileScale moe_reduce_rs`

Zero-`open private`, zero-binder witnesses exercising:
1. `check_tritonDist_equiv_tileScale_fixture`: V0.1 `DistEquiv`, V2.2 `DistCrossFrontendEquiv`,
   `Safe`, `Completes`, and concrete readback `[[13, 19], [17, 21]]` on `#195`'s `fixtureRows`
   across mixed reaches (`.global` vs `.ownRank` and `.ownRank` vs `.ownRank`).
2. `check_compiled_a2a_equiv_tileScale`: concrete nonzero `HostFirstCall` (`[2,3,5,7]` / `[11,13,17,19]`,
   outputs `29` and `48`) bridging signed compiled D4 A2A (`reach = .global`, `N = 1`, FP16) with
   TileScale (`reach = .ownRank`, `N = 2`, BF16), `#print_trust_assumptions`: `none`.
3. `check_compiled_ring_equiv_tileScale`: concrete nonzero `HostFirstCall` bridging signed compiled
   D4 Ring (`reach = .ownRank`, `N = 1`, FP16) with TileScale, transparently carrying signed
   D4 A21 + A22 assumptions pinned via `#guard_msgs`.
4. `check_equiv_negatives`: zero-binder invocations of all four negative controls
   (`scopeDowngrade_breaks_safe_crossFrontend`, `wrongChunk_not_crossFrontendEquiv`,
   `missingWait_not_crossFrontendEquiv`, `bf16_reductionOrder_separates`).
-/

namespace VeriTile.Bench.Equiv.MoeReduceRS.Check

open VeriTile VeriTile.Triton VeriTile.Triton.FP VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.TileScale.MoeReduceRS
open VeriTile.Bench.TileScale.MoeReduceRS.Proof.Check

noncomputable section

/-- Shared clean initial state for both D4 and TileScale: all sync flags `0`,
all `symm_reduced_topk` cells initialized to BF16 `0` (matching `torch.zeros`). -/
def sharedCleanInit : DistState where
  numRanks := 2
  cell p :=
    if p.region = "symm_reduced_topk" then .of .bf16 (some 0)
    else .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

theorem sharedCleanInit_cleared : SharedClearedFlags sharedCleanInit := by
  refine ⟨?_, ?_⟩
  · exact {
      cntZero := fun r g => by simp [sharedCleanInit, Distributed.cntAddr]
      flagZero := fun r g => by simp [sharedCleanInit, Distributed.flagAddr]
      gridFlagZero := fun r g => by simp [sharedCleanInit, Distributed.gridFlagAddr]
      k11Zero := fun d src => by simp [sharedCleanInit, Distributed.k11Addr] }
  · exact {
      cntZero := fun r => by simp [sharedCleanInit, Proof.cntAddr]
      flagZero := fun r => by simp [sharedCleanInit, Proof.flagAddr]
      symmReadyZero := fun d src => by simp [sharedCleanInit, Proof.symmReadyAddr] }

/-- Zero-binder concrete witness: Triton-distributed D4 (`.global`) and TileScale (`.ownRank`)
satisfy `Safe`, `Completes`, `DistEquiv`, `DistCrossFrontendEquiv`, and both produce the exact
two-rank fixture outputs `[[13, 19], [17, 21]]` in explicit order `sharedRankOrder` / `Proof.tsSlotOrder`. -/
theorem check_tritonDist_equiv_tileScale_fixture :
    Safe (Distributed.launch Bool.true .global physWrites fixtureVals) sharedCleanInit ∧
    Safe (Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals) sharedCleanInit ∧
    DistEquiv (Distributed.launch Bool.true .global physWrites fixtureVals)
      (Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals) sharedCleanInit observeSharedOutputs ∧
    DistCrossFrontendEquiv (tritonDistMoEProjection .global physWrites)
      (tileScaleMoEProjection .sys Bool.true .ownRank physWrites) fixtureVals fixtureVals sharedCleanInit ∧
    (∃ schedD fD schedTS fTS,
      Run (Distributed.launch Bool.true .global physWrites fixtureVals)
        ((Distributed.launch Bool.true .global physWrites fixtureVals).initial sharedCleanInit) schedD fD ∧
      Complete fD ∧
      Run (Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals)
        ((Proof.tsLaunch .sys Bool.true .ownRank physWrites fixtureVals).initial sharedCleanInit) schedTS fTS ∧
      Complete fTS ∧
      fD.mem.cell (Distributed.outAddr 0 0) = .of .bf16 (some 13) ∧
      fD.mem.cell (Distributed.outAddr 0 1) = .of .bf16 (some 19) ∧
      fD.mem.cell (Distributed.outAddr 1 0) = .of .bf16 (some 17) ∧
      fD.mem.cell (Distributed.outAddr 1 1) = .of .bf16 (some 21) ∧
      (∀ r col : Fin 2, fD.mem.cell (Distributed.outAddr r col) = fTS.mem.cell (Proof.outAddr r col))) := by
  have hB := tritonDist_tileScale_safe_crossFrontend .global .ownRank physWrites physWrites
    fixtureVals sharedCleanInit sharedCleanInit_cleared
  obtain ⟨schedD, fD, hRunD, hDoneD, _⟩ := hB.2.2.1
  obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := hB.2.2.2.1
  have hAgree := completed_runs_agree_outputs sharedCleanInit_cleared hRunD hDoneD hRunTS hDoneTS
  have hRef : ∀ r col : Fin 2,
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) sharedRankOrder fixtureVals r (0, col) =
        (VeriTile.Bench.TileScale.MoeReduceRS.Kernels.fixtureExpected r col : ℝ) :=
    VeriTile.Bench.TileScale.MoeReduceRS.Kernels.fixture_matches_reference
  refine ⟨hB.1, hB.2.1, hB.2.2.2.2.2.2.2.1, hB.2.2.2.2.2.2.2.2,
    schedD, fD, schedTS, fTS, hRunD, hDoneD, hRunTS, hDoneTS, ?_, ?_, ?_, ?_,
    fun r col => (hAgree r col).1⟩
  · rw [(hAgree 0 0).1, (hAgree 0 0).2.1, hRef 0 0]; norm_num [VeriTile.Bench.TileScale.MoeReduceRS.Kernels.fixtureExpected]
  · rw [(hAgree 0 1).1, (hAgree 0 1).2.1, hRef 0 1]; norm_num [VeriTile.Bench.TileScale.MoeReduceRS.Kernels.fixtureExpected]
  · rw [(hAgree 1 0).1, (hAgree 1 0).2.1, hRef 1 0]; norm_num [VeriTile.Bench.TileScale.MoeReduceRS.Kernels.fixtureExpected]
  · rw [(hAgree 1 1).1, (hAgree 1 1).2.1, hRef 1 1]; norm_num [VeriTile.Bench.TileScale.MoeReduceRS.Kernels.fixtureExpected]

/-- Concrete nonzero `HostFirstCall` state matching D4's `D4ConsumerComposition` witness:
rank 0 `gemm_out` = `[2, 3, 5, 7]`, rank 1 `gemm_out` = `[11, 13, 17, 19]`,
exact reduce-scatter outputs `29` (rank 0) and `48` (rank 1). -/
def compiledFixtureHost : DistState where
  numRanks := 2
  cell q :=
    if q = VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr 0 0 then
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell 2
    else if q = VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr 0 1 then
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell 3
    else if q = VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr 0 2 then
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell 5
    else if q = VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr 0 3 then
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell 7
    else if q = VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr 1 0 then
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell 11
    else if q = VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr 1 1 then
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell 13
    else if q = VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr 1 2 then
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell 17
    else if q = VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr 1 3 then
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell 19
    else if q = VeriTile.Bench.MoeReduceRS.A2AConsumerWords.entryW 0 ∨
            q = VeriTile.Bench.MoeReduceRS.A2AConsumerWords.entryW 1 ∨
            q = VeriTile.Bench.MoeReduceRS.A2AConsumerWords.exitW 0 ∨
            q = VeriTile.Bench.MoeReduceRS.A2AConsumerWords.exitW 1 then
      .of .nat 0
    else
      .of .int 0
  context := VeriTile.Bench.MoeReduceRS.RingConsumerComplete.firstCall.context

private theorem compiledFixtureHost_firstCall : ConsumerComposition.HostFirstCall compiledFixtureHost where
  ranks := rfl
  counter r := by
    fin_cases r <;>
      simp [compiledFixtureHost, VeriTile.Bench.MoeReduceRS.RingConsumerSound.counterAddr,
        VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.entryW,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.exitW,
        VeriTile.Dist.Frontend.RegionHandoff.perCta]
  ready r := by
    fin_cases r <;>
      simp [compiledFixtureHost, VeriTile.Bench.MoeReduceRS.RingConsumerSound.readyAddr,
        VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.entryW,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.exitW,
        VeriTile.Dist.Frontend.RegionHandoff.perCta]
  symmBarrier q i := by
    fin_cases q <;> fin_cases i <;>
      simp [compiledFixtureHost, VeriTile.Bench.MoeReduceRS.A2AConsumerRun.symmBarrier,
        VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.entryW,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.exitW,
        VeriTile.Dist.Frontend.RegionHandoff.perCta]
  symmSignal r seg := by
    fin_cases r <;> fin_cases seg <;>
      simp [compiledFixtureHost, VeriTile.Bench.MoeReduceRS.RingConsumerSound.symmSignalAddr,
        VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.entryW,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.exitW,
        VeriTile.Dist.Frontend.RegionHandoff.perCta]
  rsCounter r seg := by
    fin_cases r <;> fin_cases seg <;>
      simp [compiledFixtureHost, VeriTile.Bench.MoeReduceRS.RingConsumerSound.rsCounterAddr,
        VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.entryW,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.exitW,
        VeriTile.Dist.Frontend.RegionHandoff.perCta]
  handoff r := by
    fin_cases r <;>
      simp [compiledFixtureHost, VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.entryW,
        VeriTile.Bench.MoeReduceRS.A2AConsumerWords.exitW,
        VeriTile.Dist.Frontend.RegionHandoff.perCta, MemCell.readAs, MemCell.of]

private theorem compiledFixture_ref (r : Fin 2) :
    VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1)
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.canonOrder
      (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf compiledFixtureHost) r (0, 0) =
      if r = 0 then (29 : ℝ) else (48 : ℝ) := by
  unfold VeriTile.Bench.MoeReduceRS.Reference.output
    VeriTile.Bench.MoeReduceRS.RingConsumerImplements.canonOrder
    VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf
    VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.gv
  rw [reduceScatter_twoRanks]
  fin_cases r <;>
    simp [Fin.sum_univ_two, finProdFinEquiv, compiledFixtureHost,
      VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.gemmAddr,
      VeriTile.Bench.MoeReduceRS.RingConsumerFoot.gemmAddr,
      VeriTile.Bench.MoeReduceRS.RingConsumerImplements.fp16Cell,
      VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.fp16Val,
      MemCell.readAs, MemCell.of, FloatDType.storeValue, FloatDType.ofReal] <;>
    norm_num

/-- Zero-binder concrete witness bridging signed compiled D4 A2A (`reach = .global`, `N = 1`)
with TileScale (`reach = .ownRank`, `N = 2`): both complete and read back `29` (rank 0) and `48` (rank 1).
`#print_trust_assumptions`: `none`. -/
theorem check_compiled_a2a_equiv_tileScale :
    ∃ schedA fA schedTS fTS,
      Run (ConsumerComposition.hostLaunch Bool.true Bool.false physWrites)
        ((ConsumerComposition.hostLaunch Bool.true Bool.false physWrites).initial
          (ConsumerComposition.hostInstalled Bool.true compiledFixtureHost)) schedA fA ∧
      Complete fA ∧
      Run (Proof.tsLaunch .sys Bool.true .ownRank physWrites
        (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf compiledFixtureHost)))
        ((Proof.tsLaunch .sys Bool.true .ownRank physWrites
          (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf compiledFixtureHost))).initial
          sharedCleanInit) schedTS fTS ∧
      Complete fTS ∧
      VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.fp16Val
        ((ConsumerComposition.hostOutputMem Bool.true fA.mem).cell
          (VeriTile.Bench.MoeReduceRS.RingConsumerFoot.outAddr 0 0)) = 29 ∧
      bf16RealVal (fTS.mem.cell (Proof.outAddr 0 0)) = 29 ∧
      VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.fp16Val
        ((ConsumerComposition.hostOutputMem Bool.true fA.mem).cell
          (VeriTile.Bench.MoeReduceRS.RingConsumerFoot.outAddr 1 0)) = 48 ∧
      bf16RealVal (fTS.mem.cell (Proof.outAddr 1 0)) = 48 := by
  obtain ⟨_, _, hcompA, hcompTS, hAgree⟩ :=
    tritonDist_compiled_a2a_agree_with_tileScale Bool.false .ownRank physWrites physWrites
      compiledFixtureHost_firstCall sharedCleanInit_cleared.2
  obtain ⟨schedA, fA, hRunA, hDoneA, _⟩ := hcompA
  obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := hcompTS
  have h0 := hAgree schedA fA schedTS fTS hRunA hDoneA hRunTS hDoneTS 0
  have h1 := hAgree schedA fA schedTS fTS hRunA hDoneA hRunTS hDoneTS 1
  simp only [Fin.val_zero, Fin.val_one] at h0 h1
  refine ⟨schedA, fA, schedTS, fTS, hRunA, hDoneA, hRunTS, hDoneTS, ?_, ?_, ?_, ?_⟩
  · rw [h0.1, h0.2, compiledFixture_ref 0]; simp
  · rw [h0.2, compiledFixture_ref 0]; simp
  · rw [h1.1, h1.2, compiledFixture_ref 1]; simp
  · rw [h1.2, compiledFixture_ref 1]; simp

/-- Zero-binder concrete witness bridging signed compiled D4 Ring (`reach = .ownRank`, `N = 1`)
with TileScale (`reach = .ownRank`, `N = 2`), transparently carrying A21 + A22. -/
theorem check_compiled_ring_equiv_tileScale
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ∃ schedR fR schedTS fTS,
      Run (ConsumerComposition.hostLaunch Bool.false Bool.false physWrites)
        ((ConsumerComposition.hostLaunch Bool.false Bool.false physWrites).initial
          (ConsumerComposition.hostInstalled Bool.false compiledFixtureHost)) schedR fR ∧
      Complete fR ∧
      Run (Proof.tsLaunch .sys Bool.true .ownRank physWrites
        (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf compiledFixtureHost)))
        ((Proof.tsLaunch .sys Bool.true .ownRank physWrites
          (embedN1 (VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.rowsOf compiledFixtureHost))).initial
          sharedCleanInit) schedTS fTS ∧
      Complete fTS ∧
      VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.fp16Val
        ((ConsumerComposition.hostOutputMem Bool.false fR.mem).cell
          (VeriTile.Bench.MoeReduceRS.RingConsumerFoot.outAddr 0 0)) = 29 ∧
      bf16RealVal (fTS.mem.cell (Proof.outAddr 0 0)) = 29 ∧
      VeriTile.Bench.MoeReduceRS.A2AConsumerPayload.fp16Val
        ((ConsumerComposition.hostOutputMem Bool.false fR.mem).cell
          (VeriTile.Bench.MoeReduceRS.RingConsumerFoot.outAddr 1 0)) = 48 ∧
      bf16RealVal (fTS.mem.cell (Proof.outAddr 1 0)) = 48 := by
  obtain ⟨_, _, hcompR, hcompTS, hAgree⟩ :=
    tritonDist_compiled_ring_agree_with_tileScale Bool.false .ownRank physWrites physWrites
      compiledFixtureHost_firstCall sharedCleanInit_cleared.2 fsrc wsrc
  obtain ⟨schedR, fR, hRunR, hDoneR, _⟩ := hcompR
  obtain ⟨schedTS, fTS, hRunTS, hDoneTS, _⟩ := hcompTS
  have h0 := hAgree schedR fR schedTS fTS hRunR hDoneR hRunTS hDoneTS 0
  have h1 := hAgree schedR fR schedTS fTS hRunR hDoneR hRunTS hDoneTS 1
  simp only [Fin.val_zero, Fin.val_one] at h0 h1
  refine ⟨schedR, fR, schedTS, fTS, hRunR, hDoneR, hRunTS, hDoneTS, ?_, ?_, ?_, ?_⟩
  · rw [h0.1, h0.2, compiledFixture_ref 0]; simp
  · rw [h0.2, compiledFixture_ref 0]; simp
  · rw [h1.1, h1.2, compiledFixture_ref 1]; simp
  · rw [h1.2, compiledFixture_ref 1]; simp

/-- Zero-binder concrete witness invoking all four negative controls on `fixtureVals` / `sharedCleanInit`. -/
theorem check_equiv_negatives :
    (scopeConsistent .ownRank (Proof.tsReliances .gpu .gpu) = Bool.false ∧
      ¬ DRF (Proof.tsLaunch .gpu Bool.true .ownRank physWrites fixtureVals) sharedCleanInit ∧
      ¬ (Safe (Distributed.launch Bool.true .global physWrites fixtureVals) sharedCleanInit ∧
         Safe (Proof.tsLaunch .gpu Bool.true .ownRank physWrites fixtureVals) sharedCleanInit ∧
         DistCrossFrontendEquiv (tritonDistMoEProjection .global physWrites)
           (tileScaleMoEProjection .gpu Bool.true .ownRank physWrites)
           fixtureVals fixtureVals sharedCleanInit)) ∧
    ¬ DistCrossFrontendEquiv (tritonDistMoEProjection .global physWrites)
        (tileScaleMoEProjection .sys Bool.true .ownRank physWrites)
        fixtureVals (swappedVals fixtureVals) sharedCleanInit ∧
    ¬ DistCrossFrontendEquiv (tritonDistMoEProjection .global physWrites)
        (tileScaleNoWaitProjection .ownRank physWrites)
        fixtureVals fixtureVals sharedCleanInit ∧
    (let w256 := FP.round .bf16 .ieeeValue (256 : Rat) Bool.false
     let w1 := FP.round .bf16 .ieeeValue (1 : Rat) Bool.false
     FP.add .ieeeValue (FP.add .ieeeValue w256 w1) w1 ≠
       FP.add .ieeeValue w256 (FP.add .ieeeValue w1 w1)) := by
  refine ⟨scopeDowngrade_breaks_safe_crossFrontend .global .ownRank physWrites physWrites
      fixtureVals sharedCleanInit sharedCleanInit_cleared, ?_, ?_,
    bf16_reductionOrder_separates.2.2⟩
  · apply wrongChunk_not_crossFrontendEquiv .global .ownRank physWrites physWrites
      fixtureVals sharedCleanInit sharedCleanInit_cleared
    unfold VeriTile.Bench.MoeReduceRS.Reference.output sharedRankOrder swappedVals
    rw [reduceScatter_twoRanks, reduceScatter_twoRanks]
    norm_num [Fin.sum_univ_two, finProdFinEquiv, fixtureVals,
      VeriTile.Bench.TileScale.MoeReduceRS.Kernels.fixtureRows, Proof.otherRank]
  · apply missingWait_not_crossFrontendEquiv .global .ownRank physWrites physWrites
      fixtureVals sharedCleanInit sharedCleanInit_cleared
    · intro col; simp [sharedCleanInit, Proof.symmAddr]
    · norm_num [fixtureVals, VeriTile.Bench.TileScale.MoeReduceRS.Kernels.fixtureRows]

#axiomsClean check_tritonDist_equiv_tileScale_fixture
#axiomsClean check_compiled_a2a_equiv_tileScale
#axiomsClean check_compiled_ring_equiv_tileScale
#axiomsClean check_equiv_negatives

/--
info: Trust assumptions used by check_tritonDist_equiv_tileScale_fixture:
  none
-/
#guard_msgs in
#print_trust_assumptions check_tritonDist_equiv_tileScale_fixture

/--
info: Trust assumptions used by check_compiled_a2a_equiv_tileScale:
  none
-/
#guard_msgs in
#print_trust_assumptions check_compiled_a2a_equiv_tileScale

/--
info: Trust assumptions used by check_compiled_ring_equiv_tileScale:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions check_compiled_ring_equiv_tileScale

/--
info: Trust assumptions used by check_equiv_negatives:
  none
-/
#guard_msgs in
#print_trust_assumptions check_equiv_negatives

end
end VeriTile.Bench.Equiv.MoeReduceRS.Check
