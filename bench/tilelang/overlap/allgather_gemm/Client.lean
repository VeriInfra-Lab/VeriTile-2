import bench.tilelang.overlap.allgather_gemm.Kernels
import bench.tilelang.overlap.allgather_gemm.Contract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-S.2 (`#291`): Public Client for TileScale `allgather_gemm`

Public-API-only client (no private openings, no unfinished proofs, no custom axioms,
and no `#guard`-only all-runs claims).
Exercises:
1. All TileScale primitive lowerings, S5 `scopeConsistent` positive & negative checks
   (repaired pull variant, original host `cuStreamWriteValue32` `LIT-b09`, weak/relaxed/volatile,
   cross-rank `gpu`, W1 `get_block`, and out-of-proof-table `_specialized` audit);
2. Original geometry & index defect proofs (`orig_straddling_tile_skips_remote_wait`,
   `orig_persistent_group_size_zero`);
3. Concrete 2-rank BF16-exact fixture, signed S7.1 `VeriTile.Dist.allGatherGemm` agreement,
   and reflected `VeriTile.Interp.Run.runGrid` tile-GEMM execution (`[19, 43]`, `[14, 30]`);
4. Unconditional kernel-checked 2-rank S4 positive bundle (`agGemm_fixed_correct`:
   `SoundLaunch`, `DRF`, `¬ Fault`, `Completes`, `CanCompleteFromEveryPrefix`,
   `ImplementsAll` against signed S7.1 `allGatherGemm`) plus all four single-change
   negative controls (`neg_origHostSignal_dataRace`, `neg_droppedWait_corrupts_output`,
   `neg_relaxedSignal_dataRace`, `neg_nonSymmetric_fault`).
-/

namespace VeriTile.Bench.TileScale.AllGatherGemm.Client

open VeriTile.Dist
open VeriTile.Bench.TileScale.AllGatherGemm.Kernels
open VeriTile.Bench.TileScale.AllGatherGemm.Contract

-- Reflected sequential tile-GEMM interpreter matches expected allgather-GEMM outputs.
#guard runTwoRankGemmInterp == some #[#[19.0, 43.0], #[14.0, 30.0]]

/-- Zero-binder S5 `scopeConsistent` positive and negative checks for both `.ownRank` and `.global`. -/
theorem client_scopeConsistent_checks :
    scopeConsistent .ownRank
      [fixedPullReliance (prodAgent 0) (gemmRemoteAgent 0) (sigAddr 0 1) (agAddr 0 1 0)] = Bool.true ∧
    scopeConsistent .global
      [fixedPullReliance (prodAgent 0) (gemmRemoteAgent 0) (sigAddr 0 1) (agAddr 0 1 0)] = Bool.true ∧
    scopeConsistent .global
      [origHostSignalReliance (prodAgent 0) (gemmRemoteAgent 0) (sigAddr 0 1) (agAddr 0 1 0)] = Bool.false ∧
    scopeConsistent .global
      [⟨agAddr 0 1 0,
        (prodAgent 1, .access .store (sigAddr 0 1) (.atomic .gpu .release)),
        (gemmRemoteAgent 0, .wait (.word (sigAddr 0 1)) .eq 1 (.atomic .gpu .acquire))⟩] = Bool.false :=
  ⟨(fixed_pull_scopeConsistent _ _ _ _ .ownRank).2.2,
   (fixed_pull_scopeConsistent _ _ _ _ .global).2.2,
   (orig_hostSignal_fails_scopeConsistent _ _ _ _ .global).2,
   (crossRank_gpu_fails_scopeConsistent (by decide) _ _ .global).2.2⟩

/-- Zero-binder public instantiation of the full positive bundle and all four single-change
negative controls. -/
theorem client_allgather_gemm_bundle :
    ImplementsAll (agGemmLaunch fixedVariant) agInit agGemmPost ∧
    Completes (agGemmLaunch fixedVariant) agInit ∧
    CanCompleteFromEveryPrefix (agGemmLaunch fixedVariant) agInit ∧
    ¬ DRF (agGemmLaunch origHostSignalVariant) agInit ∧
    ¬ DRF (agGemmLaunch relaxedSignalVariant) agInit ∧
    (∃ sched final,
      Run (agGemmLaunch droppedWaitVariant) ((agGemmLaunch droppedWaitVariant).initial agInit) sched final ∧
      Complete final ∧
      final.mem.cell (cAddr 0 1) = .of .nat 1188 ∧
      cTensorOfState final.mem 0 (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1)), (0 : Fin 1), PUnit.unit) ≠
        VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor 0
          (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1)), (0 : Fin 1), PUnit.unit)) ∧
    (∃ sched f,
      Run (agGemmLaunch nonSymmetricVariant) ((agGemmLaunch nonSymmetricVariant).initial agInit) sched f ∧
      Fault (agGemmLaunch nonSymmetricVariant) f) :=
  ⟨agGemm_fixed_correct.1, agGemm_fixed_correct.2.1, agGemm_fixed_correct.2.2.1,
   neg_origHostSignal_dataRace, neg_relaxedSignal_dataRace,
   neg_droppedWait_corrupts_output, neg_nonSymmetric_fault⟩

#axiomsClean rankQuery_eq_dl
#axiomsClean pullGetBlock_lower
#axiomsClean pullSignalRelease_lower
#axiomsClean gemmWaitEq_lower
#axiomsClean fixed_pull_scopeConsistent
#axiomsClean origHostSetSignal_lower
#axiomsClean orig_hostSignal_fails_scopeConsistent
#axiomsClean weak_st_fails_scopeConsistent
#axiomsClean relaxed_st_fails_scopeConsistent
#axiomsClean volatile_wait_fails_scopeConsistent
#axiomsClean crossRank_gpu_fails_scopeConsistent
#axiomsClean pullGetBlock_no_syncEdge
#axiomsClean spec_multimemSignalAdd_lower
#axiomsClean spec_waitGe_lower
#axiomsClean spec_multimemSignalAdd_fails_scopeConsistent
#axiomsClean spec_barriers_and_fence_boundary
#axiomsClean orig_straddling_tile_skips_remote_wait
#axiomsClean orig_persistent_group_size_zero
#axiomsClean fixture_matches_allGatherGemm
#axiomsClean fixture_bf16_exact
#axiomsClean gemmTileKernel.toReal_mirror
#axiomsClean agGemm_soundLaunch
#axiomsClean agGemm_noFault
#axiomsClean agGemm_drf
#axiomsClean agGemm_implementsAll
#axiomsClean agGemm_canCompleteFromEveryPrefix
#axiomsClean agGemm_completes
#axiomsClean agGemm_fixed_correct
#axiomsClean neg_origHostSignal_dataRace
#axiomsClean neg_relaxedSignal_dataRace
#axiomsClean neg_droppedWait_corrupts_output
#axiomsClean neg_nonSymmetric_fault
#axiomsClean client_scopeConsistent_checks
#axiomsClean client_allgather_gemm_bundle

#print_trust_assumptions client_scopeConsistent_checks
#print_trust_assumptions client_allgather_gemm_bundle
#print_trust_assumptions agGemm_fixed_correct
#print_trust_assumptions neg_origHostSignal_dataRace
#print_trust_assumptions neg_relaxedSignal_dataRace
#print_trust_assumptions neg_droppedWait_corrupts_output
#print_trust_assumptions neg_nonSymmetric_fault
#print_trust_assumptions fixed_pull_scopeConsistent
#print_trust_assumptions orig_hostSignal_fails_scopeConsistent
#print_trust_assumptions spec_multimemSignalAdd_fails_scopeConsistent
#print_trust_assumptions fixture_bf16_exact

end VeriTile.Bench.TileScale.AllGatherGemm.Client
