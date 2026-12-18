import bench.tilelang.moe.moe_reduce_rs.Kernels
import bench.tilelang.moe.moe_reduce_rs.Contract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.16 (`#195`): Public Client for TileScale `moe_reduce_rs`

Zero `open private`. Exercises:
1. All TileScale primitive-lowering theorems and negative controls (`Kernels.lean`);
2. Sequential two-rank tile interpreter execution (`VeriTile.Interp.Run.runGrid`) and
   exact BF16 / signed `reduceScatter` reference agreement;
3. Distributed two-rank S4 interpreter execution (`VeriTile.Dist.Explore.explore`),
   concrete completing witness, 2-CTA producer counter handoff, and all three negative
   controls (stale `gemm_done_flag`, dropped cross-rank `symm_ready` wait, non-symmetric heap).
-/

namespace VeriTile.Bench.TileScale.MoeReduceRS.Client

open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Bench.TileScale.MoeReduceRS.Kernels
open VeriTile.Bench.TileScale.MoeReduceRS.Contract

-- Sequential two-rank tile interpreter agrees with expected reduce-scatter outputs.
#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[17.0, 21.0]]

-- Exhaustive distributed S4 two-rank interpreter agrees with expected outputs on all schedules.
#guard Id.run do
  let r := twoRankReport {} (twoRankInit 0 99)
  return !r.truncated && r.deadlocks.isEmpty && r.schedules > 1 &&
    r.finals == [expectedTwoRankObs]

-- 2-CTA producer counter handoff completes cleanly across both arrival orders.
#guard !twoProdReport.truncated && twoProdReport.deadlocks.isEmpty &&
  twoProdReport.schedules >= 2 && twoProdReport.finals == [expectedTwoProdObs]

-- Seeded sampling of the two-rank launch reproduces the unique expected final observation.
#guard sampledFinals (twoRankExplorable {}) (twoRankInit 0 99) twoRankObs twoRankFuel 7 16 ==
  [expectedTwoRankObs]

-- Public instantiation tying the two-rank witness directly to signed `reduceScatter`.
theorem client_twoRank_witness_matches_reference :
    (∃ f, Run (twoRankLaunch {}) ((twoRankLaunch {}).initial (twoRankInit 0 99))
      goodTwoRankSchedule f ∧ Complete f ∧ observe twoRankObs f = expectedTwoRankObs) ∧
    (∀ r col : Fin 2,
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1)
        (fun _ _ => .add (.input 0) (.input 1))
        (fun q t k c => (fixtureRows q t k c : ℝ)) r (0, col) =
        (fixtureExpected r col : ℝ)) :=
  ⟨twoRank_completes_witness, fixture_matches_reference⟩

#axiomsClean rankQuery_eq_dl
#axiomsClean prodCounterAdd_lower
#axiomsClean prodFlagPublish_lower
#axiomsClean prodCounterReset_lower
#axiomsClean consFlagWait_lower
#axiomsClean consPutBlock_lower
#axiomsClean consPeerReadyPublish_lower
#axiomsClean consPeerReadyWait_lower
#axiomsClean sys_peerReady_syncEdge
#axiomsClean gpu_peerReady_no_crossRank_syncEdge
#axiomsClean unrepaired_release_counter_no_acquire
#axiomsClean reduceTopkTileKernel.toReal_mirror
#axiomsClean finalReduceTileKernel.toReal_mirror
#axiomsClean fixture_matches_reference
#axiomsClean fixture_bf16_exact
#axiomsClean twoRankReduceSound
#axiomsClean twoRank_all_complete_runs_in_report
#axiomsClean twoRank_completes_witness
#axiomsClean stale_flag_corrupts_output
#axiomsClean missing_peer_wait_corrupts_output
#axiomsClean twoProdReduceSound
#axiomsClean twoProd_report_exact
#axiomsClean twoProd_all_complete_runs_exact
#axiomsClean client_twoRank_witness_matches_reference

#print_trust_assumptions client_twoRank_witness_matches_reference
#print_trust_assumptions twoRank_all_complete_runs_in_report
#print_trust_assumptions twoRank_completes_witness
#print_trust_assumptions stale_flag_corrupts_output
#print_trust_assumptions missing_peer_wait_corrupts_output
#print_trust_assumptions twoProd_all_complete_runs_exact
#print_trust_assumptions sys_peerReady_syncEdge
#print_trust_assumptions gpu_peerReady_no_crossRank_syncEdge
#print_trust_assumptions unrepaired_release_counter_no_acquire
#print_trust_assumptions fixture_bf16_exact

end VeriTile.Bench.TileScale.MoeReduceRS.Client
