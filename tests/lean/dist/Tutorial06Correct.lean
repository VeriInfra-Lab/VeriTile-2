import bench.dist.tutorials.T06.Correct
import bench.dist.tutorials.T06.Proofs.CompletedEvents
import bench.dist.tutorials.T06.Proofs.Fallback
import tests.lean.dist.FetchAddObservation

/-! External entry for the four-rank native host phase and the unmodified
fallback allocation. The fixed context geometry is two nodes, two local ranks,
one CTA per sending rank, and one BF16 element per destination shard. -/
namespace VeriTile.Tests.T06Correct
open VeriTile.Dist VeriTile.Bench.T06 VeriTile.Bench.T06.WorldBarrier
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private abbrev fixture := afterLocal fourWords

example := phase_judgment putCellWrites fixture
example := nonzeroFourRankReadback putCellWrites
example {cs f} (run : Run (WorldBarrier.launch Bool.true putCellWrites)
    ((WorldBarrier.launch Bool.true putCellWrites).initial fixture) cs f) (done_ : Complete f) :=
  everyFourRankReadback fourWords run done_
example := WorldBarrier.complete_world putCellWrites fixture
example := WorldBarrier.pending_wait_blocked_then_fires putCellWrites fixture
example {cs f} (run : Run (WorldBarrier.launch Bool.true putCellWrites)
    ((WorldBarrier.launch Bool.true putCellWrites).initial fixture) cs f) (done_ : Complete f) :=
  all_completed_plans putCellWrites fixture run done_ 3

/-- The stale destination differs from its source even though *every* PE
has actually fired its GE4. No K12 CTA has moved or delivered anything. -/
theorem earlyBarriersReturnStale :
    ∃ cs f, Run (WorldBarrier.launch Bool.false putCellWrites)
        ((WorldBarrier.launch Bool.false putCellWrites).initial fixture) cs f ∧
      (readBF16 (f.mem.cell pe3Remote)).bind VeriTile.Triton.FP.Value.toRat? = some 0 ∧
      (readBF16 (f.mem.cell pe1Source)).bind VeriTile.Triton.FP.Value.toRat? = some 3 ∧
      (∀ r : Fin 4, (f.history[9+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)) ∧
      ∀ r : Fin 4, f.count? (WorldBarrier.launch Bool.false putCellWrites).initialCount (.delivered (issuer r)) = some 0 := by
  obtain ⟨cs,f,run,mem,_,all_,zero⟩ := missing_join_finishes_barrier_early putCellWrites fixture
  refine ⟨cs,f,run,?_,?_,all_,zero⟩
  all_goals rw [mem]; decide +kernel

#axiomsClean earlyBarriersReturnStale
example := Fallback.host_extent_client
example := Fallback.first_release_acquire_fires
example := Fallback.early_acquire_blocked
/-- All four pre-reduction inputs are nonzero at the same coordinate.
The signed S7 judgment discharges both levels of prefix exactness. -/
theorem fourNonzeroS7 :
    ImplementsAll (WorldBarrier.launch Bool.true putCellWrites) fixture (fun f =>
      (observePE3 f.mem).map (fun q : Rat => (q : ℝ)) =
        some (reduceScatter (fun r _ => T06Order.order r) (fun r _ => (fourInputs r : ℝ))
          pe3Rank ((0 : Fin 1),()))) ∧ Completes (WorldBarrier.launch Bool.true putCellWrites) fixture := by
  apply phase_s7 putCellWrites fourWords fourInputs
  · intro r; fin_cases r <;> decide +kernel
  · intro r; rfl
  · intro node; fin_cases node <;> constructor
    all_goals first | trivial | (intro z; cases z <;> decide +kernel)
  · constructor
    · intro z; cases z <;> decide +kernel
    · trivial
#axiomsClean fourNonzeroS7

end VeriTile.Tests.T06Correct
