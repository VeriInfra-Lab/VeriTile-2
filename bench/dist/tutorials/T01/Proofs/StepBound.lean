import VeriTile.Dist.FiniteRuns
import bench.dist.tutorials.T01.Proofs.WholeBridge

/-! #1786. Finite prefixes of the fixed T01 compiled launch. -/

namespace VeriTile.Bench.T01.Fixed.WholeBridge
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Execution ConsumerOutput SourceProgress SlotProtocol
open private totalRemaining totalRemaining_step stateInv_init stateInv_step
  from bench.dist.tutorials.T01.Proofs.WholeBridge

/-- Each CTA has an entry phase and twelve choices per iteration.
The bound applies under either signed wait reading, including incomplete runs. -/
theorem run_length_le (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs f} (run : Run (hostLaunch rd physicalWriter)
      ((hostLaunch rd physicalWriter).initial initial) cs f) :
    cs.length ≤ ∑ q : CTA, (12 * iterCount q + 1) := by
  let I := fun s n => ∃ ph, StateInv rd initial s ph ∧ n = totalRemaining ph
  change cs.length ≤ totalRemaining (fun _ => .entry)
  have start : I ((hostLaunch rd physicalWriter).initial initial)
      (totalRemaining fun _ => .entry) := ⟨fun _ => .entry, stateInv_init rd hinit, rfl⟩
  refine run.length_le_of_decreasing I ?_ start
  intro s n c t hs st
  obtain ⟨ph, inv, hn⟩ := hs
  rw [hn]
  obtain ⟨ph', next, q, others, dec⟩ := stateInv_step inv st
  refine ⟨totalRemaining ph', ?_, ph', next, rfl⟩
  exact Nat.lt_of_succ_le (totalRemaining_step others dec).le

#axiomsClean run_length_le
#print_trust_assumptions run_length_le

end VeriTile.Bench.T01.Fixed.WholeBridge
