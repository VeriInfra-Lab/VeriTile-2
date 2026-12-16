import VeriTile.Dist.FiniteRuns
import bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

/-! #1786. Scheduler choices in the abstract D1 single-call launch.
The factor two pays for delivery steps in addition to the agent steps.
The bound uses the fixed one-sender-per-peer grid of this launch. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Dist Layout
open private initStages inv_initial inv_step sumSendRem workMeasure
  from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

/-- Three sender steps per route, two barrier plans and three copy steps
per rank. Every initiation can add at most one future delivery. -/
theorem run_length_le (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (launch p w) ((launch p w).initial init) cs f) :
    cs.length ≤ 2 * (p.W * (p.W * 3) + p.W * (2 * (p.W * p.W + 3) + 1) +
      p.W * 3 + p.W * (2 * (p.W * p.W + 2) + 1)) := by
  let I := fun (s : Config PC) (n : Nat) =>
    ∃ st, StateInv p init st s ∧ n = workMeasure p st s
  refine run.length_le_of_decreasing I ?_ ?_
  · rintro s n c t ⟨st, inv, rfl⟩ move
    obtain ⟨st', next, lt⟩ := inv_step cap width inv move
    exact ⟨_, lt, st', next, rfl⟩
  · refine ⟨_, inv_initial p w init, ?_⟩
    simp [workMeasure, sumSendRem, initStages, Launch.initial, List.map_const']

#axiomsClean run_length_le
#print_trust_assumptions run_length_le

end VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
