import bench.dist.tutorials.T08.Proofs.RingReuse
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T08RingReuse
open VeriTile.Dist
open VeriTile.Bench.T08.RingReuse

/-- Single-node, two-PE instance. The public launch, with a physical writer, executes both dynamic
RS:828 plans. After PE1's early second arrival the proxy wait is still
disabled. PE0's arrival enables both GE4 returns in the same execution. -/
theorem two_calls (s : DistState) :
    ∃ mid final, Run (launch FetchAddObservation.putCellWrites)
        ((launch FetchAddObservation.putCellWrites).initial s) (schedule.take 10) mid ∧
      (¬ ∃ m p v, Fire (launch FetchAddObservation.putCellWrites) mid.toMachine
        ⟨proxy 1, depart 4, .noValue⟩ m p v) ∧
      Run (launch FetchAddObservation.putCellWrites) mid (schedule.drop 10) final ∧
      final.trace =
        [(proxy 0,arrival),(proxy 1,arrival),(proxy 0,depart 2),(proxy 1,depart 2),
         (proxy 1,arrival),(proxy 0,arrival),(proxy 1,depart 4),(proxy 0,depart 4)] := by
  obtain ⟨mid, final, first, _, blocked, last, tr, _⟩ := rounds FetchAddObservation.putCellWrites s
  exact ⟨mid, final, first, blocked, last, tr⟩

#axiomsClean two_calls
#print_trust_assumptions two_calls
end VeriTile.Tests.T08RingReuse
