import bench.dist.tutorials.T05.Client
import tests.lean.dist.Tutorial05Whole
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05 VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open private events laneArgs from bench.dist.tutorials.T05.Client
namespace VeriTile.Bench.T05.BF16.K11
private def projected (r : Fin 2) (t : Fin 128) :=
  let lane : Role 2 128 1 1 := .lane r t
  ((lane.groups Bool.true).drop 1).dropLast.map fun g => (g.1.event, g.2.map (·.event))

set_option maxRecDepth 16000 in
set_option maxHeartbeats 40000000 in
/-- For both ranks and all 128 physical lanes, the events of the quoted body
are precisely the scheduler role's events between its two CUDA stream markers.
This comparison starts in the source client's initial local state. -/
theorem laneEvents (r : Fin 2) (t : Fin 128) :
    events (laneArgs r t) (barrierAt "flag" r r 2).start default (if t.val < 2 then 4 else 2) =
      some (projected r t) := by
  fin_cases r <;> fin_cases t <;> rfl'

#axiomsClean laneEvents
end VeriTile.Bench.T05.BF16.K11
