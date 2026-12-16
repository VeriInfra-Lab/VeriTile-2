import bench.dist.tutorials.T01.Proofs.OriginalRace
import VeriTile.Staging.Dist.JudgmentSpec
/-! Public client of the races on the original T01 launch (#1375). -/
namespace VeriTile.Tests.T01OriginalRace
open VeriTile.Dist VeriTile.Bench.T01.Fixed Execution VeriTile.Bench.T01.Original

/-- The original launch is not `DetRaceFree`: its first conjunct `DRF` fails. -/
theorem originalHostLaunch_not_detRaceFree :
    ¬ DetRaceFree (originalHostLaunch .eq ConsumerOutput.physicalWriter) hostState :=
  fun det => originalHostLaunch_not_drf det.1

example : ¬ DRF (originalHostLaunch .eq ConsumerOutput.physicalWriter) hostState := originalHostLaunch_not_drf
example : ¬ Safe (originalHostLaunch .eq ConsumerOutput.physicalWriter) hostState := originalHostLaunch_not_safe

#axiomsClean originalHostLaunch_not_detRaceFree
#print_trust_assumptions originalHostLaunch_not_detRaceFree

end VeriTile.Tests.T01OriginalRace
