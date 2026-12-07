import bench.dist.tutorials.T06.Proofs.ErasedWorld
import tests.lean.dist.Tutorial06FourStream

namespace VeriTile.Tests.T06ErasedWorld
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T06
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private fixture changed malformed from tests.lean.dist.Tutorial06FourStream

/-- Index by sender. The receiving ranks are 2, 3, 0, 1, in that order. -/
private def words (tma : Bool) (m : DistState) : List (Option Rat) :=
  (List.finRange 4).map fun r => (ErasedWorld.check tma putCellWrites m r).bind (·.val.toRat?)

#guard words Bool.true fixture == [some 13, some 24, some 31, some 42]
#guard words Bool.false fixture == [some 13, some 24, some 31, some 42]
#guard words Bool.true changed == [some 13, some 29, some 39, some 42]
#guard words Bool.false changed == [some 13, some 29, some 39, some 42]
#guard (words Bool.false malformed).head! == none

end VeriTile.Tests.T06ErasedWorld
