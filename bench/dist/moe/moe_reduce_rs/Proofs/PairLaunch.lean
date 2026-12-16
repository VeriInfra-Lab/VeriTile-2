import bench.dist.moe.moe_reduce_rs.Proofs.PairReference
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRing
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2A
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerSound
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerSound

/-! #1788. A projection that rules out direct launch identification.
A separate simulation could relate launches with different grid shapes. -/

namespace VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Dist

/-- At rank zero the signed ring consumer has a one-dimensional grid,
while even the two-rank specialization of the general launch has three. -/
theorem ring_grid_ne (keep : Bool) (w : CellWrites) (rows : PairRows) :
    (RingConsumerSound.launch keep w).gridRank 0 ≠
      (OtherGeomRing.ringLaunch pair keep .ownRank w (expandPair rows)).gridRank 0 := by
  change (1 : Nat) ≠ 3
  decide

/-- The same mismatch holds for the all-to-all consumer at global reach. -/
theorem a2a_grid_ne (keep : Bool) (w : CellWrites) (rows : PairRows) :
    (A2AConsumerSound.launch keep w).gridRank 0 ≠
      (OtherGeomA2A.a2aLaunch pair keep .global w (expandPair rows)).gridRank 0 := by
  change (1 : Nat) ≠ 3
  decide

#axiomsClean ring_grid_ne
#print_trust_assumptions ring_grid_ne
#axiomsClean a2a_grid_ne
#print_trust_assumptions a2a_grid_ne

end VeriTile.Bench.MoeReduceRS.OtherGeom
