import bench.dist.tutorials.T06.Proofs.Symbolic.World

/-! The K12 quotation uses the same PID 0 sender per rank at every
offset. Completion adds one to that sender's delivery counter per put.
A proxy therefore checks N−1 deliveries on each of the N·L channels. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile.Dist
open VeriTile.Bench.T06.WorldBarrier (issuer)

def ranks (N L : Nat) : List Rank := List.range (N * L)

def waitFor (N : Nat) (r : Rank) : Event :=
  .wait (.delivered (issuer r)) .ge (N-1) (.shmem .acquire)

def waitAll (N L : Nat) : Event :=
  .wait (.rendezvous 1) .ge (N * L) (.shmem .acquire)

end VeriTile.Bench.T06.Nodes.Grid
