-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/vector_addition/Proofs/Support/Parameters.lean:1-10
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.Source

namespace VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs
open VeriTile.Triton

structure Parameters where
  (x y output : RegionName)
  (n block : Nat)

end VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs
