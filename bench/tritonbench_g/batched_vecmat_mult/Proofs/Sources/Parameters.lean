-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/batched_vecmat_mult/Proofs/Sources/Parameters.lean:1-9
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.Core

namespace VeriTile.Bench.TritonBenchG.BatchedVecmatMult.ValueProofs
open VeriTile.Triton
structure Parameters where
  (A B output : RegionName)
  (M N K BM BN BK : Nat)

end VeriTile.Bench.TritonBenchG.BatchedVecmatMult.ValueProofs
