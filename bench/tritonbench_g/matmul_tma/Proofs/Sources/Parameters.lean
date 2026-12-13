-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/matmul_tma/Proofs/Sources/Parameters.lean:1-11
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.Source

namespace VeriTile.Bench.TritonBenchG.MatmulTma.FPValue
open VeriTile.Triton

structure Parameters where
  (a b c : RegionName)
  (rows columns inner aRow aInner bInner bColumn cRow cColumn
    blockRows blockColumns blockInner : Nat)

end VeriTile.Bench.TritonBenchG.MatmulTma.FPValue
