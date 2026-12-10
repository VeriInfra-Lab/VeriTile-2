-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/chunk_delta_fwd/Proofs/Sources/Parameters.lean:1-9
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL
namespace VeriTile.Bench.Repairs.ChunkDeltaFwd
open VeriTile.Triton
structure Parameters where
  (B H T K V BT BC BK BV NT : Nat)
  (wBatch wHead wTime wDim : Nat)
  (useSeed storeFinal : Bool)

end VeriTile.Bench.Repairs.ChunkDeltaFwd
