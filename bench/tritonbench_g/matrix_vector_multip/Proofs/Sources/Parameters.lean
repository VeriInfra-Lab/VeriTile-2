-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/matrix_vector_multip/Proofs/Sources/Parameters.lean:1-7
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL.CallSignature
namespace VeriTile.Bench.TritonBenchG.MatrixVectorMultip.Typed
open VeriTile.Triton
structure Parameters where
  (a b out : RegionName)
  (rows columns strideRow strideColumn strideVector strideOut blockRows blockColumns : Nat)
end VeriTile.Bench.TritonBenchG.MatrixVectorMultip.Typed
