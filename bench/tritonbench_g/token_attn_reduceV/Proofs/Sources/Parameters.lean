-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/token_attn_reduceV/Proofs/Sources/Parameters.lean:1-15
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton

namespace VeriTile.Bench.Repairs.TokenAttnReduceV
open VeriTile.Triton

structure Parameters where
  (prob value output : RegionName)
  (tokens request start length : Region .nat)
  (requestStride startStride lengthStride : Nat)
  (requestBatchStride requestTokenStride probHeadStride probTokenStride : Nat)
  (valueBatchStride valueHeadStride valueDimStride : Nat)
  (outputBatchStride outputHeadStride outputDimStride : Nat)
  (kvGroup width block : Nat)

end VeriTile.Bench.Repairs.TokenAttnReduceV
