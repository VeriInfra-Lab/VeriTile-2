-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/token_attn_llama2/Proofs/Sources/Parameters.lean:1-15
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton

namespace VeriTile.Bench.Repairs.TokenAttnLlama2.FPValue
open VeriTile.Triton

structure Parameters where
  (q k : RegionName)
  scale : ℝ
  (locations starts lengths : Region .nat)
  output : RegionName
  (maxLength locationBatchStride locationSequenceStride queryBatchStride
    queryHeadStride queryDimStride keyBatchStride keyHeadStride keyDimStride
    outputHeadStride outputSequenceStride groups dimensions tokens : Nat)

end VeriTile.Bench.Repairs.TokenAttnLlama2.FPValue
