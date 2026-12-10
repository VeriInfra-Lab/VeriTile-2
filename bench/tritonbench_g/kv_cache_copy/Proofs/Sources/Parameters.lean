-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/kv_cache_copy/Proofs/Sources/Parameters.lean:1-12
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton

namespace VeriTile.Bench.Repairs.KvCacheCopy.Source
open VeriTile.Triton

structure Parameters where
  (strideKt strideKh strideKd strideVt strideVh strideVd
    strideKcb strideKch strideKcsplit strideKcs
    strideVcb strideVch strideVcs strideVcd strideBts strideBtb
    blockSize dims width : Nat)

end VeriTile.Bench.Repairs.KvCacheCopy.Source
