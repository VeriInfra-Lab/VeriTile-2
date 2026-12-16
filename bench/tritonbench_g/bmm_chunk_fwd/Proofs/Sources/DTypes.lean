-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/bmm_chunk_fwd/Proofs/Sources/DTypes.lean:1-9
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.Source
namespace VeriTile.Bench.TritonBenchG.BmmChunkFwd.TypedSource
open VeriTile.Triton
inductive Storage where
  | fp32 | fp16 | bf16
  deriving DecidableEq
def Storage.dtype : Storage → FloatDType
  | .fp32 => .fp32 | .fp16 => .fp16 | .bf16 => .bf16
end VeriTile.Bench.TritonBenchG.BmmChunkFwd.TypedSource
