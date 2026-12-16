-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/chunk_gate_recurrence/Proofs/Support/SourceTypes.lean:1-12
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL

namespace VeriTile.Bench.TritonBenchG.ChunkGateRecurrence.TypedSource
open VeriTile.Triton
inductive Storage where
  | fp32 | fp16 | bf16
  deriving DecidableEq

def Storage.dtype : Storage → FloatDType
  | .fp32 => .fp32 | .fp16 => .fp16 | .bf16 => .bf16

end VeriTile.Bench.TritonBenchG.ChunkGateRecurrence.TypedSource
