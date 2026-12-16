-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/context_attn_mistral/Proofs/Sources/DTypes.lean:1-6
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL.CallSignature
namespace VeriTile.Bench.TritonBenchG.ContextAttnMistral
inductive Storage where
  | fp16 | bf16 | fp32
  deriving DecidableEq
end VeriTile.Bench.TritonBenchG.ContextAttnMistral
