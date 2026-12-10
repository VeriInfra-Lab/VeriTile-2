-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/lora_expand_gemv/Proofs/Sources/Parameters.lean:1-11
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL
namespace VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches
open VeriTile.Triton
structure Parameters where
  (input weight output : RegionName)
  indices : Region .int
  (inner outputSize splits inputBatchStride inputInnerStride loraStride weightRowStride
    weightInnerStride outputBatchStride outputStride blockRows blockInner : Nat)
  (evenK addInputs castType : Bool)

end VeriTile.Bench.TritonBenchG.LoraExpandGemv.Branches
