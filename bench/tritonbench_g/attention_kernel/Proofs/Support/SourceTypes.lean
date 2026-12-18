-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/attention_kernel/Proofs/Support/SourceTypes.lean:1-7
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL
namespace VeriTile.Bench.Repairs.AttentionKernel.Whole001.TypedSource
open VeriTile.Triton
inductive Storage where | fp16 | bf16 deriving DecidableEq
def Storage.float : Storage → FloatDType | .fp16=>.fp16 | .bf16=>.bf16
def Storage.tile (s : Storage) : TileDType := s.float.toTileDType
end VeriTile.Bench.Repairs.AttentionKernel.Whole001.TypedSource
