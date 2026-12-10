-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/masked_select/Proofs/Sources/Parameters.lean:1-18
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL
namespace VeriTile.Bench.TritonBenchG.MaskedSelect.TypedCopy
open VeriTile.Triton
inductive Storage where
  | fp16 | bf16 | fp32 | fp64 | f8e4 | f8e5 | int64
  deriving DecidableEq, Repr

def Storage.tag : Storage → TileDType
  | .fp16 => .fp16 | .bf16 => .bf16 | .fp32 | .fp64 => .real
  | .f8e4 => .f8e4 | .f8e5 => .f8e5 | .int64 => .int

structure Parameters where
  (input output : RegionName)
  selection : Region .bool
  prefixSum : Region .int
  (size width : Nat)

end VeriTile.Bench.TritonBenchG.MaskedSelect.TypedCopy
