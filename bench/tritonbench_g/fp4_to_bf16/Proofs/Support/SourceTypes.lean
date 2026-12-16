-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/fp4_to_bf16/Proofs/Support/SourceTypes.lean:1-10
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton

namespace VeriTile.Bench.TritonBenchG.Fp4ToBf16.FPValue
open VeriTile.Triton
structure Parameters where
  input : RegionName
  output : RegionName
  count : Nat
  block : Nat
end VeriTile.Bench.TritonBenchG.Fp4ToBf16.FPValue
