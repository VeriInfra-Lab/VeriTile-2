-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/pow_scalar_tensor/Proofs/Support/SourceTypes.lean
-- Licence: MIT
-- Changes: vendored verbatim for I10.2 Family A1 interpreter benchmarks (#131)
import VeriTile.Triton

namespace VeriTile.Bench.Repairs.PowScalarTensor.Checked
open VeriTile.Triton
structure View where
  region : RegionName
  base : Int
  stride : Int
structure Parameters where
  input : View
  output : View
  n : Nat
  base : ℝ
  B : Nat
  tiles : Nat
  oneTile : Bool

end VeriTile.Bench.Repairs.PowScalarTensor.Checked
