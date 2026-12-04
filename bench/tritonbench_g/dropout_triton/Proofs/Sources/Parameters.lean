-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/dropout_triton/Proofs/Sources/Parameters.lean
-- Licence: MIT
-- Changes: vendored verbatim for I10.2 Family A1 interpreter benchmarks (#131)
import VeriTile.Triton.DSL
namespace VeriTile.Bench.TritonBenchG.DropoutTriton.TypedSource
open VeriTile.Triton
inductive Storage where
  | fp32 | fp16 | bf16
  deriving DecidableEq
inductive KeepStorage where
  | int32 | bool
  deriving DecidableEq
abbrev sourceType := RegionName → RegionName → RegionName → Nat → Nat → ℝ → ComputeKernel
end VeriTile.Bench.TritonBenchG.DropoutTriton.TypedSource
