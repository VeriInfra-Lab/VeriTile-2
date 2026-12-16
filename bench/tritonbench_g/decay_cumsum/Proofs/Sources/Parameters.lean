-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/decay_cumsum/Proofs/Sources/Parameters.lean:1-8
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL
namespace VeriTile.Bench.TritonBenchG.DecayCumsum.TypedSource
inductive Storage where
  | fp16 | bf16 | fp32
  deriving DecidableEq
def inv_ln2 : ℝ := 1.44269504

end VeriTile.Bench.TritonBenchG.DecayCumsum.TypedSource
