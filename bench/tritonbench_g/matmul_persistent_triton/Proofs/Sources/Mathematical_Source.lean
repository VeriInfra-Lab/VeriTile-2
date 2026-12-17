-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/matmul_persistent_triton/Proofs/Sources/Mathematical_Source.lean:1-15
-- Licence: MIT
-- Changes: patched against the pinned source, retain the storage declaration and its module context
import VeriTile.Triton.DSL

/-! Shared storage and call types for the repaired persistent source. -/
namespace VeriTile.Bench.TritonBenchG.MatmulPersistentTriton.TypedSource
open VeriTile.Triton

inductive Storage where
  | fp16 | f8e4
  deriving DecidableEq, Repr

end VeriTile.Bench.TritonBenchG.MatmulPersistentTriton.TypedSource
