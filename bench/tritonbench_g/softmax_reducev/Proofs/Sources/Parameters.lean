-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/softmax_reducev/Proofs/Sources/Parameters.lean:1-15
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton

namespace VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.FPValue
open VeriTile.Triton

structure Parameters where
  (logics values output : RegionName)
  locations : Region .int
  (starts lengths : Region .nat)
  (maxLength logicHeadStride logicSequenceStride valueBatchStride valueHeadStride valueDimStride
    outputBatchStride outputHeadStride outputDimStride locationBatchStride locationSequenceStride
    dimensions tokens : Nat)
  sentinel : Int

end VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.FPValue
