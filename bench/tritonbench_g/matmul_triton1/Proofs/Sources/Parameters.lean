-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/matmul_triton1/Proofs/Sources/Parameters.lean:1-12
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton

namespace VeriTile.Bench.Repairs.MatmulTriton1.Revision001.Core
open VeriTile.Triton
structure Parameters where
  (input weight output : RegionName)
  (rows columns innerSize inputRow inputInner weightInner weightColumn outputRow outputColumn
    blockRows blockColumns blockInner groupRows : Nat)
def inner (p : Parameters) : Nat := p.innerSize
def steps (p : Parameters) : Nat := (inner p+p.blockInner-1)/p.blockInner

end VeriTile.Bench.Repairs.MatmulTriton1.Revision001.Core
