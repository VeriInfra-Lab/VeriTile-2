-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/matmul_triton2/Proofs/Sources/Parameters.lean:1-9
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import bench.tritonbench_g.matmul_triton1.Proofs.Sources.Parameters

namespace VeriTile.Bench.Repairs.MatmulTriton2.Revision001.Core
open VeriTile.Triton
abbrev Parameters := VeriTile.Bench.Repairs.MatmulTriton1.Revision001.Core.Parameters
def inner (p : Parameters) : Nat := p.innerSize
def steps (p : Parameters) : Nat := (inner p+p.blockInner-1)/p.blockInner

end VeriTile.Bench.Repairs.MatmulTriton2.Revision001.Core
