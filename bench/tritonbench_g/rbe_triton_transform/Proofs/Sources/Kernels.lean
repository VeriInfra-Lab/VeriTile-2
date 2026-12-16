-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/rbe_triton_transform/Proofs/Sources/Kernels.lean:1-32
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton

namespace VeriTile.Bench.Repairs.RbeTritonTransform
open VeriTile.Triton
noncomputable section

structure Request where
  batches : Nat
  rows : Nat
  columns : Nat
  position : Int

def Request.size (r : Request) := r.batches*r.rows*r.columns
def Request.offset (r : Request) (b m c : Nat) := (b*r.rows+m)*r.columns+c

namespace Source
structure Parameters where
  (input output : RegionName)
  (rows columns inputBatchStride inputRowStride inputColumnStride
    outputBatchStride outputRowStride outputColumnStride : Nat)
  startToken : Int
  theta : ℝ
  (blockRows blockColumns : Nat)

end Source

abbrev parameters (r : Request) (input output : RegionName) : Source.Parameters :=
  ⟨input,output,r.rows,r.columns,r.rows*r.columns,r.columns,1,
    r.rows*r.columns,r.columns,1,r.position,10000,2,1024⟩

end
end VeriTile.Bench.Repairs.RbeTritonTransform
