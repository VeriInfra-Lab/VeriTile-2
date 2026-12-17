-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/dequantize_rowwise/Kernels.lean:1-73
-- Licence: MIT
-- Changes: patched against the pinned source, keep the call signature and original body only
import VeriTile.Triton.DSL.CallSignature

/-! The quoted body is copied directly from the selected Python JIT. Pointer
storage and scalar typing are supplied by the call interface, outside the body.
Only BLOCK_SIZE and P2 are constexpr; inv_127 and n_elements are runtime values. -/
namespace VeriTile.Bench.Repairs.DequantizeRowwise
open VeriTile.Triton

def callSignature : CallSignature where
  pointers := [("x_ptr",.i8),("state_x",.fp32),("output_ptr",.fp16)]
  scalars := [("inv_127",.fp32),("n_elements",.integer)]
  constexpr := ["BLOCK_SIZE","P2"]

/-- The unmodified selected Python function body. -/
def bodyKernel (x_ptr state_x output_ptr : RegionName) (BLOCK_SIZE P2 : Nat) : ComputeKernel :=
  with_triton_signature callSignature in
  triton {
  pid = tl.program_id(axis=0).to(tl.int64)
  block_start = pid * BLOCK_SIZE
  arange = tl.arange(0, P2).to(tl.int64)
  offsets = block_start + arange
  row_mask = arange < BLOCK_SIZE
  x = tl.load(x_ptr + offsets, mask=row_mask)
  max_val = tl.load(state_x + pid)
  output = max_val * x * inv_127
  tl.store(output_ptr + offsets, output, mask=row_mask)
}

end VeriTile.Bench.Repairs.DequantizeRowwise
