-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:471-490
-- Licence: MIT
-- Changes: transcribed to Lean; copied the complete K20 computational body (RS has no docstring here).
import bench.dist.tutorials.T06.Kernels

namespace VeriTile.Bench.T08.K20
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open scoped VeriTile.Dist.Frontend.TritonDist

def signature : CallSignature where
  pointers := [("input", .bf16), ("output", .bf16)]
  scalars := [("offset", .integer), ("local_world_size", .integer),
    ("M_per_rank", .integer), ("N", .integer)]
  constexpr := []

/-- K20 `kernel_inter_node_p2p_for_same_local_rank`, the complete body at
`reduce_scatter.py:475-490`, launched at RS:622 in the full-mesh arm. -/
def kernel_inter_node_p2p_for_same_local_rank (input output : RegionName) : Body :=
  with_triton_signature signature in triton {
  rank = dl.rank()
  world_size = dl.num_ranks()
  node_id = rank // local_world_size
  nnodes = world_size // local_world_size
  local_rank = rank % local_world_size
  nelem_per_rank = M_per_rank * N

  remote_node_id = (offset + 1 + node_id) % nnodes
  remote_rank = local_rank + remote_node_id * local_world_size
  elem_size = tl.constexpr(input.dtype.element_ty.primitive_bitwidth) // 8
  libshmem_device.putmem_block(
      output + node_id * nelem_per_rank,
      input + remote_node_id * nelem_per_rank,
      nelem_per_rank * elem_size,
      remote_rank,
  )
}

/-- The K20 quotation elaborates to the K12 quotation for every pair of regions,
and both use the same launch ABI. -/
theorem k20_eq_k12 (input output : RegionName) :
    kernel_inter_node_p2p_for_same_local_rank input output =
      T06.kernel_inter_node_p2p_for_same_local_rank input output := rfl

theorem k20_signature_eq_k12 : signature = T06.signature := rfl

end VeriTile.Bench.T08.K20
