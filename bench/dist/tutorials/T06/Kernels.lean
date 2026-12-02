-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/06-inter-node-reduce-scatter.py:233-261
-- Licence: MIT
-- Changes: transcribed to Lean; copied the complete K12 computational body; original and fixed host selection share it.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Constexpr

namespace VeriTile.Bench.T06
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open scoped VeriTile.Dist.Frontend.TritonDist

def signature : CallSignature where
  pointers := [("input", .bf16), ("output", .bf16)]
  scalars := [("offset", .integer), ("local_world_size", .integer),
    ("M_per_rank", .integer), ("N", .integer)]
  constexpr := []

def kernel_inter_node_p2p_for_same_local_rank (input output : RegionName) : Body :=
  with_triton_signature signature in triton {
  """
  This kernel performs P2P communication, sending corresponding data
  to the GPU with the same local rank on node `cur_node_id + offset + 1`.
  """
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
      remote_rank
  )
}

end VeriTile.Bench.T06
