-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/05-intra-node-reduce-scatter.py:64-117; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:154-168
-- Licence: MIT
-- Changes: transcribed to Lean; specialized launch arguments, descriptor extent and initial sender
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
import VeriTile.Dist.Frontend.TritonExt.Range

namespace VeriTile.Bench.T05
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor VeriTile.Dist.Frontend.TritonExt.Range
open scoped VeriTile.Dist.Frontend.TritonDist

def specializedRingSignature : CallSignature where
  pointers := [("c_ptr", .bf16), ("out_ptr", .bf16)]
  scalars := []
  constexpr := ["M_per_rank", "N", "begin_idx", "num_splits", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "M_total", "FIRST"]

def ringAt (c_ptr out_ptr : RegionName) (M_per_rank N begin_idx num_splits BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : ComputeKernel :=
  let FIRST := (begin_idx + 1) % num_splits
  let M_total := M_per_rank * num_splits
  with_triton_signature specializedRingSignature in triton {
  """
  The difference between this kernel and a normal reduction operation lies in the accumulation order.
  In a normal reduction, the accumulation starts from the 0th row.
  This kernel starts the accumulation from the `offset`.
  """
  c_desc = tl.make_tensor_descriptor(
      c_ptr,
      shape=[M_total, N],
      strides=[N, 1],
      block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N],
  )
  output_desc = tl.make_tensor_descriptor(
      out_ptr,
      shape=[M_per_rank, N],
      strides=[N, 1],
      block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N],
  )

  pid = tl.program_id(axis=0)
  num_pid = tl.num_programs(axis=0)
  num_tiles_m = tl.cdiv(M_per_rank, BLOCK_SIZE_M)
  num_tiles_n = tl.cdiv(N, BLOCK_SIZE_N)
  total_tiles = num_tiles_m * num_tiles_n
  for tile_id in range(pid, total_tiles, num_pid):
      tile_id_m = tile_id // num_tiles_n
      tile_id_n = tile_id % num_tiles_n
      # accum = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=out_ptr.dtype.element_ty)
      cur_rank = FIRST
      accum = c_desc.load([
          tile_id_m * BLOCK_SIZE_M + cur_rank * M_per_rank,
          tile_id_n * BLOCK_SIZE_N
      ])
      for i in range(1, num_splits):
          cur_rank = (i + begin_idx + 1) % num_splits
          data = c_desc.load([
              tile_id_m * BLOCK_SIZE_M + cur_rank * M_per_rank,
              tile_id_n * BLOCK_SIZE_N
          ])
          accum += data

      output_desc.store([tile_id_m * BLOCK_SIZE_M, tile_id_n * BLOCK_SIZE_N],
                        accum)
}

/-- T05 passes the same local rank twice. The signed SHMEM projection uses
the host-provided launch arguments and the original CAS loops. -/
def barrierAt (symm_flag_ptr : RegionName) (localRank rank ranks : Nat) : Body := triton {
  with dl.simt_exec_region() as (thread_idx, block_size) {
    local_rank = $(localRank)
    rank = $((rank : Int))
    local_world_size = $(ranks)
    local_rank_offset = rank - local_rank
    if thread_idx < local_world_size {
      remote_ptr = dl.symm_at(symm_flag_ptr + local_rank, thread_idx + local_rank_offset)
      while atomic_cas(remote_ptr, 0, 1, "sys", "release") != 0 { pass }
    }
    if thread_idx < local_world_size {
      while (atomic_cas(symm_flag_ptr + thread_idx, 1, 0, "sys", "acquire") != 1) { pass }
    }
    __syncthreads()
  }
}

end VeriTile.Bench.T05
