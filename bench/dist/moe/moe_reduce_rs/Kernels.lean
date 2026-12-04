-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:124-134,240-246,322-327,583-586,617,664-667,685-688,721-727
-- Licence: MIT
-- Changes: transcribed to Lean; complete swizzle helper and source synchronization slices
-- The excerpt signatures expose enclosing locals as scalar inputs. The offline audit traces
-- the two producer pointers to their int32 host allocations. The other pointer types,
-- scalar types and values, and host constexpr specialization are hand-supplied for elaboration.
-- The swizzle binding omits Python's leading docstring and retains its computational statements.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Triton.DSL.CallSignature

namespace VeriTile.Bench.MoeReduceRS
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

/-- The pinned three-result helper already has an upstream DSL definition. -/
abbrev swizzle_2d_by_group_n := VeriTile.Dist.Frontend.TritonExt.SourceHelpers.swizzleN

def producerSig : CallSignature where
  pointers := [("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [("group_id", .integer), ("num_block_m", .integer), ("tiles_n_this_group", .integer)]

-- This terminal counter publication has no closing barrier. Retain the
-- ordinary source IR used by the full D4 producer.
set_option tritonDist.inferImplicitRegions false in
def nonPersistentPublish (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerSig in triton {
  thread_idx = tid(axis=0)
  __syncthreads()
  if thread_idx == 0:
      count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
      if count == num_block_m * tiles_n_this_group - 1:
          st(barrier_ptr + group_id, 1, semantic="release", scope="gpu")
          tl.store(counter_ptr + group_id, 0)  # reset counter
}

def persistentPublish (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerSig in triton {
  __syncthreads()
  if tid(0) == 0:
      count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
      if count == num_block_m * tiles_n_this_group - 1:
          st(barrier_ptr + group_id, 1, semantic="release", scope="sys")
          tl.store(counter_ptr + group_id, 0)
}

def consumerSig : CallSignature where
  pointers := [("gemm_done_flag_ptr", .i32), ("input_ptr", .fp16), ("symm_reduced_topk_ptr", .fp16)]
  scalars := [("n_chunk", .integer), ("N_per_chunk", .integer), ("stride_n", .integer)]

def a2aReady (gemm_done_flag_ptr input_ptr symm_reduced_topk_ptr : RegionName) : Body :=
  with_triton_signature consumerSig in triton {
  token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)
  offs_n_chunk = n_chunk * N_per_chunk * stride_n
  input_this_chunk_ptr = dl.consume_token(input_ptr + offs_n_chunk, token)
  reduced_topk_this_chunk_ptr = dl.consume_token(symm_reduced_topk_ptr + offs_n_chunk, token)
}

def ringSig : CallSignature where
  pointers := [("symm_signal_this_chunk_ptr", .i64), ("counter_this_chunk_ptr", .i32)]
  scalars := [("segment", .integer), ("thread_idx", .integer), ("npid", .integer), ("peer", .integer)]

def ringReceive (symm_signal_this_chunk_ptr : RegionName) : Body :=
  with_triton_signature ringSig in triton {
  if thread_idx == 0:
      libshmem_device.signal_wait_until(symm_signal_this_chunk_ptr + segment,
                                        libshmem_device.NVSHMEM_CMP_EQ, 1)
  __syncthreads()
}

def ringPublish (symm_signal_this_chunk_ptr counter_this_chunk_ptr : RegionName) : Body :=
  with_triton_signature ringSig in triton {
  __syncthreads()
  if thread_idx == 0:
      value = atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="release")
      if value == npid - 1:  # all done.
          libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1,
                                    libshmem_device.NVSHMEM_SIGNAL_SET, peer)
  __syncthreads()
}

def finishSig : CallSignature where
  pointers := [("grid_barrier_ptr", .i32), ("symm_barrier_ptr", .i64)]
  scalars := [("pid", .integer), ("rank", .integer), ("num_ranks", .integer)]
  constexpr := ["use_cooperative"]

def a2aGridBarrier (grid_barrier_ptr : RegionName) (use_cooperative : Nat := 1) : Body :=
  with_triton_signature finishSig in triton {
  barrier_on_this_grid(grid_barrier_ptr, use_cooperative)
}

def ringReadySig : CallSignature where
  pointers := [("gemm_done_signal_ptr", .i32), ("counter_ptr", .i32), ("symm_signal_ptr", .i64),
               ("input_ptr", .fp16), ("symm_reduced_topk_ptr", .fp16)]
  scalars := [("n_chunk", .integer), ("num_ranks", .integer), ("N_per_chunk", .integer), ("stride_n", .integer)]

def ringReady (gemm_done_signal_ptr counter_ptr symm_signal_ptr : RegionName) : Body :=
  with_triton_signature ringReadySig in triton {
  gemm_done_signal_this_chunk_ptr = gemm_done_signal_ptr + n_chunk
  counter_this_chunk_ptr = counter_ptr + num_ranks * n_chunk
  symm_signal_this_chunk_ptr = symm_signal_ptr + num_ranks * n_chunk
  token = dl.wait(gemm_done_signal_this_chunk_ptr, 1, scope="gpu", semantic="acquire", waitValue=1)

}

end VeriTile.Bench.MoeReduceRS
