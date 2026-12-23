-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allreduce.py:1-1209
-- Licence: MIT
-- Changes: transcribed to Lean, allreduce_repaired.py allreduce_one_shot_tma_push_intra_node_kernel with the Q1(a) barrier before the wait under a BF16 signature
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonDist.Segments

namespace VeriTile.Bench.NanoGPT.Allreduce.Reference.OneShotTMARepaired
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Constexpr

def signature : CallSignature where
  pointers := [("input_ptr", .bf16), ("output_ptr", .bf16), ("symm_signal_ptr", .i64), ("symm_recv_ptr", .bf16), ("grid_barrier_ptr", .i32)]
  scalars := [("M", .integer), ("N", .integer), ("rank", .integer), ("n_elements", .integer)]
  constexpr := ["world_size", "BLOCK_SIZE_REDUCE_M", "BLOCK_SIZE_REDUCE_N", "use_cooperative"]

/-- error: <input>:3:39: expected tritonDType -/
#guard_msgs in
example (input_ptr output_ptr symm_signal_ptr symm_recv_ptr grid_barrier_ptr : RegionName) (world_size BLOCK_SIZE_REDUCE_M BLOCK_SIZE_REDUCE_N use_cooperative : Nat) :
    Body := with_triton_signature signature in triton {
    tl.static_assert(input_ptr.dtype == output_ptr.dtype)
    symm_recv_ptr = tl.cast(symm_recv_ptr, input_ptr.dtype)

    thread_idx = tid(0)
    pid = tl.program_id(0)
    num_pid = tl.num_programs(axis=0)
    elem_size = tl.constexpr(input_ptr.dtype.element_ty.primitive_bitwidth) // 8

    if pid == 0:
        offs = tl.arange(0, world_size)
        tl.store(symm_signal_ptr + offs, 0)
        libshmem_device.barrier_all_block()
    barrier_on_this_grid(grid_barrier_ptr, use_cooperative)

    for peer in range(pid, world_size, num_pid):
        libshmem_device.putmem_signal_nbi_block(
            symm_recv_ptr + n_elements * rank,
            input_ptr,
            n_elements * elem_size,
            symm_signal_ptr + rank,
            1,
            libshmem_device.NVSHMEM_SIGNAL_SET,
            peer,
        )

    __syncthreads()
    if thread_idx < world_size:
        libshmem_device.signal_wait_until(symm_signal_ptr + thread_idx, libshmem_device.NVSHMEM_CMP_EQ, 1)
    __syncthreads()

    kernel_ring_reduce_tma(
        symm_recv_ptr,
        output_ptr,
        M,
        N,
        rank,
        world_size,
        BLOCK_SIZE_M=BLOCK_SIZE_REDUCE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_REDUCE_N,
    )
}

end VeriTile.Bench.NanoGPT.Allreduce.Reference.OneShotTMARepaired
