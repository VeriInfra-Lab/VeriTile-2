-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py:44-53,146-156,203-220,291-292,297-309,545-565,593-614,678-695
-- Licence: MIT
-- Changes: transcribed to Lean; complete V1 and source helpers; cw variant splits get and writeback loops with an unconditional cooperative grid barrier.
import bench.dist.moe.all_to_all_vdev_2d_offset.Sources

/-! D2 part 3 of 3 (#1458): the owner-approved cw variant of the V1 root; it selects cooperative launch and disabled profiling. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonDist.DistProcedures
open VeriTile.Dist.Frontend.TritonExt.Profiler VeriTile.Dist.Frontend.TritonExt.Constexpr
open VeriTile.Dist.Frontend.TritonExt.Range VeriTile.Dist.Frontend.TritonExt.PointerOperands
open VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
set_option linter.unusedVariables false
set_option maxRecDepth 24000
set_option maxHeartbeats 60000000
def all_to_all_v_2d_kernel_repaired_cw
    (payloadType : SourceDType)
    (profiler_buf in_splits_offsets out_splits_offsets local_split_offset partial_sum_ptr signal_pad_ptr recv_data send_data : RegionName)
    (token_stride num_expert_per_rank MAJOR_ALIGN num_warps : Nat)
    (rank_in_row has_input_off : Bool) : Body :=
  let launch_cooperative_grid : Bool := Bool.true
  let profiling : Bool := Bool.false
  with_checked_dist_procedures [single_block_prefix_sum_kernel_scan_scan := prefixBinding, exchange_split_offset_2d_intra_node := exchangeBinding] in
  with_triton_signature (v1Signature payloadType) in triton {
    profiler = Profiler.create(
        profiler_buffer=profiler_buf,
        group_id=0,
        num_groups=1,
        is_leader=(tid(0) == 0),
        ENABLE_PROFILING=profiling,
    )
    rank = dl.rank()
    world_size = dl.num_ranks()
    nsplits = world_size * num_expert_per_rank
    if rank_in_row:
        M, N = world_size, num_expert_per_rank
    else:
        M, N = num_expert_per_rank, world_size
    out_splits = out_splits_offsets
    source_offset = out_splits_offsets + nsplits
    barrier_ptr = signal_pad_ptr
    grid_barrier = signal_pad_ptr + world_size
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)

    if pid == 0:
        barrier_all_intra_node_atomic_cas_block(rank, rank, world_size, barrier_ptr)

        profiler = profiler.record(is_start=True, task_type=0)
        exchange_split_offset_2d_intra_node(
            in_splits_offsets,
            out_splits_offsets,
            partial_sum_ptr,
            barrier_ptr,
            num_expert_per_rank,
            rank_in_row=rank_in_row,
            has_input_off=has_input_off,
            extra_barrier=False,
            num_warps=num_warps,
        )  # this kernel has a barrier after exchange
        profiler = profiler.record(is_start=False, task_type=0)

        profiler = profiler.record(is_start=True, task_type=1)
        single_block_prefix_sum_kernel_scan_scan(
            out_splits,
            partial_sum_ptr,
            local_split_offset,  # as the output
            N,
            M,  # important: now `M` is the minor size after transpose
            num_warps=num_warps,
            MAJOR_ALIGN=MAJOR_ALIGN,
        )
        profiler = profiler.record(is_start=False, task_type=1)

    profiler = profiler.record(is_start=True, task_type=2)
    if num_pid != 1:
        barrier_on_this_grid(grid_barrier, launch_cooperative_grid)
    else:
        __syncthreads()  # make sure `local_split_offset` is ready
    profiler = profiler.record(is_start=False, task_type=2)

    profiler = profiler.record(is_start=True, task_type=3)
    elem_size = tl.constexpr(send_data.dtype.element_ty.primitive_bitwidth) // 8
    token_stride_bytes_i64 = tl.cast(token_stride * elem_size, tl.int64)
    token_stride_i64 = tl.cast(token_stride, tl.int64)

    rr_shift = (rank if rank_in_row else rank * num_expert_per_rank)  # round-robin
    for idx in range(pid, nsplits, num_pid):
        task_id = (idx + rr_shift) % nsplits
        chunk_size_bytes = tl.cast(tl.load(out_splits + task_id), tl.int64) * token_stride_bytes_i64
        read_offset = tl.cast(tl.load(source_offset + task_id), tl.int64) * token_stride_i64
        local_off = tl.load(local_split_offset + task_id)
        write_offset = tl.cast(local_off, tl.int64) * token_stride_i64
        peer = (task_id % M if rank_in_row else task_id // M)  # important: splits/offs are transposed, using `M` instead of `N` to compute peer
        libshmem_device.getmem_nbi_block(recv_data + write_offset, send_data + read_offset, chunk_size_bytes, peer)
    barrier_on_this_grid(grid_barrier, launch_cooperative_grid)
    for idx in range(pid, nsplits, num_pid):
        task_id = (idx + rr_shift) % nsplits
        tl.store(source_offset + task_id, tl.load(local_split_offset + task_id))
    profiler = profiler.record(is_start=False, task_type=3)
}

end VeriTile.Bench.AllToAllVdev2DOffset
