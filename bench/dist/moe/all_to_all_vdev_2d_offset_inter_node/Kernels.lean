-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: transcribed to Lean; full pinned device body and an explicit launch signature
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers
import VeriTile.Dist.Frontend.TritonExt.Constexpr

namespace VeriTile.Bench.MoeAllToAllInterNode
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

/-- The shared parser-checked transcription of the pinned transpose helper. -/
abbrev transposeSource := VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers.transpose

/-- The host allocates i32 metadata and i64 signal words. The token buffers
share the dtype selected by the caller. The host stage is a runtime integer. -/
def interNodeSignature (payloadType : SourceDType) : CallSignature where
  pointers := [
    ("profiler_buf", .u64), ("in_splits_offsets", .i32), ("trans_in_splits_offsets", .i32),
    ("recv_splits_offsets", .i32), ("out_splits_offsets", .i32), ("per_node_offsets", .i32),
    ("local_store_offset", .i32), ("partial_sum_ptr", .i32), ("send_recv_num_tokens", .i32),
    ("signal_pad", .i64), ("grid_barrier_signal", .i64), ("input", payloadType),
    ("output", payloadType), ("transfer_buffer", payloadType)]
  scalars := [("stage", .integer)]
  constexpr := [
    "total_stages", "max_num_token", "sig_pad_len", "rank_in_row", "token_len_elem",
    "local_world_size", "num_expert_per_rank", "launch_cooperative_grid", "has_input_off",
    "profiling", "num_warps", "MAJOR_ALIGN", "COPY_BLOCK_SIZE"]

-- Keep the full original in the source gate while pasted SIMT suites are
-- unsupported. The guarded declaration does not export an executable Body.
/-- error: unsupported compound statement in Triton body -/
#guard_msgs in
def all_to_all_v_2d_inter_node_kernel
    (payloadType : SourceDType)
    (profiler_buf in_splits_offsets trans_in_splits_offsets recv_splits_offsets out_splits_offsets
      per_node_offsets local_store_offset partial_sum_ptr send_recv_num_tokens : RegionName)
    (stage : Int) (total_stages : Nat)
    (signal_pad grid_barrier_signal input output transfer_buffer : RegionName)
    (max_num_token sig_pad_len : Nat) (rank_in_row : Bool)
    (token_len_elem local_world_size num_expert_per_rank : Nat)
    (launch_cooperative_grid has_input_off profiling : Bool) (num_warps MAJOR_ALIGN COPY_BLOCK_SIZE : Nat) :
    Body :=
  with_triton_signature (interNodeSignature payloadType) in triton {
    profiler = Profiler.create(
        profiler_buffer=profiler_buf,
        group_id=0,
        num_groups=1,
        is_leader=(tid(0) == 0),
        ENABLE_PROFILING=profiling,
    )
    thread_idx = tid(0)
    warp_id = thread_idx // 32
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nnodes = world_size // local_world_size
    nsplits = world_size * num_expert_per_rank
    splits_per_node = num_expert_per_rank * local_world_size
    data_elem_size = tl.constexpr(input.dtype.element_ty.primitive_bitwidth) // 8
    splits_elem_size = tl.constexpr(in_splits_offsets.dtype.element_ty.primitive_bitwidth) // 8
    token_len_bytes_i64 = tl.cast(token_len_elem * data_elem_size, tl.int64)
    token_len_elem_i64 = tl.cast(token_len_elem, tl.int64)

    in_splits = in_splits_offsets
    in_offsets = in_splits_offsets + nsplits  # local output offset
    out_splits = out_splits_offsets
    out_source_offset = out_splits_offsets + nsplits
    trans_in_splits = trans_in_splits_offsets
    per_node_offsets = trans_in_splits_offsets + nsplits
    recv_splits = recv_splits_offsets  # received out_splits
    recv_offsets = recv_splits_offsets + nsplits  # per-node offsets
    exchange_meta_signal = signal_pad
    per_node_data_signal = signal_pad + 1
    intra_barrier_signal = signal_pad + 1 + nnodes
    rank_major_in_splits = in_splits

    profiler = profiler.record(is_start=True, task_type=0)  # build meta
    if pid == 0:
        offs = tl.arange(0, sig_pad_len)
        tl.store(signal_pad + offs, 0)
        last_stage = (stage + total_stages - 1) % total_stages
        tl.store(send_recv_num_tokens + last_stage * 2 + tl.arange(0, 2), -1)
        libshmem_device.barrier_all_block()
        if not rank_in_row:
            transpose_kernel(
                in_splits,
                trans_in_splits,
                num_expert_per_rank,
                world_size,
                BLOCK_M=16,
                BLOCK_N=32,
            )
            rank_major_in_splits = trans_in_splits
        __syncthreads()
        for nid in range(nnodes):
            single_block_prefix_sum_kernel_scan_scan(
                rank_major_in_splits + nid * splits_per_node,
                partial_sum_ptr,
                per_node_offsets + nid * splits_per_node,  # as the output
                local_world_size,
                num_expert_per_rank,
                num_warps=num_warps,
            )
            __syncthreads()
        __syncthreads()
        if not has_input_off:
            single_block_prefix_sum_kernel_scan_scan(
                in_splits,
                partial_sum_ptr,
                in_offsets,  # as the output
                world_size if rank_in_row else num_expert_per_rank,
                num_expert_per_rank if rank_in_row else world_size,
                num_warps=num_warps,
            )
            __syncthreads()
    profiler = profiler.record(is_start=False, task_type=0)  # build meta

    profiler = profiler.record(is_start=True, task_type=1)  # grid_barrier
    barrier_on_this_grid(grid_barrier_signal, launch_cooperative_grid)
    membar(scope="gl")
    profiler = profiler.record(is_start=False, task_type=1)  # grid_barrier

    profiler = profiler.record(is_start=True, task_type=2)  # exchange
    if pid == 0:
        for tgt_rank in range(warp_id, world_size, num_warps):
            libshmem_device.putmem_signal_nbi_warp(
                recv_splits + rank * num_expert_per_rank,
                rank_major_in_splits + tgt_rank * num_expert_per_rank,
                num_expert_per_rank * splits_elem_size,
                exchange_meta_signal,
                1,
                libshmem_device.NVSHMEM_SIGNAL_ADD,
                tgt_rank,
            )
            libshmem_device.putmem_signal_nbi_warp(
                recv_offsets + rank * num_expert_per_rank,
                per_node_offsets + tgt_rank * num_expert_per_rank,
                num_expert_per_rank * splits_elem_size,
                exchange_meta_signal,
                1,
                libshmem_device.NVSHMEM_SIGNAL_ADD,
                tgt_rank,
            )
    else:
        for tgt_node_offset in range(nnodes):
            tgt_node = (node_id + tgt_node_offset) % nnodes
            tgt_relay = local_rank + tgt_node * local_world_size
            for idx in range(pid - 1, splits_per_node, num_pid - 1):
                tgt_local_rank = idx // num_expert_per_rank
                eid = idx % num_expert_per_rank
                tgt_rank = tgt_local_rank + tgt_node * local_world_size
                split_id = tgt_rank * num_expert_per_rank + eid if rank_in_row else eid * world_size + tgt_rank
                split_val = ld(in_splits + split_id)
                offset_val = ld(in_offsets + split_id)
                per_node_off_val = ld(per_node_offsets + tgt_rank * num_expert_per_rank + eid)
                libshmem_device.putmem_nbi_block(
                    transfer_buffer +
                    tl.cast(node_id * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64,
                    input + tl.cast(offset_val, tl.int64) * token_len_elem_i64,
                    tl.cast(split_val, tl.int64) * token_len_bytes_i64,
                    tgt_relay,
                )
            membar(scope="gl")
            __syncthreads()
            libshmem_device.fence()
            if thread_idx == 0:
                libshmem_device.signal_op(
                    per_node_data_signal + node_id,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_ADD,
                    tgt_relay,
                )
    profiler = profiler.record(is_start=False, task_type=2)  # exchange

    profiler = profiler.record(is_start=True, task_type=3)  # wait metadata + compute offsets
    if pid == 0:
        while ld_acquire(exchange_meta_signal, "sys") != 2 * world_size:
            pass
        if rank_in_row:
            transpose_kernel(
                recv_splits,
                out_splits,
                world_size,
                num_expert_per_rank,
                BLOCK_M=16,
                BLOCK_N=32,
            )
        else:
            with dl.simt_exec_region() as (simt_tid, threads_per_block):
                for idx in range(simt_tid, nsplits, threads_per_block):
                    out_splits_val = ld(recv_splits + idx)
                    st(out_splits + idx, out_splits_val)
        __syncthreads()
        single_block_prefix_sum_kernel_scan_scan(
            out_splits,
            partial_sum_ptr,
            out_source_offset,  # as the output
            num_expert_per_rank if rank_in_row else world_size,  # row and col are reversed
            world_size if rank_in_row else num_expert_per_rank,
            num_warps=num_warps,
            MAJOR_ALIGN=MAJOR_ALIGN,
        )
        __syncthreads()
        if thread_idx == 0:
            num_send_tokens = ld(in_offsets + nsplits - 1, scope='gpu', semantic='acquire') + ld(
                in_splits + nsplits - 1, scope='gpu', semantic='acquire')
            num_send_tokens = tl.cast(num_send_tokens, tl.int32)
            num_recv_tokens = ld(out_source_offset + nsplits - 1, scope='gpu', semantic='acquire') + ld(
                out_splits + nsplits - 1, scope='gpu', semantic='acquire')
            num_recv_tokens = tl.cast(num_recv_tokens, tl.int32)
            st(send_recv_num_tokens + stage * 2, num_send_tokens, scope='gpu', semantic='release')
            st(send_recv_num_tokens + stage * 2 + 1, num_recv_tokens, scope='gpu', semantic='release')
        barrier_all_intra_node_atomic_cas_block(local_rank, rank, local_world_size, intra_barrier_signal)
    barrier_on_this_grid(grid_barrier_signal, launch_cooperative_grid)
    membar(scope="sys")
    profiler = profiler.record(is_start=False, task_type=3)  # wait metadata + compute offsets

    profiler = profiler.record(is_start=True, task_type=4)  # pull local data
    num_push_pids = num_pid - 1
    for src_node_offset in range(nnodes):
        src_node = (node_id + src_node_offset) % nnodes
        for idx in range(pid, splits_per_node, num_pid):
            tgt_local_rank = idx // num_expert_per_rank
            eid = idx % num_expert_per_rank
            tgt_rank = tgt_local_rank + src_node * local_world_size
            tgt_transfer_rank = tgt_local_rank + node_id * local_world_size
            split_id = eid * world_size + tgt_rank if rank_in_row else tgt_rank * num_expert_per_rank + eid

            if src_node != node_id:
                remote_signal = dl.symm_at(per_node_data_signal, tgt_transfer_rank)
                if thread_idx == 0:
                    while ld_acquire(remote_signal + src_node, "sys") < num_push_pids:
                        pass
                __syncthreads()

            store_offset_val = ld(out_source_offset + split_id)
            split_val = ld(out_splits + split_id)
            per_node_off_val = ld(recv_offsets + tgt_rank * num_expert_per_rank + eid)

            libshmem_device.getmem_block(
                output + tl.cast(store_offset_val, tl.int64) * token_len_elem_i64,
                transfer_buffer + tl.cast(src_node * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64,
                tl.cast(split_val, tl.int64) * token_len_bytes_i64,
                tgt_transfer_rank,
            )
    profiler = profiler.record(is_start=False, task_type=4)  # pull local data

    profiler = profiler.record(is_start=True, task_type=5)  # barrier
    barrier_on_this_grid(grid_barrier_signal, launch_cooperative_grid)
    if pid == 0:
        libshmem_device.barrier_all_block()
    profiler = profiler.record(is_start=False, task_type=5)  # barrier
}

end VeriTile.Bench.MoeAllToAllInterNode
