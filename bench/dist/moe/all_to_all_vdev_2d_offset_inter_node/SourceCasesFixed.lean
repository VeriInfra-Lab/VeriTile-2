-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: transcribed to Lean; complete repaired device body (C1-C16 and non-repairs N1-N2 in check_sources.py); the two pinned callees bound as checked procedures; reading 4 enabled (READING4_OPTION); root form (ROOT_FORM): cooperative launch and disabled profiling as root lets, launch premise nnodes > 0, maxHeartbeats 240000000
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Kernels
import bench.dist.moe.all_to_all_vdev_2d_offset.Kernels
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Constexpr

namespace VeriTile.Bench.MoeAllToAllInterNode
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
-- The SIMT colon suite now normalizes; activate the already imported
-- constexpr grammar so the full probe reaches the remaining frontend gap.
open VeriTile.Dist.Frontend.TritonExt.Constexpr
open VeriTile.Dist.Frontend.TritonDist.DistProcedures
open VeriTile.Dist.Frontend.TritonExt.Profiler VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.PointerOperands VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
set_option maxRecDepth 24000
set_option maxHeartbeats 60000000

/-- D3 L40 imports the scan from the D2 file; D2's source gate checks its
quotation and `prefixBinding`. D3 L46–66 is the shared transpose
(`transposeSource`); both D3 calls (L144, L239) pass i32 split tables. -/
def transposeSignature : CallSignature where
  pointers := [("ptr_x", .i32), ("ptr_y", .i32)]
  scalars := [("M", .integer), ("N", .integer)]
  constexpr := ["BLOCK_M", "BLOCK_N"]

def transposeBinding : Binding where
  source := transposeSource
  signature := transposeSignature

set_option maxHeartbeats 240000000 in
-- A13 reading (b′) (D3 row 5, C16; signed 2026-12-14, owner list 29); Coverage allowlist in
-- scripts/check_implicit_region_exceptions.py.
set_option tritonDist.a13ReadingB5 true in
-- A13 reading 3 (#1476, C8 and C11; signed 2026-12-15, owner list 34); Coverage allowlist in
-- scripts/check_implicit_region_exceptions.py.
set_option tritonDist.a13Reading3 true in
set_option tritonDist.warpStridedPuts true in
def all_to_all_v_2d_inter_node_kernel
    (payloadType : SourceDType)
    (profiler_buf in_splits_offsets trans_in_splits_offsets recv_splits_offsets out_splits_offsets
      per_node_offsets local_store_offset partial_sum_ptr send_recv_num_tokens : RegionName)
    (stage : Int) (total_stages : Nat)
    (signal_pad grid_barrier_signal input output transfer_buffer : RegionName)
    (max_num_token sig_pad_len : Nat) (rank_in_row : Bool)
    (token_len_elem local_world_size num_expert_per_rank : Nat)
    (has_input_off : Bool) (num_warps MAJOR_ALIGN COPY_BLOCK_SIZE : Nat) :
    Body :=
  let launch_cooperative_grid : Bool := Bool.true
  let profiling : Bool := Bool.false
  with_checked_dist_procedures [
      single_block_prefix_sum_kernel_scan_scan := VeriTile.Bench.AllToAllVdev2DOffset.prefixBinding,
      transpose_kernel := transposeBinding] launch_positive [nnodes] in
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
    relay_splits = per_node_offsets
    relay_offsets = relay_splits + nsplits
    per_node_offsets = trans_in_splits_offsets + nsplits
    recv_splits = recv_splits_offsets  # received out_splits
    recv_offsets = recv_splits_offsets + nsplits  # per-node offsets
    exchange_meta_signal = signal_pad
    per_node_data_signal = signal_pad + 1
    intra_barrier_signal = signal_pad + 1 + nnodes
    fwd_signal = signal_pad + 1 + nnodes + local_world_size
    fwd_buffer = transfer_buffer + tl.cast((nnodes + 1) * max_num_token, tl.int64) * token_len_elem_i64
    rank_major_in_splits = in_splits if rank_in_row else trans_in_splits

    profiler = profiler.record(is_start=True, task_type=0)  # build meta
    if pid == 0:
        if thread_idx == 0:
            for zero_word in range(1 + nnodes):
                libshmem_device.signal_op(signal_pad + zero_word, 0, libshmem_device.NVSHMEM_SIGNAL_SET, rank)
            for zero_word in range(local_world_size):
                libshmem_device.signal_op(fwd_signal + zero_word, 0, libshmem_device.NVSHMEM_SIGNAL_SET, rank)
        libshmem_device.quiet()
        __syncthreads()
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
    libshmem_device.quiet()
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
                libshmem_device.putmem_nbi_block(relay_splits + node_id * splits_per_node + idx, in_splits + split_id, splits_elem_size, tgt_relay)
                libshmem_device.putmem_nbi_block(relay_offsets + node_id * splits_per_node + idx,
                                                 per_node_offsets + tgt_rank * num_expert_per_rank + eid,
                                                 splits_elem_size, tgt_relay)
            membar(scope="gl")
            libshmem_device.quiet()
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
        libshmem_device.signal_wait_until(exchange_meta_signal, libshmem_device.NVSHMEM_CMP_EQ, 2 * world_size)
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
            num_send_tokens = ld(in_offsets + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire') + ld(
                in_splits + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire')
            num_send_tokens = tl.cast(num_send_tokens, tl.int32)
            num_recv_tokens = ld(out_source_offset + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire') + ld(
                out_splits + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire')
            num_recv_tokens = tl.cast(num_recv_tokens, tl.int32)
            st(send_recv_num_tokens + stage * 2, num_send_tokens, scope='gpu', semantic='release')
            st(send_recv_num_tokens + stage * 2 + 1, num_recv_tokens, scope='gpu', semantic='release')
        __syncthreads()
        for relay_src_node in range(nnodes):
            libshmem_device.signal_wait_until(per_node_data_signal + relay_src_node, libshmem_device.NVSHMEM_CMP_GE, num_pid - 1)
        for fwd_src_node in range(nnodes):
            for fwd_idx in range(splits_per_node):
                fwd_split = ld(relay_splits + fwd_src_node * splits_per_node + fwd_idx)
                fwd_off = ld(relay_offsets + fwd_src_node * splits_per_node + fwd_idx)
                libshmem_device.putmem_nbi_block(
                    fwd_buffer +
                    tl.cast((local_rank * nnodes + fwd_src_node) * max_num_token + fwd_off, tl.int64) * token_len_elem_i64,
                    transfer_buffer + tl.cast(fwd_src_node * max_num_token + fwd_off, tl.int64) * token_len_elem_i64,
                    tl.cast(fwd_split, tl.int64) * token_len_bytes_i64,
                    fwd_idx // num_expert_per_rank + node_id * local_world_size,
                )
        libshmem_device.quiet()
        __syncthreads()
        if thread_idx == 0:
            for fwd_local_rank in range(local_world_size):
                libshmem_device.signal_op(
                    fwd_signal + local_rank,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_SET,
                    fwd_local_rank + node_id * local_world_size,
                )
    libshmem_device.quiet()
    barrier_on_this_grid(grid_barrier_signal, launch_cooperative_grid)
    membar(scope="sys")
    profiler = profiler.record(is_start=False, task_type=3)  # wait metadata + compute offsets

    profiler = profiler.record(is_start=True, task_type=4)  # pull local data
    for fwd_relay in range(local_world_size):
        libshmem_device.signal_wait_until(fwd_signal + fwd_relay, libshmem_device.NVSHMEM_CMP_EQ, 1)
    libshmem_device.signal_wait_until(exchange_meta_signal, libshmem_device.NVSHMEM_CMP_EQ, 2 * world_size)
    num_push_pids = num_pid - 1
    for src_node_offset in range(nnodes):
        src_node = (node_id + src_node_offset) % nnodes
        for idx in range(pid, splits_per_node, num_pid):
            tgt_local_rank = idx // num_expert_per_rank
            eid = idx % num_expert_per_rank
            tgt_rank = tgt_local_rank + src_node * local_world_size
            tgt_transfer_rank = tgt_local_rank + node_id * local_world_size
            split_id = eid * world_size + tgt_rank if rank_in_row else tgt_rank * num_expert_per_rank + eid

            store_offset_val = ld(out_source_offset + split_id)
            split_val = ld(out_splits + split_id)
            per_node_off_val = ld(recv_offsets + tgt_rank * num_expert_per_rank + eid)

            libshmem_device.getmem_block(
                output + tl.cast(store_offset_val, tl.int64) * token_len_elem_i64,
                fwd_buffer + tl.cast((tgt_local_rank * nnodes + src_node) * max_num_token + per_node_off_val,
                                     tl.int64) * token_len_elem_i64,
                tl.cast(split_val, tl.int64) * token_len_bytes_i64,
                rank,
            )
    profiler = profiler.record(is_start=False, task_type=4)  # pull local data

    profiler = profiler.record(is_start=True, task_type=5)  # barrier
    libshmem_device.quiet()
    barrier_on_this_grid(grid_barrier_signal, launch_cooperative_grid)
    if pid == 0:
        libshmem_device.barrier_all_block()
    profiler = profiler.record(is_start=False, task_type=5)  # barrier
}

end VeriTile.Bench.MoeAllToAllInterNode
