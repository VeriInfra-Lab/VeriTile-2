-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py:44-53,146-156,203-220,291-292,297-309,545-565,593-614,678-695
-- Licence: MIT
-- Changes: transcribed to Lean; complete V1 and source helpers; cw variant splits get and writeback loops with an unconditional cooperative grid barrier.
import VeriTile.Dist.Frontend.TritonDist.DistProcedures
import VeriTile.Dist.Frontend.TritonExt.Profiler
import VeriTile.Dist.Frontend.TritonExt.Constexpr
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.PointerOperands
import VeriTile.Meta.StatementAudit

/-! D2: exact pinned helper and original V1 source quotations, plus the owner-approved cw variant. V2 and the historical bm refusal remain in SourceCases.lean.in. The V1 roots select cooperative launch and disabled profiling. -/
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
def prefixSignature : CallSignature where
  pointers := [("split_ptr", .i32),
    ("partial_sum_ptr", .i32),
    ("res_ptr", .i32)]
  scalars := [("M", .integer), ("N", .integer)]
  constexpr := ["num_warps", "exclusive", "MAJOR_ALIGN"]

def exchangeSignature : CallSignature where
  pointers := [("in_splits_offsets", .i32),
    ("out_splits_offsets", .i32),
    ("partial_sum_ptr", .i32),
    ("symm_signal_ptr", .i64)]
  scalars := []
  constexpr := ["num_expert_per_rank", "rank_in_row", "has_input_off", "extra_barrier", "num_warps"]

def v1Signature (payloadType : SourceDType) : CallSignature where
  pointers := [("profiler_buf", .u64),
    ("in_splits_offsets", .i32),
    ("out_splits_offsets", .i32),
    ("local_split_offset", .i32),
    ("partial_sum_ptr", .i32),
    ("signal_pad_ptr", .i64),
    ("recv_data", payloadType),
    ("send_data", payloadType)]
  scalars := []
  constexpr := ["token_stride", "num_expert_per_rank", "rank_in_row", "has_input_off", "MAJOR_ALIGN", "launch_cooperative_grid", "num_warps", "profiling"]

def v2Signature (payloadType : SourceDType) : CallSignature where
  pointers := [("profiler_buf", .u64),
    ("input", payloadType),
    ("output", payloadType),
    ("input_splits", .i32),
    ("output_splits", .i32),
    ("send_recv_num_tokens", .i32),
    ("symm_splits_workspace", .i32),
    ("symm_data_workspace", payloadType),
    ("partial_sum_ptr", .i32),
    ("signal_pad_ptr", .i64)]
  scalars := [("stage", .integer)]
  constexpr := ["total_stages", "rank_in_row", "token_len", "num_expert_per_rank", "profiling", "copy_to_symm_buffer", "launch_cooperative_grid", "num_warps", "COPY_BLOCK_SIZE"]


def prefixSource : SourceProcedure := with_dist_source in
  with_triton_params (split_ptr,partial_sum_ptr,res_ptr,M,N,num_warps,exclusive,MAJOR_ALIGN)
  constexpr_args [num_warps,exclusive,MAJOR_ALIGN] in triton {
    WARP_SIZE: tl.constexpr = 32
    nsplits = M * N
    thread_idx = tid(0)
    lane_id = laneid()
    warp_id = thread_idx // WARP_SIZE
    prefix_target = tl.cast(0, split_ptr.dtype.element_ty)

    if MAJOR_ALIGN <= 1:
        total_tiles = tl.cdiv(nsplits, WARP_SIZE)
        iters = tl.cdiv(total_tiles, num_warps)
        for i in range(iters):
            warp_task_id = i * num_warps + warp_id
            tile_start = warp_task_id * WARP_SIZE
            valid_len = tl.minimum(WARP_SIZE, nsplits - tile_start)
            if valid_len > 0:
                val = ld(split_ptr + tile_start +
                         lane_id) if lane_id < valid_len else tl.cast(0, split_ptr.dtype.element_ty)
                prefix_inclusive = warp_prefix_sum_kernel(val, lane_id, valid_len)
                prefix_target = prefix_inclusive - val if exclusive else prefix_inclusive
                if lane_id == valid_len - 1:
                    st(partial_sum_ptr + warp_task_id, prefix_inclusive)
            __syncthreads()

            # using the first warp to do inclusive prefix sum for partial sum
            num_tiles_this_iter = tl.minimum(num_warps, total_tiles - i * num_warps)
            if warp_id == 0:
                val = ld(partial_sum_ptr + i * num_warps +
                         lane_id) if lane_id < num_tiles_this_iter else tl.cast(0, split_ptr.dtype.element_ty)
                prefix_inclusive = warp_prefix_sum_kernel(val, lane_id, num_tiles_this_iter)
                if i > 0:
                    prefix_inclusive += ld(partial_sum_ptr + i * num_warps - 1)
                if lane_id < num_tiles_this_iter:
                    st(partial_sum_ptr + i * num_warps + lane_id, prefix_inclusive)
            __syncthreads()

            # add back the offset for each elem
            if lane_id < valid_len:
                if warp_task_id > 0:
                    prefix_target += ld(partial_sum_ptr + warp_task_id - 1)
                st(res_ptr + tile_start + lane_id, prefix_target)
    else:
        # we have to identify the last warp of each row to handle the alignment
        num_tiles_per_row = tl.cdiv(N, WARP_SIZE)
        total_tiles = M * num_tiles_per_row
        iters = tl.cdiv(total_tiles, num_warps)

        for i in range(iters):
            warp_task_id = i * num_warps + warp_id
            row_idx = warp_task_id // num_tiles_per_row
            col_tile_idx = warp_task_id % num_tiles_per_row
            tile_start_flat = row_idx * N + col_tile_idx * WARP_SIZE
            valid_len = tl.minimum(WARP_SIZE, N - col_tile_idx * WARP_SIZE)
            is_valid_tile = warp_task_id < total_tiles and valid_len > 0

            if is_valid_tile:
                val = ld(split_ptr + tile_start_flat +
                         lane_id) if lane_id < valid_len else tl.cast(0, split_ptr.dtype.element_ty)
                prefix_inclusive = warp_prefix_sum_kernel(val, lane_id, valid_len)
                prefix_target = prefix_inclusive - val if exclusive else prefix_inclusive
                if lane_id == valid_len - 1:
                    st(partial_sum_ptr + warp_task_id, prefix_inclusive)
            __syncthreads()

            num_tiles_this_iter = tl.minimum(num_warps, total_tiles - i * num_warps)
            if warp_id == 0:
                val = ld(partial_sum_ptr + i * num_warps +
                         lane_id) if lane_id < num_tiles_this_iter else tl.cast(0, split_ptr.dtype.element_ty)
                prefix_inclusive = warp_prefix_sum_kernel(val, lane_id, num_tiles_this_iter)
                if i > 0:
                    prefix_inclusive += ld(partial_sum_ptr + i * num_warps - 1)

                for k in range(num_tiles_this_iter):
                    g_tile_id = i * num_warps + k
                    if (g_tile_id + 1) % num_tiles_per_row == 0:
                        row_end_sum = __shfl_sync_i32(0xFFFFFFFF, prefix_inclusive, k)
                        aligned_val = (row_end_sum + MAJOR_ALIGN - 1) // MAJOR_ALIGN * MAJOR_ALIGN
                        aligned_val = tl.maximum(aligned_val, MAJOR_ALIGN)
                        delta = aligned_val - row_end_sum
                        if lane_id >= k:
                            prefix_inclusive += delta
                if lane_id < num_tiles_this_iter:
                    st(partial_sum_ptr + i * num_warps + lane_id, prefix_inclusive)
            __syncthreads()

            # add back the offset for each elem
            if lane_id < valid_len:
                if warp_task_id > 0:
                    prefix_target += ld(partial_sum_ptr + warp_task_id - 1)
                st(res_ptr + tile_start_flat + lane_id, prefix_target)
}
def prefixBinding : Binding where
  source := prefixSource
  signature := prefixSignature
  lane := Bool.true
  defaults := [("exclusive", .bool Bool.true), ("MAJOR_ALIGN", .nat 1)]

def exchangeSource : SourceProcedure := with_dist_source in
  with_triton_params (in_splits_offsets,out_splits_offsets,partial_sum_ptr,symm_signal_ptr,num_expert_per_rank,rank_in_row,has_input_off,extra_barrier,num_warps)
  constexpr_args [num_expert_per_rank,rank_in_row,has_input_off,extra_barrier,num_warps] in triton {
    rank = dl.rank()
    world_size = dl.num_ranks()
    nsplits = world_size * num_expert_per_rank

    in_splits = in_splits_offsets
    in_offset = in_splits_offsets + nsplits
    out_splits = out_splits_offsets
    source_offset = out_splits_offsets + nsplits
    if not has_input_off:
        single_block_prefix_sum_kernel_scan_scan(
            in_splits,
            partial_sum_ptr,
            in_offset,  # as the output
            world_size if rank_in_row else num_expert_per_rank,
            num_expert_per_rank if rank_in_row else world_size,
            num_warps=num_warps,
        )
        __syncthreads()

    if extra_barrier:
        barrier_all_intra_node_atomic_cas_block(rank, rank, world_size, symm_signal_ptr)

    with dl.simt_exec_region() as (thread_idx, threads_per_block):
        for idx in range(thread_idx, nsplits, threads_per_block):
            if rank_in_row:
                peer_off = idx // num_expert_per_rank
                peer = (rank + peer_off) % world_size
                e = idx % num_expert_per_rank
                dst_offset = e * world_size + rank
                ld_idx = peer * num_expert_per_rank + e
            else:
                peer = idx % world_size
                e = idx // world_size
                dst_offset = rank * num_expert_per_rank + e
                ld_idx = idx
            split_val = ld(in_splits + ld_idx)
            offset_val = ld(in_offset + ld_idx)
            remote_out_splits = dl.symm_at(out_splits, peer)
            remote_source_offset = dl.symm_at(source_offset, peer)
            st(remote_out_splits + dst_offset, split_val)
            st(remote_source_offset + dst_offset, offset_val)

    barrier_all_intra_node_atomic_cas_block(rank, rank, world_size, symm_signal_ptr)
}

def exchangeBinding : Binding where
  source := exchangeSource
  signature := exchangeSignature
  lane := Bool.false
  defaults := [("rank_in_row", .bool Bool.true), ("has_input_off", .bool Bool.false), ("extra_barrier", .bool Bool.false), ("num_warps", .nat 32)]


def single_block_prefix_sum_kernel_scan_scan
    (split_ptr partial_sum_ptr res_ptr : RegionName)
    (num_warps MAJOR_ALIGN : Nat)
    (exclusive : Bool) : Body :=
  with_dist_procedures [single_block_prefix_sum_kernel_scan_scan := prefixBinding] in
  with_triton_signature prefixSignature in triton {
    single_block_prefix_sum_kernel_scan_scan(split_ptr, partial_sum_ptr, res_ptr, M, N, num_warps, exclusive, MAJOR_ALIGN)
}

def exchange_split_offset_2d_intra_node
    (in_splits_offsets out_splits_offsets partial_sum_ptr symm_signal_ptr : RegionName)
    (num_expert_per_rank num_warps : Nat)
    (rank_in_row has_input_off extra_barrier : Bool) : Body :=
  with_checked_dist_procedures [single_block_prefix_sum_kernel_scan_scan := prefixBinding, exchange_split_offset_2d_intra_node := exchangeBinding] in
  with_triton_signature exchangeSignature in triton {
    exchange_split_offset_2d_intra_node(in_splits_offsets, out_splits_offsets, partial_sum_ptr, symm_signal_ptr, num_expert_per_rank, rank_in_row, has_input_off, extra_barrier, num_warps)
}

def all_to_all_v_2d_kernel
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
        tl.store(source_offset + task_id, local_off)  # write back
    profiler = profiler.record(is_start=False, task_type=3)
}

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

/-- A concrete BF16 interface for the V1 tail's already-computed registers;
this is not the whole V1 signature or a restriction of its payload type. -/
def pullTailBF16Signature : CallSignature where
  pointers := [("recv_data", .bf16), ("send_data", .bf16), ("source_offset", .i32)]
  scalars := [("write_offset", .i64), ("read_offset", .i64), ("chunk_size_bytes", .i64),
    ("peer", .integer), ("task_id", .integer), ("local_off", .i32)]
  constexpr := []

/-- The original tail, D2:291–292. The parameters name source registers after
its address/length computations; no assertion about their availability is made. -/
def originalPullTailBF16 (recv_data send_data source_offset : RegionName)
    (write_offset read_offset chunk_size_bytes peer task_id local_off : Int) : Body :=
  with_triton_call pullTailBF16Signature call_args [write_offset := write_offset, read_offset := read_offset,
    chunk_size_bytes := chunk_size_bytes, peer := peer, task_id := task_id, local_off := local_off] in triton {
    libshmem_device.getmem_nbi_block(recv_data + write_offset, send_data + read_offset, chunk_size_bytes, peer)
    tl.store(source_offset + task_id, local_off)  # write back
  }

/-- The same tail with the historical bm pre-get CTA barrier. This is only an isolated historical tail; the complete bm root remains refused. -/
def repairedPullTailBF16 (recv_data send_data source_offset : RegionName)
    (write_offset read_offset chunk_size_bytes peer task_id local_off : Int) : Body :=
  with_triton_call pullTailBF16Signature call_args [write_offset := write_offset, read_offset := read_offset,
    chunk_size_bytes := chunk_size_bytes, peer := peer, task_id := task_id, local_off := local_off] in triton {
    __syncthreads()
    libshmem_device.getmem_nbi_block(recv_data + write_offset, send_data + read_offset, chunk_size_bytes, peer)
    tl.store(source_offset + task_id, local_off)  # write back
  }

/-- Structural audit of just the two compiled tails. Ignore register computations,
not stores or distributed calls. This says nothing about their execution/order. -/
private def tailEvents (body : Body) : List String :=
  body.nodes.flatMap fun node => match node with
  | .site site => [match site.call with
    | .extra .barrier => "cta-barrier"
    | .shmem (.copy (.get Bool.true) ..) => "get-nbi"
    | _ => "unexpected"]
  | .code stmts => stmts.filterMap fun stmt => match stmt with
    | .store .. => some "store"
    | .assign .. => none
    | _ => some "unexpected"
  | _ => ["unexpected"]

theorem original_tail_events (recv send source : RegionName) (w r n p t l : Int) :
    tailEvents (originalPullTailBF16 recv send source w r n p t l) = ["get-nbi", "store"] := rfl

theorem repaired_tail_events (recv send source : RegionName) (w r n p t l : Int) :
    tailEvents (repairedPullTailBF16 recv send source w r n p t l) =
      ["cta-barrier", "get-nbi", "store"] := rfl

#axiomsClean original_tail_events
#axiomsClean repaired_tail_events

end VeriTile.Bench.AllToAllVdev2DOffset
