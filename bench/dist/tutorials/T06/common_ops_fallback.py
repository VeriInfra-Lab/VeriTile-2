# Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/common_ops.py:171-196,227-262
# Licence: MIT
# Changes: unmodified copy; excerpts containing the complete K15/K16 helpers, host context and dispatch
@triton_dist.jit
def _barrier_all_intra_node_non_atomic_once_block(local_rank, rank, local_world_size, symm_flags, target_value):
    with dl.simt_exec_region() as (thread_idx, block_size):
        if thread_idx < local_world_size:  # thread_idx => local_rank
            local_rank_offset = rank - local_rank
            remote_ptr = dl.symm_at(symm_flags + local_rank, thread_idx + local_rank_offset)
            st(remote_ptr, target_value, scope="sys", semantic="release")
            while ld(symm_flags + thread_idx, scope="sys", semantic="acquire") != target_value:
                pass
        __syncthreads()


@triton_dist.jit(do_not_specialize=["local_rank", "rank", "num_ranks", "target_value"])
def barrier_all_intra_node_non_atomic_block(local_rank, rank, num_ranks, symm_flags, target_value):
    """
        symm_flags is expected to:
        1. of int32 dtype
        2. has at least num_ranks * 2 elements
        3. of symmetric pointer

        symm_flags [0, num_ranks * 2) is used to sync all ranks.
    """
    tl.static_assert(symm_flags.dtype.element_ty == tl.int32 or symm_flags.dtype.element_ty == tl.int64)
    _barrier_all_intra_node_non_atomic_once_block(local_rank, rank, num_ranks, symm_flags, target_value)
    # next iter
    _barrier_all_intra_node_non_atomic_once_block(local_rank, rank, num_ranks, symm_flags + num_ranks, target_value)


class BarrierAllContext:
    """
    You may use this to barrier all ranks in global, or just in intra-node team.

    NOTE: nvshmem_barrier_all is slower for intra-node only.
    """

    def __init__(self, is_intra_node):
        self.is_intra_node = is_intra_node
        self.target_value = 1
        if self.is_intra_node:
            self.rank = pynvshmem.my_pe()
            self.local_rank = pynvshmem.team_my_pe(nvshmem.core.Teams.TEAM_NODE)
            self.num_local_ranks = pynvshmem.team_n_pes(nvshmem.core.Teams.TEAM_NODE)
            self.symm_barrier = nvshmem_create_tensor((self.num_local_ranks, ), torch.int32)
            self.symm_barrier.fill_(0)
            nvshmem_barrier_all_on_stream(torch.cuda.current_stream())

    def finalize(self):
        if self.is_intra_node:
            nvshmem_free_tensor_sync(self.symm_barrier)


def barrier_all_on_stream(ctx: BarrierAllContext, stream: Optional[torch.cuda.Stream] = None):
    """
    barrier_all_on_stream does not support CUDAGraph
    """
    if ctx is None or not ctx.is_intra_node:
        return nvshmem_barrier_all_on_stream(stream)

    if supports_p2p_native_atomic():
        barrier_all_intra_node_atomic_cas_block[(1, )](ctx.local_rank, ctx.rank, ctx.num_local_ranks, ctx.symm_barrier)
    else:
        barrier_all_intra_node_non_atomic_block[(1, )](ctx.local_rank, ctx.rank, ctx.num_local_ranks, ctx.symm_barrier,
                                                       ctx.target_value)
        ctx.target_value += 1
