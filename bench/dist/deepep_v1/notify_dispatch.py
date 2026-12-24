"""Project-written (项目自写) Triton-distributed kernel for K23 `notify_dispatch`.

This kernel was written for this project. It is not an upstream Triton-distributed kernel:
the pinned Triton-distributed tree (`7908e4ea`) has no counterpart for DeepEP's dispatch
notification (#2674). Owner list 79 item 3c asks for a project-written source and a GPU
batch; the proof waits for the #2597 approach.

It implements the algorithm of the TileScale reference `notify_dispatch_main`
(`bench/tilelang/deepep_v1/intranode/dispatch.py`, `DD:37`, DeepEP v1 intranode) with
`NUM_RANKS + 1` programs:
- Program 0 meets every rank at a barrier, writes its row of the per-rank counts and each
  rank's per-local-expert counts into the symmetric buffers of every rank, and meets them again. It then computes
  `rank_prefix_matrix` (column prefix sums of `per_rank_buffer`), the number of tokens this
  rank receives, the per-local-expert counts aligned up to `expert_alignment`, clears the four
  symmetric channel buffers of the later dispatch and meets every rank a third time.
- Program `1 + d` counts, for each channel (a contiguous token range of size
  `cdiv(num_tokens, NUM_CHANNELS)`), the tokens sent to rank `d`, and stores the inclusive
  prefix over channels in `channel_prefix_matrix[d, :]`.

Differences from the reference, none of which changes the outputs:
- The rank barrier is NVSHMEM `barrier_all_block`, whose return orders every earlier store of
  every rank before the later loads. The reference uses `T.barrier_blocks`, whose exit has no
  acquire (the `DD:70` reliance of the K23 ledger row).
- Each rank writes its whole row of `num_tokens_per_rank` to every rank, as DeepEP's CUDA kernel
  does, so every column of `rank_prefix_matrix` is defined. The reference writes only the peer's
  own column; its dispatch reads only that column.
- The column prefix goes to `rank_prefix_matrix` directly; the reference first rewrites
  `per_rank_buffer` in place and copies it.
- The counters are device tensors; the reference writes host-mapped counters and spins on the host.
"""
import torch
import triton
import triton.language as tl
import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device


@triton_dist.jit(do_not_specialize=["rank", "num_tokens"])
def notify_dispatch_kernel(
    rank,
    num_tokens,
    num_tokens_per_rank_ptr,
    num_tokens_per_expert_ptr,
    is_token_in_rank_ptr,
    moe_recv_counter_ptr,
    moe_recv_expert_counter_ptr,
    per_rank_buffer_ptr,
    per_expert_buffer_ptr,
    rank_prefix_matrix_ptr,
    channel_prefix_matrix_ptr,
    channel_start_offset_ptr,
    channel_end_offset_ptr,
    channel_head_idx_ptr,
    channel_tail_idx_ptr,
    NUM_RANKS: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_CHANNELS: tl.constexpr,
    EXPERT_ALIGNMENT: tl.constexpr,
    RANKS_PAD: tl.constexpr,
    LOCAL_EXPERTS_PAD: tl.constexpr,
    CHANNEL_CELLS_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    NUM_LOCAL_EXPERTS: tl.constexpr = NUM_EXPERTS // NUM_RANKS
    if pid == 0:
        libshmem_device.barrier_all_block()
        # `per_rank_buffer[i, j]` on every rank: tokens from rank `i` to rank `j`.
        # `per_expert_buffer[i, l]` on rank `j`: tokens from rank `i` to local expert `l` of rank `j`.
        offs_r = tl.arange(0, RANKS_PAD)
        mask_r = offs_r < NUM_RANKS
        offs_l = tl.arange(0, LOCAL_EXPERTS_PAD)
        mask_l = offs_l < NUM_LOCAL_EXPERTS
        row = tl.load(num_tokens_per_rank_ptr + offs_r, mask=mask_r)
        for peer in range(NUM_RANKS):
            tl.store(dl.symm_at(per_rank_buffer_ptr, peer) + rank * NUM_RANKS + offs_r, row, mask=mask_r)
            tl.store(dl.symm_at(per_expert_buffer_ptr, peer) + rank * NUM_LOCAL_EXPERTS + offs_l,
                     tl.load(num_tokens_per_expert_ptr + peer * NUM_LOCAL_EXPERTS + offs_l, mask=mask_l),
                     mask=mask_l)
        libshmem_device.barrier_all_block()

        mask_rr = mask_r[:, None] & mask_r[None, :]
        per_rank = tl.load(per_rank_buffer_ptr + offs_r[:, None] * NUM_RANKS + offs_r[None, :], mask=mask_rr, other=0)
        tl.store(rank_prefix_matrix_ptr + offs_r[:, None] * NUM_RANKS + offs_r[None, :],
                 tl.cumsum(per_rank, axis=0), mask=mask_rr)
        received = tl.sum(tl.where(offs_r == rank, tl.sum(per_rank, axis=0), 0))
        tl.store(moe_recv_counter_ptr, received)

        mask_rl = mask_r[:, None] & mask_l[None, :]
        per_expert = tl.load(per_expert_buffer_ptr + offs_r[:, None] * NUM_LOCAL_EXPERTS + offs_l[None, :],
                             mask=mask_rl, other=0)
        expert_total = tl.sum(per_expert, axis=0)
        expert_total = (expert_total + EXPERT_ALIGNMENT - 1) // EXPERT_ALIGNMENT * EXPERT_ALIGNMENT
        tl.store(moe_recv_expert_counter_ptr + offs_l, expert_total, mask=mask_l)

        # Clear the four symmetric channel buffers that the later dispatch uses.
        offs_c = tl.arange(0, CHANNEL_CELLS_PAD)
        mask_c = offs_c < NUM_CHANNELS * NUM_RANKS
        zeros = tl.zeros([CHANNEL_CELLS_PAD], dtype=tl.int32)
        tl.store(channel_start_offset_ptr + offs_c, zeros, mask=mask_c)
        tl.store(channel_end_offset_ptr + offs_c, zeros, mask=mask_c)
        tl.store(channel_head_idx_ptr + offs_c, zeros, mask=mask_c)
        tl.store(channel_tail_idx_ptr + offs_c, zeros, mask=mask_c)
        libshmem_device.barrier_all_block()
    else:
        dst_rank = pid - 1
        tokens_per_channel = tl.cdiv(num_tokens, NUM_CHANNELS)
        running = 0
        for channel in range(NUM_CHANNELS):
            token_start = tl.minimum(tokens_per_channel * channel, num_tokens)
            token_end = tl.minimum(token_start + tokens_per_channel, num_tokens)
            count = 0
            for t0 in range(token_start, token_end, BLOCK_T):
                offs_t = t0 + tl.arange(0, BLOCK_T)
                flags = tl.load(is_token_in_rank_ptr + offs_t * NUM_RANKS + dst_rank, mask=offs_t < token_end, other=0)
                count += tl.sum(flags.to(tl.int32))
            running += count
            tl.store(channel_prefix_matrix_ptr + dst_rank * NUM_CHANNELS + channel, running)


def notify_dispatch(rank, num_ranks, num_experts, num_channels, expert_alignment,
                    num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank,
                    per_rank_buffer, per_expert_buffer,
                    channel_start_offset, channel_end_offset, channel_head_idx, channel_tail_idx,
                    block_t: int = 32):
    """Return `(num_recv_tokens, num_recv_tokens_per_expert, rank_prefix_matrix, channel_prefix_matrix)`.

    `per_rank_buffer` `[R, R]`, `per_expert_buffer` `[R, E / R]` and the four channel buffers
    `[C, R]` are int32 NVSHMEM symmetric tensors.
    """
    num_tokens = is_token_in_rank.shape[0]
    num_local_experts = num_experts // num_ranks
    device = is_token_in_rank.device
    moe_recv_counter = torch.full((1, ), -1, dtype=torch.int32, device=device)
    moe_recv_expert_counter = torch.full((num_local_experts, ), -1, dtype=torch.int32, device=device)
    rank_prefix_matrix = torch.empty((num_ranks, num_ranks), dtype=torch.int32, device=device)
    channel_prefix_matrix = torch.empty((num_ranks, num_channels), dtype=torch.int32, device=device)
    notify_dispatch_kernel[(num_ranks + 1, )](
        rank, num_tokens, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank,
        moe_recv_counter, moe_recv_expert_counter, per_rank_buffer, per_expert_buffer,
        rank_prefix_matrix, channel_prefix_matrix,
        channel_start_offset, channel_end_offset, channel_head_idx, channel_tail_idx,
        NUM_RANKS=num_ranks, NUM_EXPERTS=num_experts, NUM_CHANNELS=num_channels,
        EXPERT_ALIGNMENT=expert_alignment, RANKS_PAD=triton.next_power_of_2(num_ranks),
        LOCAL_EXPERTS_PAD=triton.next_power_of_2(num_local_experts),
        CHANNEL_CELLS_PAD=triton.next_power_of_2(num_channels * num_ranks), BLOCK_T=block_t,
        num_warps=4,
    )
    torch.cuda.current_stream().synchronize()
    return (int(moe_recv_counter.item()), moe_recv_expert_counter.tolist(),
            rank_prefix_matrix, channel_prefix_matrix)
