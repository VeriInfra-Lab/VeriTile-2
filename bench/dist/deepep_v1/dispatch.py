"""Project-written (项目自写) Triton-distributed kernel for K25 `dispatch`.

This kernel was written for this project. It is not an upstream Triton-distributed kernel:
the pinned Triton-distributed tree (`7908e4ea`) has no counterpart for DeepEP's intranode
dispatch with its token-by-rank layout and channel queues (#2674). Owner list 79 item 3c asks
for a project-written source and a GPU batch; the proof waits for the #2597 approach.

It implements the algorithm of the TileScale reference `dispatch_main`
(`bench/tilelang/deepep_v1/intranode/dispatch.py`, `DD:270`, DeepEP v1 intranode). The tokens
of a rank are cut into `NUM_CHANNELS` contiguous ranges. For channel `c` and every pair of
ranks there is one queue of `NUM_RECV_BUFFER_TOKENS` slots in the receiver's symmetric
buffers, indexed `[c, sender]`, with the head owned by the receiver and the tail by the sender.
The grid is `(2 * NUM_CHANNELS, NUM_RANKS)`: program `(2c, d)` sends channel `c` to rank `d`,
program `(2c + 1, s)` receives channel `c` from rank `s`.

Sender `(2c, d)`:
1. Store `-p - 1` and `-q - 1` into `channel_start_offset[c, rank]` and `channel_end_offset[c, rank]`
   on rank `d`, where `p` and `q` are the exclusive and inclusive prefixes of
   `channel_prefix_matrix[d, :]` at `c` (the `-1` shift tells a zero count from a cleared cell).
2. For each chunk of at most `NUM_MAX_SEND_TOKENS` selected tokens, wait until the queue has room
   (`head >= tail + NUM_MAX_SEND_TOKENS - NUM_RECV_BUFFER_TOKENS`), then for every token of the
   range record `send_head[t, d]` (the queue position, or -1 when the token does not go to `d`) and
   copy each selected token's hidden row, its index, its top-k expert indices relative to rank `d`
   (-1 for experts of other ranks) and its top-k weights (0 where the index is -1) into slot
   `tail % NUM_RECV_BUFFER_TOKENS`. Then publish the tail with a system-scope release.

Receiver `(2c + 1, s)`: wait for both offsets, record `recv_channel_offset[s, c]`, and copy the
queue's tokens to rows `rank_prefix_matrix[s - 1, rank] + offset ..` of the outputs, publishing
the head after each token.

Differences from the reference, none of which changes the outputs:
- One program per (channel, role, peer) instead of one per (channel, role) with the threads split
  by peer; one thread spins on each flag and a CTA barrier releases the others.
- The receiver takes one token per wait and publishes its head with a release store after each
  token; the reference copies `tail - head` tokens per wait and stores the head relaxed.
- Queue data loads are volatile; the reference uses non-coherent loads for the source indices.
- No FP8 scales (the reference has none either).
"""
import torch
import triton
import triton.language as tl
import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra.language_extra import __syncthreads, ld, st, tid


@triton_dist.jit(do_not_specialize=["rank", "num_tokens"])
def dispatch_kernel(
    rank,
    num_tokens,
    recv_x_ptr,
    recv_src_idx_ptr,
    recv_topk_idx_ptr,
    recv_topk_weights_ptr,
    recv_channel_offset_ptr,
    send_head_ptr,
    x_ptr,
    topk_idx_ptr,
    topk_weights_ptr,
    is_token_in_rank_ptr,
    rank_prefix_matrix_ptr,
    channel_prefix_matrix_ptr,
    channel_start_offset_ptr,
    channel_end_offset_ptr,
    channel_head_idx_ptr,
    channel_tail_idx_ptr,
    channel_x_buffers_ptr,
    channel_src_idx_buffers_ptr,
    channel_topk_idx_buffers_ptr,
    channel_topk_weights_buffers_ptr,
    NUM_RANKS: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_CHANNELS: tl.constexpr,
    HIDDEN: tl.constexpr,
    NUM_TOPK: tl.constexpr,
    HIDDEN_PAD: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    NUM_MAX_SEND_TOKENS: tl.constexpr,
    NUM_RECV_BUFFER_TOKENS: tl.constexpr,
):
    pid = tl.program_id(0)
    responsible_rank = tl.program_id(1)
    channel = pid // 2
    thread_idx = tid(0)
    NUM_LOCAL_EXPERTS: tl.constexpr = NUM_EXPERTS // NUM_RANKS
    offs_h = tl.arange(0, HIDDEN_PAD)
    mask_h = offs_h < HIDDEN
    offs_k = tl.arange(0, TOPK_PAD)
    mask_k = offs_k < NUM_TOPK
    if pid % 2 == 0:
        # Sender: channel `channel` of this rank to rank `responsible_rank`.
        send_queue = channel * NUM_RANKS + rank
        send_prev = tl.load(channel_prefix_matrix_ptr + responsible_rank * NUM_CHANNELS + tl.maximum(channel - 1, 0))
        send_prev = tl.where(channel > 0, send_prev, 0)
        send_last = tl.load(channel_prefix_matrix_ptr + responsible_rank * NUM_CHANNELS + channel)
        if thread_idx == 0:
            st(dl.symm_at(channel_start_offset_ptr, responsible_rank) + send_queue, -send_prev - 1,
               scope="sys", semantic="relaxed")
            st(dl.symm_at(channel_end_offset_ptr, responsible_rank) + send_queue, -send_last - 1,
               scope="sys", semantic="relaxed")
        tokens_per_channel = tl.cdiv(num_tokens, NUM_CHANNELS)
        token_idx = tl.minimum(tokens_per_channel * channel, num_tokens)
        token_end = tl.minimum(token_idx + tokens_per_channel, num_tokens)
        remote_head = dl.symm_at(channel_head_idx_ptr, responsible_rank) + send_queue
        remote_tail = dl.symm_at(channel_tail_idx_ptr, responsible_rank) + send_queue
        remote_x = dl.symm_at(channel_x_buffers_ptr, responsible_rank) + send_queue * NUM_RECV_BUFFER_TOKENS * HIDDEN
        remote_src = dl.symm_at(channel_src_idx_buffers_ptr, responsible_rank) + send_queue * NUM_RECV_BUFFER_TOKENS
        remote_topk = (dl.symm_at(channel_topk_idx_buffers_ptr, responsible_rank) +
                       send_queue * NUM_RECV_BUFFER_TOKENS * NUM_TOPK)
        remote_weights = (dl.symm_at(channel_topk_weights_buffers_ptr, responsible_rank) +
                          send_queue * NUM_RECV_BUFFER_TOKENS * NUM_TOPK)
        expert_begin = responsible_rank * NUM_LOCAL_EXPERTS
        tail = 0
        while token_idx < token_end:
            if thread_idx == 0:
                while ld(remote_head, scope="sys", semantic="acquire") < NUM_MAX_SEND_TOKENS + tail - NUM_RECV_BUFFER_TOKENS:
                    pass
            __syncthreads()
            chunk = 0
            while (chunk < NUM_MAX_SEND_TOKENS) & (token_idx < token_end):
                selected = tl.load(is_token_in_rank_ptr + token_idx * NUM_RANKS + responsible_rank)
                tl.store(send_head_ptr + token_idx * NUM_RANKS + responsible_rank, tl.where(selected, tail, -1))
                if selected:
                    slot = tail % NUM_RECV_BUFFER_TOKENS
                    row = tl.load(x_ptr + token_idx * HIDDEN + offs_h, mask=mask_h)
                    tl.store(remote_x + slot * HIDDEN + offs_h, row, mask=mask_h)
                    tl.store(remote_src + slot, token_idx)
                    idx = tl.load(topk_idx_ptr + token_idx * NUM_TOPK + offs_k, mask=mask_k, other=-1)
                    local_idx = tl.where((idx >= expert_begin) & (idx < expert_begin + NUM_LOCAL_EXPERTS),
                                         idx - expert_begin, -1)
                    weights = tl.load(topk_weights_ptr + token_idx * NUM_TOPK + offs_k, mask=mask_k, other=0.0)
                    tl.store(remote_topk + slot * NUM_TOPK + offs_k, local_idx, mask=mask_k)
                    tl.store(remote_weights + slot * NUM_TOPK + offs_k, tl.where(local_idx >= 0, weights, 0.0),
                             mask=mask_k)
                    tail += 1
                    chunk += 1
                token_idx += 1
            __syncthreads()
            if thread_idx == 0:
                st(remote_tail, tail, scope="sys", semantic="release")
    else:
        # Receiver: channel `channel` of rank `responsible_rank` into this rank.
        recv_queue = channel * NUM_RANKS + responsible_rank
        rank_offset = tl.load(rank_prefix_matrix_ptr + tl.maximum(responsible_rank - 1, 0) * NUM_RANKS + rank)
        rank_offset = tl.where(responsible_rank > 0, rank_offset, 0)
        if thread_idx == 0:
            while ld(channel_start_offset_ptr + recv_queue, scope="sys", semantic="acquire") == 0:
                pass
            while ld(channel_end_offset_ptr + recv_queue, scope="sys", semantic="acquire") == 0:
                pass
        __syncthreads()
        total_offset = -ld(channel_start_offset_ptr + recv_queue, scope="sys", semantic="acquire") - 1
        num_to_recv = -ld(channel_end_offset_ptr + recv_queue, scope="sys", semantic="acquire") - 1 - total_offset
        tl.store(recv_channel_offset_ptr + responsible_rank * NUM_CHANNELS + channel, total_offset)
        total_offset += rank_offset
        local_x = channel_x_buffers_ptr + recv_queue * NUM_RECV_BUFFER_TOKENS * HIDDEN
        local_src = channel_src_idx_buffers_ptr + recv_queue * NUM_RECV_BUFFER_TOKENS
        local_topk = channel_topk_idx_buffers_ptr + recv_queue * NUM_RECV_BUFFER_TOKENS * NUM_TOPK
        local_weights = channel_topk_weights_buffers_ptr + recv_queue * NUM_RECV_BUFFER_TOKENS * NUM_TOPK
        head = 0
        while num_to_recv > 0:
            if thread_idx == 0:
                while ld(channel_tail_idx_ptr + recv_queue, scope="sys", semantic="acquire") == head:
                    pass
            __syncthreads()
            slot = head % NUM_RECV_BUFFER_TOKENS
            recv_row = tl.load(local_x + slot * HIDDEN + offs_h, mask=mask_h, volatile=True)
            tl.store(recv_x_ptr + total_offset * HIDDEN + offs_h, recv_row, mask=mask_h)
            tl.store(recv_src_idx_ptr + total_offset, tl.load(local_src + slot, volatile=True))
            recv_idx = tl.load(local_topk + slot * NUM_TOPK + offs_k, mask=mask_k, volatile=True)
            tl.store(recv_topk_idx_ptr + total_offset * NUM_TOPK + offs_k, recv_idx, mask=mask_k)
            recv_weights = tl.load(local_weights + slot * NUM_TOPK + offs_k, mask=mask_k, volatile=True)
            tl.store(recv_topk_weights_ptr + total_offset * NUM_TOPK + offs_k, recv_weights, mask=mask_k)
            head += 1
            total_offset += 1
            num_to_recv -= 1
            __syncthreads()
            if thread_idx == 0:
                st(channel_head_idx_ptr + recv_queue, head, scope="sys", semantic="release")


def dispatch(rank, num_ranks, num_experts, num_channels, num_max_send_tokens, num_recv_buffer_tokens,
             num_recv_tokens, x, topk_idx, topk_weights, is_token_in_rank, rank_prefix_matrix,
             channel_prefix_matrix, channel_start_offset, channel_end_offset, channel_head_idx,
             channel_tail_idx, channel_x_buffers, channel_src_idx_buffers, channel_topk_idx_buffers,
             channel_topk_weights_buffers):
    """Return `(recv_x, recv_src_idx, recv_topk_idx, recv_topk_weights, recv_channel_offset, send_head)`.

    The channel buffers are NVSHMEM symmetric tensors: the four int32 `[C, R]` cells, and the queues
    `[C, R, B, H]` (dtype of `x`), `[C, R, B]` int32, `[C, R, B, K]` int64 and `[C, R, B, K]` float32,
    where `B = num_recv_buffer_tokens`. The notification must have cleared the four cells.
    """
    assert num_max_send_tokens <= num_recv_buffer_tokens
    num_tokens, hidden = x.shape
    num_topk = topk_idx.shape[1]
    device = x.device
    recv_x = torch.empty((num_recv_tokens, hidden), dtype=x.dtype, device=device)
    recv_src_idx = torch.empty((num_recv_tokens, ), dtype=torch.int32, device=device)
    recv_topk_idx = torch.empty((num_recv_tokens, num_topk), dtype=torch.int64, device=device)
    recv_topk_weights = torch.empty((num_recv_tokens, num_topk), dtype=torch.float32, device=device)
    recv_channel_offset = torch.empty((num_ranks, num_channels), dtype=torch.int32, device=device)
    send_head = torch.empty((num_tokens, num_ranks), dtype=torch.int32, device=device)
    dispatch_kernel[(2 * num_channels, num_ranks)](
        rank, num_tokens, recv_x, recv_src_idx, recv_topk_idx, recv_topk_weights, recv_channel_offset,
        send_head, x, topk_idx, topk_weights, is_token_in_rank, rank_prefix_matrix, channel_prefix_matrix,
        channel_start_offset, channel_end_offset, channel_head_idx, channel_tail_idx, channel_x_buffers,
        channel_src_idx_buffers, channel_topk_idx_buffers, channel_topk_weights_buffers,
        NUM_RANKS=num_ranks, NUM_EXPERTS=num_experts, NUM_CHANNELS=num_channels, HIDDEN=hidden,
        NUM_TOPK=num_topk, HIDDEN_PAD=triton.next_power_of_2(hidden), TOPK_PAD=triton.next_power_of_2(num_topk),
        NUM_MAX_SEND_TOKENS=num_max_send_tokens, NUM_RECV_BUFFER_TOKENS=num_recv_buffer_tokens, num_warps=4,
    )
    return recv_x, recv_src_idx, recv_topk_idx, recv_topk_weights, recv_channel_offset, send_head
