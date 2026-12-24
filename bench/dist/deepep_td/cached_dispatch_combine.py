"""Project-written (项目自写) Triton-distributed kernels for DeepEP rows K26, K27 and K28.

Written for this project (owner list 79 item 3c). They are not upstream Triton-distributed
kernels: the pinned Triton-distributed tree `7908e4e` has no counterpart for these rows (#2674).
The algorithm follows the TileScale DeepEP version 1 port at `9ba8a605`
(`examples/distributed/deepseek_deepep/intranode/dispatch.py` and `combine.py`) with the
repairs of `experiments/interp_gpu/deepep_v1/RepairedPipeline.md`; no code is copied.

- K26 `cached_dispatch_kernel` (TileScale `cached_dispatch_main`): every rank sends each token
  to the ranks of `is_token_in_rank` through one ring queue per (channel, sender, receiver),
  records the queue slot in `send_head`, and the receiver copies the rows into `recv_x`.
- K27 `cached_notify_combine_kernel` (TileScale `cached_notify_combine_main`): program 0 clears
  the queue head and tail words between two NVSHMEM barriers; programs 1..C rewrite each
  negative `send_head` entry to `-h - 1`, where `h` is the next non-negative entry of the
  same column later in the channel (`2**25` when there is none).
- K28 `combine_kernel` (TileScale `combine_main`): every rank sends its received rows back
  through the same ring queues; the receiver of each channel sums, for every token, the rows
  of the ranks that hold it, and publishes the queue heads.

Differences from the TileScale port in how work is mapped to threads:
- Each warp group of one CTA becomes its own program. K26 has one sender and one receiver
  program per (channel, peer); K28 has one sender program per (channel, peer) and one
  receiver program per channel. Thread 0 of a program does the waits and the flag stores
  that an elected lane does in the port, behind `__syncthreads()`.
- The K26 receiver waits and publishes its head once per token, not once per observed tail.
  The K28 receiver handles the tokens of its channel one at a time instead of across 23 warps,
  so it publishes the head directly instead of through the minimum over warps.
- The K27 rewrite scans the tokens of a channel in sequence with one lane per rank; the port
  uses 32 lanes with warp shuffles.
- The K28 receiver compares a new head against the current head word, not a `last_head`
  register, and waits on the global tail word, not on the CTA-shared mirror of it.
- `nc=True` loads are ordinary loads.

Differences in synchronization:
- K27 brackets the clear with NVSHMEM `barrier_all_block()` in place of TileScale
  `T.sync_blocks` / `T.barrier_blocks(barrier_signal)`. It relies on the ordering of the NVSHMEM
  barrier in place of the repaired variant's explicit `sys` acquire after the barrier
  (`notify-combine-barrier-acquire.patch`).
- Queue heads are published with `release` at system scope, as in the repaired variant. The offset
  reads and the sender head waits use `acquire` at system scope, where the repaired variant uses
  `volatile` loads at system scope and `wait_ge` / `wait_ne`; `acquire` is the stronger ordering.

No proof covers this file; the proof waits for the #2597 approach. GPU batch:
`experiments/interp_gpu/batches/deepep-td-k26-k28-001`.
"""
import triton
import triton.language as tl
import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.language_extra import __syncthreads, ld, st, tid

LAST_HEAD_INIT = tl.constexpr(2**25)  # the port's heuristic "no later token" head


@triton_dist.jit
def cached_dispatch_kernel(
    rank,
    num_tokens,
    # outputs
    recv_x,  # [num_recv_tokens, HIDDEN]
    recv_src_idx,  # [num_recv_tokens] int32
    recv_channel_offset,  # [NUM_RANKS, NUM_CHANNELS] int32
    send_head,  # [num_tokens, NUM_RANKS] int32
    # inputs
    x,  # [num_tokens, HIDDEN]
    is_token_in_rank,  # [num_tokens, NUM_RANKS] bool
    rank_prefix_matrix,  # [NUM_RANKS, NUM_RANKS] int32
    channel_prefix_matrix,  # [NUM_RANKS, NUM_CHANNELS] int32
    # symmetric buffers, zero on entry
    channel_start_offset,  # [NUM_CHANNELS, NUM_RANKS] int32
    channel_end_offset,  # [NUM_CHANNELS, NUM_RANKS] int32
    channel_head_idx,  # [NUM_CHANNELS, NUM_RANKS] int32
    channel_tail_idx,  # [NUM_CHANNELS, NUM_RANKS] int32
    channel_x_buffers,  # [NUM_CHANNELS, NUM_RANKS, CAP, HIDDEN]
    channel_src_idx_buffers,  # [NUM_CHANNELS, NUM_RANKS, CAP] int32
    NUM_RANKS: tl.constexpr,
    NUM_CHANNELS: tl.constexpr,
    NUM_MAX_SEND_TOKENS: tl.constexpr,
    CAP: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Program (channel * NUM_RANKS + peer) * 2 + role; role 0 sends to peer, role 1 receives from it.
    pid = tl.program_id(0)
    pair = pid // 2
    channel = pair // NUM_RANKS
    peer = pair % NUM_RANKS
    thread_idx = tid(0)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < HIDDEN

    if pid % 2 == 0:  # sender
        # Offsets travel as -value - 1 so that a zero offset differs from the cleared word.
        prev = tl.load(channel_prefix_matrix + peer * NUM_CHANNELS + tl.maximum(channel - 1, 0))
        start_value = tl.where(channel > 0, prev, 0)
        end_value = tl.load(channel_prefix_matrix + peer * NUM_CHANNELS + channel)
        word = channel * NUM_RANKS + rank
        if thread_idx == 0:
            st(dl.symm_at(channel_start_offset, peer) + word, -start_value - 1, scope="sys", semantic="relaxed")
            st(dl.symm_at(channel_end_offset, peer) + word, -end_value - 1, scope="sys", semantic="relaxed")

        tokens_per_channel = (num_tokens + NUM_CHANNELS - 1) // NUM_CHANNELS
        token_idx = tl.minimum(tokens_per_channel * channel, num_tokens)
        token_end = tl.minimum(token_idx + tokens_per_channel, num_tokens)

        remote_head = dl.symm_at(channel_head_idx, peer) + word
        remote_tail = dl.symm_at(channel_tail_idx, peer) + word
        remote_x = dl.symm_at(channel_x_buffers, peer) + word * CAP * HIDDEN
        remote_src = dl.symm_at(channel_src_idx_buffers, peer) + word * CAP
        tail = token_idx * 0
        while token_idx < token_end:
            # Wait until the receiver has freed room for a whole chunk.
            if thread_idx == 0:
                while ld(remote_head, scope="sys", semantic="acquire") < NUM_MAX_SEND_TOKENS + tail - CAP:
                    pass
            __syncthreads()
            chunk = tail * 0
            while (chunk < NUM_MAX_SEND_TOKENS) & (token_idx < token_end):
                selected = tl.load(is_token_in_rank + token_idx * NUM_RANKS + peer).to(tl.int32) != 0
                tl.store(send_head + token_idx * NUM_RANKS + peer, tl.where(selected, tail, -1))
                if selected:
                    slot = tail % CAP
                    row = tl.load(x + token_idx * HIDDEN + offs_h, mask=mask_h)
                    tl.store(remote_x + slot * HIDDEN + offs_h, row, mask=mask_h)
                    tl.store(remote_src + slot, token_idx)
                    tail += 1
                    chunk += 1
                token_idx += 1
            # Publish the new tail after every thread's copies.
            __syncthreads()
            if thread_idx == 0:
                st(remote_tail, tail, scope="sys", semantic="release")
    else:  # receiver of the queue from `peer`
        prev = tl.load(rank_prefix_matrix + tl.maximum(peer - 1, 0) * NUM_RANKS + rank)
        rank_offset = tl.where(peer > 0, prev, 0)
        word = channel * NUM_RANKS + peer
        if thread_idx == 0:
            while ld(channel_start_offset + word, scope="sys", semantic="acquire") == 0:
                pass
            while ld(channel_end_offset + word, scope="sys", semantic="acquire") == 0:
                pass
        __syncthreads()
        start = -ld(channel_start_offset + word, scope="sys", semantic="acquire") - 1
        end = -ld(channel_end_offset + word, scope="sys", semantic="acquire") - 1
        tl.store(recv_channel_offset + peer * NUM_CHANNELS + channel, start)
        total_offset = start + rank_offset
        buf_x = channel_x_buffers + word * CAP * HIDDEN
        buf_src = channel_src_idx_buffers + word * CAP
        for i in range(0, end - start):
            if thread_idx == 0:
                while ld(channel_tail_idx + word, scope="sys", semantic="acquire") <= i:
                    pass
            __syncthreads()
            slot = i % CAP
            row = tl.load(buf_x + slot * HIDDEN + offs_h, mask=mask_h)
            tl.store(recv_x + (total_offset + i) * HIDDEN + offs_h, row, mask=mask_h)
            tl.store(recv_src_idx + total_offset + i, tl.load(buf_src + slot))
            # Free the slot after every thread's reads.
            __syncthreads()
            if thread_idx == 0:
                st(channel_head_idx + word, i + 1, scope="sys", semantic="release")


@triton_dist.jit
def cached_notify_combine_kernel(
    num_recv_tokens,
    send_head,  # [num_recv_tokens, NUM_RANKS] int32, rewritten in place
    channel_head_idx,  # symmetric [NUM_CHANNELS, NUM_RANKS] int32
    channel_tail_idx,  # symmetric [NUM_CHANNELS, NUM_RANKS] int32
    NUM_RANKS: tl.constexpr,
    NUM_CHANNELS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_CR: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:  # clear the queue words of this rank between two barriers of all ranks
        libshmem_device.barrier_all_block()
        offs = tl.arange(0, BLOCK_CR)
        zeros = tl.zeros([BLOCK_CR], tl.int32)
        mask = offs < NUM_CHANNELS * NUM_RANKS
        tl.store(channel_head_idx + offs, zeros, mask=mask)
        tl.store(channel_tail_idx + offs, zeros, mask=mask)
        __syncthreads()
        libshmem_device.barrier_all_block()
    else:  # rewrite send_head of channel pid - 1, one lane per rank, scanning backwards
        channel = pid - 1
        tokens_per_channel = (num_recv_tokens + NUM_CHANNELS - 1) // NUM_CHANNELS
        token_start = tl.minimum(tokens_per_channel * channel, num_recv_tokens)
        token_end = tl.minimum(token_start + tokens_per_channel, num_recv_tokens)
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < NUM_RANKS
        last_head = tl.full([BLOCK_R], LAST_HEAD_INIT, tl.int32)
        for k in range(0, token_end - token_start):
            row = send_head + (token_end - 1 - k) * NUM_RANKS + offs_r
            head = tl.load(row, mask=mask_r, other=0)
            tl.store(row, -last_head - 1, mask=mask_r & (head < 0))
            last_head = tl.where(head >= 0, head, last_head)


@triton_dist.jit
def combine_kernel(
    rank,
    num_recv_tokens,
    # inputs
    x,  # [num_tokens, HIDDEN], the rows this rank received in K26
    topk_weights,  # [num_tokens, NUM_TOPK] float32
    src_idx,  # [num_tokens] int32
    # outputs
    recv_x,  # [num_recv_tokens, HIDDEN]
    recv_topk_weights,  # [num_recv_tokens, NUM_TOPK] float32
    # metadata
    rank_prefix_matrix,  # [NUM_RANKS, NUM_RANKS] int32
    channel_prefix_matrix,  # [NUM_RANKS, NUM_CHANNELS] int32, K26's recv_channel_offset
    send_head,  # [num_recv_tokens, NUM_RANKS] int32, after K27
    # symmetric buffers, head and tail zero on entry
    channel_head_idx,
    channel_tail_idx,
    channel_x_buffers,  # [NUM_CHANNELS, NUM_RANKS, CAP, HIDDEN]
    channel_src_idx_buffers,  # [NUM_CHANNELS, NUM_RANKS, CAP] int32
    channel_topk_weights_buffers,  # [NUM_CHANNELS, NUM_RANKS, CAP, NUM_TOPK] float32
    NUM_RANKS: tl.constexpr,
    NUM_CHANNELS: tl.constexpr,
    NUM_MAX_SEND_TOKENS: tl.constexpr,
    CAP: tl.constexpr,
    HIDDEN: tl.constexpr,
    NUM_TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Programs 0 .. C*R-1 send (channel * NUM_RANKS + peer); programs C*R .. C*R+C-1 receive a channel.
    pid = tl.program_id(0)
    thread_idx = tid(0)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < HIDDEN
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < NUM_TOPK

    if pid < NUM_CHANNELS * NUM_RANKS:  # sender to `peer`
        channel = pid // NUM_RANKS
        peer = pid % NUM_RANKS
        prev = tl.load(rank_prefix_matrix + tl.maximum(peer - 1, 0) * NUM_RANKS + rank)
        rank_offset = tl.where(peer > 0, prev, 0)
        num_rank_tokens = tl.load(rank_prefix_matrix + peer * NUM_RANKS + rank) - rank_offset
        channel_offset = tl.load(channel_prefix_matrix + peer * NUM_CHANNELS + channel)
        following = tl.load(channel_prefix_matrix + peer * NUM_CHANNELS + tl.minimum(channel + 1, NUM_CHANNELS - 1))
        num_channel_tokens = tl.where(channel == NUM_CHANNELS - 1, num_rank_tokens, following) - channel_offset
        token_idx = rank_offset + channel_offset
        token_end = token_idx + num_channel_tokens

        word = channel * NUM_RANKS + rank
        remote_head = dl.symm_at(channel_head_idx, peer) + word
        remote_tail = dl.symm_at(channel_tail_idx, peer) + word
        remote_x = dl.symm_at(channel_x_buffers, peer) + word * CAP * HIDDEN
        remote_src = dl.symm_at(channel_src_idx_buffers, peer) + word * CAP
        remote_w = dl.symm_at(channel_topk_weights_buffers, peer) + word * CAP * NUM_TOPK
        tail = token_idx * 0
        while token_idx < token_end:
            num_round_tokens = tl.minimum(token_end - token_idx, NUM_MAX_SEND_TOKENS)
            if thread_idx == 0:
                while ld(remote_head, scope="sys", semantic="acquire") < tail + num_round_tokens - CAP:
                    pass
            __syncthreads()
            for i in range(0, num_round_tokens):
                slot = (tail + i) % CAP
                row = tl.load(x + (token_idx + i) * HIDDEN + offs_h, mask=mask_h)
                tl.store(remote_x + slot * HIDDEN + offs_h, row, mask=mask_h)
                tl.store(remote_src + slot, tl.load(src_idx + token_idx + i))
                weights = tl.load(topk_weights + (token_idx + i) * NUM_TOPK + offs_k, mask=mask_k)
                tl.store(remote_w + slot * NUM_TOPK + offs_k, weights, mask=mask_k)
            token_idx += num_round_tokens
            tail += num_round_tokens
            __syncthreads()
            if thread_idx == 0:
                st(remote_tail, tail, scope="sys", semantic="release")
    else:  # receiver of one channel from every rank
        channel = pid - NUM_CHANNELS * NUM_RANKS
        tokens_per_channel = (num_recv_tokens + NUM_CHANNELS - 1) // NUM_CHANNELS
        token_start = tl.minimum(tokens_per_channel * channel, num_recv_tokens)
        token_end = tl.minimum(token_start + tokens_per_channel, num_recv_tokens)
        words = channel * NUM_RANKS
        for token_idx in range(token_start, token_end):
            # Wait for the slot of every rank that holds this token.
            if thread_idx == 0:
                for r in tl.static_range(NUM_RANKS):
                    expected = tl.load(send_head + token_idx * NUM_RANKS + r)
                    if expected >= 0:
                        while ld(channel_tail_idx + words + r, scope="sys", semantic="acquire") <= expected:
                            pass
            __syncthreads()
            values = tl.zeros([BLOCK_H], tl.float32)
            weight_sum = tl.zeros([BLOCK_K], tl.float32)
            for r in tl.static_range(NUM_RANKS):
                expected = tl.load(send_head + token_idx * NUM_RANKS + r)
                held = expected >= 0
                slot = tl.where(held, expected, 0) % CAP
                base = (words + r) * CAP + slot
                row = tl.load(channel_x_buffers + base * HIDDEN + offs_h, mask=mask_h & held, other=0.0)
                values += row.to(tl.float32)
                weights = tl.load(channel_topk_weights_buffers + base * NUM_TOPK + offs_k, mask=mask_k & held,
                                  other=0.0)
                weight_sum += weights
            tl.store(recv_x + token_idx * HIDDEN + offs_h, values.to(recv_x.dtype.element_ty), mask=mask_h)
            tl.store(recv_topk_weights + token_idx * NUM_TOPK + offs_k, weight_sum, mask=mask_k)
            # Move each head after every thread's reads: past this token's slot, or to the next held slot.
            __syncthreads()
            if thread_idx == 0:
                for r in tl.static_range(NUM_RANKS):
                    expected = tl.load(send_head + token_idx * NUM_RANKS + r)
                    new_head = tl.where(expected >= 0, expected + 1, -expected - 1)
                    if new_head > ld(channel_head_idx + words + r, scope="gpu", semantic="relaxed"):
                        st(channel_head_idx + words + r, new_head, scope="sys", semantic="release")


def _pow2(n):
    return triton.next_power_of_2(max(int(n), 1))


def cached_dispatch(rank, x, is_token_in_rank, rank_prefix_matrix, channel_prefix_matrix, recv_x, recv_src_idx,
                    recv_channel_offset, send_head, buffers, num_max_send_tokens, cap):
    """Launch K26. `buffers` holds the symmetric tensors named as in the kernel."""
    num_tokens, hidden = x.shape
    num_ranks, num_channels = channel_prefix_matrix.shape
    assert cap >= num_max_send_tokens
    cached_dispatch_kernel[(2 * num_channels * num_ranks,)](
        rank, num_tokens, recv_x, recv_src_idx, recv_channel_offset, send_head, x, is_token_in_rank,
        rank_prefix_matrix, channel_prefix_matrix, buffers["channel_start_offset"], buffers["channel_end_offset"],
        buffers["channel_head_idx"], buffers["channel_tail_idx"], buffers["channel_x_buffers"],
        buffers["channel_src_idx_buffers"], NUM_RANKS=num_ranks, NUM_CHANNELS=num_channels,
        NUM_MAX_SEND_TOKENS=num_max_send_tokens, CAP=cap, HIDDEN=hidden, BLOCK_H=_pow2(hidden), num_warps=4)


def cached_notify_combine(send_head, buffers, num_channels):
    """Launch K27 on `send_head` (rewritten in place)."""
    num_recv_tokens, num_ranks = send_head.shape
    cached_notify_combine_kernel[(num_channels + 1,)](
        num_recv_tokens, send_head, buffers["channel_head_idx"], buffers["channel_tail_idx"], NUM_RANKS=num_ranks,
        NUM_CHANNELS=num_channels, BLOCK_R=_pow2(num_ranks), BLOCK_CR=_pow2(num_channels * num_ranks), num_warps=4)


def combine(rank, x, topk_weights, src_idx, recv_x, recv_topk_weights, rank_prefix_matrix, channel_prefix_matrix,
            send_head, buffers, num_max_send_tokens, cap):
    """Launch K28. `channel_prefix_matrix` is K26's `recv_channel_offset`."""
    hidden = x.shape[1]
    num_topk = topk_weights.shape[1]
    num_recv_tokens = send_head.shape[0]
    num_ranks, num_channels = channel_prefix_matrix.shape
    assert cap >= num_max_send_tokens
    combine_kernel[(num_channels * num_ranks + num_channels,)](
        rank, num_recv_tokens, x, topk_weights, src_idx, recv_x, recv_topk_weights, rank_prefix_matrix,
        channel_prefix_matrix, send_head, buffers["channel_head_idx"], buffers["channel_tail_idx"],
        buffers["channel_x_buffers"], buffers["channel_src_idx_buffers"], buffers["channel_topk_weights_buffers"],
        NUM_RANKS=num_ranks, NUM_CHANNELS=num_channels, NUM_MAX_SEND_TOKENS=num_max_send_tokens, CAP=cap,
        HIDDEN=hidden, NUM_TOPK=num_topk, BLOCK_H=_pow2(hidden), BLOCK_K=_pow2(num_topk), num_warps=4)
