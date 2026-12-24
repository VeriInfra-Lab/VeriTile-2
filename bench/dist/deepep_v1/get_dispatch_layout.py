"""Project-written (项目自写) Triton-distributed kernel for K22 `get_dispatch_layout`.

This kernel was written for this project. It is not an upstream Triton-distributed kernel:
the pinned Triton-distributed tree (`7908e4ea`) has no counterpart for DeepEP's dispatch
layout (#2674). Owner list 79 item 3c asks for a project-written source and a GPU batch;
the proof waits for the #2597 approach.

It implements the algorithm of the TileScale reference
`bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py` (`DL:78`, DeepEP v1 intranode):
- `num_tokens_per_expert[e]` expert_counts the pairs `(t, j)` with `topk_idx[t, j] == e`;
- `is_token_in_rank[t, r]` holds when some `topk_idx[t, j]` is an expert of rank `r`
  (experts `r * E / R .. (r + 1) * E / R - 1`; `-1` selects nothing);
- `num_tokens_per_rank[r]` expert_counts the tokens with `is_token_in_rank[t, r]`.

As upstream, the first `cdiv(E, EXPERTS_PER_PROGRAM)` programs count experts and the next
`cdiv(R, RANKS_PER_PROGRAM)` programs count ranks. The operation is not distributed.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def get_dispatch_layout_kernel(
    topk_idx_ptr,
    num_tokens_per_rank_ptr,
    num_tokens_per_expert_ptr,
    is_token_in_rank_ptr,
    num_tokens,
    NUM_TOPK: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_RANKS: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    EXPERTS_PER_PROGRAM: tl.constexpr,
    RANKS_PER_PROGRAM: tl.constexpr,
):
    pid = tl.program_id(0)
    EXPERT_PROGRAMS: tl.constexpr = (NUM_EXPERTS + EXPERTS_PER_PROGRAM - 1) // EXPERTS_PER_PROGRAM
    EXPERTS_PER_RANK: tl.constexpr = NUM_EXPERTS // NUM_RANKS
    offs_k = tl.arange(0, TOPK_PAD)
    if pid < EXPERT_PROGRAMS:
        experts = pid * EXPERTS_PER_PROGRAM + tl.arange(0, EXPERTS_PER_PROGRAM)
        expert_counts = tl.zeros([EXPERTS_PER_PROGRAM], dtype=tl.int32)
        for t0 in range(0, num_tokens, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mask = (offs_t[:, None] < num_tokens) & (offs_k[None, :] < NUM_TOPK)
            idx = tl.load(topk_idx_ptr + offs_t[:, None] * NUM_TOPK + offs_k[None, :], mask=mask, other=-1)
            expert_hits = (idx[:, :, None] == experts.to(tl.int64)[None, None, :]).to(tl.int32)
            expert_counts += tl.sum(tl.sum(expert_hits, axis=1), axis=0)
        tl.store(num_tokens_per_expert_ptr + experts, expert_counts, mask=experts < NUM_EXPERTS)
    else:
        ranks = (pid - EXPERT_PROGRAMS) * RANKS_PER_PROGRAM + tl.arange(0, RANKS_PER_PROGRAM)
        rank_counts = tl.zeros([RANKS_PER_PROGRAM], dtype=tl.int32)
        for t0 in range(0, num_tokens, BLOCK_T):
            rank_offs_t = t0 + tl.arange(0, BLOCK_T)
            rank_mask = (rank_offs_t[:, None] < num_tokens) & (offs_k[None, :] < NUM_TOPK)
            rank_idx = tl.load(topk_idx_ptr + rank_offs_t[:, None] * NUM_TOPK + offs_k[None, :], mask=rank_mask, other=-1)
            # Triton division truncates toward zero, so -1 is excluded before dividing.
            valid = (rank_idx >= 0) & (rank_idx < NUM_RANKS * EXPERTS_PER_RANK)
            owner = tl.where(valid, rank_idx // EXPERTS_PER_RANK, -1)
            rank_hits = tl.sum((owner[:, :, None] == ranks.to(tl.int64)[None, None, :]).to(tl.int32), axis=1)
            in_rank = rank_hits > 0
            out_mask = (rank_offs_t[:, None] < num_tokens) & (ranks[None, :] < NUM_RANKS)
            tl.store(is_token_in_rank_ptr + rank_offs_t[:, None] * NUM_RANKS + ranks[None, :], in_rank, mask=out_mask)
            rank_counts += tl.sum(tl.where(out_mask, in_rank.to(tl.int32), 0), axis=0)
        tl.store(num_tokens_per_rank_ptr + ranks, rank_counts, mask=ranks < NUM_RANKS)


def get_dispatch_layout(topk_idx: torch.Tensor, num_experts: int, num_ranks: int,
                        experts_per_program: int = 4, ranks_per_program: int = 8, block_t: int = 32):
    """Return `(num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank)` as upstream does."""
    assert topk_idx.dtype == torch.int64 and topk_idx.ndim == 2 and topk_idx.is_contiguous()
    assert num_experts > 0 and num_experts % num_ranks == 0
    num_tokens, num_topk = topk_idx.shape
    num_tokens_per_rank = torch.empty(num_ranks, dtype=torch.int32, device=topk_idx.device)
    num_tokens_per_expert = torch.empty(num_experts, dtype=torch.int32, device=topk_idx.device)
    is_token_in_rank = torch.empty((num_tokens, num_ranks), dtype=torch.bool, device=topk_idx.device)
    grid = (triton.cdiv(num_experts, experts_per_program) + triton.cdiv(num_ranks, ranks_per_program), )
    get_dispatch_layout_kernel[grid](
        topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank, num_tokens,
        NUM_TOPK=num_topk, NUM_EXPERTS=num_experts, NUM_RANKS=num_ranks,
        TOPK_PAD=triton.next_power_of_2(num_topk), BLOCK_T=block_t,
        EXPERTS_PER_PROGRAM=experts_per_program, RANKS_PER_PROGRAM=ranks_per_program,
    )
    return num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank
