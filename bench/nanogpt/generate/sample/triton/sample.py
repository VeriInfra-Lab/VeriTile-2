"""Inverse-CDF multinomial sampling of nanoGPT's `generate` (#226).

Written for this ticket; no third-party source. nanoGPT `3adf61e` model.py L323-L326:

    probs = F.softmax(logits, dim=-1)
    idx_next = torch.multinomial(probs, num_samples=1)

One program per batch row `pid`. Each program loads one probability row of width
`V` padded to `BLOCK_V`, computes the inclusive cumulative sum `cdf = tl.cumsum(p, axis=0)`,
draws a deterministic Philox uniform scalar `u = tl.rand(seed, pid)`, and counts
how many valid bins have `cdf <= u`. For a valid probability distribution (`p >= 0`,
`sum(p) = 1`) and `u in [0, 1)`, this count is the smallest index whose inclusive
cumulative probability strictly exceeds `u`.

This implementation is specified relative to `u = tl.rand(seed, pid)` and makes
no claim of equality with `torch.multinomial`. The autoregressive generation loop
stays host code in the trust base.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def sample_kernel(Probs, Out, seed, V: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V
    p = tl.load(Probs + pid * V + cols, mask=mask, other=0.0)
    cdf = tl.cumsum(p, axis=0)
    u = tl.rand(seed, pid)
    idx = tl.sum(tl.where(mask & (cdf <= u), 1.0, 0.0), axis=0)
    tl.store(Out + pid, idx)


def multinomial_sample(probs: torch.Tensor, seed: int) -> torch.Tensor:
    """Sample one token index per row from FP32 probabilities of shape (B, V).

    Returns an int64 tensor of shape (B, 1), matching nanoGPT's `idx_next` shape.
    """
    if probs.ndim != 2 or probs.dtype != torch.float32 or min(probs.shape) <= 0:
        raise ValueError("probs must be a nonempty FP32 tensor of shape (B, V)")
    if type(seed) is not int or not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("seed must be a Python int in [-2**63, 2**64)")
    rows, V = probs.shape
    if rows >= (1 << 31):
        raise ValueError("batch size must be below 2**31 for int32 program_id offsets")
    if V >= (1 << 24):
        raise ValueError("V must be below 2**24 for an exact FP32 index count")
    BLOCK_V = triton.next_power_of_2(V)
    probs = probs.contiguous()
    out = torch.empty((rows,), dtype=torch.float32, device=probs.device)
    sample_kernel[(rows,)](probs, out, seed, V=V, BLOCK_V=BLOCK_V)
    return out.to(torch.long).unsqueeze(1)
