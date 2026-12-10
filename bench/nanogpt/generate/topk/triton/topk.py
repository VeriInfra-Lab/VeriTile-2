"""Temperature scaling and the top-k threshold filter of nanoGPT's `generate` (#224).

Written for this ticket; no third-party source. nanoGPT `3adf61e` model.py L317-L322:

    logits = logits[:, -1, :] / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float('Inf')

One program per output cell `pid = row * V + col`. Each program scales the whole
row and counts the scaled entries strictly above its own scaled entry. Its entry
lies below the k-th largest scaled value exactly when that count is at least k,
so `above < top_k` keeps the entry and ties with the k-th value survive, as
with nanoGPT's `<`. The output is a separate tensor: an in-place store would race
with other programs reading the row.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def topk_filter_kernel(Logits, Out, temperature, top_k, V: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // V
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V
    x = tl.load(Logits + row * V + cols, mask=mask, other=0.0)
    scaled = x / temperature
    own = tl.load(Logits + pid) / temperature
    above = tl.sum(tl.where(mask & (scaled > own), 1.0, 0.0), axis=0)
    out = tl.where(above < top_k, own, float("-inf"))
    tl.store(Out + pid, out)


def temperature_top_k(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None):
    """Scaled, filtered FP32 logits of shape (B, V), the input of nanoGPT's softmax."""
    if logits.ndim != 2 or logits.dtype != torch.float32 or min(logits.shape) <= 0:
        raise ValueError("logits must be a nonempty FP32 tensor of shape (B, V)")
    if not temperature > 0:
        raise ValueError("temperature must be positive")
    rows, V = logits.shape
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    # top_k=None keeps every entry, as k = V does.
    k = V if top_k is None else min(top_k, V)
    BLOCK_V = triton.next_power_of_2(V)
    logits = logits.contiguous()
    out = torch.empty_like(logits)
    # k goes in as an FP32 scalar, compared with an FP32 count; both are exact below 2**24.
    if V >= 2**24:
        raise ValueError("V must be below 2**24 for an exact FP32 count")
    topk_filter_kernel[(rows * V,)](logits, out, float(temperature), float(k), V=V, BLOCK_V=BLOCK_V)
    return out
