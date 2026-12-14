"""One inverse-CDF accumulation step per launch. The caller supplies `u` from
a deterministic seeded RNG and steps across the vocabulary row.

This is a reference implementation of nanoGPT model.py L323-L326 (3adf61e).
The Lean theorems cover the device step (`sample_step`) and its iterated
whole-row composition against the shared inverse-CDF specification relative
to a given uniform draw `u in [0, 1)`. They make no claim of equality with
`torch.multinomial`, FP32 rounding of host `prev_cdf`, or GPU execution.
The autoregressive generation loop stays host code in the trust base.
"""
import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def sample_step(State: T.Tensor([4], T.float32)):
    Out = T.empty([1], T.float32)
    with T.Kernel(1, threads=1) as b:
        cdf = State[0] + State[1]
        Out[0] = T.if_then_else(cdf <= State[2], State[3] + 1.0, State[3])
    return Out


def multinomial_sample(probs: torch.Tensor, seed: int) -> torch.Tensor:
    """Sample one token index per row from FP32 probabilities of shape (B, V).

    Returns an int64 tensor of shape (B, 1), matching nanoGPT's `idx_next` shape.
    Draws `u` deterministically from a seeded `torch.Generator` via `torch.rand`.
    """
    if probs.ndim != 2 or probs.dtype != torch.float32 or min(probs.shape) == 0:
        raise ValueError("expected nonempty FP32 rows")
    if type(seed) is not int:
        raise ValueError("seed must be an int")
    rows, width = probs.shape
    if width >= (1 << 24):
        raise ValueError("V must be below 2**24 for exact FP32 index counts")
    gen = torch.Generator(device=probs.device)
    gen.manual_seed(seed)
    draws = torch.rand((rows,), generator=gen, dtype=torch.float32, device=probs.device)
    out = []
    for row, u in zip(probs, draws):
        acc = torch.zeros([1], dtype=torch.float32, device=probs.device)
        prev_cdf = torch.zeros([1], dtype=torch.float32, device=probs.device)
        u_buf = u.reshape(1)
        for p in row:
            p_buf = p.reshape(1)
            state = torch.cat([prev_cdf, p_buf, u_buf, acc])
            acc = sample_step(state)
            prev_cdf = prev_cdf + p_buf
        out.append(acc.to(torch.long))
    return torch.stack(out)
