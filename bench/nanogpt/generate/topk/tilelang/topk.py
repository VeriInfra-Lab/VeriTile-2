"""One FP32 cell per launch. The caller computes the threshold on the scaled row.

This is a reference implementation of nanoGPT model.py L317–322 (3adf61e).
The Lean theorem covers the device operation with a supplied threshold.
It makes no claim about torch.topk, FP32 ties after rounding, or GPU execution.
"""
import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def filter_cell(X: T.Tensor([1], T.float32), Temp: T.Tensor([1], T.float32),
                Cut: T.Tensor([1], T.float32)):
    Z = T.empty([1], T.float32)
    with T.Kernel(1, threads=1) as b:
        scaled = X[0] / Temp[0]
        Z[0] = T.if_then_else(scaled < Cut[0], -T.infinity(T.float32), scaled)
    return Z


def temperature_top_k(logits, temperature=1.0, top_k=None):
    if logits.ndim != 2 or logits.dtype != torch.float32 or min(logits.shape) == 0:
        raise ValueError("expected nonempty FP32 rows")
    if not temperature > 0 or (top_k is not None and top_k < 1):
        raise ValueError("temperature and k must be positive")
    width = logits.shape[1]
    k = width if top_k is None else min(top_k, width)
    temp = logits.new_tensor([temperature])
    cuts = torch.topk(logits / temp, k, dim=1).values[:, -1:]
    return torch.stack([
        torch.cat([filter_cell(x.reshape(1), temp, cut) for x in row])
        for row, cut in zip(logits, cuts)
    ])
