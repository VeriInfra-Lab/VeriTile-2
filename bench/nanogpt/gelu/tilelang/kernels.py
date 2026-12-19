"""Elementwise exact-erf GELU and its reverse pass in TileLang for nanoGPT.

Reference implementation of nanoGPT's default `nn.GELU()` (`model.py` L83 at
`karpathy/nanoGPT@3adf61e`, PyTorch `approximate="none"`).

The Lean proofs in `Kernels.lean`, `Correct.lean`, and `Check.lean` cover both
device kernels (`gelu_forward` and `gelu_backward`) for any 1D length `N <= 2**31`
and any CTA execution order under `Program.evalFloatThread` with
`TL_ENABLE_FAST_MATH=False` against the shared specification
`bench/nanogpt/gelu/Spec.lean`. In `gelu_backward`, `Consts` supplies the two
mathematical constants `[log2(e), pi]` because the admitted TileLang floating
expression layer models `T.exp2` and `**` rather than `T.exp`/`T.sqrt`/`math.pi`.
No claim is made about IEEE-754 rounding of host constants or GPU execution.
"""
import math

import tilelang
import tilelang.language as T
import torch


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def gelu_forward(X, N):
    X: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        cdf = (1.0 + T.erf(x / (2.0 ** 0.5))) / 2.0
        Out[i] = x * cdf
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def gelu_backward(X, DY, Consts, N):
    X: T.Tensor([N], T.float32)
    DY: T.Tensor([N], T.float32)
    Consts: T.Tensor([2], T.float32)
    DX = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        dy = DY[i]
        cdf = (1.0 + T.erf(x / (2.0 ** 0.5))) / 2.0
        density = T.exp2((-(x * x) / 2.0) * Consts[0]) / ((2.0 * Consts[1]) ** 0.5)
        DX[i] = dy * (cdf + x * density)
    return DX


def run_gelu_forward(x: torch.Tensor) -> torch.Tensor:
    """Host wrapper applying `gelu_forward` to a contiguous 1D FP32 tensor."""
    if x.ndim != 1 or x.dtype != torch.float32 or x.numel() == 0:
        raise ValueError("expected a nonempty 1D FP32 tensor")
    if x.numel() > (1 << 31):
        raise ValueError("N exceeds int32 grid limit")
    return gelu_forward(x, x.numel())


def run_gelu_backward(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Host wrapper applying `gelu_backward` with `[log2(e), pi]` constants."""
    if x.ndim != 1 or dy.shape != x.shape or x.dtype != torch.float32 or dy.dtype != torch.float32:
        raise ValueError("expected matching nonempty 1D FP32 tensors")
    if x.numel() == 0 or x.numel() > (1 << 31):
        raise ValueError("N must lie in 1..2**31")
    consts = x.new_tensor([math.log2(math.e), math.pi], dtype=torch.float32)
    return gelu_backward(x, dy, consts, x.numel())
