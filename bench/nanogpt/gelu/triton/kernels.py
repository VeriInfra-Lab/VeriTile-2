"""Elementwise exact GELU and its reverse pass for nanoGPT's default nn.GELU()."""
import math

import triton
import triton.language as tl

PI = tl.constexpr(math.pi)


@triton.jit
def gelu_forward(X, OUT):
    i = tl.program_id(0)
    x = tl.load(X + i)
    cdf = (1.0 + tl.erf(x / tl.sqrt(2.0))) / 2.0
    tl.store(OUT + i, x * cdf)


@triton.jit
def gelu_backward(X, DY, DX):
    i = tl.program_id(0)
    x = tl.load(X + i)
    dy = tl.load(DY + i)
    cdf = (1.0 + tl.erf(x / tl.sqrt(2.0))) / 2.0
    density = tl.exp(-(x * x) / 2.0) / tl.sqrt(2.0 * PI)
    tl.store(DX + i, dy * (cdf + x * density))
