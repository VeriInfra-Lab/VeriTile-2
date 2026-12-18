"""Pure-Python reference kernels for V3.9 (#257) nanoGPT fused vs non-fused pairs.

Implements the exact mathematical specifications and masked-block reductions of:
  - Pair 1: Linear -> exact-erf GELU (two-pass) vs fused Linear+GELU epilogue
  - Pair 2: Linear -> Residual Add (dropout = 0.0, two-pass) vs fused Linear+Residual epilogue
  - Negative controls: dropped GELU, dropped residual add, and cubic-tanh GELU

Runs on CPU with Python's standard library only (no GPU or PyTorch required).
"""

from __future__ import annotations

import math
from typing import Sequence

SQRT_2 = math.sqrt(2.0)
TANH_C_DECIMAL = 7978845608028654.0 / 10000000000000000.0
TANH_C_EXACT = math.sqrt(2.0 / math.pi)
TANH_K = 44715.0 / 1000000.0


def exact_gelu(x: float) -> float:
    """Exact-erf GELU: x * (1 + erf(x / sqrt(2))) / 2 (nanoGPT nn.GELU())."""
    cdf = (1.0 + math.erf(x / SQRT_2)) / 2.0
    return x * cdf


def _sigmoid(u: float) -> float:
    if u >= 0.0:
        return 1.0 / (1.0 + math.exp(-u))
    eu = math.exp(u)
    return eu / (1.0 + eu)


def approx_gelu_sigmoid(x: float) -> float:
    """Cubic-tanh GELU via 2 * sigmoid(2u) - 1, matching VeriTile.Examples.approxGeLUScalar."""
    u = TANH_C_DECIMAL * (x + TANH_K * (x * x * x))
    tanh_u = 2.0 * _sigmoid(2.0 * u) - 1.0
    return 0.5 * x * (1.0 + tanh_u)


def pytorch_tanh_gelu(x: float) -> float:
    """PyTorch nn.GELU(approximate='tanh') with exact sqrt(2 / pi)."""
    return 0.5 * x * (1.0 + math.tanh(TANH_C_EXACT * (x + TANH_K * (x * x * x))))


def _masked_dot(
    x_row: Sequence[float],
    w_row: Sequence[float],
    inputs: int,
    block: int,
) -> float:
    if block < inputs:
        raise ValueError(f"block ({block}) must be >= inputs ({inputs})")
    total = 0.0
    for k in range(block):
        if k < inputs:
            total += x_row[k] * w_row[k]
    return total


def linear_pass(
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    bias: Sequence[float] | None,
    block: int | None = None,
) -> list[list[float]]:
    """Pass 1: nanoGPT Linear forward (X @ W^T + b), writing intermediate matrix Z."""
    rows = len(x)
    outputs = len(w)
    inputs = len(x[0]) if rows > 0 else (len(w[0]) if outputs > 0 else 0)
    blk = inputs if block is None else block
    z: list[list[float]] = []
    for r in range(rows):
        row_out: list[float] = []
        for c in range(outputs):
            v = _masked_dot(x[r], w[c], inputs, blk)
            if bias is not None:
                v = v + bias[c]
            row_out.append(v)
        z.append(row_out)
    return z


def gelu_pass(z: Sequence[Sequence[float]]) -> list[list[float]]:
    """Pair 1 pass 2: element-wise exact-erf GELU on intermediate matrix Z."""
    return [[exact_gelu(val) for val in row] for row in z]


def pair1_two_pass(
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    bias: Sequence[float] | None,
    block: int | None = None,
) -> list[list[float]]:
    """Non-fused Pair 1: Linear -> exact-erf GELU."""
    return gelu_pass(linear_pass(x, w, bias, block=block))


def pair1_fused(
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    bias: Sequence[float] | None,
    block: int | None = None,
) -> list[list[float]]:
    """Fused Pair 1: single-pass matmul + optional bias + exact-erf GELU epilogue."""
    rows = len(x)
    outputs = len(w)
    inputs = len(x[0]) if rows > 0 else (len(w[0]) if outputs > 0 else 0)
    blk = inputs if block is None else block
    out: list[list[float]] = []
    for r in range(rows):
        row_out: list[float] = []
        for c in range(outputs):
            v = _masked_dot(x[r], w[c], inputs, blk)
            z = v + bias[c] if bias is not None else v
            row_out.append(exact_gelu(z))
        out.append(row_out)
    return out


def pair1_fused_tanh_neg(
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    bias: Sequence[float] | None,
    block: int | None = None,
) -> list[list[float]]:
    """Negative control 1B: fused matmul + optional bias + cubic-tanh GELU epilogue."""
    rows = len(x)
    outputs = len(w)
    inputs = len(x[0]) if rows > 0 else (len(w[0]) if outputs > 0 else 0)
    blk = inputs if block is None else block
    out: list[list[float]] = []
    for r in range(rows):
        row_out: list[float] = []
        for c in range(outputs):
            v = _masked_dot(x[r], w[c], inputs, blk)
            z = v + bias[c] if bias is not None else v
            row_out.append(approx_gelu_sigmoid(z))
        out.append(row_out)
    return out


def residual_add_pass(
    res: Sequence[Sequence[float]],
    z: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Pair 2 pass 2: element-wise residual addition (dropout = 0.0)."""
    return [
        [res[r][c] + z[r][c] for c in range(len(z[r]))]
        for r in range(len(z))
    ]


def pair2_two_pass(
    res: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    bias: Sequence[float] | None,
    block: int | None = None,
) -> list[list[float]]:
    """Non-fused Pair 2: Linear -> Residual Add (dropout = 0.0)."""
    return residual_add_pass(res, linear_pass(x, w, bias, block=block))


def pair2_fused(
    res: Sequence[Sequence[float]],
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    bias: Sequence[float] | None,
    block: int | None = None,
) -> list[list[float]]:
    """Fused Pair 2: single-pass matmul + optional bias + residual add epilogue."""
    rows = len(x)
    outputs = len(w)
    inputs = len(x[0]) if rows > 0 else (len(w[0]) if outputs > 0 else 0)
    blk = inputs if block is None else block
    out: list[list[float]] = []
    for r in range(rows):
        row_out: list[float] = []
        for c in range(outputs):
            v = _masked_dot(x[r], w[c], inputs, blk)
            z = v + bias[c] if bias is not None else v
            row_out.append(res[r][c] + z)
        out.append(row_out)
    return out
