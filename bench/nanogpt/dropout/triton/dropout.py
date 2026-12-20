"""Deterministic seeded dropout forward, backward, and shifted-offset negative control (#213).

Project-authored Triton kernels for nanoGPT dropout with `p > 0` (K-N.16),
defined over Triton's deterministic `tl.rand(seed, offsets)` Philox4x32-10
semantics:
  - Forward:  `out = tl.where(tl.rand(seed, offsets) > p, x / (1 - p), 0.0)`
  - Backward: `dx  = tl.where(tl.rand(seed, offsets) > p, dy / (1 - p), 0.0)`
    using the exact same `(seed, offsets)` so forward and backward share the
    exact same keep mask.
  - Negative control (`dropout_backward_shifted_kernel`): calls
    `tl.rand(seed, offsets + 1)`, producing a mismatched mask whenever
    `(rand(seed, offset) > p) != (rand(seed, offset + 1) > p)`.

Explicit non-claims:
  - Does NOT claim equality with PyTorch's `torch.nn.Dropout` random stream.
  - Makes NO probabilistic or distributional claim.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def dropout_forward_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    p,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    random = tl.rand(seed, offsets)
    x_keep = random > p
    output = tl.where(x_keep, x / (1 - p), 0.0)
    tl.store(out_ptr + offsets, output, mask=mask)


@triton.jit
def dropout_backward_kernel(
    dy_ptr,
    dx_ptr,
    n_elements,
    p,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    dy = tl.load(dy_ptr + offsets, mask=mask)
    random = tl.rand(seed, offsets)
    x_keep = random > p
    dx = tl.where(x_keep, dy / (1 - p), 0.0)
    tl.store(dx_ptr + offsets, dx, mask=mask)


@triton.jit
def dropout_backward_shifted_kernel(
    dy_ptr,
    dx_ptr,
    n_elements,
    p,
    seed,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    dy = tl.load(dy_ptr + offsets, mask=mask)
    random = tl.rand(seed, offsets + 1)
    x_keep = random > p
    dx = tl.where(x_keep, dy / (1 - p), 0.0)
    tl.store(dx_ptr + offsets, dx, mask=mask)


def _validate_args(tensor: torch.Tensor, p: float, seed: int, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if tensor.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.numel() >= 1 << 31:
        raise ValueError("numel must be smaller than 2**31")
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise TypeError("p must be a real number")
    if not 0.0 <= float(p) < 1.0:
        raise ValueError("p must satisfy 0 <= p < 1")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an int")
    if not -(1 << 63) <= seed < 1 << 64:
        raise ValueError("seed must be in [-2**63, 2**64)")


def dropout_forward(
    x: torch.Tensor,
    p: float,
    seed: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """Apply deterministic seeded Triton dropout to contiguous FP32 tensor `x`."""
    _validate_args(x, p, seed, "x")
    out = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements > 0:
        grid = (triton.cdiv(n_elements, block_size),)
        dropout_forward_kernel[grid](x, out, n_elements, float(p), seed, BLOCK_SIZE=block_size)
    return out


def dropout_backward(
    dy: torch.Tensor,
    p: float,
    seed: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """Backward pass for `dropout_forward` recomputing the same `(seed, offsets)` mask."""
    _validate_args(dy, p, seed, "dy")
    dx = torch.empty_like(dy)
    n_elements = dy.numel()
    if n_elements > 0:
        grid = (triton.cdiv(n_elements, block_size),)
        dropout_backward_kernel[grid](dy, dx, n_elements, float(p), seed, BLOCK_SIZE=block_size)
    return dx
