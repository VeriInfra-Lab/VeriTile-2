"""Triton L2 gradient clipping for contiguous FP32 nanoGPT gradients."""

from contextlib import nullcontext
import math
import os

import torch
import triton
import triton.language as tl


@triton.jit
def reduce_tile_kernel(X, Partial, N: tl.constexpr, BLOCK: tl.constexpr,
                       BASE: tl.constexpr, SQUARE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, mask=offsets < N, other=0.0)
    if SQUARE:
        values = values * values
    total = tl.sum(values, axis=0)
    tl.store(Partial + BASE + pid, total)


@triton.jit
def coefficient_kernel(Total, Norm, Coeff, max_norm):
    sum_squares = tl.load(Total)
    norm = tl.sqrt(sum_squares)
    coefficient = tl.minimum(1.0, max_norm / (norm + 1.0e-6))
    tl.store(Norm, norm)
    tl.store(Coeff, coefficient)


@triton.jit
def scale_kernel(Grad, Coeff, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    active = offsets < N
    values = tl.load(Grad + offsets, mask=active, other=0.0)
    coefficient = tl.load(Coeff)
    tl.store(Grad + offsets, coefficient * values, mask=active)


@torch.no_grad()
def clip_grad_norm_(parameters, max_norm, *, block_size=1024):
    """Return the pre-clip L2 norm and scale each present gradient in-place.

    Gradients must be finite, dense, disjoint FP32 buffers on one CUDA
    device, with a finite sum of squares in FP32. The CPU Triton interpreter
    may be used with CPU tensors for regression tests.
    """
    max_norm = float(max_norm)
    if not math.isfinite(max_norm) or not 0 <= max_norm <= torch.finfo(torch.float32).max:
        raise ValueError("max_norm must be nonnegative and finite in FP32")
    if type(block_size) is not int or not 2 <= block_size <= 1024 or block_size & (block_size - 1):
        raise ValueError("block_size must be a power of two in [2, 1024]")

    if isinstance(parameters, torch.Tensor):
        parameters = (parameters,)
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return torch.tensor(0.0, dtype=torch.float32)
    device = gradients[0].device
    interpreting = os.environ.get("TRITON_INTERPRET") == "1"
    if device.type != "cuda" and not (interpreting and device.type == "cpu"):
        raise ValueError("gradients must be on a CUDA device")

    tiles = []
    spans = []
    max_length = (1 << 31) - block_size
    for gradient in gradients:
        if (gradient.device != device or gradient.dtype != torch.float32
                or gradient.layout != torch.strided or not gradient.is_contiguous()):
            raise ValueError("gradients must be contiguous FP32 tensors on one device")
        length = gradient.numel()
        if length > max_length:
            raise ValueError("gradient exceeds the signed 32-bit launch index range")
        if length:
            tiles.append((gradient, length, triton.cdiv(length, block_size)))
            start = gradient.data_ptr()
            spans.append((start, start + length * gradient.element_size()))

    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("gradient buffers overlap")
    count = sum(blocks for _, _, blocks in tiles)
    if count > max_length:
        raise ValueError("partial buffer exceeds the signed 32-bit launch index range")
    if count == 0:
        return torch.zeros((), dtype=torch.float32, device=device)

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        partial = torch.empty(count, dtype=torch.float32, device=device)
        base = 0
        for gradient, length, blocks in tiles:
            reduce_tile_kernel[(blocks,)](gradient, partial, length, block_size, base, True)
            base += blocks

        while count > 1:
            blocks = triton.cdiv(count, block_size)
            output = torch.empty(blocks, dtype=torch.float32, device=device)
            reduce_tile_kernel[(blocks,)](partial, output, count, block_size, 0, False)
            partial, count = output, blocks

        norm = torch.empty((), dtype=torch.float32, device=device)
        coefficient = torch.empty_like(norm)
        coefficient_kernel[(1,)](partial, norm, coefficient, max_norm)
        for gradient, length, blocks in tiles:
            scale_kernel[(blocks,)](gradient, coefficient, length, block_size)
        return norm
