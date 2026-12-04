"""Original floating-point Triton kernels for nanoGPT's row-major Linear layer.

Each program writes one scalar and reduces the true feature or token axis.
The masked tile also covers dimensions that are not powers of two.
"""
from math import prod

import torch
import triton
import triton.language as tl


@triton.jit
def _dot(lhs, rhs, bias, out, size: tl.constexpr, block: tl.constexpr,
         aRow: tl.constexpr, aK: tl.constexpr, bCol: tl.constexpr,
         bK: tl.constexpr, width: tl.constexpr, addBias: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    k = tl.arange(0, block).to(tl.int64)
    x = tl.load(lhs + r * aRow + k * aK, mask=k < size, other=0.0).to(tl.float32)
    w = tl.load(rhs + c * bCol + k * bK, mask=k < size, other=0.0).to(tl.float32)
    v = tl.sum(x * w, axis=0)
    if addBias:
        b = tl.load(bias + c).to(tl.float32)
        tl.store(out + r * width + c, v + b)
    else:
        tl.store(out + r * width + c, v)


@triton.jit
def _db(lhs, out, rows: tl.constexpr, block: tl.constexpr, outputs: tl.constexpr):
    c = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, block).to(tl.int64)
    dy = tl.load(lhs + c + k * outputs, mask=k < rows, other=0.0).to(tl.float32)
    total = tl.sum(dy, axis=0)
    tl.store(out + c, total)


def _check(*tensors):
    for tensor in tensors:
        if (tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16)
                or tensor.dtype != tensors[0].dtype or tensor.device != tensors[0].device):
            raise ValueError("Linear requires tensors of the same supported floating dtype and device")
        if not tensor.is_contiguous():
            raise ValueError("Linear requires contiguous row-major tensors")
        if tensor.ndim == 0:
            raise ValueError("Linear requires a feature axis")


def _block(size):
    block = triton.next_power_of_2(max(size, 1))
    if block > 2**20:
        raise ValueError("Reduction exceeds Triton's maximum arange tile")
    return block


def _launch(lhs, rhs, bias, shape, size, a_row, a_k, b_col, b_k):
    out = lhs.new_empty(shape)
    rows, width = prod(shape[:-1]), shape[-1]
    if rows and width:
        _dot[(rows, width)](lhs, rhs, bias if bias is not None else lhs, out,
                           size, _block(size), a_row, a_k, b_col, b_k, width,
                           bias is not None, enable_fp_fusion=False)
    return out


def forward(x, w, bias=None):
    """x[..., inputs] @ w[outputs, inputs].T, optionally plus bias[outputs]."""
    _check(x, w, *(() if bias is None else (bias,)))
    if w.ndim != 2 or x.shape[-1] != w.shape[1]:
        raise ValueError("forward expects matching input dimensions")
    outputs, inputs = w.shape
    if bias is not None and tuple(bias.shape) != (outputs,):
        raise ValueError("bias must have one value per output")
    return _launch(x, w, bias, (*x.shape[:-1], outputs), inputs,
                   inputs, 1, inputs, 1)


def grad_x(dy, w):
    """dX = dY @ W."""
    _check(dy, w)
    if w.ndim != 2 or dy.shape[-1] != w.shape[0]:
        raise ValueError("grad_x expects matching output dimensions")
    outputs, inputs = w.shape
    return _launch(dy, w, None, (*dy.shape[:-1], inputs), outputs,
                   outputs, 1, 1, inputs)


def grad_w(dy, x):
    """dW = dY.T @ X, flattening all leading token coordinates."""
    _check(dy, x)
    if dy.shape[:-1] != x.shape[:-1]:
        raise ValueError("grad_w expects the same leading token dimensions")
    rows = prod(x.shape[:-1])
    outputs, inputs = dy.shape[-1], x.shape[-1]
    return _launch(dy, x, None, (outputs, inputs), rows, 1, outputs, 1, inputs)


def grad_b(dy):
    """db = sum of dY over all leading token dimensions."""
    _check(dy)
    rows, outputs = prod(dy.shape[:-1]), dy.shape[-1]
    out = dy.new_empty((outputs,))
    if outputs:
        _db[(outputs,)](dy, out, rows, _block(rows), outputs)
    return out
