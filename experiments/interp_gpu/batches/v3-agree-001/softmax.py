"""V3.1, matching bench/equiv/softmax_fusion/Kernels.lean on full FP32 rows."""
from functools import lru_cache
import importlib

import torch
import triton

tl = importlib.import_module('triton.language')
libdevice = importlib.import_module('triton.language.extra.cuda.libdevice')


@triton.jit
def _max(x, m, B: tl.constexpr):
    row = tl.program_id(0)
    v = tl.load(x + row * B + tl.arange(0, B))
    tl.store(m + row, tl.max(v, axis=0))


@triton.jit
def _exp(x, m, e, B: tl.constexpr):
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    v = tl.load(x + offs)
    maximum = tl.load(m + row)
    tl.store(e + offs, libdevice.exp(v - maximum).to(tl.float16))


@triton.jit
def _sum(e, s, B: tl.constexpr):
    row = tl.program_id(0)
    v = tl.load(e + row * B + tl.arange(0, B)).to(tl.float32)
    tl.store(s + row, tl.sum(v, axis=0))


@triton.jit
def _div(e, s, y, B: tl.constexpr):
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    v = tl.load(e + offs).to(tl.float32)
    tl.store(y + offs, v / tl.load(s + row))


@triton.jit
def _fused(x, y, B: tl.constexpr):
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    v = tl.load(x + offs)
    e = libdevice.exp(v - tl.max(v, axis=0)).to(tl.float16)
    wide = e.to(tl.float32)
    tl.store(y + offs, wide / tl.sum(wide, axis=0))


@lru_cache(maxsize=1)
def _scratch(device, rows, width):
    # The timing child reuses this entry. Allocate during the first warm-up.
    # Each pass overwrites its entire destination before the next reads it.
    return (torch.empty((rows,), device=device, dtype=torch.float32),
            torch.empty((rows, width), device=device, dtype=torch.float16),
            torch.empty((rows,), device=device, dtype=torch.float32))


def _args(inputs, outputs, launch):
    x, y = inputs['xReg'], outputs['yReg']
    rows, width = launch['M'], launch['B']
    if (rows not in (129, 256) or width != 256 or launch['grid'] != [rows]
            or launch['exp_roundtrip'] != 'fp16' or launch['num_warps'] != 4):
        raise ValueError('unexpected V3.1 full-row launch')
    for tensor in (x, y):
        if (tuple(tensor.shape) != (rows, width) or tensor.dtype != torch.float32
                or tensor.device != x.device or not tensor.is_contiguous()):
            raise ValueError('V3.1 requires matching contiguous FP32 tensors')
    return x, y, (rows,), dict(B=width, num_warps=launch['num_warps'])


def original(inputs, outputs, launch):
    x, y, grid, opts = _args(inputs, outputs, launch)
    m, e, s = _scratch(x.device, grid[0], opts['B'])
    _max[grid](x, m, **opts)
    _exp[grid](x, m, e, **opts)
    _sum[grid](e, s, **opts)
    _div[grid](e, s, y, **opts)


def candidate(inputs, outputs, launch):
    x, y, grid, opts = _args(inputs, outputs, launch)
    _fused[grid](x, y, **opts)
