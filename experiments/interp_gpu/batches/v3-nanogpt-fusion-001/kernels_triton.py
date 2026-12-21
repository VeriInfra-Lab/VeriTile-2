"""Triton device kernels for V3.9 (#257) nanoGPT fusion GPU agreement batch.

Matches `bench/equiv/nanogpt_fusion/Kernels.lean` line-for-line for the four
kernels not already defined in upstream `bench/nanogpt/`:
  - `fused_linear_gelu_kernel`: single-pass matmul + optional bias + exact-erf GELU
  - `fused_linear_tanh_gelu_kernel`: negative control 1B (cubic-tanh GELU epilogue)
  - `residual_add_kernel`: Pair 2 pass 2 (`res + z -> out`, dropout = 0.0)
  - `fused_linear_residual_kernel`: single-pass matmul + optional bias + residual add

Pass 1 (`linearToScratch`) and dropped-epilogue negative controls reuse
`bench/nanogpt/linear/triton/linear.py::_dot`, and Pair 1 pass 2 (`geluPass`)
reuses `bench/nanogpt/gelu/triton/kernels.py::gelu_forward`, both verified by
SHA-256 in `harness.py` before any launch.

Uses `importlib.import_module('triton.language')` to avoid shadowed-submodule
attribute imports (`experiments/interp_gpu/batches/test_harness_sweep.py`).
"""
from __future__ import annotations

import importlib

import triton

tl = importlib.import_module("triton.language")


@triton.jit
def fused_linear_gelu_kernel(
    lhs,
    rhs,
    bias,
    out,
    inputs: tl.constexpr,
    outputs: tl.constexpr,
    block: tl.constexpr,
    addBias: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    k = tl.arange(0, block).to(tl.int64)
    x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
    w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
    v = tl.sum(x * w, axis=0)
    if addBias:
        b = tl.load(bias + c).to(tl.float32)
        z = v + b
    else:
        z = v
    cdf = (1.0 + tl.erf(z / tl.sqrt(2.0))) / 2.0
    tl.store(out + r * outputs + c, z * cdf)


@triton.jit
def fused_linear_tanh_gelu_kernel(
    lhs,
    rhs,
    bias,
    out,
    inputs: tl.constexpr,
    outputs: tl.constexpr,
    block: tl.constexpr,
    addBias: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    k = tl.arange(0, block).to(tl.int64)
    x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
    w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
    v = tl.sum(x * w, axis=0)
    if addBias:
        b = tl.load(bias + c).to(tl.float32)
        z = v + b
    else:
        z = v
    z3 = z * z * z
    cConst = 7978845608028654.0 / 10000000000000000.0
    kConst = 44715.0 / 1000000.0
    u = cConst * (z + kConst * z3)
    tanh_u = 2.0 * tl.sigmoid(2.0 * u) - 1.0
    tl.store(out + r * outputs + c, (1.0 / 2.0) * z * (1.0 + tanh_u))


@triton.jit
def residual_add_kernel(res, zReg, out):
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(res + i).to(tl.float32)
    z = tl.load(zReg + i).to(tl.float32)
    tl.store(out + i, r + z)


@triton.jit
def fused_linear_residual_kernel(
    lhs,
    rhs,
    bias,
    res,
    out,
    inputs: tl.constexpr,
    outputs: tl.constexpr,
    block: tl.constexpr,
    addBias: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    k = tl.arange(0, block).to(tl.int64)
    x = tl.load(lhs + r * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
    w = tl.load(rhs + c * inputs + k, mask=k < inputs, other=0.0).to(tl.float32)
    v = tl.sum(x * w, axis=0)
    resVal = tl.load(res + r * outputs + c).to(tl.float32)
    if addBias:
        b = tl.load(bias + c).to(tl.float32)
        tl.store(out + r * outputs + c, resVal + (v + b))
    else:
        tl.store(out + r * outputs + c, resVal + v)
