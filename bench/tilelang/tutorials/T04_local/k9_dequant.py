"""Authored project kernel: TileLang single-GPU port of T04 K9 (`_dequant_kernel`, #2587 Part 3B).

Mirrors `_dequant_kernel` in `bench/dist/tutorials/T04/04-deepseek-infer-all2all.py`
lines 375-408 (2-D block-scaled dequantization `Out[m, n] = Input[m, n] * Scales[m, n // FP8_GSIZE]`).
There is no upstream TileLang counterpart at pinned
`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.

Scope disclosure:
- Because FP8 (`float8_e4m3fn`) is outside the six admitted TileLang DSL tensor dtypes
  (`T.float32`, `T.float16`, `T.bfloat16`, `T.int32`, `T.int64`, `T.bool`) and outside
  `scripts/interp/gen_inputs.py`, `Input` carries pre-unpacked FP32 values (`group.to(tl.float32)`),
  `Scales` is FP32 (`[M, NUM_GROUPS]` with `NUM_GROUPS = N // FP8_GSIZE`), and `Out` is BF16
  (`T.bfloat16`, matching `(group.to(tl.float32) * scale).to(tl.bfloat16)` at T04:401).
- Exact real-number semantics (`ℝ`) with abstract store rounding (`RoundingModel`) only;
  no claim is made about IEEE-754/BF16 rounding or FP8 bit-decoding here.

Kernels:
- `dequant_kernel`: 2-D kernel computing `Out[m, n] = Input[m, n] * Scales[m, n // FP8_GSIZE]`.
- `dequant_neg_wrong_group` (negative control 1): always reads `Scales[m, 0]` instead of
  `Scales[m, n // FP8_GSIZE]`, disagreeing on groups `n // FP8_GSIZE >= 1`.
- `dequant_neg_no_scale` (negative control 2): drops the scale multiplication (`Out[m, n] = val`),
  disagreeing whenever `Input[m, n] != 0` and `Scales[m, n // FP8_GSIZE] != 1`.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`). Pure-Python reference wrappers
at the bottom run with stdlib Python 3 without `tvm`/`tilelang` installed.
"""
from __future__ import annotations

import importlib
from typing import Sequence

try:
    tilelang = importlib.import_module("tilelang")
    T = importlib.import_module("tilelang.language")
except ImportError:
    class _PassConfigKey:
        TL_ENABLE_FAST_MATH = "tl.enable_fast_math"

    class _TileLangStub:
        PassConfigKey = _PassConfigKey

        @staticmethod
        def jit(*_args, **_kwargs):
            def _wrap(fn):
                return fn
            return _wrap

    tilelang = _TileLangStub()
    T = None


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def dequant_kernel(Input, Scales, M, N, NUM_GROUPS, FP8_GSIZE):
    Input: T.Tensor([M, N], T.float32)
    Scales: T.Tensor([M, NUM_GROUPS], T.float32)
    Out = T.empty([M, N], T.bfloat16)
    with T.Kernel(M, N, threads=1) as (m, n):
        val = Input[m, n]
        scale = Scales[m, n // FP8_GSIZE]
        Out[m, n] = val * scale
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def dequant_neg_wrong_group(Input, Scales, M, N, NUM_GROUPS, FP8_GSIZE):
    Input: T.Tensor([M, N], T.float32)
    Scales: T.Tensor([M, NUM_GROUPS], T.float32)
    Out = T.empty([M, N], T.bfloat16)
    with T.Kernel(M, N, threads=1) as (m, n):
        val = Input[m, n]
        scale = Scales[m, 0]
        Out[m, n] = val * scale
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def dequant_neg_no_scale(Input, Scales, M, N, NUM_GROUPS, FP8_GSIZE):
    Input: T.Tensor([M, N], T.float32)
    Scales: T.Tensor([M, NUM_GROUPS], T.float32)
    Out = T.empty([M, N], T.bfloat16)
    with T.Kernel(M, N, threads=1) as (m, n):
        val = Input[m, n]
        Out[m, n] = val
    return Out


# ---------------------------------------------------------------------------
# Pure-Python stdlib reference wrappers (no TVM/TileLang/PyTorch required)
# ---------------------------------------------------------------------------

def run_dequant_ref(
    inp: Sequence[Sequence[float]],
    scales: Sequence[Sequence[float]],
    fp8_gsize: int,
) -> list[list[float]]:
    if fp8_gsize <= 0:
        raise ValueError(f"fp8_gsize must be positive, got {fp8_gsize}")
    if len(inp) != len(scales):
        raise ValueError("Input and Scales must have equal row counts")
    out: list[list[float]] = []
    for row_in, row_sc in zip(inp, scales):
        if len(row_in) % fp8_gsize != 0:
            raise ValueError("N must be divisible by fp8_gsize")
        if len(row_sc) != len(row_in) // fp8_gsize:
            raise ValueError("Scales width must equal N // fp8_gsize")
        out.append([float(v) * float(row_sc[n // fp8_gsize]) for n, v in enumerate(row_in)])
    return out


def run_dequant_neg_wrong_group_ref(
    inp: Sequence[Sequence[float]],
    scales: Sequence[Sequence[float]],
    fp8_gsize: int,
) -> list[list[float]]:
    if fp8_gsize <= 0:
        raise ValueError(f"fp8_gsize must be positive, got {fp8_gsize}")
    if len(inp) != len(scales):
        raise ValueError("Input and Scales must have equal row counts")
    out: list[list[float]] = []
    for row_in, row_sc in zip(inp, scales):
        if not row_sc:
            raise ValueError("Scales must have at least one group")
        s0 = float(row_sc[0])
        out.append([float(v) * s0 for v in row_in])
    return out


def run_dequant_neg_no_scale_ref(
    inp: Sequence[Sequence[float]],
    scales: Sequence[Sequence[float]],
    fp8_gsize: int,
) -> list[list[float]]:
    if fp8_gsize <= 0:
        raise ValueError(f"fp8_gsize must be positive, got {fp8_gsize}")
    if len(inp) != len(scales):
        raise ValueError("Input and Scales must have equal row counts")
    return [[float(v) for v in row_in] for row_in in inp]
