"""Authored project kernel: TileLang single-GPU port of T04 K5 (`ceil_div`, #2587 Part 3B).

Mirrors `ceil_div` in the repaired Tutorial 04 source
`bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py` (line 78; textually identical to
`04-deepseek-infer-all2all.py` line 78). There is no upstream TileLang counterpart at pinned
`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`.

Deviation disclosure vs Tutorial 04:
- Tutorial `ceil_div` is an inlined scalar `@triton.jit` helper called on loop bounds
  (`04-deepseek-infer-all2all-fixed.py:198,223`). This port is a standalone elementwise
  `int32` kernel over 1-D arrays (`A`, `B` -> `Out`).
- TileLang integer `//` is floor division while Triton integer `//` rounds toward zero.
  They agree only on the proved domain (`a >= 0`, `b > 0`, `a + b < 2^31`).

Kernels:
- `ceil_div_kernel`: 1-D int32 elementwise kernel writing `Out[i] = (A[i] + B[i] - 1) // B[i]`.
- `ceil_div_neg_off_by_one` (negative control): drops `- 1`, writing `Out[i] = (A[i] + B[i]) // B[i]`,
  which overcounts by 1 whenever `B[i]` divides `A[i]`.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`). Pure-Python reference wrappers
at the bottom run with stdlib Python 3 without `tvm`/`tilelang` installed.
Exact signed 32-bit integer arithmetic (`a >= 0`, `b > 0`, `a + b < 2^31`); no floating-point claim.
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
def ceil_div_kernel(A, B, N):
    A: T.Tensor([N], T.int32)
    B: T.Tensor([N], T.int32)
    Out = T.empty([N], T.int32)
    with T.Kernel(N, threads=1) as i:
        a = A[i]
        b = B[i]
        Out[i] = (a + b - 1) // b
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def ceil_div_neg_off_by_one(A, B, N):
    A: T.Tensor([N], T.int32)
    B: T.Tensor([N], T.int32)
    Out = T.empty([N], T.int32)
    with T.Kernel(N, threads=1) as i:
        a = A[i]
        b = B[i]
        Out[i] = (a + b) // b
    return Out


# ---------------------------------------------------------------------------
# Pure-Python stdlib reference wrappers (no TVM/TileLang/PyTorch required)
# ---------------------------------------------------------------------------

def run_ceil_div_ref(a_vals: Sequence[int], b_vals: Sequence[int]) -> list[int]:
    if len(a_vals) != len(b_vals):
        raise ValueError("expected equal-length A and B")
    out: list[int] = []
    for a, b in zip(a_vals, b_vals):
        ai, bi = int(a), int(b)
        if ai < 0 or bi <= 0:
            raise ValueError(f"expected a >= 0 and b > 0, got ({ai}, {bi})")
        out.append((ai + bi - 1) // bi)
    return out


def run_ceil_div_neg_off_by_one_ref(a_vals: Sequence[int], b_vals: Sequence[int]) -> list[int]:
    if len(a_vals) != len(b_vals):
        raise ValueError("expected equal-length A and B")
    out: list[int] = []
    for a, b in zip(a_vals, b_vals):
        ai, bi = int(a), int(b)
        if ai < 0 or bi <= 0:
            raise ValueError(f"expected a >= 0 and b > 0, got ({ai}, {bi})")
        out.append((ai + bi) // bi)
    return out
