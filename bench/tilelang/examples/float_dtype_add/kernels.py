"""TileLang FloatDTypeAdd worked example (#2585, Part A): typed 1-D FP32 addition.

Project-authored TileLang counterpart to `bench/examples/FloatDTypeAdd/FloatDTypeAdd.py`:
- `float_add`: loads FP32 inputs `X[i]` and `Y[i]`, stages the sum `x + y` through an
  explicit FP32 fragment register `out_fp32 = T.alloc_fragment([1], T.float32)` mirroring
  Triton's explicit `output.to(tl.float32)` conversion before the global FP32 store, and
  writes `Out[i] = out_fp32[0]`.
- `float_add_commuted`: commutes the addition to `y + x` with the same explicit FP32
  staging and global store.
- Negative control: `float_sub` computes `x - y` instead of `x + y`.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`). Pure-Python reference
wrappers at the bottom run with stdlib Python 3 without `tvm`/`tilelang` installed.
Real-number semantics with abstract rounding (`RoundingModel`) only; no IEEE-754 rounding
bound or GPU runtime execution claim is made here.
"""
from __future__ import annotations

from typing import Sequence

try:
    import tilelang
    import tilelang.language as T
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
def float_add(X, Y, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        out_fp32 = T.alloc_fragment([1], T.float32)
        x = X[i]
        y = Y[i]
        out_fp32[0] = x + y
        Out[i] = out_fp32[0]
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def float_add_commuted(X, Y, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        out_fp32 = T.alloc_fragment([1], T.float32)
        x = X[i]
        y = Y[i]
        out_fp32[0] = y + x
        Out[i] = out_fp32[0]
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def float_sub(X, Y, N):
    X: T.Tensor([N], T.float32)
    Y: T.Tensor([N], T.float32)
    Out = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        out_fp32 = T.alloc_fragment([1], T.float32)
        x = X[i]
        y = Y[i]
        out_fp32[0] = x - y
        Out[i] = out_fp32[0]
    return Out


# ---------------------------------------------------------------------------
# Pure-Python stdlib reference wrappers (no TVM/TileLang/PyTorch required)
# ---------------------------------------------------------------------------

def run_float_add_ref(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    if len(xs) != len(ys):
        raise ValueError("expected equal-length vectors")
    return [float(x) + float(y) for x, y in zip(xs, ys)]


def run_float_add_commuted_ref(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    if len(xs) != len(ys):
        raise ValueError("expected equal-length vectors")
    return [float(y) + float(x) for x, y in zip(xs, ys)]


def run_float_sub_ref(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    if len(xs) != len(ys):
        raise ValueError("expected equal-length vectors")
    return [float(x) - float(y) for x, y in zip(xs, ys)]
