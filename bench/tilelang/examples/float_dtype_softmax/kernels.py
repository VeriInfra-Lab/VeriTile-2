"""Project-authored TileLang kernels for List 71 (#2585): FloatDTypeSoftmax.

Counterpart to Triton `bench/examples/FloatDTypeSoftmax/FloatDTypeSoftmax.py`
(`stable_softmax_fp64`, `reciprocal_softmax_fp64`).

DTYPE CONTRACT BOUNDARY:
- Triton's `FloatDTypeSoftmax.py` loads FP32 inputs, widens to `tl.float64`
  internally, and narrows output back to `tl.float32`.
- In TileLang (`VeriTile/TileLang/DSL/Accepted.lean`), `T.float64` is outside
  the admitted 6-dtype TileLang DSL subset (`float16`, `float32`, `bfloat16`,
  `int32`, `int64`, `bool`).
- Therefore these TileLang kernels use `T.float32` input, working, and output
  storage, with `Consts[0] = log2(e) = 1 / ln(2)` for exact `T.exp2`.
- Real-number semantics (`Spec.Real` and `CrossFrontendEquiv` at
  `RoundingModel.triv`) match identically over `R`, while FP64-vs-FP32
  floating-point rounding behavior stays outside the real-semantics claim.

Kernels:
1. `stable_softmax_fp32`: direct division `e_frag[j] / total[0]`.
2. `reciprocal_softmax_fp32`: shared reciprocal `inv_s = 1.0 / total[0]`;
   `e_frag[j] * inv_s`.
3. `unnormalized_softmax_fp32` (negative control): omits `T.reduce_sum` and
   division by `total[0]`, writing unnormalized shifted exponentials.

All `@tilelang.jit` kernels disable fast math (`TL_ENABLE_FAST_MATH: False`).
"""
from __future__ import annotations

import math

try:
    import tilelang
    import tilelang.language as T
except ImportError:
    class _DummyPassConfigKey:
        TL_ENABLE_FAST_MATH = "tl.enable_fast_math"

    class _DummyTileLang:
        PassConfigKey = _DummyPassConfigKey

        @staticmethod
        def jit(*args, **kwargs):
            def _wrap(fn):
                return fn
            return _wrap

    tilelang = _DummyTileLang()

    class _DummyT:
        float32 = "float32"

        @staticmethod
        def Tensor(*args, **kwargs):
            return object

    T = _DummyT()


LOG2E = 1.0 / math.log(2.0)


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def stable_softmax_fp32(X, Consts, M, B):
    X: T.Tensor([M, B], T.float32)
    Consts: T.Tensor([1], T.float32)
    Out = T.empty([M, B], T.float32)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([B], T.float32)
        e_frag = T.alloc_fragment([B], T.float32)
        peak = T.alloc_fragment([1], T.float32)
        total = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:B], x_frag)
        T.reduce_max(x_frag, peak, dim=0, clear=True)
        for j in T.Parallel(B):
            e_frag[j] = T.exp2((x_frag[j] - peak[0]) * Consts[0])
        T.reduce_sum(e_frag, total, dim=0, clear=True)
        for j in T.Parallel(B):
            Out[row, j] = e_frag[j] / total[0]
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def reciprocal_softmax_fp32(X, Consts, M, B):
    X: T.Tensor([M, B], T.float32)
    Consts: T.Tensor([1], T.float32)
    Out = T.empty([M, B], T.float32)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([B], T.float32)
        e_frag = T.alloc_fragment([B], T.float32)
        peak = T.alloc_fragment([1], T.float32)
        total = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:B], x_frag)
        T.reduce_max(x_frag, peak, dim=0, clear=True)
        for j in T.Parallel(B):
            e_frag[j] = T.exp2((x_frag[j] - peak[0]) * Consts[0])
        T.reduce_sum(e_frag, total, dim=0, clear=True)
        inv_s = 1.0 / total[0]
        for j in T.Parallel(B):
            Out[row, j] = e_frag[j] * inv_s
    return Out


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def unnormalized_softmax_fp32(X, Consts, M, B):
    X: T.Tensor([M, B], T.float32)
    Consts: T.Tensor([1], T.float32)
    Out = T.empty([M, B], T.float32)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([B], T.float32)
        e_frag = T.alloc_fragment([B], T.float32)
        peak = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:B], x_frag)
        T.reduce_max(x_frag, peak, dim=0, clear=True)
        for j in T.Parallel(B):
            e_frag[j] = T.exp2((x_frag[j] - peak[0]) * Consts[0])
        for j in T.Parallel(B):
            Out[row, j] = e_frag[j]
    return Out


# Pure-Python stdlib reference wrappers (for unit tests without TileLang/GPU).

def run_stable_softmax_ref(rows: list[list[float]], log2e: float = LOG2E) -> list[list[float]]:
    out: list[list[float]] = []
    for row in rows:
        peak = max(row)
        exps = [2.0 ** ((x - peak) * log2e) for x in row]
        total = sum(exps)
        out.append([e / total for e in exps])
    return out


def run_reciprocal_softmax_ref(rows: list[list[float]], log2e: float = LOG2E) -> list[list[float]]:
    out: list[list[float]] = []
    for row in rows:
        peak = max(row)
        exps = [2.0 ** ((x - peak) * log2e) for x in row]
        total = sum(exps)
        inv_s = 1.0 / total
        out.append([e * inv_s for e in exps])
    return out


def run_unnormalized_softmax_ref(rows: list[list[float]], log2e: float = LOG2E) -> list[list[float]]:
    out: list[list[float]] = []
    for row in rows:
        peak = max(row)
        out.append([2.0 ** ((x - peak) * log2e) for x in row])
    return out
