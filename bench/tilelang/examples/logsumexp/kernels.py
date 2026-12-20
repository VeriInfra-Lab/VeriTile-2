"""TileLang StableLogSumExp worked example (K-L.5, #232).

Project-authored TileLang counterparts matching `bench/tilelang/examples/SELECTION.md`
and the existing Triton specification under `bench/examples/StableLogSumExp/`:

1. `direct_logsumexp`: direct `log(sum(exp(x)))` over each row of length `N > 0`,
   using FP32 global input `X[M, N]`, exact real constants `Consts = [log2(e), ln(2)]`
   for `T.exp2`/`T.log2`, fragment staging `x_f`/`e_f`/`s_f`, and BF16 output `Y[M]`.
2. `stable_logsumexp`: max-shifted `m + log(sum(exp(x - m)))` via
   `T.reduce_max(x_f, m_f, dim=-1, clear=True)` -> `T.Parallel(N)` shifted `T.exp2` ->
   `T.reduce_sum(e_f, s_f, dim=-1, clear=True)` -> `m_f[0] + T.log2(s_f[0]) * Consts[1]`.
3. `guarded_logsumexp`: retains both guarded fallback branches (`keep` log-product
   branch and `simplify`/`fallback` log-exp cancellation branch) from
   `bench/examples/StableLogSumExp/StableLogSumExp.py` and `SELECTION.md`.
4. Negative controls:
   - `logsumexp_missing_max`: drops `+ m_f[0]` after max-shifted exponentiation
     (disagrees whenever `row_max != 0`).
   - `logsumexp_wrong_reduce`: uses `T.reduce_max` instead of `T.reduce_sum` on `e_f`
     (computes `m + log(1) = m`, disagreeing for every row whenever `N >= 2`).

Every `@tilelang.jit` kernel disables fast math (`TL_ENABLE_FAST_MATH: False`).
Pure-Python reference wrappers at the bottom run with stdlib Python 3 on CPU hosts
without `tvm`/`tilelang` installed. No claim is made about IEEE-754 rounding of host
constants or GPU runtime execution.
"""
from __future__ import annotations

import math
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
def direct_logsumexp(X, Consts, M, N):
    X: T.Tensor([M, N], T.float32)
    Consts: T.Tensor([2], T.float32)
    Y = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        e_f = T.alloc_fragment([N], T.float32)
        s_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        for j in T.Parallel(N):
            e_f[j] = T.exp2(x_f[j] * Consts[0])
        T.reduce_sum(e_f, s_f, dim=-1, clear=True)
        Y[row] = T.log2(s_f[0]) * Consts[1]
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def stable_logsumexp(X, Consts, M, N):
    X: T.Tensor([M, N], T.float32)
    Consts: T.Tensor([2], T.float32)
    Y = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        e_f = T.alloc_fragment([N], T.float32)
        m_f = T.alloc_fragment([1], T.float32)
        s_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        T.reduce_max(x_f, m_f, dim=-1, clear=True)
        for j in T.Parallel(N):
            e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
        T.reduce_sum(e_f, s_f, dim=-1, clear=True)
        Y[row] = m_f[0] + T.log2(s_f[0]) * Consts[1]
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def guarded_logsumexp(X, Consts, M, N):
    X: T.Tensor([M, N], T.float32)
    Consts: T.Tensor([2], T.float32)
    Y = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        e_f = T.alloc_fragment([N], T.float32)
        m_f = T.alloc_fragment([1], T.float32)
        s_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        T.reduce_max(x_f, m_f, dim=-1, clear=True)
        for j in T.Parallel(N):
            e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
        T.reduce_sum(e_f, s_f, dim=-1, clear=True)
        m = m_f[0]
        s = s_f[0]
        p = s * T.exp2(m * Consts[0])
        keep = T.if_then_else(p >= 0.5, p <= 2.0, False)
        direct = T.log2(T.if_then_else(keep, p, 1.0)) * Consts[1]
        split_m = T.if_then_else(keep, 0.0, m)
        abs_m = T.if_then_else(split_m < 0.0, -split_m, split_m)
        simplify = T.if_then_else(0.5 < abs_m, abs_m <= 80.0, False)
        fallback = T.log2(T.exp2(T.if_then_else(simplify, 0.0, split_m) * Consts[0])) * Consts[1]
        log_em = T.if_then_else(simplify, split_m, fallback)
        split = T.log2(T.if_then_else(keep, 1.0, s)) * Consts[1] + log_em
        Y[row] = T.if_then_else(keep, direct, split)
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def logsumexp_missing_max(X, Consts, M, N):
    X: T.Tensor([M, N], T.float32)
    Consts: T.Tensor([2], T.float32)
    Y = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        e_f = T.alloc_fragment([N], T.float32)
        m_f = T.alloc_fragment([1], T.float32)
        s_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        T.reduce_max(x_f, m_f, dim=-1, clear=True)
        for j in T.Parallel(N):
            e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
        T.reduce_sum(e_f, s_f, dim=-1, clear=True)
        Y[row] = T.log2(s_f[0]) * Consts[1]
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def logsumexp_wrong_reduce(X, Consts, M, N):
    X: T.Tensor([M, N], T.float32)
    Consts: T.Tensor([2], T.float32)
    Y = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        e_f = T.alloc_fragment([N], T.float32)
        m_f = T.alloc_fragment([1], T.float32)
        s_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        T.reduce_max(x_f, m_f, dim=-1, clear=True)
        for j in T.Parallel(N):
            e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])
        T.reduce_max(e_f, s_f, dim=-1, clear=True)
        Y[row] = m_f[0] + T.log2(s_f[0]) * Consts[1]
    return Y


# ---------------------------------------------------------------------------
# Pure-Python reference wrappers (stdlib only; no TVM/TileLang/GPU required)
# ---------------------------------------------------------------------------

LOG2E = 1.0 / math.log(2.0)
LN2 = math.log(2.0)


def _check_rows(rows: Sequence[Sequence[float]]) -> None:
    if not rows:
        raise ValueError("rows must be non-empty")
    width = len(rows[0])
    if width == 0:
        raise ValueError("row length N must be positive")
    if any(len(r) != width for r in rows):
        raise ValueError("all rows must have equal length N")


def run_direct_logsumexp_ref(rows: Sequence[Sequence[float]]) -> list[float]:
    _check_rows(rows)
    out: list[float] = []
    for row in rows:
        s = sum(math.pow(2.0, x * LOG2E) for x in row)
        out.append(math.log2(s) * LN2)
    return out


def run_stable_logsumexp_ref(rows: Sequence[Sequence[float]]) -> list[float]:
    _check_rows(rows)
    out: list[float] = []
    for row in rows:
        m = max(row)
        s = sum(math.pow(2.0, (x - m) * LOG2E) for x in row)
        out.append(m + math.log2(s) * LN2)
    return out


def run_guarded_logsumexp_ref(rows: Sequence[Sequence[float]]) -> list[float]:
    _check_rows(rows)
    out: list[float] = []
    for row in rows:
        m = max(row)
        s = sum(math.pow(2.0, (x - m) * LOG2E) for x in row)
        p = s * math.pow(2.0, m * LOG2E)
        keep = (p >= 0.5) and (p <= 2.0)
        direct = math.log2(p if keep else 1.0) * LN2
        split_m = 0.0 if keep else m
        abs_m = -split_m if split_m < 0.0 else split_m
        simplify = (0.5 < abs_m) and (abs_m <= 80.0)
        fallback = math.log2(math.pow(2.0, (0.0 if simplify else split_m) * LOG2E)) * LN2
        log_em = split_m if simplify else fallback
        split = math.log2(1.0 if keep else s) * LN2 + log_em
        out.append(direct if keep else split)
    return out


def run_missing_max_ref(rows: Sequence[Sequence[float]]) -> list[float]:
    _check_rows(rows)
    out: list[float] = []
    for row in rows:
        m = max(row)
        s = sum(math.pow(2.0, (x - m) * LOG2E) for x in row)
        out.append(math.log2(s) * LN2)
    return out


def run_wrong_reduce_ref(rows: Sequence[Sequence[float]]) -> list[float]:
    _check_rows(rows)
    out: list[float] = []
    for row in rows:
        m = max(row)
        s = max(math.pow(2.0, (x - m) * LOG2E) for x in row)
        out.append(m + math.log2(s) * LN2)
    return out
