"""Project-authored TileLang kernels for List 71 (#2585, #2710): FusedLayerNorm (-002).

Supersedes `bench/tilelang/examples/fused_layernorm/kernels.py` for GPU batch
`tilelang-l71-fused-layernorm-002` (superseding `tilelang-l71-fused-layernorm-001`):

- Exact single-expression departure from the Lean-verified project source
  `bench/tilelang/examples/fused_layernorm/kernels.py` (which is a project-authored
  TileLang counterpart to Triton `bench/examples/FusedLayerNorm/FusedLayerNorm.py`,
  not a pinned upstream TileLang example):
  lines 80, 110, and 136 replace `rstd = 1.0 / ((var + Eps[0]) ** 0.5)` with
  `rstd = T.rsqrt(var + Eps[0])`.
- Reason: pinned TileLang (`35850c06875bcc84751417982bf7b4d662bafdbc`) rejects
  `(var + Eps[0]) ** 0.5` during eager IR generation with
  `TypeError: unsupported operand type(s) for ** or pow(): 'Add' and 'float'`,
  while exporting `T.rsqrt` via `tilelang/language/tir/ir.py:251`
  (`rsqrt = _op_wrapper(_tir_op.rsqrt)`, re-exported through
  `tilelang/language/common.py:18` and used in `examples/norm/layernorm.py:45`).
- Inputs, outputs, stride contract, Welford/two-pass structure, negative control
  (`layernorm_no_beta`), and `TL_ENABLE_FAST_MATH: False` are otherwise identical
  to `bench/tilelang/examples/fused_layernorm/kernels.py`.
"""
from __future__ import annotations

import importlib
import math

try:
    import tilelang
    T = importlib.import_module("tilelang.language")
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
        bfloat16 = "bfloat16"

        @staticmethod
        def Tensor(*args, **kwargs):
            return object

    T = _DummyT()


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def two_pass_layernorm(X, Gamma, Beta, Eps, M, N, S):
    X: T.Tensor([M, S], T.float32)
    Gamma: T.Tensor([N], T.float32)
    Beta: T.Tensor([N], T.float32)
    Eps: T.Tensor([1], T.float32)
    Y = T.empty([M, S], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([N], T.float32)
        sum_x = T.alloc_fragment([1], T.float32)
        diff_sq = T.alloc_fragment([N], T.float32)
        sum_sq = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_frag)
        T.reduce_sum(x_frag, sum_x, dim=0, clear=True)
        mu = sum_x[0] / N
        for j in T.Parallel(N):
            d = x_frag[j] - mu
            diff_sq[j] = d * d
        T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True)
        var = sum_sq[0] / N
        rstd = T.rsqrt(var + Eps[0])
        for j in T.Parallel(N):
            Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j] + Beta[j]
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def fused_layernorm(X, Gamma, Beta, Eps, M, N, S):
    X: T.Tensor([M, S], T.float32)
    Gamma: T.Tensor([N], T.float32)
    Beta: T.Tensor([N], T.float32)
    Eps: T.Tensor([1], T.float32)
    Y = T.empty([M, S], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([N], T.float32)
        cnt_f = T.alloc_fragment([1], T.float32)
        mean_f = T.alloc_fragment([1], T.float32)
        m2_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_frag)
        T.clear(cnt_f)
        T.clear(mean_f)
        T.clear(m2_f)
        for i in T.Serial(N):
            cnt_f[0] = cnt_f[0] + 1.0
            delta = x_frag[i] - mean_f[0]
            mean_f[0] = mean_f[0] + delta / cnt_f[0]
            delta2 = x_frag[i] - mean_f[0]
            m2_f[0] = m2_f[0] + delta * delta2
        mu = mean_f[0]
        var = m2_f[0] / cnt_f[0]
        rstd = T.rsqrt(var + Eps[0])
        for j in T.Parallel(N):
            Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j] + Beta[j]
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def layernorm_no_beta(X, Gamma, Beta, Eps, M, N, S):
    X: T.Tensor([M, S], T.float32)
    Gamma: T.Tensor([N], T.float32)
    Beta: T.Tensor([N], T.float32)
    Eps: T.Tensor([1], T.float32)
    Y = T.empty([M, S], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([N], T.float32)
        sum_x = T.alloc_fragment([1], T.float32)
        diff_sq = T.alloc_fragment([N], T.float32)
        sum_sq = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_frag)
        T.reduce_sum(x_frag, sum_x, dim=0, clear=True)
        mu = sum_x[0] / N
        for j in T.Parallel(N):
            d = x_frag[j] - mu
            diff_sq[j] = d * d
        T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True)
        var = sum_sq[0] / N
        rstd = T.rsqrt(var + Eps[0])
        for j in T.Parallel(N):
            Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j]
    return Y


# Pure-Python stdlib reference wrappers (for unit tests without TileLang/GPU).

def run_two_pass_layernorm_ref(
    rows: list[list[float]],
    gamma: list[float],
    beta: list[float],
    eps: float,
) -> list[list[float]]:
    n = len(gamma)
    out: list[list[float]] = []
    for row in rows:
        assert len(row) == n
        mu = sum(row) / float(n)
        var = sum((x - mu) * (x - mu) for x in row) / float(n)
        rstd = 1.0 / math.sqrt(var + eps)
        out.append([(row[j] - mu) * rstd * gamma[j] + beta[j] for j in range(n)])
    return out


def run_fused_layernorm_ref(
    rows: list[list[float]],
    gamma: list[float],
    beta: list[float],
    eps: float,
) -> list[list[float]]:
    n = len(gamma)
    out: list[list[float]] = []
    for row in rows:
        assert len(row) == n
        cnt = 0.0
        mean = 0.0
        m2 = 0.0
        for x in row:
            cnt = cnt + 1.0
            delta = x - mean
            mean = mean + delta / cnt
            delta2 = x - mean
            m2 = m2 + delta * delta2
        mu = mean
        var = m2 / cnt
        rstd = 1.0 / math.sqrt(var + eps)
        out.append([(row[j] - mu) * rstd * gamma[j] + beta[j] for j in range(n)])
    return out


def run_layernorm_no_beta_ref(
    rows: list[list[float]],
    gamma: list[float],
    eps: float,
) -> list[list[float]]:
    n = len(gamma)
    out: list[list[float]] = []
    for row in rows:
        assert len(row) == n
        mu = sum(row) / float(n)
        var = sum((x - mu) * (x - mu) for x in row) / float(n)
        rstd = 1.0 / math.sqrt(var + eps)
        out.append([(row[j] - mu) * rstd * gamma[j] for j in range(n)])
    return out
