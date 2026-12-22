"""Project-authored TileLang kernels for List 71 (#2585): FusedLayerNorm.

Counterpart to Triton `bench/examples/FusedLayerNorm/FusedLayerNorm.py`
(`twoPassLayerNormKernel`, `fusedLayerNormKernel`):
- Inputs `X` (shape `[M, S]`, FP32), `Gamma` (shape `[N]`, FP32),
  `Beta` (shape `[N]`, FP32), and `Eps` (shape `[1]`, FP32).
- Output `Y` (shape `[M, S]`, BF16), writing row `row` at offsets
  `row * S + j` for `j in 0..N-1` (arbitrary row stride `S >= N`, matching
  Triton's `rowStride`).
- Computes population mean `mu = (sum_j x_j) / N`, population variance
  `var = (sum_j (x_j - mu)^2) / N`, inverse standard deviation
  `rstd = 1 / sqrt(var + eps)` via `1.0 / ((var + Eps[0]) ** 0.5)`, and
  affine output `Y[row, j] = (x_j - mu) * rstd * Gamma[j] + Beta[j]`.

Kernels:
1. `two_pass_layernorm`: two-pass mean + centered variance using `T.copy`,
   `T.reduce_sum` for row sum and squared deviations, direct division by `N`
   (`mu = sum_x[0] / N`, `var = sum_sq[0] / N`), and `T.Parallel(N)`.
2. `fused_layernorm`: Welford online `T.Serial(N)` recurrence using
   loop-carried fragment buffers (`cnt_f`, `mean_f`, `m2_f` initialized via
   `T.clear`), followed by `T.Parallel(N)` affine output.
3. `layernorm_no_beta` (negative control): drops `+ Beta[j]` in the affine
   output loop.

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
        rstd = 1.0 / ((var + Eps[0]) ** 0.5)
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
        rstd = 1.0 / ((var + Eps[0]) ** 0.5)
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
        rstd = 1.0 / ((var + Eps[0]) ** 0.5)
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
