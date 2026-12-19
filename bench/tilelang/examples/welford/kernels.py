"""Project-authored TileLang kernels for K-L.5 (#232): Welford mean, M2, and variance.

Source provenance:
- "Written by us" per `bench/tilelang/examples/SELECTION.md` (row 9, Welford).
- Counterparts to `bench/examples/Welford/Welford.py` (`twopassWelfordKernel`,
  `onlineWelfordKernel`).
- `welford_online` explicitly exercises **loop-carried fragment buffers** (`cnt_f`,
  `mean_f`, `m2_f` allocated with `T.alloc_fragment([1], T.float32)` and initialized
  with `T.clear`), updated across a `T.Serial(N)` loop that reads and writes those
  same fragment buffers from iteration `i` to iteration `i + 1`.
- `welford_twopass` computes exact two-pass mean, M2, and variance using `T.fill(ones_f, 1)`
  + `T.reduce_sum` for the count (avoiding integer-to-float rounding casts), `T.reduce_sum`
  for the row sum, `T.Parallel(N)` for squared deviations, and `T.reduce_sum` for M2.
- Both positive kernels index `Mean[row]` (BF16), `M2[row]` (FP32), and `Var[row]` (BF16)
  for `row in 0..M-1`: at `M = 1` this writes scalar outputs at address `0`, matching the
  per-program single-row Triton contract in `bench/examples/Welford/RealCorrect.lean`,
  while for `M > 1` it enables race-free multi-CTA `Nodup` covering-schedule execution.
- Negative controls:
  1. `welford_online_sq_delta`: replaces `delta * delta2` with `delta * delta` inside the
     `T.Serial` loop (computes the wrong sum of squared deviations whenever `N >= 2` and
     the row is not constant).
  2. `welford_online_reset_in_loop`: calls `T.clear(m2_f)` inside `for i in T.Serial(N):`,
     destroying the loop-carried `m2_f` state on every iteration.
- All `@tilelang.jit` kernels pin `TL_ENABLE_FAST_MATH: False`.
- No GPU execution, TVM compilation, or IEEE-754 floating-point claim is made here.
"""
from __future__ import annotations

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
def welford_online(X, Mean, M2, M, N):
    X: T.Tensor([M, N], T.float32)
    Mean: T.Tensor([M], T.bfloat16)
    M2: T.Tensor([M], T.float32)
    Var = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        cnt_f = T.alloc_fragment([1], T.float32)
        mean_f = T.alloc_fragment([1], T.float32)
        m2_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        T.clear(cnt_f)
        T.clear(mean_f)
        T.clear(m2_f)
        for i in T.Serial(N):
            cnt_f[0] = cnt_f[0] + 1.0
            delta = x_f[i] - mean_f[0]
            mean_f[0] = mean_f[0] + delta / cnt_f[0]
            delta2 = x_f[i] - mean_f[0]
            m2_f[0] = m2_f[0] + delta * delta2
        Mean[row] = mean_f[0]
        M2[row] = m2_f[0]
        Var[row] = m2_f[0] / cnt_f[0]
    return Var


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def welford_twopass(X, Mean, M2, M, N):
    X: T.Tensor([M, N], T.float32)
    Mean: T.Tensor([M], T.bfloat16)
    M2: T.Tensor([M], T.float32)
    Var = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        ones_f = T.alloc_fragment([N], T.float32)
        cnt_f = T.alloc_fragment([1], T.float32)
        sum_f = T.alloc_fragment([1], T.float32)
        sq_f = T.alloc_fragment([N], T.float32)
        m2_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        T.fill(ones_f, 1)
        T.reduce_sum(ones_f, cnt_f, dim=-1, clear=True)
        T.reduce_sum(x_f, sum_f, dim=-1, clear=True)
        mu = sum_f[0] / cnt_f[0]
        for j in T.Parallel(N):
            d = x_f[j] - mu
            sq_f[j] = d * d
        T.reduce_sum(sq_f, m2_f, dim=-1, clear=True)
        Mean[row] = mu
        M2[row] = m2_f[0]
        Var[row] = m2_f[0] / cnt_f[0]
    return Var


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def welford_online_sq_delta(X, Mean, M2, M, N):
    X: T.Tensor([M, N], T.float32)
    Mean: T.Tensor([M], T.bfloat16)
    M2: T.Tensor([M], T.float32)
    Var = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        cnt_f = T.alloc_fragment([1], T.float32)
        mean_f = T.alloc_fragment([1], T.float32)
        m2_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        T.clear(cnt_f)
        T.clear(mean_f)
        T.clear(m2_f)
        for i in T.Serial(N):
            cnt_f[0] = cnt_f[0] + 1.0
            delta = x_f[i] - mean_f[0]
            mean_f[0] = mean_f[0] + delta / cnt_f[0]
            m2_f[0] = m2_f[0] + delta * delta
        Mean[row] = mean_f[0]
        M2[row] = m2_f[0]
        Var[row] = m2_f[0] / cnt_f[0]
    return Var


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def welford_online_reset_in_loop(X, Mean, M2, M, N):
    X: T.Tensor([M, N], T.float32)
    Mean: T.Tensor([M], T.bfloat16)
    M2: T.Tensor([M], T.float32)
    Var = T.empty([M], T.bfloat16)
    with T.Kernel(M, threads=128) as row:
        x_f = T.alloc_fragment([N], T.float32)
        cnt_f = T.alloc_fragment([1], T.float32)
        mean_f = T.alloc_fragment([1], T.float32)
        m2_f = T.alloc_fragment([1], T.float32)
        T.copy(X[row, 0:N], x_f)
        T.clear(cnt_f)
        T.clear(mean_f)
        T.clear(m2_f)
        for i in T.Serial(N):
            T.clear(m2_f)
            cnt_f[0] = cnt_f[0] + 1.0
            delta = x_f[i] - mean_f[0]
            mean_f[0] = mean_f[0] + delta / cnt_f[0]
            delta2 = x_f[i] - mean_f[0]
            m2_f[0] = m2_f[0] + delta * delta2
        Mean[row] = mean_f[0]
        M2[row] = m2_f[0]
        Var[row] = m2_f[0] / cnt_f[0]
    return Var


# Pure-Python stdlib reference wrappers (for unit tests without TileLang/GPU).

def run_welford_online_ref(rows: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
    means, m2s, vars_ = [], [], []
    for row in rows:
        cnt = 0.0
        mean = 0.0
        m2 = 0.0
        for x in row:
            cnt = cnt + 1.0
            delta = x - mean
            mean = mean + delta / cnt
            delta2 = x - mean
            m2 = m2 + delta * delta2
        means.append(mean)
        m2s.append(m2)
        vars_.append(m2 / cnt)
    return means, m2s, vars_


def run_welford_twopass_ref(rows: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
    means, m2s, vars_ = [], [], []
    for row in rows:
        cnt = float(len(row))
        mu = sum(row) / cnt
        m2 = sum((x - mu) * (x - mu) for x in row)
        means.append(mu)
        m2s.append(m2)
        vars_.append(m2 / cnt)
    return means, m2s, vars_


def run_welford_online_sq_delta_ref(rows: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
    means, m2s, vars_ = [], [], []
    for row in rows:
        cnt = 0.0
        mean = 0.0
        m2 = 0.0
        for x in row:
            cnt = cnt + 1.0
            delta = x - mean
            mean = mean + delta / cnt
            m2 = m2 + delta * delta
        means.append(mean)
        m2s.append(m2)
        vars_.append(m2 / cnt)
    return means, m2s, vars_


def run_welford_online_reset_in_loop_ref(rows: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
    means, m2s, vars_ = [], [], []
    for row in rows:
        cnt = 0.0
        mean = 0.0
        m2 = 0.0
        for x in row:
            m2 = 0.0
            cnt = cnt + 1.0
            delta = x - mean
            mean = mean + delta / cnt
            delta2 = x - mean
            m2 = m2 + delta * delta2
        means.append(mean)
        m2s.append(m2)
        vars_.append(m2 / cnt)
    return means, m2s, vars_
