"""TileLang LayerNorm forward kernels for nanoGPT, with `T.sqrt`.

Restatement for #2782 (owner decision (a)). Pinned TileLang `35850c06` rejects `**` on a
TIR operand at eager IR generation (GPU batch `tilelang-l71-fused-layernorm-001`), so the
original `kernels.py` beside this file does not compile on the pin. This file repeats the
kernels of `kernels.py` that use `**` on a TIR operand, with each such `e ** 0.5` written
`T.sqrt(e)` and nothing else changed. `kernels.py` and its theorems are kept unchanged.
Its Lean quotation and theorems are not written yet (#2782 follow-up); until then this
source has GPU evidence only.
GPU batch `tilelang-nanogpt-sqrt-001` runs these kernels and checks that the pin rejects the
originals. No claim is made about IEEE-754 rounding or GPU execution.
"""
import tilelang
import tilelang.language as T


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def layernorm_forward_bias(X, W, B, Mean, Rstd, M, N):
    X: T.Tensor([M, N], T.float32)
    W: T.Tensor([N], T.float32)
    B: T.Tensor([N], T.float32)
    Mean: T.Tensor([M], T.float32)
    Rstd: T.Tensor([M], T.float32)
    Y = T.empty([M, N], T.float32)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([N], T.float32)
        diff_sq = T.alloc_fragment([N], T.float32)
        sum_x = T.alloc_fragment([1], T.float32)
        sum_sq = T.alloc_fragment([1], T.float32)
        T.copy(X[row, :], x_frag)
        T.reduce_sum(x_frag, sum_x, dim=0, clear=True)
        mu = sum_x[0] / N
        Mean[row] = mu
        for j in T.Parallel(N):
            diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
        T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True)
        var = sum_sq[0] / N
        rstd = 1.0 / T.sqrt(var + 1.0e-5)
        Rstd[row] = rstd
        for j in T.Parallel(N):
            Y[row, j] = (x_frag[j] - mu) * rstd * W[j] + B[j]
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def layernorm_forward_nobias(X, W, Mean, Rstd, M, N):
    X: T.Tensor([M, N], T.float32)
    W: T.Tensor([N], T.float32)
    Mean: T.Tensor([M], T.float32)
    Rstd: T.Tensor([M], T.float32)
    Y = T.empty([M, N], T.float32)
    with T.Kernel(M, threads=128) as row:
        x_frag = T.alloc_fragment([N], T.float32)
        diff_sq = T.alloc_fragment([N], T.float32)
        sum_x = T.alloc_fragment([1], T.float32)
        sum_sq = T.alloc_fragment([1], T.float32)
        T.copy(X[row, :], x_frag)
        T.reduce_sum(x_frag, sum_x, dim=0, clear=True)
        mu = sum_x[0] / N
        Mean[row] = mu
        for j in T.Parallel(N):
            diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
        T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True)
        var = sum_sq[0] / N
        rstd = 1.0 / T.sqrt(var + 1.0e-5)
        Rstd[row] = rstd
        for j in T.Parallel(N):
            Y[row, j] = (x_frag[j] - mu) * rstd * W[j]
    return Y
