"""Project-written (项目自写) fused TileLang kernels for the nanoGPT fusion cell (#2673).

These kernels were written for this project. They are not upstream TileLang kernels:
TileLang 35850c06 has no fused linear+GELU or linear+residual entry. Owner list 78 item 5d
chose option (b), a project-written kernel with its own GPU batch.

One thread per output cell `(r, c)` with FP32 storage, matching the single-pass fused
Triton kernels of V3.9 (`fused_linear_gelu_kernel`, `fused_linear_residual_kernel`):
- `fused_linear_gelu`: `Y = GELU(X @ W^T + Bias)` with exact-erf GELU (`MLP.c_fc` then `nn.GELU()`).
- `fused_linear_residual`: `Y = Res + (X @ W^T + Bias)` (`c_proj` then the residual add at dropout 0).

The dot product accumulates in a one-cell local buffer over a serial K loop. The Lean
quotations in `Kernels.lean` match this file (`check_source.py`). `Correct.lean` proves the
output cells on the shared executor over exact reals with abstract store rounding.
No IEEE-754 claim, no lowering claim.
"""
import tilelang
import tilelang.language as T


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def fused_linear_gelu(X, W, Bias, M, N, K):
    X: T.Tensor([M, K], T.float32)
    W: T.Tensor([N, K], T.float32)
    Bias: T.Tensor([N], T.float32)
    Y = T.empty([M, N], T.float32)
    with T.Kernel(N, M, threads=1) as (c, r):
        Acc = T.alloc_local([1], T.float32)
        Acc[0] = 0.0
        for k in T.serial(K):
            Acc[0] = Acc[0] + X[r, k] * W[c, k]
        z = Acc[0] + Bias[c]
        Y[r, c] = z * ((1.0 + T.erf(z / (2.0 ** 0.5))) / 2.0)
    return Y


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def fused_linear_residual(X, W, Bias, Res, M, N, K):
    X: T.Tensor([M, K], T.float32)
    W: T.Tensor([N, K], T.float32)
    Bias: T.Tensor([N], T.float32)
    Res: T.Tensor([M, N], T.float32)
    Y = T.empty([M, N], T.float32)
    with T.Kernel(N, M, threads=1) as (c, r):
        Acc = T.alloc_local([1], T.float32)
        Acc[0] = 0.0
        for k in T.serial(K):
            Acc[0] = Acc[0] + X[r, k] * W[c, k]
        Y[r, c] = Res[r, c] + (Acc[0] + Bias[c])
    return Y
