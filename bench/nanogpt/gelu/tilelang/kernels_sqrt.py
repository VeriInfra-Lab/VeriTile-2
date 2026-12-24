"""Exact-erf GELU reverse pass in TileLang for nanoGPT, with `T.sqrt`.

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
def gelu_backward(X, DY, Consts, N):
    X: T.Tensor([N], T.float32)
    DY: T.Tensor([N], T.float32)
    Consts: T.Tensor([2], T.float32)
    DX = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        x = X[i]
        dy = DY[i]
        cdf = (1.0 + T.erf(x / (2.0 ** 0.5))) / 2.0
        density = T.exp2((-(x * x) / 2.0) * Consts[0]) / T.sqrt(2.0 * Consts[1])
        DX[i] = dy * (cdf + x * density)
    return DX
