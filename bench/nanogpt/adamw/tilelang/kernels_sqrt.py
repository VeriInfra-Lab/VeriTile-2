"""One nanoGPT grouped AdamW update in TileLang (and coupled-L2 negative control), with `T.sqrt`.

Restatement for #2782 (owner decision (a)). Pinned TileLang `35850c06` rejects `**` on a
TIR operand at eager IR generation (GPU batch `tilelang-l71-fused-layernorm-001`), so the
original `kernels.py` beside this file does not compile on the pin. This file repeats the
kernels of `kernels.py` that use `**` on a TIR operand, with each such `e ** 0.5` written
`T.sqrt(e)` and nothing else changed. `kernels.py` and its theorems are kept unchanged.
The new theorems are in `KernelsSqrt.lean` and `CorrectSqrt.lean` (namespace `...TileLang.Sqrt`).
GPU batch `tilelang-nanogpt-sqrt-001` runs these kernels and checks that the pin rejects the
originals. No claim is made about IEEE-754 rounding or GPU execution.
"""
import tilelang
import tilelang.language as T


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def adamw_step(P_in, G, M, V, Cfg, N):
    P_in: T.Tensor([N], T.float32)
    G: T.Tensor([N], T.float32)
    M: T.Tensor([N], T.float32)
    V: T.Tensor([N], T.float32)
    Cfg: T.Tensor([7], T.float32)
    P = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        p = P_in[i]
        g = G[i]
        m = M[i]
        v = V[i]
        m1 = Cfg[2] * m + (1.0 - Cfg[2]) * g
        v1 = Cfg[3] * v + (1.0 - Cfg[3]) * (g * g)
        p1 = p * (1.0 - Cfg[0] * Cfg[1]) - Cfg[0] * (m1 / Cfg[4]) / (T.sqrt(v1 / Cfg[5]) + Cfg[6])
        P[i] = p1
        M[i] = m1
        V[i] = v1
    return P


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
def adamw_coupled_l2_step(P_in, G, M, V, Cfg, N):
    P_in: T.Tensor([N], T.float32)
    G: T.Tensor([N], T.float32)
    M: T.Tensor([N], T.float32)
    V: T.Tensor([N], T.float32)
    Cfg: T.Tensor([7], T.float32)
    P = T.empty([N], T.float32)
    with T.Kernel(N, threads=1) as i:
        p = P_in[i]
        g_eff = G[i] + Cfg[1] * p
        m = M[i]
        v = V[i]
        m1 = Cfg[2] * m + (1.0 - Cfg[2]) * g_eff
        v1 = Cfg[3] * v + (1.0 - Cfg[3]) * (g_eff * g_eff)
        p1 = p - Cfg[0] * (m1 / Cfg[4]) / (T.sqrt(v1 / Cfg[5]) + Cfg[6])
        P[i] = p1
        M[i] = m1
        V[i] = v1
    return P
