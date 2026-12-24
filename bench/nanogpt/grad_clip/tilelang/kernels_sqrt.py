"""TileLang L2 gradient clipping coefficient for nanoGPT, with `T.sqrt`.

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
def coefficient(Total, MaxNorm, Norm):
    Total: T.Tensor([1], T.float32)
    MaxNorm: T.Tensor([1], T.float32)
    Norm: T.Tensor([1], T.float32)
    Coeff = T.empty([1], T.float32)
    with T.Kernel(1, threads=1) as pid:
        norm = T.sqrt(Total[0])
        coeff = T.min(1.0, MaxNorm[0] / (norm + 1.0e-6))
        Norm[0] = norm
        Coeff[0] = coeff
    return Coeff
