"""Full, aligned tiles for the two independent V3.6 pairs. No edge masks."""
import triton
import triton.language as tl


@triton.jit
def gemm(A, B, C, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
         BN: tl.constexpr, BK: tl.constexpr, numKTiles: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kt in range(0, numKTiles):
        offs_k = kt * BK + rk
        a = tl.load(A + rm[:, None] * K + offs_k[None, :])
        b = tl.load(B + offs_k[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def stable_softmax(X, Scale, Y, B: tl.constexpr):
    row = tl.program_id(0)
    offs = row * B + tl.arange(0, B)
    x = tl.load(X + offs).to(tl.float32)
    s_log2e = tl.load(Scale + 0).to(tl.float32)
    m = tl.max(x, axis=0)
    e = tl.exp2((x - m) * s_log2e)
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(Y + offs, y.to(tl.bfloat16))
