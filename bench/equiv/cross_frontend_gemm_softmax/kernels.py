"""Pure-Python CPU reference kernels for V3.6 (#254): Triton === TileLang outside nanoGPT.

Implements the exact mathematical and tiled reference executions for both
cross-frontend pairs:
  - Pair 1: Tiled GEMM (`C[M, N] = A[M, K] @ B[K, N]`) — Triton `tl.dot` vs
    TileLang `T.Pipelined` + `T.copy` + `T.gemm`, plus negative controls (wrong B
    transpose, dropped final K-tile, and TileLang swapped-B `T.copy` offsets).
  - Pair 2: Row-Wise Stable Softmax (`Y[row, j] = exp2((X[row, j] - m) * Scale[0]) / sum`)
    — Triton `tl.max`/`tl.exp2`/`tl.sum` vs TileLang `T.copy`/`T.reduce_max`/`T.exp2`/
    `T.reduce_sum`, specializing at `Scale[0] = log2(e)` to exact natural stable softmax,
    plus negative controls (omitted normalization and FP16 max-shift vs no-max isolation).

Runs on CPU with Python's standard library only. V3.6 left V3.12 (#260) GPU agreement
scope per owner decision 2026-12-13; this file provides CPU numerical cross-checks
alongside the Lean 4 cross-frontend equivalence proofs.
"""

from __future__ import annotations

import math
from typing import Sequence

LOG2E: float = 1.0 / math.log(2.0)
FP16_MAX: float = 65504.0


def _check_gemm_tiling(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
    bm: int,
    bn: int,
    bk: int,
) -> tuple[int, int, int]:
    M = len(A)
    if M == 0:
        raise ValueError("M must be positive")
    K = len(A[0])
    if K == 0 or len(B) != K:
        raise ValueError("K must be positive and match len(B)")
    N = len(B[0])
    if N == 0:
        raise ValueError("N must be positive")
    if bm <= 0 or bn <= 0 or bk <= 0:
        raise ValueError("tile dimensions must be positive")
    if M % bm != 0 or N % bn != 0 or K % bk != 0:
        raise ValueError("tile dimensions must divide (M, N, K)")
    return M, N, K


def triton_gemm_ref(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
    bm: int,
    bn: int,
    bk: int,
) -> list[list[float]]:
    """Reference for `tritonGemmKernel`: 2D grid `(N // bn, M // bm)`, K-tile `tl.dot`."""
    M, N, K = _check_gemm_tiling(A, B, bm, bn, bk)
    C = [[0.0 for _ in range(N)] for _ in range(M)]
    num_k_tiles = K // bk
    for pid_n in range(N // bn):
        for pid_m in range(M // bm):
            acc = [[0.0 for _ in range(bn)] for _ in range(bm)]
            for kt in range(num_k_tiles):
                for mi in range(bm):
                    r = pid_m * bm + mi
                    for ni in range(bn):
                        c = pid_n * bn + ni
                        dot_tile = 0.0
                        for ki in range(bk):
                            k = kt * bk + ki
                            dot_tile += A[r][k] * B[k][c]
                        acc[mi][ni] += dot_tile
            for mi in range(bm):
                for ni in range(bn):
                    C[pid_m * bm + mi][pid_n * bn + ni] = acc[mi][ni]
    return C


def tilelang_gemm_ref(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
    block_m: int,
    block_n: int,
    block_k: int,
) -> list[list[float]]:
    """Reference for `tilelangGemmTemplate`: shared-staged `T.copy` + `T.gemm` + epilogue copy."""
    M, N, K = _check_gemm_tiling(A, B, block_m, block_n, block_k)
    C = [[0.0 for _ in range(N)] for _ in range(M)]
    num_k_tiles = K // block_k
    for bx in range(N // block_n):
        for by in range(M // block_m):
            c_local = [[0.0 for _ in range(block_n)] for _ in range(block_m)]
            for k in range(num_k_tiles):
                a_shared = [
                    [A[by * block_m + mi][k * block_k + ki] for ki in range(block_k)]
                    for mi in range(block_m)
                ]
                b_shared = [
                    [B[k * block_k + ki][bx * block_n + ni] for ni in range(block_n)]
                    for ki in range(block_k)
                ]
                for mi in range(block_m):
                    for ni in range(block_n):
                        c_local[mi][ni] += sum(
                            a_shared[mi][ki] * b_shared[ki][ni] for ki in range(block_k)
                        )
            for mi in range(block_m):
                for ni in range(block_n):
                    C[by * block_m + mi][bx * block_n + ni] = c_local[mi][ni]
    return C


def triton_gemm_wrong_transpose_ref(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
    bm: int,
    bn: int,
    bk: int,
) -> list[list[float]]:
    """Negative control 1A (`tritonGemmWrongTransKernel`): reads `B[n * K + k]` (transpose bug)."""
    M, N, K = _check_gemm_tiling(A, B, bm, bn, bk)
    flat_b = [v for row in B for v in row]
    C = [[0.0 for _ in range(N)] for _ in range(M)]
    num_k_tiles = K // bk
    for pid_n in range(N // bn):
        for pid_m in range(M // bm):
            acc = [[0.0 for _ in range(bn)] for _ in range(bm)]
            for kt in range(num_k_tiles):
                for mi in range(bm):
                    r = pid_m * bm + mi
                    for ni in range(bn):
                        c = pid_n * bn + ni
                        for ki in range(bk):
                            k = kt * bk + ki
                            acc[mi][ni] += A[r][k] * flat_b[c * K + k]
            for mi in range(bm):
                for ni in range(bn):
                    C[pid_m * bm + mi][pid_n * bn + ni] = acc[mi][ni]
    return C


def triton_gemm_dropped_ktile_ref(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
    bm: int,
    bn: int,
    bk: int,
) -> list[list[float]]:
    """Negative control 1B (`tritonGemmDroppedKTileKernel`): runs only `K // bk - 1` tiles."""
    M, N, K = _check_gemm_tiling(A, B, bm, bn, bk)
    C = [[0.0 for _ in range(N)] for _ in range(M)]
    dropped_tiles = max(0, (K // bk) - 1)
    for pid_n in range(N // bn):
        for pid_m in range(M // bm):
            acc = [[0.0 for _ in range(bn)] for _ in range(bm)]
            for kt in range(dropped_tiles):
                for mi in range(bm):
                    r = pid_m * bm + mi
                    for ni in range(bn):
                        c = pid_n * bn + ni
                        for ki in range(bk):
                            k = kt * bk + ki
                            acc[mi][ni] += A[r][k] * B[k][c]
            for mi in range(bm):
                for ni in range(bn):
                    C[pid_m * bm + mi][pid_n * bn + ni] = acc[mi][ni]
    return C


def tilelang_gemm_swapped_b_offsets_ref(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
    block_m: int,
    block_n: int,
    block_k: int,
) -> list[list[float]]:
    """Negative control 1C (`tilelangGemmSwappedBOffsets`): swaps `B[bx*BN, k*BK]` offsets."""
    M, N, K = _check_gemm_tiling(A, B, block_m, block_n, block_k)
    C = [[0.0 for _ in range(N)] for _ in range(M)]
    num_k_tiles = K // block_k
    for bx in range(N // block_n):
        for by in range(M // block_m):
            c_local = [[0.0 for _ in range(block_n)] for _ in range(block_m)]
            for k in range(num_k_tiles):
                a_shared = [
                    [A[by * block_m + mi][k * block_k + ki] for ki in range(block_k)]
                    for mi in range(block_m)
                ]
                b_shared = [
                    [B[bx * block_n + ki][k * block_k + ni] for ni in range(block_n)]
                    for ki in range(block_k)
                ]
                for mi in range(block_m):
                    for ni in range(block_n):
                        c_local[mi][ni] += sum(
                            a_shared[mi][ki] * b_shared[ki][ni] for ki in range(block_k)
                        )
            for mi in range(block_m):
                for ni in range(block_n):
                    C[by * block_m + mi][bx * block_n + ni] = c_local[mi][ni]
    return C


def triton_softmax_ref(
    X: Sequence[Sequence[float]],
    scale: float = LOG2E,
) -> list[list[float]]:
    """Reference for `tritonSoftmaxKernel`: row-wise `exp2((x - m) * scale) / sum`."""
    out: list[list[float]] = []
    for row in X:
        if not row:
            raise ValueError("softmax row width B must be positive")
        m = max(row)
        e = [math.pow(2.0, (v - m) * scale) for v in row]
        s = sum(e)
        out.append([v / s for v in e])
    return out


def tilelang_softmax_ref(
    X: Sequence[Sequence[float]],
    scale: float = LOG2E,
) -> list[list[float]]:
    """Reference for `tilelangSoftmaxTemplate`: shared-staged max/exp2/sum/div."""
    out: list[list[float]] = []
    for row in X:
        if not row:
            raise ValueError("softmax row width B must be positive")
        x_shared = list(row)
        s_log2e = scale
        m = x_shared[0]
        for v in x_shared[1:]:
            if v > m:
                m = v
        e_frag = [math.pow(2.0, (v - m) * s_log2e) for v in x_shared]
        denom = e_frag[0]
        for v in e_frag[1:]:
            denom += v
        out.append([v / denom for v in e_frag])
    return out


def natural_softmax_ref(X: Sequence[Sequence[float]]) -> list[list[float]]:
    """Exact natural stable softmax matching `SoftmaxStable` (`exp(x - m) / sum`)."""
    out: list[list[float]] = []
    for row in X:
        if not row:
            raise ValueError("softmax row width B must be positive")
        m = max(row)
        e = [math.exp(v - m) for v in row]
        s = sum(e)
        out.append([v / s for v in e])
    return out


def triton_softmax_no_norm_ref(
    X: Sequence[Sequence[float]],
    scale: float = LOG2E,
) -> list[list[float]]:
    """Negative control 2A (`tritonSoftmaxNoNormKernel`): omits division by row sum."""
    out: list[list[float]] = []
    for row in X:
        if not row:
            raise ValueError("softmax row width B must be positive")
        m = max(row)
        out.append([math.pow(2.0, (v - m) * scale) for v in row])
    return out


def _clamp_fp16(x: float, limit: float = FP16_MAX) -> float:
    return max(-limit, min(limit, x))


def triton_softmax_fp16_ref(
    X: Sequence[Sequence[float]],
    scale: float = LOG2E,
    limit: float = FP16_MAX,
) -> list[list[float]]:
    """Stable softmax with FP16 clamping on `exp2((x - m) * scale)` (matching `fp16OverflowModel`)."""
    out: list[list[float]] = []
    for row in X:
        m = max(row)
        e = [_clamp_fp16(math.pow(2.0, (v - m) * scale), limit) for v in row]
        s = sum(e)
        out.append([v / s for v in e])
    return out


def triton_softmax_no_max_fp16_ref(
    X: Sequence[Sequence[float]],
    scale: float = LOG2E,
    limit: float = FP16_MAX,
) -> list[list[float]]:
    """Negative control 2B (`tritonSoftmaxNoMaxFp16Kernel`): unshifted `exp2` clamped at FP16 max."""
    out: list[list[float]] = []
    for row in X:
        e = [_clamp_fp16(math.pow(2.0, v * scale), limit) for v in row]
        s = sum(e)
        out.append([v / s for v in e])
    return out
