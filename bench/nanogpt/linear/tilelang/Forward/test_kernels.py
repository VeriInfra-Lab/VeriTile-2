#!/usr/bin/env python3
"""Pure-Python CPU unit tests for TileLang Linear forward (K-N.7, #204).

Runs without CUDA, PyTorch, or TileLang runtime installed. Verifies:
1. Tiled pipelined GEMM reference matching `linear_forward_nobias`,
   `linear_forward_bias`, and `linear_forward_rs_nobias` in `kernels.py` against
   the mathematical specification `Y[r, o] = sum_k X[r, k] * W[o, k] + bias[o]`
   (`bench/nanogpt/linear/Spec.lean`).
2. Agreement across diverse block sizes `(block_M, block_N, block_K)`, grid sizes,
   and `num_stages` values (`0, 1, 2, 3, 5`), including non-square matrices and
   multi-K-tile accumulation.
3. Conservative GEMM support predicate check: only `ss` and `rs` (`transpose_A=False`)
   are admitted; `sr`, `rr`, and `rs` with `transpose_A=True` are rejected.
4. Negative controls:
   - dropping bias disagrees with biased `Spec.forward`,
   - truncating the K-tile loop disagrees with `Spec.forward`,
   - omitting `transpose_B=True` (`X @ W` vs `X @ W^T`) disagrees on non-symmetric `W`.
"""
from __future__ import annotations

import math
import unittest


def spec_forward(
    x: list[list[float]],
    w: list[list[float]],
    bias: list[float] | None = None,
) -> list[list[float]]:
    """Direct specification matching `VeriTile.NanoGPT.Linear.forward`."""
    m = len(x)
    n = len(w)
    k = len(w[0]) if n > 0 else 0
    out: list[list[float]] = []
    for r in range(m):
        assert len(x[r]) == k
        row: list[float] = []
        for o in range(n):
            dot = sum(x[r][kk] * w[o][kk] for kk in range(k))
            b = bias[o] if bias is not None else 0.0
            row.append(dot + b)
        out.append(row)
    return out


def support_conservative(space_a: str, space_b: str, trans_a: bool) -> bool:
    """Mirror of `VeriTile.TileLang.Ops.supportConservative`."""
    return (space_a == "shared" and space_b == "shared") or (
        space_a == "fragment" and space_b == "shared" and not trans_a
    )


def tiled_linear_forward_ref(
    x: list[list[float]],
    w: list[list[float]],
    bias: list[float] | None,
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    mode: str = "ss",
    trans_b: bool = True,
    k_tiles_override: int | None = None,
) -> list[list[float]]:
    """Simulates multi-CTA tiled Linear forward with multi-stage shared ring buffers."""
    m = len(x)
    n = len(w)
    k = len(w[0])
    assert m % block_m == 0 and n % block_n == 0 and k % block_k == 0
    space_a = "shared" if mode == "ss" else "fragment"
    space_b = "shared"
    assert support_conservative(space_a, space_b, trans_a=False)

    grid_m = m // block_m
    grid_n = n // block_n
    num_k_tiles = (k // block_k) if k_tiles_override is None else k_tiles_override
    ring_depth = 1 if num_stages <= 1 else num_stages

    y = [[0.0 for _ in range(n)] for _ in range(m)]
    for bx in range(grid_n):
        for by in range(grid_m):
            c_local = [[0.0 for _ in range(block_n)] for _ in range(block_m)]
            a_ring = [
                [[0.0 for _ in range(block_k)] for _ in range(block_m)]
                for _ in range(ring_depth)
            ]
            b_ring = [
                [[0.0 for _ in range(block_k)] for _ in range(block_n)]
                for _ in range(ring_depth)
            ]
            for kt in range(num_k_tiles):
                slot = 0 if num_stages <= 1 else kt % num_stages
                for lm in range(block_m):
                    for lk in range(block_k):
                        a_ring[slot][lm][lk] = x[by * block_m + lm][kt * block_k + lk]
                for ln in range(block_n):
                    for lk in range(block_k):
                        if trans_b:
                            b_ring[slot][ln][lk] = w[bx * block_n + ln][kt * block_k + lk]
                        else:
                            b_ring[slot][ln][lk] = w[kt * block_k + lk][bx * block_n + ln]
                for lm in range(block_m):
                    for ln in range(block_n):
                        dot = sum(
                            a_ring[slot][lm][lk] * b_ring[slot][ln][lk]
                            for lk in range(block_k)
                        )
                        c_local[lm][ln] += dot
            if bias is not None:
                for lm in range(block_m):
                    for ln in range(block_n):
                        c_local[lm][ln] += bias[bx * block_n + ln]
            for lm in range(block_m):
                for ln in range(block_n):
                    y[by * block_m + lm][bx * block_n + ln] = c_local[lm][ln]
    return y


class LinearTileLangForwardTests(unittest.TestCase):
    def test_support_conservative_matrix(self) -> None:
        self.assertTrue(support_conservative("shared", "shared", False))
        self.assertTrue(support_conservative("shared", "shared", True))
        self.assertTrue(support_conservative("fragment", "shared", False))
        self.assertFalse(support_conservative("shared", "fragment", False))
        self.assertFalse(support_conservative("shared", "fragment", True))
        self.assertFalse(support_conservative("fragment", "fragment", False))
        self.assertFalse(support_conservative("fragment", "fragment", True))
        self.assertFalse(support_conservative("fragment", "shared", True))

    def test_exact_small_witness_with_and_without_bias(self) -> None:
        x = [
            [1.0, 2.0, -1.0, 3.0],
            [0.5, -1.5, 2.0, 1.0],
            [-2.0, 0.0, 1.5, 0.5],
            [3.0, 1.0, 0.0, -2.0],
        ]
        w = [
            [2.0, -1.0, 0.5, 1.0],
            [-0.5, 3.0, 1.0, -2.0],
            [1.0, 1.0, 2.0, 0.5],
            [0.0, -2.0, 1.5, 3.0],
        ]
        bias = [0.25, -1.5, 2.0, 0.75]

        ref_bias = spec_forward(x, w, bias)
        ref_nobias = spec_forward(x, w, None)

        for num_stages in (0, 1, 2, 3, 5):
            for bm, bn, bk in ((2, 2, 2), (1, 2, 4), (4, 1, 1), (2, 4, 2)):
                out_b = tiled_linear_forward_ref(x, w, bias, bm, bn, bk, num_stages, mode="ss")
                out_nb = tiled_linear_forward_ref(x, w, None, bm, bn, bk, num_stages, mode="ss")
                out_rs = tiled_linear_forward_ref(x, w, None, bm, bn, bk, 0, mode="rs")
                for r in range(4):
                    for o in range(4):
                        self.assertAlmostEqual(out_b[r][o], ref_bias[r][o], places=12)
                        self.assertAlmostEqual(out_nb[r][o], ref_nobias[r][o], places=12)
                        self.assertAlmostEqual(out_rs[r][o], ref_nobias[r][o], places=12)
                        self.assertAlmostEqual(out_b[r][o] - out_nb[r][o], bias[o], places=12)

    def test_rectangular_nanogpt_mlp_projection_shape(self) -> None:
        # Scaled nanoGPT c_fc / c_proj aspect ratio (M=6, K=12, N=8)
        m, k, n = 6, 12, 8
        x = [[math.sin(0.3 * r + 0.17 * kk) for kk in range(k)] for r in range(m)]
        w = [[math.cos(0.23 * o - 0.11 * kk) for kk in range(k)] for o in range(n)]
        bias = [0.1 * o - 0.35 for o in range(n)]
        ref = spec_forward(x, w, bias)
        got = tiled_linear_forward_ref(x, w, bias, block_m=3, block_n=4, block_k=4, num_stages=3)
        for r in range(m):
            for o in range(n):
                self.assertAlmostEqual(got[r][o], ref[r][o], places=12)

    def test_negative_controls(self) -> None:
        x = [[1.0, 2.0, 3.0, 4.0], [2.0, -1.0, 0.5, 1.5]]
        w = [[1.0, 0.0, 2.0, 1.0], [0.0, 3.0, -1.0, 2.0]]
        bias = [5.0, -3.0]

        ref_bias = spec_forward(x, w, bias)
        ref_nobias = spec_forward(x, w, None)

        # 1. Omitting bias disagrees with biased spec
        got_nobias = tiled_linear_forward_ref(x, w, None, 2, 2, 2, 3)
        self.assertNotAlmostEqual(got_nobias[0][0], ref_bias[0][0], places=6)

        # 2. Truncating K-tile loop (1 tile instead of 2) disagrees with spec
        got_trunc = tiled_linear_forward_ref(x, w, None, 2, 2, 2, 3, k_tiles_override=1)
        self.assertNotAlmostEqual(got_trunc[0][0], ref_nobias[0][0], places=6)

        # 3. Un-transposed W (X @ W instead of X @ W^T) disagrees on non-symmetric square W
        x_sq = [[1.0, 2.0], [3.0, 4.0]]
        w_sq = [[1.0, 5.0], [0.0, 1.0]]
        ref_t = spec_forward(x_sq, w_sq, None)
        got_not = tiled_linear_forward_ref(x_sq, w_sq, None, 2, 2, 2, 0, trans_b=False)
        self.assertNotAlmostEqual(got_not[0][0], ref_t[0][0], places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
