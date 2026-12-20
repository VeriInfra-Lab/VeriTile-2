#!/usr/bin/env python3
"""Pure-Python CPU unit tests for TileLang Linear backward (K-N.8, #205).

Runs without CUDA, PyTorch, or TileLang runtime installed. Verifies:
1. Tiled pipelined GEMM & reduction simulations matching `linear_bwd_dx`,
   `linear_bwd_dw`, `linear_bwd_db`, and `linear_bwd_dx_wrong_trans` in `kernels.py`
   against `bench/nanogpt/linear/Spec.lean` (`gradX`, `gradW`, `gradB`, `forward`).
2. Central finite-difference verification of `dX`, `dW`, and `dB` against
   `L(X, W, b) = <dY, X @ W^T + b>` plus bilinear adjoint identities.
3. Agreement with the exact 4x4 concrete witnesses in `Check.lean`.
4. Negative controls:
   - wrong transpose flag (`transpose_B=True` on `linear_bwd_dx`): silent wrong value
     on square tiles (`14 != -1`) and shape rejection on non-square tiles;
   - dropped `transpose_A=True` on `linear_bwd_dw`;
   - `clear=True` on `linear_bwd_db` (retains only the last M-tile: `1 != 4`);
   - `supportConservative` rejecting `rs` with `transpose_A=True`.
5. Source AST correspondence self-test (`check_correspondence.run_self_test()`).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence  # noqa: E402


def spec_forward(
    x: list[list[float]],
    w: list[list[float]],
    bias: list[float] | None = None,
) -> list[list[float]]:
    """Mirror of `VeriTile.NanoGPT.Linear.forward` (`Y = X @ W^T + bias`)."""
    m = len(x)
    n = len(w)
    k = len(w[0]) if n > 0 else 0
    return [
        [
            sum(x[r][kk] * w[o][kk] for kk in range(k))
            + (bias[o] if bias is not None else 0.0)
            for o in range(n)
        ]
        for r in range(m)
    ]


def spec_grad_x(dy: list[list[float]], w: list[list[float]]) -> list[list[float]]:
    """Mirror of `VeriTile.NanoGPT.Linear.gradX` (`dX = dY @ W`)."""
    m = len(dy)
    n = len(w)
    k = len(w[0]) if n > 0 else 0
    return [
        [sum(dy[r][o] * w[o][i] for o in range(n)) for i in range(k)]
        for r in range(m)
    ]


def spec_grad_w(dy: list[list[float]], x: list[list[float]]) -> list[list[float]]:
    """Mirror of `VeriTile.NanoGPT.Linear.gradW` (`dW = dY^T @ X`)."""
    m = len(dy)
    n = len(dy[0]) if m > 0 else 0
    k = len(x[0]) if m > 0 else 0
    return [
        [sum(dy[r][o] * x[r][i] for r in range(m)) for i in range(k)]
        for o in range(n)
    ]


def spec_grad_b(dy: list[list[float]]) -> list[float]:
    """Mirror of `VeriTile.NanoGPT.Linear.gradB` (`dB[o] = sum_r dY[r, o]`)."""
    m = len(dy)
    n = len(dy[0]) if m > 0 else 0
    return [sum(dy[r][o] for r in range(m)) for o in range(n)]


def support_conservative(space_a: str, space_b: str, trans_a: bool) -> bool:
    """Mirror of `VeriTile.TileLang.Ops.supportConservative`."""
    return (space_a == "shared" and space_b == "shared") or (
        space_a == "fragment" and space_b == "shared" and not trans_a
    )


def tiled_bwd_dx_ref(
    dy: list[list[float]],
    w: list[list[float]],
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    trans_b: bool = False,
) -> list[list[float]]:
    """Simulates `linear_bwd_dx` (or `linear_bwd_dx_wrong_trans` when `trans_b=True`)."""
    m, n, k = len(dy), len(w), len(w[0])
    assert m % block_m == 0 and n % block_n == 0 and k % block_k == 0
    assert support_conservative("shared", "shared", trans_a=False)
    if trans_b and block_n != block_k:
        raise ValueError(f"gemmDims? shape mismatch with transpose_B=True: block_N={block_n} != block_K={block_k}")

    ring_depth = 1 if num_stages <= 1 else num_stages
    dx = [[0.0 for _ in range(k)] for _ in range(m)]
    for bx in range(k // block_k):
        for by in range(m // block_m):
            c_local = [[0.0 for _ in range(block_k)] for _ in range(block_m)]
            a_ring = [[[0.0] * block_n for _ in range(block_m)] for _ in range(ring_depth)]
            b_ring = [[[0.0] * block_k for _ in range(block_n)] for _ in range(ring_depth)]
            for ko in range(n // block_n):
                slot = 0 if num_stages <= 1 else ko % num_stages
                for lm in range(block_m):
                    for ln in range(block_n):
                        a_ring[slot][lm][ln] = dy[by * block_m + lm][ko * block_n + ln]
                for ln in range(block_n):
                    for lk in range(block_k):
                        b_ring[slot][ln][lk] = w[ko * block_n + ln][bx * block_k + lk]
                for lm in range(block_m):
                    for lk in range(block_k):
                        if not trans_b:
                            c_local[lm][lk] += sum(
                                a_ring[slot][lm][ln] * b_ring[slot][ln][lk]
                                for ln in range(block_n)
                            )
                        else:
                            # transpose_B=True reads B_shared[lk, ln] instead of B_shared[ln, lk]
                            c_local[lm][lk] += sum(
                                a_ring[slot][lm][ln] * b_ring[slot][lk][ln]
                                for ln in range(block_n)
                            )
            for lm in range(block_m):
                for lk in range(block_k):
                    dx[by * block_m + lm][bx * block_k + lk] = c_local[lm][lk]
    return dx


def tiled_bwd_dw_ref(
    dy: list[list[float]],
    x: list[list[float]],
    block_m: int,
    block_n: int,
    block_k: int,
    num_stages: int,
    trans_a: bool = True,
) -> list[list[float]]:
    """Simulates `linear_bwd_dw` (or `dwNoTransKernel` when `trans_a=False`)."""
    m, n, k = len(dy), len(dy[0]), len(x[0])
    assert m % block_m == 0 and n % block_n == 0 and k % block_k == 0
    assert support_conservative("shared", "shared", trans_a=trans_a)
    if not trans_a and block_m != block_n:
        raise ValueError(f"gemmDims? shape mismatch with transpose_A=False: block_M={block_m} != block_N={block_n}")

    ring_depth = 1 if num_stages <= 1 else num_stages
    dw = [[0.0 for _ in range(k)] for _ in range(n)]
    for bx in range(k // block_k):
        for by in range(n // block_n):
            c_local = [[0.0 for _ in range(block_k)] for _ in range(block_n)]
            a_ring = [[[0.0] * block_n for _ in range(block_m)] for _ in range(ring_depth)]
            b_ring = [[[0.0] * block_k for _ in range(block_m)] for _ in range(ring_depth)]
            for km in range(m // block_m):
                slot = 0 if num_stages <= 1 else km % num_stages
                for lm in range(block_m):
                    for ln in range(block_n):
                        a_ring[slot][lm][ln] = dy[km * block_m + lm][by * block_n + ln]
                for lm in range(block_m):
                    for lk in range(block_k):
                        b_ring[slot][lm][lk] = x[km * block_m + lm][bx * block_k + lk]
                for ln in range(block_n):
                    for lk in range(block_k):
                        if trans_a:
                            c_local[ln][lk] += sum(
                                a_ring[slot][lm][ln] * b_ring[slot][lm][lk]
                                for lm in range(block_m)
                            )
                        else:
                            c_local[ln][lk] += sum(
                                a_ring[slot][ln][lm] * b_ring[slot][lm][lk]
                                for lm in range(block_m)
                            )
            for ln in range(block_n):
                for lk in range(block_k):
                    dw[by * block_n + ln][bx * block_k + lk] = c_local[ln][lk]
    return dw


def tiled_bwd_db_ref(
    dy: list[list[float]],
    block_m: int,
    block_n: int,
    clear_flag: bool = False,
) -> list[float]:
    """Simulates `linear_bwd_db` (or `dbClearTrueKernel` when `clear_flag=True`)."""
    m, n = len(dy), len(dy[0])
    assert m % block_m == 0 and n % block_n == 0
    db = [0.0 for _ in range(n)]
    for bx in range(n // block_n):
        db_local = [0.0 for _ in range(block_n)]
        for km in range(m // block_m):
            dy_shared = [
                [dy[km * block_m + lm][bx * block_n + ln] for ln in range(block_n)]
                for lm in range(block_m)
            ]
            for ln in range(block_n):
                tile_sum = sum(dy_shared[lm][ln] for lm in range(block_m))
                db_local[ln] = tile_sum if clear_flag else (db_local[ln] + tile_sum)
        for ln in range(block_n):
            db[bx * block_n + ln] = db_local[ln]
    return db


def inner_prod(a: list[list[float]], b: list[list[float]]) -> float:
    return sum(a[r][c] * b[r][c] for r in range(len(a)) for c in range(len(a[0])))


class LinearTileLangBackwardTests(unittest.TestCase):
    def test_check_correspondence_self_test(self) -> None:
        check_correspondence.run_self_test()

    def test_support_conservative_explains_dw_ss(self) -> None:
        self.assertTrue(support_conservative("shared", "shared", True))
        self.assertTrue(support_conservative("shared", "shared", False))
        self.assertTrue(support_conservative("fragment", "shared", False))
        self.assertFalse(support_conservative("fragment", "shared", True))
        self.assertFalse(support_conservative("shared", "fragment", False))
        self.assertFalse(support_conservative("fragment", "fragment", False))

    def test_exact_check_lean_4x4_witnesses(self) -> None:
        dy4 = [
            [1.0, 2.0, -1.0, 3.0],
            [2.0, -1.0, 4.0, 1.0],
            [-2.0, 0.0, 3.0, 2.0],
            [3.0, 1.0, 0.0, -2.0],
        ]
        w4 = [
            [2.0, 5.0, 1.0, 0.0],
            [-1.0, 3.0, 2.0, -2.0],
            [1.0, 1.0, 2.0, 3.0],
            [0.0, -2.0, 1.0, 4.0],
        ]
        x4 = [
            [1.0, 0.0, 2.0, -1.0],
            [3.0, 1.0, -1.0, 2.0],
            [0.0, 2.0, 1.0, 1.0],
            [-1.0, 3.0, 0.0, 2.0],
        ]

        ref_dx = spec_grad_x(dy4, w4)
        ref_dw = spec_grad_w(dy4, x4)
        ref_db = spec_grad_b(dy4)

        self.assertEqual(ref_dx[0][0], -1.0)
        self.assertEqual(ref_dx[0][1], 4.0)
        self.assertEqual(ref_dx[3][3], -10.0)
        self.assertEqual(ref_dw[0][0], 4.0)
        self.assertEqual(ref_dw[1][1], 2.0)
        self.assertEqual(ref_dw[3][3], -3.0)
        self.assertEqual(ref_db, [4.0, 2.0, 6.0, 4.0])

        for num_stages in (0, 1, 2, 3, 5):
            for bm, bn, bk in ((2, 2, 2), (1, 2, 4), (4, 1, 2), (2, 4, 1)):
                got_dx = tiled_bwd_dx_ref(dy4, w4, bm, bn, bk, num_stages)
                got_dw = tiled_bwd_dw_ref(dy4, x4, bm, bn, bk, num_stages)
                got_db = tiled_bwd_db_ref(dy4, bm, bn)
                for r in range(4):
                    for i in range(4):
                        self.assertAlmostEqual(got_dx[r][i], ref_dx[r][i], places=12)
                for o in range(4):
                    self.assertAlmostEqual(got_db[o], ref_db[o], places=12)
                    for i in range(4):
                        self.assertAlmostEqual(got_dw[o][i], ref_dw[o][i], places=12)

        # Required wrong-transpose negative control matches Check.lean: 14 != -1
        got_dx_wrong = tiled_bwd_dx_ref(dy4, w4, 2, 2, 2, 3, trans_b=True)
        self.assertEqual(got_dx_wrong[0][0], 14.0)
        self.assertNotEqual(got_dx_wrong[0][0], ref_dx[0][0])

        # db clear=True negative control matches Check.lean: 1 != 4
        got_db_clear = tiled_bwd_db_ref(dy4, 2, 2, clear_flag=True)
        self.assertEqual(got_db_clear[0], 1.0)
        self.assertNotEqual(got_db_clear[0], ref_db[0])

    def test_rectangular_shapes_finite_differences_and_adjoints(self) -> None:
        m, n, k = 6, 8, 12
        x = [[math.sin(0.31 * r + 0.17 * i) for i in range(k)] for r in range(m)]
        w = [[math.cos(0.23 * o - 0.13 * i) for i in range(k)] for o in range(n)]
        bias = [0.15 * o - 0.4 for o in range(n)]
        dy = [[math.sin(0.19 * r - 0.29 * o) for o in range(n)] for r in range(m)]

        got_dx = tiled_bwd_dx_ref(dy, w, block_m=3, block_n=4, block_k=4, num_stages=3)
        got_dw = tiled_bwd_dw_ref(dy, x, block_m=3, block_n=4, block_k=4, num_stages=3)
        got_db = tiled_bwd_db_ref(dy, block_m=3, block_n=4)

        def loss(xm: list[list[float]], wm: list[list[float]], bv: list[float]) -> float:
            return inner_prod(dy, spec_forward(xm, wm, bv))

        eps = 1e-6
        # Central finite differences for dX
        for r in range(m):
            for i in range(k):
                xp = [row[:] for row in x]
                xm_ = [row[:] for row in x]
                xp[r][i] += eps
                xm_[r][i] -= eps
                fd = (loss(xp, w, bias) - loss(xm_, w, bias)) / (2.0 * eps)
                self.assertAlmostEqual(got_dx[r][i], fd, places=7)

        # Central finite differences for dW
        for o in range(n):
            for i in range(k):
                wp = [row[:] for row in w]
                wm_ = [row[:] for row in w]
                wp[o][i] += eps
                wm_[o][i] -= eps
                fd = (loss(x, wp, bias) - loss(x, wm_, bias)) / (2.0 * eps)
                self.assertAlmostEqual(got_dw[o][i], fd, places=7)

        # Central finite differences for dB
        for o in range(n):
            bp = bias[:]
            bm_ = bias[:]
            bp[o] += eps
            bm_[o] -= eps
            fd = (loss(x, w, bp) - loss(x, w, bm_)) / (2.0 * eps)
            self.assertAlmostEqual(got_db[o], fd, places=7)

        # Bilinear adjoint identities
        dx_pert = [[math.cos(0.41 * r + 0.07 * i) for i in range(k)] for r in range(m)]
        dw_pert = [[math.sin(0.11 * o + 0.37 * i) for i in range(k)] for o in range(n)]
        self.assertAlmostEqual(
            inner_prod(dy, spec_forward(dx_pert, w, None)),
            inner_prod(got_dx, dx_pert),
            places=12,
        )
        self.assertAlmostEqual(
            inner_prod(dy, spec_forward(x, dw_pert, None)),
            inner_prod(got_dw, dw_pert),
            places=12,
        )

    def test_nonsquare_wrong_transpose_rejected(self) -> None:
        dy = [[1.0] * 4 for _ in range(4)]
        w = [[1.0] * 8 for _ in range(4)]
        with self.assertRaises(ValueError):
            tiled_bwd_dx_ref(dy, w, block_m=2, block_n=2, block_k=4, num_stages=3, trans_b=True)

        dy2 = [[1.0] * 8 for _ in range(4)]
        x2 = [[1.0] * 4 for _ in range(4)]
        with self.assertRaises(ValueError):
            tiled_bwd_dw_ref(dy2, x2, block_m=2, block_n=4, block_k=2, num_stages=3, trans_a=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
