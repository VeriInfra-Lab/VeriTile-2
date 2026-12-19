#!/usr/bin/env python3
"""Pure-Python CPU unit tests for TileLang LayerNorm forward and backward (K-N.5, #202).

Runs without CUDA, PyTorch, or TileLang runtime installed. Verifies:
1. Reference implementation matching the exact structure of the five TileLang kernels
   in `kernels.py` (population variance with `epsilon = 1.0e-5`, optional bias,
   saved `mean` and `rstd`, `dx`, `dgamma`, and optional `dbeta`).
2. Finite-difference gradient checks against central differences for `dx`, `dgamma`,
   and `dbeta` on non-symmetric multi-row inputs (including GPT-2 `N = 768` width).
3. Negative controls:
   - dropping the mean-gradient term in `dx` fails on constant 1-feature input,
   - passing stale `rstd = 0` produces zero `dx` instead of the true gradient,
   - using Bessel `N - 1` sample variance disagrees with nanoGPT population variance `N`.
"""
from __future__ import annotations

import math
import unittest

EPSILON = 1.0e-5


def forward_ref(
    x: list[list[float]],
    w: list[float],
    b: list[float] | None = None,
) -> tuple[list[list[float]], list[float], list[float]]:
    """Reference semantics of `layernorm_forward_bias` / `layernorm_forward_nobias`."""
    m = len(x)
    n = len(w)
    y: list[list[float]] = []
    means: list[float] = []
    rstds: list[float] = []
    for row in range(m):
        x_frag = list(x[row])
        assert len(x_frag) == n
        sum_x = sum(x_frag)
        mu = sum_x / n
        means.append(mu)
        diff_sq = [(x_frag[j] - mu) * (x_frag[j] - mu) for j in range(n)]
        sum_sq = sum(diff_sq)
        var = sum_sq / n
        rstd = 1.0 / ((var + EPSILON) ** 0.5)
        rstds.append(rstd)
        if b is not None:
            y_row = [(x_frag[j] - mu) * rstd * w[j] + b[j] for j in range(n)]
        else:
            y_row = [(x_frag[j] - mu) * rstd * w[j] for j in range(n)]
        y.append(y_row)
    return y, means, rstds


def backward_x_ref(
    dy: list[list[float]],
    x: list[list[float]],
    w: list[float],
    means: list[float],
    rstds: list[float],
) -> list[list[float]]:
    """Reference semantics of `layernorm_backward_x`."""
    m = len(x)
    n = len(w)
    dx: list[list[float]] = []
    for row in range(m):
        mu = means[row]
        rstd = rstds[row]
        z_frag = [(x[row][j] - mu) * rstd for j in range(n)]
        g_frag = [dy[row][j] * w[j] for j in range(n)]
        gz_frag = [g_frag[j] * z_frag[j] for j in range(n)]
        mean_g = sum(g_frag) / n
        mean_gz = sum(gz_frag) / n
        dx.append([(g_frag[j] - mean_g - z_frag[j] * mean_gz) * rstd for j in range(n)])
    return dx


def backward_affine_ref(
    dy: list[list[float]],
    x: list[list[float]],
    means: list[float],
    rstds: list[float],
    has_bias: bool,
) -> tuple[list[float], list[float] | None]:
    """Reference semantics of `layernorm_backward_affine_bias` / `_nobias`."""
    m = len(x)
    n = len(x[0])
    dw: list[float] = []
    db: list[float] | None = [] if has_bias else None
    for col in range(n):
        dw_terms = [dy[r][col] * ((x[r][col] - means[r]) * rstds[r]) for r in range(m)]
        dw.append(sum(dw_terms))
        if has_bias and db is not None:
            db.append(sum(dy[r][col] for r in range(m)))
    return dw, db


class LayerNormTileLangRefTests(unittest.TestCase):
    def test_forward_bias_and_nobias_exact_small(self) -> None:
        # Row 0: [-1, 1] -> mean 0, var 1, rstd = 1/sqrt(1 + 1e-5)
        # Row 1: [1, 3]  -> mean 2, var 1, rstd = 1/sqrt(1 + 1e-5)
        x = [[-1.0, 1.0], [1.0, 3.0]]
        w = [2.0, -0.5]
        b = [0.25, 1.5]
        expected_rstd = 1.0 / math.sqrt(1.0 + EPSILON)

        y_b, mean_b, rstd_b = forward_ref(x, w, b)
        y_nb, mean_nb, rstd_nb = forward_ref(x, w, None)

        self.assertEqual(mean_b, [0.0, 2.0])
        self.assertEqual(mean_nb, [0.0, 2.0])
        for r in range(2):
            self.assertAlmostEqual(rstd_b[r], expected_rstd, places=14)
            self.assertAlmostEqual(rstd_nb[r], expected_rstd, places=14)
            for j in range(2):
                self.assertAlmostEqual(y_b[r][j] - y_nb[r][j], b[j], places=14)

    def test_backward_matches_finite_differences(self) -> None:
        x = [[0.5, -1.25, 2.0, 0.75], [-0.3, 1.4, -0.8, 3.1], [2.2, 2.1, -1.5, 0.4]]
        w = [1.2, -0.7, 0.5, 2.3]
        b = [0.1, -0.4, 0.8, -1.1]
        dy = [[0.3, -0.9, 1.1, 0.2], [-1.2, 0.4, 0.7, -0.5], [0.6, 0.8, -0.3, 1.5]]
        eps_fd = 1e-6

        def loss(x_in, w_in, b_in):
            y_out, _, _ = forward_ref(x_in, w_in, b_in)
            return sum(dy[r][j] * y_out[r][j] for r in range(len(x_in)) for j in range(len(w_in)))

        for has_bias in (True, False):
            b_cur = b if has_bias else None
            _, means, rstds = forward_ref(x, w, b_cur)
            dx = backward_x_ref(dy, x, w, means, rstds)
            dw, db = backward_affine_ref(dy, x, means, rstds, has_bias=has_bias)

            # Check dx
            for r in range(len(x)):
                for j in range(len(w)):
                    xp = [row[:] for row in x]
                    xm = [row[:] for row in x]
                    xp[r][j] += eps_fd
                    xm[r][j] -= eps_fd
                    num = (loss(xp, w, b_cur) - loss(xm, w, b_cur)) / (2 * eps_fd)
                    self.assertAlmostEqual(dx[r][j], num, places=6)

            # Check dw
            for j in range(len(w)):
                wp = w[:]
                wm = w[:]
                wp[j] += eps_fd
                wm[j] -= eps_fd
                num = (loss(x, wp, b_cur) - loss(x, wm, b_cur)) / (2 * eps_fd)
                self.assertAlmostEqual(dw[j], num, places=6)

            # Check db
            if has_bias:
                assert db is not None
                for j in range(len(w)):
                    bp = b[:]
                    bm = b[:]
                    bp[j] += eps_fd
                    bm[j] -= eps_fd
                    num = (loss(x, w, bp) - loss(x, w, bm)) / (2 * eps_fd)
                    self.assertAlmostEqual(db[j], num, places=6)
            else:
                self.assertIsNone(db)

    def test_gpt2_width_768_invariants(self) -> None:
        # GPT-2 small hidden dimension N = 768: normalized output has mean 0 and
        # dx on uniform weight w=1 sums to 0 per row.
        n = 768
        x = [[math.sin(0.1 * j + r) for j in range(n)] for r in range(2)]
        w = [1.0] * n
        dy = [[math.cos(0.07 * j - r) for j in range(n)] for r in range(2)]
        y, means, rstds = forward_ref(x, w, None)
        dx = backward_x_ref(dy, x, w, means, rstds)
        for r in range(2):
            self.assertAlmostEqual(sum(y[r]) / n, 0.0, places=12)
            self.assertAlmostEqual(sum(dx[r]), 0.0, places=10)

    def test_negative_controls(self) -> None:
        # 1. Dropping the mean gradient term in dx disagrees on constant 1-feature row.
        x = [[0.0]]
        w = [1.0]
        dy = [[1.0]]
        _, means, rstds = forward_ref(x, w, None)
        dx = backward_x_ref(dy, x, w, means, rstds)
        self.assertAlmostEqual(dx[0][0], 0.0, places=14)
        wrong_dx_no_mean = (1.0 - 0.0) * rstds[0]
        self.assertGreater(abs(wrong_dx_no_mean - dx[0][0]), 100.0)

        # 2. Stale rstd = 0 produces dx = 0 on non-degenerate row where true dx != 0.
        x3 = [[-1.0, 0.0, 1.0]]
        w3 = [1.0, 2.0, 1.0]
        dy3 = [[0.0, 2.0, 0.0]]
        _, m3, r3 = forward_ref(x3, w3, None)
        dx_true = backward_x_ref(dy3, x3, w3, m3, r3)
        dx_stale = backward_x_ref(dy3, x3, w3, m3, [0.0])
        self.assertGreater(dx_true[0][1], 3.0)
        self.assertEqual(dx_stale[0][1], 0.0)

        # 3. Sample variance (N - 1) disagrees with nanoGPT population variance (N).
        x2 = [[-1.0, 1.0]]
        _, _, r_pop = forward_ref(x2, [1.0, 1.0], None)
        var_bessel = 2.0 / (2 - 1)
        r_bessel = 1.0 / math.sqrt(var_bessel + EPSILON)
        self.assertGreater(abs(r_pop[0] - r_bessel), 0.25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
