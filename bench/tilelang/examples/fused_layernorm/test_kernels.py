#!/usr/bin/env python3
"""Pure-Python CPU unit tests for TileLang FusedLayerNorm (#2585)."""
from __future__ import annotations

import unittest

from kernels import (
    run_fused_layernorm_ref,
    run_layernorm_no_beta_ref,
    run_two_pass_layernorm_ref,
)


class FusedLayerNormRefTests(unittest.TestCase):
    def test_exact_concrete_witnesses(self) -> None:
        rows = [[-1.0, 1.0], [3.0, 1.0]]
        gamma = [2.0, 4.0]
        beta = [5.0, -1.0]
        eps = 3.0
        two_pass = run_two_pass_layernorm_ref(rows, gamma, beta, eps)
        fused = run_fused_layernorm_ref(rows, gamma, beta, eps)

        expected = [[4.0, 1.0], [6.0, -3.0]]
        for r in range(2):
            for j in range(2):
                self.assertAlmostEqual(two_pass[r][j], expected[r][j], places=14)
                self.assertAlmostEqual(fused[r][j], expected[r][j], places=14)

    def test_multi_row_agreement(self) -> None:
        rows = [
            [1.0, 3.0, 5.0, 7.0],
            [-2.5, 0.5, 4.25, 1.75],
            [10.0, 10.0, 10.0, 10.0],
        ]
        gamma = [0.5, -1.25, 2.0, 0.75]
        beta = [0.1, -0.2, 0.3, -0.4]
        eps = 1.0e-5
        two_pass = run_two_pass_layernorm_ref(rows, gamma, beta, eps)
        fused = run_fused_layernorm_ref(rows, gamma, beta, eps)
        for r in range(len(rows)):
            for j in range(len(gamma)):
                self.assertAlmostEqual(two_pass[r][j], fused[r][j], places=12)

    def test_no_beta_negative_control(self) -> None:
        rows = [[-1.0, 1.0], [3.0, 1.0]]
        gamma = [2.0, 4.0]
        beta = [5.0, -1.0]
        eps = 3.0
        full = run_two_pass_layernorm_ref(rows, gamma, beta, eps)
        no_beta = run_layernorm_no_beta_ref(rows, gamma, eps)
        self.assertAlmostEqual(no_beta[0][0], -1.0, places=14)
        self.assertAlmostEqual(full[0][0] - no_beta[0][0], beta[0], places=14)
        self.assertAlmostEqual(full[0][1] - no_beta[0][1], beta[1], places=14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
