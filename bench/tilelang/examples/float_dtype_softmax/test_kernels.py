#!/usr/bin/env python3
"""Pure-Python CPU unit tests for TileLang FloatDTypeSoftmax (#2585)."""
from __future__ import annotations

import math
import unittest

from kernels import (
    run_reciprocal_softmax_ref,
    run_stable_softmax_ref,
    run_unnormalized_softmax_ref,
)


class FloatDTypeSoftmaxRefTests(unittest.TestCase):
    def test_exact_concrete_witnesses(self) -> None:
        rows = [[0.0, 0.0], [0.0, math.log(3.0)]]
        stable = run_stable_softmax_ref(rows)
        recip = run_reciprocal_softmax_ref(rows)

        expected = [[0.5, 0.5], [0.25, 0.75]]
        for r in range(2):
            for j in range(2):
                self.assertAlmostEqual(stable[r][j], expected[r][j], places=14)
                self.assertAlmostEqual(recip[r][j], expected[r][j], places=14)

    def test_multi_row_shift_invariance_and_agreement(self) -> None:
        rows = [
            [-100.0, -99.5, -101.25, -98.0],
            [1000.0, 1001.0, 1002.0, 999.0],
            [0.3, -0.7, 2.1, 1.4],
        ]
        stable = run_stable_softmax_ref(rows)
        recip = run_reciprocal_softmax_ref(rows)
        for r in range(len(rows)):
            self.assertAlmostEqual(sum(stable[r]), 1.0, places=14)
            self.assertAlmostEqual(sum(recip[r]), 1.0, places=14)
            for j in range(len(rows[r])):
                self.assertGreater(stable[r][j], 0.0)
                self.assertAlmostEqual(stable[r][j], recip[r][j], places=14)

    def test_unnormalized_negative_control(self) -> None:
        rows = [[0.0, 0.0], [0.0, math.log(3.0)]]
        stable = run_stable_softmax_ref(rows)
        unnorm = run_unnormalized_softmax_ref(rows)
        self.assertAlmostEqual(unnorm[0][0], 1.0, places=14)
        self.assertAlmostEqual(unnorm[0][1], 1.0, places=14)
        self.assertGreater(abs(unnorm[0][0] - stable[0][0]), 0.4)
        self.assertGreater(sum(unnorm[1]), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
