"""Unit tests for TileLang exact-erf GELU forward and backward (#211).

Runs cleanly under stdlib Python (no GPU or TileLang/PyTorch wheel required):
1. Evaluates the exact TileLang scalar formulas (`2.0 ** 0.5`, `math.erf`,
   `2.0 ** (-(x*x)/2.0 * math.log2(math.e)) / ((2.0 * math.pi) ** 0.5)`) across
   a non-trivial grid of inputs and cotangents, checking exact identities,
   central-difference derivative agreement, and separation from the tanh
   approximation.
2. Runs the source AST correspondence check and all 6 negative mutation controls
   in `check_correspondence.py`.
"""
import math
import sys
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence as corr


def tilelang_gelu_forward_scalar(x: float) -> float:
    cdf = (1.0 + math.erf(x / (2.0 ** 0.5))) / 2.0
    return x * cdf


def tilelang_gelu_backward_scalar(x: float, dy: float) -> float:
    consts = (math.log2(math.e), math.pi)
    cdf = (1.0 + math.erf(x / (2.0 ** 0.5))) / 2.0
    density = (2.0 ** ((-(x * x) / 2.0) * consts[0])) / ((2.0 * consts[1]) ** 0.5)
    return dy * (cdf + x * density)


def tanh_approx_gelu_scalar(x: float) -> float:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + math.tanh(c * (x + 0.044715 * (x ** 3))))


class TileLangGELUTest(unittest.TestCase):
    def test_exact_identities_and_witness_values(self):
        self.assertEqual(tilelang_gelu_forward_scalar(0.0), 0.0)
        self.assertAlmostEqual(tilelang_gelu_backward_scalar(0.0, 6.0), 3.0, places=14)
        for x in (-4.0, -3.0, -1.0, -0.25, 0.0, 0.5, 1.0, 2.5, 4.0):
            # GELU(x) - GELU(-x) = x since Phi(x) + Phi(-x) = 1
            self.assertAlmostEqual(
                tilelang_gelu_forward_scalar(x) - tilelang_gelu_forward_scalar(-x),
                x,
                places=14,
            )
            # GELU'(x) + GELU'(-x) = 1 since Phi(x)+Phi(-x)=1 and phi is even
            self.assertAlmostEqual(
                tilelang_gelu_backward_scalar(x, 1.0) + tilelang_gelu_backward_scalar(-x, 1.0),
                1.0,
                places=14,
            )

    def test_backward_matches_numerical_derivative(self):
        xs = [-4.0, -3.0, -1.0, -0.25, 0.0, 0.5, 1.0, 2.5, 4.0]
        dys = [0.5, -2.0, 0.0, 4.0, 1.5, -3.0, 0.125, 2.0, -0.5]
        h = 1e-6
        for x, dy in zip(xs, dys):
            fd = (tilelang_gelu_forward_scalar(x + h) - tilelang_gelu_forward_scalar(x - h)) / (2.0 * h)
            got = tilelang_gelu_backward_scalar(x, dy)
            self.assertAlmostEqual(got, dy * fd, places=7)

    def test_tanh_approximation_differs_from_exact(self):
        xs = [-4.0, -3.0, -1.0, -0.25, 0.0, 0.5, 1.0, 2.5, 4.0]
        max_diff = max(
            abs(tanh_approx_gelu_scalar(x) - tilelang_gelu_forward_scalar(x))
            for x in xs
        )
        self.assertGreater(max_diff, 1e-4)

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
