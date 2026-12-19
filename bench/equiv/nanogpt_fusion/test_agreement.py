#!/usr/bin/env python3
"""CPU-only numerical agreement, negative-control, and Lean-symbol tests for V3.9 (#257)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from kernels import (  # noqa: E402
    approx_gelu_sigmoid,
    exact_gelu,
    linear_pass,
    pair1_fused,
    pair1_fused_tanh_neg,
    pair1_two_pass,
    pair2_fused,
    pair2_two_pass,
    pytorch_tanh_gelu,
)

# Concrete 2x2x2 witness matching `witnessX`, `witnessW`, `witnessB`, `witnessRes` in Equiv.lean.
WITNESS_X = [[1.0, 2.0], [-1.0, 1.0]]
WITNESS_W = [[1.0, -1.0], [2.0, 1.0]]
WITNESS_B = [0.0, 1.0]
WITNESS_RES = [[5.0, -2.0], [3.0, 4.0]]


def make_matrix(rows: int, cols: int, start: int) -> list[list[float]]:
    return [
        [float(((r * cols + c + start) % 11) - 5) / 2.0 for c in range(cols)]
        for r in range(rows)
    ]


class NanoGPTFusionAgreementTest(unittest.TestCase):
    def test_pair1_witness_exact_agreement(self) -> None:
        two_pass = pair1_two_pass(WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        fused = pair1_fused(WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        expected = [
            [exact_gelu(-1.0), exact_gelu(5.0)],
            [exact_gelu(-2.0), 0.0],
        ]
        self.assertEqual(two_pass, fused)
        self.assertEqual(fused, expected)

    def test_pair1_nobias_padded_agreement(self) -> None:
        two_pass = pair1_two_pass(WITNESS_X, WITNESS_W, None, block=4)
        fused = pair1_fused(WITNESS_X, WITNESS_W, None, block=4)
        expected = [
            [exact_gelu(-1.0), exact_gelu(4.0)],
            [exact_gelu(-2.0), exact_gelu(-1.0)],
        ]
        self.assertEqual(two_pass, fused)
        self.assertEqual(fused, expected)

    def test_pair2_witness_exact_agreement(self) -> None:
        two_pass = pair2_two_pass(WITNESS_RES, WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        fused = pair2_fused(WITNESS_RES, WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        self.assertEqual(two_pass, fused)
        self.assertEqual(fused, [[4.0, 3.0], [1.0, 4.0]])

    def test_pair2_nobias_padded_agreement(self) -> None:
        two_pass = pair2_two_pass(WITNESS_RES, WITNESS_X, WITNESS_W, None, block=4)
        fused = pair2_fused(WITNESS_RES, WITNESS_X, WITNESS_W, None, block=4)
        self.assertEqual(two_pass, fused)
        self.assertEqual(fused, [[4.0, 2.0], [1.0, 3.0]])

    def test_rectangular_padded_and_nanogpt_shapes(self) -> None:
        shapes = [
            (3, 5, 7, 8),
            (1, 768, 4, 1024),
            (0, 3, 2, 4),
            (2, 0, 3, 4),
            (2, 3, 0, 4),
        ]
        for rows, inputs, outputs, block in shapes:
            x = make_matrix(rows, inputs, 1)
            w = make_matrix(outputs, inputs, 3)
            b = [float((c % 7) - 3) / 4.0 for c in range(outputs)]
            res = make_matrix(rows, outputs, 5)
            for bias in (b, None):
                with self.subTest(rows=rows, inputs=inputs, outputs=outputs, bias=bias is not None):
                    self.assertEqual(
                        pair1_two_pass(x, w, bias, block=block),
                        pair1_fused(x, w, bias, block=block),
                    )
                    self.assertEqual(
                        pair2_two_pass(res, x, w, bias, block=block),
                        pair2_fused(res, x, w, bias, block=block),
                    )

    def test_negative_control_dropped_gelu(self) -> None:
        two_pass = pair1_two_pass(WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        dropped = linear_pass(WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        self.assertEqual(dropped[0][0], -1.0)
        self.assertGreater(two_pass[0][0], -0.5)
        self.assertNotEqual(two_pass, dropped)

    def test_negative_control_dropped_residual(self) -> None:
        two_pass = pair2_two_pass(WITNESS_RES, WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        dropped = linear_pass(WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        self.assertEqual(two_pass[0][0], 4.0)
        self.assertEqual(dropped[0][0], -1.0)
        self.assertNotEqual(two_pass, dropped)

    def test_negative_control_tanh_gelu_differs_from_exact(self) -> None:
        exact = pair1_two_pass(WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        tanh_fused = pair1_fused_tanh_neg(WITNESS_X, WITNESS_W, WITNESS_B, block=2)
        self.assertNotEqual(exact[0][0], tanh_fused[0][0])
        self.assertGreater(abs(exact[0][0] - tanh_fused[0][0]), 1e-4)
        self.assertGreater(abs(exact_gelu(1.0) - approx_gelu_sigmoid(1.0)), 1e-4)
        self.assertGreater(abs(exact_gelu(1.0) - pytorch_tanh_gelu(1.0)), 1e-4)
        # Concrete counterexample state `tanhCounterexampleState` uses z0 = 7.0.
        diag_x = [[7.0, 0.0], [0.0, 1.0]]
        diag_w = [[1.0, 0.0], [0.0, 1.0]]
        diag_b = [0.0, 0.0]
        self.assertNotEqual(
            pair1_two_pass(diag_x, diag_w, diag_b, block=2)[0][0],
            pair1_fused_tanh_neg(diag_x, diag_w, diag_b, block=2)[0][0],
        )
        self.assertTrue(math.isfinite(tanh_fused[0][0]))

    def test_lean_symbol_presence(self) -> None:
        kernels_lean = (HERE / "Kernels.lean").read_text(encoding="utf-8")
        equiv_lean = (HERE / "Equiv.lean").read_text(encoding="utf-8")
        check_lean = (HERE / "Check.lean").read_text(encoding="utf-8")
        for symbol in (
            "def linearToScratch",
            "def geluPass",
            "def sourceFusedLinearGelu",
            "def sourceFusedLinearTanhGelu",
            "def sourceResidualAdd",
            "def sourceFusedLinearResidual",
            "tl.erf(z / tl.sqrt(2.0))",
            "2.0 * tl.sigmoid(2.0 * u) - 1.0",
            "resVal + (v + b)",
        ):
            self.assertIn(symbol, kernels_lean)
        for theorem in (
            "theorem pair1_twoPass_equiv_fused",
            "theorem pair1_ordinary_launch_equiv",
            "theorem pair1_twoPass_links_upstream_gelu_grid",
            "theorem pair2_twoPass_equiv_fused",
            "theorem pair2_ordinary_launch_equiv",
            "theorem neg_pair1_dropped_gelu_not_equiv",
            "theorem neg_pair2_dropped_residual_not_equiv",
            "def tanhCounterexampleState",
            "theorem neg_pair1_tanh_gelu_not_equiv",
        ):
            self.assertIn(theorem, equiv_lean)
        for client in (
            "theorem client_pair1_concrete_2x2_bias",
            "theorem client_pair2_concrete_2x2_bias",
            "theorem client_equiv_and_negative_controls",
        ):
            self.assertIn(client, check_lean)


if __name__ == "__main__":
    unittest.main()
