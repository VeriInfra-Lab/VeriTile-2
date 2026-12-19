"""Pure-Python stdlib unit tests for TileLang nanoGPT dropout with `p > 0` (#225).

Runs cleanly under stdlib Python (no GPU or TileLang/PyTorch wheel required):
1. Evaluates the exact TileLang scalar formulas (`dropout_forward`,
   `dropout_backward`, `dropout_backward_shifted`) against Triton's
   Philox4x32-10 witness (`seed = 2`, `p = 1/2`, `n = 3`) from
   `bench/nanogpt/dropout/triton/test_dropout.py`.
2. Checks forward/backward mask identity, exact partial derivative agreement,
   Triton ≡ TileLang agreement given the same mask across multiple seeds and
   `p` values, and both negative controls (shifted mask `Mask[i + 1]` and
   inverted mask).
3. Runs the source AST correspondence check and all 7 negative mutation controls
   in `check_correspondence.py`.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
TRITON_DIR = HERE.parent / "triton"
for path in (HERE, TRITON_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import check_correspondence as corr
import test_dropout as triton_ref


def tilelang_dropout_forward(xs: list[float], mask: list[float], p: float) -> list[float]:
    return [x / (1.0 - p) if m > 0.0 else 0.0 for x, m in zip(xs, mask, strict=True)]


def tilelang_dropout_backward(dys: list[float], mask: list[float], p: float) -> list[float]:
    return [dy / (1.0 - p) if m > 0.0 else 0.0 for dy, m in zip(dys, mask, strict=True)]


def tilelang_dropout_backward_shifted(dys: list[float], mask: list[float], p: float) -> list[float]:
    if len(mask) < len(dys) + 1:
        raise ValueError("shifted kernel requires len(mask) >= len(dys) + 1")
    return [
        dys[i] / (1.0 - p) if mask[i + 1] > 0.0 else 0.0
        for i in range(len(dys))
    ]


class TileLangDropoutTest(unittest.TestCase):
    def test_seed2_concrete_witness_matches_triton_and_negative_controls(self) -> None:
        # Matches bench/nanogpt/dropout/tilelang/Check.lean & triton/Check.lean:
        # seed = 2, p = 1/2, n = 3, BLOCK_SIZE = 2.
        seed = 2
        p = 0.5
        keep_bools = [triton_ref.triton_rand_f32(seed, i) > p for i in range(4)]
        self.assertEqual(keep_bools, [True, False, True, False])
        mask4 = [1.0 if b else 0.0 for b in keep_bools]
        mask3 = mask4[:3]

        xs = [1.5, -2.0, 0.25]
        dys = [3.0, 4.0, -1.5]

        tl_out = tilelang_dropout_forward(xs, mask3, p)
        tl_dx = tilelang_dropout_backward(dys, mask3, p)
        self.assertEqual(tl_out, [3.0, 0.0, 0.5])
        self.assertEqual(tl_dx, [6.0, 0.0, -3.0])

        # Exact agreement with Triton grid reference on the same mask.
        tr_out = triton_ref.ref_dropout_block_run(
            xs + [77.0], [0.0, 0.0, 0.0, 99.0], n_elements=3, p=p, seed=seed, block_size=2
        )[:3]
        tr_dx = triton_ref.ref_dropout_block_run(
            dys + [88.0], [0.0, 0.0, 0.0, 99.0], n_elements=3, p=p, seed=seed, block_size=2
        )[:3]
        self.assertEqual(tl_out, tr_out)
        self.assertEqual(tl_dx, tr_dx)

        # Negative control 1: shifted mask Mask[i + 1] produces [0, 8, 0] != [6, 0, -3].
        tl_dx_shifted = tilelang_dropout_backward_shifted(dys, mask4, p)
        self.assertEqual(tl_dx_shifted, [0.0, 8.0, 0.0])
        for got, exp in zip(tl_dx_shifted, tl_dx, strict=True):
            self.assertNotEqual(got, exp)

        # Negative control 2: inverted mask produces [0, -4, 0] != [3, 0, 0.5].
        inv_mask3 = [0.0 if b else 1.0 for b in keep_bools[:3]]
        tl_out_inv = tilelang_dropout_forward(xs, inv_mask3, p)
        self.assertEqual(tl_out_inv, [0.0, -4.0, 0.0])
        for got, exp in zip(tl_out_inv, tl_out, strict=True):
            self.assertNotEqual(got, exp)

    def test_cross_frontend_and_derivative_agreement_across_seeds(self) -> None:
        h = 0.25
        for p in (0.125, 0.25, 0.5, 0.75):
            for seed in (0, 1, 2, 42, -1):
                n = 17
                xs = [float(i + 1) * 0.5 for i in range(n)]
                dys = [float(-(i + 2)) * 0.25 for i in range(n)]
                mask = [1.0 if triton_ref.triton_rand_f32(seed, i) > p else 0.0 for i in range(n)]

                tl_out = tilelang_dropout_forward(xs, mask, p)
                tl_dx = tilelang_dropout_backward(dys, mask, p)
                tr_out = triton_ref.ref_dropout_block_run(
                    xs, [0.0] * n, n_elements=n, p=p, seed=seed, block_size=8
                )
                tr_dx = triton_ref.ref_dropout_block_run(
                    dys, [0.0] * n, n_elements=n, p=p, seed=seed, block_size=8
                )
                self.assertEqual(tl_out, tr_out)
                self.assertEqual(tl_dx, tr_dx)

                tl_out_plus = tilelang_dropout_forward([x + h for x in xs], mask, p)
                for i in range(n):
                    self.assertEqual(tl_out[i] != 0.0, tl_dx[i] != 0.0)
                    slope = (tl_out_plus[i] - tl_out[i]) / h
                    self.assertAlmostEqual(tl_dx[i], dys[i] * slope, places=12)

    def test_source_correspondence_and_self_test(self) -> None:
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
