"""Unit tests for K-L.2 TileLang element-wise examples (#229):
VectorAdd, FusedSiLU, and FusedSwiglu.

Runs cleanly under stdlib Python 3 (no GPU, TVM, TileLang, or PyTorch required):
1. Verifies exact-real reference wrappers in `kernels.py` across all three
   families, including original vs comparison variants (commuted VectorAdd,
   tiled VectorAdd, 3-launch unfused FusedSiLU, 2-launch unfused FusedSwiglu),
   tail-masked out-of-bounds preservation in FusedSwiglu, and negative controls.
2. Runs the AST correspondence check and all 9 negative mutation controls in
   `check_correspondence.py`.
"""
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence as corr
import kernels


def _math_sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


class TileLangElementwiseTests(unittest.TestCase):
    def test_vector_add_variants_and_negative(self):
        xs = [-3.5, -1.0, 0.0, 1.25, 2.5, 4.0, -0.5, 7.0]
        ys = [1.5, 2.0, -4.0, 0.75, -2.5, 3.0, 0.5, -1.0]
        expected = [x + y for x, y in zip(xs, ys)]

        self.assertEqual(kernels.run_vector_add_ref(xs, ys), expected)
        self.assertEqual(kernels.run_vector_add_commuted_ref(xs, ys), expected)
        self.assertEqual(kernels.run_vector_add_tiled_ref(xs, ys, block=4, commuted=False), expected)
        self.assertEqual(kernels.run_vector_add_tiled_ref(xs, ys, block=4, commuted=True), expected)

        neg = kernels.run_vector_sub_ref(xs, ys)
        self.assertNotEqual(neg, expected)
        for i, y in enumerate(ys):
            if y != 0.0:
                self.assertNotEqual(neg[i], expected[i])

    def test_fused_silu_fused_unfused_and_negative(self):
        xs = [-2.0, -0.5, 0.0, 1.0, 3.0]
        gs = [1.5, -2.0, 4.0, 0.5, -1.0]
        rs = [0.25, -1.0, 5.0, 2.0, -3.5]

        fused = kernels.run_fused_silu_ref(xs, gs, rs)
        unfused = kernels.run_unfused_silu_ref(xs, gs, rs)
        neg = kernels.run_fused_silu_no_residual_ref(xs, gs, rs)

        for f, u, bad, x, g, r in zip(fused, unfused, neg, xs, gs, rs):
            z = x * g
            spec = r + z * _math_sigmoid(z)
            self.assertAlmostEqual(f, spec, places=14)
            self.assertAlmostEqual(u, spec, places=14)
            self.assertAlmostEqual(f, u, places=15)
            # Every residual here is nonzero, so dropping it must disagree.
            self.assertGreater(abs(bad - spec), 0.1)

    def test_fused_swiglu_tail_mask_fused_unfused_and_negative(self):
        # N = 5 active elements inside M = 8 padded buffer (3 tail cells!)
        xs = [-2.0, 0.0, 1.0, 2.5, -0.5]
        ys = [3.0, 4.0, -1.5, 2.0, -6.0]
        out_init = [10.0, 20.0, 30.0, 40.0, 50.0, 99.0, -77.0, 42.0]
        s_init = [1.0, 2.0, 3.0, 4.0, 5.0, 88.0, -66.0, 55.0]

        fused = kernels.run_fused_swiglu_ref(xs, ys, out_init)
        s_buf, unfused = kernels.run_unfused_swiglu_ref(xs, ys, s_init, out_init)
        unmasked = kernels.run_fused_swiglu_unmasked_ref(xs, ys, out_init)

        for i in range(5):
            spec = (xs[i] * _math_sigmoid(xs[i])) * ys[i]
            self.assertAlmostEqual(fused[i], spec, places=14)
            self.assertAlmostEqual(unfused[i], spec, places=14)
            self.assertAlmostEqual(s_buf[i], xs[i] * _math_sigmoid(xs[i]), places=14)

        # Tail cells i in 5..7 MUST be preserved by fused and unfused,
        # and overwritten to 0.0 by the unmasked negative control.
        for i in range(5, 8):
            self.assertEqual(fused[i], out_init[i])
            self.assertEqual(unfused[i], out_init[i])
            self.assertEqual(s_buf[i], s_init[i])
            self.assertEqual(unmasked[i], 0.0)
            self.assertNotEqual(unmasked[i], out_init[i])

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
