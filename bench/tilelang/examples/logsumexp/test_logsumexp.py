"""Unit tests for K-L.5 TileLang StableLogSumExp example (#232).

Runs cleanly under stdlib Python 3 (no GPU, TVM, TileLang, or PyTorch required):
1. Verifies exact mathematical values and shift-invariance across `direct_logsumexp`,
   `stable_logsumexp`, and `guarded_logsumexp`, covering all three guarded branches
   (`keep`, `simplify`, `fallback`).
2. Verifies exact concrete witness values used in `Check.lean` and confirms that
   `logsumexp_missing_max` and `logsumexp_wrong_reduce` disagree with the spec.
3. Runs the source AST correspondence check and all 7 negative mutation controls
   in `check_correspondence.py`.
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


def _math_lse(row: list[float]) -> float:
    m = max(row)
    return m + math.log(sum(math.exp(x - m) for x in row))


class TileLangLogSumExpTests(unittest.TestCase):
    def test_variants_agree_and_cover_guarded_branches(self):
        # Row 0: [0.0] -> p = 1.0 in [0.5, 2.0] => keep=True (direct branch)
        # Row 1: [0.0, 0.0, 0.0] -> p = 3.0, m = 0.0 => keep=False, simplify=False (fallback)
        # Row 2: [2.0, 2.0, 2.0] -> p = 3*e^2, |m| = 2.0 in (0.5, 80.0] => keep=False, simplify=True
        # Row 3: [-3.0, -1.0, 1.5] -> mixed negative/positive row
        rows_1 = [[0.0]]
        self.assertAlmostEqual(kernels.run_direct_logsumexp_ref(rows_1)[0], 0.0, places=14)
        self.assertAlmostEqual(kernels.run_stable_logsumexp_ref(rows_1)[0], 0.0, places=14)
        self.assertAlmostEqual(kernels.run_guarded_logsumexp_ref(rows_1)[0], 0.0, places=14)

        rows = [
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [-3.0, -1.0, 1.5],
            [-10.0, -10.0, -10.0],
        ]
        d = kernels.run_direct_logsumexp_ref(rows)
        s = kernels.run_stable_logsumexp_ref(rows)
        g = kernels.run_guarded_logsumexp_ref(rows)
        for i, row in enumerate(rows):
            spec = _math_lse(row)
            self.assertAlmostEqual(d[i], spec, places=13)
            self.assertAlmostEqual(s[i], spec, places=13)
            self.assertAlmostEqual(g[i], spec, places=13)

    def test_check_lean_witness_values_and_shift_invariance(self):
        rows = [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]
        s = kernels.run_stable_logsumexp_ref(rows)
        g = kernels.run_guarded_logsumexp_ref(rows)
        self.assertAlmostEqual(s[0], math.log(3.0), places=14)
        self.assertAlmostEqual(s[1], 2.0 + math.log(3.0), places=14)
        self.assertAlmostEqual(g[0], math.log(3.0), places=14)
        self.assertAlmostEqual(g[1], 2.0 + math.log(3.0), places=14)

        # Shift-invariance witness: shifting [0, 0, 0] by +5 adds 5.0
        shifted = kernels.run_stable_logsumexp_ref([[5.0, 5.0, 5.0]])
        self.assertAlmostEqual(shifted[0], 5.0 + math.log(3.0), places=14)

        # Large shift where unshifted direct exp would overflow in IEEE-754 float64
        huge = kernels.run_stable_logsumexp_ref([[1000.0, 1000.0, 1000.0]])
        self.assertAlmostEqual(huge[0], 1000.0 + math.log(3.0), places=12)

    def test_negative_controls_disagree(self):
        rows = [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]
        spec = [_math_lse(r) for r in rows]
        bad_missing_max = kernels.run_missing_max_ref(rows)
        bad_wrong_reduce = kernels.run_wrong_reduce_ref(rows)

        # Row 1: missing max drops +2.0 -> log(3) != 2 + log(3)
        self.assertAlmostEqual(bad_missing_max[1], math.log(3.0), places=14)
        self.assertGreater(abs(bad_missing_max[1] - spec[1]), 1.9)

        # Row 1: wrong reduce (max instead of sum) gives 2 + log(1) = 2 != 2 + log(3)
        self.assertAlmostEqual(bad_wrong_reduce[1], 2.0, places=14)
        self.assertGreater(abs(bad_wrong_reduce[1] - spec[1]), 1.0)

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
