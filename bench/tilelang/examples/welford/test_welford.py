"""Unit tests for K-L.5 TileLang Welford example (#232).

Runs cleanly under stdlib Python 3 (no GPU, TVM, TileLang, or PyTorch required):
1. Verifies exact online Welford loop-carried recurrence against two-pass mean,
   M2, and population variance on multi-row and single-row inputs.
2. Verifies exact concrete witness values used in `Check.lean` (`[1, 3, 5, 7]`
   -> Mean=4, M2=20, Var=5; `[2, 2, 6, 10]` -> Mean=5, M2=44, Var=11) and confirms
   exact disagreement of `welford_online_sq_delta` (`M2=30, Var=7.5`) and
   `welford_online_reset_in_loop` (`M2=12, Var=3`).
3. Runs the source AST correspondence check and all 7 negative mutation controls
   in `check_correspondence.py`.
"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence as corr
import kernels


class TileLangWelfordTests(unittest.TestCase):
    def test_online_matches_twopass_and_check_lean_witnesses(self):
        rows = [
            [1.0, 3.0, 5.0, 7.0],
            [2.0, 2.0, 6.0, 10.0],
        ]
        m_on, m2_on, v_on = kernels.run_welford_online_ref(rows)
        m_tp, m2_tp, v_tp = kernels.run_welford_twopass_ref(rows)

        self.assertEqual(m_on, [4.0, 5.0])
        self.assertEqual(m2_on, [20.0, 44.0])
        self.assertEqual(v_on, [5.0, 11.0])

        self.assertEqual(m_tp, m_on)
        self.assertEqual(m2_tp, m2_on)
        self.assertEqual(v_tp, v_on)

    def test_nonuniform_and_singleton_rows(self):
        rows = [
            [-5.0, 0.0, 2.5, 4.5, 8.0],
            [3.25, 3.25, 3.25, 3.25, 3.25],
        ]
        m_on, m2_on, v_on = kernels.run_welford_online_ref(rows)
        m_tp, m2_tp, v_tp = kernels.run_welford_twopass_ref(rows)
        for i in range(len(rows)):
            self.assertAlmostEqual(m_on[i], m_tp[i], places=13)
            self.assertAlmostEqual(m2_on[i], m2_tp[i], places=13)
            self.assertAlmostEqual(v_on[i], v_tp[i], places=13)

        m1, m21, v1 = kernels.run_welford_online_ref([[7.5]])
        self.assertEqual((m1, m21, v1), ([7.5], [0.0], [0.0]))

    def test_negative_controls_disagree(self):
        rows = [[1.0, 3.0, 5.0, 7.0], [2.0, 2.0, 6.0, 10.0]]
        _, m2_sq, v_sq = kernels.run_welford_online_sq_delta_ref(rows)
        _, m2_rst, v_rst = kernels.run_welford_online_reset_in_loop_ref(rows)

        # Row 0 [1, 3, 5, 7]: true M2 = 20, Var = 5
        # sq_delta accumulates 1^2 + 2^2 + 3^2 + 4^2 = 30, Var = 7.5
        self.assertAlmostEqual(m2_sq[0], 30.0, places=13)
        self.assertAlmostEqual(v_sq[0], 7.5, places=13)
        self.assertNotAlmostEqual(m2_sq[0], 20.0, places=6)

        # reset_in_loop keeps only last step: delta = 7 - 3 = 4, delta2 = 7 - 4 = 3 => M2 = 12, Var = 3
        self.assertAlmostEqual(m2_rst[0], 12.0, places=13)
        self.assertAlmostEqual(v_rst[0], 3.0, places=13)
        self.assertNotAlmostEqual(m2_rst[0], 20.0, places=6)

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
