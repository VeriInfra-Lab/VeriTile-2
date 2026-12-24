"""Unit tests for T04_local K5/K7/K9 correspondence and stdlib Python reference wrappers (#2587 Part 3B)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHECK = _load("t04_local_check_correspondence", HERE / "check_correspondence.py")
K5 = _load("t04_local_k5", HERE / "k5_ceil_div.py")
K7 = _load("t04_local_k7", HERE / "k7_gather_index.py")
K9 = _load("t04_local_k9", HERE / "k9_dequant.py")


class T04LocalCorrespondenceTest(unittest.TestCase):
    def test_correspondence_self_test(self):
        CHECK.run_self_test()

    def test_k5_reference_matches_lean_witness_and_negative(self):
        self.assertEqual(K5.run_ceil_div_ref([0, 7, 8, 9], [4, 4, 4, 4]), [0, 2, 2, 3])
        neg = K5.run_ceil_div_neg_off_by_one_ref([0, 7, 8, 9], [4, 4, 4, 4])
        self.assertEqual(neg, [1, 2, 3, 3])
        self.assertNotEqual(neg[2], 2)

    def test_k7_reference_matches_lean_witness_and_negatives(self):
        # Matches Check.lean: scatterIndex = [3, 1, 4, 5, 0, 2], topk = 2, rowStart = 2, rowEnd = 5.
        scatter = [3, 1, 4, 5, 0, 2]
        self.assertEqual(K7.run_gather_index_ref(scatter, topk=2, row_start=2, row_end=5), [2, 0, 1])
        neg_drop = K7.run_gather_index_neg_drop_row_start_ref(
            scatter, topk=2, row_start=2, row_end=5, out_init=[88, 0, 0, 0, 0]
        )
        self.assertEqual(neg_drop[2], 2)
        self.assertEqual(neg_drop[0], 88)
        neg_nodiv = K7.run_gather_index_neg_no_topk_div_ref(scatter, topk=2, row_start=2, row_end=5)
        self.assertEqual(neg_nodiv, [5, 0, 2])
        self.assertNotEqual(neg_nodiv[0], 2)

        # Verify scatter_from_exp_indices yields a bijection matching host argsort(stable=True).
        exp_indices = [2, 1, 2, 0, 1, 2]
        scat = K7.scatter_from_exp_indices(exp_indices)
        self.assertEqual(sorted(scat), list(range(len(exp_indices))))
        sorted_pos = [idx for idx, _ in sorted(enumerate(exp_indices), key=lambda kv: kv[1])]
        expected_gather = [sorted_pos[r] // 2 for r in range(2, 5)]
        self.assertEqual(K7.run_gather_index_ref(scat, topk=2, row_start=2, row_end=5), expected_gather)

    def test_k9_reference_matches_lean_witness_and_negatives(self):
        inp = [[2.0, -4.0, 6.0, 8.0], [1.0, 5.0, -2.0, 4.0]]
        scales = [[0.5, 3.0], [2.0, 0.25]]
        self.assertEqual(
            K9.run_dequant_ref(inp, scales, fp8_gsize=2),
            [[1.0, -2.0, 18.0, 24.0], [2.0, 10.0, -0.5, 1.0]],
        )
        neg_grp = K9.run_dequant_neg_wrong_group_ref(inp, scales, fp8_gsize=2)
        self.assertEqual(neg_grp[0][2], 3.0)
        self.assertNotEqual(neg_grp[0][2], 18.0)
        neg_nosc = K9.run_dequant_neg_no_scale_ref(inp, scales, fp8_gsize=2)
        self.assertEqual(neg_nosc[0][2], 6.0)
        self.assertNotEqual(neg_nosc[0][2], 18.0)


if __name__ == "__main__":
    unittest.main()
