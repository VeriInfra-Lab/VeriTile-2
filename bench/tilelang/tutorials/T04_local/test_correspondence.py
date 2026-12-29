"""Unit tests for T04_local K5/K7/K8/K9 correspondence and stdlib Python reference wrappers (#2587)."""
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
K8 = _load("t04_local_k8", HERE / "k8_quant.py")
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

    def test_k8_reference_matches_lean_witness_and_negatives(self):
        # 2x4 input (M=2, N=4, FP8_GSIZE=2, NUM_GROUPS=2) on padded GRID_M=3, SCALE_ROWS=3
        # with sentinel row 2 = [77.0, 88.0].
        inp = [[224.0, -448.0, 112.0, 224.0], [-448.0, 0.0, 224.0, -896.0]]
        scale_init = [[0.0, 0.0], [0.0, 0.0], [77.0, 88.0]]
        out, scales = K8.run_quant_ref(inp, fp8_gsize=2, grid_m=3, scale_rows=3, scale_init=scale_init)
        self.assertEqual(scales, [[1.0, 0.5], [1.0, 2.0], [77.0, 88.0]])
        self.assertEqual(
            out,
            [[224.0, -448.0, 224.0, 448.0], [-448.0, 0.0, 112.0, -448.0]],
        )
        # Negative control 1: unguarded OutScale fails OOB when SCALE_ROWS=M=2 and clobbers guard row when SCALE_ROWS=3.
        with self.assertRaises(IndexError):
            K8.run_quant_neg_drop_scale_row_guard_ref(inp, fp8_gsize=2, grid_m=3, scale_rows=2)
        _bad_out, bad_scales = K8.run_quant_neg_drop_scale_row_guard_ref(
            inp, fp8_gsize=2, grid_m=3, scale_rows=3, scale_init=scale_init
        )
        self.assertEqual(bad_scales[2], [0.0, 0.0])
        self.assertNotEqual(bad_scales[2], [77.0, 88.0])
        # Negative control 2: dropping 1.0 / 448.0 disagrees by 448x on OutScale and Out.
        noscale_out, noscale_scales = K8.run_quant_neg_no_fp8_max_inv_ref(
            inp, fp8_gsize=2, grid_m=3, scale_rows=3, scale_init=scale_init
        )
        self.assertEqual(noscale_scales[0][0], 448.0)
        self.assertNotEqual(noscale_scales[0][0], scales[0][0])
        self.assertEqual(noscale_out[0][1], -1.0)
        self.assertNotEqual(noscale_out[0][1], out[0][1])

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
