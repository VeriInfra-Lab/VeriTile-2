"""Unit tests for TileLang FlatVectorAdd (#2585, Part A).

Runs cleanly under stdlib Python 3 (no GPU, TVM, TileLang, or PyTorch required):
1. Verifies exact-real reference wrappers in `kernels.py`, including active-lane sums,
   operand-order commutation, inactive tail preservation (`N <= i < M`), and both negative
   controls (`flat_vector_add_unmasked`, `flat_vector_sub`).
2. Runs the AST correspondence check and all 5 negative mutation controls in
   `check_correspondence.py`.
"""
import importlib.util
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def _load_local(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


corr = _load_local("tl_flat_vector_add_corr", "check_correspondence.py")
kernels = _load_local("tl_flat_vector_add_kernels", "kernels.py")


class TileLangFlatVectorAddTests(unittest.TestCase):
    def test_flat_vector_add_tail_and_negatives(self):
        # Matches Check.lean witness: M = 4, N = 3, X = [10, 1, -4], Y = [5, 3, 4], Out[3] = 99
        xs = [10.0, 1.0, -4.0]
        ys = [5.0, 3.0, 4.0]
        out_init = [0.0, 0.0, 0.0, 99.0]

        res = kernels.run_flat_vector_add_ref(xs, ys, out_init)
        comm = kernels.run_flat_vector_add_commuted_ref(xs, ys, out_init)
        unmasked = kernels.run_flat_vector_add_unmasked_ref(xs, ys, out_init)
        sub = kernels.run_flat_vector_sub_ref(xs, ys, out_init)

        self.assertEqual(res, [15.0, 4.0, 0.0, 99.0])
        self.assertEqual(comm, res)
        # Unmasked negative control corrupts tail lane 3 to 0.0 != 99.0
        self.assertEqual(unmasked[:3], [15.0, 4.0, 0.0])
        self.assertEqual(unmasked[3], 0.0)
        self.assertNotEqual(unmasked[3], out_init[3])
        # Subtraction negative control disagrees on active lanes with nonzero y
        self.assertEqual(sub, [5.0, -2.0, -8.0, 99.0])
        self.assertNotEqual(sub[1], res[1])

    def test_flat_vector_add_multi_tail(self):
        xs = [-2.5, 0.0, 3.25, 1.5, -7.0]
        ys = [1.5, 4.0, -0.25, 2.5, 7.0]
        out_init = [1.0, 2.0, 3.0, 4.0, 5.0, 88.0, -77.0, 42.0]

        res = kernels.run_flat_vector_add_ref(xs, ys, out_init)
        comm = kernels.run_flat_vector_add_commuted_ref(xs, ys, out_init)
        unmasked = kernels.run_flat_vector_add_unmasked_ref(xs, ys, out_init)

        self.assertEqual(res[:5], [x + y for x, y in zip(xs, ys)])
        self.assertEqual(res[5:], [88.0, -77.0, 42.0])
        self.assertEqual(comm, res)
        self.assertEqual(unmasked[5:], [0.0, 0.0, 0.0])

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
