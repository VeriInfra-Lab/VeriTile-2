"""Unit tests for TileLang FloatDTypeAdd (#2585, Part A).

Runs cleanly under stdlib Python 3 (no GPU, TVM, TileLang, or PyTorch required):
1. Verifies exact-real reference wrappers in `kernels.py` for `float_add`,
   `float_add_commuted`, and the negative control `float_sub`.
2. Runs the AST correspondence check and all 4 negative mutation controls in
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


corr = _load_local("tl_float_dtype_add_corr", "check_correspondence.py")
kernels = _load_local("tl_float_dtype_add_kernels", "kernels.py")


class TileLangFloatDTypeAddTests(unittest.TestCase):
    def test_float_add_commuted_and_negative(self):
        # Matches Check.lean witness: X = [10, 1, -4], Y = [5, 3, 4]
        xs = [10.0, 1.0, -4.0]
        ys = [5.0, 3.0, 4.0]
        expected = [15.0, 4.0, 0.0]

        self.assertEqual(kernels.run_float_add_ref(xs, ys), expected)
        self.assertEqual(kernels.run_float_add_commuted_ref(xs, ys), expected)

        neg = kernels.run_float_sub_ref(xs, ys)
        self.assertEqual(neg, [5.0, -2.0, -8.0])
        self.assertNotEqual(neg[1], expected[1])

    def test_float_add_fractional(self):
        xs = [-3.5, -0.25, 0.0, 1.25, 2.5, 4.75]
        ys = [1.5, 0.75, -4.0, 0.75, -2.5, -0.75]
        expected = [x + y for x, y in zip(xs, ys)]

        self.assertEqual(kernels.run_float_add_ref(xs, ys), expected)
        self.assertEqual(kernels.run_float_add_commuted_ref(xs, ys), expected)
        self.assertNotEqual(kernels.run_float_sub_ref(xs, ys), expected)

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
