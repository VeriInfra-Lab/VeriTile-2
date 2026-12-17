"""Exercise the same-draw comparator and its command-line entry point."""
from itertools import accumulate, permutations, product
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.interp.compare_sample import compare_sample


class SampleComparison(unittest.TestCase):
    def test_shared_boundary_only(self):
        cdf = [0.25, 0.5, 1.0]
        self.assertTrue(compare_sample(1, 1, 0.375, cdf))
        for a, b in [(1, 2), (2, 1)]:
            self.assertTrue(compare_sample(a, b, 0.5, cdf, atol=0, rtol=0))
            self.assertTrue(compare_sample(a, b, 0.486, cdf))  # needs the relative term
            self.assertTrue(compare_sample(a, b, 0.514, cdf))
            self.assertFalse(compare_sample(a, b, 0.52, cdf))
            self.assertFalse(compare_sample(a, b, 0.25, cdf))

    def test_neighbours_in_the_support(self):
        for lo, hi in [(0, 2), (2, 0)]:
            self.assertTrue(compare_sample(lo, hi, 0.5, [0.5, 0.5, 1.0], atol=0, rtol=0))
            # Even one ULP of intervening probability separates the choices.
            self.assertFalse(compare_sample(lo, hi, 0.5, [0.5, math.nextafter(0.5, 1), 1.0]))
        cdf = [0.125, 0.5, 0.5, 0.5, 1.0]
        self.assertTrue(compare_sample(1, 4, 0.514, cdf))
        self.assertFalse(compare_sample(1, 4, 0.52, cdf))
        self.assertFalse(compare_sample(0, 4, 0.125, cdf))

    def test_masked_endpoints(self):
        for cdf, masked, other, draw in [
            ([0.5, 0.5, 1.0], 1, 0, 0.5),
            ([0.5, 0.5, 1.0], 1, 2, 0.5),
            ([0.5, 0.5, 0.5, 1.0], 1, 3, 0.5),
            ([0, 1], 0, 1, 0),
            ([1, 1], 1, 0, math.nextafter(1, 0)),
        ]:
            self.assertTrue(compare_sample(masked, masked, draw, cdf))
            self.assertFalse(compare_sample(masked, other, draw, cdf))
            self.assertFalse(compare_sample(other, masked, draw, cdf))

    def test_small_distributions(self):
        # Independent oracle using bin weights, with four units across six bins.
        for weights in product(range(5), repeat=6):
            if sum(weights) != 4:
                continue
            cdf = [x / 4 for x in accumulate(weights)]
            for gpu, ref in permutations(range(6), 2):
                lo, hi = sorted((gpu, ref))
                neighbours = (weights[lo] > 0 and weights[hi] > 0
                              and sum(weights[lo + 1:hi]) == 0)
                for step in range(8):
                    expected = neighbours and step == 2 * sum(weights[:lo + 1])
                    self.assertEqual(compare_sample(gpu, ref, step / 8, cdf, atol=0, rtol=0),
                                     expected, (weights, gpu, ref, step))

    def test_last_representable_draw_inside_tolerance(self):
        def agrees(draw):
            return compare_sample(0, 1, draw, [0.5, 1.0], atol=1/64, rtol=0)
        edge = 0.5 - 1/64
        self.assertTrue(agrees(edge))
        self.assertFalse(agrees(math.nextafter(edge, 0)))

    def test_invalid_even_if_indices_match(self):
        for i in [-1, 2, True, 1.0]:
            with self.assertRaises(ValueError):
                compare_sample(i, i, 0.375, [0.5, 1.0])
        for u in [-0.1, 1.0, math.nan, math.inf, False]:
            with self.assertRaises(ValueError):
                compare_sample(0, 0, u, [1.0])
        for cdf in [[], [0.4], [-0.2, 1], [0.75, 0.5, 1], [math.nan, 1], [True]]:
            with self.assertRaises(ValueError):
                compare_sample(0, 0, 0, cdf)
        with self.assertRaises(ValueError):
            compare_sample(0, 0, 0, [1], rtol=-1)

    def test_planted_off_by_one(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            for cdf, u, code in [
                ([0.5, 1.0], 0.499, 0),
                ([0.5, 1.0], 0.375, 1),
                ([0.5, 1.0], 1, 2),
                ([0.5, 0.5, 1.0], 0.5, 0),
                ([0.5, 0.501, 1.0], 0.5, 1),
                ([0, 1.0], 0, 1),
                ([1.0, 1.0], 0.999, 1),
            ]:
                path.write_text(json.dumps(dict(gpu=len(cdf) - 1, ref=0, u=u, cdf=cdf)))
                result = subprocess.run(
                    [sys.executable, "-B", "-m", "scripts.interp.compare_sample", str(path)],
                    cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(result.returncode, code, result.stderr)
                if code < 2:
                    self.assertEqual(json.loads(result.stdout), {"passed": code == 0})
                else:
                    self.assertIn("finite draw", result.stderr)


if __name__ == "__main__":
    unittest.main()
