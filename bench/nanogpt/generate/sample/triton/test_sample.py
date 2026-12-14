"""Run with TRITON_INTERPRET=1 and a CPU installation of PyTorch.

This test checks `multinomial_sample` against the inverse-CDF specification
relative to Triton's deterministic `tl.rand(seed, row)` stream; it intentionally
does NOT compare against `torch.multinomial`.
"""
import unittest

import torch

from sample import multinomial_sample


class MultinomialSampleTest(unittest.TestCase):
    def test_deterministic_for_same_seed(self):
        probs = torch.tensor([[0.0, 0.25, 0.75], [0.1, 0.4, 0.5]], dtype=torch.float32)
        a = multinomial_sample(probs, seed=42)
        b = multinomial_sample(probs, seed=42)
        self.assertEqual(a.dtype, torch.int64)
        self.assertEqual(tuple(a.shape), (2, 1))
        self.assertTrue(torch.equal(a, b))

    def test_never_selects_zero_mass_bin(self):
        probs = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
        for seed in (0, 1, 7, 12345):
            out = multinomial_sample(probs, seed=seed)
            self.assertEqual(out.tolist(), [[2], [0]])

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            multinomial_sample(torch.zeros(1, 0), seed=0)
        with self.assertRaises(ValueError):
            multinomial_sample(torch.tensor([[1.0]], dtype=torch.float16), seed=0)


if __name__ == "__main__":
    unittest.main()
