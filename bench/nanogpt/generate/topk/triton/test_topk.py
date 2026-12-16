"""Run with TRITON_INTERPRET=1 and a CPU installation of PyTorch."""
import unittest

import torch

from topk import temperature_top_k


def reference(logits, temperature, top_k):
    """nanoGPT `3adf61e` model.py L317-L322."""
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("Inf")
    return logits


class TemperatureTopKTest(unittest.TestCase):
    def check(self, logits, temperature, top_k):
        torch.testing.assert_close(temperature_top_k(logits, temperature, top_k),
                                   reference(logits.clone(), temperature, top_k))

    def test_ties_with_the_kth_value_survive(self):
        logits = torch.tensor([[2.0, 2.0, 1.0, 2.0, -3.0]])
        out = temperature_top_k(logits, 1.0, 1)
        self.assertEqual(out.tolist(), [[2.0, 2.0, -float("inf"), 2.0, -float("inf")]])
        self.check(logits, 1.0, 1)

    def test_rows_temperatures_and_k(self):
        torch.manual_seed(0)
        logits = torch.randn(3, 37)
        logits[1, 5:9] = 0.5
        for temperature in (0.7, 1.0, 1.8):
            for top_k in (None, 1, 4, 36, 37, 200):
                self.check(logits, temperature, top_k)

    def test_rejects_k_below_one(self):
        with self.assertRaises(ValueError):
            temperature_top_k(torch.zeros(1, 4), 1.0, 0)


if __name__ == "__main__":
    unittest.main()
