"""Exercise the actual Triton program against PyTorch v2.8.0."""

import os
import unittest

import torch

from grad_clip import clip_grad_norm_


DEVICE = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
SENTINEL = 125.5


def parameter_with_tail(values):
    storage = torch.tensor([*values, SENTINEL], dtype=torch.float32, device=DEVICE)
    parameter = torch.nn.Parameter(torch.empty(len(values), device=DEVICE))
    parameter.grad = storage[:-1]
    return parameter, storage


class GradientClippingTest(unittest.TestCase):
    def compare(self, values, max_norm):
        parameters, backing = zip(*(parameter_with_tail(row) for row in values))
        absent = torch.nn.Parameter(torch.zeros(1, device=DEVICE))
        references = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
        for p, reference in zip(parameters, references):
            reference.grad = p.grad.clone()
        expected = torch.nn.utils.clip_grad_norm_(references, max_norm, foreach=False)
        actual = clip_grad_norm_([parameters[0], absent, *parameters[1:]], max_norm, block_size=2)
        torch.testing.assert_close(actual, expected, rtol=5e-7, atol=0)
        for p, reference, storage in zip(parameters, references, backing):
            torch.testing.assert_close(p.grad, reference.grad, rtol=5e-7, atol=0)
            self.assertEqual(storage[-1].item(), SENTINEL)
        self.assertIsNone(absent.grad)
        return parameters, actual

    def test_heterogeneous_tails_and_multiple_reduction_passes(self):
        parameters, norm = self.compare([[3, 0, -4, 1, 2, 0, -2], [], [0, -6, 5]], 1)
        self.assertGreater(norm.item(), 1)
        self.assertNotEqual(parameters[-1].grad[-1].item(), 5)

    def test_identity_below_clamp(self):
        parameters, _ = self.compare([[0.125, -0.25], [0, 0.5, 0]], 1)
        self.assertEqual(parameters[0].grad.tolist(), [0.125, -0.25])
        self.assertEqual(parameters[1].grad.tolist(), [0, 0.5, 0])

    def test_epsilon_band_shrinks_even_below_maximum(self):
        x = torch.tensor(1 - 0.5e-6, dtype=torch.float32).item()
        self.assertLess(x, 1)
        self.assertGreater(x, 1 - 1e-6)
        parameters, norm = self.compare([[x]], 1)
        self.assertEqual(norm.item(), x)
        self.assertLess(parameters[0].grad.item(), x)

    def test_zero_maximum_and_zero_gradients(self):
        parameters, _ = self.compare([[1, -2, 4]], 0)
        self.assertEqual(parameters[0].grad.tolist(), [0, 0, 0])
        self.compare([[0, 0, 0], []], 1)

    def test_no_present_gradients_and_only_empty_gradients(self):
        absent = torch.nn.Parameter(torch.zeros(1, device=DEVICE))
        self.assertEqual(clip_grad_norm_([absent], 1).item(), 0)
        empty, _ = parameter_with_tail([])
        self.assertEqual(clip_grad_norm_(empty, 1).item(), 0)

    def test_reject_overlap_before_writing(self):
        p, storage = parameter_with_tail([3, 4])
        q = torch.nn.Parameter(torch.zeros(1, device=DEVICE))
        q.grad = storage[1:2]
        before = storage.clone()
        with self.assertRaisesRegex(ValueError, "overlap"):
            clip_grad_norm_([p, q], 1, block_size=2)
        torch.testing.assert_close(storage, before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
