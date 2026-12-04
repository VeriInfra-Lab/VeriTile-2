"""Run with TRITON_INTERPRET=1 and a CPU installation of PyTorch."""
import unittest

import torch
import torch.nn.functional as F

from kernels import gelu_backward, gelu_forward


class ExactGELUTest(unittest.TestCase):
    def test_outputs_and_cotangents(self):
        x = torch.tensor([-4.0, -3.0, -1.0, -0.25, 0.0, 0.5, 1.0, 2.5, 4.0], requires_grad=True)
        dy = torch.tensor([0.5, -2.0, 0.0, 4.0, 1.5, -3.0, 0.125, 2.0, -0.5])
        expected = F.gelu(x, approximate="none")
        (gradient,) = torch.autograd.grad(expected, x, dy)
        output = torch.full((x.numel() + 2,), 123.0)
        dx = output.clone()
        grid = (x.numel(),)
        gelu_forward[grid](x.detach(), output[1:-1])
        gelu_backward[grid](x.detach(), dy, dx[1:-1])
        torch.testing.assert_close(output[1:-1], expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(dx[1:-1], gradient, atol=2e-6, rtol=2e-6)
        for buffer in (output, dx):
            torch.testing.assert_close(buffer[[0, -1]], torch.tensor([123.0, 123.0]))
        self.assertGreater((F.gelu(x, approximate="tanh") - output[1:-1]).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
