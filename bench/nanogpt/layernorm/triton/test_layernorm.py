"""Run with TRITON_INTERPRET=1, CPU PyTorch 2.9.1 and Triton 3.5.1."""
import importlib.util
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F


def load_kernel(path):
    spec = importlib.util.spec_from_file_location("nanogpt_layernorm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LayerNormTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = load_kernel(Path(__file__).with_name("layernorm.py"))
        torch.set_num_threads(1)

    def compare(self, shape, use_bias, seed=201):
        generator = torch.Generator().manual_seed(seed)
        rand = lambda size: torch.randn(size, generator=generator)
        width = shape[-1]
        x = rand(shape)
        w = rand((width,))
        bias = rand((width,)) if use_bias else None
        dy = rand(shape) + 0.6
        y, mean, rstd = self.kernel.forward(x, w, bias)
        dx, dw, db = self.kernel.backward(dy, x, w, mean, rstd, use_bias)
        x.requires_grad_()
        w.requires_grad_()
        if use_bias:
            bias.requires_grad_()
        y_ref = F.layer_norm(x, (width,), w, bias, 1e-5)
        y_ref.backward(dy)

        def check(actual, target):
            torch.testing.assert_close(actual, target, atol=3e-5, rtol=4e-5)
        check(mean, x.detach().mean(-1).reshape(-1))
        if x.numel():
            check(rstd, (x.detach().var(-1, unbiased=False) + 1e-5).rsqrt().reshape(-1))
        else:
            self.assertEqual(rstd.shape, (0,))
        check(y, y_ref)
        check(dx, x.grad)
        check(dw, w.grad)
        if use_bias:
            check(db, bias.grad)
        else:
            self.assertIsNone(db)

    def test_pytorch_autograd(self):
        for shape in ((2, 5, 7), (1, 2, 768), (35, 8), (4,), (3, 1)):
            for use_bias in (False, True):
                with self.subTest(shape=shape, use_bias=use_bias):
                    self.compare(shape, use_bias)

    def test_input_gradient_cancels_on_a_constant_row(self):
        x = torch.full((1, 7), 2.)
        w = torch.ones(7)
        dy = torch.ones_like(x)
        _, mean, rstd = self.kernel.forward(x, w)
        dx, _, _ = self.kernel.backward(dy, x, w, mean, rstd, False)
        torch.testing.assert_close(dx, torch.zeros_like(x), rtol=0, atol=0)
        # The omitted mean(g) would leave rstd * g in every lane.
        self.assertGreater(rstd.item(), 300)

    def test_empty_batch(self):
        for use_bias in (False, True):
            self.compare((0, 7), use_bias)

    def test_incompatible_input(self):
        x, w = torch.ones(3, 4), torch.ones(4)
        for bad in (torch.ones(3), w.half()):
            with self.assertRaises(ValueError):
                self.kernel.forward(x, bad)
        with self.assertRaises(ValueError):
            self.kernel.forward(x.T, torch.ones(3))
        with self.assertRaises(ValueError):
            self.kernel.forward(x, w, torch.ones(1))
        _, mean, rstd = self.kernel.forward(x, w)
        with self.assertRaises(ValueError):
            self.kernel.backward(x, x, w, mean, rstd[:1], True)


if __name__ == "__main__":
    unittest.main()
