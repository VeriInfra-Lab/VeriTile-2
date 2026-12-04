"""Run with TRITON_INTERPRET=1 or on a CUDA host. Tests invoke all four launchers."""
import os
import unittest

import torch
from torch.nn import functional as F

from linear import forward, grad_b, grad_w, grad_x


class LinearTest(unittest.TestCase):
    device = 'cpu' if os.environ.get('TRITON_INTERPRET') == '1' else 'cuda'

    dtype = torch.float32

    def tensor(self, shape, start):
        cells = 1
        for dim in shape:
            cells *= dim
        return (((torch.arange(cells, device=self.device, dtype=torch.float32) + start) % 13)
                - 6).reshape(shape).to(self.dtype).requires_grad_()

    def check_shape(self, leading, inputs, outputs):
        x = self.tensor((*leading, inputs), 1)
        w = self.tensor((outputs, inputs), 3)
        b = self.tensor((outputs,), 6)
        dy = self.tensor((*leading, outputs), 9)
        y = F.linear(x, w, b)
        dx, dw, db = torch.autograd.grad(y, (x, w, b), dy)
        torch.testing.assert_close(forward(x, w, b), y, rtol=0, atol=0)
        torch.testing.assert_close(forward(x, w), F.linear(x, w), rtol=0, atol=0)
        for result, expected in ((grad_x(dy, w), dx), (grad_w(dy, x), dw), (grad_b(dy), db)):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_rectangular_ragged(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self.dtype = dtype
                self.check_shape((2, 3), 5, 7)

    def test_default_embedding_width(self):
        self.check_shape((1,), 768, 2)

    def test_vector(self):
        self.check_shape((), 3, 2)

    def test_empty_reductions(self):
        for leading, inputs, outputs in (((0,), 3, 2), ((2,), 0, 3), ((2,), 3, 0)):
            with self.subTest(leading=leading, inputs=inputs, outputs=outputs):
                self.check_shape(leading, inputs, outputs)

    def test_invalid_layout(self):
        x = self.tensor((2, 3), 1)
        w = self.tensor((4, 3), 2)
        with self.assertRaises(ValueError):
            forward(x, w.t())
        with self.assertRaises(ValueError):
            forward(x, w, self.tensor((3,), 1))
        with self.assertRaises(ValueError):
            forward(x.to(torch.int32), w)
        with self.assertRaises(ValueError):
            grad_x(x, w)
        with self.assertRaises(ValueError):
            grad_w(x, w)
        with self.assertRaises(ValueError):
            grad_b(x.t())


if __name__ == '__main__':
    unittest.main()
