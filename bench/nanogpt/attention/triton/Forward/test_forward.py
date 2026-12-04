"""Run with TRITON_INTERPRET=1 using PyTorch CPU and Triton."""
import unittest

import torch
from torch.nn.functional import scaled_dot_product_attention

from kernels import forward


class CausalForwardTest(unittest.TestCase):
    def test_strided_batches_heads_and_tails(self):
        # Mimic nanoGPT's transpose of (B,T,H,D), crossing two query and KV tiles.
        gen = torch.Generator().manual_seed(41)
        shape = (2, 19, 2, 20)
        q, k, v = [torch.randn(shape, generator=gen).transpose(1, 2) for _ in range(3)]
        self.assertFalse(q.is_contiguous())
        expected = scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        torch.testing.assert_close(forward(q, k, v), expected, atol=1e-5, rtol=1e-4)

    def test_first_query_cannot_read_next_value(self):
        q = torch.zeros((1, 1, 2, 1))
        v = torch.tensor([[[[0.], [2.]]]])
        result = forward(q, q, v)
        correct = scaled_dot_product_attention(q, q, v, dropout_p=0.0, is_causal=True)
        lookahead = torch.ones(2, 2, dtype=torch.bool).tril(diagonal=1)
        wrong = scaled_dot_product_attention(q, q, v, attn_mask=lookahead, dropout_p=0.0)
        torch.testing.assert_close(result, correct)
        self.assertEqual(result.flatten().tolist(), [0., 1.])
        self.assertEqual(wrong.flatten().tolist(), [1., 1.])

    def test_host_contract(self):
        x = torch.ones(1, 1, 2, 3)
        for q, k, v in ((x[0], x[0], x[0]), (x, x, x[:, :, :1]),
                        (x, x.half(), x), (x[:, :, :0],) * 3):
            with self.subTest(), self.assertRaises(ValueError):
                forward(q, k, v)


if __name__ == "__main__":
    unittest.main()
