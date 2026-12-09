"""Run with TRITON_INTERPRET=1 using PyTorch CPU and Triton."""
import unittest

import torch
from torch.nn.functional import scaled_dot_product_attention

from kernels import backward


def sdpa_grads(q, k, v, dout, **mask):
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    scaled_dot_product_attention(q, k, v, dropout_p=0.0, **mask).backward(dout)
    return q.grad, k.grad, v.grad


class CausalBackwardTest(unittest.TestCase):
    def test_strided_batches_and_heads(self):
        # Mimic nanoGPT's transpose of (B,T,H,D), with two key/value blocks per head.
        gen = torch.Generator().manual_seed(43)
        shape = (2, 32, 2, 16)
        q, k, v, dout = [torch.randn(shape, generator=gen).transpose(1, 2) for _ in range(4)]
        self.assertFalse(q.is_contiguous())
        for got, want in zip(backward(q, k, v, dout), sdpa_grads(q, k, v, dout, is_causal=True)):
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)

    def test_first_query_gradient_ignores_next_key(self):
        # Lean counterpart: Check.lean lookahead_fails.
        q = dout = torch.ones((1, 1, 2, 1))
        kv = torch.tensor([[[[0.], [1.]]]])
        dq = backward(q, kv, kv, dout)[0]
        lookahead = torch.ones(2, 2, dtype=torch.bool).tril(diagonal=1)
        wrong = sdpa_grads(q, kv, kv, dout, attn_mask=lookahead)[0]
        torch.testing.assert_close(dq, sdpa_grads(q, kv, kv, dout, is_causal=True)[0])
        self.assertEqual(dq[0, 0, 0, 0].item(), 0.0)
        self.assertGreater(wrong[0, 0, 0, 0].item(), 0.1)

    def test_host_contract(self):
        x = torch.ones(1, 1, 2, 2)
        for args in ((x[0],) * 4, (x, x, x, x[:, :, :1]), (x, x.half(), x, x),
                     (x[:, :, :0],) * 4, (torch.ones(1, 1, 3, 2),) * 4):
            with self.subTest(), self.assertRaises(ValueError):
                backward(*args)


if __name__ == "__main__":
    unittest.main()
