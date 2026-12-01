"""Run on a CPU with TRITON_INTERPRET=1 or directly on a CUDA device."""
import os
import unittest

import torch

from adamw import step_


class GroupedAdamW(unittest.TestCase):
    def setUp(self):
        self.device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
        torch.manual_seed(216)

    def check_schedule(self, shape, start_step, betas, rates):
        p = torch.randn(shape, device=self.device)
        m = torch.randn_like(p)
        v = torch.rand_like(p) + 0.2
        ref = torch.nn.Parameter(p.clone())
        decay = 0.1 if len(shape) >= 2 else 0.0
        opt = torch.optim.AdamW([ref], lr=rates[0], betas=betas, eps=1e-8,
                                weight_decay=decay, foreach=False, fused=False)
        state = opt.state[ref]
        state.update(step=torch.tensor(float(start_step - 1)),
                     exp_avg=m.clone(), exp_avg_sq=v.clone())
        for step, lr in enumerate(rates, start_step):
            grad = torch.randn_like(p)
            saved_grad = grad.clone()
            opt.param_groups[0]["lr"] = lr
            ref.grad = grad
            opt.step()
            step_(p, grad, m, v, step=step, lr=lr, betas=betas,
                  eps=1e-8, weight_decay=0.1)
            for actual, expected in ((p, ref), (m, state["exp_avg"]), (v, state["exp_avg_sq"])):
                torch.testing.assert_close(actual, expected, rtol=2e-6, atol=4e-7)
            self.assertTrue(torch.equal(grad, saved_grad))

    def test_groups_and_noninitial_state(self):
        for shape in [(), (6,), (2, 3), (2, 1, 3)]:
            with self.subTest(shape=shape):
                self.check_schedule(shape, 3, (0.9, 0.95), [0.02, 0.003])

    def test_first_step_and_previous_draft_shape(self):
        # The historical 32-by-512 FP32 result used BF16 inputs and rounded
        # constants for its first step. Compare to the documented algorithm
        # at the same shape with BF16-representable gradients.
        shape = (32, 512)
        p = torch.full(shape, 2.0, device=self.device)
        g = torch.tensor([0.5, -0.25, 0.0, 1.0], device=self.device,
                         dtype=torch.bfloat16).float().repeat(p.numel() // 4).reshape(shape)
        m, v = torch.zeros_like(p), torch.zeros_like(p)
        step_(p, g, m, v, step=1, lr=1e-3, betas=(0.9, 0.999),
              eps=1e-8, weight_decay=1e-2)
        expected = 2 * (1 - 1e-5) - 1e-3 * g / (g.abs() + 1e-8)
        torch.testing.assert_close(p, expected, atol=3e-7, rtol=1e-6)
        # Both local_adamw_multi_* Contract.output definitions at 84e769e4
        # share these literal coefficients. Compare within FP32 precision.
        draft_g = g.double()
        draft_m = draft_g * (4999999999999999 / 50000000000000000)
        draft_v = draft_g.square() * (10000000000000009 / 10000000000000000000)
        draft_denom = draft_v.sqrt() / (6324555320336761 / 200000000000000000) + 1e-8
        draft_p = 2 * (99999 / 100000) - (5000000000000001 / 500000000000000000) * draft_m / draft_denom
        torch.testing.assert_close(p, draft_p.float(), atol=3e-7, rtol=1e-6)
        torch.testing.assert_close(m, 0.1 * g)
        torch.testing.assert_close(v, 0.001 * g.square(), rtol=2e-5, atol=1e-8)

    def test_empty_and_invalid_calls(self):
        args = dict(step=1, lr=0.001, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
        inputs = [torch.empty(0, device=self.device) for _ in range(4)]
        step_(*inputs, **args)
        for overrides in ({"step": 0}, {"eps": -1.0}, {"lr": -1.0}, {"betas": (1.0, 0.95)}):
            with self.assertRaises(ValueError):
                step_(*inputs, **(args | overrides))
        p, g, m, v = [torch.ones(2, device=self.device) for _ in range(4)]
        with self.assertRaises(ValueError):
            step_(p, g, p, v, **args)
        with self.assertRaises(ValueError):
            step_(p, g[:1], m, v, **args)
        storage = torch.ones(8, device=self.device)
        with self.assertRaises(ValueError):
            step_(storage[:2], storage[1:3], storage[4:6], storage[6:], **args)
        # Shared backing storage is valid when all four byte ranges are disjoint.
        step_(*storage.split(2), **(args | {"eps": 0}))
        self.assertTrue(torch.isfinite(storage).all().item())
        self.assertTrue(torch.all(storage[:2] < 1).item())


if __name__ == "__main__":
    unittest.main()
