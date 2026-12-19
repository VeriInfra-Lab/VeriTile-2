"""Unit tests for TileLang grouped AdamW and coupled-L2 negative control (#217).

Runs cleanly under stdlib Python (no GPU or TileLang/PyTorch wheel required):
1. Evaluates the exact TileLang scalar formulas (`adamw_step` and
   `adamw_coupled_l2_step`) across rank-2 (decayed) and rank-1 (non-decayed)
   parameter groups, nonzero initial moments, and multi-step bias correction.
2. Verifies exact concrete witness values matching `Check.lean` and proves
   strict separation between decoupled AdamW and coupled L2 weight decay on
   parameters, first moments, and second moments.
3. Runs the source AST correspondence check and all 6 negative mutation controls
   in `check_correspondence.py`.
"""
import sys
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence as corr


def make_cfg(step: int, rank: int, lr: float, weight_decay: float, beta1: float, beta2: float, eps: float):
    decay = weight_decay if rank >= 2 else 0.0
    return (lr, decay, beta1, beta2, 1.0 - beta1 ** step, 1.0 - beta2 ** step, eps)


def tilelang_adamw_scalar(p: float, g: float, m: float, v: float, cfg):
    m1 = cfg[2] * m + (1.0 - cfg[2]) * g
    v1 = cfg[3] * v + (1.0 - cfg[3]) * (g * g)
    p1 = p * (1.0 - cfg[0] * cfg[1]) - cfg[0] * (m1 / cfg[4]) / ((v1 / cfg[5]) ** 0.5 + cfg[6])
    return p1, m1, v1


def tilelang_coupled_l2_scalar(p: float, g: float, m: float, v: float, cfg):
    g_eff = g + cfg[1] * p
    m1 = cfg[2] * m + (1.0 - cfg[2]) * g_eff
    v1 = cfg[3] * v + (1.0 - cfg[3]) * (g_eff * g_eff)
    p1 = p - cfg[0] * (m1 / cfg[4]) / ((v1 / cfg[5]) ** 0.5 + cfg[6])
    return p1, m1, v1


class TileLangAdamWTest(unittest.TestCase):
    def test_exact_concrete_witnesses(self):
        cfg_r2 = make_cfg(step=1, rank=2, lr=0.25, weight_decay=0.5, beta1=0.5, beta2=0.5, eps=1.0)
        cfg_r1 = make_cfg(step=1, rank=1, lr=0.25, weight_decay=0.5, beta1=0.5, beta2=0.5, eps=1.0)

        # Element 0: p=2, g=1, m=0, v=0 (rank 2 -> 13/8, 1/2, 1/2; rank 1 -> 15/8, 1/2, 1/2)
        self.assertEqual(tilelang_adamw_scalar(2.0, 1.0, 0.0, 0.0, cfg_r2), (13 / 8, 0.5, 0.5))
        self.assertEqual(tilelang_adamw_scalar(2.0, 1.0, 0.0, 0.0, cfg_r1), (15 / 8, 0.5, 0.5))

        # Element 1: p=4, g=0, m=1, v=1 (nonzero initial moments -> 27/8, 1/2, 1/2)
        self.assertEqual(tilelang_adamw_scalar(4.0, 0.0, 1.0, 1.0, cfg_r2), (27 / 8, 0.5, 0.5))

        # Matrix vs vector isolates decoupled decay: -(lr * wd * p)
        p_mat, m_mat, v_mat = tilelang_adamw_scalar(2.0, 1.0, 0.0, 0.0, cfg_r2)
        p_vec, m_vec, v_vec = tilelang_adamw_scalar(2.0, 1.0, 0.0, 0.0, cfg_r1)
        self.assertEqual(p_mat - p_vec, -(0.25 * 0.5 * 2.0))
        self.assertEqual((m_mat, v_mat), (m_vec, v_vec))

    def test_coupled_l2_fails_decoupled_spec(self):
        # Zero gradient, nonzero parameter & eps=1: exact dyadic separation on all three cells
        cfg = make_cfg(step=1, rank=2, lr=0.25, weight_decay=0.5, beta1=0.5, beta2=0.5, eps=1.0)
        p_aw, m_aw, v_aw = tilelang_adamw_scalar(2.0, 0.0, 0.0, 0.0, cfg)
        p_l2, m_l2, v_l2 = tilelang_coupled_l2_scalar(2.0, 0.0, 0.0, 0.0, cfg)
        self.assertEqual((p_aw, m_aw, v_aw), (7 / 4, 0.0, 0.0))
        self.assertEqual((p_l2, m_l2, v_l2), (15 / 8, 0.5, 0.5))
        self.assertNotEqual(p_l2, p_aw)
        self.assertNotEqual(m_l2, m_aw)
        self.assertNotEqual(v_l2, v_aw)

        # Nonzero gradient g=1, wd=1.5, eps=0: exact dyadic separation on all three cells
        cfg2 = make_cfg(step=1, rank=2, lr=0.25, weight_decay=1.5, beta1=0.5, beta2=0.5, eps=0.0)
        p_aw2, m_aw2, v_aw2 = tilelang_adamw_scalar(2.0, 1.0, 0.0, 0.0, cfg2)
        p_l2_2, m_l2_2, v_l2_2 = tilelang_coupled_l2_scalar(2.0, 1.0, 0.0, 0.0, cfg2)
        self.assertEqual((p_aw2, m_aw2, v_aw2), (1.0, 0.5, 0.5))
        self.assertEqual((p_l2_2, m_l2_2, v_l2_2), (7 / 4, 2.0, 8.0))
        self.assertNotEqual(p_l2_2, p_aw2)
        self.assertNotEqual(m_l2_2, m_aw2)
        self.assertNotEqual(v_l2_2, v_aw2)

        # Rank < 2 (decay = 0): coupled L2 and decoupled AdamW coincide
        cfg_nd = make_cfg(step=3, rank=1, lr=0.01, weight_decay=0.1, beta1=0.9, beta2=0.95, eps=1e-8)
        self.assertEqual(
            tilelang_adamw_scalar(1.5, -0.3, 0.2, 0.4, cfg_nd),
            tilelang_coupled_l2_scalar(1.5, -0.3, 0.2, 0.4, cfg_nd),
        )

    def test_multistep_bias_correction(self):
        p, m, v = 1.5, -0.25, 0.5
        for step, lr, g in [(2, 0.02, 0.75), (3, 0.005, -0.5)]:
            cfg = make_cfg(step=step, rank=2, lr=lr, weight_decay=0.1, beta1=0.9, beta2=0.95, eps=1e-8)
            p_aw, m_aw, v_aw = tilelang_adamw_scalar(p, g, m, v, cfg)
            m_ref = 0.9 * m + 0.1 * g
            v_ref = 0.95 * v + 0.05 * (g * g)
            m_hat = m_ref / (1.0 - 0.9 ** step)
            v_hat = v_ref / (1.0 - 0.95 ** step)
            p_ref = p - lr * 0.1 * p - lr * m_hat / (v_hat ** 0.5 + 1e-8)
            self.assertAlmostEqual(p_aw, p_ref, places=15)
            self.assertAlmostEqual(m_aw, m_ref, places=15)
            self.assertAlmostEqual(v_aw, v_ref, places=15)
            p, m, v = p_aw, m_aw, v_aw

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
