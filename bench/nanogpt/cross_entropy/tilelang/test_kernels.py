"""Pure-Python CPU unit tests for TileLang nanoGPT cross-entropy (#215).

Runs cleanly under stdlib Python (no GPU or TileLang/PyTorch wheel required):
1. Simulates the exact TileLang stage formulas (`cross_entropy_row_fwd`,
   `cross_entropy_mean`, `cross_entropy_bwd`, and negative control
   `cross_entropy_mean_count_all`) using base-2 `exp2`/`log2` with `[1/ln2, ln2]`.
2. Checks mixed active+ignored batches, all-ignored batches (`activeCount = 0`),
   multi-active batches matching `Spec.lean` & `Check.lean`, and finite-difference
   gradient checks.
3. Checks the mandatory negative example: counting ignored rows in the mean
   (`cross_entropy_mean_count_all`) strictly disagrees with `Spec.forward` and
   `Spec.backward`, as does using `ignore_index = -100`.
4. Runs `check_correspondence.run_self_test()`.
"""
import math
import sys
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence as corr


LN2 = math.log(2.0)
LOG2E = 1.0 / LN2


def tilelang_row_fwd(logits: list[list[float]], targets: list[int], ignore_index: int = -1):
    row_loss, active, lse_list = [], [], []
    for x, y in zip(logits, targets, strict=True):
        m = max(x)
        e = [2.0 ** ((xc - m) * LOG2E) for xc in x]
        s = sum(e)
        yv = sum(xc if c == y else 0.0 for c, xc in enumerate(x))
        lse = math.log2(s) * LN2 + m
        is_active = y != ignore_index
        lse_list.append(lse)
        row_loss.append((lse - yv) if is_active else 0.0)
        active.append(1.0 if is_active else 0.0)
    return row_loss, active, lse_list


def tilelang_mean(row_loss: list[float], active: list[float]):
    total_loss = sum(row_loss)
    total_cnt = sum(active)
    out = (total_loss / total_cnt) if total_cnt > 0.0 else 0.0
    return out, total_cnt


def tilelang_mean_count_all(row_loss: list[float]):
    total_loss = sum(row_loss)
    total_cnt = float(len(row_loss))
    return total_loss / total_cnt, total_cnt


def tilelang_bwd(
    logits: list[list[float]],
    targets: list[int],
    lse_list: list[float],
    dloss: float,
    active_count: float,
    ignore_index: int = -1,
):
    scale = (dloss / active_count) if active_count > 0.0 else 0.0
    d_logits = []
    for x, y, lse in zip(logits, targets, lse_list, strict=True):
        is_active = y != ignore_index
        row_grad = []
        for c, xc in enumerate(x):
            prob = 2.0 ** ((xc - lse) * LOG2E)
            one_hot = 1.0 if c == y else 0.0
            row_grad.append(((prob - one_hot) * scale) if is_active else 0.0)
        d_logits.append(row_grad)
    return d_logits


class TileLangCrossEntropyTest(unittest.TestCase):
    def test_mixed_active_and_ignored_batch(self):
        # Matches Spec.lean `logits2`, `targets2Mixed`
        logits = [[0.0, 1.0], [3.0, -2.0]]
        targets = [0, -1]
        row_loss, active, lse = tilelang_row_fwd(logits, targets)
        out, cnt = tilelang_mean(row_loss, active)
        d_logits = tilelang_bwd(logits, targets, lse, 1.0, cnt)

        expected_loss = math.log(1.0 + math.e)
        self.assertEqual(cnt, 1.0)
        self.assertAlmostEqual(out, expected_loss, places=14)
        p0 = 1.0 / (1.0 + math.e)
        p1 = math.e / (1.0 + math.e)
        self.assertAlmostEqual(d_logits[0][0], p0 - 1.0, places=14)
        self.assertAlmostEqual(d_logits[0][1], p1, places=14)
        self.assertEqual(d_logits[1], [0.0, 0.0])

    def test_two_active_one_ignored_batch(self):
        # Matches Spec.lean `logits3`, `targets3`
        logits = [[0.0, 1.0, 2.0], [1.0, 0.0, 0.0], [5.0, 5.0, 5.0]]
        targets = [2, 0, -1]
        row_loss, active, lse = tilelang_row_fwd(logits, targets)
        out, cnt = tilelang_mean(row_loss, active)
        d_logits = tilelang_bwd(logits, targets, lse, 3.0, cnt)

        expected_loss = (
            (math.log(1.0 + math.e + math.e ** 2) - 2.0)
            + (math.log(math.e + 2.0) - 1.0)
        ) / 2.0
        self.assertEqual(cnt, 2.0)
        self.assertAlmostEqual(out, expected_loss, places=14)
        self.assertAlmostEqual(d_logits[1][0], 3.0 * (math.e / (math.e + 2.0) - 1.0) / 2.0, places=14)
        self.assertEqual(d_logits[2], [0.0, 0.0, 0.0])

    def test_all_ignored_batch(self):
        logits = [[0.0, 1.0], [3.0, -2.0]]
        targets = [-1, -1]
        row_loss, active, lse = tilelang_row_fwd(logits, targets)
        out, cnt = tilelang_mean(row_loss, active)
        d_logits = tilelang_bwd(logits, targets, lse, 1.0, cnt)

        self.assertEqual(cnt, 0.0)
        self.assertEqual(out, 0.0)
        self.assertEqual(d_logits, [[0.0, 0.0], [0.0, 0.0]])

    def test_negative_count_all_disagrees_forward_and_backward(self):
        logits = [[0.0, 1.0], [3.0, -2.0]]
        targets = [0, -1]
        row_loss, active, lse = tilelang_row_fwd(logits, targets)
        out_ok, cnt_ok = tilelang_mean(row_loss, active)
        grad_ok = tilelang_bwd(logits, targets, lse, 1.0, cnt_ok)

        out_bad, cnt_bad = tilelang_mean_count_all(row_loss)
        grad_bad = tilelang_bwd(logits, targets, lse, 1.0, cnt_bad)

        self.assertEqual(cnt_ok, 1.0)
        self.assertEqual(cnt_bad, 2.0)
        self.assertAlmostEqual(out_bad, out_ok / 2.0, places=14)
        self.assertNotAlmostEqual(out_bad, out_ok, places=6)
        self.assertAlmostEqual(grad_bad[0][0], grad_ok[0][0] / 2.0, places=14)
        self.assertNotAlmostEqual(grad_bad[0][0], grad_ok[0][0], places=6)

    def test_negative_wrong_ignore_index_100(self):
        logits = [[0.0, 1.0], [3.0, -2.0]]
        targets = [0, -1]
        rl_ok, act_ok, _ = tilelang_row_fwd(logits, targets, ignore_index=-1)
        out_ok, _ = tilelang_mean(rl_ok, act_ok)
        rl_bad, act_bad, _ = tilelang_row_fwd(logits, targets, ignore_index=-100)
        out_bad, cnt_bad = tilelang_mean(rl_bad, act_bad)
        self.assertEqual(cnt_bad, 2.0)
        self.assertNotAlmostEqual(out_bad, out_ok, places=6)

    def test_finite_difference_gradient(self):
        logits = [[0.2, -0.5, 1.1], [-0.3, 0.7, 0.4], [2.0, -1.0, 0.0]]
        targets = [2, 1, -1]
        dloss = 2.5
        row_loss, active, lse = tilelang_row_fwd(logits, targets)
        _, cnt = tilelang_mean(row_loss, active)
        grad = tilelang_bwd(logits, targets, lse, dloss, cnt)
        eps = 1e-6
        for i in range(len(logits)):
            for c in range(len(logits[0])):
                plus = [row[:] for row in logits]
                minus = [row[:] for row in logits]
                plus[i][c] += eps
                minus[i][c] -= eps
                lp, ap, _ = tilelang_row_fwd(plus, targets)
                lm, am, _ = tilelang_row_fwd(minus, targets)
                fp, _ = tilelang_mean(lp, ap)
                fm, _ = tilelang_mean(lm, am)
                num_grad = dloss * (fp - fm) / (2.0 * eps)
                self.assertAlmostEqual(grad[i][c], num_grad, places=6)

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
