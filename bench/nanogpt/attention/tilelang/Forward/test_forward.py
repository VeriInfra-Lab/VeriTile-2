"""Pure-Python CPU unit tests for TileLang causal attention forward (#208).

Runs cleanly under stdlib Python (no GPU, PyTorch, or TileLang wheel required):
1. Simulates the exact `example_mha_fwd_bhsd.py` online-softmax tiled forward
   algorithm (including causal block-skip `loop_range`, `Q @ K^T`, `exp2` with
   `log2(e)`, `reduce_sum`, rescaling `acc_o`, `P @ V`, and final `logsum`
   normalization) for both `is_causal=True` and `is_causal=False`.
2. Verifies exact agreement (to machine precision) between the tiled algorithm
   (using exact `1 / ln 2`) and naive `Spec.sdpa` across multi-batch, multi-head,
   multi-tile, and tail-padded geometries, plus quantifies the tiny approximation
   delta from upstream's 8-decimal `1.44269504` literal.
3. Verifies exact numerical values for the multi-tile concrete witness and
   non-causal negative control in `Check.lean`.
4. Runs `check_correspondence.run_self_test()` (Git blob verification, AST
   correspondence, and all 8 negative mutation controls).
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence as corr


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def naive_sdpa(Q, K, V, *, is_causal: bool):
    """Reference SDPA matching `bench/nanogpt/attention/Spec.lean`."""
    B = len(Q)
    H = len(Q[0])
    T = len(Q[0][0])
    D = len(Q[0][0][0])
    scale = 1.0 / math.sqrt(D)
    out = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    for b in range(B):
        for h in range(H):
            for i in range(T):
                weights = []
                for j in range(T):
                    if (not is_causal) or j <= i:
                        dot = sum(Q[b][h][i][e] * K[b][h][j][e] for e in range(D))
                        weights.append(math.exp(scale * dot))
                    else:
                        weights.append(0.0)
                denom = sum(weights)
                for d in range(D):
                    out[b][h][i][d] = sum(weights[j] * V[b][h][j][d] for j in range(T)) / denom
    return out


def tilelang_flashattn_sim(
    Q, K, V, *, is_causal: bool, block_M: int, block_N: int, log2e: float | None = None
):
    """Exact step-for-step simulation of `example_mha_fwd_bhsd.py` (`seq_q == seq_kv == T`)."""
    B = len(Q)
    H = len(Q[0])
    T = len(Q[0][0])
    D = len(Q[0][0][0])
    if log2e is None:
        log2e = 1.0 / math.log(2.0)
    scale = (1.0 / D) ** 0.5 * log2e
    neg_inf = float("-inf")
    out = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]

    num_q_blocks = cdiv(T, block_M)
    num_kv_blocks = cdiv(T, block_N)

    for bz in range(B):
        for by in range(H):
            for bx in range(num_q_blocks):
                # T.copy(Q[bz, by, bx*block_M:(bx+1)*block_M, :], Q_shared)
                Q_shared = [
                    [Q[bz][by][bx * block_M + i][d] if bx * block_M + i < T else 0.0 for d in range(D)]
                    for i in range(block_M)
                ]
                # T.fill(acc_o, 0); T.fill(logsum, 0); T.fill(scores_max, -inf)
                acc_o = [[0.0 for _ in range(D)] for _ in range(block_M)]
                logsum = [0.0 for _ in range(block_M)]
                scores_max = [neg_inf for _ in range(block_M)]

                loop_range = (
                    min(num_kv_blocks, cdiv((bx + 1) * block_M, block_N))
                    if is_causal
                    else num_kv_blocks
                )

                for k in range(loop_range):
                    K_shared = [
                        [K[bz][by][k * block_N + j][d] if k * block_N + j < T else 0.0 for d in range(D)]
                        for j in range(block_N)
                    ]
                    if is_causal:
                        acc_s = [
                            [0.0 if (bx * block_M + i) >= (k * block_N + j) else neg_inf for j in range(block_N)]
                            for i in range(block_M)
                        ]
                    else:
                        acc_s = [
                            [neg_inf if (k * block_N + j) >= T else 0.0 for j in range(block_N)]
                            for i in range(block_M)
                        ]
                    # T.gemm(Q_shared, K_shared, acc_s, transpose_B=True)
                    for i in range(block_M):
                        for j in range(block_N):
                            if acc_s[i][j] != neg_inf:
                                acc_s[i][j] += sum(Q_shared[i][e] * K_shared[j][e] for e in range(D))

                    scores_max_prev = list(scores_max)
                    scores_max = [neg_inf for _ in range(block_M)]
                    for i in range(block_M):
                        m = scores_max[i]
                        for j in range(block_N):
                            if acc_s[i][j] > m:
                                m = acc_s[i][j]
                        scores_max[i] = max(m, scores_max_prev[i])

                    scores_scale = [
                        0.0
                        if scores_max_prev[i] == neg_inf
                        else (2.0 ** (scores_max_prev[i] * scale - scores_max[i] * scale))
                        for i in range(block_M)
                    ]
                    for i in range(block_M):
                        for j in range(block_N):
                            if acc_s[i][j] == neg_inf:
                                acc_s[i][j] = 0.0
                            else:
                                acc_s[i][j] = 2.0 ** (acc_s[i][j] * scale - scores_max[i] * scale)
                    scores_sum = [sum(acc_s[i]) for i in range(block_M)]
                    for i in range(block_M):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    acc_s_cast = [list(row) for row in acc_s]
                    for i in range(block_M):
                        for d in range(D):
                            acc_o[i][d] *= scores_scale[i]

                    V_shared = [
                        [V[bz][by][k * block_N + j][d] if k * block_N + j < T else 0.0 for d in range(D)]
                        for j in range(block_N)
                    ]
                    # T.gemm(acc_s_cast, V_shared, acc_o)
                    for i in range(block_M):
                        for d in range(D):
                            acc_o[i][d] += sum(acc_s_cast[i][j] * V_shared[j][d] for j in range(block_N))

                for i in range(block_M):
                    for d in range(D):
                        acc_o[i][d] /= logsum[i]
                    if bx * block_M + i < T:
                        for d in range(D):
                            out[bz][by][bx * block_M + i][d] = acc_o[i][d]
    return out


class TileLangCausalForwardTest(unittest.TestCase):
    def test_multitile_exact_and_tail_geometries(self):
        rng = random.Random(208)
        geometries = [
            (1, 1, 4, 2, 2, 2),   # exact 2x2 tiles
            (2, 3, 6, 4, 2, 2),   # multi-batch, multi-head, 3x3 tiles
            (1, 2, 7, 3, 4, 2),   # query and KV tails
            (1, 1, 5, 4, 2, 4),   # block_M < block_N with tails
        ]
        for B, H, T, D, block_M, block_N in geometries:
            Q = [[[[rng.uniform(-1.5, 1.5) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
            K = [[[[rng.uniform(-1.5, 1.5) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
            V = [[[[rng.uniform(-2.0, 2.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
            for is_causal in (True, False):
                ref = naive_sdpa(Q, K, V, is_causal=is_causal)
                sim = tilelang_flashattn_sim(Q, K, V, is_causal=is_causal, block_M=block_M, block_N=block_N)
                for b in range(B):
                    for h in range(H):
                        for i in range(T):
                            for d in range(D):
                                self.assertAlmostEqual(sim[b][h][i][d], ref[b][h][i][d], places=12)

    def test_upstream_log2e_literal_constant_boundary(self):
        # Quantify the tiny constant-approximation delta between 1.44269504 and 1 / ln 2.
        rng = random.Random(42)
        B, H, T, D = 1, 1, 4, 4
        Q = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        K = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        V = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        exact = tilelang_flashattn_sim(Q, K, V, is_causal=True, block_M=2, block_N=2)
        approx = tilelang_flashattn_sim(Q, K, V, is_causal=True, block_M=2, block_N=2, log2e=1.44269504)
        max_err = max(
            abs(exact[0][0][i][d] - approx[0][0][i][d]) for i in range(T) for d in range(D)
        )
        self.assertLess(max_err, 1e-7)

    def test_check_lean_multitile_witness_and_negative_control(self):
        # Matches the concrete B=1, H=1, T=4, D=1 (or D=4 with sqrt(4)=2) multi-tile witness:
        # B=1, H=1, T=4, D=4, block_M=2, block_N=2 so defaultScale(4) = 1/2!
        Q = [[[[2.0, 0.0, 0.0, 0.0] for _ in range(4)]]]
        K = [[[[0.0, 0.0, 0.0, 0.0],
               [1.0, 0.0, 0.0, 0.0],
               [2.0, 0.0, 0.0, 0.0],
               [10.0, 0.0, 0.0, 0.0]]]]
        V = [[[[1.0, 10.0, 0.0, 0.0],
               [3.0, 20.0, 0.0, 0.0],
               [5.0, 30.0, 0.0, 0.0],
               [100.0, 40.0, 0.0, 0.0]]]]
        causal = tilelang_flashattn_sim(Q, K, V, is_causal=True, block_M=2, block_N=2)
        noncausal = tilelang_flashattn_sim(Q, K, V, is_causal=False, block_M=2, block_N=2)
        # Row 0 sees only key 0 -> V[0] = [1, 10, 0, 0]
        self.assertAlmostEqual(causal[0][0][0][0], 1.0, places=12)
        # Row 1 sees keys {0, 1} with scaled scores [0, 1] -> (1 + 3*e)/(1 + e) in (2, 3)
        expected_row1 = (1.0 + 3.0 * math.e) / (1.0 + math.e)
        self.assertAlmostEqual(causal[0][0][1][0], expected_row1, places=12)
        self.assertGreater(causal[0][0][1][0], 2.0)
        self.assertLess(causal[0][0][1][0], 3.0)
        # Row 2 (second query tile bx=1, spans BOTH KV tiles k=0 and k=1!) sees keys {0, 1, 2}
        # with scaled scores [0, 1, 2] -> (1 + 3*e + 5*e^2)/(1 + e + e^2) in (3, 5)
        expected_row2 = (1.0 + 3.0 * math.e + 5.0 * math.e ** 2) / (1.0 + math.e + math.e ** 2)
        self.assertAlmostEqual(causal[0][0][2][0], expected_row2, places=12)
        self.assertGreater(causal[0][0][2][0], 3.0)
        self.assertLess(causal[0][0][2][0], 5.0)
        # Non-causal negative control on row 2 sees future key 3 (scaled score 10, V=100) -> > 90
        self.assertGreater(noncausal[0][0][2][0], 90.0)
        self.assertNotAlmostEqual(causal[0][0][2][0], noncausal[0][0][2][0], places=1)

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
