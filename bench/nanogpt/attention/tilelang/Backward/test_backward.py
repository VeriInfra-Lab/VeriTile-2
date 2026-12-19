"""Pure-Python CPU unit tests for TileLang causal attention backward (#209).

Runs cleanly under stdlib Python (no GPU, PyTorch, or TileLang wheel required):
1. Reference causal/non-causal SDPA forward (`naive_sdpa_and_lse`) and closed-form
   backward (`attention_backward_ref`) matching `bench/nanogpt/attention/Spec.lean`.
2. Step-for-step 3-stage simulation of upstream `example_mha_bwd_bhsd.py`
   (`flashattn_bwd_preprocess` -> `flashattn_bwd` with `loop_st` block-skip,
   `exp2`, causal mask `by*block_M + i <= k*block_N + j`, and `atomic_add`
   emissions -> `flashattn_bwd_postprocess`).
3. Verifies exact agreement (to 1e-12) between the 3-stage TileLang simulation
   (using exact `1 / ln 2`) and `attention_backward_ref` across multi-batch,
   multi-head, square and non-square `(block_M, block_N)` geometries, AND
   verifies agreement (within 1e-6) against central finite differences of
   `naive_sdpa_and_lse`!
4. Quantifies the tiny approximation delta from upstream's 8-decimal `1.44269504`
   literal vs exact `1 / ln 2`.
5. Verifies exact rational values for all concrete witnesses and negative
   controls in `Check.lean`:
   - Causal `dQ[0,0]=0`, `dQ[1,0]=1/8`, `dK[1,1]=95/288`, `dV[1,0]=13/12`
   - Non-causal lookahead negative control (`dQ[0,0]=3/32 != 0`)
   - Missing-`Delta` negative control (`dQ[1,0]=1/4 != 1/8`)
   - Contract-side `mutContractNoCausal` negative control (`dQ[0,0]=1/2 != 0`)
6. Verifies exact permutation invariance of `dQ` `atomic_add` emissions across
   forward, reversed, and shuffled CTA emission orderings.
7. Runs `check_correspondence.run_self_test()` (Git blob verification, 3-kernel
   AST correspondence, 11 negative source mutations, and `Correspondence.lean` audit).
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


def naive_sdpa_and_lse(Q, K, V, *, is_causal: bool):
    """Reference SDPA output `O` and natural-base `lse` matching `Spec.lean`."""
    B = len(Q)
    H = len(Q[0])
    T = len(Q[0][0])
    D = len(Q[0][0][0])
    scale = 1.0 / math.sqrt(D)
    O = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    lse_nat = [[[0.0 for _ in range(T)] for _ in range(H)] for _ in range(B)]
    for b in range(B):
        for h in range(H):
            for i in range(T):
                scores = []
                for j in range(T):
                    if (not is_causal) or j <= i:
                        dot = sum(Q[b][h][i][e] * K[b][h][j][e] for e in range(D))
                        scores.append(scale * dot)
                    else:
                        scores.append(None)
                m = max(s for s in scores if s is not None)
                exps = [0.0 if s is None else math.exp(s - m) for s in scores]
                denom = sum(exps)
                lse_nat[b][h][i] = m + math.log(denom)
                for d in range(D):
                    O[b][h][i][d] = sum(exps[j] * V[b][h][j][d] for j in range(T)) / denom
    return O, lse_nat


def attention_backward_ref(Q, K, V, dO, lse_nat, *, is_causal: bool):
    """Exact closed-form backward matching `attentionBackwardReal4DCausal` / `attentionBackwardReal4D`."""
    B = len(Q)
    H = len(Q[0])
    T = len(Q[0][0])
    D = len(Q[0][0][0])
    scale = 1.0 / math.sqrt(D)
    dQ = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    dK = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    dV = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    for b in range(B):
        for h in range(H):
            P = [[0.0 for _ in range(T)] for _ in range(T)]
            dP = [[0.0 for _ in range(T)] for _ in range(T)]
            for i in range(T):
                for j in range(T):
                    if (not is_causal) or j <= i:
                        dot = sum(Q[b][h][i][e] * K[b][h][j][e] for e in range(D))
                        P[i][j] = math.exp(scale * dot - lse_nat[b][h][i])
                    dP[i][j] = sum(dO[b][h][i][e] * V[b][h][j][e] for e in range(D))
            delta = [sum(P[i][j] * dP[i][j] for j in range(T)) for i in range(T)]
            dS = [[P[i][j] * (dP[i][j] - delta[i]) for j in range(T)] for i in range(T)]
            for i in range(T):
                for d in range(D):
                    dQ[b][h][i][d] = scale * sum(dS[i][j] * K[b][h][j][d] for j in range(T))
            for j in range(T):
                for d in range(D):
                    dK[b][h][j][d] = scale * sum(dS[i][j] * Q[b][h][i][d] for i in range(T))
                    dV[b][h][j][d] = sum(P[i][j] * dO[b][h][i][d] for i in range(T))
    return dQ, dK, dV


def tilelang_bwd_preprocess_sim(O, dO, *, blk: int = 32):
    """Exact simulation of `flashattn_bwd_preprocess` (`Delta[b,h,i] = sum_d O[b,h,i,d]*dO[b,h,i,d]`)."""
    B = len(O)
    H = len(O[0])
    T = len(O[0][0])
    D = len(O[0][0][0])
    Delta = [[[0.0 for _ in range(T)] for _ in range(H)] for _ in range(B)]
    for bz in range(B):
        for bx in range(H):
            for by in range(cdiv(T, blk)):
                acc = [[0.0 for _ in range(blk)] for _ in range(blk)]
                for k in range(cdiv(D, blk)):
                    for i in range(blk):
                        for j in range(blk):
                            s = by * blk + i
                            d = k * blk + j
                            if s < T and d < D:
                                acc[i][j] += O[bz][bx][s][d] * dO[bz][bx][s][d]
                delta = [sum(acc[i]) for i in range(blk)]
                for i in range(blk):
                    if by * blk + i < T:
                        Delta[bz][bx][by * blk + i] = delta[i]
    return Delta


def tilelang_bwd_main_sim(
    Q,
    K,
    V,
    dO,
    lse_base2,
    Delta,
    *,
    is_causal: bool,
    block_M: int,
    block_N: int,
    log2e: float | None = None,
    emission_order: str = "forward",
):
    """Exact step-for-step simulation of `flashattn_bwd` (`example_mha_bwd_bhsd.py`)."""
    B = len(Q)
    H = len(Q[0])
    T = len(Q[0][0])
    D = len(Q[0][0][0])
    if log2e is None:
        log2e = 1.0 / math.log(2.0)
    sm_scale = (1.0 / D) ** 0.5
    scale = sm_scale * log2e

    dQ = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    dK = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    dV = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    emissions: list[tuple[int, int, int, int, float]] = []

    num_kv_blocks = cdiv(T, block_M)
    num_q_blocks = cdiv(T, block_N)

    for bz in range(B):
        for bx in range(H):
            for by in range(num_kv_blocks):
                K_shared = [
                    [K[bz][bx][by * block_M + i][d] if by * block_M + i < T else 0.0 for d in range(D)]
                    for i in range(block_M)
                ]
                V_shared = [
                    [V[bz][bx][by * block_M + i][d] if by * block_M + i < T else 0.0 for d in range(D)]
                    for i in range(block_M)
                ]
                dv = [[0.0 for _ in range(D)] for _ in range(block_M)]
                dk = [[0.0 for _ in range(D)] for _ in range(block_M)]

                loop_st = (by * block_M) // block_N if is_causal else 0
                loop_ed = num_q_blocks

                for k in range(loop_st, loop_ed):
                    q = [
                        [Q[bz][bx][k * block_N + j][d] if k * block_N + j < T else 0.0 for d in range(D)]
                        for j in range(block_N)
                    ]
                    # T.gemm(K_shared, q, qkT, transpose_B=True)
                    qkT = [
                        [sum(K_shared[i][e] * q[j][e] for e in range(D)) for j in range(block_N)]
                        for i in range(block_M)
                    ]
                    lse_shared = [
                        lse_base2[bz][bx][k * block_N + j] if k * block_N + j < T else 0.0
                        for j in range(block_N)
                    ]
                    for i in range(block_M):
                        for j in range(block_N):
                            qkT[i][j] = 2.0 ** (qkT[i][j] * scale - lse_shared[j])
                    if is_causal:
                        for i in range(block_M):
                            for j in range(block_N):
                                if not (by * block_M + i <= k * block_N + j):
                                    qkT[i][j] = 0.0

                    do = [
                        [dO[bz][bx][k * block_N + j][d] if k * block_N + j < T else 0.0 for d in range(D)]
                        for j in range(block_N)
                    ]
                    # T.gemm(V_shared, do, dsT, transpose_B=True)
                    dsT = [
                        [sum(V_shared[i][e] * do[j][e] for e in range(D)) for j in range(block_N)]
                        for i in range(block_M)
                    ]
                    # T.gemm(qkT_cast, do, dv)
                    for i in range(block_M):
                        for d in range(D):
                            dv[i][d] += sum(qkT[i][j] * do[j][d] for j in range(block_N))

                    delta = [
                        Delta[bz][bx][k * block_N + j] if k * block_N + j < T else 0.0
                        for j in range(block_N)
                    ]
                    dsT_cast = [
                        [qkT[i][j] * (dsT[i][j] - delta[j]) * sm_scale for j in range(block_N)]
                        for i in range(block_M)
                    ]
                    # T.gemm(dsT_cast, q, dk)
                    for i in range(block_M):
                        for d in range(D):
                            dk[i][d] += sum(dsT_cast[i][j] * q[j][d] for j in range(block_N))
                    # T.gemm(dsT_shared, K_shared, dq, transpose_A=True)
                    dq = [
                        [sum(dsT_cast[m][j] * K_shared[m][d] for m in range(block_M)) for d in range(D)]
                        for j in range(block_N)
                    ]
                    for i in range(block_N):
                        if k * block_N + i < T:
                            for j in range(D):
                                emissions.append((bz, bx, k * block_N + i, j, dq[i][j]))

                for i in range(block_M):
                    if by * block_M + i < T:
                        for d in range(D):
                            dV[bz][bx][by * block_M + i][d] = dv[i][d]
                            dK[bz][bx][by * block_M + i][d] = dk[i][d]

    if emission_order == "reverse":
        emissions = list(reversed(emissions))
    elif emission_order == "shuffle":
        rng = random.Random(20901)
        emissions = list(emissions)
        rng.shuffle(emissions)

    for bz, bx, s, d, val in emissions:
        dQ[bz][bx][s][d] += val

    return dQ, dK, dV


def tilelang_bwd_postprocess_sim(dQ, *, blk: int = 64):
    """Exact simulation of `flashattn_bwd_postprocess` (`dQ_out = dQ`, cast in value model)."""
    B = len(dQ)
    H = len(dQ[0])
    T = len(dQ[0][0])
    D = len(dQ[0][0][0])
    dQ_out = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
    for bz in range(B):
        for by in range(H):
            for bx in range(cdiv(T, blk)):
                for i in range(blk):
                    if bx * blk + i < T:
                        for d in range(D):
                            dQ_out[bz][by][bx * blk + i][d] = dQ[bz][by][bx * blk + i][d]
    return dQ_out


def tilelang_bwd_pipeline_sim(
    Q, K, V, O, dO, lse_nat, *, is_causal: bool, block_M: int, block_N: int,
    log2e: float | None = None, emission_order: str = "forward",
):
    effective_log2e = (1.0 / math.log(2.0)) if log2e is None else log2e
    lse_base2 = [
        [[val * effective_log2e for val in head] for head in batch]
        for batch in lse_nat
    ]
    Delta = tilelang_bwd_preprocess_sim(O, dO)
    dQ, dK, dV = tilelang_bwd_main_sim(
        Q, K, V, dO, lse_base2, Delta,
        is_causal=is_causal, block_M=block_M, block_N=block_N,
        log2e=log2e, emission_order=emission_order,
    )
    dQ_out = tilelang_bwd_postprocess_sim(dQ)
    return dQ_out, dK, dV


def scalar_loss(O, dO) -> float:
    total = 0.0
    for b in range(len(O)):
        for h in range(len(O[0])):
            for i in range(len(O[0][0])):
                for d in range(len(O[0][0][0])):
                    total += O[b][h][i][d] * dO[b][h][i][d]
    return total


def finite_diff_grad(Q, K, V, dO, *, is_causal: bool, eps: float = 1e-6):
    """Central finite differences of `<SDPA(Q, K, V), dO>` wrt Q, K, V."""
    B, H, T, D = len(Q), len(Q[0]), len(Q[0][0]), len(Q[0][0][0])

    def copy4(X):
        return [[[[X[b][h][i][d] for d in range(D)] for i in range(T)] for h in range(H)] for b in range(B)]

    grads = []
    for idx in range(3):
        g = [[[[0.0 for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        for b in range(B):
            for h in range(H):
                for i in range(T):
                    for d in range(D):
                        tensors_p = [copy4(Q), copy4(K), copy4(V)]
                        tensors_m = [copy4(Q), copy4(K), copy4(V)]
                        tensors_p[idx][b][h][i][d] += eps
                        tensors_m[idx][b][h][i][d] -= eps
                        Op, _ = naive_sdpa_and_lse(*tensors_p, is_causal=is_causal)
                        Om, _ = naive_sdpa_and_lse(*tensors_m, is_causal=is_causal)
                        g[b][h][i][d] = (scalar_loss(Op, dO) - scalar_loss(Om, dO)) / (2.0 * eps)
        grads.append(g)
    return tuple(grads)


class TileLangCausalBackwardTest(unittest.TestCase):
    def test_multitile_exact_geometries_causal_and_noncausal(self):
        rng = random.Random(209)
        geometries = [
            (1, 1, 4, 4, 2, 2),   # square 2x2 tiles
            (2, 3, 6, 4, 2, 2),   # multi-batch, multi-head, 3x3 tiles
            (1, 2, 8, 4, 4, 2),   # non-square block_M > block_N
            (1, 2, 8, 4, 2, 4),   # non-square block_M < block_N (active causal loop_st skip)
        ]
        for B, H, T, D, block_M, block_N in geometries:
            Q = [[[[rng.uniform(-1.2, 1.2) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
            K = [[[[rng.uniform(-1.2, 1.2) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
            V = [[[[rng.uniform(-1.5, 1.5) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
            dO = [[[[rng.uniform(-1.5, 1.5) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
            for is_causal in (True, False):
                O, lse_nat = naive_sdpa_and_lse(Q, K, V, is_causal=is_causal)
                ref_dQ, ref_dK, ref_dV = attention_backward_ref(Q, K, V, dO, lse_nat, is_causal=is_causal)
                sim_dQ, sim_dK, sim_dV = tilelang_bwd_pipeline_sim(
                    Q, K, V, O, dO, lse_nat,
                    is_causal=is_causal, block_M=block_M, block_N=block_N,
                )
                for b in range(B):
                    for h in range(H):
                        for i in range(T):
                            for d in range(D):
                                self.assertAlmostEqual(sim_dQ[b][h][i][d], ref_dQ[b][h][i][d], places=12)
                                self.assertAlmostEqual(sim_dK[b][h][i][d], ref_dK[b][h][i][d], places=12)
                                self.assertAlmostEqual(sim_dV[b][h][i][d], ref_dV[b][h][i][d], places=12)

    def test_finite_difference_gradient_check(self):
        rng = random.Random(2092)
        B, H, T, D = 1, 2, 4, 4
        Q = [[[[rng.uniform(-0.8, 0.8) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        K = [[[[rng.uniform(-0.8, 0.8) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        V = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        dO = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        for is_causal in (True, False):
            O, lse_nat = naive_sdpa_and_lse(Q, K, V, is_causal=is_causal)
            sim_dQ, sim_dK, sim_dV = tilelang_bwd_pipeline_sim(
                Q, K, V, O, dO, lse_nat, is_causal=is_causal, block_M=2, block_N=2
            )
            fd_dQ, fd_dK, fd_dV = finite_diff_grad(Q, K, V, dO, is_causal=is_causal)
            for b in range(B):
                for h in range(H):
                    for i in range(T):
                        for d in range(D):
                            self.assertAlmostEqual(sim_dQ[b][h][i][d], fd_dQ[b][h][i][d], places=6)
                            self.assertAlmostEqual(sim_dK[b][h][i][d], fd_dK[b][h][i][d], places=6)
                            self.assertAlmostEqual(sim_dV[b][h][i][d], fd_dV[b][h][i][d], places=6)

    def test_dq_atomic_add_permutation_invariance(self):
        rng = random.Random(2093)
        B, H, T, D = 1, 1, 8, 4
        Q = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        K = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        V = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        dO = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        O, lse_nat = naive_sdpa_and_lse(Q, K, V, is_causal=True)
        dQ_fwd, _, _ = tilelang_bwd_pipeline_sim(
            Q, K, V, O, dO, lse_nat, is_causal=True, block_M=2, block_N=2, emission_order="forward"
        )
        dQ_rev, _, _ = tilelang_bwd_pipeline_sim(
            Q, K, V, O, dO, lse_nat, is_causal=True, block_M=2, block_N=2, emission_order="reverse"
        )
        dQ_shf, _, _ = tilelang_bwd_pipeline_sim(
            Q, K, V, O, dO, lse_nat, is_causal=True, block_M=2, block_N=2, emission_order="shuffle"
        )
        for i in range(T):
            for d in range(D):
                self.assertAlmostEqual(dQ_fwd[0][0][i][d], dQ_rev[0][0][i][d], places=12)
                self.assertAlmostEqual(dQ_fwd[0][0][i][d], dQ_shf[0][0][i][d], places=12)

    def test_upstream_log2e_literal_constant_boundary(self):
        rng = random.Random(2094)
        B, H, T, D = 1, 1, 4, 4
        Q = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        K = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        V = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        dO = [[[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)] for _ in range(H)] for _ in range(B)]
        O, lse_nat = naive_sdpa_and_lse(Q, K, V, is_causal=True)
        ex_dQ, ex_dK, ex_dV = tilelang_bwd_pipeline_sim(
            Q, K, V, O, dO, lse_nat, is_causal=True, block_M=2, block_N=2
        )
        ap_dQ, ap_dK, ap_dV = tilelang_bwd_pipeline_sim(
            Q, K, V, O, dO, lse_nat, is_causal=True, block_M=2, block_N=2, log2e=1.44269504
        )
        max_err = max(
            max(
                abs(ex_dQ[0][0][i][d] - ap_dQ[0][0][i][d]),
                abs(ex_dK[0][0][i][d] - ap_dK[0][0][i][d]),
                abs(ex_dV[0][0][i][d] - ap_dV[0][0][i][d]),
            )
            for i in range(T)
            for d in range(D)
        )
        self.assertLess(max_err, 1e-7)

    def test_check_lean_exact_rational_witnesses_and_negative_controls(self):
        # Matches `qFix`, `kFix`, `vFix`, `dOFix` in `Backward/Check.lean` (B=1, H=1, T=4, D=4).
        Q = [[[[0.0, 1.0, 0.0, 0.0] for _ in range(4)]]]
        K = [[[[0.0, 0.0, 0.0, 0.0],
               [1.0, 0.0, 0.0, 0.0],
               [0.0, 0.0, 0.0, 0.0],
               [0.0, 0.0, 0.0, 0.0]]]]
        V = [[[[0.0, 0.0, 0.0, 0.0],
               [1.0, 0.0, 0.0, 0.0],
               [0.0, 0.0, 0.0, 0.0],
               [0.0, 0.0, 0.0, 0.0]]]]
        dO = [[[[1.0, 0.0, 0.0, 0.0] for _ in range(4)]]]

        # Positive witness 1: causal backward exact rational values
        O_c, lse_c = naive_sdpa_and_lse(Q, K, V, is_causal=True)
        dQ_c, dK_c, dV_c = tilelang_bwd_pipeline_sim(
            Q, K, V, O_c, dO, lse_c, is_causal=True, block_M=2, block_N=2, emission_order="reverse"
        )
        self.assertAlmostEqual(dQ_c[0][0][0][0], 0.0, places=12)
        self.assertAlmostEqual(dQ_c[0][0][1][0], 1.0 / 8.0, places=12)
        self.assertAlmostEqual(dK_c[0][0][1][1], 95.0 / 288.0, places=12)
        self.assertAlmostEqual(dV_c[0][0][1][0], 13.0 / 12.0, places=12)

        # Negative witness 3: non-causal lookahead (3/32 != 0 at dQ[0,0])
        O_nc, lse_nc = naive_sdpa_and_lse(Q, K, V, is_causal=False)
        dQ_nc, _, _ = tilelang_bwd_pipeline_sim(
            Q, K, V, O_nc, dO, lse_nc, is_causal=False, block_M=2, block_N=2, emission_order="reverse"
        )
        self.assertAlmostEqual(dQ_nc[0][0][0][0], 3.0 / 32.0, places=12)
        self.assertNotAlmostEqual(dQ_nc[0][0][0][0], dQ_c[0][0][0][0], places=3)

        # Negative witness 4: missing Delta (Delta = 0 gives 1/4 != 1/8 at dQ[1,0])
        log2e = 1.0 / math.log(2.0)
        lse_c_b2 = [[[val * log2e for val in lse_c[0][0]]]]
        zero_delta = [[[0.0 for _ in range(4)]]]
        dQ_nodel, _, _ = tilelang_bwd_main_sim(
            Q, K, V, dO, lse_c_b2, zero_delta,
            is_causal=True, block_M=2, block_N=2, emission_order="reverse",
        )
        self.assertAlmostEqual(dQ_nodel[0][0][1][0], 1.0 / 4.0, places=12)
        self.assertNotAlmostEqual(dQ_nodel[0][0][1][0], dQ_c[0][0][1][0], places=3)

        # Negative witness 5: contract-side mutContractNoCausal (causal state with is_causal=False -> 1/2 != 0)
        delta_c = tilelang_bwd_preprocess_sim(O_c, dO)
        dQ_mut, _, _ = tilelang_bwd_main_sim(
            Q, K, V, dO, lse_c_b2, delta_c,
            is_causal=False, block_M=2, block_N=2, emission_order="reverse",
        )
        self.assertAlmostEqual(dQ_mut[0][0][0][0], 1.0 / 2.0, places=12)
        self.assertNotAlmostEqual(dQ_mut[0][0][0][0], dQ_c[0][0][0][0], places=3)

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
