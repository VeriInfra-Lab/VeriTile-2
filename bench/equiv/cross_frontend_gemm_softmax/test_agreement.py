#!/usr/bin/env python3
"""CPU-only numerical agreement, negative-control, and Lean-correspondence tests for V3.6 (#254)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from kernels import (  # noqa: E402
    LOG2E,
    natural_softmax_ref,
    tilelang_gemm_ref,
    tilelang_gemm_swapped_b_offsets_ref,
    tilelang_softmax_ref,
    triton_gemm_dropped_ktile_ref,
    triton_gemm_ref,
    triton_gemm_wrong_transpose_ref,
    triton_softmax_fp16_ref,
    triton_softmax_no_max_fp16_ref,
    triton_softmax_no_norm_ref,
    triton_softmax_ref,
)


def make_matrix(rows: int, cols: int, seed: int) -> list[list[float]]:
    return [
        [float(((r * cols + c + seed) % 9) - 4) / 2.0 for c in range(cols)]
        for r in range(rows)
    ]


class CrossFrontendGemmSoftmaxTest(unittest.TestCase):
    def test_gemm_4x4x4_cross_tiling_witness(self) -> None:
        A = [[float(r + 1) for _ in range(4)] for r in range(4)]
        B = [[float(c + 1) for c in range(4)] for _ in range(4)]
        c_triton = triton_gemm_ref(A, B, bm=2, bn=2, bk=2)
        c_tilelang = tilelang_gemm_ref(A, B, block_m=2, block_n=4, block_k=4)
        self.assertEqual(c_triton, c_tilelang)
        self.assertEqual(c_triton[0][0], 4.0)
        self.assertEqual(c_triton[3][3], 64.0)

    def test_gemm_rectangular_cross_tiling_agreement(self) -> None:
        cases = [
            (4, 6, 8, (2, 2, 2), (4, 3, 4)),
            (6, 4, 6, (3, 2, 3), (2, 4, 2)),
            (8, 8, 4, (4, 4, 2), (2, 8, 4)),
        ]
        for M, N, K, t_cfg, l_cfg in cases:
            A = make_matrix(M, K, 1)
            B = make_matrix(K, N, 5)
            with self.subTest(M=M, N=N, K=K, triton=t_cfg, tilelang=l_cfg):
                c_t = triton_gemm_ref(A, B, *t_cfg)
                c_l = tilelang_gemm_ref(A, B, *l_cfg)
                self.assertEqual(c_t, c_l)

    def test_gemm_negative_control_wrong_transpose(self) -> None:
        A = [[1.0, 2.0], [3.0, 4.0]]
        B = [[1.0, 0.0], [5.0, 1.0]]
        c_good = tilelang_gemm_ref(A, B, 2, 2, 2)
        c_bad = triton_gemm_wrong_transpose_ref(A, B, 2, 2, 2)
        self.assertEqual(c_good[0][0], 11.0)
        self.assertEqual(c_bad[0][0], 1.0)
        self.assertNotEqual(c_good, c_bad)

    def test_gemm_negative_control_dropped_ktile(self) -> None:
        A = [[1.0] * 4 for _ in range(2)]
        B = [[1.0] * 2 for _ in range(4)]
        c_good = tilelang_gemm_ref(A, B, 2, 2, 2)
        c_bad = triton_gemm_dropped_ktile_ref(A, B, 2, 2, 2)
        self.assertEqual(c_good[0][0], 4.0)
        self.assertEqual(c_bad[0][0], 2.0)
        self.assertNotEqual(c_good, c_bad)

    def test_gemm_negative_control_tilelang_swapped_b_offsets(self) -> None:
        A = [[1.0] * 4 for _ in range(4)]
        B = [
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [5.0, 5.0, 0.0, 0.0],
            [5.0, 5.0, 0.0, 0.0],
        ]
        c_triton = triton_gemm_ref(A, B, 2, 2, 2)
        c_swapped = tilelang_gemm_swapped_b_offsets_ref(A, B, 2, 2, 2)
        self.assertEqual(c_triton[0][2], 2.0)
        self.assertEqual(c_swapped[0][2], 10.0)
        self.assertNotEqual(c_triton, c_swapped)

    def test_softmax_2x2_exact_witness(self) -> None:
        X = [[0.0, 0.0], [0.0, math.log(3.0)]]
        y_t = triton_softmax_ref(X, LOG2E)
        y_l = tilelang_softmax_ref(X, LOG2E)
        y_nat = natural_softmax_ref(X)
        self.assertEqual(y_t, y_l)
        for r in range(2):
            for c in range(2):
                self.assertAlmostEqual(y_t[r][c], y_nat[r][c], places=12)
        self.assertAlmostEqual(y_t[0][0], 0.5, places=12)
        self.assertAlmostEqual(y_t[1][0], 0.25, places=12)
        self.assertAlmostEqual(y_t[1][1], 0.75, places=12)

    def test_softmax_multirow_agreement(self) -> None:
        for M, B in [(1, 4), (3, 5), (4, 8)]:
            X = make_matrix(M, B, 3)
            with self.subTest(M=M, B=B):
                y_t = triton_softmax_ref(X, LOG2E)
                y_l = tilelang_softmax_ref(X, LOG2E)
                y_nat = natural_softmax_ref(X)
                self.assertEqual(y_t, y_l)
                for r in range(M):
                    self.assertAlmostEqual(sum(y_t[r]), 1.0, places=12)
                    for c in range(B):
                        self.assertAlmostEqual(y_t[r][c], y_nat[r][c], places=12)

    def test_softmax_negative_control_no_norm(self) -> None:
        X = [[0.0, 0.0], [0.0, 0.0]]
        y_good = tilelang_softmax_ref(X, LOG2E)
        y_bad = triton_softmax_no_norm_ref(X, LOG2E)
        self.assertAlmostEqual(y_good[0][0], 0.5, places=12)
        self.assertAlmostEqual(y_bad[0][0], 1.0, places=12)
        self.assertNotEqual(y_good, y_bad)

    def test_softmax_fp16_max_shift_isolation(self) -> None:
        X = [[17.0, 16.0]]
        y_tilelang = tilelang_softmax_ref(X, LOG2E)
        y_stable_fp16 = triton_softmax_fp16_ref(X, LOG2E)
        y_nomax_fp16 = triton_softmax_no_max_fp16_ref(X, LOG2E)
        self.assertAlmostEqual(y_stable_fp16[0][0], y_tilelang[0][0], places=12)
        self.assertAlmostEqual(y_stable_fp16[0][1], y_tilelang[0][1], places=12)
        self.assertAlmostEqual(y_nomax_fp16[0][0], 0.5, places=12)
        self.assertAlmostEqual(y_stable_fp16[0][0], 1.0 / (1.0 + math.exp(-1.0)), places=12)
        self.assertGreater(abs(y_stable_fp16[0][0] - y_nomax_fp16[0][0]), 0.2)

    def test_lean_source_correspondence(self) -> None:
        kernels_lean = (HERE / "Kernels.lean").read_text(encoding="utf-8")
        gemm_lean = (HERE / "GemmEquiv.lean").read_text(encoding="utf-8")
        softmax_lean = (HERE / "SoftmaxEquiv.lean").read_text(encoding="utf-8")
        check_lean = (HERE / "Check.lean").read_text(encoding="utf-8")
        for sym in (
            "def tritonGemmKernel",
            "def tritonGemmWrongTransKernel",
            "def tritonGemmDroppedKTileKernel",
            "def tilelangGemmTemplate",
            "def tilelangGemmSwappedBOffsetsTemplate",
            "T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages)",
            "TL_ENABLE_FAST_MATH: False",
            "tl.dot(a, b, acc)",
            "T.gemm(A_shared, B_shared, C_local)",
            "def tritonSoftmaxKernel",
            "def tritonSoftmaxNoNormKernel",
            "def tritonSoftmaxFp16Kernel",
            "def tritonSoftmaxNoMaxFp16Kernel",
            "def tilelangSoftmaxTemplate",
            "T.reduce_max(x_shared, m_frag, dim=0, clear=True)",
            "T.reduce_sum(e_frag, sum_frag, dim=0, clear=True)",
        ):
            self.assertIn(sym, kernels_lean)
        for thm in (
            "def parseTileLangGemm",
            "def execTileLangGemmCta",
            "def tilelangGemmSingleProjection",
            "theorem gemm_crossFrontend_equiv",
            "theorem gemm_distCrossFrontend_equiv",
            "theorem neg_gemm_wrong_transpose_not_crossFrontend",
            "theorem neg_gemm_dropped_ktile_not_crossFrontend",
            "theorem tilelangGemmSingleFrontend_swappedB_runs",
            "theorem neg_gemm_tilelang_swapped_b_offsets_not_crossFrontend",
        ):
            self.assertIn(thm, gemm_lean)
        for thm in (
            "theorem tilelangSoftmax_cta_exact",
            "theorem tilelangSoftmax_parallel_perm",
            "def tilelangSoftmaxSingleProjection",
            "theorem softmax_crossFrontend_equiv",
            "theorem softmax_distCrossFrontend_equiv",
            "theorem softmax_at_log2e_equals_natural_stable",
            "theorem neg_softmax_no_norm_not_crossFrontend",
            "theorem pos_softmax_with_max_fp16_crossFrontend",
            "theorem neg_softmax_no_max_fp16_not_crossFrontend",
        ):
            self.assertIn(thm, softmax_lean)
        for client in (
            "theorem client_gemm_4x4x4_cross_tiling",
            "theorem client_gemm_2x2x2_crossFrontend",
            "theorem client_gemm_negative_controls",
            "theorem client_softmax_2x2_exact",
            "theorem client_softmax_negative_controls",
        ):
            self.assertIn(client, check_lean)
        self.assertNotIn("open private", check_lean)


if __name__ == "__main__":
    unittest.main()
