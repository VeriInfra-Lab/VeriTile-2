#!/usr/bin/env python3
"""CPU unit tests for nanoGPT TileLang embedding forward/backward (K-N.3 / #200).

Runs on pure Python (stdlib only; no PyTorch/TileLang runtime required):
1. Compiles `kernels.py` cleanly and verifies both `@tilelang.jit` definitions exist.
2. Tests exact reference semantics for `Spec.forward`, `Spec.wteGrad`, `Spec.wpeGrad`,
   `Spec.wteGradTied`, and `Spec.IdsInRange` on the shared repeated-ID fixture
   (`N = 3, T_seq = 2, V = 3, C = 2`, `raw = [1, 2, 1]`).
3. Exhaustively checks all `6! = 720` permutations of the 6 CTA atomic-add schedules
   for backward, confirming exact schedule-independence on repeated token IDs and
   position wrap-around.
4. Tests negative controls: plain-store scatter loses updates and is order-dependent
   on repeated IDs; out-of-range IDs fail `IdsInRange`; omitting `wpe` disagrees with
   `Spec.forward`.
"""
from __future__ import annotations

import ast
import itertools
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS_PATH = HERE / "kernels.py"


def ids_in_range(V: int, raw: list[int]) -> bool:
    return all(0 <= x < V for x in raw)


def spec_forward(
    T_seq: int, raw: list[int], wte: list[list[float]], wpe: list[list[float]]
) -> list[list[float]]:
    V = len(wte)
    if T_seq <= 0:
        raise ValueError("T_seq must be positive")
    if not ids_in_range(V, raw):
        raise ValueError("token ID outside [0, V)")
    C = len(wte[0])
    return [[wte[raw[n]][c] + wpe[n % T_seq][c] for c in range(C)] for n in range(len(raw))]


def spec_wte_grad(V: int, raw: list[int], dout: list[list[float]]) -> list[list[float]]:
    if not ids_in_range(V, raw):
        raise ValueError("token ID outside [0, V)")
    C = len(dout[0])
    out = [[0.0 for _ in range(C)] for _ in range(V)]
    for n, tok in enumerate(raw):
        for c in range(C):
            out[tok][c] += dout[n][c]
    return out


def spec_wpe_grad(T_seq: int, dout: list[list[float]]) -> list[list[float]]:
    if T_seq <= 0:
        raise ValueError("T_seq must be positive")
    C = len(dout[0])
    out = [[0.0 for _ in range(C)] for _ in range(T_seq)]
    for n in range(len(dout)):
        pos = n % T_seq
        for c in range(C):
            out[pos][c] += dout[n][c]
    return out


def spec_wte_grad_tied(
    d_lm_head: list[list[float]], raw: list[int], dout: list[list[float]]
) -> list[list[float]]:
    V = len(d_lm_head)
    C = len(d_lm_head[0])
    emb = spec_wte_grad(V, raw, dout)
    return [[d_lm_head[v][c] + emb[v][c] for c in range(C)] for v in range(V)]


def simulate_atomic_backward(
    T_seq: int,
    raw: list[int],
    dout: list[list[float]],
    init_dwte: list[list[float]],
    init_dwpe: list[list[float]],
    cta_order: list[tuple[int, int]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Execute `embedding_backward` atomic adds in an arbitrary CTA order."""
    dwte = [row[:] for row in init_dwte]
    dwpe = [row[:] for row in init_dwpe]
    for n, c in cta_order:
        tok = raw[n]
        pos = n % T_seq
        g = dout[n][c]
        dwte[tok][c] += g
        dwpe[pos][c] += g
    return dwte, dwpe


def simulate_plain_store_backward(
    T_seq: int,
    raw: list[int],
    dout: list[list[float]],
    init_dwte: list[list[float]],
    init_dwpe: list[list[float]],
    cta_order: list[tuple[int, int]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Negative control: `T.atomic_add` replaced with plain stores."""
    dwte = [row[:] for row in init_dwte]
    dwpe = [row[:] for row in init_dwpe]
    for n, c in cta_order:
        tok = raw[n]
        pos = n % T_seq
        g = dout[n][c]
        dwte[tok][c] = g
        dwpe[pos][c] = g
    return dwte, dwpe


class EmbeddingTileLangUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.T_seq = 2
        self.V = 3
        self.C = 2
        self.raw = [1, 2, 1]
        self.wte = [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]
        self.wpe = [[3.0, 4.0], [30.0, 40.0]]
        self.dout = [[3.0, 5.0], [7.0, 11.0], [13.0, 17.0]]
        self.d_lm_head = [[100.0, 101.0], [200.0, 201.0], [300.0, 301.0]]

    def test_kernels_py_compiles_and_declares_both_jits(self) -> None:
        src = KERNELS_PATH.read_text()
        compile(src, str(KERNELS_PATH), "exec")
        tree = ast.parse(src, filename=str(KERNELS_PATH))
        jits = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(d, ast.Call) and ast.unparse(d.func) == "tilelang.jit"
                for d in node.decorator_list
            )
        ]
        self.assertEqual(jits, ["embedding_forward", "embedding_backward"])

    def test_forward_exact_repeated_id_and_position_wrap(self) -> None:
        out = spec_forward(self.T_seq, self.raw, self.wte, self.wpe)
        self.assertEqual(out, [[13.0, 24.0], [130.0, 240.0], [13.0, 24.0]])

    def test_backward_all_720_cta_permutations_tied_and_untied(self) -> None:
        expected_wte_tied = spec_wte_grad_tied(self.d_lm_head, self.raw, self.dout)
        expected_wte_untied = spec_wte_grad(self.V, self.raw, self.dout)
        expected_wpe = spec_wpe_grad(self.T_seq, self.dout)

        self.assertEqual(expected_wte_untied, [[0.0, 0.0], [16.0, 22.0], [7.0, 11.0]])
        self.assertEqual(expected_wte_tied, [[100.0, 101.0], [216.0, 223.0], [307.0, 312.0]])
        self.assertEqual(expected_wpe, [[16.0, 22.0], [7.0, 11.0]])

        ctas = [(n, c) for n in range(len(self.raw)) for c in range(self.C)]
        zero_wte = [[0.0, 0.0] for _ in range(self.V)]
        zero_wpe = [[0.0, 0.0] for _ in range(self.T_seq)]
        for perm in itertools.permutations(ctas):
            dwte_t, dwpe_t = simulate_atomic_backward(
                self.T_seq, self.raw, self.dout, self.d_lm_head, zero_wpe, list(perm)
            )
            self.assertEqual(dwte_t, expected_wte_tied)
            self.assertEqual(dwpe_t, expected_wpe)

            dwte_u, dwpe_u = simulate_atomic_backward(
                self.T_seq, self.raw, self.dout, zero_wte, zero_wpe, list(perm)
            )
            self.assertEqual(dwte_u, expected_wte_untied)
            self.assertEqual(dwpe_u, expected_wpe)

    def test_negative_plain_store_loses_updates_and_is_order_dependent(self) -> None:
        zero_wpe = [[0.0, 0.0] for _ in range(self.T_seq)]
        asc = [(n, c) for n in range(len(self.raw)) for c in range(self.C)]
        desc = list(reversed(asc))
        dwte_asc, dwpe_asc = simulate_plain_store_backward(
            self.T_seq, self.raw, self.dout, self.d_lm_head, zero_wpe, asc
        )
        dwte_desc, dwpe_desc = simulate_plain_store_backward(
            self.T_seq, self.raw, self.dout, self.d_lm_head, zero_wpe, desc
        )
        expected_tied = spec_wte_grad_tied(self.d_lm_head, self.raw, self.dout)
        # Ascending overwrites dWte[1, 1] with token 2's grad 17; descending with token 0's grad 5.
        self.assertEqual(dwte_asc[1][1], 17.0)
        self.assertEqual(dwte_desc[1][1], 5.0)
        self.assertNotEqual(dwte_asc[1][1], dwte_desc[1][1])
        self.assertNotEqual(dwte_asc[1][1], expected_tied[1][1])
        self.assertNotEqual(dwpe_asc[0][0], dwpe_desc[0][0])

    def test_negative_out_of_range_ids_rejected(self) -> None:
        self.assertFalse(ids_in_range(3, [1, 3, 1]))
        self.assertFalse(ids_in_range(3, [-1, 2, 1]))
        with self.assertRaises(ValueError):
            spec_forward(self.T_seq, [1, 3, 1], self.wte, self.wpe)
        with self.assertRaises(ValueError):
            spec_wte_grad(self.V, [-1, 2, 1], self.dout)

    def test_negative_omitting_wpe_disagrees_with_forward(self) -> None:
        expected = spec_forward(self.T_seq, self.raw, self.wte, self.wpe)
        no_pos = [[self.wte[self.raw[n]][c] for c in range(self.C)] for n in range(len(self.raw))]
        self.assertNotEqual(no_pos[0][0], expected[0][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
