"""Unit tests for TileLang L2 gradient clipping (`bench/nanogpt/grad_clip/tilelang`, #219).

Runs cleanly under stdlib Python 3 (no GPU, PyTorch, or TileLang wheel required):
1. Pure-Python simulator mirroring `reduce_tile`, `coefficient`, `scale`, and
   `clip_grad_norm_` in `kernels.py` (Pass 1 squared tile reductions, Pass 2+
   tree reductions, single-CTA norm/coefficient with `min(1.0, ...)`, in-place
   scaling), checked against the exact `Spec.lean` formulas across multi-tensor,
   non-divisible tail, multi-pass tree-reduction, active-clipping, no-clip, and
   empty/zero-length tensor geometries.
2. Exact concrete witness values matching `Check.lean` (2 tensors `[3, 0, 0]` and
   `[4, 0]`, `block=2`, `globalNorm=5`, multi-pass tree reduction `3 -> 2 -> 1`,
   active clip `max_norm=1`, no-clip `max_norm=10`, and negative controls).
3. Negative controls: unclamped scaling inflates gradients when
   `globalNorm + 1e-6 < max_norm`, unsquared Pass 1 disagrees with `sumSquares`,
   and dropping a nonzero tensor underestimates the norm and over-scales.
4. Runs `check_correspondence.run_self_test()` (source AST correspondence +
   7 live negative AST mutations).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence as corr

EPSILON = 1.0e-6


def _tile_count(n: int, block: int) -> int:
    return (n + block - 1) // block


def sim_reduce_tile(
    x: list[float],
    partial: list[float],
    *,
    block: int,
    base: int,
    square: bool,
    schedule: list[int] | None = None,
) -> None:
    """Pure-Python mirror of `reduce_tile` CTA execution."""
    n = len(x)
    num_blocks = _tile_count(n, block)
    pids = list(range(num_blocks)) if schedule is None else list(schedule)
    for pid in pids:
        tile = [0.0] * block
        for i in range(block):
            idx = pid * block + i
            if idx < n:
                tile[i] = x[idx] * x[idx] if square else x[idx]
        partial[base + pid] = sum(tile)


def sim_coefficient(total: float, max_norm: float, *, clamp: bool = True) -> tuple[float, float]:
    """Pure-Python mirror of `coefficient` (and unclamped negative control)."""
    norm = total ** 0.5
    raw = max_norm / (norm + EPSILON)
    coeff = min(1.0, raw) if clamp else raw
    return norm, coeff


def sim_scale(
    grad: list[float],
    coeff: float,
    *,
    block: int,
    schedule: list[int] | None = None,
) -> None:
    """Pure-Python mirror of `scale` CTA execution."""
    n = len(grad)
    num_blocks = _tile_count(n, block)
    pids = list(range(num_blocks)) if schedule is None else list(schedule)
    for pid in pids:
        for i in range(block):
            idx = pid * block + i
            if idx < n:
                grad[idx] = coeff * grad[idx]


def sim_clip_grad_norm(
    grads: list[list[float]],
    max_norm: float,
    *,
    block_size: int = 4,
    reverse_schedules: bool = False,
    clamp: bool = True,
    square_pass1: bool = True,
) -> tuple[float, list[list[float]], int]:
    """Mirror `clip_grad_norm_` host orchestration; returns (norm, clipped, tree_passes)."""
    out = [list(g) for g in grads]
    nonempty = [(idx, g) for idx, g in enumerate(out) if len(g) > 0]
    if not nonempty:
        return 0.0, out, 0

    counts = [_tile_count(len(g), block_size) for _, g in nonempty]
    total_tiles = sum(counts)
    partial = [0.0] * total_tiles
    base = 0
    for (_, g), blocks in zip(nonempty, counts):
        sched = list(reversed(range(blocks))) if reverse_schedules else list(range(blocks))
        sim_reduce_tile(g, partial, block=block_size, base=base, square=square_pass1, schedule=sched)
        base += blocks

    tree_passes = 0
    cur = partial
    while len(cur) > 1:
        blocks = _tile_count(len(cur), block_size)
        nxt = [0.0] * blocks
        sched = list(reversed(range(blocks))) if reverse_schedules else list(range(blocks))
        sim_reduce_tile(cur, nxt, block=block_size, base=0, square=False, schedule=sched)
        cur = nxt
        tree_passes += 1

    norm, coeff = sim_coefficient(cur[0], max_norm, clamp=clamp)
    for (_, g), blocks in zip(nonempty, counts):
        sched = list(reversed(range(blocks))) if reverse_schedules else list(range(blocks))
        sim_scale(g, coeff, block=block_size, schedule=sched)
    return norm, out, tree_passes


def spec_clip_grad_norm(grads: list[list[float]], max_norm: float) -> tuple[float, list[list[float]]]:
    """Direct mathematical mirror of `bench/nanogpt/grad_clip/Spec.lean`."""
    total_sq = sum(v * v for g in grads for v in g)
    norm = math.sqrt(total_sq)
    coeff = min(1.0, max_norm / (norm + EPSILON))
    return norm, [[coeff * v for v in g] for g in grads]


class TileLangGradClipTest(unittest.TestCase):
    def test_check_lean_active_clip_witness(self):
        # Matches Check.lean: 2 tensors [3, 0, 0] and [4, 0], block=2, max_norm=1
        # Pass 1 produces 3 partials -> Pass 2 produces 2 -> Pass 3 produces 1 (2 tree passes).
        grads = [[3.0, 0.0, 0.0], [4.0, 0.0]]
        norm, clipped, passes = sim_clip_grad_norm(
            grads, max_norm=1.0, block_size=2, reverse_schedules=True
        )
        self.assertEqual(passes, 2)
        self.assertEqual(norm, 5.0)
        expected_coeff = 1.0 / (5.0 + EPSILON)
        self.assertAlmostEqual(clipped[0][0], 3.0 * expected_coeff, places=15)
        self.assertEqual(clipped[0][1], 0.0)
        self.assertEqual(clipped[0][2], 0.0)
        self.assertAlmostEqual(clipped[1][0], 4.0 * expected_coeff, places=15)
        self.assertEqual(clipped[1][1], 0.0)
        self.assertLess(clipped[0][0], 3.0)
        self.assertLess(clipped[1][0], 4.0)

    def test_check_lean_no_clip_witness(self):
        grads = [[3.0, 0.0, 0.0], [4.0, 0.0]]
        norm, clipped, passes = sim_clip_grad_norm(
            grads, max_norm=10.0, block_size=2, reverse_schedules=True
        )
        self.assertEqual(passes, 2)
        self.assertEqual(norm, 5.0)
        self.assertEqual(clipped, grads)

    def test_multi_tensor_tail_and_schedule_invariance(self):
        grads = [
            [1.0, -2.0, 0.5, 1.5, -0.25],
            [],
            [-3.0, 0.0, 2.0],
            [0.75],
        ]
        for max_norm in (0.5, 1.0, 4.0, 100.0):
            spec_norm, spec_clipped = spec_clip_grad_norm(grads, max_norm)
            for block_size in (2, 4, 8):
                for rev in (False, True):
                    norm, clipped, _ = sim_clip_grad_norm(
                        grads, max_norm=max_norm, block_size=block_size, reverse_schedules=rev
                    )
                    self.assertAlmostEqual(norm, spec_norm, places=12)
                    for g_got, g_exp in zip(clipped, spec_clipped):
                        self.assertEqual(len(g_got), len(g_exp))
                        for got, exp in zip(g_got, g_exp):
                            self.assertAlmostEqual(got, exp, places=12)

    def test_empty_and_zero_length_tensors(self):
        norm, clipped, passes = sim_clip_grad_norm([], max_norm=1.0, block_size=4)
        self.assertEqual((norm, clipped, passes), (0.0, [], 0))
        norm2, clipped2, passes2 = sim_clip_grad_norm([[], []], max_norm=1.0, block_size=4)
        self.assertEqual((norm2, clipped2, passes2), (0.0, [[], []], 0))

    def test_negative_unclamped_inflates_gradients(self):
        grads = [[3.0, 0.0, 0.0], [4.0, 0.0]]
        _, spec_clipped = spec_clip_grad_norm(grads, max_norm=10.0)
        _, bad_clipped, _ = sim_clip_grad_norm(grads, max_norm=10.0, block_size=2, clamp=False)
        self.assertGreater(bad_clipped[0][0], spec_clipped[0][0])
        self.assertGreater(bad_clipped[1][0], spec_clipped[1][0])

    def test_negative_unsquared_pass1_wrong_norm(self):
        grads = [[3.0, 4.0]]
        spec_norm, _ = spec_clip_grad_norm(grads, max_norm=1.0)
        bad_norm, _, _ = sim_clip_grad_norm(grads, max_norm=1.0, block_size=2, square_pass1=False)
        self.assertEqual(spec_norm, 5.0)
        self.assertAlmostEqual(bad_norm, math.sqrt(7.0), places=15)
        self.assertNotEqual(bad_norm, spec_norm)

    def test_negative_dropped_tensor_underestimates_norm(self):
        full = [[3.0, 0.0, 0.0], [4.0, 0.0]]
        dropped = [[3.0, 0.0, 0.0]]
        full_norm, full_clipped = spec_clip_grad_norm(full, max_norm=1.0)
        drop_norm, drop_clipped = spec_clip_grad_norm(dropped, max_norm=1.0)
        self.assertEqual(full_norm, 5.0)
        self.assertEqual(drop_norm, 3.0)
        self.assertGreater(drop_clipped[0][0], full_clipped[0][0])

    def test_source_correspondence_and_self_test(self):
        corr.run_self_test()


if __name__ == "__main__":
    unittest.main()
