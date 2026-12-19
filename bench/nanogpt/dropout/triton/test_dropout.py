"""Pure-Python stdlib tests for nanoGPT Triton dropout (#213).

Checks:
1. AST and `generate_jit_correspondence.py --check` correspondence between
   `dropout.py` and `Kernels.lean` (`jit-correspondence.json`).
2. Exact Philox4x32-10 reference semantics matching `VeriTile/Triton/Random/Philox.lean`,
   including forward/backward mask equality, exact partial derivative agreement,
   multi-block tail masking, and the shifted-offset (`offsets + 1`) negative control.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import struct
import subprocess
import sys
import unittest

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[3]
DROPOUT_PY = DIR / "dropout.py"
CORRESPONDENCE_SCRIPT = ROOT / "scripts" / "bench" / "generate_jit_correspondence.py"

# Philox4x32-10 constants matching VeriTile/Triton/Random/Philox.lean (Triton 3.7.1)
_PHILOX_M0 = 0xCD9E8D57
_PHILOX_M1 = 0xD2511F53
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_UNIFORM_SCALE = struct.unpack("<f", struct.pack("<I", 0x2FFFFFFF))[0]


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _mul_hi_u32(a: int, b: int) -> int:
    return ((a * b) >> 32) & 0xFFFFFFFF


def philox4x32(seed: int, offset: int, n_rounds: int = 10) -> int:
    s = seed & 0xFFFFFFFFFFFFFFFF
    k0 = s & 0xFFFFFFFF
    k1 = (s >> 32) & 0xFFFFFFFF
    c0 = offset & 0xFFFFFFFF
    c1 = 0
    c2 = 0
    c3 = 0
    for _ in range(n_rounds):
        nc0 = (_mul_hi_u32(_PHILOX_M0, c2) ^ c1 ^ k0) & 0xFFFFFFFF
        nc1 = (_PHILOX_M0 * c2) & 0xFFFFFFFF
        nc2 = (_mul_hi_u32(_PHILOX_M1, c0) ^ c3 ^ k1) & 0xFFFFFFFF
        nc3 = (_PHILOX_M1 * c0) & 0xFFFFFFFF
        c0, c1, c2, c3 = nc0, nc1, nc2, nc3
        k0 = (k0 + _PHILOX_W0) & 0xFFFFFFFF
        k1 = (k1 + _PHILOX_W1) & 0xFFFFFFFF
    return c0


def fold_sign_u32(word: int) -> int:
    return word if word < (1 << 31) else (1 << 32) - 1 - word


def triton_rand_f32(seed: int, offset: int, n_rounds: int = 10) -> float:
    folded = fold_sign_u32(philox4x32(seed, offset, n_rounds))
    return _f32(_f32(float(folded)) * _UNIFORM_SCALE)


def ref_dropout_block_run(
    src: list[float],
    dst_init: list[float],
    n_elements: int,
    p: float,
    seed: int,
    block_size: int,
    offset_shift: int = 0,
) -> list[float]:
    dst = list(dst_init)
    num_blocks = (n_elements + block_size - 1) // block_size
    for pid in range(num_blocks):
        block_start = pid * block_size
        for lane in range(block_size):
            offset = block_start + lane
            if offset < n_elements:
                r = triton_rand_f32(seed, offset + offset_shift)
                dst[offset] = src[offset] / (1.0 - p) if r > p else 0.0
    return dst


class DropoutTritonTest(unittest.TestCase):
    def test_ast_kernels_and_rand_calls(self) -> None:
        tree = ast.parse(DROPOUT_PY.read_text())
        jit_funcs = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    if ast.unparse(dec) == "triton.jit":
                        jit_funcs[node.name] = node
        self.assertEqual(
            set(jit_funcs.keys()),
            {
                "dropout_forward_kernel",
                "dropout_backward_kernel",
                "dropout_backward_shifted_kernel",
            },
        )

        def rand_calls(func: ast.FunctionDef) -> list[str]:
            calls = []
            for sub in ast.walk(func):
                if isinstance(sub, ast.Call) and ast.unparse(sub.func) == "tl.rand":
                    calls.append(ast.unparse(sub))
            return calls

        self.assertEqual(rand_calls(jit_funcs["dropout_forward_kernel"]), ["tl.rand(seed, offsets)"])
        self.assertEqual(rand_calls(jit_funcs["dropout_backward_kernel"]), ["tl.rand(seed, offsets)"])
        self.assertEqual(
            rand_calls(jit_funcs["dropout_backward_shifted_kernel"]),
            ["tl.rand(seed, offsets + 1)"],
        )

    def test_jit_correspondence_check(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", str(CORRESPONDENCE_SCRIPT), "bench/nanogpt/dropout/triton", "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["source_pairs"], 3)

    def test_concrete_seed2_witness_and_tail_mask(self) -> None:
        # Matches Check.lean closed witness: seed = 2, p = 1/2, n = 3, BLOCK_SIZE = 2.
        seed = 2
        p = 0.5
        masks = [triton_rand_f32(seed, i) > p for i in range(4)]
        self.assertEqual(masks, [True, False, True, False])

        x = [1.5, -2.0, 0.25, 77.0]
        dy = [3.0, 4.0, -1.5, 88.0]
        out_init = [0.0, 0.0, 0.0, 99.0]
        dx_init = [0.0, 0.0, 0.0, 99.0]

        out = ref_dropout_block_run(x, out_init, n_elements=3, p=p, seed=seed, block_size=2)
        dx = ref_dropout_block_run(dy, dx_init, n_elements=3, p=p, seed=seed, block_size=2)
        self.assertEqual(out, [3.0, 0.0, 0.5, 99.0])
        self.assertEqual(dx, [6.0, 0.0, -3.0, 99.0])

        # Exact derivative relation on every in-bounds element.
        h = 0.25
        out_plus = ref_dropout_block_run(
            [v + h for v in x], out_init, n_elements=3, p=p, seed=seed, block_size=2
        )
        for i in range(3):
            slope = (out_plus[i] - out[i]) / h
            self.assertAlmostEqual(dx[i], dy[i] * slope, places=12)

        # Shifted negative control strictly disagrees on every in-bounds element.
        dx_shifted = ref_dropout_block_run(
            dy, dx_init, n_elements=3, p=p, seed=seed, block_size=2, offset_shift=1
        )
        self.assertEqual(dx_shifted, [0.0, 8.0, 0.0, 99.0])
        for i in range(3):
            self.assertNotEqual(dx_shifted[i], dx[i])

    def test_forward_backward_same_mask_across_seeds(self) -> None:
        p = 0.25
        for seed in (0, 1, 2, 42, -1):
            x = [float(i + 1) for i in range(17)]
            dy = [float(-(i + 2)) for i in range(17)]
            init = [123.0] * 20
            out = ref_dropout_block_run(x, init, n_elements=17, p=p, seed=seed, block_size=8)
            dx = ref_dropout_block_run(dy, init, n_elements=17, p=p, seed=seed, block_size=8)
            for i in range(17):
                self.assertEqual(out[i] != 0.0, dx[i] != 0.0)
            self.assertEqual(out[17:], [123.0, 123.0, 123.0])
            self.assertEqual(dx[17:], [123.0, 123.0, 123.0])

    def test_rand_range_bounds(self) -> None:
        for seed in (0, 2, 42, -1):
            for off in range(16):
                r = triton_rand_f32(seed, off)
                self.assertGreaterEqual(r, 0.0)
                self.assertLess(r, 1.0)


if __name__ == "__main__":
    unittest.main()
