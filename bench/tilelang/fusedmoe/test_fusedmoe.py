#!/usr/bin/env python3
"""Standard-library unittest suite for TileLang fused MoE transcription (#191)."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_correspondence as corr


def _exact_routed_M(group_sum: int, group_count: int, block_token: int) -> int:
    if block_token == 0:
        raise ZeroDivisionError("block_token must be nonzero")
    return (group_sum + block_token - 1) // block_token + group_count


class TileLangFusedMoETests(unittest.TestCase):
    def test_correspondence_self_test_passes(self) -> None:
        corr.run_self_test()

    def test_blob_pin_and_fixture_byte_parity(self) -> None:
        digest = corr.check_blob_pin()
        self.assertEqual(digest, corr.EXPECTED_GIT_BLOB)
        self.assertEqual(corr.PY_SOURCE.read_bytes(), corr.FIXTURE_SOURCE.read_bytes())
        fixture_attr = corr.FIXTURE_SOURCE.with_name(corr.FIXTURE_SOURCE.name + ".attribution")
        self.assertEqual(corr.PY_ATTRIBUTION.read_text(encoding="utf-8"), fixture_attr.read_text(encoding="utf-8"))

    def test_stage_decomposition_covers_all_four_launches_and_swizzle_sites(self) -> None:
        py_funcs = corr._extract_python_jit_functions(corr.PY_SOURCE.read_text(encoding="utf-8"))
        lean_quotes = corr._extract_public_lean_quotations(corr.LEAN_KERNELS.read_text(encoding="utf-8"))

        total_launches = 0
        for _, py_name in corr.VERBATIM_ROOTS:
            info = corr._extract_direct_parent_info(py_funcs[py_name])
            self.assertEqual(len(info["launches"]), 2, py_name)
            total_launches += len(info["launches"])
        self.assertEqual(total_launches, 4)
        self.assertEqual(len(corr.STAGE_PROGRAMS), 4)

        for stage_lean_name, parent_name, launch_idx in corr.STAGE_PROGRAMS:
            reconstructed = corr.quotes.as_python(lean_quotes[stage_lean_name])
            stage_fn = corr._parse_single_func(reconstructed, stage_lean_name)
            prim = [s for s in stage_fn.body if isinstance(s, ast.FunctionDef)][0]
            launch = prim.body[0]
            self.assertIsInstance(launch, ast.With)
            swizzle_calls = [
                node
                for node in ast.walk(launch)
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "T.use_swizzle"
            ]
            self.assertEqual(len(swizzle_calls), 1, f"{stage_lean_name} ({parent_name}[{launch_idx}])")
            self.assertEqual(ast.unparse(swizzle_calls[0]), "T.use_swizzle(10)")

    def test_routed_ceiling_div_shape_formula_1297(self) -> None:
        py_funcs = corr._extract_python_jit_functions(corr.PY_SOURCE.read_text(encoding="utf-8"))
        routed_fn = py_funcs["moe_forward_tilelang_routed"]
        m_assigns = [
            stmt
            for stmt in routed_fn.body
            if isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "M"
        ]
        self.assertEqual(len(m_assigns), 1)
        self.assertEqual(
            ast.unparse(m_assigns[0].value),
            "math.ceil(group_sum / block_token) + group_count",
        )

        cases = [
            (1000, 3, 128, 11),
            (1024, 3, 128, 11),
            (0, 0, 128, 0),
            (1, 1, 128, 2),
            (257, 4, 64, 9),
            (4096, 8, 128, 40),
        ]
        for group_sum, group_count, block_token, expected in cases:
            with self.subTest(group_sum=group_sum, group_count=group_count, block_token=block_token):
                py_m = math.ceil(group_sum / block_token) + group_count
                exact_m = _exact_routed_M(group_sum, group_count, block_token)
                self.assertEqual(py_m, expected)
                self.assertEqual(exact_m, expected)

        with self.assertRaises(ZeroDivisionError):
            math.ceil(1000 / 0)


if __name__ == "__main__":
    unittest.main()
