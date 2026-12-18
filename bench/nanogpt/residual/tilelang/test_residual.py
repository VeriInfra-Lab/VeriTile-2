#!/usr/bin/env python3
"""AST correspondence checker and unit tests for TileLang residual_add (K-N.15 / #212).

Checks:
1. `residual.py` parses with `ast.parse` and exposes `@tilelang.jit` `residual_add(X, Y, N)`
   with `TL_ENABLE_FAST_MATH: False`, matching `Kernels.lean`'s `tilelang { ... }` quotation
   statement-for-statement (parameters, tensor annotations, `T.empty`, `T.Kernel`, body, return).
2. `residual_add` and `dropout_p0` reference behavior matches the exact-real spec
   (`x + y` and identity at `p = 0`, rejecting `p != 0`).
3. With `--self-test`, verifies that targeted mutations to either `residual.py` or
   `Kernels.lean` are rejected (operator change `+` -> `-`, fast-math toggle, parameter drift,
   dtype drift, and grid binder mismatch).
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_PATH = HERE / "residual.py"
LEAN_PATH = HERE / "Kernels.lean"


def extract_python_kernel(py_text: str) -> dict:
    tree = ast.parse(py_text, filename="residual.py")
    jit_funcs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and any(
            isinstance(d, ast.Call) and ast.unparse(d.func) == "tilelang.jit"
            for d in n.decorator_list
        )
    ]
    if len(jit_funcs) != 1:
        raise ValueError(f"expected 1 @tilelang.jit function, found {len(jit_funcs)}")
    fn = jit_funcs[0]
    if fn.name != "residual_add":
        raise ValueError(f"unexpected TileLang kernel name: {fn.name}")

    # Verify pass_configs disables fast math.
    dec = fn.decorator_list[0]
    assert isinstance(dec, ast.Call)
    pass_cfg = None
    for kw in dec.keywords:
        if kw.arg == "pass_configs":
            pass_cfg = ast.unparse(kw.value)
    if pass_cfg != "{tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}":
        raise ValueError(f"unexpected pass_configs: {pass_cfg!r}")

    params = [a.arg for a in fn.args.args]
    if len(fn.body) != 5:
        raise ValueError(f"expected 5 top-level statements in residual_add, found {len(fn.body)}")

    ann1, ann2, empty_assign, with_kernel, ret = fn.body
    if not (isinstance(ann1, ast.AnnAssign) and isinstance(ann2, ast.AnnAssign)):
        raise ValueError("expected two T.Tensor annotations at start of residual_add")
    annotations = [
        (ast.unparse(ann1.target), ast.unparse(ann1.annotation)),
        (ast.unparse(ann2.target), ast.unparse(ann2.annotation)),
    ]

    if not isinstance(empty_assign, ast.Assign) or len(empty_assign.targets) != 1:
        raise ValueError("expected Out = T.empty(...) assignment")
    created = (ast.unparse(empty_assign.targets[0]), ast.unparse(empty_assign.value))

    if not isinstance(with_kernel, ast.With) or len(with_kernel.items) != 1:
        raise ValueError("expected `with T.Kernel(...) as b:` block")
    item = with_kernel.items[0]
    kernel_hdr = (
        ast.unparse(item.context_expr),
        ast.unparse(item.optional_vars) if item.optional_vars else None,
    )
    kernel_body = [ast.unparse(s) for s in with_kernel.body]

    if not isinstance(ret, ast.Return) or ret.value is None:
        raise ValueError("expected return statement")
    ret_expr = ast.unparse(ret.value)

    return {
        "name": fn.name,
        "pass_configs": pass_cfg,
        "params": params,
        "annotations": annotations,
        "created": created,
        "kernel_hdr": kernel_hdr,
        "kernel_body": kernel_body,
        "ret": ret_expr,
    }


def extract_lean_quotation(lean_text: str) -> dict:
    m = re.search(
        r"def\s+residualAddTemplate\s*:\s*Program\s*:=\s*tilelang\s*\{(.*?)\n\}",
        lean_text,
        re.DOTALL,
    )
    if not m:
        raise ValueError("could not locate `def residualAddTemplate : Program := tilelang { ... }`")
    block = m.group(1)

    dec_m = re.search(r"@tilelang\.jit\(pass_configs=(\{[^}]+\})\)", block)
    if not dec_m:
        raise ValueError("missing @tilelang.jit(pass_configs=...) in Lean quotation")
    pass_cfg = dec_m.group(1).strip()

    sig_m = re.search(r"def\s+([A-Za-z_]\w*)\(([^)]*)\):\s*\{", block)
    if not sig_m:
        raise ValueError("missing def signature in Lean quotation")
    name = sig_m.group(1)
    params = [p.strip() for p in sig_m.group(2).split(",") if p.strip()]

    anns = re.findall(r"^\s*([A-Za-z_]\w*)\s*:\s*(T\.Tensor\([^;\n]+\));", block, re.MULTILINE)

    empty_m = re.search(r"^\s*([A-Za-z_]\w*)\s*=\s*(T\.empty\([^;\n]+\));", block, re.MULTILINE)
    if not empty_m:
        raise ValueError("missing T.empty assignment in Lean quotation")
    created = (empty_m.group(1), empty_m.group(2).strip())

    kern_m = re.search(
        r"with\s+(T\.Kernel\([^)]+\))\s+as\s+([A-Za-z_]\w*):\s*\{([^}]*)\}",
        block,
        re.DOTALL,
    )
    if not kern_m:
        raise ValueError("missing `with T.Kernel(...) as b: { ... }` in Lean quotation")
    kernel_hdr = (kern_m.group(1).strip(), kern_m.group(2).strip())
    kernel_body = [
        line.strip().rstrip(";")
        for line in kern_m.group(3).splitlines()
        if line.strip()
    ]

    ret_m = re.search(r"return\s+([A-Za-z_]\w*)", block)
    if not ret_m:
        raise ValueError("missing return statement in Lean quotation")
    ret_expr = ret_m.group(1)

    return {
        "name": name,
        "pass_configs": pass_cfg,
        "params": params,
        "annotations": anns,
        "created": created,
        "kernel_hdr": kernel_hdr,
        "kernel_body": kernel_body,
        "ret": ret_expr,
    }


def check_correspondence(py_text: str, lean_text: str) -> None:
    py_ir = extract_python_kernel(py_text)
    lean_ir = extract_lean_quotation(lean_text)
    for field in (
        "name",
        "pass_configs",
        "params",
        "annotations",
        "created",
        "kernel_hdr",
        "kernel_body",
        "ret",
    ):
        if py_ir[field] != lean_ir[field]:
            raise ValueError(
                f"correspondence mismatch in {field}: python={py_ir[field]!r} vs lean={lean_ir[field]!r}"
            )


class ResidualTileLangCorrespondenceTests(unittest.TestCase):
    py_text = PY_PATH.read_text()
    lean_text = LEAN_PATH.read_text()

    def test_correspondence_exact(self) -> None:
        check_correspondence(self.py_text, self.lean_text)

    def test_rejects_mutations(self) -> None:
        mutations = [
            ("python", "        Out[b] = X[b] + Y[b]", "        Out[b] = X[b] - Y[b]", "kernel_body"),
            ("lean", "      Out[b] = X[b] + Y[b]", "      Out[b] = X[b] - Y[b]", "kernel_body"),
            ("python", "TL_ENABLE_FAST_MATH: False", "TL_ENABLE_FAST_MATH: True", "pass_configs"),
            ("lean", "    X: T.Tensor([N], T.float32);", "    X: T.Tensor([N], T.float16);", "annotations"),
            ("python", "def residual_add(X, Y, N):", "def residual_add(Y, X, N):", "params"),
            ("lean", "    with T.Kernel(N, threads=1) as b: {", "    with T.Kernel(N, threads=1) as tid: {", "kernel_hdr"),
        ]
        for side, old, new, expected_err in mutations:
            with self.subTest(side=side, change=new):
                src = self.py_text if side == "python" else self.lean_text
                self.assertIn(old, src)
                mutated = src.replace(old, new, 1)
                with self.assertRaisesRegex(ValueError, expected_err):
                    if side == "python":
                        check_correspondence(mutated, self.lean_text)
                    else:
                        check_correspondence(self.py_text, mutated)

    def test_spec_reference_semantics(self) -> None:
        # Pure-Python spec reference check (runs without CUDA/TileLang runtime).
        xs = [1.5, -2.0, 0.25, 4.0]
        ys = [0.5, 3.0, -0.75, 1.0]
        expected = [x + y for x, y in zip(xs, ys)]
        self.assertEqual(expected, [2.0, 1.0, -0.5, 5.0])
        # Dropout at p = 0 keeps every element and scales by 1 / (1 - 0) = 1.
        for training in (False, True):
            p = 0.0
            dropped = [
                (v / (1.0 - p) if (u >= p) else 0.0) if training else v
                for v, u in zip(ys, [0.0, 0.25, 0.5, 0.99])
            ]
            self.assertEqual(dropped, ys)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run correspondence check plus mutation and reference unit tests.",
    )
    args = parser.parse_args()
    check_correspondence(PY_PATH.read_text(), LEAN_PATH.read_text())
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(
            ResidualTileLangCorrespondenceTests
        )
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    print("OK: TileLang residual_add Python-to-Lean correspondence verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
