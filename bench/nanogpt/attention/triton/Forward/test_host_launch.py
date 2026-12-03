"""Machine-check causal SDPA host launch bindings against Forward.kernel and forward_correct."""
import ast
import math
from pathlib import Path
import re
import unittest


HERE = Path(__file__).resolve().parent
SPEC_LEAN = HERE.parents[1] / "Spec.lean"
KERNELS_PY = HERE / "kernels.py"
KERNELS_LEAN = HERE / "Kernels.lean"
REAL_CORRECT_LEAN = HERE / "RealCorrect.lean"


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _eval_expr(node: ast.AST, env: dict[str, object], locals_ast: dict[str, ast.AST] | None = None):
    """Evaluate a restricted host launch expression without torch or triton."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if locals_ast is not None and node.id in locals_ast:
            return _eval_expr(locals_ast[node.id], env, locals_ast)
        raise AssertionError(f"unbound name in host launch expression: {node.id}")
    if isinstance(node, ast.Tuple):
        return tuple(_eval_expr(e, env, locals_ast) for e in node.elts)
    if isinstance(node, ast.BinOp):
        left = _eval_expr(node.left, env, locals_ast)
        right = _eval_expr(node.right, env, locals_ast)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        raise AssertionError(f"unsupported binary op: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        func = node.func
        args = [_eval_expr(a, env, locals_ast) for a in node.args]
        if node.keywords:
            raise AssertionError("unexpected keyword argument in launch expression")
        if isinstance(func, ast.Name) and func.id == "max":
            return max(*args)
        if isinstance(func, ast.Name) and func.id == "min":
            return min(*args)
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            mod, attr = func.value.id, func.attr
            if mod == "triton" and attr == "cdiv":
                return _cdiv(*args)
            if mod == "triton" and attr == "next_power_of_2":
                return _next_power_of_2(*args)
            if mod == "math" and attr == "sqrt":
                return math.sqrt(*args)
        raise AssertionError(f"unsupported call in launch expression: {ast.dump(node)}")
    raise AssertionError(f"unsupported AST node in launch expression: {ast.dump(node)}")


def _parse_host_launch():
    tree = ast.parse(KERNELS_PY.read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "causal_forward" not in funcs or "forward" not in funcs:
        raise AssertionError("kernels.py must define causal_forward and forward")

    kernel_fn = funcs["causal_forward"]
    forward_fn = funcs["forward"]
    param_names = [a.arg for a in kernel_fn.args.args]

    # Collect guards and local variable assignments inside forward() up to the launch call.
    shape_vars = None
    locals_ast: dict[str, ast.AST] = {}
    launch_call = None
    pre_launch_guards: list[ast.If] = []

    for stmt in forward_fn.body:
        if isinstance(stmt, ast.If):
            if launch_call is None:
                pre_launch_guards.append(stmt)
        elif isinstance(stmt, ast.Assign):
            if (
                len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Tuple)
                and isinstance(stmt.value, ast.Attribute)
                and isinstance(stmt.value.value, ast.Name)
                and stmt.value.value.id == "q"
                and stmt.value.attr == "shape"
            ):
                shape_vars = [
                    elt.id for elt in stmt.targets[0].elts if isinstance(elt, ast.Name)
                ]
            else:
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        locals_ast[target.id] = stmt.value
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if (
                isinstance(call.func, ast.Subscript)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "causal_forward"
            ):
                launch_call = call

    if launch_call is None:
        raise AssertionError("forward() does not contain a causal_forward[grid](...) launch")
    if shape_vars is None or len(shape_vars) != 4:
        raise AssertionError("forward() must unpack 4 dimensions from q.shape")

    grid_ast = launch_call.func.slice
    if not isinstance(grid_ast, ast.Tuple) or len(grid_ast.elts) != 3:
        raise AssertionError("causal_forward grid must be a 3-tuple")

    # Expand *t.stride() into four symbolic stride entries so every kernel parameter is bound.
    expanded_args: list[ast.AST | tuple[str, int]] = []
    for arg in launch_call.args:
        if (
            isinstance(arg, ast.Starred)
            and isinstance(arg.value, ast.Call)
            and isinstance(arg.value.func, ast.Attribute)
            and isinstance(arg.value.func.value, ast.Name)
            and arg.value.func.attr == "stride"
            and not arg.value.args
        ):
            tensor_name = arg.value.func.value.id
            for axis in range(4):
                expanded_args.append((tensor_name, axis))
        else:
            expanded_args.append(arg)

    if len(expanded_args) != len(param_names):
        raise AssertionError(
            f"launch arity mismatch: got {len(expanded_args)} args for {len(param_names)} params"
        )

    return {
        "param_names": param_names,
        "shape_vars": shape_vars,
        "locals_ast": locals_ast,
        "grid_ast": grid_ast,
        "bindings": dict(zip(param_names, expanded_args)),
        "pre_launch_guards": pre_launch_guards,
        "kernel_fn": kernel_fn,
    }


def _flatten_or(node: ast.AST) -> list[ast.AST]:
    """Recursively flatten an `or` chain, including `or`s nested directly inside it; reject an `and` anywhere in that chain. Any other node (for example `not ...` or a comparison) is a leaf and is not inspected."""
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, ast.Or):
            raise AssertionError(
                f"expected boolean 'or' connective in guard, got {type(node.op).__name__}"
            )
        out: list[ast.AST] = []
        for value in node.values:
            out.extend(_flatten_or(value))
        return out
    return [node]


def _is_raise_value_error(stmt: ast.If) -> bool:
    if stmt.orelse or len(stmt.body) != 1 or not isinstance(stmt.body[0], ast.Raise):
        return False
    exc = stmt.body[0].exc
    return (
        isinstance(exc, ast.Call)
        and isinstance(exc.func, ast.Name)
        and exc.func.id == "ValueError"
    )


def _dump(expr: ast.AST) -> str:
    return ast.dump(expr, include_attributes=False)


def _dump_expr(src: str) -> str:
    return _dump(ast.parse(src, mode="eval").body)


def _resolve_ast(node: ast.AST, locals_ast: dict[str, ast.AST]) -> ast.AST:
    """Substitute local variable names defined in forward()."""
    if isinstance(node, ast.Name) and node.id in locals_ast:
        return _resolve_ast(locals_ast[node.id], locals_ast)
    return node


class CausalSDPAHostLaunchTest(unittest.TestCase):
    def setUp(self):
        self.parsed = _parse_host_launch()
        self.real_correct = REAL_CORRECT_LEAN.read_text(encoding="utf-8")
        self.spec_lean = SPEC_LEAN.read_text(encoding="utf-8")
        self.kernels_lean = KERNELS_LEAN.read_text(encoding="utf-8")

    def test_lean_kernel_and_hypotheses_present(self):
        # Forward.kernel passes q, k, v, out, (defaultScale D), M, Bd, Bk, blocks, T, T, D,
        # and the 16 layout strides in exact causal_forward parameter order.
        m = re.search(
            r"noncomputable def kernel\b.*?causal_forward\s+(.*?)\n\n",
            self.real_correct,
            re.S,
        )
        self.assertIsNotNone(m, "Forward.kernel definition not found in RealCorrect.lean")
        tokens = re.findall(r"\([^()]+\)|\S+", m.group(1))
        expected_lean_args = [
            "views.qReg", "views.kReg", "views.vReg", "views.outReg",
            "(defaultScale D)",
            "M", "Bd", "Bk", "blocks",
            "T", "T", "D",
            "l.qB", "l.qH", "l.qS", "l.qD",
            "l.kB", "l.kH", "l.kS", "l.kD",
            "l.vB", "l.vH", "l.vS", "l.vD",
            "l.oB", "l.oH", "l.oS", "l.oD",
        ]
        self.assertEqual(tokens, expected_lean_args)
        self.assertEqual(len(tokens), len(self.parsed["param_names"]))

        # Spec.lean defines defaultScale D = 1 / Real.sqrt D.
        self.assertRegex(
            self.spec_lean,
            r"def\s+defaultScale\s*\(D\s*:\s*Nat\)\s*:\s*ℝ\s*:=\s*1\s*/\s*Real\.sqrt\s+D",
        )

        # forward_correct hypotheses in RealCorrect.lean.
        for pattern in [
            r"\(hBk\s*:\s*0\s*<\s*Bk\)",
            r"\(hT\s*:\s*0\s*<\s*T\)",
            r"\(tiles\s*:\s*T\s*≤\s*Bk\s*\*\s*blocks\)",
            r"\(width\s*:\s*D\s*≤\s*Bd\)",
            r"\(batch\s*:\s*s\.pids\s*2\s*<\s*B\)",
            r"\(head\s*:\s*s\.pids\s*1\s*<\s*H\)",
            r"\(row\s*:\s*s\.pids\s*0\s*\*\s*M\s*\+\s*idx\.1\.val\s*<\s*T\)",
        ]:
            self.assertRegex(self.real_correct, pattern)

    def test_grid_order_matches_pids(self):
        # Verify device program_id axes in both kernels.py and Kernels.lean.
        self.assertIn("pid_qb = tl.program_id(0)", self.kernels_lean)
        self.assertIn("pid_h = tl.program_id(1)", self.kernels_lean)
        self.assertIn("pid_b = tl.program_id(2)", self.kernels_lean)

        batch_var, heads_var, tokens_var, _ = self.parsed["shape_vars"]
        grid_elts = self.parsed["grid_ast"].elts
        locals_ast = self.parsed["locals_ast"]

        # Axis 0: query-tile count cdiv(tokens, m).
        g0 = grid_elts[0]
        self.assertEqual(
            ast.dump(g0, include_attributes=False),
            ast.dump(
                ast.parse(f"triton.cdiv({tokens_var}, m)", mode="eval").body,
                include_attributes=False,
            ),
        )
        # Axis 1: heads (matches s.pids 1 < H).
        self.assertIsInstance(grid_elts[1], ast.Name)
        self.assertEqual(grid_elts[1].id, heads_var)
        # Axis 2: batch (matches s.pids 2 < B).
        self.assertIsInstance(grid_elts[2], ast.Name)
        self.assertEqual(grid_elts[2].id, batch_var)

        # Evaluate grid across representative shapes and check coverage against M.
        m_ast = self.parsed["bindings"]["M"]
        for batch, heads, tokens, width in [
            (1, 1, 1, 1),
            (2, 3, 16, 16),
            (2, 4, 17, 24),
            (3, 5, 65, 64),
        ]:
            env = {batch_var: batch, heads_var: heads, tokens_var: tokens, "width": width}
            g = _eval_expr(self.parsed["grid_ast"], env, locals_ast)
            m_val = _eval_expr(m_ast, env, locals_ast)
            self.assertEqual(g, (_cdiv(tokens, m_val), heads, batch))
            self.assertGreater(g[0], 0)
            self.assertGreaterEqual(g[0] * m_val, tokens)
            self.assertEqual(g[1], heads)
            self.assertEqual(g[2], batch)

    def test_bd_binding_satisfies_width_hypothesis(self):
        _, _, _, width_var = self.parsed["shape_vars"]
        locals_ast = self.parsed["locals_ast"]
        bd_ast = _resolve_ast(self.parsed["bindings"]["Bd"], locals_ast)

        # Structural check: max(16, triton.next_power_of_2(width)).
        self.assertEqual(
            ast.dump(bd_ast, include_attributes=False),
            ast.dump(
                ast.parse(
                    f"max(16, triton.next_power_of_2({width_var}))", mode="eval"
                ).body,
                include_attributes=False,
            ),
        )

        # Numerical check: D <= Bd, Bd >= 16, power of two across boundary widths.
        for width in [1, 2, 7, 15, 16, 17, 31, 32, 33, 64, 65, 128, 129]:
            bd_val = _eval_expr(bd_ast, {width_var: width})
            self.assertGreaterEqual(bd_val, width, f"width hypothesis D <= Bd failed for D={width}")
            self.assertGreaterEqual(bd_val, 16)
            self.assertEqual(bd_val & (bd_val - 1), 0, f"Bd={bd_val} is not a power of 2")

    def test_input_guards_full_boolean_structure(self):
        guards = self.parsed["pre_launch_guards"]
        self.assertGreaterEqual(
            len(guards),
            2,
            "forward() must keep both the shape and dtype/device guards before launch",
        )
        for guard in guards[:2]:
            self.assertTrue(
                _is_raise_value_error(guard),
                f"pre-launch guard must unconditionally raise ValueError: {ast.unparse(guard)}",
            )

        # 1. Shape guard: full disjunction of all four required checks.
        shape_guard = guards[0]
        self.assertIsInstance(
            shape_guard.test,
            ast.BoolOp,
            "shape guard must be a boolean disjunction",
        )
        self.assertIsInstance(
            shape_guard.test.op,
            ast.Or,
            "shape guard must combine checks with 'or', not 'and'",
        )
        disjuncts = [_dump(d) for d in _flatten_or(shape_guard.test)]
        expected_shape_disjuncts = [
            _dump_expr("q.ndim != 4"),
            _dump_expr("q.shape != k.shape"),
            _dump_expr("q.shape != v.shape"),
            _dump_expr("min(q.shape) <= 0"),
        ]
        self.assertEqual(
            disjuncts,
            expected_shape_disjuncts,
            "shape guard disjuncts must match the pinned source: "
            "q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or min(q.shape) <= 0",
        )

        # 2. Dtype/device guard: any(t.dtype != torch.float32 or t.device != q.device for t in (q, k, v)).
        dtype_guard = guards[1]
        self.assertIsInstance(dtype_guard.test, ast.Call)
        self.assertIsInstance(dtype_guard.test.func, ast.Name)
        self.assertEqual(dtype_guard.test.func.id, "any")
        self.assertEqual(len(dtype_guard.test.args), 1)
        gen = dtype_guard.test.args[0]
        self.assertIsInstance(gen, ast.GeneratorExp)
        self.assertEqual(len(gen.generators), 1)
        comp = gen.generators[0]
        self.assertEqual(comp.ifs, [])
        self.assertIsInstance(comp.target, ast.Name)
        var = comp.target.id
        self.assertEqual(_dump(comp.iter), _dump_expr("(q, k, v)"))
        self.assertIsInstance(gen.elt, ast.BoolOp)
        self.assertIsInstance(gen.elt.op, ast.Or)
        dtype_disjuncts = [_dump(d) for d in _flatten_or(gen.elt)]
        self.assertEqual(
            dtype_disjuncts,
            [
                _dump_expr(f"{var}.dtype != torch.float32"),
                _dump_expr(f"{var}.device != q.device"),
            ],
        )

    def test_blocks_and_bk_satisfy_tiles_hypothesis(self):
        _, _, tokens_var, width_var = self.parsed["shape_vars"]
        locals_ast = self.parsed["locals_ast"]
        bk_ast = self.parsed["bindings"]["Bk"]
        blocks_ast = self.parsed["bindings"]["numKVBlocks"]

        # Structural check: numKVBlocks = triton.cdiv(tokens, bk).
        self.assertEqual(
            ast.dump(blocks_ast, include_attributes=False),
            ast.dump(
                ast.parse(f"triton.cdiv({tokens_var}, bk)", mode="eval").body,
                include_attributes=False,
            ),
        )

        # Numerical check: 0 < Bk and T <= Bk * blocks for all T >= 1.
        for tokens in [1, 2, 15, 16, 17, 31, 32, 33, 64, 65, 128]:
            env = {tokens_var: tokens, width_var: 16}
            bk_val = _eval_expr(bk_ast, env, locals_ast)
            blocks_val = _eval_expr(blocks_ast, env, locals_ast)
            self.assertGreater(bk_val, 0, "hBk : 0 < Bk failed")
            self.assertGreaterEqual(
                bk_val * blocks_val,
                tokens,
                f"tiles hypothesis T <= Bk * blocks failed for T={tokens}",
            )

    def test_scale_binding_matches_default_scale(self):
        _, _, _, width_var = self.parsed["shape_vars"]
        locals_ast = self.parsed["locals_ast"]
        scale_ast = _resolve_ast(self.parsed["bindings"]["scale"], locals_ast)

        # Structural check: 1 / math.sqrt(width), matching Spec.defaultScale D := 1 / Real.sqrt D.
        self.assertEqual(
            ast.dump(scale_ast, include_attributes=False),
            ast.dump(
                ast.parse(f"1 / math.sqrt({width_var})", mode="eval").body,
                include_attributes=False,
            ),
        )

        for width in [1, 4, 16, 32, 64, 128]:
            self.assertEqual(
                _eval_expr(scale_ast, {width_var: width}),
                1.0 / math.sqrt(width),
            )

    def test_pointer_shape_and_stride_bindings(self):
        _, _, tokens_var, width_var = self.parsed["shape_vars"]
        bindings = self.parsed["bindings"]

        for param, expected_name in [
            ("qReg", "q"),
            ("kReg", "k"),
            ("vReg", "v"),
            ("outReg", "out"),
            ("S_q", tokens_var),
            ("S_k", tokens_var),
            ("D", width_var),
        ]:
            node = bindings[param]
            self.assertIsInstance(node, ast.Name)
            self.assertEqual(node.id, expected_name, f"binding mismatch for {param}")

        expected_strides = [
            ("stride_qb", ("q", 0)), ("stride_qh", ("q", 1)),
            ("stride_qs", ("q", 2)), ("stride_qd", ("q", 3)),
            ("stride_kb", ("k", 0)), ("stride_kh", ("k", 1)),
            ("stride_kn", ("k", 2)), ("stride_kd", ("k", 3)),
            ("stride_vb", ("v", 0)), ("stride_vh", ("v", 1)),
            ("stride_vn", ("v", 2)), ("stride_vd", ("v", 3)),
            ("stride_ob", ("out", 0)), ("stride_oh", ("out", 1)),
            ("stride_om", ("out", 2)), ("stride_od", ("out", 3)),
        ]
        for param, expected in expected_strides:
            self.assertEqual(bindings[param], expected, f"stride binding mismatch for {param}")


if __name__ == "__main__":
    unittest.main()
