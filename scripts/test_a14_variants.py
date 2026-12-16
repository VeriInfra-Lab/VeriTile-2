"""CPU source controls for the A14 overlay. No claim about an installed GPU binary."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.bench.a14_variants import BACKEND, D1, INPUTS, MOE, pinned, render


def functions(tree):
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def check(name, source):
    family, _ = INPUTS[name]
    original = ast.parse((MOE / family / (name + ".py")).read_text())
    compile(source, name, "exec")
    tree = ast.parse(source)
    roots = functions(tree)
    sync = "__syncthreads()"
    if family == D1:
        extra = "from triton_dist.language.extra.cuda.language_extra import __syncthreads"
        tree.body.remove(next(n for n in tree.body if ast.unparse(n) == extra))
        launches = ["all_to_all_single_2d_kernel", "cp_from_recv_buf"]
        copy = roots["cp_from_recv_buf"]
        sites = [(next(n.body for n in copy.body if isinstance(n, ast.If)
                       and ast.unparse(n.test) == "IS_INTRA_NODE"), False)]
    else:
        launches = ["all_to_all_v_2d_kernel"]
        root = roots[launches[0]]
        exchange = roots["exchange_split_offset_2d_intra_node"]
        sites = [(next(n.body for n in root.body if isinstance(n, ast.If)
                       and ast.unparse(n.test) == "pid == 0"), False),
                 (exchange.body, True), (exchange.body, False)]
    for block, is_exchange in sites:
        idx = next(i for i, n in enumerate(block) if
                   (is_exchange and isinstance(n, ast.With)) or
                   (not is_exchange and ast.unparse(n).startswith("barrier_all_intra_node_atomic_cas_block(")))
        if not 0 < idx < len(block) - 1 or any(
                ast.unparse(block[i]) != sync for i in (idx - 1, idx + 1)):
            raise ValueError("missing adjacent CTA barrier")
        del block[idx + 1], block[idx - 1]
    for kernel in launches:
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Subscript) and ast.unparse(n.func.value) == kernel]
        if len(calls) != 1 or [ast.literal_eval(k.value) for k in calls[0].keywords
                               if k.arg == "num_warps"] != [32]:
            raise ValueError("expected 32 launch warps")
        body = roots[kernel].body
        if [ast.unparse(n) for n in body[:2]] != [
                "tl.static_assert(tl.extra.cuda.num_warps() == 32)",
                "tl.static_assert(tl.extra.cuda.num_threads() == 1024)"]:
            raise ValueError("missing per-build guard")
        del body[:2]
    if ast.dump(tree) != ast.dump(original):
        raise ValueError("unexpected A14 delta")


class TestA14(unittest.TestCase):
    def test_delta_and_controls(self):
        for name in INPUTS:
            source = render(name)
            check(name, source)
            # Mutate every new barrier. Existing barriers may not mask a deletion.
            lines = source.splitlines(keepends=True)
            killed = 0
            for i, line in enumerate(lines):
                if line.strip() == "__syncthreads()  # A14":
                    with self.assertRaises(ValueError):
                        check(name, "".join(lines[:i] + lines[i+1:]))
                    killed += 1
            expected = 2 if name.startswith(D1) else 6
            self.assertEqual(killed, expected)
            for a, b in (("num_warps=32", "num_warps=4"),
                         ("num_threads() == 1024", "num_threads() == 128"),
                         ("num_warps() == 32", "num_warps() == 4")):
                with self.assertRaises(ValueError):
                    check(name, source.replace(a, b, 1))

    def test_backend_pin(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "driver.c"
            path.write_text("config.blockDimY = 2;")
            with self.assertRaises(ValueError):
                pinned(path, BACKEND["backend/driver.c"])
