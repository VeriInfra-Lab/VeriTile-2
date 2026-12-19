"""CPU-only source and active-window checks. Run from any working directory."""
import ast
import csv
import hashlib
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.transcribe_tilelang_roots import as_python

TASKS = {
    "vector_addition": ("A1", "59c7185e687693b18dbc86c0ae0862e18826227a"),
    "softmax_triton3": ("A2", "850ce4f60ad8f85a2486ab2f3caffff43c90280a"),
    "matmul_triton1": ("B1", "bc65bf3bc03ae508ab97682af2eaf2ca1b88d01b"),
    "matrix_transpose": ("B2", "1c381e1dff209704e04119b756c2b5a4af3ba5bd"),
    "attention_fwd_triton2": ("C1", "5a037b4db150d0320445d3ce374ec33e63f71982"),
    "rotary_transform": ("C2", "e54e2f729a8191579687d04f03d8335bcc30377f"),
}
ROOTS = ("transpose", "row_softmax", "product", "attention", "rotary")


def compare(py_source, lean, names):
    for name in names:
        fn, = [n for n in ast.parse(py_source).body if isinstance(n, ast.FunctionDef) and n.name == name]
        decl = "vectorAddTiledKernel" if name == "vector_add_tiled" else name + "Program"
        quote, = re.findall(r"^def " + decl + r" : Program := (tilelang \{.*?^\})", lean, re.M | re.S)
        actual, = ast.parse(as_python(quote)).body
        if ast.dump(actual) != ast.dump(fn):
            raise ValueError(f"{name} differs from Lean")


class Families(unittest.TestCase):
    def test_bindings(self):
        sys.path.insert(0, str(HERE))
        from check_bindings import PORTS, check
        lean = (HERE / "Bindings.lean").read_text()
        self.assertEqual({task for task, _ in PORTS.values()}, set(TASKS))
        changes = {
            "add": (("xs i + ys i", "xs i - ys i"), ("i < n → t.cell", "i ≤ n → t.cell")),
            "softmax": (("xs i + ms i", "xs i - ms i"), ("runSoftmax xs (some ms)", "runSoftmax xs none")),
            "product": (("a row j *", "a row j +"), ("x (i*k+j)", "x (j*k+i)")),
            "transpose": (("xs row col", "xs col row"), ("c.val*m+r.val", "r.val*d+c.val")),
            "attention": (("qs (m/128)", "qs (m/64)"), ("d : Fin 96", "d : Fin 64")),
            "rotation": (("-sn else sn", "sn else sn"), ("2*h ≤ i", "2*h < i")),
        }
        for name, mutations in changes.items():
            with self.subTest(name=name):
                check(name, lean)
                for old, new in mutations:
                    self.assertIn(old, lean)
                    with self.assertRaisesRegex(ValueError, name):
                        check(name, lean.replace(old, new, 1))

    def test_roster(self):
        with (ROOT / "experiments/interp_gpu/specs/ASSIGNMENT.tsv").open() as handle:
            assignments = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual(len(assignments), 183)
        self.assertEqual({r["family"] for r in assignments}, {v[0] for v in TASKS.values()})
        for name, (family, blob) in TASKS.items():
            row, = [r for r in assignments if r["task"] == name]
            self.assertEqual(row["family"], family)
            data = (ROOT / row["source_at_39f6669c"]).read_bytes()
            self.assertEqual(hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(), blob)

    def test_roundtrip(self):
        for path, names, mutations in [
            (HERE.parent / "elementwise", ("vector_add_tiled",), [("A_shared[j] +", "A_shared[j] -")]),
            (HERE, ROOTS, [("Out[col, row]", "Out[row, col]"),
                           ("z + inc", "z - inc"),
                           ("tile * 32 + j < K", "tile * 32 + j <= K"),
                           ("row // 128", "row // 64"),
                           ("-sn, sn", "sn, sn")]),
        ]:
            py = (path / "kernels.py").read_text()
            lean = (path / "Kernels.lean").read_text()
            compare(py, lean, names)
            for old, new in mutations:
                with self.subTest(mutation=old), self.assertRaises(ValueError):
                    compare(py.replace(old, new, 1), lean, names)

    def test_active_prefix(self):
        tree = ast.parse((HERE / "kernels.py").read_text())
        tree.body = [n for n in tree.body if getattr(n, "name", None) == "add_windows"]
        scope = {}
        exec(compile(tree, "kernels.py", "exec"), scope)
        for n in (0, 1, 1023, 1024, 1025, 2049):
            windows = list(scope["add_windows"](n))
            self.assertEqual([b + j for b, size in windows for j in range(size)], list(range(n)))
            self.assertTrue(all(0 < size <= 1024 for _, size in windows))


if __name__ == "__main__":
    unittest.main()
