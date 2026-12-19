"""Compare complete K-L.4 function ASTs and exercise errors in both pairs."""

import ast
from pathlib import Path
import re
import textwrap
import unittest

ROOT = Path(__file__).resolve().parent
ENTRIES = {
    "naiveKernel": "naive_softmax",
    "stableKernel": "stable_softmax",
    "batchKernel": "stableSoftmaxKernel",
    "onlineKernel": "onlineSoftmaxKernel",
}


def check(python: str, lean: str) -> None:
    functions = ast.parse(python).body[3:]  # module docstring and two imports
    chunks = re.findall(r"^def (\w+) : Program := tilelang \{\n(.*?)^\}$", lean, re.M | re.S)
    if [key for key, _ in chunks] != list(ENTRIES) or len(functions) != len(ENTRIES):
        raise ValueError("expected exactly two pairs of softmax kernels")
    for func, (name, body) in zip(functions, chunks):
        # Keep all expressions, keywords and decorators. Only the Lean block
        # delimiters and statement separators differ in this source subset.
        source = textwrap.dedent("\n".join(
            line.removesuffix(" {").removesuffix(";")
            for line in body.splitlines() if line.strip() not in {"}", "};"}
        ))
        quoted, = ast.parse(source).body
        if func.name != ENTRIES[name] or ast.dump(func) != ast.dump(quoted):
            raise ValueError(f"quotation differs from {name}")


class Correspondence(unittest.TestCase):
    def setUp(self):
        self.python = (ROOT / "kernels.py").read_text()
        self.lean = (ROOT / "Kernels.lean").read_text()

    def test_match(self):
        check(self.python, self.lean)

    def test_mutations(self):
        for old, new in (
            ("T.bfloat16", "T.float32"),
            ("dim=1", "dim=0"),
            ("clear=True", "clear=False"),
            ("Row[0, j] - Peak[0]", "Row[0, j]"),
            ("T.reduce_max", "T.reduce_min"),
            ("Peak[0] = Consts[1]", "Peak[0] = 0.0"),
            ("T.serial(B)", "T.serial(B - 1)"),
            ("scale * Total[0] + term", "Total[0] + term"),
            ("Peak[0] = next_peak", "Peak[0] = x"),
            ("X[i, j] - Peak[0]", "X[i, 0] - Peak[0]"),
            ("E[0, j] / Total[0]", "E[0, j]"),
            ("T.exp2(Row[0, j] * Consts[0])", "T.exp2(Row[0, j])"),
        ):
            with self.subTest(mutation=(old, new)):
                self.assertIn(old, self.python)
                self.assertIn(old, self.lean)
                with self.assertRaises(ValueError):
                    check(self.python.replace(old, new, 1), self.lean)
                with self.assertRaises(ValueError):
                    check(self.python, self.lean.replace(old, new, 1))


if __name__ == "__main__":
    unittest.main()
