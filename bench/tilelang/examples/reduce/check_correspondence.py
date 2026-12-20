"""Check every K-L.3 quotation against the complete Python AST, without a GPU."""

import ast
from pathlib import Path
import re
import textwrap
import unittest

ROOT = Path(__file__).resolve().parent
NAMES = (
    "row_wise_sum",
    "row_wise_sum_reversed",
    "row_wise_max",
    "row_wise_max_inlined",
    "row_wise_sum_wrong_axis",
)


def check(python: str, lean: str) -> None:
    # The only syntax differences here are braces for indentation and semicolons.
    chunks = re.findall(r"^def (\w+) : Program := tilelang \{\n(.*?)^\}$", lean, re.M | re.S)
    functions = ast.parse(python).body[3:]  # docstring and two imports
    if len(functions) != len(NAMES) or len(chunks) != len(NAMES):
        raise ValueError("expected all four variants and the axis control")
    for name, func, (kernel, body) in zip(NAMES, functions, chunks):
        head, *tail = name.split("_")
        if kernel != head + "".join(word.title() for word in tail) + "Kernel":
            raise ValueError(f"unexpected kernel name {kernel}")
        source = textwrap.dedent("\n".join(
            line.removesuffix(" {").removesuffix(";")
            for line in body.splitlines() if line.strip() not in {"}", "};"}
        ))
        quoted, = ast.parse(source).body
        if func.name != name or ast.dump(func) != ast.dump(quoted):
            raise ValueError(f"quotation differs from {name}")


class Correspondence(unittest.TestCase):
    def setUp(self):
        self.python = (ROOT / "kernels.py").read_text()
        self.lean = (ROOT / "Kernels.lean").read_text()

    def test_match(self):
        check(self.python, self.lean)

    def test_mutations(self):
        for old, new in (
            ("dim=1", "dim=0"),
            ("clear=True", "clear=False"),
            ("B - 1 - j", "j"),
            ("X[i, j]", "X[0, j]"),
            ("Out[i] = result", "Out[i] = 0"),
            ("T.reduce_max", "T.reduce_sum"),
        ):
            with self.subTest(mutation=(old, new)), self.assertRaises(ValueError):
                check(self.python.replace(old, new, 1), self.lean)


if __name__ == "__main__":
    unittest.main()
