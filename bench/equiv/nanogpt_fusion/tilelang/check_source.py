"""Compare the project-written (项目自写) fused TileLang kernels with their Lean quotations (#2673).

Each complete JIT function in kernels.py, decorator and arguments included, must equal the
AST of its `tilelang { }` quotation in Kernels.lean. Four mutations must be rejected.
"""
import ast
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from scripts.transcribe_tilelang_roots import as_python

ENTRIES = {"fusedLinearGelu": "fused_linear_gelu", "fusedLinearResidual": "fused_linear_residual"}
MUTATIONS = [
    ("fused_linear_gelu", "T.erf(z /", "T.erf(-z /"),
    ("fused_linear_gelu", "W[c, k]", "W[k, c]"),
    ("fused_linear_residual", "Res[r, c] + ", ""),
    ("fused_linear_residual", "Acc[0] = 0.0", "Acc[0] = 1.0"),
]


def check(python, lean):
    functions = [n for n in ast.parse(python).body if isinstance(n, ast.FunctionDef)]
    pairs = re.findall(r"^def (\w+) : Program := (tilelang \{.*?^\})", lean, re.M | re.S)
    if [f.name for f in functions] != list(ENTRIES.values()) or [k for k, _ in pairs] != list(ENTRIES):
        raise ValueError("missing, duplicated or reordered entry")
    for fn, (key, quotation) in zip(functions, pairs):
        actual, = ast.parse(as_python(quotation)).body
        if ast.dump(actual) != ast.dump(fn):
            raise ValueError(f"{key}: source differs from Lean")
    return len(functions)


def main():
    python = (HERE / "kernels.py").read_text()
    lean = (HERE / "Kernels.lean").read_text()
    count = check(python, lean)
    for name, old, new in MUTATIONS:
        start = python.index("def " + name + "(")
        if old not in python[start:]:
            raise AssertionError(f"{name}: mutation site {old!r} not found")
        try:
            check(python[:start] + python[start:].replace(old, new, 1), lean)
        except ValueError:
            continue
        raise AssertionError(f"{name}: accepted mutation {old!r} -> {new!r}")
    print(f"{count} project-written JIT entries match Kernels.lean, {len(MUTATIONS)} mutations rejected")


if __name__ == "__main__":
    main()
