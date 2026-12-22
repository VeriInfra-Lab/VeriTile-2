"""Compare the complete Python functions, including JIT options, with the four Lean sources."""
import ast
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.transcribe_tilelang_roots import as_python

FAMILIES = {
    "logexp": {"direct": "log_exp", "guarded": "log_exp_guarded"},
    "softmaxreciprocal": {"direct": "stable_softmax", "reciprocal": "reciprocal_softmax"},
    "hyperconnectionsdepth": {k: k for k in ("scalarKernel", "matrixKernel",
                                             "scalarOptimized", "matrixOptimized")},
    "hyperconnectionswidth": {k: k for k in ("scalarKernel", "matrixKernel", "scalarMiddle",
                                             "matrixMiddle", "scalarOptimized", "matrixOptimized")},
}


def check(family, python, lean):
    functions = [n for n in ast.parse(python).body if isinstance(n, ast.FunctionDef)]
    pairs = re.findall(r"^def (\w+) : Program := (tilelang \{.*?^\})", lean, re.M | re.S)
    names = FAMILIES[family]
    if [f.name for f in functions] != list(names.values()) or [k for k, _ in pairs] != list(names):
        raise ValueError(f"{family}: missing, duplicated or reordered entry")
    for fn, (key, quotation) in zip(functions, pairs):
        actual, = ast.parse(as_python(quotation)).body
        if ast.dump(actual) != ast.dump(fn):
            raise ValueError(f"{family}/{key}: source differs from Lean")


def main():
    for family, names in FAMILIES.items():
        python = (HERE / family / "kernels.py").read_text()
        lean = (HERE / family / "Kernels.lean").read_text()
        check(family, python, lean)
        for name in names.values():
            start = python.index("def " + name + "(")
            bad = python[:start] + python[start:].replace("Consts[0]", "Consts[1]", 1)
            try:
                check(family, bad, lean)
            except ValueError:
                continue
            raise AssertionError(f"{family}/{name}: accepted changed scale index")
    print(f"{sum(map(len, FAMILIES.values()))} pairs match, all scale-index mutations rejected")


if __name__ == "__main__":
    main()
