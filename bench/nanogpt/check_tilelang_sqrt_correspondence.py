"""Source correspondence for the #2782 `T.sqrt` restatements of the nanoGPT TileLang kernels.

For each family, every `@tilelang.jit` function of `tilelang/kernels_sqrt.py` must have the same
Python AST as the Lean quotation of the same kernel in `tilelang/KernelsSqrt.lean`, read back as
Python. `--self-test` also checks that a one-token change on either side is caught.
"""
import argparse
import ast
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import transcribe_tilelang_roots as quotes

# family -> (Lean definition, Python function) pairs
PAIRS = {
    "adamw": [("adamwKernel", "adamw_step"), ("coupledL2Kernel", "adamw_coupled_l2_step")],
    "gelu": [("backwardKernel", "gelu_backward")],
    "grad_clip": [("coefficientKernel", "coefficient")],
    "layernorm": [("forwardBiasTemplate", "layernorm_forward_bias"),
                  ("forwardNoBiasTemplate", "layernorm_forward_nobias")],
}
QUOTE = re.compile(r"\bdef\s+(\w+)\s*:\s*Program\s*:=\s*(tilelang \{.*?^\})", re.M | re.S)


def python_functions(text):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(text).body
            if isinstance(n, ast.FunctionDef)}


def check(family, py_text=None, lean_text=None):
    d = ROOT / "bench/nanogpt" / family / "tilelang"
    py_text = (d / "kernels_sqrt.py").read_text() if py_text is None else py_text
    lean_text = (d / "KernelsSqrt.lean").read_text() if lean_text is None else lean_text
    py = python_functions(py_text)
    lean = {m.group(1): m.group(2) for m in QUOTE.finditer(lean_text)}
    if sorted(py) != sorted(p for _, p in PAIRS[family]):
        raise ValueError(f"{family}: kernels_sqrt.py functions {sorted(py)}")
    for lean_name, py_name in PAIRS[family]:
        if lean_name not in lean:
            raise ValueError(f"{family}: no quotation {lean_name}")
        # `as_python` reads a decorator and its `def` on one line; the LayerNorm quotations split them.
        quote = re.sub(r"^(\s*@.*)\n\s*(def )", r"\1 \2", lean[lean_name], flags=re.M)
        body = ast.parse(quotes.as_python(quote)).body
        if len(body) != 1 or ast.dump(body[0], include_attributes=False) != py[py_name]:
            raise ValueError(f"{family}: AST mismatch for {py_name} vs {lean_name}")


def self_test(family):
    d = ROOT / "bench/nanogpt" / family / "tilelang"
    py_text, lean_text = (d / "kernels_sqrt.py").read_text(), (d / "KernelsSqrt.lean").read_text()
    for side, text in (("python", py_text), ("lean", lean_text)):
        start = text.index("def ", text.index("@tilelang.jit") if side == "python" else text.index("tilelang {"))
        mutated = text[:start] + text[start:].replace("T.sqrt(", "T.exp2(", 1)
        if mutated == text:
            raise AssertionError(f"{family}: no T.sqrt on the {side} side")
        try:
            check(family, *((mutated, None) if side == "python" else (None, mutated)))
        except ValueError:
            continue
        raise AssertionError(f"{family}: {side} mutation T.sqrt -> T.exp2 not caught")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    for family in PAIRS:
        check(family)
        if args.self_test:
            self_test(family)
    print(f"nanoGPT TileLang T.sqrt source correspondence: PASS ({', '.join(PAIRS)})")


if __name__ == "__main__":
    main()
