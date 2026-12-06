"""Check nanoGPT's two Python JIT entrypoints against their Lean quotations."""
import ast
from pathlib import Path
import re
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from scripts.bench.jit_correspondence import check, quotation

KERNELS = {"embedding_forward": "forwardKernel", "embedding_backward": "backwardKernel"}


def compare(python, lean):
    functions = {fn.name: fn for fn in ast.parse(python).body if isinstance(fn, ast.FunctionDef)
                 and any(ast.unparse(d) == "triton.jit" for d in fn.decorator_list)}
    if functions.keys() != KERNELS.keys():
        raise ValueError("embedding entrypoints differ")
    for name, definition in KERNELS.items():
        result = check(python, lean, name, definition)
        signature, body = quotation(lean, definition)
        binders = re.findall(r"\(([^():]*?)\s*:\s*(RegionName|Nat)\s*\)", signature)
        params = [(arg, typ) for names, typ in binders for arg in names.split()]
        expected = [(arg.arg, "Nat" if arg.arg in result["constexpr_parameters"] else "RegionName")
                    for arg in functions[name].args.args]
        if params != expected:
            raise ValueError(f"{name}: positional binders differ")
        # Python pointers are untyped at the call boundary. The Lean index
        # region supplies the int64 input required by the embedding spec.
        regions = [line.split() for line in body.splitlines() if line.lstrip().startswith("tl.region ")]
        if regions != [["tl.region", "idx", "=", "tl.int64"]]:
            raise ValueError(f"{name}: expected the int64 index region")


class EmbeddingTwins(unittest.TestCase):
    python = (HERE / "embedding.py").read_text()
    lean = (HERE / "Kernels.lean").read_text()

    def test_twin_kernels(self):
        compare(self.python, self.lean)

    def test_rejects_drift(self):
        for side, old, new, error in [
            ("python", "a + b, mask=mask", "a - b, mask=mask", "statement correspondence"),
            ("lean", "tl.atomic_add(dwte", "tl.store(dwte", "statement correspondence"),
            ("python", "idx, wte, wpe, out,", "idx, wpe, wte, out,", "positional binders"),
            ("lean", "tl.region idx = tl.int64", "tl.region idx = tl.int32", "int64 index"),
        ]:
            with self.subTest(side=side, change=new):
                source = getattr(self, side)
                self.assertIn(old, source)
                mutated = source.replace(old, new, 1)
                with self.assertRaisesRegex(ValueError, error):
                    if side == "python":
                        compare(mutated, self.lean)
                    else:
                        compare(self.python, mutated)


if __name__ == "__main__":
    unittest.main()
