"""Check that Source.lean quotes the five V3.1 JIT entries of v3-agree-001/softmax.py (#2673).

Each quotation body must equal the batch entry's body line for line after removing the
common indentation, its signature must list the batch parameters in order, and the
rebuilt entry must have the same Python AST. A self-test confirms that a changed
statement, a dropped terminal store and a renamed parameter are each rejected.
"""
import ast
from pathlib import Path
import re
import sys
from textwrap import dedent, indent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEAN = HERE / "Source.lean"
BATCH = ROOT / "experiments/interp_gpu/batches/v3-agree-001/softmax.py"
# (Lean kernel, signature, batch entry)
ENTRIES = [("sourceMax", "maxSignature", "_max"), ("sourceExp", "expSignature", "_exp"),
           ("sourceSum", "sumSignature", "_sum"), ("sourceDiv", "divSignature", "_div"),
           ("sourceFused", "fusedSignature", "_fused")]


def quotation(lean, key, signature):
    """Return (pointer names, constexpr names, body) of one quoted kernel."""
    sig, = re.findall(rf"^def {signature} : CallSignature where\n(.*?)(?=^\S)", lean, re.M | re.S)
    ptrs = re.findall(r'\("(\w+)", \.\w+\)', re.search(r"pointers := \[(.*?)\]", sig).group(1))
    consts = re.findall(r'"(\w+)"', re.search(r"constexpr := \[(.*?)\]", sig).group(1))
    body, = re.findall(rf"^def {key} .*?with_triton_signature {signature} in triton \{{\n(.*?)^  \}}",
                       lean, re.M | re.S)
    return ptrs, consts, dedent(body)


def jit_entries(source):
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    out = {}
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and any(ast.unparse(d) == "triton.jit" for d in fn.decorator_list):
            body = "".join(lines[fn.body[0].lineno - 1:fn.end_lineno])
            out[fn.name] = (fn, dedent(body))
    return out


def check(lean, source):
    entries = jit_entries(source)
    if list(entries) != [name for _, _, name in ENTRIES]:
        raise ValueError(f"batch JIT entries changed: {list(entries)}")
    for key, signature, name in ENTRIES:
        ptrs, consts, body = quotation(lean, key, signature)
        fn, batch_body = entries[name]
        if body != batch_body:
            raise ValueError(f"{name}: quotation text differs from the batch body")
        args = [a.arg for a in fn.args.args]
        if args != ptrs + consts:
            raise ValueError(f"{name}: signature {ptrs + consts} differs from parameters {args}")
        rebuilt = ast.parse(f"def {name}({', '.join(args)}):\n" + indent(body, "    ")).body[0]
        fn_plain = ast.parse(ast.unparse(fn)).body[0]
        fn_plain.decorator_list = []
        for a in fn_plain.args.args:
            a.annotation = None
        if ast.dump(rebuilt) != ast.dump(fn_plain):
            raise ValueError(f"{name}: AST differs from the quotation")
    return len(ENTRIES)


def self_test(lean, source):
    mutants = {
        "changed statement": lean.replace("e = libdevice.exp(v - tl.max(v, axis=0)).to(tl.float16)",
                                          "e = libdevice.exp(v).to(tl.float16)", 1),
        "dropped terminal store": lean.replace(
            "\n    tl.store(s + row, tl.sum(v, axis=0))\n", "\n", 1),
        "renamed parameter": lean.replace('pointers := [("e", .fp16), ("s", .fp32), ("y", .fp32)]',
                                          'pointers := [("e", .fp16), ("t", .fp32), ("y", .fp32)]', 1),
    }
    for label, text in mutants.items():
        if text == lean:
            raise AssertionError(f"self-test mutant not applied: {label}")
        try:
            check(text, source)
        except ValueError:
            continue
        raise AssertionError(f"self-test mutant accepted: {label}")
    return len(mutants)


if __name__ == "__main__":
    lean, source = LEAN.read_text(), BATCH.read_text()
    count = check(lean, source)
    rejected = self_test(lean, source)
    print(f"{count} V3.1 JIT entries match Source.lean; {rejected} self-test mutants rejected.")
