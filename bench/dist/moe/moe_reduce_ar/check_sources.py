"""Check six whole JIT bodies and the gate-built producer slice offline."""
import ast
import hashlib
import re
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check():
    raw = (HERE / "moe_reduce_ar.py").read_bytes().split(b"\n", 3)[3]
    blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
    if hashlib.sha1(blob).hexdigest() != "bbe8571dd462bc7a8d7df27ad0e1de7016e4c07b":
        raise ValueError("D5 source differs from the pinned Git blob")
    functions = [f for f in ast.parse(raw).body if isinstance(f, ast.FunctionDef)
                 and any("jit" in raw.splitlines()[d.lineno-1].decode() for d in f.decorator_list)]
    cases = (HERE / "SourceCases.lean.in").read_text()
    pattern = r"^def (\w+) \(sig : CallSignature\)\n(.*?) : Body :=\n  with_triton_signature sig in triton \{\n(.*?)^\}"
    entries = re.findall(pattern, cases, re.M | re.S)
    if [name for name, _, _ in entries] != [f.name for f in functions] or len(entries) != 6:
        raise ValueError("missing or extra JIT body")
    for f, (name, binders, body) in zip(functions, entries):
        expected = f.body[1:] if ast.get_docstring(f) else f.body
        actual = ast.parse(textwrap.dedent(body)).body
        if (list(map(ast.dump, expected)) != list(map(ast.dump, actual))
                or re.findall(r"\((\w+) :", binders) != [a.arg for a in f.args.args]):
            raise ValueError(f"{name}: source or parameter mismatch")
    lean = (HERE / "Kernels.lean").read_text()
    body = lean.split("with_triton_signature producerSig in triton {\n")[1].split("\n}")[0]
    if textwrap.dedent(body) != textwrap.dedent("\n".join(raw.decode().splitlines()[394:401])):
        raise ValueError("producer publication mismatch")


if __name__ == "__main__":
    check()
    print("6 complete D5 source bodies and producer publication checked")
