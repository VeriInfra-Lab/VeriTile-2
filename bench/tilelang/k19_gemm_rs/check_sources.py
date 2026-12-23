#!/usr/bin/env python3
"""Check TileScale K19 producer source pin and full AST parity with References.lean."""
import argparse
import ast
import copy
import hashlib
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PY_SOURCE = HERE / "gemm_rs_producer.py"
LEAN_REF = HERE / "References.lean"

# SHA-256 of pinned gemm_rs_producer.py (minimal imports + lines 14-74 of
# tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b
# examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py).
PINNED_FILE_SHA256 = "cd43e556f5d9f8884f5eabed39fc4a8175940fe9178580c5367bbd285d2f7dda"
# SHA-256 of verbatim upstream lines 14-74 of example_gemm_rs_overlapped.py.
PINNED_SLICE_SHA256 = "40b641a61837a574887ce836aaf7fba9912e730dd5de80a938cbaf87439b850e"


def extract_function(module: ast.Module, name: str) -> ast.FunctionDef:
    found = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError(f"expected exactly one top-level function {name!r}, found {len(found)}")
    return found[0]


def extract_tilescale_block(lean_text: str, def_name: str) -> str:
    """Extract the balanced body of `def <def_name> : Program := tilescale { ... }`."""
    pat = re.compile(rf"\bdef\s+{re.escape(def_name)}\s*:\s*Program\s*:=\s*tilescale\s*\{{")
    matches = list(pat.finditer(lean_text))
    if len(matches) != 1:
        raise ValueError(f"expected one tilescale quotation for {def_name!r}, found {len(matches)}")
    start = matches[0].end()
    depth = 1
    in_str = False
    esc = False
    i = start
    while i < len(lean_text) and depth > 0:
        ch = lean_text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return lean_text[start:i]
        i += 1
    raise ValueError(f"unclosed tilescale quotation for {def_name!r}")


def _split_top_level_stmts(suite_text: str) -> list[str]:
    parts = []
    buf = []
    brace = paren = bracket = 0
    in_str = False
    esc = False
    for ch in suite_text:
        if in_str:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch == "{":
            brace += 1
            buf.append(ch)
        elif ch == "}":
            brace -= 1
            buf.append(ch)
        elif ch == "(":
            paren += 1
            buf.append(ch)
        elif ch == ")":
            paren -= 1
            buf.append(ch)
        elif ch == "[":
            bracket += 1
            buf.append(ch)
        elif ch == "]":
            bracket -= 1
            buf.append(ch)
        elif ch == ";" and brace == 0 and paren == 0 and bracket == 0:
            s = "".join(buf).strip()
            if s:
                parts.append(s)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_top_level_suite(stmt: str) -> tuple[str, str] | None:
    brace = paren = bracket = 0
    in_str = False
    esc = False
    for i, ch in enumerate(stmt):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
        elif ch == "{":
            if brace == 0 and paren == 0 and bracket == 0:
                header = stmt[:i].strip()
                if not header.endswith(":"):
                    raise ValueError(f"expected ':' before suite in {stmt[:60]!r}")
                rest = stmt[i + 1:].strip()
                if not rest.endswith("}"):
                    raise ValueError(f"trailing text after suite in {stmt[:60]!r}")
                return header, rest[:-1]
            brace += 1
        elif ch == "}":
            brace -= 1
    return None


def tilescale_suite_to_python(suite_text: str, indent: int = 0) -> str:
    lines = []
    prefix = " " * indent
    for stmt in _split_top_level_stmts(suite_text):
        # Handle leading decorators like `@T.macro def ...` or `@T.prim_func def ...`.
        while stmt.startswith("@"):
            m = re.match(r"^(@[^\s]+)\s+(.*)$", stmt, re.S)
            if not m:
                raise ValueError(f"malformed decorator in {stmt[:60]!r}")
            lines.append(prefix + m.group(1))
            stmt = m.group(2).strip()
        suite = _find_top_level_suite(stmt)
        if suite is None:
            lines.append(prefix + " ".join(stmt.split()))
        else:
            header, body = suite
            lines.append(prefix + " ".join(header.split()))
            lines.append(tilescale_suite_to_python(body, indent + 4))
    return "\n".join(lines)


def project_expected(py_text: str) -> ast.FunctionDef:
    """Parse pinned Python source and apply only the 3 documented syntax adaptations."""
    fn = copy.deepcopy(extract_function(ast.parse(py_text), "gemm_kernel"))
    if len(fn.decorator_list) != 1 or ast.unparse(fn.decorator_list[0]) != "tilelang.jit(compile_once=True)":
        raise ValueError("unexpected decorator on gemm_kernel")
    fn.decorator_list = []

    helpers = [n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == "swizzle_2d"]
    if len(helpers) != 1:
        raise ValueError("expected exactly one swizzle_2d helper")
    swizzle = helpers[0]
    if swizzle.decorator_list:
        raise ValueError("expected undecorated swizzle_2d in pinned Python source")
    swizzle.decorator_list = [ast.parse("T.macro", mode="eval").body]
    if not isinstance(swizzle.body[-1], ast.Return) or not isinstance(swizzle.body[-1].value, ast.Tuple):
        raise ValueError("expected tuple return in swizzle_2d")
    pair = swizzle.body[-1].value
    swizzle.body[-1:] = [
        ast.Assign([ast.Name("coords", ast.Store())], pair),
        ast.Return(ast.Name("coords", ast.Load())),
    ]
    return fn


def check_pin(py_bytes: bytes, upstream: Path | None = None) -> None:
    file_sha = hashlib.sha256(py_bytes).hexdigest()
    if file_sha != PINNED_FILE_SHA256:
        raise ValueError(f"gemm_rs_producer.py SHA-256 mismatch: {file_sha}")
    lines = py_bytes.decode("utf-8").splitlines(keepends=True)
    if len(lines) < 67:
        raise ValueError(f"unexpected line count in gemm_rs_producer.py: {len(lines)}")
    slice_bytes = "".join(lines[6:67]).encode("utf-8")
    slice_sha = hashlib.sha256(slice_bytes).hexdigest()
    if slice_sha != PINNED_SLICE_SHA256:
        raise ValueError(f"gemm_kernel slice (upstream lines 14-74) SHA-256 mismatch: {slice_sha}")
    if upstream is not None:
        up_lines = upstream.read_text(encoding="utf-8").splitlines(keepends=True)
        up_slice = "".join(up_lines[13:74]).encode("utf-8")
        if up_slice != slice_bytes:
            raise ValueError(f"upstream {upstream}:14-74 differs from gemm_rs_producer.py")


def check_parity(py_text: str, lean_text: str) -> None:
    expected = project_expected(py_text)
    block = extract_tilescale_block(lean_text, "program")
    py_from_lean = tilescale_suite_to_python(block.replace("} else:", "}; else:"))
    parsed = ast.parse(py_from_lean)
    if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.FunctionDef):
        raise ValueError("expected a single top-level FunctionDef in References.program")
    actual = parsed.body[0]
    if ast.dump(actual) != ast.dump(expected):
        raise ValueError("AST mismatch between gemm_rs_producer.py and References.lean")
    for marker in ("compile_once=True", "def swizzle_2d", "return pid_m, pid_n", "return (pid_m, pid_n)"):
        if marker not in lean_text:
            raise ValueError(f"missing parser-refusal probe marker in References.lean: {marker!r}")


def self_test(py_bytes: bytes, lean_text: str) -> None:
    py_text = py_bytes.decode("utf-8")
    lean_mutations = [
        ('T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release")',
         'T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="relaxed")'),
        ('T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")',
         'T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="weak")'),
        ('T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")',
         'T.st(scatter_signal_buf[segment], 1, scope="sys", sem="release")'),
        ('num_pid_n * tiled_m_size - 1', 'num_pid_n * tiled_m_size - 2'),
        ('(local_rank + 1)', '(local_rank + 0)'),
        ('T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")', 'T.sync_threads()'),
    ]
    anchor = lean_text.index("def program : Program := tilescale {")
    head, tail = lean_text[:anchor], lean_text[anchor:]
    for old, new in lean_mutations:
        if old not in tail:
            raise AssertionError(f"self-test anchor not found in program block: {old!r}")
        mutated = head + tail.replace(old, new, 1)
        try:
            check_parity(py_text, mutated)
        except (ValueError, SyntaxError):
            continue
        raise AssertionError(f"missed Lean mutation: {old!r} -> {new!r}")

    mutated_py = py_bytes.replace(b"GROUP_SIZE_M = 8", b"GROUP_SIZE_M = 4", 1)
    try:
        check_pin(mutated_py)
    except ValueError:
        pass
    else:
        raise AssertionError("missed Python pin mutation")
    try:
        check_parity(mutated_py.decode("utf-8"), lean_text)
    except ValueError:
        pass
    else:
        raise AssertionError("missed Python AST mutation")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="optional pinned example_gemm_rs_overlapped.py to verify lines 14-74")
    parser.add_argument("--self-test", action="store_true", help="verify mutations are rejected")
    args = parser.parse_args()

    py_bytes = PY_SOURCE.read_bytes()
    lean_text = LEAN_REF.read_text(encoding="utf-8")
    check_pin(py_bytes, args.upstream)
    check_parity(py_bytes.decode("utf-8"), lean_text)
    if args.self_test:
        self_test(py_bytes, lean_text)
    print("K19 TileScale source pin and full AST parity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
