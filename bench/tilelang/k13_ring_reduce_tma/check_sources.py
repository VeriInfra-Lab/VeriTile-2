"""Check TileScale K13 (`kernel_ring_reduce_tma`) source pin and full Python AST parity."""
import argparse
import ast
import hashlib
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PY_SOURCE = HERE / "kernel_ring_reduce_tma.py"
ATTRIBUTION = HERE / "kernel_ring_reduce_tma.py.attribution"
LEAN_REF = HERE / "References.lean"

UPSTREAM_REPO = "tile-ai/tilescale"
UPSTREAM_SHA = "71e71457d40ed6e6a2dad297936bfdbff21d104b"
UPSTREAM_PATH = "examples/distributed/gemm_reducescatter/reduce_scatter_utils.py"
UPSTREAM_LINES = "13,18,172-198"
UPSTREAM_BLOB = "df941fff61b43d21477122b03a323bb5e10ff2aa"

EXPECTED_PY_SHA256 = "cd34ee0e50bce0e9fa61988b617b3b865d1844368c5367aa060f8e76e7fce7e3"
EXPECTED_PY_BLOB = "4e164e607e5db8e74e4bb1ac3cda19114698315b"
EXPECTED_AST_SHA256 = "5653dda69c9bec9bd9518aced053e95338767946f347ab3f69a495659e45fb0a"


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def fingerprint(tree: ast.AST) -> str:
    """Stable AST digest independent of Python 3.12+ empty optional fields."""
    def key(x):
        if isinstance(x, ast.AST):
            return type(x).__name__, [
                (k, key(v)) for k, v in ast.iter_fields(x) if v is not None and v != []
            ]
        if isinstance(x, list):
            return [key(v) for v in x]
        return x

    return hashlib.sha256(repr(key(tree)).encode()).hexdigest()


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
        elif ch == "{" and paren == 0 and bracket == 0:
            if brace == 0:
                header = stmt[:i].strip()
                if not header.endswith(":"):
                    return None
                if not stmt.rstrip().endswith("}"):
                    raise ValueError(f"trailing text after suite in: {stmt!r}")
                body = stmt[i + 1 : stmt.rstrip().rfind("}")]
                return header, body
            brace += 1
        elif ch == "}" and paren == 0 and bracket == 0:
            brace -= 1
    return None


def tilescale_suite_to_python(text: str, indent: int = 0) -> str:
    lines = []
    pad = "    " * indent
    for stmt in _split_top_level_stmts(text):
        dec_match = re.match(r"^(@[A-Za-z0-9_.]+)\s+(def\b.*)$", stmt, re.S)
        if dec_match:
            lines.append(f"{pad}{dec_match.group(1)}")
            stmt = dec_match.group(2)
        suite = _find_top_level_suite(stmt)
        if suite is not None:
            header, body = suite
            header_flat = re.sub(r"\s+", " ", header)
            lines.append(f"{pad}{header_flat}")
            lines.append(tilescale_suite_to_python(body, indent + 1))
        else:
            stmt_flat = re.sub(r"\s+", " ", stmt)
            lines.append(f"{pad}{stmt_flat}")
    return "\n".join(lines)


def check_attribution(attr_text: str) -> None:
    expected_source = f"# Source: {UPSTREAM_REPO}@{UPSTREAM_SHA} {UPSTREAM_PATH}:{UPSTREAM_LINES}"
    lines = attr_text.splitlines()
    if len(lines) < 3 or lines[0] != expected_source or lines[1] != "# Licence: MIT":
        raise ValueError("attribution header does not match pinned upstream source")


def check_correspondence(
    py_bytes: bytes,
    attr_text: str,
    lean_text: str,
    upstream_file: Path | None = None,
) -> None:
    check_attribution(attr_text)
    if hashlib.sha256(py_bytes).hexdigest() != EXPECTED_PY_SHA256:
        raise ValueError("kernel_ring_reduce_tma.py SHA-256 differs from pinned extract")
    if git_blob_sha1(py_bytes) != EXPECTED_PY_BLOB:
        raise ValueError("kernel_ring_reduce_tma.py Git blob SHA-1 differs from pinned extract")

    py_text = py_bytes.decode("utf-8")
    if upstream_file is not None:
        up_bytes = upstream_file.read_bytes()
        if git_blob_sha1(up_bytes) != UPSTREAM_BLOB:
            raise ValueError(f"{upstream_file.name}: upstream Git blob SHA-1 mismatch")
        up_lines = up_bytes.decode("utf-8").splitlines()
        py_lines = py_text.splitlines()
        if py_lines[0] != up_lines[12] or py_lines[1] != up_lines[17]:
            raise ValueError("minimal imports differ from upstream reduce_scatter_utils.py:13,18")
        if py_lines[4:] != up_lines[171:198]:
            raise ValueError("kernel_ring_reduce_tma body differs from upstream lines 172-198")

    py_mod = ast.parse(py_text)
    py_fn = extract_function(py_mod, "kernel_ring_reduce_tma")
    if len(py_fn.decorator_list) != 1 or ast.unparse(py_fn.decorator_list[0]) != "tilelang.jit(compile_once=True)":
        raise ValueError("expected exact @tilelang.jit(compile_once=True) host decorator")
    py_fn.decorator_list = []

    if fingerprint(py_fn) != EXPECTED_AST_SHA256:
        raise ValueError("Python factory AST fingerprint differs from pinned upstream digest")

    block = extract_tilescale_block(lean_text, "program")
    lean_py = tilescale_suite_to_python(block.replace("} else:", "}; else:"))
    lean_mod = ast.parse(lean_py)
    if len(lean_mod.body) != 1 or not isinstance(lean_mod.body[0], ast.FunctionDef):
        raise ValueError("References.lean quotation did not parse to a single factory function")
    lean_fn = lean_mod.body[0]

    if ast.dump(lean_fn) != ast.dump(py_fn):
        raise ValueError("References.lean AST differs from kernel_ring_reduce_tma.py")
    if fingerprint(lean_fn) != EXPECTED_AST_SHA256:
        raise ValueError("References.lean AST fingerprint differs from pinned upstream digest")


def run_self_test(py_bytes: bytes, attr_text: str, lean_text: str) -> None:
    lean_mutations = [
        ("begin_idx + 1", "begin_idx + 0"),
        ("num_splits - 1", "num_splits - 2"),
        ("i + 1 + begin_idx + 1", "i + begin_idx + 1"),
        ("accum[i, j] += data_local[i, j]", "accum[i, j] = data_local[i, j]"),
        ("by * block_N", "by * block_M"),
    ]
    for old, new in lean_mutations:
        assert old in lean_text, f"self-test anchor missing: {old}"
        try:
            check_correspondence(py_bytes, attr_text, lean_text.replace(old, new, 1))
        except ValueError:
            continue
        raise AssertionError(f"missed Lean mutation: {old!r} -> {new!r}")

    py_text = py_bytes.decode("utf-8")
    for old, new in [
        ("compile_once=True", "compile_once=False"),
        ("num_splits - 1", "num_splits - 2"),
    ]:
        assert old in py_text, f"self-test Python anchor missing: {old}"
        try:
            check_correspondence(py_text.replace(old, new, 1).encode("utf-8"), attr_text, lean_text)
        except ValueError:
            continue
        raise AssertionError(f"missed Python mutation: {old!r} -> {new!r}")

    try:
        check_correspondence(py_bytes, attr_text.replace(UPSTREAM_SHA, "0" * 40), lean_text)
    except ValueError:
        pass
    else:
        raise AssertionError("missed attribution SHA mutation")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="optional path to upstream reduce_scatter_utils.py")
    parser.add_argument("--self-test", action="store_true", help="verify mutations are rejected")
    args = parser.parse_args()

    py_bytes = PY_SOURCE.read_bytes()
    attr_text = ATTRIBUTION.read_text(encoding="utf-8")
    lean_text = LEAN_REF.read_text(encoding="utf-8")

    check_correspondence(py_bytes, attr_text, lean_text, args.upstream)
    if args.self_test:
        run_self_test(py_bytes, attr_text, lean_text)
    print("K13 kernel_ring_reduce_tma pin and full Python AST parity check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
