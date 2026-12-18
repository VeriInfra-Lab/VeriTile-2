"""Check TileScale all_to_all_single_2d Python source against Kernels.lean quotations."""
import ast
import importlib.util
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PY_SOURCE = HERE / "all_to_all_single_2d_tilescale.py"
LEAN_KERNELS = HERE / "Kernels.lean"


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
    """Split a `{ stmt1; stmt2; ... }` body on top-level semicolons."""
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
    """If `stmt` has the form `<header>: { <body> }` at top level, return `(header, body)`."""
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
                # Find matching closing brace at end of stmt.
                if not stmt.rstrip().endswith("}"):
                    raise ValueError(f"trailing text after suite in: {stmt!r}")
                body = stmt[i + 1 : stmt.rstrip().rfind("}")]
                return header, body
            brace += 1
        elif ch == "}" and paren == 0 and bracket == 0:
            brace -= 1
    return None


def tilescale_suite_to_python(text: str, indent: int = 0) -> str:
    """Convert TileScale `{ ; }` suite syntax to standard indented Python."""
    lines = []
    pad = "    " * indent
    for stmt in _split_top_level_stmts(text):
        # Handle leading `@T.prim_func def ...` decorator on its own line.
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


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        return f"{node.func.value.id}.{node.func.attr}"
    return None


def _is_address_of(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Call) and _call_name(expr) == "T.address_of"


def _kwarg_map(node: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}


def check_tilescale_71e71457_conventions(py_fn: ast.FunctionDef, fn_name: str) -> None:
    """Enforce TileScale 71e71457 B1/B2/B4 call conventions on the Python AST."""
    st_calls: list[ast.Call] = []
    wait_calls: list[ast.Call] = []
    put_calls: list[ast.Call] = []
    for node in ast.walk(py_fn):
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname == "T.st":
                st_calls.append(node)
            elif cname == "T.wait_eq":
                wait_calls.append(node)
            elif cname == "T.put_block":
                put_calls.append(node)
            elif cname == "T.atom_add":
                if node.args and _is_address_of(node.args[0]):
                    raise ValueError(f"{fn_name}: T.atom_add must not wrap its target in T.address_of")

    if not st_calls:
        raise ValueError(f"{fn_name}: expected at least one T.st call")
    if not put_calls:
        raise ValueError(f"{fn_name}: expected at least one T.put_block call")

    expected_dst_pe = "tgt_rank" if fn_name == "all_to_all_single_2d_send" else "pid"
    for call in st_calls:
        # B4: T.st applies address_of internally; target must be buffer element directly.
        if not call.args or _is_address_of(call.args[0]):
            raise ValueError(f"{fn_name}: T.st must take the indexed buffer element directly, not T.address_of")
        # B1: Every cross-rank T.st must pass explicit dst_pe=<peer>.
        kw = _kwarg_map(call)
        if "dst_pe" not in kw:
            raise ValueError(f"{fn_name}: cross-rank T.st missing explicit dst_pe={expected_dst_pe}")
        dst_pe = kw["dst_pe"]
        if not (isinstance(dst_pe, ast.Name) and dst_pe.id == expected_dst_pe):
            raise ValueError(f"{fn_name}: T.st dst_pe must be {expected_dst_pe}, got {ast.unparse(dst_pe)!r}")

    for call in wait_calls:
        # B4: T.wait_eq applies address_of internally; target must be buffer element directly.
        if not call.args or _is_address_of(call.args[0]):
            raise ValueError(f"{fn_name}: T.wait_eq must take the indexed buffer element directly, not T.address_of")

    for call in put_calls:
        # B4 + operand order: T.put_block(T.address_of(src), T.address_of(dst), size_in_elements, dst_pe=...)
        if len(call.args) < 3 or not (_is_address_of(call.args[0]) and _is_address_of(call.args[1])):
            raise ValueError(f"{fn_name}: T.put_block must wrap src and dst in T.address_of(...)")
        src_str = ast.unparse(call.args[0])
        dst_str = ast.unparse(call.args[1])
        if fn_name == "all_to_all_single_2d_send":
            if "send_buf[" not in src_str or "recv_buf[" not in dst_str:
                raise ValueError(f"{fn_name}: T.put_block operand order must be (src=send_buf, dst=recv_buf), got ({src_str!r}, {dst_str!r})")
        else:
            if "recv_buf[" not in src_str or "output[" not in dst_str:
                raise ValueError(f"{fn_name}: T.put_block operand order must be (src=recv_buf, dst=output), got ({src_str!r}, {dst_str!r})")
        # B2 + compile-time constant size: T.put_block size is compile-time constant HIDDEN_DIM (elements, never bytes or runtime n_rows).
        size_src = ast.unparse(call.args[2])
        if size_src != "HIDDEN_DIM":
            raise ValueError(
                f"{fn_name}: T.put_block size must be compile-time constant element count 'HIDDEN_DIM', got {size_src!r}"
            )


def check_correspondence(py_text: str, lean_text: str) -> None:
    py_mod = ast.parse(py_text)

    # Confirm no NVSHMEM, barrier_blocks, or byte-size scaling calls appear in the TileScale kernel source.
    for forbidden in ("nvshmem", "libshmem", "barrier_blocks", "elem_bytes", "sizeof"):
        if forbidden in py_text:
            raise ValueError(f"unexpected {forbidden!r} in TileScale kernel source")

    pairs = [
        ("all_to_all_single_2d_send", "sendProgram"),
        ("cp_from_recv_buf", "recvProgram"),
    ]
    for fn_name, lean_def in pairs:
        py_fn = extract_function(py_mod, fn_name)
        check_tilescale_71e71457_conventions(py_fn, fn_name)
        block = extract_tilescale_block(lean_text, lean_def)
        converted = tilescale_suite_to_python(block)
        lean_mod = ast.parse(converted)
        lean_fn = extract_function(lean_mod, fn_name)
        if ast.dump(py_fn) != ast.dump(lean_fn):
            raise ValueError(
                f"AST mismatch between Python {fn_name!r} and Kernels.lean {lean_def!r}:\n"
                f"--- Python ---\n{ast.unparse(py_fn)}\n"
                f"--- Lean quotation ---\n{ast.unparse(lean_fn)}"
            )

    # Verify Lean file binds §5.5 lowering helpers and system-scope release/acquire.
    required_lean_tokens = (
        "Mem.lower .tileScale71e7145 .st",
        "Comm.lowerWait .eq",
        "Rows.TileScale.«put_block»",
        ".atomic .sys .release",
        ".atomic .sys .acquire",
    )
    for tok in required_lean_tokens:
        if tok not in lean_text:
            raise ValueError(f"Kernels.lean missing expected §5.5 lowering anchor: {tok!r}")


def check_reference_fixture() -> None:
    """Verify the pure-Python reference matches the Lean 2-rank asymmetric witness."""
    spec = importlib.util.spec_from_file_location("a2a_tilescale", PY_SOURCE)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    send_bufs = [
        [[11, 13], [17, 19], [23, 29], [0, 0], [0, 0], [0, 0]],
        [[31, 37], [41, 43], [47, 53], [0, 0], [0, 0], [0, 0]],
    ]
    splits = [[1, 2], [3, 0]]
    res = mod.reference_all_to_all_single_2d(send_bufs, splits, max_m=3, hidden_dim=2)

    expected_r0_out = [[11, 13], [31, 37], [41, 43], [47, 53], [0, 0], [0, 0]]
    expected_r1_out = [[17, 19], [23, 29], [0, 0], [0, 0], [0, 0], [0, 0]]
    if res["outputs"][0] != expected_r0_out:
        raise ValueError(f"rank 0 reference output mismatch: {res['outputs'][0]}")
    if res["outputs"][1] != expected_r1_out:
        raise ValueError(f"rank 1 reference output mismatch: {res['outputs'][1]}")
    if res["sync_flags"] != [[1, 1], [1, 1]]:
        raise ValueError(f"sync_flags mismatch: {res['sync_flags']}")
    if res["done_flags"] != [[1, 1], [1, 1]]:
        raise ValueError(f"done_flags mismatch: {res['done_flags']}")


def rejects(label: str, thunk) -> None:
    try:
        thunk()
    except ValueError:
        return
    raise ValueError(f"rejection control unexpectedly passed: {label}")


def mutate_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise ValueError(f"control target {old!r} not found")
    return text.replace(old, new, 1)


def main() -> int:
    py_text = PY_SOURCE.read_text()
    lean_text = LEAN_KERNELS.read_text()

    check_correspondence(py_text, lean_text)
    check_reference_fixture()

    # Seven single-edit rejection controls (AST correspondence + B1/B2/B4 conventions):
    rejects(
        "wrong dst_pe in sendProgram",
        lambda: check_correspondence(py_text, mutate_once(lean_text, "dst_pe=tgt_rank", "dst_pe=bx")),
    )
    rejects(
        "dropped dst_pe on remote T.st (B1)",
        lambda: check_correspondence(
            mutate_once(
                py_text,
                'T.st(sync_flags[rank], 1, scope="sys", sem="release", dst_pe=tgt_rank)',
                'T.st(sync_flags[rank], 1, scope="sys", sem="release")',
            ),
            mutate_once(
                lean_text,
                'T.st(sync_flags[rank], 1, scope="sys", sem="release", dst_pe=tgt_rank)',
                'T.st(sync_flags[rank], 1, scope="sys", sem="release")',
            ),
        ),
    )
    rejects(
        "byte-scaled T.put_block size instead of elements (B2)",
        lambda: check_correspondence(
            mutate_once(py_text, "HIDDEN_DIM,\n                        dst_pe=tgt_rank", "HIDDEN_DIM * 2,\n                        dst_pe=tgt_rank"),
            mutate_once(lean_text, "HIDDEN_DIM,\n              dst_pe=tgt_rank", "HIDDEN_DIM * 2,\n              dst_pe=tgt_rank"),
        ),
    )
    rejects(
        "runtime T.put_block size instead of compile-time constant (list 47 item 3)",
        lambda: check_correspondence(
            mutate_once(py_text, "HIDDEN_DIM,\n                        dst_pe=tgt_rank", "n_rows * HIDDEN_DIM,\n                        dst_pe=tgt_rank"),
            mutate_once(lean_text, "HIDDEN_DIM,\n              dst_pe=tgt_rank", "n_rows * HIDDEN_DIM,\n              dst_pe=tgt_rank"),
        ),
    )
    rejects(
        "outer T.address_of on T.st target (B4)",
        lambda: check_correspondence(
            mutate_once(py_text, "T.st(sync_flags[rank],", "T.st(T.address_of(sync_flags[rank]),"),
            mutate_once(lean_text, "T.st(sync_flags[rank],", "T.st(T.address_of(sync_flags[rank]),"),
        ),
    )
    rejects(
        "weakened scope in sendProgram",
        lambda: check_correspondence(py_text, mutate_once(lean_text, 'scope="sys"', 'scope="gpu"')),
    )
    rejects(
        "wrong wait_eq expected value in recvProgram",
        lambda: check_correspondence(
            py_text,
            mutate_once(lean_text, "T.wait_eq(sync_flags[pid], 1,", "T.wait_eq(sync_flags[pid], 2,"),
        ),
    )
    rejects(
        "wrong slot index in Python source",
        lambda: check_correspondence(
            mutate_once(py_text, "recv_buf[pid * MAX_M + row, 0]", "recv_buf[rank * MAX_M + row, 0]"),
            lean_text,
        ),
    )

    print(
        "TileScale all_to_all_single_2d passed: verbatim AST correspondence for "
        "all_to_all_single_2d_send and cp_from_recv_buf, TileScale 71e71457 B1/B2/B4 + const-size conventions, "
        "§5.5 lowering anchors, 2-rank asymmetric reference fixture, and 8 rejection controls."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
