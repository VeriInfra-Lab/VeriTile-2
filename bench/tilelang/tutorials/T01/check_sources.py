#!/usr/bin/env python3
"""Verify TileScale Tutorial 01 (K1) source digest, AST correspondence, conventions, and reference."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_SOURCE = HERE / "notify_wait.py"
LEAN_REF = HERE / "References" / "K1NotifyWait.lean"
LEAN_UMBRELLA = HERE / "References.lean"

EXPECTED_SHA256 = "05077ccbd79d6d12c911e323d99713ea3e6c646a9cfaf4386c4bd6efbd4cd64d"


def extract_function(module: ast.Module, name: str) -> ast.FunctionDef:
    found = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError(f"expected one top-level function {name!r}, found {len(found)}")
    return found[0]


def extract_tilescale_block(lean_text: str, def_name: str) -> str:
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
    parts: list[str] = []
    buf: list[str] = []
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


def _split_leading_decorator(stmt: str) -> tuple[str | None, str]:
    if not stmt.startswith("@"):
        return None, stmt
    paren = brace = bracket = 0
    in_str = False
    esc = False
    i = 1
    while i < len(stmt):
        ch = stmt[i]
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
            elif ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            elif ch == "[":
                bracket += 1
            elif ch == "]":
                bracket -= 1
            elif ch.isspace() and paren == 0 and brace == 0 and bracket == 0:
                rest = stmt[i:].lstrip()
                if rest.startswith("def "):
                    return re.sub(r"\s+", " ", stmt[:i].strip()), rest
                break
        i += 1
    return None, stmt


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


def _normalize_else(text: str) -> str:
    return re.sub(r"\}\s*else\s*:", "}; else:", text)


def tilescale_suite_to_python(text: str, indent: int = 0) -> str:
    lines: list[str] = []
    pad = "    " * indent
    for stmt in _split_top_level_stmts(_normalize_else(text)):
        dec, rest = _split_leading_decorator(stmt)
        if dec is not None:
            lines.append(f"{pad}{dec}")
            stmt = rest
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


def check_conventions(py_fn: ast.FunctionDef, _py_text: str) -> None:
    fn_code = ast.unparse(py_fn)
    for forbidden in ("nvshmem", "libshmem", "barrier_blocks", "sync_blocks", "sizeof"):
        if forbidden in fn_code:
            raise ValueError(f"forbidden token {forbidden!r} in TileScale kernel")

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

    if len(st_calls) != 2 or len(wait_calls) != 2 or len(put_calls) != 2:
        raise ValueError(
            f"unexpected call counts: st={len(st_calls)}, wait_eq={len(wait_calls)}, put_block={len(put_calls)}"
        )

    for call in st_calls:
        if not call.args or _is_address_of(call.args[0]):
            raise ValueError("T.st must take indexed buffer element directly, not T.address_of")
        kw = _kwarg_map(call)
        if ast.unparse(kw.get("scope", ast.Constant(None))) != "'sys'":
            raise ValueError("K1 T.st must use scope='sys'")
        if ast.unparse(kw.get("sem", ast.Constant(None))) != "'release'":
            raise ValueError("K1 T.st must use sem='release'")
        if "dst_pe" not in kw:
            raise ValueError("K1 T.st must pass dst_pe explicitly")

    for call in wait_calls:
        if not call.args or _is_address_of(call.args[0]):
            raise ValueError("T.wait_eq must take indexed buffer element directly, not T.address_of")
        kw = _kwarg_map(call)
        if ast.unparse(kw.get("scope", ast.Constant(None))) != "'sys'":
            raise ValueError("K1 T.wait_eq must use scope='sys'")
        if ast.unparse(kw.get("semantics", ast.Constant(None))) != "'acquire'":
            raise ValueError("K1 T.wait_eq must use semantics='acquire'")

    for call in put_calls:
        if len(call.args) < 3 or not (_is_address_of(call.args[0]) and _is_address_of(call.args[1])):
            raise ValueError("T.put_block must wrap src and dst in T.address_of(...)")
        if ast.unparse(call.args[2]) != "BLOCK_SIZE":
            raise ValueError(f"K1 T.put_block size must be compile-time BLOCK_SIZE, got {ast.unparse(call.args[2])!r}")
        if "dst_pe" not in _kwarg_map(call):
            raise ValueError("K1 T.put_block must pass dst_pe explicitly")


def check_lean_anchors(lean_text: str, umbrella_text: str) -> None:
    if "import bench.tilelang.tutorials.T01.References.K1NotifyWait" not in umbrella_text:
        raise ValueError("References.lean must import K1NotifyWait")
    for token in (
        "theorem program_accepted : program.accepted = Bool.true",
        "theorem program_noncoherent_ok",
        "theorem program_calls_shape",
        "theorem parsed_sync_calls_lower",
        "#axiomsClean program_accepted",
        "#axiomsClean program_noncoherent_ok",
        "#axiomsClean program_calls_shape",
        "#axiomsClean parsed_sync_calls_lower",
        "Mem.lower .tileScale71e7145 .st",
        "Comm.lowerWait .eq",
    ):
        if token not in lean_text:
            raise ValueError(f"K1NotifyWait.lean missing anchor {token!r}")
    for forbidden in ("open private", "sorry", "def launch", "Launch PC"):
        if forbidden in lean_text:
            raise ValueError(f"K1NotifyWait.lean contains forbidden token {forbidden!r}")


def check_correspondence(py_bytes: bytes, lean_text: str, umbrella_text: str, check_hash: bool = True) -> None:
    if check_hash and hashlib.sha256(py_bytes).hexdigest() != EXPECTED_SHA256:
        raise ValueError(f"{PY_SOURCE.name}: SHA-256 digest mismatch")
    py_text = py_bytes.decode("utf-8")
    py_mod = ast.parse(py_text)
    py_fn = extract_function(py_mod, "producer_consumer_kernel")
    check_conventions(py_fn, py_text)

    block = extract_tilescale_block(lean_text, "program")
    converted = tilescale_suite_to_python(block)
    lean_mod = ast.parse(converted)
    lean_fn = extract_function(lean_mod, "producer_consumer_kernel")
    if ast.dump(py_fn) != ast.dump(lean_fn):
        raise ValueError(
            "AST mismatch between notify_wait.py and K1NotifyWait.lean:\n"
            f"--- Python ---\n{ast.unparse(py_fn)}\n"
            f"--- Lean ---\n{ast.unparse(lean_fn)}"
        )
    check_lean_anchors(lean_text, umbrella_text)


def check_reference() -> None:
    spec = importlib.util.spec_from_file_location("ts_t01_notify_wait", PY_SOURCE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 3-rank ring with queue wrap-around (10 items, queue_size=4, block_size=2).
    inputs = [
        [[100 * r + 10 * i + lane for lane in range(2)] for i in range(10)]
        for r in range(3)
    ]
    res = mod.reference_notify_wait(inputs, queue_size=4)
    for r in range(3):
        pred = (r - 1) % 3
        if res["outputs"][r] != inputs[pred]:
            raise ValueError(f"rank {r} output mismatch")
    # Slots 0, 1 used 3 times (final signal 6); slots 2, 3 used 2 times (final signal 4).
    if res["signals"] != [[6, 6, 4, 4]] * 3:
        raise ValueError(f"unexpected terminal signals: {res['signals']}")


def _mutate_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise ValueError(f"mutation target {old!r} not found")
    return text.replace(old, new, 1)


def self_test(py_bytes: bytes, lean_text: str, umbrella_text: str) -> None:
    py_text = py_bytes.decode("utf-8")
    cases = [
        ("sha256 pin mismatch", (py_text + "\n# changed\n").encode("utf-8"), lean_text, umbrella_text, True),
        ("AST operand mismatch in Lean", py_bytes, _mutate_once(lean_text, "dst_pe=peer_rank", "dst_pe=pid"), umbrella_text, True),
        (
            "weakened wait scope sys->gpu",
            _mutate_once(py_text, 'scope="sys"', 'scope="gpu"').encode("utf-8"),
            _mutate_once(lean_text, 'scope="sys"', 'scope="gpu"'),
            umbrella_text,
            False,
        ),
        (
            "weakened wait semantics acquire->volatile",
            _mutate_once(py_text, 'semantics="acquire"', 'semantics="volatile"').encode("utf-8"),
            _mutate_once(lean_text, 'semantics="acquire"', 'semantics="volatile"'),
            umbrella_text,
            False,
        ),
        (
            "outer T.address_of on T.st",
            _mutate_once(py_text, "signal_buf[queue_offset],\n                            queue_repeat * 2 + 1,", "T.address_of(signal_buf[queue_offset]),\n                            queue_repeat * 2 + 1,").encode("utf-8"),
            _mutate_once(lean_text, "signal_buf[queue_offset],\n                queue_repeat * 2 + 1,", "T.address_of(signal_buf[queue_offset]),\n                queue_repeat * 2 + 1,"),
            umbrella_text,
            False,
        ),
        (
            "missing program_accepted anchor",
            py_bytes,
            _mutate_once(lean_text, "theorem program_accepted : program.accepted = Bool.true", "theorem prog_ok : Bool.true = Bool.true"),
            umbrella_text,
            True,
        ),
    ]
    for label, m_py, m_lean, m_umb, chk_hash in cases:
        try:
            check_correspondence(m_py, m_lean, m_umb, check_hash=chk_hash)
        except ValueError:
            continue
        raise SystemExit(f"self-test [{label}] unexpectedly passed")
    print(f"T01 self-test passed: all {len(cases)} negative mutations rejected.")


def main() -> int:
    py_bytes = PY_SOURCE.read_bytes()
    lean_text = LEAN_REF.read_text(encoding="utf-8")
    umbrella_text = LEAN_UMBRELLA.read_text(encoding="utf-8")
    check_correspondence(py_bytes, lean_text, umbrella_text, check_hash=True)
    check_reference()
    print("TileScale T01 (K1) source check passed: SHA-256, verbatim AST, 71e71457 conventions, Lean anchors, and 3-rank reference.")
    if "--self-test" in sys.argv:
        self_test(py_bytes, lean_text, umbrella_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
