#!/usr/bin/env python3
"""Source-correspondence checker for K17 TileScale counterpart (`#2683`).

Verifies:
1. `gemm_kernel.py` matches its pinned SHA-256, SHA-1, and Git blob hashes, and its
   `gemm_kernel` extract (lines 6-115) matches the exact pinned byte slice of
   `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`:
   `examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:48-157`.
2. `gemm_kernel.py.attribution` and `References.lean` carry valid attribution headers.
3. `scripts/census/scan.py` recognizes exact kernels `gemm_kernel.main` and
   `gemm_kernel.main_persistent`.
4. Full Python AST parity between `gemm_kernel.py` and both `tilescale { ... }`
   quotations (`mainProgram` and `mainPersistentProgram`) in `References.lean`.
5. Upstream `71e71457` AST findings on `gemm_kernel.py` (omitted `scope`/`semantics`
   kwargs on `T.wait_eq`, single-owner wait `O3`, conditional `T.sync_threads()` inside
   `if owner_rank != local_rank`, and unguarded `group_size_m` `O4` in `main_persistent`).
6. With `--self-test`, verifies that targeted mutations to `gemm_kernel.py` and
   `References.lean` are all rejected.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from scripts.census.scan import scan_source

PY_SOURCE = HERE / "gemm_kernel.py"
PY_ATTRIB = HERE / "gemm_kernel.py.attribution"
LEAN_REFS = HERE / "References.lean"
UPSTREAM_PATH = "examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py"
PINNED_COMMIT = "71e71457d40ed6e6a2dad297936bfdbff21d104b"

# Exact hashes for upstream `example_allgather_gemm_overlapped.py:48-157` (110 lines).
EXTRACT_SHA256 = "4ce74335c2aafcbf58ecfba511fed080ad1663943ad7fc0a5742df779379dbec"
EXTRACT_SHA1 = "180b01006cb95a080c684f5284fe0901fc950efa"
EXTRACT_GIT_BLOB = "8c3f9af0cfccc9ef8d3611197b28f22e03fea675"

# Exact hashes for `gemm_kernel.py` (3 minimal imports + blank lines + verbatim 48-157).
FILE_SHA256 = "df2a6187f719ee2f408cb47d81fceaa5a140d5f7ea4b9fa7ef69271f29c2dfdd"
FILE_SHA1 = "b4a99afc71efc35a97aa31fe607d4e0b0efa75ca"
FILE_GIT_BLOB = "a42c11ac32aa24f960391b78a734bce4b92b1ff9"

EXPECTED_IMPORTS = [
    "import tilelang\n",
    "import tilelang.language as T\n",
    "from tilelang.carver.arch import driver\n",
    "\n",
    "\n",
]


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _extract_tilescale_block(lean_text: str, def_name: str) -> str:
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


def _tilescale_suite_to_python(text: str, indent: int = 0) -> str:
    lines: list[str] = []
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
            lines.append(_tilescale_suite_to_python(body, indent + 1))
        else:
            stmt_flat = re.sub(r"\s+", " ", stmt)
            lines.append(f"{pad}{stmt_flat}")
    return "\n".join(lines)


def _find_top_func(tree: ast.Module, name: str) -> ast.FunctionDef:
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError(f"expected 1 top-level function {name!r}, found {len(found)}")
    return found[0]


def _find_nested_func(outer: ast.FunctionDef, inner_name: str) -> ast.FunctionDef:
    found = [n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == inner_name]
    if len(found) != 1:
        raise ValueError(f"expected 1 inner function {outer.name}.{inner_name}, found {len(found)}")
    return found[0]


def _calls_by_name(node: ast.AST, target: str) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and ast.unparse(n.func) == target]


def _project_factory(factory: ast.FunctionDef, device: str) -> ast.FunctionDef:
    """Project `gemm_kernel` onto one `@T.prim_func` entry (`main` or `main_persistent`)."""
    fn = copy.deepcopy(factory)
    fn.decorator_list = []
    for arg in fn.args.args:
        arg.annotation = None
    kernels = [n for n in fn.body if isinstance(n, ast.FunctionDef)]
    if len(kernels) != 2:
        raise ValueError(f"expected 2 nested prim_func kernels in gemm_kernel, found {len(kernels)}")
    selected_list = [k for k in kernels if k.name == device]
    if len(selected_list) != 1:
        raise ValueError(f"expected 1 nested prim_func {device!r}")
    selected = selected_list[0]
    tail = fn.body[-1]
    if not isinstance(tail, ast.Return) or ast.unparse(tail.value) != "main if not persistent else main_persistent":
        raise ValueError("unexpected gemm_kernel return selector")
    fn.body = [n for n in fn.body if n not in kernels or n is selected]
    tail.value = ast.Name(device, ast.Load())
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "driver.get_num_sms":
            n.func = ast.Name("get_num_sms", ast.Load())
    return fn


def check_pins(py_bytes: bytes) -> None:
    """Verify exact hashes of `gemm_kernel.py` and its verbatim upstream lines 48-157."""
    if hashlib.sha256(py_bytes).hexdigest() != FILE_SHA256:
        raise ValueError(f"gemm_kernel.py SHA-256 mismatch: got {hashlib.sha256(py_bytes).hexdigest()}")
    if hashlib.sha1(py_bytes).hexdigest() != FILE_SHA1:
        raise ValueError(f"gemm_kernel.py SHA-1 mismatch: got {hashlib.sha1(py_bytes).hexdigest()}")
    if _git_blob_sha1(py_bytes) != FILE_GIT_BLOB:
        raise ValueError(f"gemm_kernel.py Git blob mismatch: got {_git_blob_sha1(py_bytes)}")

    lines = py_bytes.decode("utf-8").splitlines(keepends=True)
    if lines[:5] != EXPECTED_IMPORTS:
        raise ValueError("gemm_kernel.py minimal import prefix differs from pinned imports")
    body_lines = lines[5:]
    if len(body_lines) != 110:
        raise ValueError(f"expected 110 verbatim lines (48-157), got {len(body_lines)}")
    body_bytes = "".join(body_lines).encode("utf-8")
    if hashlib.sha256(body_bytes).hexdigest() != EXTRACT_SHA256:
        raise ValueError("gemm_kernel.py body SHA-256 differs from upstream lines 48-157")
    if hashlib.sha1(body_bytes).hexdigest() != EXTRACT_SHA1:
        raise ValueError("gemm_kernel.py body SHA-1 differs from upstream lines 48-157")
    if _git_blob_sha1(body_bytes) != EXTRACT_GIT_BLOB:
        raise ValueError("gemm_kernel.py body Git blob differs from upstream lines 48-157")


def check_attributions(attrib_text: str, refs_text: str) -> None:
    alines = attrib_text.splitlines()
    if len(alines) < 3:
        raise ValueError("gemm_kernel.py.attribution must have 3 header lines")
    expected_src = f"# Source: tile-ai/tilescale@{PINNED_COMMIT} {UPSTREAM_PATH}:5-6,12,48-157"
    if alines[0] != expected_src:
        raise ValueError(f"unexpected attribution Source line: {alines[0]!r}")
    if alines[1] != "# Licence: MIT":
        raise ValueError(f"unexpected attribution Licence line: {alines[1]!r}")
    if not alines[2].startswith("# Changes: unmodified copy;"):
        raise ValueError(f"unexpected attribution Changes line: {alines[2]!r}")

    rlines = refs_text.splitlines()
    if len(rlines) < 3:
        raise ValueError("References.lean must have 3 header lines")
    if rlines[0] != f"-- Source: tile-ai/tilescale@{PINNED_COMMIT} {UPSTREAM_PATH}:48-157":
        raise ValueError(f"unexpected References.lean Source line: {rlines[0]!r}")
    if rlines[1] != "-- Licence: MIT":
        raise ValueError(f"unexpected References.lean Licence line: {rlines[1]!r}")
    if not rlines[2].startswith("-- Changes: transcribed to Lean;"):
        raise ValueError(f"unexpected References.lean Changes line: {rlines[2]!r}")


def check_ast_and_findings(py_text: str, refs_text: str) -> None:
    tree = ast.parse(py_text, filename=str(PY_SOURCE))

    records = scan_source(py_text, "bench/tilelang/k17_ag_gemm/gemm_kernel.py")
    kernel_names = [r["function"] for r in records if r["kernel"]]
    if kernel_names != ["gemm_kernel.main", "gemm_kernel.main_persistent"]:
        raise ValueError(f"unexpected census kernels: {kernel_names}")

    factory = _find_top_func(tree, "gemm_kernel")

    # Full AST parity for both `mainProgram` and `mainPersistentProgram`.
    for def_name, device in [("mainProgram", "main"), ("mainPersistentProgram", "main_persistent")]:
        block = _extract_tilescale_block(refs_text, def_name)
        lean_py = _tilescale_suite_to_python(block.replace("} else:", "}; else:"))
        actual_mod = ast.parse(lean_py)
        if len(actual_mod.body) != 1 or not isinstance(actual_mod.body[0], ast.FunctionDef):
            raise ValueError(f"{def_name}: expected single FunctionDef in parsed quotation")
        actual = actual_mod.body[0]
        expected = _project_factory(factory, device)
        if ast.dump(actual) != ast.dump(expected):
            raise ValueError(f"{def_name}: AST differs from pinned gemm_kernel.{device}")

    # Upstream 71e71457 AST findings on both `main` and `main_persistent`.
    for device in ("main", "main_persistent"):
        fn = _find_nested_func(factory, device)
        waits = _calls_by_name(fn, "T.wait_eq")
        if len(waits) != 1 or len(waits[0].keywords) != 0:
            raise ValueError(f"gemm_kernel.{device}: expected single T.wait_eq with 0 kwargs")
        if ast.unparse(waits[0].args[0]) != "signal_buffer[owner_rank]" or ast.unparse(waits[0].args[1]) != "1":
            raise ValueError(f"gemm_kernel.{device}: unexpected T.wait_eq arguments")
        if "owner_end" in ast.unparse(fn):
            raise ValueError(f"gemm_kernel.{device}: upstream 71e71457 must not have owner_end")

        # Verify T.sync_threads() is nested inside `if owner_rank != local_rank:`.
        owner_ifs = [
            n for n in ast.walk(fn)
            if isinstance(n, ast.If) and ast.unparse(n.test) == "owner_rank != local_rank"
        ]
        if len(owner_ifs) != 1:
            raise ValueError(f"gemm_kernel.{device}: expected single `if owner_rank != local_rank`")
        if len(_calls_by_name(owner_ifs[0], "T.sync_threads")) != 1:
            raise ValueError(f"gemm_kernel.{device}: expected T.sync_threads() inside owner_rank != local_rank")
        if len(_calls_by_name(fn, "T.sync_threads")) != 1:
            raise ValueError(f"gemm_kernel.{device}: expected exactly 1 T.sync_threads() in body")

    # Finding O4 in `main_persistent`: `group_size_m` precedes the bounds `if`.
    pers = _find_nested_func(factory, "main_persistent")
    serial_loops = [n for n in ast.walk(pers) if isinstance(n, ast.For) and ast.unparse(n.iter) == "T.serial(waves)"]
    if len(serial_loops) != 1:
        raise ValueError("main_persistent: expected single T.serial(waves) loop")
    loop_body = serial_loops[0].body
    first_if_idx = next((i for i, st in enumerate(loop_body) if isinstance(st, ast.If)), None)
    gs_idx = next(
        (
            i for i, st in enumerate(loop_body)
            if isinstance(st, ast.Assign) and any(ast.unparse(t) == "group_size_m" for t in st.targets)
        ),
        None,
    )
    if first_if_idx is None or gs_idx is None or not (gs_idx < first_if_idx):
        raise ValueError("main_persistent: expected group_size_m assignment before bounds guard")


def run_self_test(py_bytes: bytes, refs_text: str) -> None:
    """Verify targeted mutations to source and quotations are rejected."""
    py_text = py_bytes.decode("utf-8")

    def expect_fail(label: str, fn) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"self-test mutation {label!r} unexpectedly passed")

    # 1. Single-byte mutation in gemm_kernel.py must fail hash pin.
    expect_fail("py-byte-flip", lambda: check_pins(py_bytes.replace(b"num_stages=3", b"num_stages=2", 1)))

    # 2. Mutating T.wait_eq value in mainProgram must fail AST parity.
    expect_fail(
        "main-wait-value",
        lambda: check_ast_and_findings(
            py_text, refs_text.replace("T.wait_eq(signal_buffer[owner_rank], 1)", "T.wait_eq(signal_buffer[owner_rank], 2)", 1)
        ),
    )

    # 3. Mutating GEMM tile index in mainProgram must fail AST parity.
    expect_fail(
        "main-gemm-index",
        lambda: check_ast_and_findings(
            py_text, refs_text.replace("pid_n * block_N", "pid_m * block_N", 1)
        ),
    )

    # 4. Mutating T.Kernel grid in mainPersistentProgram must fail AST parity.
    expect_fail(
        "persistent-kernel-grid",
        lambda: check_ast_and_findings(
            py_text, refs_text.replace("with T.Kernel(sm_num, threads=threads)", "with T.Kernel(17, threads=threads)", 1)
        ),
    )

    # 5. Adding explicit scope kwarg to mainProgram must fail AST parity against unmodified 71e71457.
    expect_fail(
        "main-wait-kwarg",
        lambda: check_ast_and_findings(
            py_text,
            refs_text.replace(
                "T.wait_eq(signal_buffer[owner_rank], 1)",
                'T.wait_eq(signal_buffer[owner_rank], 1, scope="sys")',
                1,
            ),
        ),
    )

    # 6. Deleting T.sync_threads() from mainPersistentProgram must fail AST parity.
    idx = refs_text.rfind("T.sync_threads()")
    assert idx != -1
    mutated_sync = refs_text[:idx] + "T.clear(C_local)" + refs_text[idx + len("T.sync_threads()") :]
    expect_fail("persistent-drop-sync", lambda: check_ast_and_findings(py_text, mutated_sync))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="verify mutations are rejected")
    args = parser.parse_args()

    py_bytes = PY_SOURCE.read_bytes()
    attrib_text = PY_ATTRIB.read_text(encoding="utf-8")
    refs_text = LEAN_REFS.read_text(encoding="utf-8")

    check_pins(py_bytes)
    check_attributions(attrib_text, refs_text)
    check_ast_and_findings(py_bytes.decode("utf-8"), refs_text)

    if args.self_test:
        run_self_test(py_bytes, refs_text)
        print("K17 TileScale source check + 6 self-test mutations passed.")
    else:
        print("K17 TileScale source check passed (gemm_kernel.main, gemm_kernel.main_persistent).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
