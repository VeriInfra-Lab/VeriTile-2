#!/usr/bin/env python3
"""Check pinned TileScale 71e71457 test_put_get.py against References/P2PGetBlock.lean."""
import ast
import hashlib
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PY_SOURCE = HERE / "test_put_get.py"
LEAN_REF = HERE / "References" / "P2PGetBlock.lean"
READER = runpy.run_path(str(ROOT / "bench/tilelang/moe/all_to_all_single_2d/check_sources.py"))

# Exact SHA-256 of tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b
# testing/python/distributed/primitives/comm/test_put_get.py
EXPECTED_SHA256 = "b733e63bde186e150f4fb8db2407a07a640ffcae28b71d8b19ddb2c38bef73a6"


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        return f"{node.func.value.id}.{node.func.attr}"
    return None


def _is_address_of(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Call) and _call_name(expr) == "T.address_of"


def _kwarg_map(node: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}


def check_tilescale_get_block_conventions(py_fn: ast.FunctionDef) -> None:
    """Verify TileScale 71e71457 B2/B4 conventions on `_kernel_get_block`."""
    get_calls: list[ast.Call] = []
    fence_calls: list[ast.Call] = []
    for node in ast.walk(py_fn):
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname == "T.get_block":
                get_calls.append(node)
            elif cname == "T.fence_sys":
                fence_calls.append(node)
    if len(get_calls) != 1:
        raise ValueError(f"expected 1 T.get_block call, found {len(get_calls)}")
    if len(fence_calls) != 1:
        raise ValueError(f"expected 1 T.fence_sys call, found {len(fence_calls)}")
    call = get_calls[0]
    kw = _kwarg_map(call)
    for field in ("src", "dst", "size", "src_pe"):
        if field not in kw:
            raise ValueError(f"T.get_block missing keyword argument {field!r}")
    # B4: T.get_block wraps src and dst in T.address_of(...).
    if not (_is_address_of(kw["src"]) and _is_address_of(kw["dst"])):
        raise ValueError("T.get_block src and dst must be wrapped in T.address_of(...)")
    # B2: size is compile-time element count `block_M`, never byte-scaled.
    size_src = ast.unparse(kw["size"])
    if size_src != "block_M":
        raise ValueError(f"T.get_block size must be element count 'block_M', got {size_src!r}")
    pe_src = ast.unparse(kw["src_pe"])
    if pe_src != "rank[0] ^ 1":
        raise ValueError(f"T.get_block src_pe must be 'rank[0] ^ 1', got {pe_src!r}")
    if fence_calls[0].args or fence_calls[0].keywords:
        raise ValueError("T.fence_sys must take no arguments")


def strip_trailing_fence_sys(fn: ast.FunctionDef) -> ast.FunctionDef:
    """Return a copy of `_kernel_get_block` with only the trailing `T.fence_sys()` removed."""
    copy_fn = ast.parse(ast.unparse(fn)).body[0]
    assert isinstance(copy_fn, ast.FunctionDef)
    prim = copy_fn.body[0]
    assert isinstance(prim, ast.FunctionDef)
    with_stmt = prim.body[0]
    assert isinstance(with_stmt, ast.With)
    last = with_stmt.body[-1]
    if not (
        isinstance(last, ast.Expr)
        and isinstance(last.value, ast.Call)
        and _call_name(last.value) == "T.fence_sys"
    ):
        raise ValueError("expected trailing T.fence_sys() in _kernel_get_block")
    with_stmt.body.pop()
    return copy_fn


def check_correspondence(py_bytes: bytes, lean_text: str, *, check_sha: bool = True) -> None:
    if check_sha:
        digest = hashlib.sha256(py_bytes).hexdigest()
        if digest != EXPECTED_SHA256:
            raise ValueError(f"test_put_get.py SHA-256 mismatch: got {digest}, expected {EXPECTED_SHA256}")

    py_text = py_bytes.decode("utf-8")
    py_mod = ast.parse(py_text)
    py_fn = READER["extract_function"](py_mod, "_kernel_get_block")
    check_tilescale_get_block_conventions(py_fn)

    # 1. Exact verbatim AST match against `def program : Program := tilescale { ... }`.
    verbatim_block = READER["extract_tilescale_block"](lean_text, "program")
    verbatim_py = READER["tilescale_suite_to_python"](verbatim_block)
    verbatim_fn = READER["extract_function"](ast.parse(verbatim_py), "_kernel_get_block")
    if ast.dump(py_fn) != ast.dump(verbatim_fn):
        raise ValueError(
            "verbatim AST mismatch between test_put_get.py:_kernel_get_block and References/P2PGetBlock.lean:\n"
            f"--- Python ---\n{ast.unparse(py_fn)}\n"
            f"--- Lean quotation ---\n{ast.unparse(verbatim_fn)}"
        )

    # 2. Control AST match against `def controlProgram : Program := tilescale { ... }`.
    control_block = READER["extract_tilescale_block"](lean_text, "controlProgram")
    control_py = READER["tilescale_suite_to_python"](control_block)
    control_fn = READER["extract_function"](ast.parse(control_py), "_kernel_get_block")
    expected_control = strip_trailing_fence_sys(py_fn)
    if ast.dump(expected_control) != ast.dump(control_fn):
        raise ValueError("controlProgram differs from _kernel_get_block minus trailing T.fence_sys()")

    # 3. Verify §5.5 lowering anchors and verbatim AST reconstruction in References/P2PGetBlock.lean.
    required_anchors = (
        "outside the VeriTile.TileLang.Mode.tileScale call grammar: T.fence_sys",
        "Rows.TileScale.«get_block»",
        "Rows.TileScale.«fence_sys»",
        "Rows.TileScale.«get_rank»",
        "appendToKernelBody controlProgram (.invoke `T.fence_sys [])",
    )
    for anchor in required_anchors:
        if anchor not in lean_text:
            raise ValueError(f"References/P2PGetBlock.lean missing expected anchor: {anchor!r}")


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


def run_self_tests(py_bytes: bytes, lean_text: str) -> int:
    py_text = py_bytes.decode("utf-8")
    controls = [
        (
            "modified Python source bytes fail SHA-256 pin",
            lambda: check_correspondence(py_bytes + b"\n", lean_text, check_sha=True),
        ),
        (
            "wrong src_pe operand in Lean verbatim quotation",
            lambda: check_correspondence(
                py_bytes, mutate_once(lean_text, "src_pe=rank[0] ^ 1", "src_pe=rank[0]"), check_sha=True
            ),
        ),
        (
            "changed grid expression in Lean verbatim quotation",
            lambda: check_correspondence(
                py_bytes, mutate_once(lean_text, "T.ceildiv(M, block_M)", "T.ceildiv(M, 1)"), check_sha=True
            ),
        ),
        (
            "dropped T.fence_sys() in Lean verbatim quotation",
            lambda: check_correspondence(
                py_bytes, mutate_once(lean_text, ";\n        T.fence_sys()", ""), check_sha=True
            ),
        ),
        (
            "byte-scaled T.get_block size instead of element count (B2)",
            lambda: check_correspondence(
                mutate_once(py_text, "size=block_M,", "size=block_M * 4,").encode("utf-8"),
                lean_text.replace("size=block_M,", "size=block_M * 4,"),
                check_sha=False,
            ),
        ),
        (
            "missing T.address_of wrapper on T.get_block src (B4)",
            lambda: check_correspondence(
                mutate_once(py_text, "src=T.address_of(src[bx * block_M]),", "src=src[bx * block_M],").encode("utf-8"),
                lean_text.replace("src=T.address_of(src[bx * block_M]),", "src=src[bx * block_M],"),
                check_sha=False,
            ),
        ),
        (
            "missing §5.5 fence_sys lowering anchor in Lean reference",
            lambda: check_correspondence(
                py_bytes, lean_text.replace("Rows.TileScale.«fence_sys»", "Rows.TileScale.«fence_gpu»"), check_sha=True
            ),
        ),
    ]
    for label, fn in controls:
        rejects(label, fn)
    return len(controls)


def main() -> int:
    py_bytes = PY_SOURCE.read_bytes()
    lean_text = LEAN_REF.read_text()
    check_correspondence(py_bytes, lean_text, check_sha=True)
    if "--self-test" in sys.argv:
        n = run_self_tests(py_bytes, lean_text)
        print(
            f"TileScale P2P source check passed: exact SHA-256 pin ({EXPECTED_SHA256[:12]}), "
            f"verbatim AST match for _kernel_get_block, control AST match, §5.5 lowering anchors, "
            f"and {n} mutation rejection controls."
        )
    else:
        print(
            f"TileScale P2P source check passed: exact SHA-256 pin ({EXPECTED_SHA256[:12]}), "
            "verbatim AST match for _kernel_get_block, control AST match, and §5.5 lowering anchors."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
