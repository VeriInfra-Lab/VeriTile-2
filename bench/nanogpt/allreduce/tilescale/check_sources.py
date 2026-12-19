#!/usr/bin/env python3
"""Check pinned TileScale example_multimem_allreduce.py against Kernels.lean quotations.

Verifies:
1. Exact git blob SHA (`42acdb1167c584848622fe168c0d4acaceb6b6d2`) of the vendored
   pinned upstream file `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`
   `examples/distributed/allreduce/example_multimem_allreduce.py`.
2. Exact Python AST correspondence between all three `@tilelang.jit` kernel factories
   in `example_multimem_allreduce.py` and their verbatim `tilescale { ... }` quotations
   in `Kernels.lean` (`oneShotProgram`, `twoShotProgram`, `twoShotTmaCopyProgram`),
   plus exact verification of the pinned `@tilelang.jit(pass_configs=..., compile_once=True)`
   decorator on each Python kernel.
3. Complete inventory of all multimem, rank, copy, sync, and TMA call sites across
   all three kernels (`T.multimem_ld_reduce`, `T.multimem_st`, `T.get_rank`, `T.copy`,
   `T.sync_threads`, `T.tma_copy`, `T.tma_store_wait`).
4. Presence of host divisibility assertions and `torch.cuda.synchronize()` /
   `dist.barrier(group)` fences in `main()`, and absence of live `tvm`/`tilelang`
   TIR export on CPU-only hosts (explicitly reported).
5. Required `Scale.Mem` / `AllReduce` / `Contract` anchors in `Kernels.lean`.

Run with `--self-test` to execute live mutation controls in addition to the real check.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PY_SOURCE = HERE / "example_multimem_allreduce.py"
LEAN_KERNELS = HERE / "Kernels.lean"

PINNED_COMMIT = "71e71457d40ed6e6a2dad297936bfdbff21d104b"
PINNED_PATH = "examples/distributed/allreduce/example_multimem_allreduce.py"
PINNED_BLOB_SHA = "42acdb1167c584848622fe168c0d4acaceb6b6d2"

KERNEL_PAIRS = (
    ("multimem_allreduce_one_shot_kernel", "oneShotProgram"),
    ("multimem_allreduce_two_shot_kernel", "twoShotProgram"),
    ("multimem_allreduce_two_shot_tma_copy_kernel", "twoShotTmaCopyProgram"),
)

EXPECTED_CALL_SITES = {
    "multimem_allreduce_one_shot_kernel": [
        "T.Tensor",
        "T.Tensor",
        "T.Kernel",
        "T.ceildiv",
        "T.alloc_fragment",
        "T.multimem_ld_reduce",
        "T.copy",
    ],
    "multimem_allreduce_two_shot_kernel": [
        "T.Tensor",
        "T.Kernel",
        "T.ceildiv",
        "T.get_rank",
        "T.alloc_fragment",
        "T.multimem_ld_reduce",
        "T.multimem_st",
    ],
    "multimem_allreduce_two_shot_tma_copy_kernel": [
        "T.Tensor",
        "T.Kernel",
        "T.ceildiv",
        "T.get_rank",
        "T.alloc_fragment",
        "T.alloc_shared",
        "T.multimem_ld_reduce",
        "T.copy",
        "T.sync_threads",
        "T.tma_copy",
        "T.tma_store_wait",
    ],
}


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_pinned_blob(py_bytes: bytes) -> None:
    actual = git_blob_sha(py_bytes)
    if actual != PINNED_BLOB_SHA:
        raise ValueError(
            f"{PY_SOURCE.name}: git blob SHA mismatch: got {actual}, "
            f"expected {PINNED_BLOB_SHA} ({PINNED_PATH}@{PINNED_COMMIT[:12]})"
        )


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


def _collect_t_calls(fn: ast.FunctionDef) -> list[str]:
    """Collect all `T.<name>(...)` calls in source order inside a function."""
    calls: list[str] = []

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            cname = _call_name(node)
            if cname is not None and cname.startswith("T."):
                calls.append(cname)
            self.generic_visit(node)

    # Walk body and annotations of inner prim_func (skip outer @tilelang.jit decorator).
    for stmt in fn.body:
        Visitor().visit(stmt)
    return calls


def _check_jit_decorator(py_fn: ast.FunctionDef) -> None:
    if len(py_fn.decorator_list) != 1:
        raise ValueError(f"{py_fn.name}: expected 1 @tilelang.jit decorator, got {len(py_fn.decorator_list)}")
    dec = py_fn.decorator_list[0]
    if not isinstance(dec, ast.Call) or _call_name(dec) != "tilelang.jit":
        raise ValueError(f"{py_fn.name}: expected @tilelang.jit(...) decorator")
    kw = {k.arg: k.value for k in dec.keywords if k.arg is not None}
    if set(kw.keys()) != {"pass_configs", "compile_once"}:
        raise ValueError(f"{py_fn.name}: unexpected @tilelang.jit kwargs: {sorted(kw.keys())}")
    if not (isinstance(kw["compile_once"], ast.Constant) and kw["compile_once"].value is True):
        raise ValueError(f"{py_fn.name}: expected compile_once=True")
    pc = kw["pass_configs"]
    if not isinstance(pc, ast.Dict):
        raise ValueError(f"{py_fn.name}: pass_configs must be a dict literal")
    entries = {ast.unparse(k): ast.unparse(v) for k, v in zip(pc.keys, pc.values) if k is not None}
    expected_entries = {
        "tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED": "True",
        "tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER": "True",
    }
    if entries != expected_entries:
        raise ValueError(f"{py_fn.name}: pass_configs mismatch: got {entries}, expected {expected_entries}")


def _check_multimem_and_tma_args(py_fn: ast.FunctionDef) -> None:
    for node in ast.walk(py_fn):
        if not isinstance(node, ast.Call):
            continue
        cname = _call_name(node)
        if cname == "T.multimem_ld_reduce":
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg is not None}
            if kw.get("reduce_op") != "T.MultimemReduceOp.ADD":
                raise ValueError(
                    f"{py_fn.name}: T.multimem_ld_reduce must use reduce_op=T.MultimemReduceOp.ADD, got {kw!r}"
                )
        elif cname == "T.tma_store_wait":
            args_str = [ast.unparse(a) for a in node.args]
            if args_str != ["0", "False"]:
                raise ValueError(f"{py_fn.name}: expected T.tma_store_wait(0, False), got {args_str!r}")


def _check_host_main(py_mod: ast.Module) -> None:
    main_fn = extract_function(py_mod, "main")
    src = ast.unparse(main_fn)
    required_host_tokens = (
        "assert args.N % num_local_ranks == 0",
        "assert args.N % args.block_n == 0",
        "assert args.N // num_local_ranks % args.block_n == 0",
        "torch.cuda.synchronize()",
        "dist.barrier(group)",
    )
    for tok in required_host_tokens:
        if tok not in src:
            raise ValueError(f"main(): missing expected host precondition/barrier token: {tok!r}")


def check_correspondence(py_text: str, lean_text: str) -> None:
    py_mod = ast.parse(py_text)
    _check_host_main(py_mod)

    for fn_name, lean_def in KERNEL_PAIRS:
        py_fn = extract_function(py_mod, fn_name)
        _check_jit_decorator(py_fn)
        _check_multimem_and_tma_args(py_fn)

        calls = _collect_t_calls(py_fn)
        expected = EXPECTED_CALL_SITES[fn_name]
        if calls != expected:
            raise ValueError(
                f"{fn_name}: T.* call-site inventory mismatch:\n"
                f"  got:      {calls}\n"
                f"  expected: {expected}"
            )

        # Strip the outer `@tilelang.jit(...)` decorator (verified above) to compare
        # the full factory signature + static prelude + `@T.prim_func def main(...)`
        # body against the `tilescale { ... }` quotation in Kernels.lean.
        py_fn_stripped = copy.deepcopy(py_fn)
        py_fn_stripped.decorator_list = []

        block = extract_tilescale_block(lean_text, lean_def)
        converted = tilescale_suite_to_python(block)
        lean_mod = ast.parse(converted)
        lean_fn = extract_function(lean_mod, fn_name)

        if ast.dump(py_fn_stripped) != ast.dump(lean_fn):
            raise ValueError(
                f"AST mismatch between Python {fn_name!r} and Kernels.lean {lean_def!r}:\n"
                f"--- Python ---\n{ast.unparse(py_fn_stripped)}\n"
                f"--- Lean quotation ---\n{ast.unparse(lean_fn)}"
            )

    required_lean_tokens = (
        "import VeriTile.Dist.Spec.AllReduce",
        "import bench.nanogpt.allreduce.triton_dist.Contract",
        "import VeriTile.TileLang.Scale.Mem",
        "Rows.TileScale.«multimem_ld_reduce»",
        "Rows.TileScale.«multimem_st»",
        "Mem.lowerMultimem",
        "Mem.lowerMultimemCollective",
        "allReduce_eq_sum_of_covers",
        "ddpMean_eq",
    )
    for tok in required_lean_tokens:
        if tok not in lean_text:
            raise ValueError(f"Kernels.lean missing expected anchor: {tok!r}")


def live_tir_export_status() -> str:
    has_tvm = importlib.util.find_spec("tvm") is not None
    has_tl = importlib.util.find_spec("tilelang") is not None
    if has_tvm and has_tl:
        return "tvm and tilelang present (live TIR export available)"
    missing = [name for name, ok in (("tvm", has_tvm), ("tilelang", has_tl)) if not ok]
    return (
        f"live TVM/TileScale TIR export unavailable on this CPU host "
        f"(missing Python modules: {', '.join(missing)}); static AST + pinned blob check only"
    )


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


def run_self_tests(py_bytes: bytes, py_text: str, lean_text: str) -> int:
    controls = [
        (
            "pinned blob SHA tampered",
            lambda: check_pinned_blob(py_bytes + b"\n"),
        ),
        (
            "wrong reduce_op in oneShotProgram",
            lambda: check_correspondence(
                py_text,
                mutate_once(lean_text, "T.MultimemReduceOp.ADD", "T.MultimemReduceOp.MIN"),
            ),
        ),
        (
            "wrong reduce_op in Python + Lean simultaneously",
            lambda: check_correspondence(
                mutate_once(py_text, "T.MultimemReduceOp.ADD", "T.MultimemReduceOp.MIN"),
                mutate_once(lean_text, "T.MultimemReduceOp.ADD", "T.MultimemReduceOp.MIN"),
            ),
        ),
        (
            "wrong multimem_st slice in twoShotProgram",
            lambda: check_correspondence(
                py_text,
                mutate_once(
                    lean_text,
                    "T.multimem_st(acc, mcast_buf[offset : offset + block_N])",
                    "T.multimem_st(acc, mcast_buf[0 : block_N])",
                ),
            ),
        ),
        (
            "dropped T.sync_threads() in twoShotTmaCopyProgram",
            lambda: check_correspondence(
                py_text,
                mutate_once(lean_text, "T.sync_threads();\n", ""),
            ),
        ),
        (
            "wrong T.tma_store_wait flag in twoShotTmaCopyProgram",
            lambda: check_correspondence(
                py_text,
                mutate_once(lean_text, "T.tma_store_wait(0, False)", "T.tma_store_wait(0, True)"),
            ),
        ),
        (
            "wrong N_per_rank formula in twoShotProgram",
            lambda: check_correspondence(
                py_text,
                mutate_once(lean_text, "N_per_rank = N // num_ranks;", "N_per_rank = N;"),
            ),
        ),
        (
            "wrong offset formula in Python source",
            lambda: check_correspondence(
                mutate_once(
                    py_text,
                    "offset = local_rank * N_per_rank + bx * block_N",
                    "offset = bx * block_N",
                ),
                lean_text,
            ),
        ),
        (
            "missing Scale.Mem anchor in Kernels.lean",
            lambda: check_correspondence(
                py_text,
                mutate_once(lean_text, "import VeriTile.TileLang.Scale.Mem", "-- removed"),
            ),
        ),
    ]
    for label, thunk in controls:
        rejects(label, thunk)
    return len(controls)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run live mutation rejection controls in addition to the source check",
    )
    args = parser.parse_args(argv)

    py_bytes = PY_SOURCE.read_bytes()
    py_text = py_bytes.decode("utf-8")
    lean_text = LEAN_KERNELS.read_text(encoding="utf-8")

    check_pinned_blob(py_bytes)
    check_correspondence(py_text, lean_text)

    extra = ""
    if args.self_test:
        n_controls = run_self_tests(py_bytes, py_text, lean_text)
        extra = f", and {n_controls} mutation rejection controls"

    print(
        f"TileScale DDP allreduce passed: pinned blob {PINNED_BLOB_SHA[:12]} verified, "
        f"verbatim AST + call-site correspondence for all 3 kernels "
        f"(one_shot, two_shot, two_shot_tma_copy), Scale.Mem/AllReduce/Contract anchors"
        f"{extra}. [{live_tir_export_status()}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
