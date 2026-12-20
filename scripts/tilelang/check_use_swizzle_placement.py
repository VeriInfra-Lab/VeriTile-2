#!/usr/bin/env python3
"""Check the #1551 placement premise of `T.use_swizzle` on every source the sign package covers.

The `VeriTile.TileLang.UseSwizzle` model runs one swizzled block index through the whole block
body, so it is faithful only when each `with T.Kernel(...) as (bx, by)` launch has exactly one
`T.use_swizzle` call, as a top-level statement of the launch body, and no earlier statement
(nor the call itself) reads a block-index name bound by the launch.

Sources: the fusedmoe kernel (#192/#2310) as the bench copy, the pinned fixture, and every
`Program` quotation in `bench/tilelang/fusedmoe/Kernels.lean` and (when present in the checkout)
`bench/tilelang/fusedmoe/Proofs/Routed.lean` (read back to Python). Any other tracked Python
TileLang source under `bench/tilelang/` or `scripts/fixtures/tilelang_roots/` that calls
`T.use_swizzle` fails until it is added to SOURCES, and any other tracked `.lean` file under
those directories whose `Program` quotations call `T.use_swizzle` fails until it is added to
LEAN_SOURCES, so new users of the package are checked.

Scope and syntactic limits: the AST scan matches attribute calls `X.use_swizzle(...)` (for any
base `X`), bare `use_swizzle(...)`, and calls to names bound by `from ... import use_swizzle
[as N]` or plain `N = X.use_swizzle` (or `N = use_swizzle`). Aliases are collected per file
rather than per lexical scope, so the scan errs toward rejecting, which is the safe direction.
As a syntactic scan it does not follow chained aliases (`a = T.use_swizzle; b = a; b(10)`),
tuple unpacking (`x, s = 1, T.use_swizzle`), annotated assignments (`s: object = T.use_swizzle`),
walrus calls (`(s := T.use_swizzle)(10)`), `getattr(T, "use_swizzle")(10)`, or
`functools.partial(T.use_swizzle, 10)()`.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import transcribe_tilelang_roots as quotes

SOURCES = (
    "bench/tilelang/fusedmoe/example_fusedmoe_tilelang.py",
    "scripts/fixtures/tilelang_roots/example_fusedmoe_tilelang.py.txt",
)
REQUIRED_LEAN_SOURCES = ("bench/tilelang/fusedmoe/Kernels.lean",)
OPTIONAL_LEAN_SOURCES = ("bench/tilelang/fusedmoe/Proofs/Routed.lean",)
LEAN_SOURCES = REQUIRED_LEAN_SOURCES + OPTIONAL_LEAN_SOURCES
SCAN_DIRS = ("bench/tilelang", "scripts/fixtures/tilelang_roots")


def _is_call(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func) == name


def _swizzle_aliases(tree: ast.AST) -> set[str]:
    """Return local names bound to `use_swizzle` via from-import or direct alias assignment."""
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "use_swizzle":
                    aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            val = node.value
            is_ref = (
                (isinstance(val, ast.Attribute) and val.attr == "use_swizzle")
                or (isinstance(val, ast.Name) and val.id == "use_swizzle")
            )
            if is_ref:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases.add(target.id)
    return aliases


def _is_swizzle_call(node: ast.AST, aliases: set[str]) -> bool:
    """Return True for `X.use_swizzle(...)`, bare `use_swizzle(...)`, or an aliased call."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "use_swizzle":
        return True
    if isinstance(func, ast.Name) and (func.id == "use_swizzle" or func.id in aliases):
        return True
    return False


def _bound_names(item: ast.withitem) -> set[str]:
    target = item.optional_vars
    if target is None:
        return set()
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}


def _reads(node: ast.AST, names: set[str]) -> bool:
    return any(isinstance(n, ast.Name) and n.id in names and isinstance(n.ctx, ast.Load)
               for n in ast.walk(node))


def check_tree(tree: ast.AST, label: str) -> int:
    """Return the number of launches checked; raise ValueError on the first violation."""
    launches = 0
    aliases = _swizzle_aliases(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        kernel = [i for i in node.items if _is_call(i.context_expr, "T.Kernel")]
        if not kernel:
            continue
        launches += 1
        where = f"{label}:{node.lineno}"
        names = set().union(*(_bound_names(i) for i in kernel))
        calls = [n for n in ast.walk(node) if _is_swizzle_call(n, aliases)]
        if len(calls) != 1:
            raise ValueError(f"{where}: launch has {len(calls)} T.use_swizzle calls, expected exactly 1")
        top = [k for k, s in enumerate(node.body)
               if isinstance(s, ast.Expr) and _is_swizzle_call(s.value, aliases)]
        if not top:
            raise ValueError(f"{where}: T.use_swizzle (line {calls[0].lineno}) is not a top-level "
                             "statement of the launch body")
        for stmt in node.body[:top[0] + 1]:
            if _reads(stmt, names):
                raise ValueError(f"{where}: line {stmt.lineno} reads {sorted(names)} before or in "
                                 "T.use_swizzle")
    return launches


def _calls_swizzle(text: str) -> bool:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    aliases = _swizzle_aliases(tree)
    return any(_is_swizzle_call(n, aliases) for n in ast.walk(tree))


def lean_programs(text: str, label: str):
    """Yield (label, python source) for every `def X : Program := tilelang {...}` quotation."""
    for m in re.finditer(r"^def\s+(\w+)\s*:\s*Program\s*:=\s*(tilelang \{.*?^\})", text,
                         re.MULTILINE | re.DOTALL):
        quotation = re.sub(r"^(\s*@[^\n]+)\n\s*(def\b)", r"\1 \2", m.group(2), flags=re.MULTILINE)
        yield f"{label}::{m.group(1)}", quotes.as_python(quotation)


def _lean_calls_swizzle(text: str, label: str) -> bool:
    if "use_swizzle" not in text:
        return False
    return any(_calls_swizzle(src) for _, src in lean_programs(text, label))


def check(
    files: dict[str, str],
    lean: dict[str, str],
    tracked: dict[str, str],
    tracked_lean: dict[str, str],
) -> int:
    unregistered = sorted(p for p, t in tracked.items() if p not in files and _calls_swizzle(t))
    if unregistered:
        raise ValueError(f"unregistered T.use_swizzle sources (add to SOURCES): {unregistered}")
    unregistered_lean = sorted(
        p for p, t in tracked_lean.items() if p not in lean and _lean_calls_swizzle(t, p)
    )
    if unregistered_lean:
        raise ValueError(
            f"unregistered T.use_swizzle Lean sources (add to LEAN_SOURCES): {unregistered_lean}"
        )
    launches = 0
    for path, text in files.items():
        launches += check_tree(ast.parse(text, filename=path), path)
    for path, text in lean.items():
        progs = list(lean_programs(text, path))
        if not progs:
            raise ValueError(f"{path}: no Program quotations found")
        for label, src in progs:
            launches += check_tree(ast.parse(src, filename=label), label)
    if launches == 0:
        raise ValueError("no T.Kernel launches checked")
    return launches


def load() -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    read = lambda p: (ROOT / p).read_text(encoding="utf-8")
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", *SCAN_DIRS],
                            check=True, capture_output=True, text=True).stdout.split()
    tracked = {p: read(p) for p in listed if p.endswith((".py", ".py.txt"))}
    tracked_lean = {p: read(p) for p in listed if p.endswith(".lean")}
    lean = {p: read(p) for p in REQUIRED_LEAN_SOURCES}
    for p in OPTIONAL_LEAN_SOURCES:
        if (ROOT / p).is_file():
            lean[p] = read(p)
    return ({p: read(p) for p in SOURCES}, lean, tracked, tracked_lean)


def main() -> int:
    try:
        n = check(*load())
    except ValueError as e:
        print(f"use_swizzle placement: FAIL: {e}")
        return 1
    print(f"use_swizzle placement: OK ({n} launches, one T.use_swizzle each, before any block-index read)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
