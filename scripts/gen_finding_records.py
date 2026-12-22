#!/usr/bin/env python3
"""Generate and verify the unified finding-record artifacts (#1708, DL-58).

Produces:
- ``documents/dist/finding_records.json`` (canonical machine-readable records)
- ``documents/dist/FindingRecords.md`` (human-readable rendered summary + records)

What this script verifies and derives:
- For every finding with a vendored pinned Python source file, the script
  derives the statement-to-pinned-line map mechanically: for Lean typed
  ``triton { ... }`` bodies it matches the selected statement structurally via
  Python AST against the vendored pinned upstream Python file, and translates
  vendored lines to exact 1-based upstream pin lines from each file's
  ``# Source:`` attribution header or ``.attribution`` sidecar. Companion
  host-side sites outside ``@triton.jit`` kernels and other vendored Python
  findings are likewise mapped from the vendored Python AST and explicitly
  labeled. Findings whose pinned source lines live in external/unvendored files
  are explicitly marked ``manual_source_citation`` / ``manual_source_read``.
- Every cited Lean theorem, launch, and typed-body ``def`` is located live by
  content anchor (exact qualified namespace + declaration kind, or unique
  typed-body ``def_name`` + AST-matched statement text), and signed status is
  read directly from ``documents/dist/FrozenStatements.tsv``. Volatile ``.lean``
  line numbers are recomputed live at check time and omitted from the committed
  JSON and Markdown artifacts so unrelated edits in cited ``.lean`` files do
  not invalidate ``--check``.

What this script does NOT establish:
- The ``selector`` naming which typed-body statement is a conflicting access,
  the ``cell``, and the ``schedule`` are hand-written per finding in this file;
  the script derives only the statement-to-pinned-line map.
- Cited Lean theorem and launch names are verified to exist uniquely under
  their declared namespaces, but their theorem statements are not parsed or
  checked against the selected accesses, cell, or schedule.
- For ``1b`` findings (``N1``, ``N5``, ``F05``, ``F06``, ``F28``, ``F07``, ``F08``,
  ``F11``, ``F31``, ``F32``, ``F33``), the theorem holds on a hand-written model, not a
  front-end typed body: for ``N1``, ``N5``, ``F05``, ``F06``, ``F07``, ``F08``, ``F11``
  (transcribed fixed consumer), there is no mechanical link between the hand-written
  model and the typed body; for ``F28`` (D3 ``.plainZero``) and ``F31``/``F32``/``F33``
  (nanoGPT DDP gradient allreduce Q2(b)-excluded methods), no compiled Lean typed body
  of the pinned entry exists yet, so their pinned source lines come from the vendored
  Python AST with no mechanical link to the hand-written model.
- Localisation from a refuting run or failed proof to a source line is not
  automatic.

Usage:
    python3 scripts/gen_finding_records.py --generate
    python3 scripts/gen_finding_records.py --check
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import textwrap
from typing import Any

if __package__:
    from . import check_ledger_summary as ledger
else:
    import check_ledger_summary as ledger

ROOT = Path(__file__).resolve().parents[1]
JSON_OUT = ROOT / "documents/dist/finding_records.json"
MD_OUT = ROOT / "documents/dist/FindingRecords.md"
FROZEN_STATEMENTS = ROOT / "documents/dist/FrozenStatements.tsv"
TARGET_LEDGER = ROOT / "documents/TargetLedger.md"

TRITON_DIST_REPO = "ByteDance-Seed/Triton-distributed"
TRITON_DIST_SHA = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"

SOURCE_LINE_RE = re.compile(
    r"^# Source:\s+([\w.-]+/[\w.-]+)@([0-9a-f]{40})\s+([^\s:;]+):([0-9,-]+)\s*$"
)

SIGNED_CLASSES = (
    "model counterexample",
    "undocumented reliance",
    "observed failure",
    "source-read defect",
)

PROPOSED_CLASSES: tuple[str, ...] = ()

VALID_CLASSES = SIGNED_CLASSES + PROPOSED_CLASSES

SOURCE_READ_DEFECT_QUALIFIER = "signed by the owner, owner list 38 item 4, 2026-12-15 (#1709 step 4)"
PENDING_OWNER_QUALIFIER = "pending owner text approval"

EXPECTED_COUNTS = {
    "model counterexample": 12,
    "undocumented reliance": 15,
    "observed failure": 5,
    "source-read defect": 4,
    "signed_classes_total": 36,
    "pending_owner": 0,
    "total": 36,
    "with_negative_theorem": 15,
    "without_negative_theorem": 21,
    "paper_bug_table": 17,
}


# ---------------------------------------------------------------------------
# Attribution & upstream line-number mapping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceAttribution:
    repo: str
    commit: str
    upstream_path: str
    vendored_path: str
    ranges: tuple[tuple[int, int], ...]
    line_map: dict[int, int]  # vendored 1-based line -> upstream 1-based line


def _parse_ranges(spec: str) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    for part in spec.split(","):
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
        else:
            lo = hi = int(part)
        if lo > hi or lo < 1:
            raise ValueError(f"invalid upstream range {part!r}")
        ranges.append((lo, hi))
    return tuple(ranges)


def parse_source_attribution(root: Path, vendored_rel: str) -> SourceAttribution:
    """Parse ``# Source:`` header or sidecar and build vendored->upstream line map."""
    py_path = root / vendored_rel
    if not py_path.is_file():
        raise FileNotFoundError(f"vendored source missing: {vendored_rel}")
    lines = py_path.read_text(encoding="utf-8").splitlines()
    sidecar = py_path.with_name(py_path.name + ".attribution")

    inline_header = bool(lines and lines[0].startswith("# Source:"))
    if inline_header:
        header_line = lines[0]
        body_start = 4  # 1-based: lines 1..3 are Source/Licence/Changes
    elif sidecar.is_file():
        header_line = sidecar.read_text(encoding="utf-8").splitlines()[0]
        body_start = 1
    else:
        raise ValueError(f"{vendored_rel}: missing inline # Source header and .attribution sidecar")

    m = SOURCE_LINE_RE.match(header_line)
    if not m:
        raise ValueError(f"{vendored_rel}: malformed # Source line: {header_line!r}")
    repo, commit, upstream_path, range_spec = m.groups()
    ranges = _parse_ranges(range_spec)

    line_map: dict[int, int] = {}
    if len(ranges) == 1:
        lo, hi = ranges[0]
        expected_body_len = hi - lo + 1
        actual_body_len = len(lines) - (body_start - 1)
        if actual_body_len != expected_body_len:
            raise ValueError(
                f"{vendored_rel}: body has {actual_body_len} lines, "
                f"but attribution range {lo}-{hi} declares {expected_body_len}"
            )
        for offset in range(expected_body_len):
            line_map[body_start + offset] = lo + offset
    else:
        # Multi-range excerpt (e.g. common_ops_fallback.py):
        # Consecutive excerpt blocks are separated by blank lines (outside ranges).
        cursor = body_start
        for idx, (lo, hi) in enumerate(ranges):
            if idx > 0:
                while cursor <= len(lines) and lines[cursor - 1].strip() == "":
                    cursor += 1
            seg_len = hi - lo + 1
            if cursor + seg_len - 1 > len(lines):
                raise ValueError(
                    f"{vendored_rel}: excerpt range {lo}-{hi} overruns file length {len(lines)}"
                )
            for offset in range(seg_len):
                line_map[cursor + offset] = lo + offset
            cursor += seg_len
        if cursor <= len(lines) and any(lines[i - 1].strip() for i in range(cursor, len(lines) + 1)):
            raise ValueError(f"{vendored_rel}: trailing non-blank lines after declared excerpt ranges")

    return SourceAttribution(
        repo=repo,
        commit=commit,
        upstream_path=upstream_path,
        vendored_path=vendored_rel,
        ranges=ranges,
        line_map=line_map,
    )


# ---------------------------------------------------------------------------
# Lean typed-body extractor & AST normalizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractedTypedBody:
    lean_path: str
    def_name: str
    lean_def_line: int
    lean_body_start_line: int
    lean_body_end_line: int
    raw_text: str
    tree: ast.Module
    line_offset_map: dict[int, int]  # parsed AST 1-based line -> Lean file 1-based line


def _find_lean_def_line(lines: list[str], def_name: str, lean_rel: str = "<lean>") -> int:
    _, code_lines = _scan_lean_lines(lines)
    pat = re.compile(
        rf"^(?:(?:private|protected|noncomputable|unsafe)\s+)*def\s+{re.escape(def_name)}\b"
    )
    matches = [idx for idx, code_line in enumerate(code_lines, 1) if pat.match(code_line)]
    if not matches:
        raise ValueError(f"Lean def {def_name!r} not found in {lean_rel}")
    if len(matches) > 1:
        raise ValueError(
            f"Lean def {def_name!r} is ambiguous in {lean_rel}: found {len(matches)} matches at lines {matches}"
        )
    return matches[0]


def _extract_triton_brace_block(text: str, start_pos: int) -> tuple[int, int, str]:
    """Find ``triton { ... }`` starting at/after ``start_pos`` and return (open_idx, close_idx, inner)."""
    m = re.search(r"\btriton\s*\{", text[start_pos:])
    if not m:
        raise ValueError("no `triton { ... }` block found after def")
    open_idx = start_pos + m.end() - 1
    depth = 1
    i = open_idx + 1
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        # Python comment inside triton { ... }
        if ch == "#":
            nl = text.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        # Triple-quoted strings
        if text[i : i + 3] in ('"""', "'''"):
            quote = text[i : i + 3]
            end_q = text.find(quote, i + 3)
            if end_q == -1:
                raise ValueError("unterminated triple-quoted string in triton block")
            i = end_q + 3
            continue
        # Single/double quoted strings
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n and text[i] != q:
                if text[i] == "\\":
                    i += 2
                else:
                    i += 1
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return open_idx, i, text[open_idx + 1 : i]
        i += 1
    raise ValueError("unterminated `triton { ... }` block")


def _replace_lean_antiquotes(line: str) -> str:
    """Replace Lean antiquotations `$(...)` with valid Python sentinel identifiers."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i : i + 2] == "$(":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if line[j] == "(":
                    depth += 1
                elif line[j] == ")":
                    depth -= 1
                j += 1
            out.append("__lean_antiquote__")
            i = j
        else:
            out.append(line[i])
            i += 1
    return "".join(out)


def _normalize_brace_triton_to_python(raw_text: str, start_lean_line: int) -> tuple[str, dict[int, int]]:
    """Convert brace-delimited Lean `triton { ... }` DSL (e.g. k15Body) to Python syntax."""
    py_lines: list[str] = []
    line_map: dict[int, int] = {}
    indent = 0
    for idx, raw_line in enumerate(raw_text.splitlines()):
        lean_lineno = start_lean_line + idx
        s = _replace_lean_antiquotes(raw_line).strip()
        if not s:
            continue
        if s == "}":
            indent = max(0, indent - 1)
            continue
        # Single-line `while ... { pass }`
        inline_m = re.match(r"^(while|if|for|with)\b(.*)\{\s*([^}]+?)\s*\}$", s)
        if inline_m:
            kw, rest, body_stmt = inline_m.groups()
            py_lines.append("    " * indent + f"{kw}{rest.rstrip()}:")
            line_map[len(py_lines)] = lean_lineno
            py_lines.append("    " * (indent + 1) + body_stmt.strip())
            line_map[len(py_lines)] = lean_lineno
            continue
        if s.endswith("{"):
            header = s[:-1].rstrip()
            py_lines.append("    " * indent + header + ":")
            line_map[len(py_lines)] = lean_lineno
            indent += 1
            continue
        py_lines.append("    " * indent + s)
        line_map[len(py_lines)] = lean_lineno
    return "\n".join(py_lines) + "\n", line_map


def extract_typed_body(root: Path, lean_rel: str, def_name: str) -> ExtractedTypedBody:
    """Extract and AST-parse a Lean ``def <def_name> ... triton { ... }`` typed body."""
    lean_path = root / lean_rel
    if not lean_path.is_file():
        raise FileNotFoundError(f"Lean file missing: {lean_rel}")
    text = lean_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    def_line = _find_lean_def_line(lines, def_name, lean_rel=lean_rel)
    # Character offset of def_line
    start_pos = sum(len(l) + 1 for l in lines[: def_line - 1])
    open_idx, close_idx, inner = _extract_triton_brace_block(text, start_pos)
    body_start_line = text.count("\n", 0, open_idx) + 1
    body_end_line = text.count("\n", 0, close_idx) + 1

    # Strip leading newline immediately after `triton {`
    if inner.startswith("\n"):
        inner_body = inner[1:]
        first_inner_line = body_start_line + 1
    else:
        inner_body = inner
        first_inner_line = body_start_line

    dedented = textwrap.dedent(inner_body)
    try:
        tree = ast.parse(dedented)
        line_offset_map = {
            i + 1: first_inner_line + i for i in range(len(dedented.splitlines()))
        }
    except SyntaxError:
        py_src, line_offset_map = _normalize_brace_triton_to_python(inner_body, first_inner_line)
        tree = ast.parse(py_src)

    return ExtractedTypedBody(
        lean_path=lean_rel,
        def_name=def_name,
        lean_def_line=def_line,
        lean_body_start_line=body_start_line,
        lean_body_end_line=body_end_line,
        raw_text=inner_body,
        tree=tree,
        line_offset_map=line_offset_map,
    )


def _call_name(call: ast.Call) -> str:
    func = call.func
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
        return ".".join(reversed(parts))
    return ast.unparse(call.func)


def _normalize_ast(node: ast.AST) -> ast.AST:
    """Return a structurally canonical copy of an AST node (sorted keyword args)."""
    import copy

    copied = copy.deepcopy(node)
    for sub in ast.walk(copied):
        if isinstance(sub, ast.Call):
            sub.keywords.sort(key=lambda kw: kw.arg or "")
    return copied


def ast_fingerprint(node: ast.AST) -> str:
    return ast.dump(_normalize_ast(node), include_attributes=False)


def _walk_in_order(node: ast.AST) -> list[ast.AST]:
    """Depth-first pre-order traversal preserving source statement order."""
    out: list[ast.AST] = []

    def visit(n: ast.AST) -> None:
        out.append(n)
        for child in ast.iter_child_nodes(n):
            visit(child)

    visit(node)
    return out


def _matches_selector(node: ast.AST, selector: dict[str, Any]) -> bool:
    kind = selector["kind"]
    if kind == "call_stmt":
        # Matches either `ast.Expr(Call)` or `ast.Assign(..., value=Call)`
        call: ast.Call | None = None
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
        else:
            return False
        if _call_name(call) != selector["callee"]:
            return False
        unparsed = ast.unparse(node)
        for sub in selector.get("must_contain", ()):
            if sub not in unparsed:
                return False
        for sub in selector.get("must_not_contain", ()):
            if sub in unparsed:
                return False
        if "target_var" in selector:
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == selector["target_var"]
            ):
                return False
        return True
    if kind == "assign":
        if not isinstance(node, ast.Assign):
            return False
        if len(node.targets) != 1 or ast.unparse(node.targets[0]) != selector["target"]:
            return False
        unparsed = ast.unparse(node)
        for sub in selector.get("must_contain", ()):
            if sub not in unparsed:
                return False
        return True
    if kind == "while_call":
        if not isinstance(node, ast.While):
            return False
        unparsed = ast.unparse(node.test)
        for sub in selector.get("must_contain", ()):
            if sub not in unparsed:
                return False
        return True
    if kind == "if_stmt":
        if not isinstance(node, ast.If):
            return False
        unparsed = ast.unparse(node.test)
        for sub in selector.get("must_contain", ()):
            if sub not in unparsed:
                return False
        return True
    if kind == "call_expr":
        if not isinstance(node, ast.Call):
            return False
        if _call_name(node) != selector["callee"]:
            return False
        unparsed = ast.unparse(node)
        for sub in selector.get("must_contain", ()):
            if sub not in unparsed:
                return False
        return True
    if kind == "assert_stmt":
        if not isinstance(node, ast.Assert):
            return False
        unparsed = ast.unparse(node)
        for sub in selector.get("must_contain", ()):
            if sub not in unparsed:
                return False
        return True
    raise ValueError(f"unknown selector kind: {kind!r}")


def _find_python_scope(tree: ast.Module, scope_name: str | None) -> ast.AST:
    if scope_name is None:
        return tree
    parts = scope_name.split(".")
    cur: ast.AST = tree
    for part in parts:
        found = None
        for child in ast.iter_child_nodes(cur):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == part:
                found = child
                break
        if found is None:
            raise ValueError(f"Python scope {scope_name!r} not found (missing {part!r})")
        cur = found
    return cur


def _select_node(scope: ast.AST, selector: dict[str, Any], label: str) -> ast.AST:
    matches = [n for n in _walk_in_order(scope) if _matches_selector(n, selector)]
    occ = selector.get("occurrence")
    if occ is None:
        if len(matches) != 1:
            raise ValueError(f"{label}: expected 1 match for {selector}, found {len(matches)}")
        return matches[0]
    if occ < 0 or occ >= len(matches):
        raise ValueError(f"{label}: occurrence {occ} out of range (found {len(matches)} matches)")
    return matches[occ]


def _source_snippet(py_lines: list[str], v_start: int, v_end: int) -> str:
    chunk = [py_lines[i - 1].strip() for i in range(v_start, v_end + 1)]
    return " ".join(part for part in chunk if part)


def map_typed_body_access_to_python(
    root: Path,
    lean_rel: str,
    def_name: str,
    typed_selector: dict[str, Any],
    vendored_py_rel: str,
    py_scope: str,
    py_match_occurrence: int | None = None,
) -> dict[str, Any]:
    """Derive exact upstream source line range by matching Lean typed body AST -> pinned Python AST."""
    tb = extract_typed_body(root, lean_rel, def_name)
    typed_node = _select_node(tb.tree, typed_selector, f"{lean_rel}:{def_name}")
    typed_fp = ast_fingerprint(typed_node)
    typed_stmt = ast.unparse(typed_node)

    attr = parse_source_attribution(root, vendored_py_rel)
    py_text = (root / vendored_py_rel).read_text(encoding="utf-8")
    py_lines = py_text.splitlines()
    py_tree = ast.parse(py_text)
    scope = _find_python_scope(py_tree, py_scope)

    py_matches = [n for n in _walk_in_order(scope) if ast_fingerprint(n) == typed_fp]
    if py_match_occurrence is None:
        if len(py_matches) != 1:
            raise ValueError(
                f"typed body {lean_rel}::{def_name} statement `{typed_stmt}` "
                f"expected 1 exact AST match in {vendored_py_rel}::{py_scope}, found {len(py_matches)}"
            )
        py_node = py_matches[0]
    else:
        if py_match_occurrence >= len(py_matches):
            raise ValueError(
                f"typed body {lean_rel}::{def_name} statement `{typed_stmt}` "
                f"occurrence {py_match_occurrence} out of range (found {len(py_matches)} matches)"
            )
        py_node = py_matches[py_match_occurrence]

    v_start = py_node.lineno
    v_end = getattr(py_node, "end_lineno", v_start) or v_start
    if v_start not in attr.line_map or v_end not in attr.line_map:
        raise ValueError(f"{vendored_py_rel}: lines {v_start}-{v_end} outside attribution map")
    u_start = attr.line_map[v_start]
    u_end = attr.line_map[v_end]

    return {
        "source_file": attr.upstream_path,
        "vendored_file": vendored_py_rel,
        "lines": [u_start, u_end],
        "line_display": f"{u_start}" if u_start == u_end else f"{u_start}-{u_end}",
        "snippet": _source_snippet(py_lines, v_start, v_end),
        "typed_body": {
            "def_name": def_name,
            "lean_file": lean_rel,
            "statement": typed_stmt,
        },
        "derivation": "typed_body_script",
    }


def extract_python_ast_site(
    root: Path,
    vendored_py_rel: str,
    py_scope: str | None,
    selector: dict[str, Any],
    derivation: str = "python_host_ast",
) -> dict[str, Any]:
    """Derive exact upstream source line range directly from a vendored pinned Python AST."""
    attr = parse_source_attribution(root, vendored_py_rel)
    py_text = (root / vendored_py_rel).read_text(encoding="utf-8")
    py_lines = py_text.splitlines()
    py_tree = ast.parse(py_text)
    scope = _find_python_scope(py_tree, py_scope)
    py_node = _select_node(scope, selector, f"{vendored_py_rel}:{py_scope}")

    v_start = py_node.lineno
    v_end = getattr(py_node, "end_lineno", v_start) or v_start
    if v_start not in attr.line_map or v_end not in attr.line_map:
        raise ValueError(f"{vendored_py_rel}: lines {v_start}-{v_end} outside attribution map")
    u_start = attr.line_map[v_start]
    u_end = attr.line_map[v_end]

    return {
        "source_file": attr.upstream_path,
        "vendored_file": vendored_py_rel,
        "lines": [u_start, u_end],
        "line_display": f"{u_start}" if u_start == u_end else f"{u_start}-{u_end}",
        "snippet": _source_snippet(py_lines, v_start, v_end),
        "typed_body": None,
        "derivation": derivation,
    }


# ---------------------------------------------------------------------------
# Lean theorem & launch verification + FrozenStatements signed-row lookup
# ---------------------------------------------------------------------------


def load_frozen_statements(root: Path) -> set[str]:
    path = root / "documents/dist/FrozenStatements.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        col0 = line.split("\t", 1)[0].strip()
        if col0 and col0 != "name":
            names.add(col0)
    return names


def _scan_lean_lines(lines: list[str]) -> tuple[list[tuple[str, ...]], list[str]]:
    """Strip comments and track active Lean `namespace` stack at each 1-based line."""
    ns_stack: list[tuple[str, ...]] = []
    block_stack: list[tuple[str, tuple[str, ...]]] = []
    at_line: list[tuple[str, ...]] = []
    code_lines: list[str] = []
    ns_re = re.compile(r"^\s*namespace\s+([A-Za-z0-9_.]+)\b")
    sec_re = re.compile(r"^\s*section(?:\s+([A-Za-z0-9_.]+))?\s*$")
    mut_re = re.compile(r"^\s*mutual\s*$")
    end_re = re.compile(r"^\s*end(?:\s+([A-Za-z0-9_.]+))?\s*$")

    comment_depth = 0
    for line in lines:
        # Strip line comments and update block comment nesting (Lean supports nested /- ... -/)
        i = 0
        n = len(line)
        clean_chars: list[str] = []
        while i < n:
            if comment_depth == 0 and line[i : i + 2] == "--":
                break
            if line[i : i + 2] == "/-":
                comment_depth += 1
                i += 2
                continue
            if comment_depth > 0 and line[i : i + 2] == "-/":
                comment_depth -= 1
                i += 2
                continue
            if comment_depth == 0:
                clean_chars.append(line[i])
            i += 1
        code_line = "".join(clean_chars)
        code_lines.append(code_line)

        m_ns = ns_re.match(code_line)
        if m_ns:
            parts = tuple(m_ns.group(1).split("."))
            ns_stack.append(parts)
            block_stack.append(("namespace", parts))
        elif sec_re.match(code_line):
            m_sec = sec_re.match(code_line)
            parts = tuple(m_sec.group(1).split(".")) if m_sec and m_sec.group(1) else ()
            block_stack.append(("section", parts))
        elif mut_re.match(code_line):
            block_stack.append(("mutual", ()))
        else:
            m_end = end_re.match(code_line)
            if m_end and block_stack:
                end_name = tuple(m_end.group(1).split(".")) if m_end.group(1) else ()
                if not end_name:
                    kind, _ = block_stack.pop()
                    if kind == "namespace" and ns_stack:
                        ns_stack.pop()
                else:
                    for idx_b in range(len(block_stack) - 1, -1, -1):
                        kind, parts = block_stack[idx_b]
                        if parts == end_name:
                            block_stack.pop(idx_b)
                            if kind == "namespace":
                                for idx_n in range(len(ns_stack) - 1, -1, -1):
                                    if ns_stack[idx_n] == parts:
                                        ns_stack.pop(idx_n)
                                        break
                            break
        flat = tuple(p for grp in ns_stack for p in grp)
        at_line.append(flat)
    return at_line, code_lines


def _active_lean_namespaces(lines: list[str]) -> list[tuple[str, ...]]:
    ns_at_line, _ = _scan_lean_lines(lines)
    return ns_at_line


def locate_lean_decl(
    root: Path,
    lean_rel: str,
    decl_name: str,
    qualified_name: str,
    kinds: tuple[str, ...],
) -> tuple[int, str]:
    """Locate a Lean declaration uniquely by exact namespace + kind, returning ``(line, kind)``."""
    lean_path = root / lean_rel
    if not lean_path.is_file():
        raise FileNotFoundError(f"cited Lean file missing: {lean_rel}")
    lines = lean_path.read_text(encoding="utf-8").splitlines()
    ns_at_line, code_lines = _scan_lean_lines(lines)
    kind_alt = "|".join(re.escape(k) for k in kinds)
    pat = re.compile(
        rf"^(?:(?:private|protected|noncomputable|unsafe)\s+)*({kind_alt})\s+{re.escape(decl_name)}\b"
    )
    exact_matches: list[tuple[int, str]] = []
    any_matches: list[tuple[int, str]] = []
    for idx, code_line in enumerate(code_lines, 1):
        m = pat.match(code_line)
        if m:
            matched_kind = m.group(1)
            active_ns = ".".join(ns_at_line[idx - 1])
            full = f"{active_ns}.{decl_name}" if active_ns else decl_name
            any_matches.append((idx, full))
            if full == qualified_name:
                exact_matches.append((idx, matched_kind))
    if not exact_matches:
        if any_matches:
            found_desc = ", ".join(f"{full} (L{ln})" for ln, full in any_matches)
            raise ValueError(
                f"Lean declaration `{qualified_name}` not found in {lean_rel}; "
                f"found `{decl_name}` under: {found_desc}"
            )
        raise ValueError(f"Lean declaration `{decl_name}` ({kinds}) not found in {lean_rel}")
    if len(exact_matches) > 1:
        hit_lines = [ln for ln, _ in exact_matches]
        raise ValueError(
            f"Lean declaration `{qualified_name}` is ambiguous in {lean_rel}: "
            f"found {len(exact_matches)} matches at lines {hit_lines}"
        )
    return exact_matches[0]


def verify_lean_decl(
    root: Path,
    lean_rel: str,
    decl_name: str,
    qualified_name: str,
    kinds: tuple[str, ...],
    frozen_names: set[str] | None = None,
) -> dict[str, Any]:
    """Verify that a named Lean theorem/def exists uniquely in ``lean_rel`` under exact namespace."""
    _, decl_kind = locate_lean_decl(root, lean_rel, decl_name, qualified_name, kinds)
    entry: dict[str, Any] = {
        "name": decl_name,
        "qualified_name": qualified_name,
        "kind": decl_kind,
        "file": lean_rel,
    }
    if frozen_names is not None:
        entry["signed"] = qualified_name in frozen_names
    return entry


# ---------------------------------------------------------------------------
# Finding specifications (all 32 counted findings from #1709 / TargetLedger.md)
# ---------------------------------------------------------------------------


def build_finding_specs() -> list[dict[str, Any]]:
    """Declarative specification of all 32 counted findings (zero hardcoded lines for vendored code)."""
    fence_note = (
        "NVSHMEM 3.6.5 gives conflicting guarantees for NBI put/fence ordering (E-NV1 versus E-NV3/L-NV10). "
        "Owner list 43 item 17(b) counts this as shared evidence for F14 and F24 (#1799)."
    )
    return [
        # --- 1. MODEL COUNTEREXAMPLES (12 findings: 4 class 1a, 8 class 1b) ---
        {
            "id": "F01",
            "kernel": "K1 producer_consumer_kernel",
            "class": "model counterexample",
            "class_subtype": "1a",
            "reading": "E-CU2",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/01-distributed-notify-wait.py",
                "vendored_path": "bench/dist/tutorials/T01/01-distributed-notify-wait.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Race B writer (PE0 CTA0 sys-release SET on PE1 signal[0])",
                    "operation": "dl.notify (NVSHMEM_SIGNAL_SET, sys release)",
                    "lean_file": "bench/dist/tutorials/T01/Kernels.lean",
                    "def_name": "producer_consumer_kernel",
                    "selector": {"kind": "call_stmt", "callee": "dl.notify", "must_contain": ["peer_rank"]},
                    "py_file": "bench/dist/tutorials/T01/01-distributed-notify-wait.py",
                    "py_scope": "producer_consumer_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Race B reader (PE1 CTA16 gpu-acquire wait on PE1 signal[0])",
                    "operation": 'dl.wait (scope="gpu", semantic="acquire")',
                    "lean_file": "bench/dist/tutorials/T01/Kernels.lean",
                    "def_name": "producer_consumer_kernel",
                    "selector": {
                        "kind": "call_stmt",
                        "callee": "dl.wait",
                        "must_contain": ["'gpu'", "queue_repeat * 2 + 1"],
                    },
                    "py_file": "bench/dist/tutorials/T01/01-distributed-notify-wait.py",
                    "py_scope": "producer_consumer_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Race A writer (PE0 CTA0 plain remote store to PE1 queue[0])",
                    "operation": "tl.store (plain)",
                    "lean_file": "bench/dist/tutorials/T01/Kernels.lean",
                    "def_name": "producer_consumer_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["queue_ptr"]},
                    "py_file": "bench/dist/tutorials/T01/01-distributed-notify-wait.py",
                    "py_scope": "producer_consumer_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Race A reader (PE1 CTA16 plain load from PE1 queue[0])",
                    "operation": "tl.load (plain)",
                    "lean_file": "bench/dist/tutorials/T01/Kernels.lean",
                    "def_name": "producer_consumer_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.load", "must_contain": ["queue_ptr"]},
                    "py_file": "bench/dist/tutorials/T01/01-distributed-notify-wait.py",
                    "py_scope": "producer_consumer_kernel",
                },
            ],
            "cell": 'Race B: ⟨.global 1, "signal", 0⟩ (PE1 signal[0]); Race A: ⟨.global 1, "queue", 0⟩ (PE1 queue[0])',
            "cell_note": None,
            "schedule": (
                "Race B (`runB`, 12 choices): 10 choices of PE0 CTA0 through `sys`-release SET 1 on PE1 `signal[0]` "
                "(history index 9), then 2 choices of PE1 CTA16 firing `gpu`-acquire EQ1 wait (history index 11). "
                "Race A (`runA`, 13 choices): `runB` plus 1 choice of PE1 CTA16 running its copy segment loading PE1 `queue[0]` "
                "(conflicting with PE0 CTA0's plain store at history index 2 vs index 12)."
            ),
            "schedule_note": None,
            "theorems": [
                ("original_signal_race", "VeriTile.Bench.T01.Original.original_signal_race", "bench/dist/tutorials/T01/Proofs/OriginalRace.lean"),
                ("original_queue_race", "VeriTile.Bench.T01.Original.original_queue_race", "bench/dist/tutorials/T01/Proofs/OriginalRace.lean"),
                ("originalHostLaunch_not_drf", "VeriTile.Bench.T01.Original.originalHostLaunch_not_drf", "bench/dist/tutorials/T01/Proofs/OriginalRace.lean"),
                ("originalHostLaunch_not_safe", "VeriTile.Bench.T01.Original.originalHostLaunch_not_safe", "bench/dist/tutorials/T01/Proofs/OriginalRace.lean"),
                ("original_negative", "VeriTile.Bench.T01.Negative.original_negative", "bench/dist/tutorials/T01/Negative.lean"),
                ("originalHostLaunch_not_detRaceFree", "VeriTile.Tests.T01OriginalRace.originalHostLaunch_not_detRaceFree", "tests/lean/dist/T01OriginalRace.lean"),
            ],
            "launch": {
                "name": "originalHostLaunch",
                "qualified_name": "VeriTile.Bench.T01.Original.originalHostLaunch",
                "file": "bench/dist/tutorials/T01/Proofs/OriginalLaunch.lean",
                "parameters": "originalHostLaunch .eq physicalWriter from hostState (2 ranks x 20 CTAs/rank: 16 producers + 4 consumers, queue_size=32, BLOCK_SIZE=128, num_inputs=2025, EQ wait reading)",
            },
            "notes": (
                "Both Race B (signal) and Race A (queue) stem from E-CU2 (`gpu` wait scope does not cover cross-rank "
                "`sys` release). Signed 1b scope theorem `VeriTile.Tests.ScopeCheckTutorial01.original_scope_inconsistent` "
                "also checks the hand-transcribed trace. GPU smoke `tutorial01-original-smoke-001` passed 2 repeats without "
                "misbehaviour (`explorer-match`, not a refutation of the model race)."
            ),
        },
        {
            "id": "F02",
            "kernel": "K2 nvshmem_device_producer_all_gather_2d_put_block_kernel",
            "class": "model counterexample",
            "class_subtype": "1a",
            "reading": "no reading",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/02-intra-node-allgather.py",
                "vendored_path": "bench/dist/tutorials/T02/02-intra-node-allgather.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Writer (CTA pid=1 self-put delivery plain store to own rank 0 slice)",
                    "operation": "libshmem_device.putmem_signal_block (self-delivery write, peer == local_rank)",
                    "lean_file": "bench/dist/tutorials/T02/Kernels.lean",
                    "def_name": "nvshmem_device_producer_all_gather_2d_put_block_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_signal_block"},
                    "py_file": "bench/dist/tutorials/T02/02-intra-node-allgather.py",
                    "py_scope": "nvshmem_device_producer_all_gather_2d_put_block_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Reader (CTA pid=0 outgoing-put initiate plain snapshot load from own rank 0 slice)",
                    "operation": "libshmem_device.putmem_signal_block (initiate source read, peer != local_rank)",
                    "lean_file": "bench/dist/tutorials/T02/Kernels.lean",
                    "def_name": "nvshmem_device_producer_all_gather_2d_put_block_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_signal_block"},
                    "py_file": "bench/dist/tutorials/T02/02-intra-node-allgather.py",
                    "py_scope": "nvshmem_device_producer_all_gather_2d_put_block_kernel",
                },
            ],
            "cell": 'payload 0 0 (⟨.global 0, "remote_tensor_ptr", 0⟩, rank 0 local payload cell 0)',
            "cell_note": None,
            "schedule": (
                "5-step S4 run on rank 0 (`original_twoRank_race`): open CTA 1 (`actor 1`), open CTA 0 (`actor 0`), "
                "CTA 1 initiates self-put (`submit 1`), deliver CTA 1's self-put writing `payload 0 0` (history index 3), "
                "CTA 0 initiates outgoing put snapshotting `payload 0 0` (history index 4). No HB edge orders index 3 before index 4."
            ),
            "schedule_note": None,
            "theorems": [
                ("original_twoRank_race", "VeriTile.Bench.T02.RouteB.Dispatch.original_twoRank_race", "bench/dist/tutorials/T02/OriginalRace.lean"),
                ("original_not_drf", "VeriTile.Bench.T02.RouteB.Dispatch.original_not_drf", "bench/dist/tutorials/T02/OriginalRace.lean"),
            ],
            "launch": {
                "name": "launch",
                "qualified_name": "VeriTile.Bench.T02.RouteB.Dispatch.launch",
                "file": "bench/dist/tutorials/T02/Dispatch.lean",
                "parameters": "Dispatch.launch 2 1 2 w (2 ranks, elem_per_rank=1 [width 1], original dispatch bound DISPATCH_BLOCK_NUM=2, arbitrary CellWrites w and DistState mem)",
            },
            "notes": (
                "Host passes `DISPATCH_BLOCK_NUM=world_size` (`T02:196-205`), so CTA `pid = world_size - 1` computes "
                "`peer = local_rank` (`original_last_peer`) and overwrites its own rank's slice concurrently with outgoing peer puts. "
                "Lean counterexample is proved for 2 ranks at width 1; larger sizes are the report's address-level argument."
            ),
        },
        {
            "id": "N1",
            "kernel": "K3/K4 all_gather_push_1d_kernel / all_gather_push_2d_kernel",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "no reading (#1742, cb18ce073)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/03-inter-node-allgather.py",
                "vendored_path": "bench/dist/tutorials/T03/03-inter-node-allgather.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host `(1,)` signal buffer allocation (out of bounds for `WORLD_SIZE >= 2` words)",
                    "operation": "nvshmem_create_tensor((1, ), NVSHMEM_SIGNAL_DTYPE)",
                    "py_file": "bench/dist/tutorials/T03/03-inter-node-allgather.py",
                    "py_scope": None,
                    "selector": {"kind": "call_expr", "callee": "nvshmem_create_tensor", "must_contain": ["(1,)"]},
                },
                {
                    "mode": "typed_body",
                    "role": "K3 device wait indexing `symm_flag + peer` for `peer < WORLD_SIZE`",
                    "operation": "libshmem_device.signal_wait_until(symm_flag + peer, NVSHMEM_CMP_EQ, signal_value)",
                    "lean_file": "bench/dist/tutorials/T03/SourceCases.lean",
                    "def_name": "all_gather_push_1d_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.signal_wait_until", "must_contain": ["symm_flag + peer"]},
                    "py_file": "bench/dist/tutorials/T03/03-inter-node-allgather.py",
                    "py_scope": "all_gather_push_1d_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "K4 device wait indexing `symm_flag + thread_idx` for `thread_idx < WORLD_SIZE`",
                    "operation": "libshmem_device.signal_wait_until(symm_flag + thread_idx, NVSHMEM_CMP_EQ, signal_value)",
                    "lean_file": "bench/dist/tutorials/T03/SourceCases.lean",
                    "def_name": "all_gather_push_2d_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.signal_wait_until", "must_contain": ["symm_flag + thread_idx"]},
                    "py_file": "bench/dist/tutorials/T03/03-inter-node-allgather.py",
                    "py_scope": "all_gather_push_2d_kernel",
                },
            ],
            "cell": 'word 0 p (`symm_flag[peer]` for `peer = rank (src p) >= 1` past `hostSignalAllocWords = 1`, 8 bytes for one `int64` word)',
            "cell_note": None,
            "schedule": (
                "Every complete run of `RoundOrder.Grid.launch n l 1 k4 width threads reach w` (`WORLD_SIZE = n * l >= 2`, "
                "`n * l <= threads`, both K3 and K4) emits an OOB `.initiate` and peer `pollEv` on `symm_flag[peer]` for every "
                "`rank (src p) >= 1` (`t03_grid_host_signal_oob`, failing `checkedSignalEvent 1` and passing "
                "`checkedSignalEvent (n * l)`). The same all-completions OOB and positive-contrast result holds on signed "
                "4-rank `K3Grid.k3Launch` (`k3_host_signal_oob`), `K4Grid.k4Launch` (`k4_host_signal_oob`), and on the verbatim "
                "`SourceCases` bodies (`t03_source_host_signal_oob`)."
            ),
            "schedule_note": None,
            "theorems": [
                ("t03_grid_host_signal_oob", "VeriTile.Bench.T03.HostFindings.t03_grid_host_signal_oob", "bench/dist/tutorials/T03/Proofs/HostFindings.lean"),
                ("k3_host_signal_oob", "VeriTile.Bench.T03.HostFindings.k3_host_signal_oob", "bench/dist/tutorials/T03/Proofs/HostFindings.lean"),
                ("k4_host_signal_oob", "VeriTile.Bench.T03.HostFindings.k4_host_signal_oob", "bench/dist/tutorials/T03/Proofs/HostFindings.lean"),
                ("t03_source_host_signal_oob", "VeriTile.Bench.T03.HostFindings.t03_source_host_signal_oob", "bench/dist/tutorials/T03/Proofs/HostFindings.lean"),
                ("t03_n1_host_1word_allocation_oob", "VeriTile.Tests.T03HostFindings.t03_n1_host_1word_allocation_oob", "tests/lean/dist/T03HostFindings.lean"),
            ],
            "launch": {
                "name": "launch",
                "qualified_name": "VeriTile.Bench.T03.RoundOrder.Grid.launch",
                "file": "bench/dist/tutorials/T03/Proofs/HostOverlapLaunch.lean",
                "parameters": "RoundOrder.Grid.launch n l 1 k4 width threads reach w (hand-written 1b grid model, WORLD_SIZE = n * l >= 2, hostSignalAllocWords = 1 vs WORLD_SIZE; plus signed 4-rank K3Grid.k3Launch, K4Grid.k4Launch, and verbatim SourceCases bodies)",
            },
            "notes": (
                "Shared finding on K3/K4 (deduplicated across rows), upgraded to `model counterexample` (1b) by PR #1742 "
                "(`cb18ce073`; `#print_trust_assumptions: none`, unsigned). Classed `1b` because `t03_grid_host_signal_oob` "
                "runs on the hand-written `RoundOrder.Grid.launch` model and the pinned host `(1,)` allocation (`T03:277`) is "
                "hand-bound as `hostSignalAllocWords = 1` rather than extracted from Python by the front end; while "
                "`t03_source_host_signal_oob` checks the verbatim `SourceCases` typed bodies directly, there is no mechanical "
                "link between the hand-written `RoundOrder.Grid.launch` model and the typed bodies. Model-level result only; "
                "not a hardware observation."
            ),
        },
        {
            "id": "N5",
            "kernel": "K3/K4 all_gather_push_1d_kernel / all_gather_push_2d_kernel",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "no reading (#1742, cb18ce073)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/03-inter-node-allgather.py",
                "vendored_path": "bench/dist/tutorials/T03/03-inter-node-allgather.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "K3 waiting CTA guard (`peer = thread_idx`; only threads `< num_threads` wait, skipping peers `>= 128` at `num_warps=4`)",
                    "operation": "if peer < WORLD_SIZE and peer != rank: libshmem_device.signal_wait_until(...)",
                    "lean_file": "bench/dist/tutorials/T03/SourceCases.lean",
                    "def_name": "all_gather_push_1d_kernel",
                    "selector": {"kind": "if_stmt", "must_contain": ["peer < WORLD_SIZE"]},
                    "py_file": "bench/dist/tutorials/T03/03-inter-node-allgather.py",
                    "py_scope": "all_gather_push_1d_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "K4 waiting CTA guard (only threads `< num_threads` wait, skipping peers `>= 1024` at `num_warps=32`)",
                    "operation": "if thread_idx < WORLD_SIZE and thread_idx != rank: libshmem_device.signal_wait_until(...)",
                    "lean_file": "bench/dist/tutorials/T03/SourceCases.lean",
                    "def_name": "all_gather_push_2d_kernel",
                    "selector": {"kind": "if_stmt", "must_contain": ["thread_idx < WORLD_SIZE"]},
                    "py_file": "bench/dist/tutorials/T03/03-inter-node-allgather.py",
                    "py_scope": "all_gather_push_2d_kernel",
                },
            ],
            "cell": 'addr width 0 pe0 pe2 i (PE 0 output slice for PE 2, left stale) and word 0 p02 (PE 2 `flag0[0]` overwritten with `SET 14` while PE 2 Call 0 lane 0 is parked at `EQ 12`)',
            "cell_note": None,
            "schedule": (
                "On scaled-down `RoundOrder.Grid.launch` (`WORLD_SIZE = 3`, `threads = 2 < WORLD_SIZE`, both K3 `[n=1, l=3]` "
                "and K4 `[n=3, l=1]`): PE 0 returns early with stale output; PE 2 stalls. "
                "(1) Single round (`rounds = 1`): PE 0's self CTA skips peer 2 (`>= threads`), so "
                "`t03_underthreaded_pe0_early_return` exhibits a complete run where PE 0 returns early with stale pre-kernel "
                "data in PE 2's slice, violating `RoundOrder.Grid.Result 1 x f`. "
                "(2) Three double-buffered rounds (`rounds = 3`): PE 0 and PE 1 retire Calls 0 and 1 without awaiting PE 2, "
                "so PE 0 laps PE 2 by two calls and writes Call 2's `SET 14` onto PE 2's `flag0[0]` slot while PE 2's Call 0 "
                "lane 0 is parked at `EQ 12`; `t03_underthreaded_doublebuf_stuck` proves every continuation leaves PE 2 "
                "permanently blocked (`¬ Complete`), yielding `t03_underthreaded_not_canCompleteFromEveryPrefix`."
            ),
            "schedule_note": None,
            "theorems": [
                ("t03_underthreaded_pe0_early_return", "VeriTile.Bench.T03.HostFindings.t03_underthreaded_pe0_early_return", "bench/dist/tutorials/T03/Proofs/HostFindings.lean"),
                ("t03_underthreaded_doublebuf_stuck", "VeriTile.Bench.T03.HostFindings.t03_underthreaded_doublebuf_stuck", "bench/dist/tutorials/T03/Proofs/HostFindings.lean"),
                ("t03_underthreaded_not_canCompleteFromEveryPrefix", "VeriTile.Bench.T03.HostFindings.t03_underthreaded_not_canCompleteFromEveryPrefix", "bench/dist/tutorials/T03/Proofs/HostFindings.lean"),
                ("t03_n5a_underthreaded_pe0_early_return_stale", "VeriTile.Tests.T03HostFindings.t03_n5a_underthreaded_pe0_early_return_stale", "tests/lean/dist/T03HostFindings.lean"),
                ("t03_n5b_underthreaded_doublebuf_permanent_stuck", "VeriTile.Tests.T03HostFindings.t03_n5b_underthreaded_doublebuf_permanent_stuck", "tests/lean/dist/T03HostFindings.lean"),
            ],
            "launch": {
                "name": "launch",
                "qualified_name": "VeriTile.Bench.T03.RoundOrder.Grid.launch",
                "file": "bench/dist/tutorials/T03/Proofs/HostOverlapLaunch.lean",
                "parameters": "RoundOrder.Grid.launch n l rounds k4 width 2 reach w (hand-written 1b scaled-down grid model: WORLD_SIZE = 3 [K3: n=1, l=3; K4: n=3, l=1], threads = 2 < WORLD_SIZE; rounds = 1 for PE 0 early return with stale output, rounds = 3 double-buffered for PE 2 permanent stall)",
            },
            "notes": (
                "Shared finding on K3/K4 (deduplicated across rows), upgraded to `model counterexample` (1b) by PR #1742 "
                "(`cb18ce073`; `#print_trust_assumptions: none`, unsigned): PE 0 returns early with stale output; PE 2 stalls. "
                "Classed `1b` because the violating runs execute on the scaled-down hand-written `RoundOrder.Grid.launch` model "
                "(`WORLD_SIZE = 3, threads = 2`), whereas the access-to-line map is extracted from the verbatim front-end typed "
                "bodies `all_gather_push_1d_kernel` and `all_gather_push_2d_kernel` in `bench/dist/tutorials/T03/SourceCases.lean`, "
                "with no mechanical link between the hand-written model and the typed bodies. At pinned warp counts (`threads = 128` "
                "for K3, `1024` for K4), reaching `WORLD_SIZE > threads` requires `WORLD_SIZE >= 129` (K3) or `>= 1025` (K4), "
                "where only the arithmetic coverage bound `T03Overlap.off_roster` is proved, not a run. Model-level result only; "
                "not a hardware observation."
            ),
        },
        {
            "id": "F04",
            "kernel": "K8 _quant_kernel",
            "class": "observed failure",
            "class_subtype": None,
            "reading": "t04-fp8-001 (gpu-results 9486970d3; also model counterexample 1a, no reading — memory safety / frame preservation)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/04-deepseek-infer-all2all.py",
                "vendored_path": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Defect mask site (scale_mask omits `off_m[:, None] < m` row bound)",
                    "operation": "scale_mask assignment",
                    "lean_file": "bench/dist/tutorials/T04/QuantKernels.lean",
                    "def_name": "_quant_kernel",
                    "selector": {"kind": "assign", "target": "scale_mask", "must_contain": ["NUM_GROUPS - i"]},
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "_quant_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Faulting OOB store (writes scale rows `m .. cdiv(m, BM)*BM - 1` past `out_scale`)",
                    "operation": "tl.store (out_scale_ptrs, mask=scale_mask)",
                    "lean_file": "bench/dist/tutorials/T04/QuantKernels.lean",
                    "def_name": "_quant_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["out_scale_ptrs"]},
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "_quant_kernel",
                },
            ],
            "cell": '⟨.global rank, outScale, m * (N / G)⟩ (host launch BM=16, G=128: `out_scale[m * (N / 128)]`, first cell past m-row allocation)',
            "cell_note": None,
            "schedule": (
                "Any complete run of `quantPinnedLaunch` when `m % BM != 0` and `0 < G <= N` (`m <= gridSize * BM`): "
                "launched program `pid = m / BM < cdiv(m, BM)` executes iteration `i = 0` and writes the exterior cell "
                "`out_scale[m * (N / G)]`, clobbering any non-`.real` sentinel (`quant_pinned_launch_clobbers_oob`) and "
                "refuting `ImplementsAll` (`quant_pinned_launch_not_implementsAll`)."
            ),
            "schedule_note": None,
            "theorems": [
                ("quant_host_stores_past_out_scale", "VeriTile.Bench.T04.Proofs.QuantSafety.quant_host_stores_past_out_scale", "bench/dist/tutorials/T04/Proofs/QuantSafety.lean"),
                ("quant_stores_past_out_scale", "VeriTile.Bench.T04.Proofs.QuantSafety.quant_stores_past_out_scale", "bench/dist/tutorials/T04/Proofs/QuantSafety.lean"),
                ("quant_not_memory_safe", "VeriTile.Bench.T04.Proofs.QuantSafety.quant_not_memory_safe", "bench/dist/tutorials/T04/Proofs/QuantSafety.lean"),
                ("quant_pinned_launch_clobbers_oob", "VeriTile.Bench.T04.Proofs.QuantFinalMemory.quant_pinned_launch_clobbers_oob", "bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean"),
                ("quant_pinned_launch_not_implementsAll", "VeriTile.Bench.T04.Proofs.QuantFinalMemory.quant_pinned_launch_not_implementsAll", "bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean"),
            ],
            "launch": {
                "name": "quantPinnedLaunch",
                "qualified_name": "VeriTile.Bench.T04.Proofs.QuantFinalMemory.quantPinnedLaunch",
                "file": "bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean",
                "parameters": "quantPinnedLaunch out outScale t N G BM rank gridSize symm reach w (and host launch BM=16, FP8_GSIZE=128, grid=cdiv(m, 16)) for any m % BM != 0, 0 < G <= N",
            },
            "notes": (
                "Observed on GPU in `t04-fp8-001` (#2068, `gpu-results` commit `9486970d3`, 2x H800 PCIe `sm_90`, "
                "3 repeats x 3 rounds): at `m = 18` (`N = 512`), `t04_fp8/original/boundary` returned `mismatch` "
                "(`guard_overwritten`, `overwritten_as_modeled`) with guard rows 0-13 (56 of 64 guard cells, "
                "starting at `out_scale[72]`) overwritten to `0.0` on both ranks while rows 14-15 stayed `999.0`, "
                "and repaired `04-deepseek-infer-all2all-fixed.py` passed bit-exact with all 64 guard cells untouched. "
                "Under #1709, the finding takes the strongest class (`observed failure`) while retaining its 1a merged "
                "Lean negative theorems alongside the hardware evidence. Non-race out-of-bounds write defect (no pair "
                "of racing CTAs; the single program `pid = m / BM` writes outside `out_scale`). The store lands in a "
                "harness-allocated guard region (no claim of live-data corruption under the upstream host's own "
                "allocation); tutorial default call site (`T04:629-630`) uses `m = 64` (a multiple of 16), masking the defect."
            ),
        },
        {
            "id": "F05",
            "kernel": "K15/K16 barrier_all_intra_node_non_atomic_block / _barrier_all_intra_node_non_atomic_once_block",
            "class": "observed failure",
            "class_subtype": None,
            "reading": "t06-fallback-barrier-002 (gpu-results cc6797f30, #2560; forced fallback, A8 not lifted; also model counterexample 1b, no reading, does not depend on A8)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/common_ops.py",
                "vendored_path": "bench/dist/tutorials/T06/common_ops_fallback.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host allocation (allocates only `n = num_local_ranks` int32 words instead of `2 * n`)",
                    "operation": "nvshmem_create_tensor((self.num_local_ranks, ), torch.int32)",
                    "py_file": "bench/dist/tutorials/T06/common_ops_fallback.py",
                    "py_scope": "BarrierAllContext.__init__",
                    "selector": {"kind": "assign", "target": "self.symm_barrier", "must_contain": ["nvshmem_create_tensor"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Bank-1 dispatch (K15 second call advances flag base by `num_ranks` to `[n, 2n)`)",
                    "operation": "_barrier_all_intra_node_non_atomic_once_block(..., symm_flags + num_ranks, ...)",
                    "py_file": "bench/dist/tutorials/T06/common_ops_fallback.py",
                    "py_scope": "barrier_all_intra_node_non_atomic_block",
                    "selector": {
                        "kind": "call_stmt",
                        "callee": "_barrier_all_intra_node_non_atomic_once_block",
                        "must_contain": ["symm_flags + num_ranks"],
                    },
                },
                {
                    "mode": "typed_body",
                    "role": "Faulting bank-1 store (K16 remote release store at offset `num_ranks + local_rank >= n`)",
                    "operation": 'st(remote_ptr, target_value, scope="sys", semantic="release")',
                    "lean_file": "tests/lean/dist/TritonDistRegions.lean",
                    "def_name": "k15Body",
                    "selector": {"kind": "call_stmt", "callee": "st", "must_contain": ["remote_ptr"], "occurrence": 1},
                    "py_file": "bench/dist/tutorials/T06/common_ops_fallback.py",
                    "py_scope": "_barrier_all_intra_node_non_atomic_once_block",
                },
                {
                    "mode": "typed_body",
                    "role": "Faulting bank-1 load (K16 local acquire spin at offset `num_ranks + thread_idx >= n`)",
                    "operation": 'while ld(symm_flags + thread_idx, scope="sys", semantic="acquire") != target_value',
                    "lean_file": "tests/lean/dist/TritonDistRegions.lean",
                    "def_name": "k15Body",
                    "selector": {"kind": "while_call", "must_contain": ["symm_flags + thread_idx"], "occurrence": 1},
                    "py_file": "bench/dist/tutorials/T06/common_ops_fallback.py",
                    "py_scope": "_barrier_all_intra_node_non_atomic_once_block",
                },
            ],
            "cell": '⟨.global 2, "flag", 3⟩ (bank-1 write, offset 3 >= 2) and ⟨.global 3, "flag", 2⟩ (bank-1 read, offset 2 >= 2) under n=2 host allocation',
            "cell_note": None,
            "schedule": (
                "Every complete S4 run of `k15CursorLaunch putCellWrites` from `k15ZeroInit` reaches round-2 bank-1 "
                "events at indices 4 and 5 (failing `checkedWord 2` with `pointer outside allocation` / `access outside allocation`, "
                "passing `checkedWord 4`), matching `Fallback.sourceLane 1 0` projection (`host_extent_client`)."
            ),
            "schedule_note": None,
            "theorems": [
                ("k15_host_n_word_allocation_oob", "VeriTile.Tests.Tutorial06FallbackBarrier.k15_host_n_word_allocation_oob", "tests/lean/dist/Tutorial06FallbackBarrier.lean"),
                ("host_extent_client", "VeriTile.Bench.T06.Fallback.host_extent_client", "bench/dist/tutorials/T06/Proofs/Fallback.lean"),
                ("k15Round_bank1_oob_host_n", "VeriTile.Bench.T06.Proofs.FallbackBarrier.k15Round_bank1_oob_host_n", "bench/dist/tutorials/T06/Proofs/FallbackBarrier.lean"),
            ],
            "launch": {
                "name": "k15CursorLaunch",
                "qualified_name": "VeriTile.Tests.K15CursorLaunch.k15CursorLaunch",
                "file": "tests/lean/dist/K15CursorLaunch.lean",
                "parameters": "k15CursorLaunch putCellWrites (2 ranks x 1 CTA/rank x 2 active lanes/CTA, local_world_size=2, host n=2 vs required 2n=4 words; plus 4-PE node-1 projection Fallback.sourceLane 1 0)",
            },
            "notes": (
                "Paired finding shared by K15 and K16 (deduplicated across rows). The negative theorems execute on the "
                "1b hand-written models/launches (`k15CursorLaunch`, `Fallback.sourceLane`, `k15Round_bank1_oob_host_n`), "
                "whereas the device access-to-line map is extracted from the front-end typed body `k15Body` (which inlines "
                "K16 twice) in `tests/lean/dist/TritonDistRegions.lean`, with no mechanical link between the hand-written "
                "model and the typed body. Host `n`-word allocation comes from `BarrierAllContext.__init__` in "
                "`common_ops.py` (invoked by T06 at `T06:223,344`). Does not depend on A8. "
                "Observed on GPU in `t06-fallback-barrier-002` (#2560 comment 7935454506, `gpu-results` commit `cc6797f30`, "
                "2x H800 `sm_90`, one node, 10 repeats x 2 ranks): the `n`-word repro overwrote guard words 0-1 as modelled on "
                "both ranks in every repeat, and the `2n`-word control left all guard words intact. Under #1709 (owner list 74 "
                "item 1), the finding takes the strongest class (`observed failure`) while retaining its 1b merged Lean negative "
                "theorems. Boundaries: the fallback path is forced by the test harness, since native P2P atomics are available on "
                "this machine; the out-of-bounds write lands inside the test's guard buffer, and there is no claim of heap "
                "corruption; A8 is not lifted."
            ),
        },
        {
            "id": "F06",
            "kernel": "D1 all_to_all_single_2d_kernel, cp_from_recv_buf",
            "class": "observed failure",
            "class_subtype": None,
            "reading": "moe-a2a-003 (gpu-results 364deb8d5, #2213; also moe-a2a-002, #2014; single machine, two logical nodes, local_world_size = 1; also model counterexample 1b, no reading, arbitrary ShmemReach)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/all_to_all_single_2d.py",
                "vendored_path": "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Call-2 writer (rank 0 NBI put delivery overwrites rank 1 `recv_buf[0]` with Call-2 value 40)",
                    "operation": "libshmem_device.putmem_nbi_block (delivery write)",
                    "lean_file": "bench/dist/moe/all_to_all_single_2d/Kernels.lean",
                    "def_name": "all_to_all_single_2d_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_nbi_block"},
                    "py_file": "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py",
                    "py_scope": "all_to_all_single_2d_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Call-1 reader (rank 1 `cp_from_recv_buf` plain load from `recv_buf[0]` before Call 2 is fenced)",
                    "operation": "tl.load (plain load from recv_buf_ptr)",
                    "lean_file": "bench/dist/moe/all_to_all_single_2d/Kernels.lean",
                    "def_name": "cp_from_recv_buf",
                    "selector": {"kind": "call_stmt", "callee": "tl.load", "must_contain": ["recv_buf_ptr"]},
                    "py_file": "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py",
                    "py_scope": "cp_from_recv_buf",
                },
            ],
            "cell": 'recvAddr r1 0 (⟨.global 1, "recv_buf", 0⟩, rank 1 receive buffer slot for rank 0)',
            "cell_note": None,
            "schedule": (
                "Complete S4 two-call run of `Negatives.NoTrail.launch reach w` from `Negatives.negInit` keeping both "
                "mid-call barriers and omitting the trailing barrier between Call 1 and Call 2: rank 0 enters Call 2 and "
                "delivers value `40` into rank 1's `recv_buf[0]` before rank 1 runs Call-1 `cp_from_recv_buf`, causing both "
                "a `DataRace` (`¬ DRF`) and corrupted Call-1 output `output1[r1, 0, 0] = 40 != 20` (`¬ AllToAllV`)."
            ),
            "schedule_note": None,
            "theorems": [
                ("missing_trailing_barrier_defects", "VeriTile.Bench.MoeAllToAllSingle2D.missing_trailing_barrier_defects", "bench/dist/moe/all_to_all_single_2d/Contract.lean"),
                ("missing_trailing_barrier_witness", "VeriTile.Bench.MoeAllToAllSingle2D.Negatives.NoTrail.missing_trailing_barrier_witness", "bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean"),
                ("missing_trailing_barrier_not_drf", "VeriTile.Bench.MoeAllToAllSingle2D.Negatives.NoTrail.missing_trailing_barrier_not_drf", "bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean"),
            ],
            "launch": {
                "name": "launch",
                "qualified_name": "VeriTile.Bench.MoeAllToAllSingle2D.Negatives.NoTrail.launch",
                "file": "bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean",
                "parameters": "Negatives.NoTrail.launch reach w (hand-written 2-rank model W=2, M=1, H=1, two consecutive calls with mid-call barriers kept and trailing barrier omitted, arbitrary reach and CellWrites)",
            },
            "notes": (
                "The theorem executes on the 1b hand-written 2-rank model (`NoTrail.launch`), while the access-to-line map "
                "is extracted from the complete verbatim front-end typed bodies `all_to_all_single_2d_kernel` and "
                "`cp_from_recv_buf` in `bench/dist/moe/all_to_all_single_2d/Kernels.lean`, with no mechanical link between "
                "the hand-written model and the typed bodies. "
                "Observed on GPU in `moe-a2a-003` (#2213 comment 7855576256, `gpu-results` commit `364deb8d5`, 2x H800 `sm_90`): "
                "on a single machine with two logical nodes (`local_world_size = 1`, `IS_INTRA_NODE=False`, NVSHMEM P2P), the "
                "unmodified original returned round-0 output holding the peer's round-1 data in 20/20 repeats (`moe-a2a-002`, "
                "#2014: 6/6), and the original plus only the trailing barrier in 0/20; the default one-node path passed. No "
                "physical multi-node run. Under #1709 (owner list 74 item 3e), the finding takes the strongest class "
                "(`observed failure`) while retaining its 1b merged Lean negative theorems."
            ),
        },
        {
            "id": "F28",
            "kernel": "D3 all_to_all_v_2d_inter_node_kernel",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "reach .ownRank under D2",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py",
                "vendored_path": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Writer (CTA 0 plain `tl.store` zeroing `signal_pad`, including `intra_barrier_signal = signal_pad + 1 + nnodes`)",
                    "operation": "tl.store(signal_pad + offs, 0) (plain)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["signal_pad + offs"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Opening PE barrier (at `reach = .ownRank` under D2, cannot cross-order `d`'s local plain store to peer `s`'s remote K11 CAS)",
                    "operation": "libshmem_device.barrier_all_block()",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.barrier_all_block", "occurrence": 0},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Conflicting K11 reader/CAS (same-node peer `s != d` `.atomic .sys .relaxed` CAS on `flagCell d lp`)",
                    "operation": "barrier_all_intra_node_atomic_cas_block(local_rank, rank, local_world_size, intra_barrier_signal)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {
                        "kind": "call_stmt",
                        "callee": "barrier_all_intra_node_atomic_cas_block",
                        "must_contain": ["intra_barrier_signal"],
                    },
                },
            ],
            "cell": 'g.flagCell d lp (rank `d = 0` intra-node K11 flag slot for same-node peer `s = 1`, `lp = g.localRankOf s`, in `intra_barrier_signal = signal_pad + 1 + nnodes`)',
            "cell_note": None,
            "schedule": (
                "On hand-written CTA-0 `d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w` (`2 <= g.localWorldSize`, "
                "`1 <= K`): all ranks execute PC 0 (`plainZeroFlagsSeg`, emitting `.plain` store to `g.flagCell d lp` at "
                "history index `i`) and PC 1 (`peBarCounter` opening PE barrier); same-node peer `s = 1` then issues its "
                "K11 `.atomic .sys .relaxed` `sendCas` load on `g.flagCell d lp` at history index `j > i`. Because "
                "`¬ Mode.AtomicFor x.owner y.owner .plain (.atomic .sys .relaxed)` and at `reach = .ownRank` (D2) the "
                "`.shmem` PE barrier cannot cross-order `d`'s cell to `s`, `¬ HB l f.history (g.flagCell d lp) i j`, "
                "yielding `DataRace`, `¬ DRF`, `¬ Safe`, and `∀ Post, ¬ ImplementsAll`."
            ),
            "schedule_note": None,
            "theorems": [
                ("plainZero_ownRank_race_and_not_drf", "VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuseOwnRank.plainZero_ownRank_race_and_not_drf", "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/K11FlagReuseOwnRank.lean"),
                ("d3_plainZero_ownRank_race_client", "VeriTile.Tests.D3K11FlagReuseOwnRank.d3_plainZero_ownRank_race_client", "tests/lean/dist/D3K11FlagReuseOwnRank.lean"),
            ],
            "launch": {
                "name": "d3ReuseOwnRankLaunch",
                "qualified_name": "VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuseOwnRank.d3ReuseOwnRankLaunch",
                "file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/K11FlagReuseOwnRank.lean",
                "parameters": "d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w (hand-written 1b CTA-0 K11 flag-reuse launch, 2 <= localWorldSize, 1 <= K, reach = .ownRank under D2; concrete 4-PE 2x2 client on geom2x2, K = 2, dirtyInit4pe)",
            },
            "notes": (
                "Classed `1b` (`#print_trust_assumptions: none`, unsigned): `plainZero_ownRank_race_and_not_drf` and "
                "`d3_plainZero_ownRank_race_client` execute on the hand-written CTA-0 model "
                "`d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank`. Because the front end currently refuses the full "
                "pinned D3 entry (`SourceCases.lean.in` stops at `Profiler.create`, #1476), no compiled Lean typed body of "
                "the pinned D3 entry exists yet; the pinned source lines (`D3:139`, `D3:142`, `D3:272`) are extracted "
                "mechanically from the vendored pinned Python AST (`python_ast`) with no mechanical link to the hand-written "
                "model. Depends on `reach = .ownRank` under D2; not a hardware observation."
            ),
        },
        {
            "id": "F07",
            "kernel": "D4 moe_reduce_rs kernels",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "D5 (GPU release-only counter ADD vs plain counter reset)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/moe_reduce_rs.py",
                "vendored_path": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Earlier producer CTA (`prod 0 0 0`) release-only atomic counter increment (non-persistent producer; identical pattern in persistent producer at line 324)",
                    "operation": 'atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")',
                    "lean_file": "bench/dist/moe/moe_reduce_rs/Kernels.lean",
                    "def_name": "nonPersistentPublish",
                    "selector": {"kind": "call_stmt", "callee": "atomic_add", "must_contain": ["counter_ptr + group_id"]},
                    "py_file": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
                    "py_scope": "moe_gather_rs_grouped_gemm_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Last producer CTA (`prod 0 0 1`) plain counter reset store (non-persistent producer; identical pattern in persistent producer at line 327)",
                    "operation": "tl.store(counter_ptr + group_id, 0) (plain)",
                    "lean_file": "bench/dist/moe/moe_reduce_rs/Kernels.lean",
                    "def_name": "nonPersistentPublish",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["counter_ptr + group_id"]},
                    "py_file": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
                    "py_scope": "moe_gather_rs_grouped_gemm_kernel",
                },
            ],
            "cell": 'cntAddr 0 0 (⟨.global 0, "counter", 0⟩, rank 0 group 0 tile-completion counter)',
            "cell_note": None,
            "schedule": (
                "7-step S4 run of `launch Bool.false reach w vals` from any `ClearedD4Flags s0`: "
                "`prod 0 0 0` stores GEMM tile (idx 0) and fires `.atomic .gpu .release` `atomic_add` returning `0` (idx 1); "
                "`prod 0 0 1` stores GEMM tile (idx 2), fires `.atomic .gpu .release` `atomic_add` returning `1` (idx 3), "
                "sets `flagAddr 0 0 = 1` (idx 4-5), and executes plain counter reset `tl.store(counter_ptr + group_id, 0)` (idx 6). "
                "Because `.release` does not acquire, no HB edge orders idx 1 before idx 6 (`DataRace` on `cntAddr 0 0`)."
            ),
            "schedule_note": None,
            "theorems": [
                ("original_release_counter_not_drf", "VeriTile.Bench.MoeReduceRS.Distributed.original_release_counter_not_drf", "bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean"),
            ],
            "launch": {
                "name": "launch",
                "qualified_name": "VeriTile.Bench.MoeReduceRS.Distributed.launch",
                "file": "bench/dist/moe/moe_reduce_rs/Contract.lean",
                "parameters": "Distributed.launch Bool.false reach w vals (hand-written 14-actor model: 2 ranks x [4 producers + 2 consumers + 1 barrier], arbitrary reach, CellWrites w, vals, from any ClearedD4Flags s0)",
            },
            "notes": (
                "The theorem `original_release_counter_not_drf` executes on the 1b hand-written 14-actor model "
                "(`Distributed.launch`), whereas the access-to-line map is extracted from the front-end typed body "
                "`nonPersistentPublish` in `bench/dist/moe/moe_reduce_rs/Kernels.lean`, with no mechanical link between "
                "the hand-written model and the typed body. The identical release-only `atomic_add` + plain "
                "`tl.store(..., 0)` publication pattern appears in both `moe_gather_rs_grouped_gemm_kernel` (mapped here "
                "from `nonPersistentPublish`) and `moe_gather_rs_grouped_gemm_persistent_kernel`."
            ),
        },
        {
            "id": "F08",
            "kernel": "D4 moe_reduce_rs kernels",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "no reading, host stream-wait vs flag-zero order",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/moe_reduce_rs.py",
                "vendored_path": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Consumer early wait (passes immediately when `gemm_done_flag` holds stale 1 from prior call)",
                    "operation": 'dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)',
                    "lean_file": "bench/dist/moe/moe_reduce_rs/Kernels.lean",
                    "def_name": "a2aConsumerBody",
                    "selector": {"kind": "call_stmt", "callee": "dl.wait", "must_contain": ["gemm_done_flag_ptr + n_chunk"]},
                    "py_file": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
                    "py_scope": "reduce_topk_reduce_scatter_a2a_intra_node_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Consumer reader (`cons 0 0` early plain load of GEMM output tile before producer writes)",
                    "operation": "tl.load(input_ptrs, mask=mask) (plain)",
                    "lean_file": "bench/dist/moe/moe_reduce_rs/Kernels.lean",
                    "def_name": "a2aConsumerBody",
                    "selector": {"kind": "call_stmt", "callee": "tl.load", "must_contain": ["input_ptrs", "mask=mask"], "target_var": "reduced_topk"},
                    "py_file": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
                    "py_scope": "reduce_topk_reduce_scatter_a2a_intra_node_kernel",
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Producer writer (`prod 0 0 0` plain store of GEMM output tile racing with early consumer read)",
                    "operation": "tl.store(c_ptrs, accumulator, mask=c_mask) (plain)",
                    "py_file": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
                    "py_scope": "moe_gather_rs_grouped_gemm_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["c_ptrs", "accumulator"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host ordering trigger (`wait_stream` on `reduce_stream` precedes `gemm_done_flag.zero_()`)",
                    "operation": "ctx.reduce_stream.wait_stream(current_stream) before ctx.gemm_done_flag.zero_()",
                    "py_file": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
                    "py_scope": "run_moe_reduce_rs",
                    "selector": {"kind": "call_stmt", "callee": "ctx.reduce_stream.wait_stream"},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host late zeroing (`gemm_done_flag.zero_()` runs after `reduce_stream.wait_stream`)",
                    "operation": "ctx.gemm_done_flag.zero_()",
                    "py_file": "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py",
                    "py_scope": "run_moe_reduce_rs",
                    "selector": {"kind": "call_stmt", "callee": "ctx.gemm_done_flag.zero_"},
                },
            ],
            "cell": 'gemmAddr 0 0 0 0 (⟨.global 0, "gemm", ...⟩, rank 0 group 0 GEMM output; stale values scattered to symmAddr 0 0 0/1)',
            "cell_note": None,
            "schedule": (
                "3-step run where `cons 0 0` passes `consWaitEmit 0 0` immediately on stale `flagAddr 0 0 = 1` and scatters "
                "stale GEMM sentinels `a0 + b0`, `a1 + b1` into `symmAddr 0 0 0/1` before any producer executes; taking a "
                "4th step (`prod 0 0 0` storing `gemmAddr 0 0 0 0/1`) yields a reachable `DataRace` on `gemmAddr 0 0 0 0` (`¬ DRF`)."
            ),
            "schedule_note": None,
            "theorems": [
                ("stale_flag_allows_early_scatter", "VeriTile.Bench.MoeReduceRS.Distributed.stale_flag_allows_early_scatter", "bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean"),
            ],
            "launch": {
                "name": "launch",
                "qualified_name": "VeriTile.Bench.MoeReduceRS.Distributed.launch",
                "file": "bench/dist/moe/moe_reduce_rs/Contract.lean",
                "parameters": "Distributed.launch repair reach w vals (hand-written 14-actor model, for either repair : Bool, from any state s0 with stale flagAddr 0 0 = 1)",
            },
            "notes": (
                "The theorem `stale_flag_allows_early_scatter` executes on the 1b hand-written 14-actor model "
                "(`Distributed.launch`), whereas the consumer wait and load access-to-line map is extracted from the "
                "front-end typed body `a2aConsumerBody` in `bench/dist/moe/moe_reduce_rs/Kernels.lean`, with no mechanical "
                "link between the hand-written model and the typed body. Producer GEMM store and host `wait_stream` / "
                "`zero_()` sites (outside `Kernels.lean` typed excerpts) are extracted directly from the vendored Python AST."
            ),
        },
        {
            "id": "F09",
            "kernel": "D5 moe_reduce_ar kernels",
            "class": "model counterexample",
            "class_subtype": "1a",
            "reading": "E-CU2 (scaled-down launch)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/moe_reduce_ar.py",
                "vendored_path": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Writer (rank 0 CTA 1 local top-k reduction plain store to `symm_reduce_buffer`)",
                    "operation": "tl.store(reduced_topk_this_chunk_ptr + local_offset, reduced_vals, mask=...)",
                    "lean_file": "bench/dist/moe/moe_reduce_ar/Kernels.lean",
                    "def_name": "reduceTopkAllreduceBody",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["reduced_topk_this_chunk_ptr"]},
                    "py_file": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
                    "py_scope": "reduce_topk_allreduce_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Reader (rank 1 CTA 1 cross-PE allreduce plain load from rank 0's `symm_reduce_buffer`)",
                    "operation": "tl.load(peer_ptr + offset, mask=mask, other=0.0)",
                    "lean_file": "bench/dist/moe/moe_reduce_ar/Kernels.lean",
                    "def_name": "reduceTopkAllreduceBody",
                    "selector": {"kind": "call_stmt", "callee": "tl.load", "must_contain": ["peer_ptr + offset"]},
                    "py_file": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
                    "py_scope": "reduce_topk_allreduce_kernel",
                },
            ],
            "cell": '⟨.global 0, "symm_reduce_buffer", 1⟩ (rank 0 symm_reduce_buffer offset 1)',
            "cell_note": None,
            "schedule": (
                "Concrete 24-step reachable S4 run of compiled `reduceTopkAllreduceBody` (`sourceLaunch` from `initState`): "
                "rank 0 CTA 0 publishes `st(topk_done_ptr + n_chunk, 1, scope=\"sys\", semantic=\"release\")` without a preceding "
                "grid barrier while rank 0 CTA 1 has not completed its local top-k store; rank 1 CTA 0 observes `topk_done_ptr[0] == 1` "
                "and crosses `barrier_on_this_grid`, releasing rank 1 CTA 1 to load `⟨.global 0, \"symm_reduce_buffer\", 1⟩` "
                "concurrently with rank 0 CTA 1's store."
            ),
            "schedule_note": None,
            "theorems": [
                ("source_missing_grid_barrier_race", "VeriTile.Bench.MoeReduceAR.SourceRace.source_missing_grid_barrier_race", "bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean"),
                ("source_not_drf", "VeriTile.Bench.MoeReduceAR.SourceRace.source_not_drf", "bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean"),
            ],
            "launch": {
                "name": "sourceLaunch",
                "qualified_name": "VeriTile.Bench.MoeReduceAR.SourceRace.sourceLaunch",
                "file": "bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean",
                "parameters": "sourceLaunch from initState (scaled-down launch of compiled reduceTopkAllreduceBody: 2 ranks x 2 CTAs pid in {0,1} [host uses NUM_COMM_SM=32], N_CHUNKS=1, ntokens=1, N=2, TOPK=1, BLOCK_SIZE_M=1, BLOCK_SIZE_N=1, dtype=bf16, use_cooperative=True)",
            },
            "notes": (
                "Scaled-down launch that `run_moe_reduce_ar` never makes (`N_per_chunk=2` breaks erased `tl.multiple_of(N_per_chunk, 16)`); "
                "transfer to host-launched 32-CTA configurations is an inference. Hand-written 1b protocol model `OriginalRace.lean` "
                "(`original_missing_grid_barrier_race`, `original_not_drf`) is also retained."
            ),
        },
        {
            "id": "F11",
            "kernel": "D6 allgather_group_gemm kernels",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "no reading, Triton masked-load undefined-lane semantics",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/allgather_group_gemm.py",
                "vendored_path": "bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Faulting K-tail load A (masked load without `other`; masked-off K-tail lanes are undefined)",
                    "operation": "tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))",
                    "lean_file": "bench/dist/moe/allgather_group_gemm/FixedConsumer.lean",
                    "def_name": "kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.load", "must_contain": ["a_ptrs"], "target_var": "a"},
                    "py_file": "bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py",
                    "py_scope": "kernel_consumer_m_parallel_scatter_group_gemm",
                },
                {
                    "mode": "typed_body",
                    "role": "Faulting K-tail load B (masked load without `other`; multiplies undefined A lane in `tl.dot(a, b)`)",
                    "operation": "tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))",
                    "lean_file": "bench/dist/moe/allgather_group_gemm/FixedConsumer.lean",
                    "def_name": "kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.load", "must_contain": ["b_ptrs"], "target_var": "b"},
                    "py_file": "bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py",
                    "py_scope": "kernel_consumer_m_parallel_scatter_group_gemm",
                },
            ],
            "cell": "Output lane C[t, n] (`laneValue g buf b (expertOf t) t n ua ub` at masked-off K-tail index `k = g.K`)",
            "cell_note": "Not a data race; undefined masked-off K-tail lanes corrupt the valid output cell by `+1` whenever `¬ (BLOCK_SIZE_K ∣ K)`.",
            "schedule": (
                "Single-CTA K-loop evaluation of `laneValue` (`Proofs/Lane.lean`) for any shape `g` with `¬ KTileDivides g` "
                "(instantiated in `tests/lean/dist/D6AllgatherGroupGemm.lean` at `w = 2, K = 3, BLOCK_SIZE_K = 2`): "
                "choosing undefined-lane values `ua = ub = fun k => if k = g.K then 1 else 0` produces `expected + 1`."
            ),
            "schedule_note": None,
            "theorems": [
                ("tail_undef_changes_output", "VeriTile.Bench.MoeAGGroupGemm.tail_undef_changes_output", "bench/dist/moe/allgather_group_gemm/Proofs/Lane.lean"),
            ],
            "launch": {
                "name": "laneValue",
                "qualified_name": "VeriTile.Bench.MoeAGGroupGemm.laneValue",
                "file": "bench/dist/moe/allgather_group_gemm/Contract.lean",
                "parameters": "Hand-written K-loop model `laneValue` for any `g : Shape` with `¬ KTileDivides g` (concrete witness in `tests/lean/dist/D6AllgatherGroupGemm.lean`: 2 PEs, K=3, BLOCK_SIZE_K=2)",
            },
            "notes": (
                "`FixedConsumer.lean` transcribes the consumer K-loop verbatim from the pinned source (where the two loads "
                "appear at upstream lines 606-607; `REPORT.md` cited 587-588 from the shortened fixed file). Theorem "
                "`tail_undef_changes_output` is proved on the 1b hand-written `laneValue` model, with no mechanical link "
                "between the hand-written model and the transcribed `FixedConsumer.lean` typed body."
            ),
        },
        {
            "id": "F31",
            "kernel": "DDP gradient allreduce (allreduce_one_shot_multimem_intra_node_kernel)",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "W1 (plain replica access, arbitrary reach); not auto-selected on two H800s",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/allreduce.py",
                "vendored_path": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Writer (CTA `pid != 0` plain `tl.store` copying input shard into `symm_in_ptr` before any grid barrier)",
                    "operation": "tl.store(symm_in_ptr + offs, val, mask=mask) (plain)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_one_shot_multimem_intra_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["symm_in_ptr + offs"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Inter-rank barrier executed by `pid == 0` BEFORE `barrier_on_this_grid`",
                    "operation": "barrier_all_intra_node_atomic_cas_block(rank, rank, WORLD_SIZE, symm_signal_ptr)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_one_shot_multimem_intra_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "barrier_all_intra_node_atomic_cas_block", "must_contain": ["symm_signal_ptr"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Grid barrier placed AFTER `barrier_all` (too late to order CTA `pid != 0`'s `symm_in_ptr` store before remote ranks exit `barrier_all`)",
                    "operation": "barrier_on_this_grid(grid_barrier_ptr, use_cooperative)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_one_shot_multimem_intra_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "barrier_on_this_grid", "occurrence": 0},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Conflicting remote rank read of `symm_in_ptr` via multimem (modeled under W1 as plain replica load)",
                    "operation": "multimem_ld_reduce_v4(data_mc_ptr + idx * VEC_SIZE)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_one_shot_multimem_intra_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "multimem_ld_reduce_v4", "must_contain": ["data_mc_ptr"]},
                },
            ],
            "cell": "mmSymmInCell = ⟨.global 0, mmSymmInReg, 1⟩ (rank 0 `symm_in_ptr` shard written by rank 0 CTA 1 and read by rank 1 CTA 0)",
            "cell_note": None,
            "schedule": (
                "On hand-written 2-rank × 2-CTA `oneShotMMLaunch reach` from `mmInit` (arbitrary `reach`): rank 0 CTA 0 "
                "and rank 1 CTA 0 execute `mmBarCounter` (`barrier_all`) before rank 0 CTA 1 finishes `mmWriteSeg`, "
                "leaving rank 1 CTA 0's plain load (`mmReadSeg`) concurrent with rank 0 CTA 1's plain store (`mmWriteSeg`) "
                "on `mmSymmInCell` (`DataRace`, `¬ DRF`)."
            ),
            "schedule_note": None,
            "theorems": [
                ("oneShotMultimem_missing_preBarrier_dataRace", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.oneShotMultimem_missing_preBarrier_dataRace", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
                ("oneShotMultimem_missing_preBarrier_not_drf", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.oneShotMultimem_missing_preBarrier_not_drf", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
            ],
            "launch": {
                "name": "oneShotMMLaunch",
                "qualified_name": "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.oneShotMMLaunch",
                "file": "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean",
                "parameters": "oneShotMMLaunch reach (hand-written 1b 2-rank × 2-CTA S4 model of AR:623-647, arbitrary `reach`, `mmInit`)",
            },
            "notes": (
                "Counted under owner list 45 item 18 (option (a)); not auto-selected on two H800s (Q2(b)-excluded, blocked on `#65`). "
                "Classed `1b` (`#print_trust_assumptions: none`, unsigned): `oneShotMultimem_missing_preBarrier_dataRace` and "
                "`oneShotMultimem_missing_preBarrier_not_drf` run on the hand-written S4 model `oneShotMMLaunch`, with pinned "
                "source lines extracted mechanically from the vendored pinned Python AST (`python_ast`) and no mechanical link "
                "to the hand-written model. Depends on reading W1 (plain replica access, arbitrary `reach`); not a hardware observation (DL-59)."
            ),
        },
        {
            "id": "F32",
            "kernel": "DDP gradient allreduce (allreduce_two_shot_push_intra_node_kernel)",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "no registered reading (arbitrary reach); not auto-selected on two H800s",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/allreduce.py",
                "vendored_path": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Ceiling-division chunk size `elem_per_rank = tl.cdiv(n_elements, world_size)` making `world_size * elem_per_rank > n_elements` when `¬ (world_size ∣ n_elements)`",
                    "operation": "elem_per_rank = tl.cdiv(n_elements, world_size)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_two_shot_push_intra_node_kernel",
                    "selector": {"kind": "assign", "target": "elem_per_rank", "must_contain": ["tl.cdiv"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Receive buffer base `symm_recv_ptr = symm_out_ptr + n_elements` overlapping rank `world_size - 1`'s `symm_out` slice",
                    "operation": "symm_recv_ptr = symm_out_ptr + n_elements",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_two_shot_push_intra_node_kernel",
                    "selector": {"kind": "assign", "target": "symm_recv_ptr", "must_contain": ["symm_out_ptr + n_elements"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Ring reduction concurrently reading `symm_recv_ptr` and writing `symm_out_ptr + elem_per_rank * rank` on aliased cell `symm_out[n_elements] = symm_recv[0]`",
                    "operation": "kernel_ring_reduce_non_tma(symm_recv_ptr, symm_out_ptr + elem_per_rank * rank, ...)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_two_shot_push_intra_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "kernel_ring_reduce_non_tma", "must_contain": ["symm_recv_ptr"]},
                },
            ],
            "cell": "tsAliasCell = ⟨.global 1, tsSymmReg, 3⟩ (aliased cell `symm_out[n] = symm_recv[0]`, represented at `W = 2, n = 3, s = cdiv 3 2 = 2` with kernel `BLOCK_SIZE = 1`, or host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE` such as `W = 2, n = 2*B + 1`)",
            "cell_note": None,
            "schedule": (
                "Backed by `twoShot_cdiv_oob_and_overlap` (all `W ≥ 2`, `¬ (W ∣ n)`: every rank's put of chunk `peer = W - 1` at `AR:477-480`, "
                "source `input_ptr + peer * elem_per_rank`, reads `input[(W - 1)*s, W*s)` past `n`, and rank `W - 1`'s `symm_out` slice overlaps "
                "`symm_recv = symm_out + n`) and `twoShot_w2_n3_witness` (`W = 2, n = 3`), on hand-written 2-CTA `twoShotOverlapLaunch reach` from "
                "`mmInit` (arbitrary `reach`): CTA 0 reads `tsAliasCell` (`symm_recv[0]`) while CTA 1 writes `tsAliasCell` (`symm_out[n]`) without "
                "intervening synchronization inside `kernel_ring_reduce_non_tma` (`DataRace`, `¬ DRF`). The 2-CTA model stands for the kernel with "
                "`BLOCK_SIZE = 1` at `n = 3`, or for host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE` (e.g., `W = 2, n = 2*B + 1, s = B + 1`, "
                "where CTA 1 writes `symm_out[n]` in block 1 while CTA 0 reads `symm_recv[0]` in block 0); at `n = 3` with the host's `BLOCK_SIZE` "
                "(`AR:772`, `≥ 64`), both accesses fall in CTA 0 in program order."
            ),
            "schedule_note": None,
            "theorems": [
                ("twoShot_overlap_dataRace", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShot_overlap_dataRace", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
                ("twoShot_overlap_not_drf", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShot_overlap_not_drf", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
                ("twoShot_cdiv_oob_and_overlap", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShot_cdiv_oob_and_overlap", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
                ("twoShot_w2_n3_witness", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShot_w2_n3_witness", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
            ],
            "launch": {
                "name": "twoShotOverlapLaunch",
                "qualified_name": "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShotOverlapLaunch",
                "file": "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean",
                "parameters": "twoShotOverlapLaunch reach (hand-written 1b 2-CTA S4 model of aliased `symm_out[n] = symm_recv[0]`, representing the kernel with `BLOCK_SIZE = 1` at `W = 2, n = 3` or host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE`; at `n = 3` with host `BLOCK_SIZE`, both accesses fall in CTA 0; arbitrary `reach`, `mmInit`)",
            },
            "notes": (
                "Counted under owner list 45 item 18 (option (a)); not auto-selected on two H800s (Q2(b)-excluded, never auto-selected). "
                "Classed `1b` (`#print_trust_assumptions: none`, unsigned): `twoShot_overlap_dataRace` and `twoShot_overlap_not_drf` "
                "run on the hand-written S4 model `twoShotOverlapLaunch` (backed by `twoShot_cdiv_oob_and_overlap` and `twoShot_w2_n3_witness`), "
                "which stands for the kernel with `BLOCK_SIZE = 1` at `n = 3` or host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE` (at `n = 3` "
                "with host `BLOCK_SIZE`, both accesses fall in CTA 0), with pinned source lines extracted mechanically from the vendored pinned "
                "Python AST (`python_ast`) and no mechanical link to the hand-written model. Depends on no registered reading (holds for arbitrary "
                "`reach`); not a hardware observation (DL-59)."
            ),
        },
        {
            "id": "F33",
            "kernel": "DDP gradient allreduce (allreduce_double_tree_intra_node_kernel)",
            "class": "model counterexample",
            "class_subtype": "1b",
            "reading": "reach .ownRank (D9, E-NV10); not auto-selected on two H800s",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/allreduce.py",
                "vendored_path": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Writer (root rank 1 plain `tl.store` of reduced data to its local `symm_input_ptr` on `tree_b` at `W = 2`)",
                    "operation": "tl.store(symm_input_ptr + offsets, x, mask=mask) (plain)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_double_tree_intra_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["symm_input_ptr + offsets"], "occurrence": 0},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Down-pass release signal from root rank 1 to child rank 0 (`tree_child0`) without `fence`/`quiet`",
                    "operation": "libshmem_device.signal_op(symm_signal_ptr + chunk_id * world_size + rank, SIGNAL_VALUE, libshmem_device.NVSHMEM_SIGNAL_SET, tree_child0)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_double_tree_intra_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.signal_op", "must_contain": ["tree_child0"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Down-pass acquire wait by child rank 0 on parent signal word (`tree_parent`)",
                    "operation": "libshmem_device.signal_wait_until(symm_signal_ptr + chunk_id * world_size + tree_parent, libshmem_device.NVSHMEM_CMP_EQ, SIGNAL_VALUE)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_double_tree_intra_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.signal_wait_until", "must_contain": ["tree_parent"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Conflicting down-pass plain remote pull by child rank 0 via `remote_ptr` from root rank 1's `.global 1` buffer (no `SyncEdge` under `reach = .ownRank`)",
                    "operation": "tl.load(tree_parent_input_ptr + offsets, mask=mask) (plain remote pull)",
                    "py_file": "bench/nanogpt/allreduce/triton_dist/allreduce.py",
                    "py_scope": "allreduce_double_tree_intra_node_kernel",
                    "selector": {"kind": "call_expr", "callee": "tl.load", "must_contain": ["tree_parent_input_ptr"]},
                },
            ],
            "cell": "dtChildBufCell = ⟨.global 1, dtSymmBufReg, 0⟩ (root rank 1 local `symm_input_ptr` buffer pulled by child rank 0 via `remote_ptr` in the down-pass of `tree_b` at `W = 2`)",
            "cell_note": None,
            "schedule": (
                "On hand-written 2-rank `doubleTreeOwnRankLaunch` (`reach = .ownRank`, `dtInit`), matching the down-pass of `tree_b` at `W = 2` "
                "(`AR:291`, `AR:324`, `AR:303`, `AR:312`): root rank 1 writes its local `symm_input_ptr` (`dtChildBufCell`, `AR:291`) and sends "
                "`signal_op` (`.shmem .release`, `AR:324`) to child rank 0; child rank 0 completes `signal_wait_until` (`.shmem .acquire`, `AR:303`) "
                "and pulls rank 1's buffer via `remote_ptr` (`AR:312`). (The up-pass remote-pull sites `AR:287,289` follow the same pattern once an "
                "interior child exists at `W ≥ 4`.) By `doubleTree_ownRank_no_syncEdge` (`SyncEdge.shmem_ownRank`), the signal pair yields no "
                "`SyncEdge` for `.global 1` under `reach = .ownRank`, giving a 5-step S4 `DataRace` and `¬ DRF`."
            ),
            "schedule_note": None,
            "theorems": [
                ("doubleTree_ownRank_no_syncEdge", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.doubleTree_ownRank_no_syncEdge", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
                ("doubleTree_ownRank_dataRace", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.doubleTree_ownRank_dataRace", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
                ("doubleTree_ownRank_not_drf", "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.doubleTree_ownRank_not_drf", "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean"),
            ],
            "launch": {
                "name": "doubleTreeOwnRankLaunch",
                "qualified_name": "VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.doubleTreeOwnRankLaunch",
                "file": "bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean",
                "parameters": "doubleTreeOwnRankLaunch (hand-written 1b 2-rank S4 model of the `tree_b` down-pass `AR:291,303,312,324` at `W = 2`, `reach = .ownRank`, `dtInit`; up-pass `AR:287,289` requires an interior child at `W ≥ 4`)",
            },
            "notes": (
                "Counted under owner list 45 item 18 (option (a)); not auto-selected on two H800s (Q2(b)-excluded, prototype, never auto-selected). "
                "Classed `1b` (`#print_trust_assumptions: none`, unsigned): `doubleTree_ownRank_no_syncEdge`, `doubleTree_ownRank_dataRace`, "
                "and `doubleTree_ownRank_not_drf` run on the hand-written S4 model `doubleTreeOwnRankLaunch` (matching the down-pass of `tree_b` at "
                "`W = 2`: `AR:291,303,312,324`; up-pass `AR:287,289` requires an interior child at `W ≥ 4`), with pinned source lines extracted "
                "mechanically from the vendored pinned Python AST (`python_ast`) and no mechanical link to the hand-written model. Counterexample "
                "under the `.ownRank` visibility reading only (D9, E-NV10); not a hardware observation (DL-59)."
            ),
        },
        # --- 2. UNDOCUMENTED RELIANCE (14 findings, has_negative_theorem = false) ---
        {
            "id": "F10",
            "kernel": "D5 moe_reduce_ar kernels",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "D5",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/moe_reduce_ar.py",
                "vendored_path": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Non-persistent producer release-only counter ADD (lacks acquire of earlier CTAs' stores)",
                    "operation": 'atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")',
                    "lean_file": "bench/dist/moe/moe_reduce_ar/Kernels.lean",
                    "def_name": "nonPersistentPublish",
                    "selector": {"kind": "call_stmt", "callee": "atomic_add", "must_contain": ["counter_ptr + group_id"]},
                    "py_file": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
                    "py_scope": "moe_gather_ar_grouped_gemm_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Non-persistent producer plain counter reset store",
                    "operation": "tl.store(counter_ptr + group_id, 0) (plain)",
                    "lean_file": "bench/dist/moe/moe_reduce_ar/Kernels.lean",
                    "def_name": "nonPersistentPublish",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["counter_ptr + group_id"]},
                    "py_file": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
                    "py_scope": "moe_gather_ar_grouped_gemm_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Persistent producer release-only counter ADD",
                    "operation": 'atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")',
                    "lean_file": "bench/dist/moe/moe_reduce_ar/Kernels.lean",
                    "def_name": "persistentPublish",
                    "selector": {"kind": "call_stmt", "callee": "atomic_add", "must_contain": ["counter_ptr + group_id"]},
                    "py_file": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
                    "py_scope": "moe_gather_ar_grouped_gemm_persistent_kernel",
                },
                {
                    "mode": "typed_body",
                    "role": "Persistent producer plain counter reset store",
                    "operation": "tl.store(counter_ptr + group_id, 0) (plain)",
                    "lean_file": "bench/dist/moe/moe_reduce_ar/Kernels.lean",
                    "def_name": "persistentPublish",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["counter_ptr + group_id"]},
                    "py_file": "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py",
                    "py_scope": "moe_gather_ar_grouped_gemm_persistent_kernel",
                },
            ],
            "cell": None,
            "cell_note": "n/a (no negative theorem on D5 producer counter; reliance concerns `counter_ptr + group_id` and earlier CTAs' GEMM output tiles)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance under D5)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Same release-only producer counter pattern as D4 F07, classified under #1709 as `undocumented reliance (D5)` "
                "for D5 because D5's negative theorem covers the missing grid barrier (F09), not the producer counter."
            ),
        },
        {
            "id": "F14",
            "kernel": "K6 all_to_all_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "LIT-c05; D1, D7",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/04-deepseek-infer-all2all.py",
                "vendored_path": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Non-blocking payload put (`putmem_nbi_block`)",
                    "operation": "libshmem_device.putmem_nbi_block(data_dst_ptr, ...)",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_nbi_block", "must_contain": ["data_dst_ptr"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Fence (under D1/E-NV3, `fence` does not order non-blocking puts before signal)",
                    "operation": "libshmem_device.fence()",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.fence"},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Signal publication (`signal_op` after `fence` without `quiet`)",
                    "operation": "libshmem_device.signal_op(signal_ptr, call_count, NVSHMEM_SIGNAL_SET, pid)",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.signal_op"},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no negative theorem on the unrepaired pinned K6 body; documentation-level reliance on NBI put/fence/signal_op ordering under D1, D7, E-NV3)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem on the pinned source; repaired two-barrier variant counterexamples exist separately)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Under #1709, classified as `undocumented reliance (LIT-c05; D1, D7)` on the pinned source (also citing E-NV3). "
                f"{fence_note} "
                "Cross-reference only (not double-counted): on the two-barrier-repaired variant without `quiet`, signed 1b "
                "`hostReturn_unquiet_data_race` / `hostReturn_unquiet_header_race` (`T04/Correct.lean`) and unsigned "
                "`whole_unquiet_racy` exhibit the unquiet race under D1."
            ),
        },
        {
            "id": "F15",
            "kernel": "K6 all_to_all_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "D1",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/04-deepseek-infer-all2all.py",
                "vendored_path": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Preceding non-blocking data put",
                    "operation": "libshmem_device.putmem_nbi_block(data_dst_ptr, ...)",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_nbi_block", "must_contain": ["data_dst_ptr"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "FP8 scale put-with-signal issued BEFORE `libshmem_device.fence()`",
                    "operation": "libshmem_device.putmem_signal_nbi_block(scale_dst_ptr, ..., signal_ptr, ...)",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_signal_nbi_block"},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Fence appearing after the FP8 signal",
                    "operation": "libshmem_device.fence()",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.fence"},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no negative theorem; `ONLINE_QUANT_FP8` branch emits scale `putmem_signal_nbi_block` before `fence`, leaving `data_dst_ptr` and `split_dst_ptr` unordered under LIT-c02/LIT-c04)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Ledger also cites LIT-c02 and LIT-c04: because `putmem_signal_nbi_block` at T04:250 precedes `fence()` at "
                "T04:261, the preceding NBI data/split puts are unordered with the signal under both readings of the sources."
            ),
        },
        {
            "id": "F16",
            "kernel": "K6 all_to_all_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "D8, A13",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/04-deepseek-infer-all2all.py",
                "vendored_path": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "CTA-wide fence (no trailing `__syncthreads()`)",
                    "operation": "libshmem_device.fence()",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.fence"},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Thread-0 release without preceding `__syncthreads()` joining other CTA threads",
                    "operation": "if threadidx == 0: ... libshmem_device.signal_op(...)",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "if_stmt", "must_contain": ["threadidx == 0"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no negative theorem; thread-0 signal release relies on undocumented implicit CTA barrier after `_block` put + `fence`)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — rejected by frontend under Q5(d)/D8)",
            "theorems": None,
            "launch": None,
            "notes": (
                "NVSHMEM 3.6.5 documents no exit CTA barrier on `_block` put/fence (E-NV16, D7 excludes latest-only E-NV22). "
                "Frontend refuses the verbatim folded K6 body (`bench/dist/tutorials/T04/SourceCases.lean.in`)."
            ),
        },
        {
            "id": "F17",
            "kernel": "K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "LIT-b07, E-NV12",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/07-overlapping-allgather-gemm.py",
                "vendored_path": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Consumer CUDA-family `dl.wait` (gpu acquire) polling NVSHMEM-written signal word",
                    "operation": 'dl.wait(ready_ptr + rank_beg, ..., "gpu", "acquire", waitValue=ready_value)',
                    "lean_file": "bench/dist/tutorials/T07/K17.lean",
                    "def_name": "originalConsumer",
                    "selector": {"kind": "call_stmt", "callee": "dl.wait", "must_contain": ["ready_ptr + rank_beg"]},
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": "kernel_consumer_gemm_persistent",
                },
                {
                    "mode": "typed_body",
                    "role": "Inter-node producer NVSHMEM signal writer (`putmem_signal_block`)",
                    "operation": "libshmem_device.putmem_signal_block(..., signal_buffer_ptr + rank, ...)",
                    "lean_file": "bench/dist/tutorials/T07/Kernels.lean",
                    "def_name": "nvshmem_device_producer_p2p_put_block_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_signal_block"},
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": "nvshmem_device_producer_p2p_put_block_kernel",
                },
            ],
            "cell": None,
            "cell_note": "n/a (no full-kernel negative theorem on pinned source; primitive-level family conflict is LIT-b07 under E-NV12)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Shared finding on K17/K18 (deduplicated across rows). Consumer uses CUDA `dl.wait(..., \"gpu\", \"acquire\")` "
                "on `ready_ptr` written by K18's NVSHMEM `putmem_signal_block` (cross-family conflict under E-NV12 and outside "
                "CUDA device scope under D5)."
            ),
        },
        {
            "id": "F18",
            "kernel": "K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "W2, I6",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/07-overlapping-allgather-gemm.py",
                "vendored_path": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Direct intra-node peer host `set_signal` (no documented CUDA release semantics)",
                    "operation": "set_signal(signal_buffer[local_dst_rank][rank].data_ptr(), ...)",
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": "cp_engine_producer_all_gather_put",
                    "selector": {"kind": "call_stmt", "callee": "set_signal", "occurrence": 0},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Forwarded intra-node peer host `set_signal` (no documented CUDA release semantics)",
                    "operation": "set_signal(signal_buffer[local_dst_rank][recv_rank].data_ptr(), ...)",
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": "cp_engine_producer_all_gather_put",
                    "selector": {"kind": "call_stmt", "callee": "set_signal", "occurrence": 1},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Local bootstrap host `set_signal`",
                    "operation": "set_signal(ctx.symm_barrier[rank].data_ptr(), 1, ...)",
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": None,
                    "selector": {"kind": "call_stmt", "callee": "set_signal", "must_contain": ["ctx.symm_barrier"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no negative theorem; host driver `set_signal` has no documented CUDA atomic scope or release under W2/I6)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance)",
            "theorems": None,
            "launch": None,
            "notes": "Shared finding on K17/K18 (deduplicated across rows). Host `set_signal` wraps driver stream writes with no documented release edge in admitted CUDA sources.",
        },
        {
            "id": "F19",
            "kernel": "K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "NVSHMEM 3.6.5",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/07-overlapping-allgather-gemm.py",
                "vendored_path": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host DMA copy (`cudaMemcpyAsync` on intra-node hop, split from signal)",
                    "operation": "cudart.cudaMemcpyAsync(...)",
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": "cp_engine_producer_all_gather_put",
                    "selector": {"kind": "call_stmt", "callee": "cudart.cudaMemcpyAsync", "occurrence": 0},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Separate peer signal following `cudaMemcpyAsync` (relies on undocumented cross-engine remote visibility)",
                    "operation": "set_signal(...)",
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": "cp_engine_producer_all_gather_put",
                    "selector": {"kind": "call_stmt", "callee": "set_signal", "occurrence": 0},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no negative theorem; split copy-engine `cudaMemcpyAsync` + separate signal relies on cross-engine remote visibility undocumented in NVSHMEM 3.6.5)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance)",
            "theorems": None,
            "launch": None,
            "notes": "Shared finding on K17/K18 (deduplicated across rows). Also note the earlier K18 uint64 pointer hypothesis was refuted by `signal-pointer-compile-001` and is NOT a finding.",
        },
        {
            "id": "F20",
            "kernel": "K19 kernel_gemm_rs_producer_persistent",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "CUDA memory model",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/08-overlapping-gemm-reduce-scatter.py",
                "vendored_path": "bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py",
            },
            "access_specs": [
                {
                    "mode": "typed_body",
                    "role": "Release-only tile-completion counter increment (lacks acquire of earlier CTAs' GEMM stores)",
                    "operation": 'tl.atomic_add(counter_ptr + counter_id, 1, sem="release", scope="gpu")',
                    "lean_file": "bench/dist/tutorials/T08/K19.lean",
                    "def_name": "producer",
                    "selector": {"kind": "call_stmt", "callee": "tl.atomic_add", "must_contain": ["counter_ptr + counter_id"]},
                    "py_file": "bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py",
                    "py_scope": "kernel_gemm_rs_producer_persistent",
                },
                {
                    "mode": "typed_body",
                    "role": "Last-tile barrier notification (publishes only the last CTA's stores without acquiring earlier CTAs)",
                    "operation": 'dl.notify(barrier_ptr + counter_id, rank, signal=1, comm_scope="gpu")',
                    "lean_file": "bench/dist/tutorials/T08/K19.lean",
                    "def_name": "producer",
                    "selector": {"kind": "call_stmt", "callee": "dl.notify", "must_contain": ["barrier_ptr + counter_id"]},
                    "py_file": "bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py",
                    "py_scope": "kernel_gemm_rs_producer_persistent",
                },
            ],
            "cell": None,
            "cell_note": "n/a (no source-run negative theorem on the pinned K19 kernel; `T08/Contract.lean` checks a hand-assembled history without source-run derivation)",
            "schedule": None,
            "schedule_note": "n/a (no source-run negative theorem — classified as undocumented reliance under #1709)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Under #1709 (and PR #1737), K19's original publication is a documentation-level reliance under the CUDA "
                "memory model (hand-assembled history in `T08/Contract.lean` has no source-run derivation). GPU run `t08-path-001` "
                "passed 120 calls without observed misbehaviour."
            ),
        },
        {
            "id": "F21",
            "kernel": "K21 add_continuous_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "PrimitiveSources §5.9",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/reduce_scatter.py",
                "vendored_path": None,
            },
            "access_specs": [
                {
                    "mode": "manual",
                    "role": "Ring stage driver wait (`cuStreamWaitValue64` on `symm_reduce_flags`, no documented device acquire)",
                    "operation": "wait_eq / cuStreamWaitValue64 before K21 launch",
                    "source_file": "python/triton_dist/kernels/nvidia/reduce_scatter.py",
                    "lines": [270, 273],
                    "snippet": "wait on symm_reduce_flags (RS:270) before add_continuous_kernel reads peer buffer (RS:273)",
                },
                {
                    "mode": "manual",
                    "role": "Ring stage sender copy + driver signal write (`cudaMemcpyAsync` + `cuStreamWriteValue64`)",
                    "operation": "peer copy + set_signal on symm_reduce_flags",
                    "source_file": "python/triton_dist/kernels/nvidia/reduce_scatter.py",
                    "lines": [276, 280],
                    "snippet": "copy payload to predecessor and set symm_reduce_flags word (RS:276-280)",
                },
            ],
            "cell": None,
            "cell_note": "n/a (no negative theorem on the pinned ring host driver wait; unvendored upstream `reduce_scatter.py`)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance under §5.9 / W1-W2)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Original `reduce_scatter.py` is not vendored in this repository (only `reduce_scatter_mesh_fixed.py` is vendored), "
                "so lines `RS:270, 273, 276-280` are explicitly recorded as `manual_source_citation` from `TargetLedger.md` and `T08/REPORT.md`."
            ),
        },
        # F22 withdrawn on #1798. Keep the remaining IDs stable.
        {
            "id": "F23",
            "kernel": "D2 all_to_all_v_2d_kernel, _v2 and helpers",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "E-NV6, D7",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py",
                "vendored_path": "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Non-blocking get in `all_to_all_v_2d_kernel` without a following `quiet` before kernel return",
                    "operation": "libshmem_device.getmem_nbi_block(recv_data + write_offset, ...)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py",
                    "py_scope": "all_to_all_v_2d_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.getmem_nbi_block"},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Non-blocking get in `all_to_all_v_2d_kernel_v2` without a following `quiet` before kernel return",
                    "operation": "libshmem_device.getmem_nbi_block(recv_data + write_ptr, ...)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py",
                    "py_scope": "all_to_all_v_2d_kernel_v2",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.getmem_nbi_block"},
                },
            ],
            "cell": None,
            "cell_note": "n/a (documentation-level finding: NVSHMEM 3.6.5 does not document automatic completion of `getmem_nbi_block` at kernel exit without `quiet` under E-NV6/D7)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — checked syntactically by `scripts/check_nbi_quiet.py`)",
            "theorems": None,
            "launch": None,
            "notes": "Confirmed by `scripts/check_nbi_quiet.py`; no Lean theorem refutes the pinned source because completion at kernel exit is undocumented rather than disproved.",
        },
        {
            "id": "F24",
            "kernel": "D3 all_to_all_v_2d_inter_node_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "LIT-c05; D1, D7",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py",
                "vendored_path": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Inter-node non-blocking put to relay `transfer_buffer`",
                    "operation": "libshmem_device.putmem_nbi_block(transfer_buffer + ..., ...)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_nbi_block", "must_contain": ["transfer_buffer"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Fence (under D1, does not order NBI put before `signal_op`)",
                    "operation": "libshmem_device.fence()",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.fence"},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Relay signal publication (`NVSHMEM_SIGNAL_ADD`)",
                    "operation": "libshmem_device.signal_op(per_node_data_signal + node_id, 1, NVSHMEM_SIGNAL_ADD, tgt_relay)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.signal_op", "must_contain": ["per_node_data_signal"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Destination pull from relay `transfer_buffer`",
                    "operation": "libshmem_device.getmem_block(output + ..., transfer_buffer + ..., ...)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.getmem_block", "must_contain": ["transfer_buffer"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no Lean object of the pinned D3 original; documentation-level reliance matching LIT-c05 under D1, D7)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Matches the LIT-c05 pattern (NBI put, fence, signal_op then pull) under D1/D7. "
                f"{fence_note}"
            ),
        },
        {
            "id": "F25",
            "kernel": "D3 all_to_all_v_2d_inter_node_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "LIT-b07, E-NV12",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py",
                "vendored_path": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "NVSHMEM signal writer (`per_node_data_signal`)",
                    "operation": "libshmem_device.signal_op(per_node_data_signal + node_id, 1, NVSHMEM_SIGNAL_ADD, tgt_relay)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.signal_op", "must_contain": ["per_node_data_signal"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "CUDA `ld_acquire` polling NVSHMEM-written `remote_signal + src_node` (data relay)",
                    "operation": 'while ld_acquire(remote_signal + src_node, "sys") < num_push_pids',
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "while_call", "must_contain": ["ld_acquire", "remote_signal + src_node"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no Lean negative theorem on the pinned D3 original; cross-family CUDA `ld_acquire` on NVSHMEM-written signal under LIT-b07/E-NV12)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance)",
            "theorems": None,
            "launch": None,
            "notes": "Data-relay `per_node_data_signal` wait (`D3:289-292`); distinct from pid-0 metadata `ld_acquire(exchange_meta_signal, \"sys\")` at `D3:236` (`F29`).",
        },
        {
            "id": "F29",
            "kernel": "D3 all_to_all_v_2d_inter_node_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "LIT-b07, E-NV12",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py",
                "vendored_path": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "NVSHMEM metadata splits put-with-signal ADD (`exchange_meta_signal`)",
                    "operation": "libshmem_device.putmem_signal_nbi_warp(recv_splits + ..., exchange_meta_signal, 1, NVSHMEM_SIGNAL_ADD, tgt_rank)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {
                        "kind": "call_stmt",
                        "callee": "libshmem_device.putmem_signal_nbi_warp",
                        "must_contain": ["recv_splits", "exchange_meta_signal"],
                    },
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "NVSHMEM metadata offsets put-with-signal ADD (`exchange_meta_signal`)",
                    "operation": "libshmem_device.putmem_signal_nbi_warp(recv_offsets + ..., exchange_meta_signal, 1, NVSHMEM_SIGNAL_ADD, tgt_rank)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {
                        "kind": "call_stmt",
                        "callee": "libshmem_device.putmem_signal_nbi_warp",
                        "must_contain": ["recv_offsets", "exchange_meta_signal"],
                    },
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "System-scope CUDA `ld_acquire` polling NVSHMEM-written `exchange_meta_signal` (distinct from `F25` at `D3:289-292`)",
                    "operation": 'while ld_acquire(exchange_meta_signal, "sys") != 2 * world_size:',
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "while_call", "must_contain": ["ld_acquire", "exchange_meta_signal"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no Lean negative theorem on the pinned D3 original; second cross-family CUDA `ld_acquire` on NVSHMEM-written `exchange_meta_signal` under LIT-b07/E-NV12)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Second LIT-b07-shaped wait in D3 (`D3:183-202`, `D3:236`), added in `TargetLedger.md` (#1743): pid 0 waits "
                "with system-scope CUDA `ld_acquire(exchange_meta_signal, \"sys\")` on an NVSHMEM signal word updated by "
                "`putmem_signal_nbi_warp` ADD. Distinct from the data-relay wait on `per_node_data_signal` (`D3:289-292`, `F25`)."
            ),
        },
        {
            "id": "F30",
            "kernel": "D3 all_to_all_v_2d_inter_node_kernel",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "LIT-c08, D2",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py",
                "vendored_path": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Inter-node producer NBI put into relay PE's `transfer_buffer`",
                    "operation": "libshmem_device.putmem_nbi_block(transfer_buffer + ..., input + ..., ..., tgt_relay)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_nbi_block", "must_contain": ["transfer_buffer"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Third-rank destination `getmem_block` pull from relay PE's `transfer_buffer` across mixed fabric",
                    "operation": "libshmem_device.getmem_block(output + ..., transfer_buffer + ..., ..., tgt_transfer_rank)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.getmem_block", "must_contain": ["transfer_buffer"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no Lean negative theorem on the pinned D3 original; third-rank mixed-fabric visibility of inter-node put pulled by intra-node `getmem_block` is undocumented under LIT-c08/D2)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — undocumented reliance)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Inter-node mixed-fabric third-rank visibility obligation (`LIT-c08`, `D2`, `D3:215-221` -> `D3:299-304`): "
                "the destination rank is a third PE distinct from the relay PE targeted by the inter-node put. Counted "
                "separately from `F24` (`LIT-c05`, writer-side put/fence/signal ordering) in `TargetLedger.md` (#1743), "
                "noting the owner's pending counting choice on whether `LIT-c08` stays separate from `LIT-c05`."
            ),
        },
        {
            "id": "F34",
            "kernel": "K23 notify_dispatch_main",
            "class": "undocumented reliance",
            "class_subtype": None,
            "reading": "LIT-b11, E-TS7, E-TS8, E-TS19, A10",
            "pin": {
                "repo": "tile-ai/tilescale",
                "commit": "9ba8a605d347f600a95d0275e2639cb00122c084",
                "upstream_path": "examples/distributed/deepseek_deepep/intranode/dispatch.py",
                "vendored_path": None,
            },
            "access_specs": [
                {
                    "mode": "manual",
                    "role": "Pre-barrier remote stores to `per_rank_buffer` and `per_expert_buffer`",
                    "operation": "T.st(per_rank_buffer[rank, tx], ..., dst_pe=tx) and T.st(per_expert_buffer[rank, i], ..., dst_pe=tx)",
                    "source_file": "examples/distributed/deepseek_deepep/intranode/dispatch.py",
                    "lines": [66, 68],
                    "snippet": "Block-0 threads `tx < num_ranks` write rank and expert counts to peer buffers before `DD:70` (`EventControlFlow.md` section 5).",
                },
                {
                    "mode": "manual",
                    "role": "In-kernel `T.barrier_blocks` with system-scope release on entry and no acquire on exit",
                    "operation": "T.barrier_blocks(barrier_signal)",
                    "source_file": "examples/distributed/deepseek_deepep/intranode/dispatch.py",
                    "lines": [70, 70],
                    "snippet": "T.barrier_blocks(barrier_signal) (DD:70; pinned tl::barrier_blocks<true> has entry memory_fence_sys() and plain exit).",
                },
                {
                    "mode": "manual",
                    "role": "Post-barrier plain loads of peer-written `per_rank_buffer` and `per_expert_buffer`",
                    "operation": "plain reads of per_rank_buffer (DD:75) and per_expert_buffer (DD:84)",
                    "source_file": "examples/distributed/deepseek_deepep/intranode/dispatch.py",
                    "lines": [75, 84],
                    "snippet": "Block 0 reads peer-written rank and expert counts after DD:70 with no intervening acquire fence (`EventControlFlow.md` section 5).",
                },
            ],
            "cell": None,
            "cell_note": "n/a (no kernel-level Lean negative theorem on pinned DeepEP K23; `LIT-b11` reports a race in 12/12 model schedules under `TileScaleSubset.md` and `E-TS7`/`E-TS8`/`E-TS19`/`A10`)",
            "schedule": None,
            "schedule_note": "n/a (no kernel negative theorem — class 甲 `undocumented reliance` per owner list 48 item 2, #2132)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Scoped strictly to K23's in-kernel `DD:70` handoff (owner list 48 item 2, #2132): weak outcome reproduced on GPU by `LIT-b11` "
                "in `deepep-barrier-exit-acquire-litmus-001` (#2149, `gpu-results` `52cd430fe`: 40,319/49,152 stale trials under L1 stress; "
                "0/49,152 in direct shape). Not an observed failure of DeepEP because the DeepEP kernels did not run. Fix: an acquire fence "
                "after the `barrier_blocks` exit (`acquire_exit_control` showed 0 of 49,152 stale reads). K23 `DD:99` -> K25 and K24 `DD:208` -> K26 "
                "stay stated boundaries. Original `dispatch.py` is unvendored, so `DD:66-68`, `DD:70`, `DD:75-84` are marked `manual_source_citation`."
            ),
        },
        # --- 3. OBSERVED FAILURES (2 findings, has_negative_theorem = false) ---
        {
            "id": "F26",
            "kernel": "K12 kernel_inter_node_p2p_for_same_local_rank",
            "class": "observed failure",
            "class_subtype": None,
            "reading": "internode-logical-rs06-001",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/06-inter-node-reduce-scatter.py",
                "vendored_path": "bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host context allocation (`signal_bufs` has length `local_world_size`)",
                    "operation": "signal_bufs = nvshmem_create_tensors([world_size * num_signal_bufs], ..., local_world_size)",
                    "py_file": "bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py",
                    "py_scope": "create_reduce_scater_2d_ctx",
                    "selector": {"kind": "assign", "target": "signal_bufs", "must_contain": ["nvshmem_create_tensors"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Failing host index (`signal_bufs[rank]` raises `IndexError` on rank 1 of two 1-rank logical nodes)",
                    "operation": "signal_buf = signal_bufs[rank]",
                    "py_file": "bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py",
                    "py_scope": "create_reduce_scater_2d_ctx",
                    "selector": {"kind": "assign", "target": "signal_buf", "must_contain": ["signal_bufs[rank]"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (Python host list `IndexError`, not a GPU memory-cell race)",
            "schedule": None,
            "schedule_note": "n/a (no Lean negative theorem — observed GPU/host runtime failure in bundle `internode-logical-rs06-001`)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Observed on 2x H800 logical nodes (2 nodes x 1 rank/node) in `internode-logical-rs06-001`: rank 1 raised "
                "`IndexError: list index out of range` at `T06:202` while rank 0 hung at `T06:205`. The generalization "
                "'fails on every rank outside node 0' is read from source (`T06:357`) and kept separate per #1709."
            ),
        },
        {
            "id": "F27",
            "kernel": "K21 add_continuous_kernel",
            "class": "observed failure",
            "class_subtype": None,
            "reading": "t08-path-001 (forced ring)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/reduce_scatter.py",
                "vendored_path": None,
            },
            "access_specs": [
                {
                    "mode": "manual",
                    "role": "Failing host call (`out_each_node.data_ptr()` when `out_each_node is None` for `nnodes > 1`)",
                    "operation": "AttributeError: 'NoneType' object has no attribute 'data_ptr' at RS:540",
                    "source_file": "python/triton_dist/kernels/nvidia/reduce_scatter.py",
                    "lines": [540, 540],
                    "snippet": "out_each_node.data_ptr() inside reduce_scatter_for_each_node_ring (RS:540, within RS:538-543)",
                },
            ],
            "cell": None,
            "cell_note": "n/a (Python host `AttributeError`, not a GPU memory-cell race)",
            "schedule": None,
            "schedule_note": "n/a (no Lean negative theorem — observed GPU/host runtime failure in bundle `t08-path-001`)",
            "theorems": None,
            "launch": None,
            "notes": (
                "Observed on 4x H800 PCIe in `t08-path-001` (`logical_nodes/forced_ring` and `forced_ring_heap_2e9`), "
                "with the Q4 qualifier: 'with the ring path forced by the harness, which the tutorial does not select on this topology'. "
                "Original `reduce_scatter.py` is unvendored, so `RS:540` is explicitly marked `manual_source_citation`."
            ),
        },
        # --- 4. SOURCE-READ DEFECTS (4 findings: N6, N2, N3, N7; class signed by the owner, owner list 38 item 4, 2026-12-15; has_negative_theorem = false) ---
        {
            "id": "N6",
            "kernel": "K6 all_to_all_kernel",
            "class": "source-read defect",
            "class_subtype": None,
            "reading": "no reading (ONLINE_QUANT_FP8 HIDDEN % 512 vs host % 128)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/04-deepseek-infer-all2all.py",
                "vendored_path": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Unrolled 512-column pointer offsets (`UNROLL_FACTOR = 4`, `FP8_GSIZE = 128`)",
                    "operation": "group_offs = off_m[:, None] * HIDDEN + tl.arange(0, FP8_GSIZE * UNROLL_FACTOR)[None, :]",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "assign", "target": "group_offs", "must_contain": ["FP8_GSIZE * UNROLL_FACTOR"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Row-only mask (`group_mask` omits column bound `< HIDDEN` across the 512-column chunk)",
                    "operation": "group_mask = off_m[:, None] < num_rows_cur_block - i * BM",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "assign", "target": "group_mask", "must_contain": ["num_rows_cur_block"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Quantized data store (writes 512 columns per step without column mask)",
                    "operation": "tl.store(data_src_ptrs, quant, group_mask)",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["data_src_ptrs", "group_mask"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Scale store (writes `UNROLL_FACTOR = 4` scale groups per step without column mask)",
                    "operation": "tl.store(scale_src_ptrs, tl.reshape(scale, (BM, UNROLL_FACTOR)), group_mask)",
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": "all_to_all_kernel",
                    "selector": {"kind": "call_stmt", "callee": "tl.store", "must_contain": ["scale_src_ptrs", "group_mask"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host divisibility check (enforces only `HIDDEN % 128 == 0`, admitting `128 | HIDDEN` with `512 ∤ HIDDEN`)",
                    "operation": 'assert args.N % GROUP_SIZE == 0, f"N:{args.N} should be divisible by 128 for online FP8 quantization"',
                    "py_file": "bench/dist/tutorials/T04/04-deepseek-infer-all2all.py",
                    "py_scope": None,
                    "selector": {"kind": "assert_stmt", "must_contain": ["args.N % GROUP_SIZE == 0"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no Lean negative theorem on the pinned `ONLINE_QUANT_FP8` loop; OOB columns occur when `128 | HIDDEN` and `512 ∤ HIDDEN`)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15))",
            "theorems": None,
            "launch": None,
            "notes": (
                "`ONLINE_QUANT_FP8` dispatch loop (`T04:189-216`) steps `UNROLL_FACTOR = 4` groups of `FP8_GSIZE = 128` "
                "(512 columns per iteration) under row-only `group_mask` (`T04:199`) without a column mask, assuming "
                "`HIDDEN % 512 == 0`, while the host asserts only `args.N % 128 == 0` (`T04:464`; triggers whenever "
                "`128 | HIDDEN` and `512 ∤ HIDDEN`). Recorded in `TargetLedger.md` (#1743) as `source-read defect` "
                "(signed by the owner, owner list 38 item 4, 2026-12-15)."
            ),
        },
        {
            "id": "N2",
            "kernel": "K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel",
            "class": "source-read defect",
            "class_subtype": None,
            "reading": "N2 (T07 REPORT:16 — Python host call arity/type mismatch)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "tutorials/07-overlapping-allgather-gemm.py",
                "vendored_path": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Direct intra-node `set_signal` passes bare `.data_ptr()` and 4 args to 3-arg tensor function",
                    "operation": "set_signal(signal_buffer[local_dst_rank][rank].data_ptr(), signal_target, ag_stream, is_nvshmem=True)",
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": "cp_engine_producer_all_gather_put",
                    "selector": {"kind": "call_stmt", "callee": "set_signal", "occurrence": 0},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Forwarded intra-node `set_signal` passes bare `.data_ptr()` and 4 args to 3-arg tensor function",
                    "operation": "set_signal(signal_buffer[local_dst_rank][recv_rank].data_ptr(), signal_target, ag_stream, is_nvshmem=True)",
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": "cp_engine_producer_all_gather_put",
                    "selector": {"kind": "call_stmt", "callee": "set_signal", "occurrence": 1},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Local bootstrap `set_signal` passes bare `.data_ptr()` and 4 args to 3-arg tensor function",
                    "operation": "set_signal(ctx.symm_barrier[rank].data_ptr(), 1, current_stream, is_nvshmem=True)",
                    "py_file": "bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py",
                    "py_scope": None,
                    "selector": {"kind": "call_stmt", "callee": "set_signal", "must_contain": ["ctx.symm_barrier"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (Python host calling-convention / arity mismatch, not a GPU memory-cell race)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15))",
            "theorems": None,
            "launch": None,
            "notes": "Shared finding on K17/K18 (deduplicated across rows). Read from pinned T07 host and `common_ops.py` dispatcher (`T07/REPORT.md:16`).",
        },
        {
            "id": "N3",
            "kernel": "K19 kernel_gemm_rs_producer_persistent",
            "class": "source-read defect",
            "class_subtype": None,
            "reading": "N3 (RS:157 — 6-GPU documented launch assertion)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/reduce_scatter.py",
                "vendored_path": None,
            },
            "access_specs": [
                {
                    "mode": "manual",
                    "role": "Context assertion `assert max_M % world_size == 0` fails under default `M = 16384` on 6 GPUs (`16384 % 6 == 4`)",
                    "operation": "assert max_M % world_size == 0 (RS:157)",
                    "source_file": "python/triton_dist/kernels/nvidia/reduce_scatter.py",
                    "lines": [157, 157],
                    "snippet": "assert max_M % world_size == 0 (RS:157; called with M=16384 from T08:474,495)",
                },
            ],
            "cell": None,
            "cell_note": "n/a (Python host assertion failure on 6-GPU documented launch, not a GPU memory-cell race)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15); not run on 6 GPUs per owner decision cq Q7)",
            "theorems": None,
            "launch": None,
            "notes": "Original `reduce_scatter.py` is not vendored in this repository, so `RS:157` is explicitly marked `manual_source_citation`.",
        },
        {
            "id": "N7",
            "kernel": "D3 all_to_all_v_2d_inter_node_kernel",
            "class": "source-read defect",
            "class_subtype": None,
            "reading": "no reading (one CTA: first-hop data push only in the `pid != 0` arm)",
            "pin": {
                "repo": TRITON_DIST_REPO,
                "commit": TRITON_DIST_SHA,
                "upstream_path": "python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py",
                "vendored_path": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
            },
            "access_specs": [
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Branch on `pid == 0`: CTA 0 only exchanges metadata; the first-hop push and ADD are in its `else` (`pid != 0`) arm, `D3:203-231`",
                    "operation": "if pid == 0: (metadata exchange) else: (first-hop push loop over range(pid - 1, splits_per_node, num_pid - 1))",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "if_stmt", "must_contain": ["pid == 0"], "occurrence": 1},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "First-hop data push (in the `pid != 0` arm; with one CTA no rank issues it)",
                    "operation": "libshmem_device.putmem_nbi_block(transfer_buffer + ..., input + ..., ..., tgt_relay)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.putmem_nbi_block", "must_contain": ["transfer_buffer", "tgt_relay"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "`per_node_data_signal` ADD (in the `pid != 0` arm; with one CTA no rank issues it)",
                    "operation": "libshmem_device.signal_op(per_node_data_signal + node_id, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_relay)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.signal_op", "must_contain": ["per_node_data_signal + node_id", "NVSHMEM_SIGNAL_ADD"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Reader's wait threshold (`num_pid - 1 = 0` with one CTA)",
                    "operation": "num_push_pids = num_pid - 1",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "assign", "target": "num_push_pids", "must_contain": ["num_pid - 1"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Reader's wait (passes at once against 0)",
                    "operation": "while ld_acquire(remote_signal + src_node, 'sys') < num_push_pids",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "while_call", "must_contain": ["num_push_pids"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_ast",
                    "role": "Reader's get (reads `transfer_buffer` slots not written in this call)",
                    "operation": "libshmem_device.getmem_block(output + ..., transfer_buffer + ..., ..., tgt_transfer_rank)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_2d_inter_node_kernel",
                    "selector": {"kind": "call_stmt", "callee": "libshmem_device.getmem_block", "must_contain": ["transfer_buffer"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host default grid (no lower bound)",
                    "operation": "num_sms = min(ctx.ne, ctx.nsplits // 32)",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_offset_op",
                    "selector": {"kind": "assign", "target": "num_sms", "must_contain": ["ctx.nsplits // 32"]},
                },
                {
                    "mode": "python_ast",
                    "derivation": "python_host_ast",
                    "role": "Host grid (an explicit `grid_size` is not checked either; one CTA is admitted)",
                    "operation": "grid = (num_sms, ) if grid_size is None else (grid_size, )",
                    "py_file": "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py",
                    "py_scope": "all_to_all_v_offset_op",
                    "selector": {"kind": "assign", "target": "grid", "must_contain": ["grid_size"]},
                },
            ],
            "cell": None,
            "cell_note": "n/a (no Lean negative theorem; with one CTA the reader gets `transfer_buffer` slots not written in this call)",
            "schedule": None,
            "schedule_note": "n/a (no negative theorem — `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15); not run)",
            "theorems": None,
            "launch": None,
            "notes": (
                "With one CTA no rank sends the first-hop data push or its `per_node_data_signal` ADD (`D3:203-231`, only the "
                "`pid != 0` arm), so the reader's wait for `num_pid - 1 = 0` (`D3:278`, `D3:291`) passes at once and "
                "`getmem_block` (`D3:299-304`) reads `transfer_buffer` slots not written in this call; the host sets no grid "
                "lower bound (`D3:528-529`). Scope: the first-hop data push only (the metadata exchange still puts). Recorded "
                "in `TargetLedger.md` (#1770) under owner list 36's condition. Read from the source; not run."
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Record materialization & invariant checking
# ---------------------------------------------------------------------------


def _compute_access_line_source(accesses: list[dict[str, Any]]) -> str:
    derivs = {a["derivation"] for a in accesses}
    if derivs == {"typed_body_script"}:
        return "typed_body_script"
    if "typed_body_script" in derivs and derivs <= {"typed_body_script", "python_host_ast", "python_ast"}:
        return "typed_body_script+python_host_ast"
    if derivs == {"python_host_ast"}:
        return "python_host_ast"
    if derivs == {"python_ast"}:
        return "python_ast"
    if derivs == {"manual_source_citation"}:
        return "manual_source_read"
    return "+".join(sorted(derivs))


def parse_ledger_findings_summary(root: Path) -> dict[str, int]:
    """Parse the landed `Findings summary` table from `documents/TargetLedger.md`."""
    ledger_path = root / "documents/TargetLedger.md"
    if not ledger_path.is_file():
        raise FileNotFoundError(f"missing TargetLedger.md: {ledger_path}")
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    i = 0
    table_rows: list[list[str]] | None = None
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("| ---"):
            header = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip())[1:-1]]
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            if header[:2] == ["Finding class", "Count"]:
                table_rows = [
                    [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
                    for line in lines[i + 2 : j]
                ]
                break
            i = j
        else:
            i += 1
    if not table_rows:
        raise ValueError("documents/TargetLedger.md: missing `| Finding class | Count | ...` table")

    counts: dict[str, int] = {}
    for row in table_rows:
        if len(row) < 3:
            continue
        label = row[0].strip().strip("*").strip("`").strip()
        count_s = row[1].strip().strip("*")
        if label.lower() == "total":
            counts["total"] = int(count_s)
            m_bug = re.match(r"^(\d+)", row[2].strip().strip("*"))
            if not m_bug:
                raise ValueError(f"documents/TargetLedger.md: cannot parse paper bug table count from {row[2]!r}")
            counts["paper_bug_table"] = int(m_bug.group(1))
        else:
            counts[label] = int(count_s)

    for cls in VALID_CLASSES:
        if cls not in counts:
            raise ValueError(f"documents/TargetLedger.md: Findings summary missing class {cls!r}")
    for key in ("total", "paper_bug_table"):
        if key not in counts:
            raise ValueError(f"documents/TargetLedger.md: Findings summary missing Total/{key}")
    counts["signed_classes_total"] = sum(counts[c] for c in SIGNED_CLASSES)
    counts["pending_owner"] = sum(counts[c] for c in PROPOSED_CLASSES)
    return counts


def check_ledger_counts(root: Path, summary: dict[str, Any]) -> None:
    """Cross-check finding-record summary counts against `documents/TargetLedger.md`."""
    ledger = parse_ledger_findings_summary(root)
    mismatches: list[str] = []
    for cls in VALID_CLASSES:
        if summary["by_class"][cls] != ledger[cls]:
            mismatches.append(f"{cls!r}: records={summary['by_class'][cls]} vs TargetLedger={ledger[cls]}")
    for key in ("total", "signed_classes_total", "pending_owner", "paper_bug_table"):
        if summary[key] != ledger[key]:
            mismatches.append(f"{key}: records={summary[key]} vs TargetLedger={ledger[key]}")
    if mismatches:
        raise ValueError(
            "Finding record counts disagree with documents/TargetLedger.md Findings summary: "
            + "; ".join(mismatches)
        )


# Most Findings entries use descriptions, not literal record IDs. Identify each
# independently of its row and position, then compare to the generated records.
# Include the ID where the ledger names one, so deleting just that ID also fails.
FINDING_ANCHORS = {
    "F01": "signal and queue races",
    "F02": "dispatch bound self-overlap",
    "N1": "N1 host `(1,)` signal buffer",
    "N5": "N5 under-threaded waiting CTA",
    "F04": "scale mask lacks row bound",
    "F05": "host `n`-word allocation out of bounds",
    "F06": "missing trailing barrier",
    "F07": "GPU release-only counters",
    "F08": "stale flag on reuse",
    "F09": "missing grid barrier",
    "F10": "release-only producer counter",
    "F11": "K-tail masked load",
    "F14": "default NBI put, fence",
    "F15": "`ONLINE_QUANT_FP8` signal before fence",
    "F16": "thread-0 release without",
    "F17": "`dl.wait` acquire on NVSHMEM-written word",
    "F18": "host `set_signal` without documented release",
    "F19": "cross-engine remote visibility",
    "F20": "original publication",
    "F21": "original ring driver wait",
    "F23": "NBI get without `quiet`",
    "F24": "NBI put, fence, `signal_op` then pull",
    "F25": "`ld_acquire` on NVSHMEM-written `per_node_data_signal`",
    "F26": "internode-logical-rs06-001",
    "F27": "t08-path-001",
    "F28": "plain `D3:139` `tl.store` flag zeroing",
    "F29": "`ld_acquire` wait on `exchange_meta_signal`",
    "F30": "mixed-fabric third-rank visibility",
    "N2": "(N2): host publication",
    "N3": "(N3): documented launch",
    "N6": "`ONLINE_QUANT_FP8` loop assumes",
    "N7": "one CTA no rank sends the first-hop data push",
    "F31": "oneShotMultimem_missing_preBarrier_dataRace",
    "F32": "twoShot_overlap_dataRace",
    "F33": "doubleTree_ownRank_dataRace",
    "F34": "`DD:70` `T.barrier_blocks` exit has no acquire",
}


def _record_ledger_rows(kernel_label: str) -> list[str]:
    m = re.match(r"^([KDL]\d+(?:/[KDL]\d+)*)\b", kernel_label)
    if m:
        return m.group(1).split("/")
    return [kernel_label.split(" (", 1)[0]]


def check_ledger_rows(root: Path, records: list[dict[str, Any]]) -> None:
    """Compare (row, finding ID, class) in both directions, including shared rows."""
    expected = Counter(
        (row, record["id"], record["class"])
        for record in records
        for row in _record_ledger_rows(record["kernel"])
    )
    lines = (root / "documents/TargetLedger.md").read_text(encoding="utf-8").splitlines()
    entries = {}
    aliases = {}
    for _, header, body in ledger.tables(lines):
        if header[:3] != ["Kernel", "Source", "Result"]:
            continue
        column = header.index("Findings")
        for cells in body:
            row_id = re.match(r"^[KDL]\d+\b", cells[0])
            row = row_id[0] if row_id else cells[0]
            if row in entries or row in aliases or column >= len(cells):
                raise ValueError(f"TargetLedger.md: duplicate row or missing Findings cell for {row}")
            cell = cells[column]
            classes, alias, errors = ledger.parse_findings_cell(cell, VALID_CLASSES)
            if errors:
                raise ValueError(f"TargetLedger.md {row}: {errors}")
            if alias:
                aliases[row] = alias
                continue
            entries[row] = []
            if not classes:
                continue
            parts, _ = ledger._split_top_level_semicolons(cell)
            for part, cls in zip(parts, classes, strict=True):
                matches = [key for key, anchor in FINDING_ANCHORS.items() if anchor in part]
                cited = re.findall(r"\b[FN]\d+\b", part)
                if len(matches) != 1 or (cited and cited != matches):
                    raise ValueError(f"TargetLedger.md {row}: cannot identify finding uniquely: {part}")
                entries[row].append((matches[0], cls))

    for row, alias in aliases.items():
        if alias in aliases or not entries.get(alias):
            raise ValueError(f"TargetLedger.md {row}: no findings to share from {alias}")
        entries[row] = entries[alias]
    actual = Counter((row, key, cls) for row, findings in entries.items() for key, cls in findings)
    if actual != expected:
        raise ValueError(
            f"TargetLedger.md Findings mismatch: missing citations {list((expected - actual).elements())}, "
            f"unmatched citations {list((actual - expected).elements())}"
        )


def generate_records(root: Path = ROOT, specs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run full mechanical extraction and Lean verification for all 32 findings."""
    use_default_specs = specs is None
    if specs is None:
        specs = build_finding_specs()
    frozen_names = load_frozen_statements(root)
    records: list[dict[str, Any]] = []

    for spec in specs:
        pin = dict(spec["pin"])
        # Cross-check pin against vendored attribution when vendored_path is present
        if pin["vendored_path"] is not None:
            attr = parse_source_attribution(root, pin["vendored_path"])
            if (attr.repo, attr.commit, attr.upstream_path) != (
                pin["repo"],
                pin["commit"],
                pin["upstream_path"],
            ):
                raise ValueError(
                    f"{spec['id']}: pin mismatch against {pin['vendored_path']} attribution: "
                    f"{(attr.repo, attr.commit, attr.upstream_path)} != {(pin['repo'], pin['commit'], pin['upstream_path'])}"
                )

        accesses: list[dict[str, Any]] = []
        for acc_spec in spec["access_specs"]:
            mode = acc_spec["mode"]
            if mode == "typed_body":
                mapped = map_typed_body_access_to_python(
                    root=root,
                    lean_rel=acc_spec["lean_file"],
                    def_name=acc_spec["def_name"],
                    typed_selector=acc_spec["selector"],
                    vendored_py_rel=acc_spec["py_file"],
                    py_scope=acc_spec["py_scope"],
                    py_match_occurrence=acc_spec.get("py_match_occurrence"),
                )
                mapped["role"] = acc_spec["role"]
                mapped["operation"] = acc_spec["operation"]
                accesses.append(mapped)
            elif mode == "python_ast":
                mapped = extract_python_ast_site(
                    root=root,
                    vendored_py_rel=acc_spec["py_file"],
                    py_scope=acc_spec["py_scope"],
                    selector=acc_spec["selector"],
                    derivation=acc_spec.get("derivation", "python_host_ast"),
                )
                mapped["role"] = acc_spec["role"]
                mapped["operation"] = acc_spec["operation"]
                accesses.append(mapped)
            elif mode == "manual":
                lo, hi = acc_spec["lines"]
                accesses.append(
                    {
                        "role": acc_spec["role"],
                        "operation": acc_spec["operation"],
                        "source_file": acc_spec["source_file"],
                        "vendored_file": None,
                        "lines": [lo, hi],
                        "line_display": f"{lo}" if lo == hi else f"{lo}-{hi}",
                        "snippet": acc_spec["snippet"],
                        "typed_body": None,
                        "derivation": "manual_source_citation",
                    }
                )
            else:
                raise ValueError(f"{spec['id']}: unknown access mode {mode!r}")

        theorems_spec = spec["theorems"]
        has_neg = theorems_spec is not None and len(theorems_spec) > 0
        if has_neg:
            verified_theorems = [
                verify_lean_decl(root, fpath, name, qname, ("theorem", "lemma"), frozen_names=frozen_names)
                for (name, qname, fpath) in theorems_spec
            ]
            launch_spec = spec["launch"]
            if not launch_spec:
                raise ValueError(f"{spec['id']}: has negative theorem(s) but missing launch spec")
            launch_decl = verify_lean_decl(
                root,
                launch_spec["file"],
                launch_spec["name"],
                launch_spec["qualified_name"],
                ("def", "abbrev"),
            )
            verified_launch: dict[str, Any] | None = {
                "name": launch_decl["name"],
                "qualified_name": launch_decl["qualified_name"],
                "kind": launch_decl["kind"],
                "file": launch_decl["file"],
                "parameters": launch_spec["parameters"],
            }
        else:
            verified_theorems = None
            verified_launch = None

        class_status = "signed" if spec["class"] in SIGNED_CLASSES else "pending owner"
        record = {
            "id": spec["id"],
            "kernel": spec["kernel"],
            "class": spec["class"],
            "class_status": class_status,
            "class_subtype": spec["class_subtype"],
            "reading": spec["reading"],
            "has_negative_theorem": has_neg,
            "access_line_source": _compute_access_line_source(accesses),
            "pin": {
                "repo": pin["repo"],
                "commit": pin["commit"],
                "upstream_path": pin["upstream_path"],
                "vendored_path": pin["vendored_path"],
                "display": f"{pin['repo']}@{pin['commit']} {pin['upstream_path']}",
            },
            "conflicting_accesses": accesses,
            "cell": spec["cell"],
            "cell_note": spec["cell_note"],
            "schedule": spec["schedule"],
            "schedule_note": spec["schedule_note"],
            "theorem_name": verified_theorems,
            "launch": verified_launch,
            "notes": spec["notes"],
        }
        records.append(record)

    payload = {
        "schema_version": "1.0",
        "issue": "#1708 (DL-58)",
        "classification_source": (
            "#1709 (DL-60) — signed 3-class wording (PR #1737, TargetLedger.md:20-26) "
            "+ T03 N1/N5 1b counterexamples (PR #1742) "
            f"+ 4th class `source-read defect` ({SOURCE_READ_DEFECT_QUALIFIER}, PR #1743/#1765/#1770)"
        ),
        "summary": _build_summary(records),
        "records": records,
    }
    validate_payload(payload)
    if use_default_specs:
        check_ledger_counts(root, payload["summary"])
    return payload


def _build_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_class = {c: 0 for c in VALID_CLASSES}
    by_subtype = {"1a": 0, "1b": 0}
    by_source: dict[str, int] = {}
    with_thm = 0
    without_thm = 0
    for r in records:
        by_class[r["class"]] += 1
        if r["class_subtype"] in by_subtype:
            by_subtype[r["class_subtype"]] += 1
        src = r["access_line_source"]
        by_source[src] = by_source.get(src, 0) + 1
        if r["has_negative_theorem"]:
            with_thm += 1
        else:
            without_thm += 1
    signed_total = sum(by_class[c] for c in SIGNED_CLASSES)
    pending_owner = sum(by_class[c] for c in PROPOSED_CLASSES)
    return {
        "total": len(records),
        "signed_classes_total": signed_total,
        "pending_owner": pending_owner,
        "by_class": by_class,
        "model_counterexample_subtypes": by_subtype,
        "with_negative_theorem": with_thm,
        "without_negative_theorem": without_thm,
        "paper_bug_table": by_class["model counterexample"] + by_class["observed failure"],
        "by_access_line_source": dict(sorted(by_source.items())),
    }


def validate_payload(payload: dict[str, Any]) -> None:
    """Enforce #1708 and #1709 schema, count, and provenance invariants."""
    records = payload["records"]
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate finding IDs in payload")

    summary = payload["summary"]
    if summary["total"] != EXPECTED_COUNTS["total"]:
        raise ValueError(f"expected {EXPECTED_COUNTS['total']} findings, got {summary['total']}")
    if summary.get("signed_classes_total") != EXPECTED_COUNTS["signed_classes_total"]:
        raise ValueError(
            f"expected signed_classes_total={EXPECTED_COUNTS['signed_classes_total']}, "
            f"got {summary.get('signed_classes_total')}"
        )
    if summary.get("pending_owner") != EXPECTED_COUNTS["pending_owner"]:
        raise ValueError(
            f"expected pending_owner={EXPECTED_COUNTS['pending_owner']}, "
            f"got {summary.get('pending_owner')}"
        )
    if summary["signed_classes_total"] + summary["pending_owner"] != summary["total"]:
        raise ValueError("signed_classes_total + pending_owner must equal total")
    for cls in VALID_CLASSES:
        if summary["by_class"][cls] != EXPECTED_COUNTS[cls]:
            raise ValueError(f"class {cls!r}: expected {EXPECTED_COUNTS[cls]}, got {summary['by_class'][cls]}")
    if summary["with_negative_theorem"] != EXPECTED_COUNTS["with_negative_theorem"]:
        raise ValueError(
            f"expected {EXPECTED_COUNTS['with_negative_theorem']} findings with negative theorem, "
            f"got {summary['with_negative_theorem']}"
        )
    if summary["without_negative_theorem"] != EXPECTED_COUNTS["without_negative_theorem"]:
        raise ValueError(
            f"expected {EXPECTED_COUNTS['without_negative_theorem']} findings without negative theorem, "
            f"got {summary['without_negative_theorem']}"
        )
    if summary["paper_bug_table"] != EXPECTED_COUNTS["paper_bug_table"]:
        raise ValueError(
            f"expected paper_bug_table={EXPECTED_COUNTS['paper_bug_table']}, got {summary['paper_bug_table']}"
        )

    required_keys = {
        "id",
        "kernel",
        "class",
        "class_status",
        "class_subtype",
        "reading",
        "has_negative_theorem",
        "access_line_source",
        "pin",
        "conflicting_accesses",
        "cell",
        "cell_note",
        "schedule",
        "schedule_note",
        "theorem_name",
        "launch",
        "notes",
    }
    for r in records:
        missing = required_keys - set(r.keys())
        if missing:
            raise ValueError(f"{r['id']}: missing required fields {sorted(missing)}")
        if r["class"] not in VALID_CLASSES:
            raise ValueError(f"{r['id']}: unknown class {r['class']!r}")
        expected_status = "signed" if r["class"] in SIGNED_CLASSES else "pending owner"
        if r["class_status"] != expected_status:
            raise ValueError(
                f"{r['id']}: class {r['class']!r} must have class_status={expected_status!r}, "
                f"got {r['class_status']!r}"
            )
        if not r["conflicting_accesses"]:
            raise ValueError(f"{r['id']}: empty conflicting_accesses")
        for acc in r["conflicting_accesses"]:
            tb = acc.get("typed_body")
            if tb is not None:
                if "lean_def_line" in tb or "lean_stmt_line" in tb:
                    raise ValueError(f"{r['id']}: volatile Lean line numbers must not appear in typed_body")
                for k in ("def_name", "lean_file", "statement"):
                    if not tb.get(k):
                        raise ValueError(f"{r['id']}: typed_body missing required anchor field {k!r}")
        if r["class"] == "model counterexample":
            if not r["has_negative_theorem"]:
                raise ValueError(f"{r['id']}: model counterexample must have has_negative_theorem=True")
            if r["class_subtype"] not in ("1a", "1b"):
                raise ValueError(f"{r['id']}: model counterexample must specify class_subtype 1a or 1b")
            if not r["theorem_name"] or not r["launch"] or not r["schedule"] or not r["cell"]:
                raise ValueError(f"{r['id']}: model counterexample missing theorem_name/launch/schedule/cell")
            for thm in r["theorem_name"]:
                if "line" in thm:
                    raise ValueError(f"{r['id']}: volatile Lean line number must not appear in theorem_name")
                for k in ("name", "qualified_name", "kind", "file"):
                    if not thm.get(k):
                        raise ValueError(f"{r['id']}: theorem entry missing required anchor field {k!r}")
            if "line" in r["launch"]:
                raise ValueError(f"{r['id']}: volatile Lean line number must not appear in launch")
            for k in ("name", "qualified_name", "kind", "file"):
                if not r["launch"].get(k):
                    raise ValueError(f"{r['id']}: launch entry missing required anchor field {k!r}")
            if r["class_subtype"] == "1a":
                if not any(a["derivation"] == "typed_body_script" for a in r["conflicting_accesses"]):
                    raise ValueError(
                        f"{r['id']}: 1a model counterexample must have at least one typed_body_script access-to-line mapping"
                    )
            else:
                if not any(a["derivation"] in ("typed_body_script", "python_ast") for a in r["conflicting_accesses"]):
                    raise ValueError(
                        f"{r['id']}: 1b model counterexample must have at least one mechanical (typed_body_script or python_ast) access-to-line mapping"
                    )
        elif r["class"] == "observed failure" and r["has_negative_theorem"]:
            # Under #1709, a finding with both an observed GPU failure and merged Lean
            # negative theorem(s) takes the strongest class (`observed failure`) while
            # retaining its verified theorem, launch, schedule, cell, and AST anchors.
            if r["class_subtype"] is not None:
                raise ValueError(f"{r['id']}: observed failure must have class_subtype=None")
            if not r["theorem_name"] or not r["launch"] or not r["schedule"] or not r["cell"]:
                raise ValueError(f"{r['id']}: observed failure with negative theorem missing theorem_name/launch/schedule/cell")
            for thm in r["theorem_name"]:
                if "line" in thm:
                    raise ValueError(f"{r['id']}: volatile Lean line number must not appear in theorem_name")
                for k in ("name", "qualified_name", "kind", "file"):
                    if not thm.get(k):
                        raise ValueError(f"{r['id']}: theorem entry missing required anchor field {k!r}")
            if "line" in r["launch"]:
                raise ValueError(f"{r['id']}: volatile Lean line number must not appear in launch")
            for k in ("name", "qualified_name", "kind", "file"):
                if not r["launch"].get(k):
                    raise ValueError(f"{r['id']}: launch entry missing required anchor field {k!r}")
            if not any(a["derivation"] in ("typed_body_script", "python_ast") for a in r["conflicting_accesses"]):
                raise ValueError(
                    f"{r['id']}: observed failure with negative theorem must have at least one mechanical access-to-line mapping"
                )
        else:
            if r["has_negative_theorem"]:
                raise ValueError(f"{r['id']}: non-counterexample must have has_negative_theorem=False")
            if r["theorem_name"] is not None or r["launch"] is not None or r["schedule"] is not None:
                raise ValueError(f"{r['id']}: finding without theorem must have null theorem_name/launch/schedule")


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------


def render_json(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _code_span(text: str) -> str:
    """Safely wrap arbitrary text in a Markdown inline code span (handles embedded backticks)."""
    runs = [len(m.group(0)) for m in re.finditer(r"`+", text)]
    fence = "`" * (max(runs, default=0) + 1)
    if text.startswith("`") or text.endswith("`") or text.startswith(" ") or text.endswith(" "):
        return f"{fence} {text} {fence}"
    return f"{fence}{text}{fence}"


def _rel_link_from_dist(path_from_root: str) -> str:
    return f"../../{path_from_root}"


def _format_class_badge(r: dict[str, Any]) -> str:
    if r["class_subtype"]:
        return f"`{r['class']}` ({r['class_subtype']}; {r['reading']})"
    if r["class_status"] == "pending owner":
        return f"`{r['class']}` ({PENDING_OWNER_QUALIFIER}; {r['reading']})"
    return f"`{r['class']}` ({r['reading']})"


def render_markdown(payload: dict[str, Any]) -> bytes:
    summary = payload["summary"]
    records = payload["records"]
    lines: list[str] = []

    lines.append("# Unified Finding Records (DL-58)")
    lines.append("")
    lines.append("<!-- GENERATED FILE — do not edit by hand. Regenerate with: python3 scripts/gen_finding_records.py --generate -->")
    lines.append("")
    lines.append(
        "**Ticket:** [#1708](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1708) (`[limits DL-58]`) · "
        "**Machine-readable source:** [`finding_records.json`](finding_records.json) · "
        "**Generator:** [`scripts/gen_finding_records.py`](../../scripts/gen_finding_records.py)"
    )
    lines.append("")
    lines.append(
        f"This document is the single unified finding-record catalogue covering **{summary['total']}** counted findings from "
        f"[#1709](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1709) (`DL-60`): **{summary['signed_classes_total']}** findings "
        "in the four signed classes in [`TargetLedger.md`](../TargetLedger.md) (`model counterexample`, `undocumented reliance`, "
        f"`observed failure`, signed through PR #1737; `source-read defect`, {SOURCE_READ_DEFECT_QUALIFIER}) and "
        f"**{summary['pending_owner']}** pending owner. "
        "Every record carries the same schema (`id`, `kernel`, `class`, `class_status`, `pin`, `conflicting_accesses`, "
        "`cell`, `schedule`, `theorem_name`, `launch`, `has_negative_theorem`, and `access_line_source`)."
    )
    lines.append("")
    obs_with_thm = [r["id"] for r in records if r["class"] == "observed failure" and r["has_negative_theorem"]]
    obs_without_thm = [r["id"] for r in records if r["class"] == "observed failure" and not r["has_negative_theorem"]]
    obs_with_thm_clause = (
        f", plus {len(obs_with_thm)} `observed failure` also backed by merged Lean negative theorem(s): {', '.join(obs_with_thm)}"
        if obs_with_thm
        else ""
    )
    lines.append(
        f"- For all **{summary['with_negative_theorem']}** findings with a merged Lean negative theorem "
        f"({summary['by_class']['model counterexample']} `model counterexample`, classes `1a` and `1b`{obs_with_thm_clause}), "
        "pinned source lines are derived mechanically by `scripts/gen_finding_records.py` (zero hardcoded source line numbers): "
        "for all `1a` findings, `F04`, and `1b` findings with a compiled typed body, device-side statement-to-pinned-line maps are derived from "
        "the selected statement in the Lean typed `triton { ... }` body matched structurally via Python AST against the vendored "
        "pinned upstream source file; companion host-level sites outside `@triton.jit` kernels (`N1`, `F05`, `F08`) are mapped from "
        "the vendored Python host AST (`python_host_ast`), and `F28` (D3 `.plainZero`, where the front end currently refuses the full D3 entry) "
        "plus `F31`, `F32`, `F33` (nanoGPT DDP gradient allreduce Q2(b)-excluded methods) "
        "are mapped from the vendored pinned Python AST (`python_ast`)."
    )
    lines.append(
        f"- All **{summary['without_negative_theorem']}** findings without a merged negative theorem (`undocumented reliance`, `observed failure` without a negative theorem, and "
        f"`source-read defect` ({SOURCE_READ_DEFECT_QUALIFIER})) "
        "are explicitly marked `has_negative_theorem: false` with `theorem_name: none — no negative theorem`, `launch: n/a`, and `schedule: n/a`. "
        "Where the pinned file is vendored in this repository, source lines are still derived from its Python AST (or typed body); "
        "where the pinned file is unvendored (`reduce_scatter.py`; TileScale `intranode/dispatch.py`), lines are explicitly marked `manual_source_citation`."
    )
    lines.append(
        "- Every cited Lean theorem, launch, and typed-body `def` is located live by content anchor (exact qualified namespace "
        "+ declaration kind, or unique typed-body `def_name` + AST-matched statement) in its cited `.lean` file, and signed "
        "status is read directly from [`FrozenStatements.tsv`](FrozenStatements.tsv). Volatile `.lean` line numbers are omitted "
        "from committed artifacts so unrelated edits in cited `.lean` files do not churn the gate."
    )
    lines.append("")
    lines.append("## What this catalogue does not establish")
    lines.append("")
    lines.append(
        "- **Hand-written selectors, cells, and schedules:** The `selector` naming which typed-body statement is a conflicting "
        "access, the `cell`, and the `schedule` are hand-written per finding in `scripts/gen_finding_records.py`; the script "
        "derives only the statement-to-pinned-line map."
    )
    lines.append(
        "- **Unchecked theorem statements:** Cited Lean theorem and launch names are verified to exist uniquely under their "
        "declared namespaces, but their theorem statements are not parsed or checked against the selected accesses, cell, or schedule."
    )
    lines.append(
        "- **No mechanical link for `1b` findings:** For `1b` findings (`N1`, `N5`, `F05`, `F06`, `F28`, `F07`, `F08`, `F11`, `F31`, `F32`, `F33`), "
        "the theorem holds on a hand-written model rather than a front-end compiled launch: for `N1`, `N5`, `F05`, `F06`, `F07`, "
        "`F08`, `F11` (where `F11` uses the transcribed fixed consumer), the typed body is a front-end object with no mechanical "
        "link between the hand-written model and the typed body; for `F28` (D3 `.plainZero`, where the front end refuses "
        "`SourceCases.lean.in` at `Profiler.create`, `#1476`) and `F31`/`F32`/`F33` (nanoGPT DDP gradient allreduce "
        "Q2(b)-excluded methods), no compiled Lean typed body of the pinned entry exists yet, so their pinned "
        "source lines come from the vendored Python AST with no mechanical link to the hand-written model."
    )
    lines.append(
        "- **No automatic localisation:** Localisation from a refuting run or failed proof to a source line is not automatic."
    )
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        f"Totals: **{summary['signed_classes_total']}** findings in signed classes (`model counterexample`, "
        f"`undocumented reliance`, `observed failure`, `source-read defect` ({SOURCE_READ_DEFECT_QUALIFIER})) plus "
        f"**{summary['pending_owner']}** pending owner = **{summary['total']}**."
    )
    lines.append("")
    lines.append("| DL-60 class | Class status | Count | Negative theorem? | In paper bug table? |")
    lines.append("| --- | --- | ---: | --- | --- |")
    lines.append(
        f"| `model counterexample` (`1a`: {summary['model_counterexample_subtypes']['1a']}, `1b`: {summary['model_counterexample_subtypes']['1b']}) "
        f"| signed | {summary['by_class']['model counterexample']} | yes (all {summary['by_class']['model counterexample']}) | yes |"
    )
    lines.append(f"| `undocumented reliance` | signed | {summary['by_class']['undocumented reliance']} | no | no (listed separately) |")
    if obs_with_thm:
        obs_neg_col = f"{len(obs_with_thm)} of {summary['by_class']['observed failure']} ({', '.join(obs_with_thm)}; {', '.join(obs_without_thm)} have none)"
    else:
        obs_neg_col = "no"
    lines.append(f"| `observed failure` | signed | {summary['by_class']['observed failure']} | {obs_neg_col} | yes |")
    srd_ids = ", ".join(r["id"] for r in records if r["class"] == "source-read defect")
    lines.append(
        f"| `source-read defect` ({SOURCE_READ_DEFECT_QUALIFIER}; {srd_ids}) "
        f"| signed | {summary['by_class']['source-read defect']} | no (on `main`) | no (unless upgraded) |"
    )
    lines.append(
        f"| **Total** | **{summary['signed_classes_total']} signed + {summary['pending_owner']} pending owner = {summary['total']}** "
        f"| **{summary['total']}** | **{summary['with_negative_theorem']} with / {summary['without_negative_theorem']} without** "
        f"| **{summary['paper_bug_table']} in bug table** |"
    )
    lines.append("")
    lines.append("### Access-to-line derivation breakdown")
    lines.append("")
    lines.append("| `access_line_source` | Findings | Meaning |")
    lines.append("| --- | ---: | --- |")
    source_meanings = {
        "typed_body_script": "All listed accesses extracted mechanically from Lean typed `triton { ... }` body -> pinned Python AST",
        "typed_body_script+python_host_ast": "Device accesses extracted from Lean typed body -> Python AST; host/auxiliary sites extracted from vendored Python AST",
        "python_ast": "Kernel sites extracted mechanically from vendored pinned Python AST (no compiled Lean typed body of the pinned entry)",
        "python_ast+python_host_ast": "Kernel and host sites extracted mechanically from vendored pinned Python AST (no negative theorem)",
        "python_host_ast": "Host-level sites extracted mechanically from vendored pinned Python AST (no negative theorem)",
        "manual_source_read": "External/unvendored upstream source file cited manually from ledger/report (`reduce_scatter.py`; TileScale `intranode/dispatch.py`)",
    }
    for src, cnt in summary["by_access_line_source"].items():
        lines.append(f"| `{src}` | {cnt} | {source_meanings.get(src, src)} |")
    lines.append("")
    lines.append(f"## Index of all {summary['total']} findings")
    lines.append("")
    lines.append("| ID | Kernel | Class | Negative theorem | Access-line source | Primary theorem(s) |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in records:
        anchor = r["id"].lower()
        neg_str = "yes" if r["has_negative_theorem"] else "no"
        if r["theorem_name"]:
            thm_str = ", ".join(f"`{t['name']}`" for t in r["theorem_name"][:2])
            if len(r["theorem_name"]) > 2:
                thm_str += f" (+{len(r['theorem_name']) - 2})"
        else:
            thm_str = "none — no negative theorem"
        lines.append(
            f"| [{r['id']}](#{anchor}) | {r['kernel']} | {_format_class_badge(r)} | {neg_str} | `{r['access_line_source']}` | {thm_str} |"
        )
    lines.append("")
    lines.append(
        "F22 (K25/K26 `volatile` offset loads) was withdrawn on #1798 (owner list 40 item 7) "
        "and retained as [ML2](ModelLimitations.md#ml2-volatile-offset-loads-in-k25-and-k26). Identifiers are never reused."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Detailed finding records")
    lines.append("")

    for r in records:
        lines.append(f"### {r['id']}")
        lines.append("")
        lines.append(f"- **Kernel:** {r['kernel']}")
        lines.append(f"- **Class:** {_format_class_badge(r)}")
        if r["class_status"] == "pending owner":
            lines.append(f"- **Class status:** `{r['class_status']}` ({PENDING_OWNER_QUALIFIER})")
        else:
            lines.append(f"- **Class status:** `{r['class_status']}`")
        lines.append(f"- **Has negative theorem:** `{str(r['has_negative_theorem']).lower()}`")
        lines.append(f"- **Access-line source:** `{r['access_line_source']}`")
        pin = r["pin"]
        if pin["vendored_path"]:
            lines.append(
                f"- **Pin:** `{pin['repo']}@{pin['commit']}` · `{pin['upstream_path']}` "
                f"(vendored: [`{pin['vendored_path']}`]({_rel_link_from_dist(pin['vendored_path'])}))"
            )
        else:
            lines.append(
                f"- **Pin:** `{pin['repo']}@{pin['commit']}` · `{pin['upstream_path']}` (external, not vendored in this repo)"
            )
        lines.append("- **Conflicting accesses / defect sites:**")
        for acc in r["conflicting_accesses"]:
            tb = acc["typed_body"]
            if tb is not None:
                tb_str = (
                    f" · typed body [`{tb['def_name']}`]({_rel_link_from_dist(tb['lean_file'])}) "
                    f"(`{tb['lean_file']}`)"
                )
            else:
                tb_str = ""
            lines.append(
                f"  - **{acc['role']}** — `{acc['source_file']}:{acc['line_display']}` "
                f"[`{acc['derivation']}`{tb_str}]: {_code_span(acc['operation'])}"
            )
            lines.append(f"    - Source: {_code_span(acc['snippet'])}")
        if r["cell"] is not None:
            cell_line = f"- **Cell:** {_code_span(r['cell'])}"
            if r["cell_note"]:
                cell_line += f" ({r['cell_note']})"
            lines.append(cell_line)
        else:
            lines.append(f"- **Cell:** `null` — {r['cell_note']}")
        if r["schedule"] is not None:
            lines.append(f"- **Schedule:** {r['schedule']}")
        else:
            lines.append(f"- **Schedule:** `null` — {r['schedule_note']}")
        if r["theorem_name"] is not None:
            lines.append("- **Lean theorem(s):**")
            for thm in r["theorem_name"]:
                signed_tag = "signed in `FrozenStatements.tsv`" if thm["signed"] else "gate-checked, unsigned"
                lines.append(
                    f"  - [`{thm['qualified_name']}`]({_rel_link_from_dist(thm['file'])}) "
                    f"(`{thm['kind']}` in `{thm['file']}`, {signed_tag})"
                )
        else:
            lines.append("- **Lean theorem(s):** `none — no negative theorem`")
        if r["launch"] is not None:
            ln = r["launch"]
            lines.append(
                f"- **Launch:** [`{ln['qualified_name']}`]({_rel_link_from_dist(ln['file'])}) "
                f"(`{ln['kind']}` in `{ln['file']}`) — {ln['parameters']}"
            )
        else:
            lines.append("- **Launch:** `n/a (no Lean launch — no negative theorem)`")
        if r["notes"]:
            lines.append(f"- **Notes:** {r['notes']}")
        lines.append("")

    return ("\n".join(lines).rstrip() + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or check unified finding records (#1708, DL-58).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true", help="write documents/dist/finding_records.json and FindingRecords.md")
    mode.add_argument("--check", action="store_true", help="verify invariants and byte-for-byte freshness of generated artifacts")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root directory (default: repo containing this script)")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    json_out = root / "documents/dist/finding_records.json"
    md_out = root / "documents/dist/FindingRecords.md"

    payload = generate_records(root)
    expected_json = render_json(payload)
    expected_md = render_markdown(payload)

    if args.generate:
        json_out.write_bytes(expected_json)
        md_out.write_bytes(expected_md)
        s = payload["summary"]
        print(
            f"wrote {json_out.relative_to(root)} and {md_out.relative_to(root)}: "
            f"{s['total']} findings ({s['signed_classes_total']} signed + {s['pending_owner']} pending owner; "
            f"{s['with_negative_theorem']} with negative theorem, {s['without_negative_theorem']} without)"
        )
        return 0

    try:
        check_ledger_rows(root, payload["records"])
    except ValueError as error:
        raise SystemExit(str(error)) from error

    stale: list[str] = []
    for path, expected in ((json_out, expected_json), (md_out, expected_md)):
        if not path.is_file() or path.read_bytes() != expected:
            stale.append(str(path.relative_to(root)))
    if stale:
        raise SystemExit(
            "Finding record artifacts are missing or stale: "
            + ", ".join(stale)
            + ". Run: python3 scripts/gen_finding_records.py --generate"
        )
    s = payload["summary"]
    print(
        f"OK: {s['total']} finding records verified "
        f"({s['signed_classes_total']} signed + {s['pending_owner']} pending owner; "
        f"{s['with_negative_theorem']} with negative theorem / typed-body AST map, "
        f"{s['without_negative_theorem']} marked without theorem; "
        f"{json_out.relative_to(root)} and {md_out.relative_to(root)} up to date)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
