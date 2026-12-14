#!/usr/bin/env python3
"""Reject non-representable concrete numeric values in bf16/fp16/fp32/fp8 cells (#1693, FP-07).

Distributed-kernel theorems in VeriTile-2 track mathematical values over exact reals
under dtype-erased S3 semantics. Concrete client and benchmark fixtures whose cells
declare a floating-point dtype (`bf16`, `fp16`, `fp32`, `fp8_e4m3`, `fp8_e5m2`) must
use values that are exactly representable in that declared IEEE-754 / OCP FP8 format,
so that no concrete readback asserts a value the declared storage dtype cannot hold
(for example `626` or `634` in `bf16`, `261` in `bf16`, or `3575` in `fp16`).

This script scans Lean files under `tests/lean/dist/`, `bench/dist/`,
`tests/lean/equiv/`, and `bench/equiv/`, extracts concrete numeric literals stored
in or read back from typed floating-point cells (including inline `.of .<dtype>`,
`MemCell.of .<dtype>`, `.readAs .<dtype> = some (some ...)`, `<dtype>Cell`,
`<dtype>Val (...) = ...`, `FP.Value.toRat? = some ...`, conditional branches, and
same-file lookup tables such as `def expectedOut`), and checks exact representability
via rational arithmetic (`fractions.Fraction`).

shortcut: this checker inspects literal cell values and same-file tables only; computed
readbacks (such as `gemmSum ...`) and intermediate partial sums are checked by hand,
not by this checker.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SCAN_DIRS = (
    "tests/lean/dist",
    "bench/dist",
    "tests/lean/equiv",
    "bench/equiv",
)

# (exp_bits, mant_bits, has_inf_nan, max_finite_override)
DTYPE_SPECS: dict[str, tuple[int, int, bool, Fraction | None]] = {
    "bf16": (8, 7, True, None),
    "bfloat16": (8, 7, True, None),
    "fp16": (5, 10, True, None),
    "f16": (5, 10, True, None),
    "float16": (5, 10, True, None),
    "fp32": (8, 23, True, None),
    "f32": (8, 23, True, None),
    "float32": (8, 23, True, None),
    # OCP FP8 E4M3FN: bias 7, no infinity, S.1111.111 is NaN, max finite = 1.75 * 2^8 = 448.
    "fp8_e4m3": (4, 3, False, Fraction(448)),
    "fp8e4m3": (4, 3, False, Fraction(448)),
    "fp8_e4m3fn": (4, 3, False, Fraction(448)),
    "e4m3": (4, 3, False, Fraction(448)),
    # OCP / IEEE FP8 E5M2: bias 15, IEEE Inf/NaN, max finite = 1.75 * 2^15 = 57344.
    "fp8_e5m2": (5, 2, True, None),
    "fp8e5m2": (5, 2, True, None),
    "e5m2": (5, 2, True, None),
}

DTYPE_CANONICAL: dict[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "f16": "fp16",
    "float16": "fp16",
    "fp32": "fp32",
    "f32": "fp32",
    "float32": "fp32",
    "fp8_e4m3": "fp8_e4m3",
    "fp8e4m3": "fp8_e4m3",
    "fp8_e4m3fn": "fp8_e4m3",
    "e4m3": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "fp8e5m2": "fp8_e5m2",
    "e5m2": "fp8_e5m2",
}

DTYPE_ALT = "|".join(sorted(DTYPE_SPECS.keys(), key=len, reverse=True))

CELL_OF_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:MemCell)?\.of\s+\.({DTYPE_ALT})\b"
)
READ_AS_RE = re.compile(
    rf"\.readAs\s+\.({DTYPE_ALT})\s*=\s*some\s*\(\s*some\s+"
)
TYPED_CELL_RE = re.compile(
    r"\b(bf16|fp16|fp32)Cell\b"
)
TYPED_VAL_EQ_RE = re.compile(
    r"\b(bf16|fp16|fp32)Val\s*\("
)
TO_RAT_EQ_RE = re.compile(
    rf"\.read\s+\.({DTYPE_ALT})\s*\)\s*\.bind\s+FP\.Value\.toRat\?\s*=\s*some\s+"
)

DEF_HEADER_RE = re.compile(
    r"^[ \t]*(?:private\s+|protected\s+|noncomputable\s+)*def\s+([A-Za-z_][A-Za-z0-9_']*)\b",
    re.MULTILINE,
)

TOP_LEVEL_DECL_RE = re.compile(
    r"^[ \t]*(?:private\s+|protected\s+|noncomputable\s+|@\[[^\]]+\]\s+)*"
    r"(?:def|theorem|lemma|structure|inductive|abbrev|example|instance|namespace|section|end|#)\b",
    re.MULTILINE,
)

NUMBER_TOKEN_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    dtype: str
    value: Fraction
    raw_expr: str
    context: str

    def format(self) -> str:
        val_str = str(self.value.numerator) if self.value.denominator == 1 else f"{self.value.numerator}/{self.value.denominator}"
        return (
            f"{self.path}:{self.line}: value {val_str} is not representable in {self.dtype} "
            f"(from `{self.raw_expr}` in {self.context})"
        )


def is_representable(value: Fraction, dtype: str) -> bool:
    """Return True iff `value` is exactly representable as a finite number in `dtype`."""
    key = dtype.lower()
    if key not in DTYPE_SPECS:
        raise ValueError(f"unsupported dtype: {dtype!r}")
    if value == 0:
        return True
    exp_bits, mant_bits, has_inf_nan, max_finite_override = DTYPE_SPECS[key]
    v = abs(value)
    if max_finite_override is not None and v > max_finite_override:
        return False
    # Exact binary floating-point values must have a power-of-two denominator.
    denom = v.denominator
    if denom & (denom - 1) != 0:
        return False
    num = v.numerator
    # Strip trailing binary zeros from numerator so v = sig * 2^e_lsb with sig odd.
    tz = (num & -num).bit_length() - 1
    sig = num >> tz
    e_lsb = tz - (denom.bit_length() - 1)
    sig_bits = sig.bit_length()
    # Unbiased exponent e such that 2^e <= v < 2^(e+1).
    e = e_lsb + sig_bits - 1

    bias = (1 << (exp_bits - 1)) - 1
    e_min = 1 - bias
    e_max = ((1 << exp_bits) - (2 if has_inf_nan else 1)) - bias

    if e > e_max:
        return False
    if e >= e_min:
        return sig_bits <= mant_bits + 1
    # Subnormal range: representable iff LSB is at or above 2^(e_min - mant_bits).
    return e_lsb >= e_min - mant_bits


def strip_lean_comments(text: str) -> str:
    """Replace Lean line (`--`) and nested block (`/- ... -/`) comments with spaces, keeping newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False
    while i < n:
        ch = text[i]
        if block_depth > 0:
            if ch == "/" and i + 1 < n and text[i + 1] == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and i + 1 < n and text[i + 1] == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "-":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == "-" and i + 1 < n and text[i + 1] == "-":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def line_number_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def extract_balanced_atom(text: str, start: int) -> tuple[str, int]:
    """Extract one Lean syntactic argument starting at/after `start` (skipping spaces/newlines)."""
    n = len(text)
    i = start
    while i < n and text[i] in " \t\r\n":
        i += 1
    if i >= n:
        return "", i
    if text[i] in "([⟨{":
        open_ch = text[i]
        close_map = {"(": ")", "[": "]", "⟨": "⟩", "{": "}"}
        depth = 0
        j = i
        in_str = False
        while j < n:
            c = text[j]
            if in_str:
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == '"':
                    in_str = False
                j += 1
                continue
            if c == '"':
                in_str = True
            elif c == open_ch:
                depth += 1
            elif c == close_map[open_ch]:
                depth -= 1
                if depth == 0:
                    return text[i : j + 1], j + 1
            j += 1
        return text[i:n], n
    # Otherwise take a single numeric/identifier token (possibly with leading unary `-`).
    j = i
    if text[j] == "-" and j + 1 < n and text[j + 1].isdigit():
        j += 1
    while j < n and (text[j].isalnum() or text[j] in "._'"):
        j += 1
    return text[i:j], j


def unwrap_outer_parens(expr: str) -> str:
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        balanced = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(s) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def strip_type_ascription(expr: str) -> str:
    """Strip a top-level Lean type ascription `e : T` (at paren depth 0)."""
    s = unwrap_outer_parens(expr)
    depth = 0
    for idx, ch in enumerate(s):
        if ch in "([⟨{":
            depth += 1
        elif ch in ")]⟩}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            # Make sure it is not `:=` or `::`
            prev_ch = s[idx - 1] if idx > 0 else ""
            next_ch = s[idx + 1] if idx + 1 < len(s) else ""
            if prev_ch not in (":", "=") and next_ch not in (":", "="):
                return unwrap_outer_parens(s[:idx])
    return s


def split_top_level_if(expr: str) -> tuple[str, str] | None:
    """If `expr` is `if <cond> then <t> else <f>` at top level, return `(<t>, <f>)`."""
    s = unwrap_outer_parens(expr)
    if not re.match(r"^if\b", s):
        return None
    depth = 0
    if_depth = 0
    then_pos = None
    else_pos = None
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in "([⟨{":
            depth += 1
            i += 1
            continue
        if ch in ")]⟩}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            m = re.match(r"\b(if|then|else)\b", s[i:])
            if m and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_")):
                kw = m.group(1)
                if kw == "if":
                    if_depth += 1
                elif kw == "then":
                    if if_depth == 1 and then_pos is None:
                        then_pos = i + len(kw)
                elif kw == "else":
                    if if_depth == 1 and then_pos is not None:
                        else_pos = i
                        break
                    elif if_depth > 1:
                        if_depth -= 1
                i += len(kw)
                continue
        i += 1
    if then_pos is not None and else_pos is not None:
        return s[then_pos:else_pos].strip(), s[else_pos + 4 :].strip()
    return None


def eval_pure_numeric(expr: str) -> Fraction | None:
    """Evaluate a pure concrete numeric Lean expression (literals, unary `-`, `+`, `-`, `*`, `/`).

    Returns None if the expression contains any symbolic identifier or unsupported construct.
    """
    s = strip_type_ascription(expr)
    if not s:
        return None
    if NUMBER_TOKEN_RE.match(s):
        return Fraction(s)
    # Tokenize arithmetic expressions with parens, numbers, +, -, *, /
    tokens: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch in "+-*/()":
            tokens.append(ch)
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and (s[j].isdigit() or s[j] == "."):
                j += 1
            # Reject trailing identifier characters like `1a`
            if j < n and (s[j].isalpha() or s[j] == "_"):
                return None
            tokens.append(s[i:j])
            i = j
            continue
        # Any other character (variable, keyword, etc.) means non-pure-numeric.
        return None

    pos = 0

    def parse_expr() -> Fraction | None:
        nonlocal pos
        lhs = parse_term()
        if lhs is None:
            return None
        while pos < len(tokens) and tokens[pos] in ("+", "-"):
            op = tokens[pos]
            pos += 1
            rhs = parse_term()
            if rhs is None:
                return None
            lhs = lhs + rhs if op == "+" else lhs - rhs
        return lhs

    def parse_term() -> Fraction | None:
        nonlocal pos
        lhs = parse_factor()
        if lhs is None:
            return None
        while pos < len(tokens) and tokens[pos] in ("*", "/"):
            op = tokens[pos]
            pos += 1
            rhs = parse_factor()
            if rhs is None:
                return None
            if op == "*":
                lhs = lhs * rhs
            else:
                if rhs == 0:
                    return None
                lhs = lhs / rhs
        return lhs

    def parse_factor() -> Fraction | None:
        nonlocal pos
        if pos >= len(tokens):
            return None
        tok = tokens[pos]
        if tok == "-":
            pos += 1
            inner = parse_factor()
            return -inner if inner is not None else None
        if tok == "+":
            pos += 1
            return parse_factor()
        if tok == "(":
            pos += 1
            inner = parse_expr()
            if inner is None or pos >= len(tokens) or tokens[pos] != ")":
                return None
            pos += 1
            return inner
        if NUMBER_TOKEN_RE.match(tok):
            pos += 1
            return Fraction(tok)
        return None

    val = parse_expr()
    if val is None or pos != len(tokens):
        return None
    return val


def extract_numeric_values(expr: str) -> list[tuple[Fraction, str]]:
    """Extract all concrete numeric values (and their raw sub-expressions) from a cell payload expr."""
    s = strip_type_ascription(expr)
    if not s:
        return []
    # Unwrap leading `some ...` (e.g. `some 626`, `some (261 : ℝ)`, `some (if ... then 5 else 9)`)
    if re.match(r"^some\b", s):
        rest = s[4:].strip()
        if rest:
            return extract_numeric_values(rest)
    # Handle `if <cond> then <t> else <f>` recursively (ignoring `<cond>`)
    branches = split_top_level_if(s)
    if branches is not None:
        t_branch, f_branch = branches
        return extract_numeric_values(t_branch) + extract_numeric_values(f_branch)
    # Try evaluating as a pure numeric expression (including `5 + 7`, `5 / 8`, `-1`, `(626 : ℝ)`)
    val = eval_pure_numeric(s)
    if val is not None:
        return [(val, s)]
    return []


def collect_same_file_defs(stripped: str) -> dict[str, tuple[int, str]]:
    """Collect `def <name> ... := <body>` bodies in `stripped` keyed by short name."""
    defs: dict[str, tuple[int, str]] = {}
    matches = list(DEF_HEADER_RE.finditer(stripped))
    decl_starts = [m.start() for m in TOP_LEVEL_DECL_RE.finditer(stripped)]
    for m in matches:
        name = m.group(1)
        start = m.start()
        next_starts = [p for p in decl_starts if p > start]
        end = next_starts[0] if next_starts else len(stripped)
        chunk = stripped[start:end]
        assign = chunk.find(":=")
        if assign != -1:
            body_start = start + assign + 2
            defs[name] = (body_start, stripped[body_start:end])
    return defs


def extract_table_def_values(body: str, body_offset: int, full_text: str) -> list[tuple[int, Fraction, str]]:
    """Extract concrete numeric values from match-arm or matrix-literal lookup defs (e.g. `expectedOut`)."""
    results: list[tuple[int, Fraction, str]] = []
    # Case 1: `match ... with | ... => <expr>`
    if re.search(r"\bmatch\b", body):
        for arm in re.finditer(r"=>\s*([^\n|]+)", body):
            rhs = arm.group(1).strip()
            line = line_number_at(full_text, body_offset + arm.start(1))
            for val, raw in extract_numeric_values(rhs):
                results.append((line, val, raw))
        return results
    # Case 2: matrix / vector literal `![...]`
    if "![" in body:
        # Remove `![`, `[`, `]` and split by `,`
        cleaned = body.replace("![", " ").replace("[", " ").replace("]", " ")
        for tok in re.finditer(r"[^,\n]+", cleaned):
            piece = tok.group(0).strip()
            val = eval_pure_numeric(piece)
            if val is not None:
                line = line_number_at(full_text, body_offset + tok.start())
                results.append((line, val, piece))
    return results


def scan_text(text: str, rel_path: str) -> list[Finding]:
    """Scan one Lean source string and return all non-representable concrete value findings."""
    stripped = strip_lean_comments(text)
    findings: list[Finding] = []
    seen: set[tuple[int, str, Fraction, str]] = set()
    same_file_defs = collect_same_file_defs(stripped)
    checked_table_refs: set[tuple[str, str]] = set()

    def record(line: int, dtype: str, val: Fraction, raw: str, context: str) -> None:
        canon = DTYPE_CANONICAL[dtype.lower()]
        if not is_representable(val, canon):
            key = (line, canon, val, raw)
            if key not in seen:
                seen.add(key)
                findings.append(Finding(rel_path, line, canon, val, raw, context))

    def check_payload_expr(expr: str, pos: int, dtype: str, context: str) -> None:
        line = line_number_at(stripped, pos)
        for val, raw in extract_numeric_values(expr):
            record(line, dtype, val, raw, context)
        # Also resolve same-file constant lookup tables referenced as `some (<ident> ...)`
        inner = strip_type_ascription(expr)
        if re.match(r"^some\b", inner):
            inner = strip_type_ascription(inner[4:].strip())
        head_match = re.match(r"^([A-Za-z_][A-Za-z0-9_']*)\b", inner)
        if head_match:
            ident = head_match.group(1)
            canon = DTYPE_CANONICAL[dtype.lower()]
            if ident in same_file_defs and (ident, canon) not in checked_table_refs:
                checked_table_refs.add((ident, canon))
                body_off, body = same_file_defs[ident]
                for def_line, val, raw in extract_table_def_values(body, body_off, stripped):
                    record(def_line, dtype, val, raw, f"def {ident} used in {context}")

    # 1. `(MemCell.)?of .<dtype> <arg>`
    for m in CELL_OF_RE.finditer(stripped):
        dtype = m.group(1)
        arg, _ = extract_balanced_atom(stripped, m.end())
        if arg:
            check_payload_expr(arg, m.start(), dtype, f".of .{dtype}")

    # 2. `.readAs .<dtype> = some (some <arg>)`
    for m in READ_AS_RE.finditer(stripped):
        dtype = m.group(1)
        # Extract up to matching `)` of `some (`
        # `m.end()` is right after `some (some `
        depth = 1
        j = m.end()
        while j < len(stripped) and depth > 0:
            if stripped[j] == "(":
                depth += 1
            elif stripped[j] == ")":
                depth -= 1
            j += 1
        arg = stripped[m.end() : j - 1].strip() if depth == 0 else ""
        if arg:
            check_payload_expr(arg, m.start(), dtype, f".readAs .{dtype}")

    # 3. `(bf16|fp16|fp32)Cell <arg>`
    for m in TYPED_CELL_RE.finditer(stripped):
        dtype = m.group(1)
        arg, _ = extract_balanced_atom(stripped, m.end())
        if arg:
            check_payload_expr(arg, m.start(), dtype, f"{dtype}Cell")

    # 4. `(bf16|fp16|fp32)Val (...) = <arg>`
    for m in TYPED_VAL_EQ_RE.finditer(stripped):
        dtype = m.group(1)
        # Advance past matching `)` of `fp16Val (...)`
        _, after_paren = extract_balanced_atom(stripped, m.end() - 1)
        eq_match = re.match(r"\s*=\s*", stripped[after_paren:])
        if eq_match:
            rhs_start = after_paren + eq_match.end()
            arg, _ = extract_balanced_atom(stripped, rhs_start)
            if arg:
                check_payload_expr(arg, rhs_start, dtype, f"{dtype}Val = ...")

    # 5. `.read .<dtype>).bind FP.Value.toRat? = some <arg>`
    for m in TO_RAT_EQ_RE.finditer(stripped):
        dtype = m.group(1)
        arg, _ = extract_balanced_atom(stripped, m.end())
        if arg:
            check_payload_expr(arg, m.start(), dtype, f"FP.Value.toRat? ({dtype})")

    return findings


def scan_paths(paths: list[Path], repo_root: Path = ROOT) -> tuple[int, list[Finding]]:
    """Scan all `.lean` files under `paths` and return `(file_count, findings)`."""
    files: list[Path] = []
    for p in paths:
        if p.is_file() and p.suffix == ".lean":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.lean")))
    all_findings: list[Finding] = []
    for path in files:
        try:
            rel = path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel = path.as_posix()
        all_findings.extend(scan_text(path.read_text(encoding="utf-8"), rel))
    return len(files), all_findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional Lean files or directories to scan (default: dist and equiv tests/bench)",
    )
    args = parser.parse_args(argv)
    if args.paths:
        targets = [Path(p) for p in args.paths]
    else:
        targets = [ROOT / d for d in DEFAULT_SCAN_DIRS if (ROOT / d).exists()]
    file_count, findings = scan_paths(targets, repo_root=ROOT)
    if findings:
        for f in findings:
            print(f"[FAIL] {f.format()}", file=sys.stderr)
        print(
            f"[FAIL] {len(findings)} non-representable concrete cell value(s) across {file_count} Lean file(s)",
            file=sys.stderr,
        )
        return 1
    print(f"[ok] concrete dtype representability clean across {file_count} Lean file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
