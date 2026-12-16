#!/usr/bin/env python3
"""Check documents/dist/PtxQualifierVocabulary.md against VeriTile front ends (#1796).

Verifies that:
1. `documents/dist/PtxQualifierVocabulary.md` exists and explicitly states that
   the relaxation of the "nothing below PTX is cited" rule applies to this item
   (`#1796`, list 39 item 10(k)) only.
2. The pinned Triton-distributed commit SHA recorded in the document agrees with
   `documents/dist/VersionTable.md`.
3. Every scope and semantic string accepted by `VeriTile/Dist/Frontend/TritonDist/`
   (read-only: `DL.lean`, `LanguageExtra.lean`, `TypedPointers.lean`, plus a
   whole-directory fallback scan of all `.lean` files under `TritonDist/`), by
   `VeriTile/TileLang/Scale/{Mem,Comm}.lean`, and by
   `VeriTile/TileLang/Ops/Atomic.lean` has a corresponding row in the vocabulary
   table with non-empty PTX qualifier(s), citation(s), matching front-end
   acceptance status, expected string-to-PTX qualifier mapping (`EXPECTED_PTX`),
   and matching `TritonDist` RHS constructor (`Scope.*`, `NotifyScope.*`,
   `MemOrder.*`).
4. Every scope and semantic string accepted by pinned `language_extra.py`
   (`ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a`)
   has a row in the table with a citation to `language_extra.py` (`TD-LEC`) and
   the PTX ISA.
5. Local links in `PtxQualifierVocabulary.md` resolve and `PrimitiveSources.md`
   and `TritonDistSubset.md` cross-link to `PtxQualifierVocabulary.md`.
"""
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
VOCAB_DOC = Path("documents/dist/PtxQualifierVocabulary.md")
VERSION_TABLE = Path("documents/dist/VersionTable.md")
PRIMITIVE_SOURCES = Path("documents/dist/PrimitiveSources.md")
TRITON_DIST_SUBSET = Path("documents/dist/TritonDistSubset.md")

TRITON_DIST_DIR = Path("VeriTile/Dist/Frontend/TritonDist")
DL_LEAN = TRITON_DIST_DIR / "DL.lean"
LANGUAGE_EXTRA_LEAN = TRITON_DIST_DIR / "LanguageExtra.lean"
TYPED_POINTERS_LEAN = TRITON_DIST_DIR / "TypedPointers.lean"
SCALE_MEM_LEAN = Path("VeriTile/TileLang/Scale/Mem.lean")
SCALE_COMM_LEAN = Path("VeriTile/TileLang/Scale/Comm.lean")
TILELANG_ATOMIC_LEAN = Path("VeriTile/TileLang/Ops/Atomic.lean")

MAIN_HEADER = [
    "Kind",
    "String",
    "VeriTile front end",
    "Pinned upstream / `language_extra.py`",
    "PTX qualifier(s)",
    "Citations",
    "Notes / boundary",
]

PLACEHOLDER_RE = re.compile(r"^(?:[-—–]+|n/?a|none|tbd|todo|\?+)$", re.IGNORECASE)
LINK_RE = re.compile(r"\]\(([^)\s]+)\)")
STRING_LIT_RE = re.compile(r'"((?:\\.|[^"\\])*)"')
PTX_QUAL_RE = re.compile(r"`\.(?:cta|cluster|gpu|sys|gl|relaxed|acquire|release|acq_rel|sc|weak|volatile)`")
FIRST_BACKTICK_RE = re.compile(r"`([^`]+)`")
TRITON_DIST_CTOR_RE = re.compile(r"\b(?:Scope|NotifyScope|MemOrder)\.[A-Za-z_]\w*")

# Expected primary PTX qualifier (first backticked token of the PTX cell) for
# every vocabulary row, or None when the string has no direct PTX qualifier.
EXPECTED_PTX: dict[tuple[str, str], str | None] = {
    ("scope", "cta"): ".cta",
    ("scope", "gpu"): ".gpu",
    ("scope", "sys"): ".sys",
    ("scope", "gl"): ".gl",
    ("scope", "cluster"): ".cluster",
    ("scope", "intra_node"): ".sys",
    ("scope", "inter_node"): None,
    ("scope", ""): None,
    ("semantic", "relaxed"): ".relaxed",
    ("semantic", "acquire"): ".acquire",
    ("semantic", "release"): ".release",
    ("semantic", "acq_rel"): ".acq_rel",
    ("semantic", "sc"): ".sc",
    ("semantic", "weak"): ".weak",
    ("semantic", "volatile"): ".volatile",
    ("semantic", "consume"): ".acquire",
    ("semantic", "seq_cst"): ".acq_rel",
    ("semantic", ""): None,
}

# Expected Lean RHS constructors for TritonDist string-matching functions.
EXPECTED_TRITON_DIST_SCOPE_CTOR: dict[str, str] = {
    "cta": "Scope.cta",
    "gpu": "Scope.gpu",
    "sys": "Scope.sys",
}

EXPECTED_TRITON_DIST_NOTIFY_SCOPE_CTOR: dict[str, str] = {
    "intra_node": "NotifyScope.intraNode",
    "gpu": "NotifyScope.gpu",
}

EXPECTED_TRITON_DIST_ORDER_CTOR: dict[str, str] = {
    "relaxed": "MemOrder.relaxed",
    "acquire": "MemOrder.acquire",
    "release": "MemOrder.release",
    "acq_rel": "MemOrder.acqRel",
}

# Strings accepted (by explicit static_assert, default, or unchecked PTX pass-through)
# by pinned python/triton_dist/language/extra/cuda/language_extra.py at 7908e4ea.
PINNED_LANGUAGE_EXTRA_STRINGS = {
    ("scope", "cta"),
    ("scope", "gpu"),
    ("scope", "sys"),
    ("scope", "gl"),
    ("scope", "cluster"),
    ("scope", ""),
    ("semantic", "relaxed"),
    ("semantic", "acquire"),
    ("semantic", "release"),
    ("semantic", "acq_rel"),
    ("semantic", "sc"),
    ("semantic", "weak"),
    ("semantic", "volatile"),
    ("semantic", ""),
}


@dataclass(frozen=True)
class AcceptedString:
    kind: str  # "scope" or "semantic"
    value: str
    frontend: str  # "TritonDist", "TileScale", or "TileLang"
    origin: str


def strip_lean_comments(text: str) -> str:
    """Replace Lean line (`--`) and nested block (`/- ... -/`) comments with spaces.

    Preserves string literals and newlines so line structure stays intact.
    """
    out = []
    i = 0
    n = len(text)
    block_depth = 0
    in_string = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        elif in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                in_string = False
                i += 1
            else:
                i += 1
        else:
            if ch == '"':
                in_string = True
                out.append(ch)
                i += 1
            elif ch == "/" and nxt == "-":
                block_depth = 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "-":
                while i < n and text[i] != "\n":
                    out.append(" ")
                    i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def extract_def_block(code: str, name: str) -> str:
    """Extract the Lean declaration block for `def <name>`."""
    decl_start = re.compile(
        rf"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|partial|noncomputable)\s+)*def\s+{re.escape(name)}\b",
        re.MULTILINE,
    )
    match = decl_start.search(code)
    if not match:
        return ""
    start = match.start()
    next_decl = re.compile(
        r"^(?:@\[|(?:(?:private|protected|partial|noncomputable)\s+)*(?:def|inductive|structure|abbrev|theorem|lemma)\s+|end\s+|namespace\s+)",
        re.MULTILINE,
    )
    tail = code[match.end():]
    end_match = next_decl.search(tail)
    return code[start: match.end() + end_match.start()] if end_match else code[start:]


MATCH_ARM_RE = re.compile(
    r"(?m)^[ \t]*\|((?:(?:(?!=>)[^\n])*\n[ \t]*\|)*(?:(?!=>)[^\n])*)=>"
    r"(?:[ \t]*\n(?![ \t]*\|)[ \t]+([^\n]*)|([^\n]*))"
)


def extract_match_arms(block: str) -> list[tuple[list[str], str]]:
    """Extract (lhs_string_literals, rhs) for non-throwing `| ... =>` arms."""
    arms: list[tuple[list[str], str]] = []
    for arm in MATCH_ARM_RE.finditer(block):
        lhs = arm.group(1)
        rhs = arm.group(2) if arm.group(2) is not None else arm.group(3)
        if "throwError" in rhs or "throwUnsupported" in rhs:
            continue
        lits = STRING_LIT_RE.findall(lhs)
        if lits:
            arms.append((lits, rhs))
    return arms


def extract_match_arm_lhs_strings(block: str) -> list[str]:
    """Extract string literals appearing on the pattern (LHS) side of `| ... =>` arms."""
    return [lit for lits, _ in extract_match_arms(block) for lit in lits]


def check_rhs_constructor(
    origin: str,
    lit: str,
    rhs: str,
    expected_map: dict[str, str],
    errors: list[str],
    seen_ctor_errors: set[tuple[str, str, str, str]] | None = None,
    file_key: str = "",
) -> None:
    """Verify that a TritonDist match arm maps `lit` to the expected Lean constructor."""
    expected = expected_map.get(lit)
    if expected is None:
        return
    ctors = TRITON_DIST_CTOR_RE.findall(rhs)
    if ctors != [expected]:
        got = ", ".join(ctors) if ctors else rhs.strip()
        dedup_key = (file_key or origin, lit, got, expected)
        if seen_ctor_errors is not None:
            if dedup_key in seen_ctor_errors:
                return
            seen_ctor_errors.add(dedup_key)
        errors.append(
            f"{origin}: string {lit!r} maps to {got!r}, expected {expected!r}"
        )


def extract_list_contains_strings(block: str, var_pattern: str) -> list[str]:
    """Extract string literals from `[...].contains <var>` checks."""
    results: list[str] = []
    for match in re.finditer(rf"\[([^\]]*)\]\.contains\s+(?:{var_pattern})\b", block):
        for lit in STRING_LIT_RE.findall(match.group(1)):
            results.append(lit)
    return results


def extract_triton_dist_strings(root: Path, errors: list[str]) -> list[AcceptedString]:
    """Read-only extraction of all scope/semantic strings in VeriTile/Dist/Frontend/TritonDist/."""
    found: list[AcceptedString] = []
    seen_ctor_errors: set[tuple[str, str, str, str]] = set()
    td_dir = root / TRITON_DIST_DIR
    if not td_dir.is_dir():
        errors.append(f"missing directory: {TRITON_DIST_DIR}")
        return found

    # 1. DL.lean: waitScope, waitOrder, notifyScope
    dl_path = root / DL_LEAN
    if not dl_path.is_file():
        errors.append(f"missing front-end file: {DL_LEAN}")
    else:
        dl_code = strip_lean_comments(dl_path.read_text(encoding="utf-8"))
        dl_rel = DL_LEAN.as_posix()
        for fn_name, kind, expected_map in (
            ("waitScope", "scope", EXPECTED_TRITON_DIST_SCOPE_CTOR),
            ("waitOrder", "semantic", EXPECTED_TRITON_DIST_ORDER_CTOR),
            ("notifyScope", "scope", EXPECTED_TRITON_DIST_NOTIFY_SCOPE_CTOR),
        ):
            block = extract_def_block(dl_code, fn_name)
            if not block:
                errors.append(f"{DL_LEAN}: could not locate `def {fn_name}`")
                continue
            arms = extract_match_arms(block)
            if not arms:
                errors.append(f"{DL_LEAN}: extracted no string literals from `{fn_name}`")
            for lits, rhs in arms:
                for v in lits:
                    origin = f"{DL_LEAN}:{fn_name}"
                    found.append(AcceptedString(kind, v, "TritonDist", origin))
                    check_rhs_constructor(
                        origin, v, rhs, expected_map, errors, seen_ctor_errors, dl_rel
                    )

    # 2. LanguageExtra.lean: scopeTerm, atomicMode, quoteStmt (membar)
    le_path = root / LANGUAGE_EXTRA_LEAN
    if not le_path.is_file():
        errors.append(f"missing front-end file: {LANGUAGE_EXTRA_LEAN}")
    else:
        le_code = strip_lean_comments(le_path.read_text(encoding="utf-8"))
        le_rel = LANGUAGE_EXTRA_LEAN.as_posix()
        for fn_name, kind, expected_map in (
            ("scopeTerm", "scope", EXPECTED_TRITON_DIST_SCOPE_CTOR),
            ("atomicMode", "semantic", EXPECTED_TRITON_DIST_ORDER_CTOR),
        ):
            block = extract_def_block(le_code, fn_name)
            if not block:
                errors.append(f"{LANGUAGE_EXTRA_LEAN}: could not locate `def {fn_name}`")
                continue
            arms = extract_match_arms(block)
            if not arms:
                errors.append(f"{LANGUAGE_EXTRA_LEAN}: extracted no string literals from `{fn_name}`")
            for lits, rhs in arms:
                for v in lits:
                    origin = f"{LANGUAGE_EXTRA_LEAN}:{fn_name}"
                    found.append(AcceptedString(kind, v, "TritonDist", origin))
                    check_rhs_constructor(
                        origin, v, rhs, expected_map, errors, seen_ctor_errors, le_rel
                    )

        qstmt_block = extract_def_block(le_code, "quoteStmt")
        if not qstmt_block:
            errors.append(f"{LANGUAGE_EXTRA_LEAN}: could not locate `def quoteStmt`")
        else:
            membar_match = re.search(
                r"membar\(scope=.*?(?=\n\s*\|\s*`\(|$)",
                qstmt_block,
                re.DOTALL,
            )
            if not membar_match:
                errors.append(f"{LANGUAGE_EXTRA_LEAN}: could not locate `membar` arm in `quoteStmt`")
            else:
                membar_arm = membar_match.group(0)
                membar_vals = extract_list_contains_strings(membar_arm, r"scope")
                membar_vals.extend(extract_match_arm_lhs_strings(membar_arm))
                for m_eq in re.finditer(r'\bscope\s*==\s*"((?:\\.|[^"\\])*)"', membar_arm):
                    membar_vals.append(m_eq.group(1))
                if not membar_vals:
                    errors.append(f"{LANGUAGE_EXTRA_LEAN}: extracted no scope strings from `membar` arm")
                for v in membar_vals:
                    found.append(AcceptedString("scope", v, "TritonDist", f"{LANGUAGE_EXTRA_LEAN}:quoteStmt(membar)"))

    # 3. TypedPointers.lean: __fence($order:str, $scope:str)
    tp_path = root / TYPED_POINTERS_LEAN
    if not tp_path.is_file():
        errors.append(f"missing front-end file: {TYPED_POINTERS_LEAN}")
    else:
        tp_code = strip_lean_comments(tp_path.read_text(encoding="utf-8"))
        lower_block = extract_def_block(tp_code, "lower")
        fence_match = re.search(
            r"__fence\([^)]*\).*?(?=\n\s*\|\s*`\(|$)",
            lower_block,
            re.DOTALL,
        )
        if not fence_match:
            errors.append(f"{TYPED_POINTERS_LEAN}: could not locate `__fence` arm in `lower`")
        else:
            fence_arm = fence_match.group(0)
            order_vals = re.findall(r'\border\.getString\s*==\s*"((?:\\.|[^"\\])*)"', fence_arm)
            order_vals.extend(extract_list_contains_strings(fence_arm, r"order(?:\.getString)?"))
            scope_vals = re.findall(r'\bscope\.getString\s*==\s*"((?:\\.|[^"\\])*)"', fence_arm)
            scope_vals.extend(extract_list_contains_strings(fence_arm, r"scope(?:\.getString)?"))
            if not order_vals:
                errors.append(f"{TYPED_POINTERS_LEAN}: extracted no semantic string from `__fence` arm")
            if not scope_vals:
                errors.append(f"{TYPED_POINTERS_LEAN}: extracted no scope string from `__fence` arm")
            for v in order_vals:
                found.append(AcceptedString("semantic", v, "TritonDist", f"{TYPED_POINTERS_LEAN}:lower(__fence)"))
            for v in scope_vals:
                found.append(AcceptedString("scope", v, "TritonDist", f"{TYPED_POINTERS_LEAN}:lower(__fence)"))

    # 4. Whole-directory fallback scan across ALL `.lean` files under TritonDist/
    # Catches any newly added match arm mapping a string literal to Scope.*, NotifyScope.*,
    # or MemOrder.* anywhere under VeriTile/Dist/Frontend/TritonDist/.
    for lean_file in sorted(td_dir.glob("*.lean")):
        rel = lean_file.relative_to(root).as_posix()
        code = strip_lean_comments(lean_file.read_text(encoding="utf-8"))
        for arm in MATCH_ARM_RE.finditer(code):
            lhs = arm.group(1)
            rhs = arm.group(2) if arm.group(2) is not None else arm.group(3)
            if "throwError" in rhs or "throwUnsupported" in rhs:
                continue
            lits = STRING_LIT_RE.findall(lhs)
            if not lits:
                continue
            if re.search(r"\bScope\.[A-Za-z_]\w*", rhs):
                for lit in lits:
                    found.append(AcceptedString("scope", lit, "TritonDist", f"{rel}:scan"))
                    check_rhs_constructor(
                        f"{rel}:scan",
                        lit,
                        rhs,
                        EXPECTED_TRITON_DIST_SCOPE_CTOR,
                        errors,
                        seen_ctor_errors,
                        rel,
                    )
            if re.search(r"\bNotifyScope\.[A-Za-z_]\w*", rhs):
                for lit in lits:
                    found.append(AcceptedString("scope", lit, "TritonDist", f"{rel}:scan"))
                    check_rhs_constructor(
                        f"{rel}:scan",
                        lit,
                        rhs,
                        EXPECTED_TRITON_DIST_NOTIFY_SCOPE_CTOR,
                        errors,
                        seen_ctor_errors,
                        rel,
                    )
            if re.search(r"\bMemOrder\.[A-Za-z_]\w*", rhs):
                for lit in lits:
                    found.append(AcceptedString("semantic", lit, "TritonDist", f"{rel}:scan"))
                    check_rhs_constructor(
                        f"{rel}:scan",
                        lit,
                        rhs,
                        EXPECTED_TRITON_DIST_ORDER_CTOR,
                        errors,
                        seen_ctor_errors,
                        rel,
                    )

    return found


def extract_tilelang_scale_strings(root: Path, errors: list[str]) -> list[AcceptedString]:
    """Read-only extraction of scope/semantic strings in TileScale & TileLang front ends."""
    found: list[AcceptedString] = []

    # TileScale Mem.lean
    mem_path = root / SCALE_MEM_LEAN
    if mem_path.is_file():
        mem_code = strip_lean_comments(mem_path.read_text(encoding="utf-8"))
        ps_block = extract_def_block(mem_code, "parseScope")
        if not ps_block:
            errors.append(f"{SCALE_MEM_LEAN}: could not locate `def parseScope`")
        else:
            for v in extract_match_arm_lhs_strings(ps_block):
                found.append(AcceptedString("scope", v, "TileScale", f"{SCALE_MEM_LEAN}:parseScope"))

        acc_block = extract_def_block(mem_code, "access")
        if not acc_block:
            errors.append(f"{SCALE_MEM_LEAN}: could not locate `def access`")
        else:
            for v in extract_list_contains_strings(acc_block, r"sem"):
                found.append(AcceptedString("semantic", v, "TileScale", f"{SCALE_MEM_LEAN}:access"))
            for v in extract_match_arm_lhs_strings(acc_block):
                found.append(AcceptedString("semantic", v, "TileScale", f"{SCALE_MEM_LEAN}:access"))

    # TileScale Comm.lean
    comm_path = root / SCALE_COMM_LEAN
    if comm_path.is_file():
        comm_code = strip_lean_comments(comm_path.read_text(encoding="utf-8"))
        wm_block = extract_def_block(comm_code, "waitMode")
        if not wm_block:
            errors.append(f"{SCALE_COMM_LEAN}: could not locate `def waitMode`")
        else:
            for m in re.finditer(r'upper\s+scope\s*=\s*"([^"]+)"\.toList', wm_block):
                found.append(AcceptedString("scope", m.group(1).lower(), "TileScale", f"{SCALE_COMM_LEAN}:waitMode"))
            for m in re.finditer(r'upper\s+semantics\s*=\s*"([^"]+)"\.toList', wm_block):
                found.append(AcceptedString("semantic", m.group(1).lower(), "TileScale", f"{SCALE_COMM_LEAN}:waitMode"))

    # Base TileLang Ops/Atomic.lean
    at_path = root / TILELANG_ATOMIC_LEAN
    if at_path.is_file():
        at_code = strip_lean_comments(at_path.read_text(encoding="utf-8"))
        mo_block = extract_def_block(at_code, "memoryOrderNames")
        if not mo_block:
            errors.append(f"{TILELANG_ATOMIC_LEAN}: could not locate `def memoryOrderNames`")
        else:
            for v in STRING_LIT_RE.findall(mo_block):
                found.append(AcceptedString("semantic", v, "TileLang", f"{TILELANG_ATOMIC_LEAN}:memoryOrderNames"))
        for fn_name in ("atomicLoad", "atomicStore"):
            block = extract_def_block(at_code, fn_name)
            if not block:
                errors.append(f"{TILELANG_ATOMIC_LEAN}: could not locate `def {fn_name}`")
                continue
            for v in extract_match_arm_lhs_strings(block):
                found.append(AcceptedString("semantic", v, "TileLang", f"{TILELANG_ATOMIC_LEAN}:{fn_name}"))
            for m in re.finditer(r'order\.getD\s+"([^"]+)"', block):
                found.append(AcceptedString("semantic", m.group(1), "TileLang", f"{TILELANG_ATOMIC_LEAN}:{fn_name}"))

    return found


def parse_cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def parse_tables(text: str):
    """Yield (header_cells, body_rows) for each Markdown pipe table."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if (
            lines[i].startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|\s*:?---", lines[i + 1])
        ):
            header = parse_cells(lines[i])
            j = i + 2
            rows = []
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(parse_cells(lines[j]))
                j += 1
            yield header, rows
            i = j
        else:
            i += 1


def parse_string_cell(cell: str) -> str | None:
    """Parse a Markdown code-formatted vocabulary string cell (`gpu`, `""`, etc.)."""
    m = re.fullmatch(r"`([^`]*)`", cell)
    if not m:
        return None
    inner = m.group(1)
    if inner == '""':
        return ""
    return inner


def check_local_links(root: Path, doc_rel: Path, text: str, errors: list[str]) -> None:
    doc_path = (root / doc_rel).resolve()
    root_resolved = root.resolve()
    for match in LINK_RE.finditer(text):
        href = match.group(1).strip("<>")
        url = urlsplit(href)
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            continue
        target = (doc_path.parent / unquote(url.path)).resolve()
        if not target.is_relative_to(root_resolved) or not target.exists():
            errors.append(f"{doc_rel}: broken relative link {href}")


def check_relaxation_notice(text: str, errors: list[str]) -> None:
    """Verify the document explicitly states the PTX citation relaxation applies to #1796 only."""
    lower = text.lower()
    if "nothing at or below ptx is cited" not in lower and "nothing below ptx is cited" not in lower:
        errors.append(
            f"{VOCAB_DOC}: must explicitly name the standing 'nothing (at or) below PTX is cited' rule"
        )
    if not re.search(r"for this item\b.*?\bonly\b", lower, re.DOTALL):
        errors.append(
            f"{VOCAB_DOC}: must explicitly state that the relaxed citation rule applies 'for this item ... only'"
        )
    if "#1796" not in text:
        errors.append(f"{VOCAB_DOC}: must reference `#1796` in the single-item relaxation notice")
    if not re.search(r"every other ticket.*?(?:keeps|retains).*?(?:nothing|standing)", lower, re.DOTALL):
        errors.append(
            f"{VOCAB_DOC}: must state that every other ticket keeps the standing citation rule"
        )


def check_frontend_acceptance_cell(frontend: str, cell: str) -> bool:
    """Return True if the table's VeriTile front-end cell documents acceptance by `frontend`."""
    stripped = cell.strip()
    if stripped.lower().startswith("**rejected**"):
        return False
    if f"`{frontend}`:" in stripped:
        return True
    return False


def check(root: Path = ROOT) -> list[str]:
    """Return a list of error strings; empty means all checks passed."""
    root = Path(root)
    errors: list[str] = []

    doc_path = root / VOCAB_DOC
    if not doc_path.is_file():
        return [f"missing vocabulary table document: {VOCAB_DOC}"]

    doc_text = doc_path.read_text(encoding="utf-8")
    check_relaxation_notice(doc_text, errors)
    check_local_links(root, VOCAB_DOC, doc_text, errors)

    # Cross-check Triton-distributed pinned SHA against VersionTable.md
    vt_path = root / VERSION_TABLE
    if vt_path.is_file():
        vt_text = vt_path.read_text(encoding="utf-8")
        m_td = re.search(r"\|\s*Triton-distributed\s*\|\s*`([0-9a-f]{40})`", vt_text)
        if m_td:
            td_sha = m_td.group(1)
            if td_sha not in doc_text:
                errors.append(
                    f"{VOCAB_DOC}: missing pinned Triton-distributed commit SHA {td_sha} from {VERSION_TABLE}"
                )

    # Parse main vocabulary table
    tables = list(parse_tables(doc_text))
    main_rows = next((rows for hdr, rows in tables if hdr == MAIN_HEADER), None)
    if not main_rows:
        errors.append(f"{VOCAB_DOC}: missing main vocabulary table with header {MAIN_HEADER}")
        return errors

    vocab: dict[tuple[str, str], list[str]] = {}
    for idx, row in enumerate(main_rows, 1):
        if len(row) != len(MAIN_HEADER):
            errors.append(
                f"{VOCAB_DOC}: row {idx} has {len(row)} columns, expected {len(MAIN_HEADER)}"
            )
            continue
        kind_cell, str_cell, fe_cell, up_cell, ptx_cell, cite_cell, notes_cell = row
        m_kind = re.fullmatch(r"`(scope|semantic)`", kind_cell)
        if not m_kind:
            errors.append(f"{VOCAB_DOC}: row {idx} has invalid Kind {kind_cell!r} (expected `scope` or `semantic`)")
            continue
        kind = m_kind.group(1)
        val = parse_string_cell(str_cell)
        if val is None:
            errors.append(f"{VOCAB_DOC}: row {idx} has invalid String cell {str_cell!r} (must be backtick-quoted)")
            continue
        key = (kind, val)
        if key in vocab:
            errors.append(f"{VOCAB_DOC}: duplicate vocabulary row for ({kind!r}, {val!r})")
            continue
        vocab[key] = row

        for col_name, cell_val in (
            ("VeriTile front end", fe_cell),
            ("Pinned upstream / language_extra.py", up_cell),
            ("PTX qualifier(s)", ptx_cell),
            ("Citations", cite_cell),
            ("Notes / boundary", notes_cell),
        ):
            if not cell_val or PLACEHOLDER_RE.fullmatch(cell_val):
                errors.append(
                    f"{VOCAB_DOC}: row ({kind!r}, {val!r}) has empty or placeholder {col_name!r}"
                )

        if key not in EXPECTED_PTX:
            errors.append(
                f"{VOCAB_DOC}: row ({kind!r}, {val!r}) is missing from EXPECTED_PTX"
            )
        else:
            expected_ptx = EXPECTED_PTX[key]
            if expected_ptx is None:
                if not (ptx_cell.startswith("*(none") or ptx_cell.startswith("*(omitted")):
                    errors.append(
                        f"{VOCAB_DOC}: row ({kind!r}, {val!r}) PTX qualifier cell must start with "
                        f"'*(none' or '*(omitted' (got {ptx_cell!r})"
                    )
            else:
                m_tok = FIRST_BACKTICK_RE.search(ptx_cell)
                got_tok = m_tok.group(1) if m_tok else None
                if got_tok != expected_ptx:
                    errors.append(
                        f"{VOCAB_DOC}: row ({kind!r}, {val!r}) PTX qualifier cell maps to "
                        f"{got_tok!r}, expected {expected_ptx!r}"
                    )

        if PTX_QUAL_RE.search(ptx_cell):
            if "PTX ISA" not in cite_cell and "parallel-thread-execution" not in cite_cell:
                errors.append(
                    f"{VOCAB_DOC}: row ({kind!r}, {val!r}) lists PTX qualifier(s) but lacks a PTX ISA citation"
                )

    # Extract accepted strings from Lean front ends and require coverage
    accepted = extract_triton_dist_strings(root, errors) + extract_tilelang_scale_strings(root, errors)
    seen_checks: set[tuple[str, str, str]] = set()
    for item in accepted:
        check_key = (item.kind, item.value, item.frontend)
        if check_key in seen_checks:
            continue
        seen_checks.add(check_key)
        row = vocab.get((item.kind, item.value))
        if row is None:
            errors.append(
                f"{VOCAB_DOC}: missing row for {item.kind} string {item.value!r} "
                f"accepted by {item.frontend} ({item.origin})"
            )
        elif not check_frontend_acceptance_cell(item.frontend, row[2]):
            errors.append(
                f"{VOCAB_DOC}: row ({item.kind!r}, {item.value!r}) does not record acceptance by "
                f"{item.frontend} (found at {item.origin}; table cell: {row[2]!r})"
            )

    # Verify pinned language_extra.py strings are all present and cite TD-LEC
    for kind, val in sorted(PINNED_LANGUAGE_EXTRA_STRINGS):
        row = vocab.get((kind, val))
        if row is None:
            errors.append(
                f"{VOCAB_DOC}: missing row for pinned language_extra.py {kind} string {val!r}"
            )
        elif "TD-LEC" not in row[3] and "language_extra.py" not in row[3]:
            errors.append(
                f"{VOCAB_DOC}: row ({kind!r}, {val!r}) must document pinned language_extra.py (`TD-LEC`)"
            )
        elif "TD-LEC" not in row[5] and "language_extra.py" not in row[5]:
            errors.append(
                f"{VOCAB_DOC}: row ({kind!r}, {val!r}) must cite pinned language_extra.py (`TD-LEC`) in Citations"
            )

    # Cross-links from PrimitiveSources.md and TritonDistSubset.md
    for doc_rel in (PRIMITIVE_SOURCES, TRITON_DIST_SUBSET):
        path = root / doc_rel
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            if "[PtxQualifierVocabulary.md](PtxQualifierVocabulary.md)" not in text:
                errors.append(
                    f"{doc_rel}: missing cross-link `[PtxQualifierVocabulary.md](PtxQualifierVocabulary.md)`"
                )

    return errors


def main() -> int:
    errors = check(ROOT)
    if errors:
        for err in errors:
            print(f"error: {err}", file=sys.stderr)
        return 1
    doc_text = (ROOT / VOCAB_DOC).read_text(encoding="utf-8")
    main_rows = next(rows for hdr, rows in parse_tables(doc_text) if hdr == MAIN_HEADER)
    accepted_td = extract_triton_dist_strings(ROOT, [])
    accepted_ts = extract_tilelang_scale_strings(ROOT, [])
    td_keys = sorted({(a.kind, a.value) for a in accepted_td})
    all_keys = sorted({(a.kind, a.value) for a in accepted_td + accepted_ts})
    print(
        f"[ok] {VOCAB_DOC}: {len(main_rows)} vocabulary rows cover all "
        f"{len(td_keys)} TritonDist and {len(all_keys)} total front-end scope/semantic strings "
        f"plus pinned language_extra.py."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
