#!/usr/bin/env python3
"""Closure citation check for A17 and A18 (#1274): only owner-signed declarations may cite them.

A Lean declaration is a citer when its code mentions a tracked name. Tracked
names start as the two assumptions and their guards; every citer's last name
component becomes tracked too, until a fixpoint (pre-review F1(a)). This
catches a theorem that uses an assumption only through a carrier declaration
that mentions it. Every citer must be on the owner-signed allowlist, every
mention must sit inside a named declaration, and every listed entry must still
cite. The kernel-level transitive check comes with the first citing theorem.
"""
import hashlib
from pathlib import Path
import re
import subprocess
import sys

from bench.audit_source import _lean_namespace_at, lean_code_mask

ROOT = Path(__file__).resolve().parents[1]
ASSUMPTIONS = "VeriTile/Dist/Assumptions.lean"
SEEDS = frozenset({"t08_reset_before_peer_write", "t08_read_before_peer_write",
                   "resetOrdered", "readOrdered"})
# Owner-signed allowlist (#1274, 2026-12-08): the registry entries and the guard
# definitions. Each citing theorem is added by name in its own sign package.
ALLOWED = frozenset({
    (ASSUMPTIONS, "VeriTile.Dist.T08PeerWrite.resetOrdered"),
    (ASSUMPTIONS, "VeriTile.Dist.T08PeerWrite.readOrdered"),
    (ASSUMPTIONS, "VeriTile.Dist.Assumption.t08_reset_before_peer_write"),
    (ASSUMPTIONS, "VeriTile.Dist.Assumption.t08_read_before_peer_write"),
    (ASSUMPTIONS, "VeriTile.Dist.TrustAssumptions.t08_reset_before_peer_write"),
    (ASSUMPTIONS, "VeriTile.Dist.TrustAssumptions.t08_read_before_peer_write"),
})
# Python files may generate Lean, so a mention there must be reviewed too.
EXPECTED_PYTHON = frozenset({"scripts/check_assumption_citers.py",
                             "scripts/test_check_assumption_citers.py"})
# SHA-256 of each signed Statement cell in PrimitiveSources.md §7 (UTF-8, no final LF).
SIGNED = {"### A17 `t08_reset_before_peer_write`":
              "403eae4a22616fdb703cb9874c8fcad29b30fcf385b75ee8ad64f66b2c65a0b0",
          "### A18 `t08_read_before_peer_write`":
              "36062209601678021a70ec9a0b31988acd39d173f73c44de21075e55ec4de3c4",
          "### A19 `tilelang_barrier_phase_reading`":
              "92158a2cc9afe7b7adb475e5ca63e0c5f9d0ecc3b4efda055d786536d8c9fb3a",
          # D4 (#187): signed by the owner on 2026-12-13 (owner list 13); pinned by owner condition (list 12).
          "### A21 `d4_ring_signal_fence_cumulative`":
              "053835662885ac36fadf3d93c85be2ff414e6c7abdb11269945c6099a2bcf119",
          "### A22 `d4_ring_signal_wait_acquire`":
              "b721b8d2c941ad4c8fefd9a14fd22d80597ee38eb63e55080406e785e301176a",
          # D3 (#185): signed by the owner on 2026-12-15 (owner list 36, item 1).
          "### A23 `d3_signal_wait_acquire`":
              "932183726e1633beafdae7c04e9b8d1225cecbbc5e63ed995727e880148538af",
          # T08 (#1800 / #1794 / #1813 / #1859): signed by the owner on 2026-12-17 (owner list 45 item 12); drafted under owner list 39 item 20, T08 option (b); widened per owner list 42 item 8 (a), owner list 43 item 10 option (a), and owner list 45 item 12 D1 (a)).
          "### A24 `t08_ring_wait_acquire`":
              "356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249",
          # K6 (#1799 / #2034): owner list 45 item 14 (甲) covers the text and both definitions.
          "### A25 `fenced_nbi_delivery_before_same_pe_update`":
              "700bea6366f4fec0d90ee257f50fe48e7d97112bc278e14e0938fe1dd1487938"}

# A top-level command starts a line, after any indentation (Lean accepts an
# indented declaration), with one of these; any other line (`|` arms, `where`,
# `termination_by`, ...) continues the previous command. `#` plus a letter is a
# command (custom ones like `#Mk` too); `#[` is an array literal.
COMMAND = re.compile(
    r"^[ \t]*(?:@\[|#[A-Za-z]|(?:private|protected|noncomputable|partial|unsafe|nonrec|scoped|local|set_option|"
    r"def|abbrev|theorem|lemma|opaque|axiom|inductive|structure|class|instance|example|"
    r"namespace|section|end|open|export|variable|universe|notation|infix|infixl|infixr|prefix|postfix|"
    r"macro|macro_rules|syntax|elab|elab_rules|attribute|run_cmd|run_elab|run_meta|initialize|"
    r"builtin_initialize|mutual|deriving|import|declare_syntax_cat|add_decl_doc|omit|include)\b)",
    re.M)
DECLARATION = re.compile(
    r"(?:@\[[^\]]*\]\s*|set_option\s+\S+\s+\S+\s+in\s+)*"
    r"(?:(?:private|protected|noncomputable|partial|unsafe|nonrec)\s+)*"
    r"(def|abbrev|theorem|lemma|opaque|axiom|inductive|structure|class(?:\s+inductive)?|instance|example)\b"
    r"(?:\s*\(priority\s*:=[^)]*\))?\s*([^\s:({\[⦃]*)")
# `n is plain `Name` data; ``n is a resolved constant reference (decision D1, option C),
# except inside the two registry arrays, which list the assumptions as data.
NAME_LITERAL = re.compile(r"(?<!`)`[\w.'«»]+")
CONSTANT_LITERAL = re.compile(r"``[\w.'«»]+")
REGISTRY_ARRAYS = frozenset({
    (ASSUMPTIONS, "VeriTile.Dist.TrustAssumptions.builtinTrustAssumptionDeclarations"),
    (ASSUMPTIONS, "VeriTile.Dist.TrustAssumptions.builtinTrustAssumptionComponents"),
})


def blank(match):
    return " " * len(match[0])


def commands(code):
    """Split masked Lean code into `(line, decl_name_or_None, text)` top-level commands."""
    starts = [m.start() for m in COMMAND.finditer(code)]
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    for begin, end in zip(starts, starts[1:] + [len(code)]):
        text = code[begin:end]
        header = DECLARATION.match(text.lstrip())
        name = None
        if header and header[2] and header[1] != "example":
            local = header[2].rstrip(".")
            name = local.removeprefix("_root_.") if local.startswith("_root_.") else \
                ".".join((*_lean_namespace_at(code, begin), local))
        yield code.count("\n", 0, begin) + 1, name, text


def mention(names):
    return re.compile(r"(?<![\w'])(?:" + "|".join(map(re.escape, sorted(names))) + r")(?![\w'])")


def citers(texts):
    """Return `{(file, key)}` for every command that mentions a tracked name, closed under citation.

    `key` is the declaration's full name, or `<line N: command>` for a mention outside
    a named declaration (anonymous instance, example, notation, open ... renaming, ...).
    """
    # shortcut: tracks by last name component and text, so it over-approximates (a
    # common last component makes many files citers) and misses names built by
    # metaprograms, aliases created inside an allowed declaration, dot notation
    # on a type that no citer names, code inside interpolated strings (`s!`, `m!`,
    # `f!` are masked whole), and Python that builds a seed name (the Python scan
    # matches the four seed names as exact substrings, in `*.py` files only), and a
    # custom keyword without `#` that expands to a declaration (a metaprogram);
    # upgrade with the kernel-level check (first citing theorem), together with
    # pinning the text of the six allowed entries.
    tracked, found, split = set(SEEDS), set(), {}
    while True:
        pattern, before = mention(tracked), len(tracked)
        for name, raw in texts.items():
            if not pattern.search(raw):
                continue
            if name not in split:
                split[name] = [(line, decl, CONSTANT_LITERAL.sub(blank, text)
                                if (name, decl) in REGISTRY_ARRAYS else text)
                               for line, decl, text in commands(NAME_LITERAL.sub(blank, lean_code_mask(raw)))]
            for line, decl, text in split[name]:
                if pattern.search(text):
                    found.add((name, decl or f"<line {line}: {text.split(None, 1)[0]}>"))
                    if decl:
                        tracked.add(decl.rsplit(".", 1)[-1])
        if len(tracked) == before:
            return found


def statement_errors(document):
    errors = []
    for heading, digest in SIGNED.items():
        section = document.split("\n" + heading + "\n", 1)[1].split("\n### ", 1)[0] if \
            ("\n" + heading + "\n") in document else ""
        cells = [line[len("| Statement | "):-2] for line in section.splitlines()
                 if line.startswith("| Statement | ") and line.endswith(" |")]
        got = hashlib.sha256(cells[0].encode()).hexdigest() if len(cells) == 1 else None
        if got != digest:
            errors.append(f"{heading}: signed Statement SHA-256 {digest}, found {got}")
    return errors


def errors(lean_texts, python_texts, document):
    found = citers(lean_texts)
    result = [f"{file}: {decl} cites A17/A18 or a citer and is not on the owner-signed allowlist"
              for file, decl in sorted(found - ALLOWED)]
    result += [f"{file}: listed {decl} no longer cites A17/A18 (stale allowlist entry)"
               for file, decl in sorted(ALLOWED - found)]
    # Plain substrings: Python quotes the names, so identifier boundaries do not apply.
    python = {name for name, raw in python_texts.items() if any(seed in raw for seed in SEEDS)}
    result += [f"{name}: unreviewed Python mention of A17/A18" for name in sorted(python - EXPECTED_PYTHON)]
    result += [f"{name}: expected Python mention missing" for name in sorted(EXPECTED_PYTHON - python)]
    return result + statement_errors(document)


def tracked_files(root, pattern):
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", pattern],
        cwd=root).decode().split("\0")
    return {name: (root / name).read_text(encoding="utf-8") for name in names
            if name and (root / name).is_file()}


def check(root=ROOT):
    found = errors(tracked_files(root, "*.lean"), tracked_files(root, "*.py"),
                   (root / "documents/dist/PrimitiveSources.md").read_text(encoding="utf-8"))
    if found:
        raise SystemExit("\n".join(found))
    print(f"A17/A18 citers match the owner-signed allowlist ({len(ALLOWED)} declarations); "
          "signed Statement hashes match.")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
