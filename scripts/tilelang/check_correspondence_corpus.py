"""Check the A0.2 TileLang census against the public Lean quotations (#92).

Run python3 -B scripts/tilelang/check_correspondence_corpus.py. No checkout,
GPU or Lean compiler is needed for this source check. The gate also replays
the typed round trip and the narrower, root-8-only TIR check separately.
"""
import ast
from collections import defaultdict
import difflib
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import transcribe_tilelang_roots as quotes

CENSUS = quotes.ROOT / "scripts/census/targets.tsv"
TABLE = Path(__file__).with_name("correspondence-corpus.tsv")

# Additional verbatim clients of the generated quotations. Keep the root
# number explicit: roots 8 and 9 share a JIT name and parameter list.
COPIES = {
    "bench/tilelang/fusedmoe/Kernels.lean::moeForwardSharedProgram": 6,
    "bench/tilelang/fusedmoe/Kernels.lean::moeForwardRoutedProgram": 7,
    "VeriTile/Dist/MbarrierRingS2.lean::root9Program": 9,
    "tests/lean/TileLangSync.lean::barrierpipe": 9,
}


def client_sources():
    for directory in ("VeriTile", "tests/lean", "bench/tilelang"):
        for path in (quotes.ROOT / directory).rglob("*.lean"):
            if path == quotes.OUTPUT:
                continue
            text = path.read_text(encoding="utf-8")
            if "@tilelang.jit" in text:
                yield path.relative_to(quotes.ROOT).as_posix(), text


def check_copies(roots, sources):
    """Bind each copy independently and flag new verbatim transcriptions."""
    pinned = {ast.dump(ast.parse(r.source)): i for i, r in enumerate(roots, 1)}
    names = {r.function.name for r in roots}
    seen = set()
    for path, text in sources:
        for match in re.finditer(
                r"\bdef\s+(\w+)\s*:\s*Program\s*:=\s*(tilelang \{.*?^\})", text, re.M | re.S):
            key = f"{path}::{match[1]}"
            jit = re.search(r"@tilelang\.jit\b.*?\bdef\s+(\w+)\(", match[2], re.S)
            if key not in COPIES and (not jit or jit[1] not in names):
                continue
            # Parameterised examples can share a JIT name without being copies.
            actual = pinned.get(ast.dump(ast.parse(quotes.as_python(match[2]))))
            if key in COPIES:
                if key in seen or actual != COPIES[key]:
                    raise ValueError(f"{key}: expected one transcription of pinned root {COPIES[key]}")
                seen.add(key)
            elif actual is not None:
                raise ValueError(f"{key}: unregistered copy of pinned root {actual}")
    if missing := COPIES.keys() - seen:
        raise ValueError(f"missing pinned transcription: {sorted(missing)}")


def expected(manifest, roots):
    families = defaultdict(set)
    for i, line in enumerate(manifest.splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        family, frontend, repo, pin, path, _ = line.split("\t")
        if frontend != "TileLang" or not path:
            continue
        if (repo, pin) != ("https://github.com/tile-ai/tilelang", quotes.PIN):
            raise ValueError(f"targets.tsv:{i}: unexpected TileLang repository or revision")
        if family in families[path]:
            raise ValueError(f"targets.tsv:{i}: duplicate {family} target {path}")
        families[path].add(family)
    files = {"examples/" + root.path for root in roots}
    if files != families.keys():
        raise ValueError(f"census / fixture mismatch: {sorted(files ^ families.keys())}")
    yield "families\tsource\tgit_blob\tjit_root\tlean\tcorrespondence\tadmission"
    for i, root in enumerate(roots, 1):
        path = "examples/" + root.path
        admission = ("excluded by T1: two top-level launches"
                     if root.path.startswith("fusedmoe/") else "accepted")
        clients = [f"tests/lean/TileLangPinnedRoots.lean::pinnedRoot{i}"]
        clients.extend(key for key, index in COPIES.items() if index == i)
        yield "\t".join([",".join(sorted(families[path])), path, quotes.FILES[root.path],
                         root.function.name, ",".join(clients),
                         "AST round trip", admission])


def check(manifest, table, lean, sources=None):
    roots = quotes.pinned_roots()  # verifies the Git blobs before selecting the source spans
    wanted = list(expected(manifest, roots))
    if table.splitlines() != wanted:
        diff = difflib.unified_diff(table.splitlines(), wanted, "corpus", "expected", lineterm="")
        raise ValueError("\n".join(diff))
    # Reverse the actual file even when its forward generator could have drifted.
    quotes.check_reverse(lean, roots)
    if quotes.generate(roots) != lean:
        raise ValueError("TileLangPinnedRoots.lean differs from the pinned transcription")
    check_copies(roots, client_sources() if sources is None else sources)
    return len(roots)


def main():
    try:
        count = check(CENSUS.read_text(encoding="utf-8"), TABLE.read_text(encoding="utf-8"),
                      quotes.OUTPUT.read_bytes())
    except (ValueError, OSError, SyntaxError) as error:
        sys.exit(f"TileLang corpus: {error}")
    print(f"TileLang source correspondence: {count} JIT roots across {len(quotes.FILES)} files")


if __name__ == "__main__":
    main()
