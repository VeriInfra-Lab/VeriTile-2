"""Check the A0.2 TileLang census against the public Lean quotations (#92).

Run python3 -B scripts/tilelang/check_correspondence_corpus.py. No checkout,
GPU or Lean compiler is needed for this source check. The gate also replays
the typed round trip and the narrower, root-8-only TIR check separately.
"""
from collections import defaultdict
import difflib
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import transcribe_tilelang_roots as quotes

CENSUS = quotes.ROOT / "scripts/census/targets.tsv"
TABLE = Path(__file__).with_name("correspondence-corpus.tsv")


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
        yield "\t".join([",".join(sorted(families[path])), path, quotes.FILES[root.path],
                         root.function.name, f"tests/lean/TileLangPinnedRoots.lean::pinnedRoot{i}",
                         "AST round trip", admission])


def check(manifest, table, lean):
    roots = quotes.pinned_roots()  # verifies the Git blobs before selecting the source spans
    wanted = list(expected(manifest, roots))
    if table.splitlines() != wanted:
        diff = difflib.unified_diff(table.splitlines(), wanted, "corpus", "expected", lineterm="")
        raise ValueError("\n".join(diff))
    # Reverse the actual file even when its forward generator could have drifted.
    quotes.check_reverse(lean, roots)
    if quotes.generate(roots) != lean:
        raise ValueError("TileLangPinnedRoots.lean differs from the pinned transcription")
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
