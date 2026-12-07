"""Check that every direct `CountingEdge` construction outside tests is reviewed.

A counting edge on a `.delivered` counter is the delivery-wait route: a wait on the
issuer's delivery count orders the transfer's delivery before the waiter. One on a
`.word` counter is a marker edge. The owner's §5.9 Q4 (b) decision (2026-12-07) fixes
the reviewed sites: the six delivery and four marker edges of the §5.9 sign package §3,
plus the other reviewed constructions listed below. A new one fails, and so does a
listed one that is no longer found.

shortcut: this is a text scan. A proof that builds the DirectHB disjunct by automation
(`simp`, `aesop`, `decide`, a `tauto`-style search) without naming `CountingEdge`,
`Or.inr` four times or `right` four times is not seen. Scanning the elaborated proof
terms in Lean for `CountingEdge` constructions would close this.
"""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

from bench.audit_source import _lean_namespace_at, lean_code_mask

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ("bench/", "VeriTile/")
# The definition and its general `CountingEdge.hb` lemma.
DEFINITION = {("VeriTile/Dist/HB.lean", "VeriTile.Dist.CountingEdge.hb")}
T06 = "bench/dist/tutorials/T06/"
Q4B = "§5.9 sign package §3, owner decision Q4 (b) 2026-12-07"
ALLOWLIST = {
    (T06 + "Proofs/BarrierOrder.lean", "VeriTile.Bench.T06.WorldBarrier.paired_delivery", "delivery"): Q4B,
    (T06 + "Proofs/BarrierSweep.lean", "VeriTile.Bench.T06.WorldBarrier.delivery_acquired", "delivery"): Q4B,
    (T06 + "Proofs/FourRace.lean", "VeriTile.Bench.T06.FourStream.transferToTile", "delivery"): Q4B,
    (T06 + "Proofs/ReturnToReader.lean", "VeriTile.Bench.T06.ReturnToReader.delivery_before_publication",
     "delivery"): Q4B,
    (T06 + "Proofs/WorldRun.lean", "VeriTile.Bench.T06.WorldBarrier.pending_wait_blocked_then_fires",
     "delivery"): Q4B,
    (T06 + "TransferHandoff.lean", "VeriTile.Bench.T06.TransferHandoff.ordered", "delivery"): Q4B,
    (T06 + "Proofs/FourRace.lean", "VeriTile.Bench.T06.FourStream.transferToTile", "marker"): Q4B,
    (T06 + "Proofs/ReturnToReader.lean", "VeriTile.Bench.T06.ReturnToReader.ordered_read", "marker"): Q4B,
    (T06 + "Proofs/StreamCompletion.lean", "VeriTile.Bench.T06.ReturnToReader.after_publication", "marker"): Q4B,
    (T06 + "Proofs/StreamJudgment.lean", "VeriTile.Bench.T06.ReturnToReader.remoteHB", "marker"): Q4B,
    ("bench/dist/tutorials/T04/Proofs/QuietRaceFree.lean", "VeriTile.Bench.T04.QuietRaceFree.quiet_edge",
     "delivery"): "T04 quiet completion; its delivery wait is under `.global` reach only",
    ("VeriTile/Dist/CurrentStreamOrder/Source.lean", "VeriTile.Dist.CurrentStreamOrder.sourceCompletion",
     "marker"): "B3(b) library marker edge of the current-stream order",
    ("bench/dist/tutorials/T05/Proofs/PhysicalHB.lean", "VeriTile.Bench.T05.Aligned.Physical.countingEdge",
     "unclassified"): "transport of an existing edge to the sync-mapped history; keeps its counter, makes no new edge",
}

DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable|nonrec)\s+)*"
                  r"(theorem|lemma|def|abbrev|instance|example)\b\s*([\w.'?!]*)", re.M)
INR = r"(?:Or\.inr|\.inr)\s*(?:\(|<\||\$)?\s*"
# DirectHB's fifth disjunct; maximal runs, so a longer run (a later disjunct) is not this one.
ANCHORS = (re.compile(r"\bCountingEdge\.hb\b"),
           re.compile(rf"(?:{INR})+"),
           re.compile(r"\bright\b(?:[\s;·]*\bright\b)*"))
ASCRIPTION = re.compile(r":\s*CountingEdge\b")
BINDER = re.compile(r"(?:[({⦃\[]|∀|∃|fun\b|λ)[\w'.\s]*$")
COUNTER = re.compile(r"\.(delivered|word)\b")


def constructions(code):
    """Offsets of direct constructions in masked Lean code."""
    yield from (m.start() for m in ANCHORS[0].finditer(code))
    yield from (m.start() for m in ANCHORS[1].finditer(code) if m[0].count("inr") == 4)
    yield from (m.start() for m in ANCHORS[2].finditer(code) if len(re.findall(r"\bright\b", m[0])) == 4)
    # `have e : CountingEdge …` or a lemma whose result is one; binders only consume one.
    yield from (m.start() for m in ASCRIPTION.finditer(code) if not BINDER.search(code[max(0, m.start() - 80):m.start()]))


def kind(code, offset):
    """The counter of the anonymous constructor after the construction site."""
    window = code[offset:offset + 600]
    counter = COUNTER.search(window, max(window.find("⟨"), 0))
    return {"delivered": "delivery", "word": "marker"}[counter[1]] if counter else "unclassified"


def scan(root=ROOT):
    """Counter of (file, declaration, kind) with the first line of each key."""
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.lean"], cwd=root,
    ).decode().split("\0")
    found, lines = Counter(), {}
    for name in sorted(filter(None, files)):
        path = root / name
        if not name.startswith(SCOPE) or "tests" in Path(name).parts or not path.is_file():
            continue
        code = lean_code_mask(path.read_text())
        decls = list(DECL.finditer(code))
        for offset in sorted(set(constructions(code))):
            before = [d for d in decls if d.start() <= offset]
            decl = (before[-1][2] or before[-1][1]) if before else "?"
            qualified = ".".join((*_lean_namespace_at(code, offset), decl))
            if (name, qualified) in DEFINITION:
                continue
            key = (name, qualified, kind(code, offset))
            found[key] += 1
            lines.setdefault(key, code.count("\n", 0, offset) + 1)
    return found, lines


def check(root=ROOT, allowlist=ALLOWLIST):
    found, lines = scan(root)
    expected = Counter(allowlist.keys())
    problems = [f"{f}:{lines[f, d, k]}: unreviewed {k} counting edge in {d}"
                for (f, d, k), n in sorted((found - expected).items())]
    problems += [f"{f}: allowlisted {k} counting edge in {d} not found"
                 for (f, d, k), n in sorted((expected - found).items())]
    return problems


def main():
    problems = check()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        print("A new delivery-wait or marker edge needs review under §5.9 Q4 (b) before it is added to ALLOWLIST "
              "in scripts/check_counting_edges.py with a one-line reason; for a moved or renamed declaration, "
              "update its key.", file=sys.stderr)
        return 1
    print(f"{len(ALLOWLIST)} reviewed counting-edge constructions match the allowlist.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
