"""Check that every direct `CountingEdge` construction in the benchmark and library is reviewed.

A counting edge on a `.delivered` counter is the delivery-wait route: a wait on the
issuer's delivery count orders the transfer's delivery before the waiter. One on a
`.word` counter with `.shmem` mode is a `signal` edge (NVSHMEM signal word); any other
`.word` counter is a `marker` edge. The owner's §5.9 Q4 (b) decision (2026-12-07) fixes
the reviewed sites: the six delivery and four marker edges of the §5.9 sign package §3,
plus the other reviewed constructions listed below. A new one fails, and so does a
listed one that is no longer found. The scan covers `bench/`, `VeriTile/` and the
`tests/` modules they import, directly or transitively.

It sees `CountingEdge.hb` (also `@…CountingEdge.hb`), a non-binder `: CountingEdge` or
`show CountingEdge` ascription (which also covers `(… : CountingEdge …).hb`), and the
DirectHB disjunct reached by exactly four `Or.inr`/`.inr`/`Or.intro_right` (with
`apply`/`refine`/`exact`, `<|`, `$`, `?_` between them) or four `right` (`;`, `<;>`,
`iterate N right`). `e.hb` on a variable is not counted: an ascribed one is already
counted once at its ascription, and other `.hb` dot calls cannot be told apart in text.

shortcut: this is a text scan. It misses a wrapper lemma that takes `(e : CountingEdge …)`
and uses `e.hb` while its callers pass `⟨…⟩`, `Or.inr ∘ …` chains, and automation such as
`simp_all [DirectHB]`. Callers of an allowlisted generic lemma are not gated either
(`sourceCompletion` is used in T08 `MeshHandoff.lean`, `streamEdge` in T05
`BarrierSpec.lean`). Scanning the elaborated proof terms in Lean for `CountingEdge`
constructions would close this.
"""
from collections import Counter
import functools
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
T04 = "bench/dist/tutorials/T04/"
Q4B = "§5.9 sign package §3, owner decision Q4 (b) 2026-12-07"
# A value is a reason (one expected match) or (reason, n) for a declaration the scan matches n times.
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
     "marker"): "B3(b) library marker edge of the current-stream order; its callers (T08 MeshHandoff) are not gated",
    ("tests/lean/dist/Tutorial05Stream.lean", "VeriTile.Tests.T05Pilot.Stream.streamEdge", "marker"):
        "generic T05 marker-edge lemma used by the K11 BarrierSpec proof; outside §5.9",
    ("bench/dist/tutorials/T05/Proofs/PhysicalHB.lean", "VeriTile.Bench.T05.Aligned.Physical.countingEdge",
     "unclassified"): "transport of an existing edge to the sync-mapped history; keeps its counter, makes no new edge",
    # Coordinator decision on #1536 (2026-12-12), review on #1539.
    (T06 + "Proofs/FullHostPadding.lean", "VeriTile.Bench.T06.FullHost.Expanded.Pad.count", "unclassified"):
        "#1536 FullHost padding: transport of an existing edge through a strictly monotone history embedding; "
        "same counter, events, comparison and reach; inserted occurrences are empty segments or rank-local "
        "acquires (Passive.onlyAddsTo)",
    (T06 + "Proofs/FullHostPadding.lean", "VeriTile.Bench.T06.FullHost.Expanded.Pad.direct", "unclassified"):
        "#1536 FullHost padding: DirectHB disjunct-wise transport; the CountingEdge disjunct is Pad.count",
    # Coordinator decision on #1751 (2026-12-15, #1536 precedent), review comment 7727155045.
    ("bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/RepairedHistOff.lean", "VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.HistEqOff.countingEdge_rev",
     "unclassified"):
        "#1534 D3 R rows: transport of an existing model edge to the HistEqOff-related lowered history; "
        "same positions, events and counter; the window's onlyAddsTo carries over because the lowered "
        "history writes less; no new edge",
    ("bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/RepairedHistOff.lean", "VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim.HistEqOff.directHB_rev",
     "unclassified"):
        "#1534 D3 R rows: DirectHB disjunct-wise transport to the HistEqOff-related lowered history; "
        "the CountingEdge disjunct is HistEqOff.countingEdge_rev",
    # Coordinator decision on #1703 (2026-12-15, #1536 precedent), review comment 7752102102.
    ("bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/ComposedWideHB.lean",
     "VeriTile.Bench.AllToAllVdev2DOffset.Composed.wide_count", "unclassified"):
        "#1703 D2 composed launch: transport of an existing per-thread edge to the scratch-widened history; "
        "same counter, no new edge",
    ("bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/ComposedWideHB.lean",
     "VeriTile.Bench.AllToAllVdev2DOffset.Composed.wide_direct", "unclassified"):
        "#1703 D2 composed launch: DirectHB disjunct-wise transport; the CountingEdge disjunct is wide_count",
    # Coordinator decision on #1472 (2026-12-16, tier A), site review on #1845.
    ("bench/dist/moe/all_to_all_single_2d/Proofs/GridDelivery.lean",
     "VeriTile.Bench.MoeAllToAllSingle2D.Grid.delivery_counted", "delivery"):
        "#1472 D1 shared issuer, one launch: a delivery before the fired mid-call GE wait on the same physical "
        "issuer's full delivery count; add-only window from delivery_only_adds; both §5.9 admissions kept; "
        "observer-local cells at .ownRank",
    # owner decision on #1377 (2026-12-10): all four allowed; the two generic transports are private
    (T04 + "Proofs/WholeCorrect.lean", "VeriTile.Bench.T04.WholeCorrect.counting_transfer", "unclassified"):
        "#1373, K6 whole/projection only: transport of an existing projection edge to the HistMatch-matched whole "
        "history; same positions, bump, counter and wait, waiter only the same-rank CTA for the b1 quiet",
    (T04 + "Proofs/WholeCorrect.lean", "VeriTile.Bench.T04.WholeCorrect.direct_transfer", "delivery"):
        "#1373, K6 whole/projection only: CountingEdge disjunct of a projection DirectHB passed to counting_transfer",
    (T04 + "Proofs/WholeDrop.lean", "VeriTile.Bench.T04.WholeDrop.counting_transfer_bwd", "unclassified"):
        "#1373, K6 whole/projection only: converse transport, whole edge to the matched projection edge, "
        "used only for the drop-quiet race",
    (T04 + "Proofs/WholeDrop.lean", "VeriTile.Bench.T04.WholeDrop.direct_transfer_bwd", "delivery"):
        "#1373, K6 whole/projection only: CountingEdge disjunct of a whole DirectHB passed to counting_transfer_bwd",
    # Owner decision (2026-12-14, #1562 comment 7685171843, option (a)):
    # the first entry for an NVSHMEM signal word with multiple senders and EQ (not a marker).
    ("bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/SourceExactHB.lean",
     "VeriTile.Bench.MoeAllToAllInterNode.SourceExactHB.hb_meta_counting", "signal"):
        "#1534 D3 source-exact launch (owner decision 2026-12-14, option (a)): "
        "the first entry for an NVSHMEM signal word with multiple senders and EQ "
        "(signal_pad[0], 8 release ADD 1 metadata puts waited EQ 8 at C3 on the destination rank)",
    # Coordinator decision on #1794 (2026-12-16 13:42 UTC, tier A), landing entry from #1841.
    ("bench/dist/tutorials/T05/Proofs/OwnRank.lean", "VeriTile.Bench.T05.BF16.OwnRank.direct", "unclassified"):
        "#1794 K10 transports an existing DirectHB counting disjunct to ownRank, preserving endpoints, counter and history under no SHMEM acquire",
    ("bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean", "VeriTile.Bench.MoeReduceAR.OwnRank.SameExec.directHB_of_noShmem",
     "unclassified"):
        "#1794 D5 ownRank companion: DirectHB disjunct-wise transport between launches that differ only in reach, "
        "on histories without .shmem events; same counter, events and comparison; no new edge",
    # Coordinator decision on #1472 (2026-12-17, tier A, option (a)), site reviews of #2010 and #2019.
    ("bench/dist/moe/all_to_all_single_2d/Proofs/ReceiveStreamOrder.lean",
     "VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow.delivery_worker_hb", "delivery"): (
        "#1472 D1 distributed receivers, staged input: delivery before the fired mid-call GE wait on the same "
        "physical issuer's full delivery count; add-only window from delivery_only_adds; B3(b) handoff to the "
        "receiving CTA through sourceCompletion (midUse); observer-local cells at .ownRank; §5.9 Call.RunAdmitted "
        "on this launch is #2024 (Mixed.receiver_correct), not this declaration; this staged-input launch has no "
        "D1:177 copy, and where the §5.9 copy route (D1:177 copy, B3(b) mark, counted put) is present, in the "
        "combined launch, it is unused by the proof (case split in MixedRace.drf); two matches (statement and "
        "construction)", 2),
    ("bench/dist/moe/all_to_all_single_2d/Proofs/MixedStream.lean",
     "VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed.delivery_worker_hb", "delivery"): (
        "#1472 D1 combined launch from unstaged input: same edge as Shadow.delivery_worker_hb; add-only window "
        "from Index.adds over the erased staging actions; orders only the counted transfer's payload, not the "
        "D1:177 copy (staging to delivery is B3(b), program order and initiation-to-delivery); observer-local "
        "cells at .ownRank; §5.9 Call.RunAdmitted on this launch is #2024 (Mixed.combined_correct), not this "
        "declaration; the §5.9 copy route (D1:177 copy, B3(b) mark, counted put) is present in the launch but "
        "unused by the proof (case split in MixedRace.drf); two matches (statement and construction)", 2),
    # Coordinator decision on #1860 (2026-12-16 19:43 UTC, tier A, option (a)), landing entry from PR #1900.
    (T06 + "Proofs/Nodes/Order.lean", "VeriTile.Bench.T06.Nodes.Grid.delivery_hb_wait", "delivery"):
        "Section 5.9 Q4(b): SHMEM release add, acquire GE wait at N-1, add-only interval, destination rank, no new rule",
}

DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable|nonrec)\s+)*"
                  r"(theorem|lemma|def|abbrev|instance|example)\b\s*([\w.'?!]*)", re.M)
INR = r"(?:(?:apply|refine|exact)\s+)?(?:Or\.inr|\.inr|Or\.intro_right(?:\s+_)?)\b\s*(?:\(|<\||\$|\?_)?[\s;·]*"
RIGHT = r"(?:\biterate\s+\d+\s+)?(?<![.\w])right\b(?:[\s;·]|<;>)*"
# DirectHB's fifth disjunct; maximal runs, so a longer run (a later disjunct) is not this one.
ANCHORS = (re.compile(r"\bCountingEdge\.hb\b"), re.compile(rf"(?:{INR})+"), re.compile(rf"(?:{RIGHT})+"))
ASCRIPTION = re.compile(r"(?::|\bshow)\s*CountingEdge\b")
IMPORT = re.compile(r"^(?:(?:public|meta|private)\s+)*import\s+(.*)$", re.M)
BINDER = re.compile(r"(?:[({⦃\[]|∀|∃|fun\b|λ)[\w'.\s]*$")
COUNTER = re.compile(r"\.(delivered|word)\b")


def constructions(code):
    """Offsets of direct constructions in masked Lean code."""
    yield from (m.start() for m in ANCHORS[0].finditer(code))
    yield from (m.start() for m in ANCHORS[1].finditer(code) if len(re.findall(r"inr|intro_right", m[0])) == 4)
    yield from (m.start() for m in ANCHORS[2].finditer(code)
                if sum(int(n or 1) for n in re.findall(r"(?:iterate\s+(\d+)\s+)?right\b", m[0])) == 4)
    # `have e : CountingEdge …`, `show CountingEdge …` or a lemma whose result is one; binders only consume one.
    yield from (m.start() for m in ASCRIPTION.finditer(code)
                if m[0].startswith("show") or not BINDER.search(code[max(0, m.start() - 80):m.start()]))


def kind(code, offset):
    """The counter of the anonymous constructor after the construction site."""
    window = code[offset:offset + 600]
    counter = COUNTER.search(window, max(window.find("⟨"), 0))
    if not counter:
        return "unclassified"
    if counter[1] == "delivered":
        return "delivery"
    after = window[counter.end():]
    end = after.find("⟩")
    tail = after[:end] if end != -1 else after[:160]
    return "signal" if re.search(r"\.shmem\b", tail) else "marker"


def scope(names, code):
    """`bench/` and `VeriTile/` files and the `tests/` modules in their import closure."""
    modules = {name[:-len(".lean")].replace("/", "."): name for name in names}
    pending = [name for name in names if name.startswith(SCOPE)]
    reached = set(pending)
    while pending:
        for line in IMPORT.findall(code(pending.pop())):
            for module in line.replace("«", "").replace("»", "").split():
                name = modules.get(module)
                if name and name not in reached:
                    reached.add(name)
                    pending.append(name)
    return {name for name in reached if name.startswith(SCOPE + ("tests/",))}


def scan(root=ROOT):
    """Counter of (file, declaration, kind) with the first line of each key."""
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.lean"], cwd=root,
    ).decode().split("\0")
    names = [name for name in files if name and (root / name).is_file()]
    masked = functools.cache(lambda name: lean_code_mask((root / name).read_text()))
    found, lines = Counter(), {}
    for name in sorted(scope(names, masked)):
        code = masked(name)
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
    expected = Counter({key: value[1] if isinstance(value, tuple) else 1 for key, value in allowlist.items()})
    problems = [f"{f}:{lines[f, d, k]}: unreviewed {k} counting edge in {d}"
                for (f, d, k), n in sorted((found - expected).items())]
    problems += [f"{f}: allowlisted {k} counting edge in {d} not found"
                 for (f, d, k), n in sorted((expected - found).items())]
    return problems


def main():
    problems = check()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        print("A new delivery-wait, signal, or marker edge needs review under §5.9 Q4 (b) before it is added to ALLOWLIST "
              "in scripts/check_counting_edges.py with a one-line reason; for a moved or renamed declaration, "
              "update its key.", file=sys.stderr)
        return 1
    print(f"{len(ALLOWLIST)} reviewed counting-edge constructions match the allowlist.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
