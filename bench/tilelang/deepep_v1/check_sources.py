#!/usr/bin/env python3
"""Check DeepEP v1 Part 1 (intranode dispatch) pinned source hashes, patch hunks,
line-anchor citations, boundary disclosures, and public-client hygiene (#179).

No TileScale import and no network: checks read the committed pinned source metadata
(`experiments/interp_gpu/deepep_v1/source-sha256.json`, `dispatch-release.patch`,
`DispatchVariant.md`), repository inventories (`documents/dist/DeepEPInventory.md`,
`documents/dist/EventControlFlow.md`, `documents/dist/TileScaleSubset.md`), and the
Part 1 Lean/Markdown deliverables under `bench/tilelang/deepep_v1/`.

`--self-test` mutates the vendored bytes and metadata and requires every mutation to fail.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

VENDORED = ("intranode/dispatch.py", "intranode/combine.py", "intranode/get_dispatch_layout.py")
SHA_JSON = ROOT / "experiments/interp_gpu/deepep_v1/source-sha256.json"
PATCH_FILE = ROOT / "experiments/interp_gpu/deepep_v1/dispatch-release.patch"
VARIANT_MD = ROOT / "experiments/interp_gpu/deepep_v1/DispatchVariant.md"
INVENTORY_MD = ROOT / "documents/dist/DeepEPInventory.md"
ECF_MD = ROOT / "documents/dist/EventControlFlow.md"

KERNELS_LEAN = HERE / "Kernels.lean"
CONTRACT_LEAN = HERE / "DispatchContract.lean"
NOTIFY_REPAIR_LEAN = HERE / "NotifyRepairContract.lean"
NOTIFY_PATCH_FILE = HERE / "notify-barrier-acquire.patch"
CLIENT_LEAN = HERE / "Client.lean"
REPORT_MD = HERE / "REPORT.md"

PIN_COMMIT = "9ba8a605d347f600a95d0275e2639cb00122c084"
ORIG_DISPATCH_SHA = "39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb"
PATCHED_DISPATCH_SHA = "702ab6eea39a1888f34bee2134641e4dbf3fe659a710820634c62361b7897cd4"
NOTIFY_PATCH_SHA = "de91769e064af4d461a89f97db0f2182564d5c09b34af5aae048845b468f5bea"
NOTIFY_PATCHED_DISPATCH_SHA = "8fa323d155998722f95ebb938d72234ddc8d74f12c1ba95a3000b981d4bb8edb"

EXPECTED_ORIGINAL_FILES = {
    "buffer.py": "0995a22fe843f13c3c1e51ecbe31c3ee82b33394c58bc933b84ad8501b4cdaf2",
    "deepep_utils.py": "f9a36515a811feaa96b883c5923df3092ff41ada0047b9088314dcc22a99951b",
    "internode/get_dispatch_layout.py": "8c651207ad3e45686793d1e04600f6697afdec530f60b87f8c4f44e6e04f7dd5",
    "intranode/combine.py": "3b8c8125c4522df4b0a8ad062f03e372382bcca457be2eb89acc8998b995d768",
    "intranode/dispatch.py": ORIG_DISPATCH_SHA,
    "intranode/example_intranode.py": "e2ea81b02f5de174407c3713dc894d783d78ba4c21d16d948d6a2ee41058684f",
    "intranode/get_dispatch_layout.py": "dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd",
    "intranode/test_intranode.py": "4ed4e0c7e695dd6a3f916b525f9316499d18441320e48a48d105fd108cdce17e",
}

REQUIRED_PATCH_SNIPPETS = [
    f"tile-ai/tilescale@{PIN_COMMIT}",
    "examples/distributed/deepseek_deepep/intranode/dispatch.py:429-437,508-514,671-679,737-743",
    '+                    T.ld(channel_start_offset[responsible_channel, responsible_rank], total_offset, sem="volatile", scope="sys")',
    '+                    T.ld(channel_end_offset[responsible_channel, responsible_rank], num_tokens_to_recv, sem="volatile", scope="sys")',
    '+                        T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope="sys", sem="release")',
    '+                        T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope="sys", sem="release")',
]

REQUIRED_ECF_ANCHORS = [
    "DD:37", "DD:61", "DD:70", "DD:99",
    "DD:192", "DD:201", "DD:208",
    "DD:270", "DD:314", "DD:316", "DD:334-338", "DD:363-370", "DD:412-418",
    "DD:431", "DD:432", "DD:433", "DD:434", "DD:453", "DD:471-478", "DD:511",
    "DD:547", "DD:584", "DD:586", "DD:603-607", "DD:632-639", "DD:654-660",
    "DD:673-676", "DD:695", "DD:712-719", "DD:740",
]

REQUIRED_LEAN_ANCHORS = [
    PIN_COMMIT,
    ORIG_DISPATCH_SHA,
    PATCHED_DISPATCH_SHA,
    "DD:61", "DD:70", "DD:99", "DD:201", "DD:208",
    "DD:314, 316", "DD:431, 433", "DD:432, 434",
    "DD:412", "DD:453", "DD:334", "DD:511",
    "DD:584, 586", "DD:673, 675", "DD:674, 676",
    "DD:654", "DD:695", "DD:603", "DD:740",
]


def strip_lean_comments(text: str) -> str:
    """Remove `--` line comments and nested `/- ... -/` block comments from Lean source."""
    out: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    in_str = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                in_str = False
                i += 1
            else:
                i += 1
        else:
            if ch == "-" and nxt == "-":
                while i < n and text[i] != "\n":
                    i += 1
            elif ch == "/" and nxt == "-":
                depth = 1
                i += 2
            elif ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def check_sha_table(sha_text: str, sources: dict[str, bytes]) -> None:
    data = json.loads(sha_text)
    assert data.get("original") == EXPECTED_ORIGINAL_FILES, (
        f"source-sha256.json original digests mismatch: {data.get('original')}"
    )
    for path in VENDORED:
        if hashlib.sha256(sources[path]).hexdigest() != data["original"][path]:
            raise AssertionError(f"{path}: wrong original source SHA-256")
    v1 = data.get("deepep-v1-variant-intranode-001", {})
    assert v1.get("intranode/dispatch.py") == PATCHED_DISPATCH_SHA, (
        f"patched dispatch.py SHA-256 mismatch: {v1.get('intranode/dispatch.py')}"
    )


def check_patch_and_docs(patch_text: str, variant_text: str, inv_text: str, ecf_text: str) -> None:
    for snippet in REQUIRED_PATCH_SNIPPETS:
        assert snippet in patch_text, f"dispatch-release.patch missing required snippet: {snippet!r}"
    # Both ordinary (DD:511) and cached (DD:740) head release stores must appear.
    head_rel = '+                        T.st(channel_head_idx[responsible_channel, responsible_rank], cached_channel_head_idx, scope="sys", sem="release")'
    assert patch_text.count(head_rel) == 2, (
        f"expected 2 release head stores (DD:511, DD:740) in dispatch-release.patch, got {patch_text.count(head_rel)}"
    )
    assert PIN_COMMIT in variant_text, "DispatchVariant.md missing pinned TileScale commit"
    assert PIN_COMMIT in inv_text, "DeepEPInventory.md missing pinned TileScale commit"
    assert PIN_COMMIT in ecf_text, "EventControlFlow.md missing pinned TileScale commit"
    for anchor in REQUIRED_ECF_ANCHORS:
        assert anchor in ecf_text, f"EventControlFlow.md missing dispatch anchor {anchor!r}"


def check_kernels(kernels_text: str) -> None:
    for item in REQUIRED_LEAN_ANCHORS:
        assert item in kernels_text, f"Kernels.lean missing pinned reference {item!r}"
    assert "#1606" in kernels_text and "hand-written" in kernels_text.lower(), (
        "Kernels.lean missing #1606 hand-written transcription disclosure"
    )
    assert "barrier_blocks" in kernels_text and "E-TS19" in kernels_text, (
        "Kernels.lean missing K23/K24 barrier_blocks E-TS19 boundary disclosure"
    )
    assert "notify_barrier_blocks_no_exit_acquire" in kernels_text, (
        "Kernels.lean missing barrier_blocks negative control theorem"
    )
    assert "dispatch_offset_ld_unmodified_cross_rank_negative" in kernels_text, (
        "Kernels.lean missing unmodified scope=gpu offset load negative control"
    )
    assert "dispatch_head_store_unrepaired_no_syncEdge" in kernels_text, (
        "Kernels.lean missing unrepaired relaxed head store negative control"
    )


def check_contract(contract_text: str) -> None:
    assert PIN_COMMIT in contract_text, "DispatchContract.lean missing pinned TileScale commit"
    assert "barrier_blocks" in contract_text and "E-TS19" in contract_text, (
        "DispatchContract.lean missing post-notify barrier_blocks E-TS19 boundary precondition"
    )
    assert "reach := .global" in contract_text, "DispatchContract.lean missing `reach := .global`"
    assert "gridRank _ := 1" in contract_text, "DispatchContract.lean missing `gridRank _ := 1`"
    assert "twoRankDispatch_soundLaunch" in contract_text, (
        "DispatchContract.lean missing SoundLaunch theorem"
    )
    assert "twoRankDispatch_implementsAll" in contract_text, (
        "DispatchContract.lean missing unconditional ImplementsAll theorem"
    )
    assert "neg_unrepairedHeadMode_dataRace" in contract_text, (
        "DispatchContract.lean missing G2(a) DataRace negative control"
    )
    assert "neg_unmodifiedOffsetLd_dataRace" in contract_text, (
        "DispatchContract.lean missing A7 DataRace negative control"
    )
    assert "MoEDispatch" in contract_text, "DispatchContract.lean missing frozen MoEDispatch bridge"


def check_client(client_text: str) -> None:
    code = strip_lean_comments(client_text)
    assert not re.search(r"\bopen\s+private\b", code), "Client.lean must not use `open private`"
    assert "#axiomsClean" in code, "Client.lean missing #axiomsClean checks"
    assert "#print_trust_assumptions" in code, "Client.lean missing #print_trust_assumptions checks"
    assert "twoRankDispatch_soundLaunch" in code, "Client.lean missing SoundLaunch audit"
    assert "twoRankDispatch_correct" in code, "Client.lean missing twoRankDispatch_correct audit"


HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_unified_patch(orig_text: str, patch_text: str) -> str:
    """Apply a single-file unified diff strictly (context lines must match verbatim)."""
    orig_lines = orig_text.splitlines(keepends=True)
    patch_lines = patch_text.splitlines(keepends=True)
    out: list[str] = []
    idx = 0
    i = 0
    saw_hunk = False
    while i < len(patch_lines):
        m = HUNK_RE.match(patch_lines[i])
        if not m:
            i += 1
            continue
        saw_hunk = True
        old_start = int(m.group(1)) - 1
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        new_count = int(m.group(4)) if m.group(4) is not None else 1
        assert old_start >= idx, f"overlapping patch hunk at line {old_start + 1}"
        out.extend(orig_lines[idx:old_start])
        idx = old_start
        i += 1
        seen_old = 0
        seen_new = 0
        while i < len(patch_lines) and (seen_old < old_count or seen_new < new_count):
            pl = patch_lines[i]
            if pl.startswith(" "):
                assert idx < len(orig_lines) and orig_lines[idx] == pl[1:], (
                    f"patch context mismatch at line {idx + 1}: {pl[1:]!r}"
                )
                out.append(orig_lines[idx])
                idx += 1
                seen_old += 1
                seen_new += 1
            elif pl.startswith("-"):
                assert idx < len(orig_lines) and orig_lines[idx] == pl[1:], (
                    f"patch deletion mismatch at line {idx + 1}: {pl[1:]!r}"
                )
                idx += 1
                seen_old += 1
            elif pl.startswith("+"):
                out.append(pl[1:])
                seen_new += 1
            else:
                raise AssertionError(f"unexpected patch line: {pl!r}")
            i += 1
        assert seen_old == old_count and seen_new == new_count, "hunk line count mismatch"
    assert saw_hunk, "patch contains no hunks"
    out.extend(orig_lines[idx:])
    return "".join(out)


def check_notify_repair(
    notify_patch_bytes: bytes,
    orig_dispatch_bytes: bytes,
    notify_lean_text: str,
    report_text: str,
) -> None:
    actual_patch_sha = hashlib.sha256(notify_patch_bytes).hexdigest()
    assert actual_patch_sha == NOTIFY_PATCH_SHA, (
        f"notify-barrier-acquire.patch SHA-256 mismatch: expected {NOTIFY_PATCH_SHA}, got {actual_patch_sha}"
    )
    patch_text = notify_patch_bytes.decode("utf-8")
    assert PIN_COMMIT in patch_text, "notify-barrier-acquire.patch missing pinned commit"
    patched_text = apply_unified_patch(orig_dispatch_bytes.decode("utf-8"), patch_text)
    actual_patched_sha = hashlib.sha256(patched_text.encode("utf-8")).hexdigest()
    assert actual_patched_sha == NOTIFY_PATCHED_DISPATCH_SHA, (
        f"patched dispatch.py (notify-barrier-acquire) SHA-256 mismatch: expected "
        f"{NOTIFY_PATCHED_DISPATCH_SHA}, got {actual_patched_sha}"
    )
    acq_call = 'T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")'
    assert patched_text.count(acq_call) == 3, (
        f"expected 3 explicit system acquire calls (DD:70, DD:99, DD:208) in patched dispatch.py, "
        f"got {patched_text.count(acq_call)}"
    )
    for required in [
        PIN_COMMIT,
        NOTIFY_PATCH_SHA,
        NOTIFY_PATCHED_DISPATCH_SHA,
        "notify-barrier-acquire.patch",
        "DD:70, 99, 208",
        "DD:347–349",
        "DD:616",
        "DD:841",
        "repairedBarrierBlocksLower",
        "k24PeerProbeLaunch",
    ]:
        assert required in notify_lean_text, (
            f"NotifyRepairContract.lean missing required anchor/disclosure {required!r}"
        )
    for required in [
        "notify-barrier-acquire.patch",
        NOTIFY_PATCH_SHA,
        NOTIFY_PATCHED_DISPATCH_SHA,
        "repairedBarrierBlocksLower",
        "k24PeerProbeLaunch",
        "DD:841",
    ]:
        assert required in report_text, (
            f"REPORT.md missing required #2599 patch/disclosure {required!r}"
        )


def check_report(report_text: str) -> None:
    for required in [
        PIN_COMMIT,
        ORIG_DISPATCH_SHA,
        PATCHED_DISPATCH_SHA,
        "#1606",
        "hand-written",
        "barrier_blocks",
        "E-TS19",
        "TargetLedger.md",
        "dispatch-release.patch",
        "MoEDispatch",
        "DD:70", "DD:99", "DD:208",
        "DD:314", "DD:412", "DD:432", "DD:453", "DD:511",
        "DD:584", "DD:654", "DD:674", "DD:695", "DD:740",
    ]:
        assert required in report_text, f"REPORT.md missing required disclosure/anchor {required!r}"


def run_all(
    sha_text: str,
    sources: dict[str, bytes],
    patch_text: str,
    notify_patch_bytes: bytes,
    variant_text: str,
    inv_text: str,
    ecf_text: str,
    kernels_text: str,
    contract_text: str,
    notify_lean_text: str,
    client_text: str,
    report_text: str,
) -> None:
    check_sha_table(sha_text, sources)
    check_patch_and_docs(patch_text, variant_text, inv_text, ecf_text)
    check_kernels(kernels_text)
    check_contract(contract_text)
    check_notify_repair(
        notify_patch_bytes,
        sources["intranode/dispatch.py"],
        notify_lean_text,
        report_text,
    )
    check_client(client_text)
    check_report(report_text)


def self_test(
    sha_text: str,
    sources: dict[str, bytes],
    patch_text: str,
    notify_patch_bytes: bytes,
    variant_text: str,
    inv_text: str,
    ecf_text: str,
    kernels_text: str,
    contract_text: str,
    notify_lean_text: str,
    client_text: str,
    report_text: str,
) -> None:
    mutations = [
        (
            "corrupted original dispatch.py SHA-256",
            dict(sha_text=sha_text.replace(ORIG_DISPATCH_SHA, "0" * 64, 1)),
        ),
        (
            "corrupted patched dispatch.py SHA-256",
            dict(sha_text=sha_text.replace(PATCHED_DISPATCH_SHA, "f" * 64, 1)),
        ),
        (
            "missing DD:511/DD:740 release head store in patch",
            dict(patch_text=patch_text.replace('sem="release"', 'sem="relaxed"', 1)),
        ),
        (
            "corrupted notify-barrier-acquire.patch acquire semantics",
            dict(
                notify_patch_bytes=notify_patch_bytes.replace(
                    b'sem="acquire"', b'sem="relaxed"', 1
                )
            ),
        ),
        (
            "broken DD:347-349 anchor in NotifyRepairContract.lean",
            dict(notify_lean_text=notify_lean_text.replace("DD:347–349", "DD:999–999")),
        ),
        (
            "corrupted notify-barrier-acquire.patch SHA-256 in REPORT.md",
            dict(report_text=report_text.replace(NOTIFY_PATCH_SHA, "a" * 64)),
        ),
        (
            "broken DD:511 anchor in Kernels.lean",
            dict(kernels_text=kernels_text.replace("DD:511", "DD:999")),
        ),
        (
            "injected `open private` in Client.lean",
            dict(client_text="open private foo from Bar\n" + client_text),
        ),
        (
            "removed barrier_blocks E-TS19 boundary disclosure in REPORT.md",
            dict(report_text=report_text.replace("E-TS19", "E-XXXX")),
        ),
        (
            "removed #1606 hand-written disclosure in REPORT.md",
            dict(report_text=report_text.replace("#1606", "#0000")),
        ),
    ]
    for path in VENDORED:
        changed = {**sources, path: sources[path] + b"# changed\n"}
        mutations.append((f"changed vendored {path}", dict(sources=changed)))
    base = dict(
        sources=sources,
        sha_text=sha_text,
        patch_text=patch_text,
        notify_patch_bytes=notify_patch_bytes,
        variant_text=variant_text,
        inv_text=inv_text,
        ecf_text=ecf_text,
        kernels_text=kernels_text,
        contract_text=contract_text,
        notify_lean_text=notify_lean_text,
        client_text=client_text,
        report_text=report_text,
    )
    for label, overrides in mutations:
        mutated = {**base, **overrides}
        assert any(mutated[k] != base[k] for k in overrides), (
            f"self-test {label!r}: mutation did not apply"
        )
        try:
            run_all(**mutated)
        except AssertionError:
            print(f"self-test [{label}]: rejected")
            continue
        raise SystemExit(f"self-test [{label}]: unexpectedly accepted")


def main() -> None:
    args = dict(
        sha_text=SHA_JSON.read_text(),
        sources={path: (HERE / path).read_bytes() for path in VENDORED},
        patch_text=PATCH_FILE.read_text(),
        notify_patch_bytes=NOTIFY_PATCH_FILE.read_bytes(),
        variant_text=VARIANT_MD.read_text(),
        inv_text=INVENTORY_MD.read_text(),
        ecf_text=ECF_MD.read_text(),
        kernels_text=KERNELS_LEAN.read_text(),
        contract_text=CONTRACT_LEAN.read_text(),
        notify_lean_text=NOTIFY_REPAIR_LEAN.read_text(),
        client_text=CLIENT_LEAN.read_text(),
        report_text=REPORT_MD.read_text(),
    )
    run_all(**args)
    print(
        f"deepep_v1 Part 1 source check ok: pin {PIN_COMMIT[:8]}, "
        f"{len(EXPECTED_ORIGINAL_FILES)} original digests, {len(VENDORED)} local copies and patched dispatch.py digest verified, "
        f"{len(REQUIRED_ECF_ANCHORS)} EventControlFlow anchors, "
        f"zero `open private` in Client.lean, #1606 & E-TS19 disclosures verified"
    )
    if "--self-test" in sys.argv:
        self_test(**args)


if __name__ == "__main__":
    main()
