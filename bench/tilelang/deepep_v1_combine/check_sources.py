#!/usr/bin/env python3
"""Verify TileScale 9ba8a605 DeepEP v1 Part 2 (K22/K27/K28) source pins, patches, and disclosures."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

PIN_COMMIT = "9ba8a605d347f600a95d0275e2639cb00122c084"
COMBINE_CTA_CU_SHA256 = "efd51079bc674e76309fde260b6e8a1d11bad122e057cad72cec023de283460f"
NOTIFY_COMBINE_PATCH_SHA256 = "de9af494b1dee71e0e11e6c257fc3fa443d7bd38689cf2633f07c210b86014ca"
NOTIFY_PATCHED_COMBINE_SHA256 = "53431e616b5a1afb48890b16d94600d16870bf4496770eb5d80c62bf87a9dd15"
LAYOUT_BARRIERS_PATCH_SHA256 = "6c3785bf8de3a7ea21ca19f6709cf72c280113f6d992e13313f9b5bd5dca3a00"
LAYOUT_PATCHED_SHA256 = "bb09e4ddfa604895ebc9ea944f2721ab17e48281c8d3706650612e6616b90ebc"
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
        if old_start < idx:
            raise ValueError(f"overlapping patch hunk at line {old_start + 1}")
        out.extend(orig_lines[idx:old_start])
        idx = old_start
        i += 1
        seen_old = 0
        seen_new = 0
        while i < len(patch_lines) and (seen_old < old_count or seen_new < new_count):
            pl = patch_lines[i]
            if pl.startswith(" "):
                if idx >= len(orig_lines) or orig_lines[idx] != pl[1:]:
                    raise ValueError(f"patch context mismatch at line {idx + 1}: {pl[1:]!r}")
                out.append(orig_lines[idx])
                idx += 1
                seen_old += 1
                seen_new += 1
            elif pl.startswith("-"):
                if idx >= len(orig_lines) or orig_lines[idx] != pl[1:]:
                    raise ValueError(f"patch deletion mismatch at line {idx + 1}: {pl[1:]!r}")
                idx += 1
                seen_old += 1
            elif pl.startswith("+"):
                out.append(pl[1:])
                seen_new += 1
            else:
                raise ValueError(f"unexpected patch line: {pl!r}")
            i += 1
        if seen_old != old_count or seen_new != new_count:
            raise ValueError("hunk line count mismatch")
    if not saw_hunk:
        raise ValueError("patch contains no hunks")
    out.extend(orig_lines[idx:])
    return "".join(out)

EXPECTED_SOURCE_DIGESTS = {
    ("original", "intranode/get_dispatch_layout.py"):
        "dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd",
    ("original", "intranode/combine.py"):
        "3b8c8125c4522df4b0a8ad062f03e372382bcca457be2eb89acc8998b995d768",
    ("deepep-v1-variant-intranode-001", "intranode/combine.py"):
        "1119b0f643bc667f026ad56290f56b944940ac44d74ac46996da653dba615df9",
    ("deepep-v1-variant-intranode-002", "intranode/combine.py"):
        "83efd6d7c0077b1bf77025326c9ad91e356448b7a85a8b772011e7108a91067a",
}


def strip_lean_comments(text: str) -> str:
    """Strip Lean `--` line comments and nested `/- ... -/` block comments."""
    out: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    in_str = False
    while i < n:
        ch = text[i]
        if depth > 0:
            if ch == "/" and i + 1 < n and text[i + 1] == "-":
                depth += 1
                i += 2
            elif ch == "-" and i + 1 < n and text[i + 1] == "/":
                depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "-":
            depth = 1
            i += 2
        elif ch == "-" and i + 1 < n and text[i + 1] == "-":
            while i < n and text[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def load_bundle(root: Path = ROOT, here: Path = HERE) -> dict[str, str]:
    deepep_dir = root / "experiments/interp_gpu/deepep_v1"
    return {
        "source_sha256": (deepep_dir / "source-sha256.json").read_text(encoding="utf-8"),
        "combine_cta_cu": (deepep_dir / "combine-cta.cu").read_text(encoding="utf-8"),
        "combine_cta_patch": (deepep_dir / "combine-cta.patch").read_text(encoding="utf-8"),
        "dispatch_release_patch": (deepep_dir / "dispatch-release.patch").read_text(encoding="utf-8"),
        "combine_variant_md": (deepep_dir / "CombineVariant.md").read_text(encoding="utf-8"),
        "event_cf": (root / "documents/dist/EventControlFlow.md").read_text(encoding="utf-8"),
        "kernels": (here / "Kernels.lean").read_text(encoding="utf-8"),
        "contract": (here / "CombineContract.lean").read_text(encoding="utf-8"),
        "proofs": (here / "Proofs.lean").read_text(encoding="utf-8"),
        "notify_combine": (here / "NotifyCombineContract.lean").read_text(encoding="utf-8"),
        "notify_combine_patch": (here / "notify-combine-barrier-acquire.patch").read_text(
            encoding="utf-8"
        ),
        "orig_combine_py": (
            root / "bench/tilelang/deepep_v1/intranode/combine.py"
        ).read_text(encoding="utf-8"),
        "orig_layout_py": (
            root / "bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py"
        ).read_text(encoding="utf-8"),
        "layout_barriers_patch": (here / "layout-explicit-barriers.patch").read_text(
            encoding="utf-8"
        ),
        "end_to_end": (here / "EndToEnd.lean").read_text(encoding="utf-8"),
        "end_to_end_report": (here / "END_TO_END_REPORT.md").read_text(encoding="utf-8"),
        "client": (here / "Client.lean").read_text(encoding="utf-8"),
        "report": (here / "REPORT.md").read_text(encoding="utf-8"),
    }


def check_bundle(bundle: dict[str, str]) -> None:
    # 1. Pinned source-sha256.json digests
    digests = json.loads(bundle["source_sha256"])
    for (section, relpath), expected in EXPECTED_SOURCE_DIGESTS.items():
        actual = digests.get(section, {}).get(relpath)
        if actual != expected:
            raise ValueError(
                f"source-sha256.json mismatch for {section}/{relpath}: expected {expected}, got {actual}"
            )

    # 2. Pinned combine-cta.cu SHA-256
    actual_cu_sha = sha256(bundle["combine_cta_cu"].encode("utf-8")).hexdigest()
    if actual_cu_sha != COMBINE_CTA_CU_SHA256:
        raise ValueError(
            f"combine-cta.cu SHA-256 mismatch: expected {COMBINE_CTA_CU_SHA256}, got {actual_cu_sha}"
        )

    # 3. combine-cta.patch pin & G3 CTA-scope hunks (DC:230..350)
    cta_patch = bundle["combine_cta_patch"]
    for needle in (
        PIN_COMMIT,
        'warp_retired = T.alloc_shared([warps], "int32", scope="shared")',
        'T.ld(warp_retired[i], retired_i, sem="acquire", scope="cta")',
        'T.ld(warp_channel_head_idx[i, lane_id], head_i, sem="acquire", scope="cta")',
        'T.st(warp_channel_head_idx[warp_id, lane_id],',
        'sem="release", scope="cta")',
        'T.st(warp_retired[warp_id], 1, sem="release", scope="cta")',
    ):
        if needle not in cta_patch:
            raise ValueError(f"combine-cta.patch missing required G3 anchor: {needle}")

    # 4. dispatch-release.patch pin & G2(a) DC:265 channel_head_idx release hunk
    rel_patch = bundle["dispatch_release_patch"]
    for needle in (
        PIN_COMMIT,
        "--- a/intranode/combine.py",
        '-                            T.st(channel_head_idx[responsible_channel, lane_id], min_head, sem="relaxed", scope="sys")',
        '+                            T.st(channel_head_idx[responsible_channel, lane_id], min_head, sem="release", scope="sys")',
    ):
        if needle not in rel_patch:
            raise ValueError(f"dispatch-release.patch missing required G2(a) anchor: {needle}")

    # 5. CombineVariant.md digest anchor
    if COMBINE_CTA_CU_SHA256 not in bundle["combine_variant_md"]:
        raise ValueError("CombineVariant.md missing combine-cta.cu SHA-256")

    # 6. EventControlFlow.md anchors for K22, K27, and K28
    ecf = bundle["event_cf"]
    for needle in (
        "| K22 | `get_dispatch_layout_main` (`DL:78`)",
        "| K27 | `cached_notify_combine_main` (`DC:25`)",
        "| K28 | `combine_main` (`DC:120`)",
        "| `DC:36` | `T.sync_blocks(barrier_signal)`",
        "| `DC:39` | `T.barrier_blocks(barrier_signal)`",
        "| `DC:253` | `T.ld(channel_tail_idx[responsible_channel, lane_id], sem=\"acquire\", scope=\"sys\")`",
        "| `DC:255` | `T.st(shared_channel_tail_idx[lane_id], sem=\"release\", scope=\"cta\")`",
        "| `DC:265` | `T.st(channel_head_idx[...], sem=\"relaxed\", scope=\"sys\")`",
        "| `DC:284` | `T.ld(shared_channel_tail_idx[lane_id], sem=\"acquire\", scope=\"cta\")`",
    ):
        if needle not in ecf:
            raise ValueError(f"EventControlFlow.md missing required K22/K27/K28 anchor: {needle}")

    # 7. Disclosures in Kernels.lean, CombineContract.lean, Proofs.lean, REPORT.md
    for name, text, needles in (
        (
            "Kernels.lean",
            bundle["kernels"],
            (
                PIN_COMMIT,
                COMBINE_CTA_CU_SHA256,
                "#1606",
                "E-TS19",
                "T.barrier_blocks",
                "DL:78–154",
                "deepep_v1_calls_read_by_main_rows",
            ),
        ),
        (
            "CombineContract.lean",
            bundle["contract"],
            ("PostK27Boundary", "E-TS19", "T.barrier_blocks", "#636", "combineSoundLaunch"),
        ),
        (
            "Proofs.lean",
            bundle["proofs"],
            (
                "twoRankCombine_drf",
                "twoRankCombine_noFault",
                "twoRankCombine_implementsAll",
                "twoRankCombine_canCompleteFromEveryPrefix",
            ),
        ),
        (
            "REPORT.md",
            bundle["report"],
            (
                PIN_COMMIT,
                COMBINE_CTA_CU_SHA256,
                "#1606",
                "E-TS19",
                "T.barrier_blocks",
                "DL:78–154",
                "deepep_v1_calls_read_by_main_rows",
                "moeCombine_of_moeDispatch",
                "twoRankCombine_implementsAll",
                "dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd",
                "3b8c8125c4522df4b0a8ad062f03e372382bcca457be2eb89acc8998b995d768",
                "83efd6d7c0077b1bf77025326c9ad91e356448b7a85a8b772011e7108a91067a",
            ),
        ),
    ):
        for needle in needles:
            if needle not in text:
                raise ValueError(f"{name} missing required disclosure/anchor: {needle}")

    # 8. Repaired K27 barrier-exit acquire patch, patched combine.py digest, and NotifyCombineContract.lean anchors
    nc_patch = bundle["notify_combine_patch"]
    actual_nc_patch_sha = sha256(nc_patch.encode("utf-8")).hexdigest()
    if actual_nc_patch_sha != NOTIFY_COMBINE_PATCH_SHA256:
        raise ValueError(
            f"notify-combine-barrier-acquire.patch SHA-256 mismatch: expected "
            f"{NOTIFY_COMBINE_PATCH_SHA256}, got {actual_nc_patch_sha}"
        )
    if PIN_COMMIT not in nc_patch:
        raise ValueError("notify-combine-barrier-acquire.patch missing pinned commit")
    patched_combine = apply_unified_patch(bundle["orig_combine_py"], nc_patch)
    actual_patched_combine_sha = sha256(patched_combine.encode("utf-8")).hexdigest()
    if actual_patched_combine_sha != NOTIFY_PATCHED_COMBINE_SHA256:
        raise ValueError(
            f"patched combine.py (notify-combine-barrier-acquire) SHA-256 mismatch: expected "
            f"{NOTIFY_PATCHED_COMBINE_SHA256}, got {actual_patched_combine_sha}"
        )
    acq_call = 'T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")'
    if patched_combine.count(acq_call) != 1:
        raise ValueError(
            f"expected 1 explicit system acquire call (DC:39) in patched combine.py, "
            f"got {patched_combine.count(acq_call)}"
        )
    for name, text, needles in (
        (
            "NotifyCombineContract.lean",
            bundle["notify_combine"],
            (
                PIN_COMMIT,
                NOTIFY_COMBINE_PATCH_SHA256,
                NOTIFY_PATCHED_COMBINE_SHA256,
                "notify-combine-barrier-acquire.patch",
                "DC:25–71",
                "DC:39",
                "DC:51–69",
                "DC:56",
                "repairedBarrierBlocksLower",
                "k27PeerProbeLaunch",
            ),
        ),
        (
            "REPORT.md (#2599)",
            bundle["report"],
            (
                "notify-combine-barrier-acquire.patch",
                NOTIFY_COMBINE_PATCH_SHA256,
                NOTIFY_PATCHED_COMBINE_SHA256,
                "repairedBarrierBlocksLower",
                "k27PeerProbeLaunch",
                "DC:34–69",
                "DC:56",
            ),
        ),
    ):
        for needle in needles:
            if needle not in text:
                raise ValueError(f"{name} missing required #2599 disclosure/anchor: {needle}")

    # 9. Repaired K22 explicit-barrier patch, patched get_dispatch_layout.py digest, and EndToEnd (#2600) anchors
    lb_patch = bundle["layout_barriers_patch"]
    actual_lb_patch_sha = sha256(lb_patch.encode("utf-8")).hexdigest()
    if actual_lb_patch_sha != LAYOUT_BARRIERS_PATCH_SHA256:
        raise ValueError(
            f"layout-explicit-barriers.patch SHA-256 mismatch: expected "
            f"{LAYOUT_BARRIERS_PATCH_SHA256}, got {actual_lb_patch_sha}"
        )
    if PIN_COMMIT not in lb_patch:
        raise ValueError("layout-explicit-barriers.patch missing pinned commit")
    patched_layout = apply_unified_patch(bundle["orig_layout_py"], lb_patch)
    actual_patched_layout_sha = sha256(patched_layout.encode("utf-8")).hexdigest()
    if actual_patched_layout_sha != LAYOUT_PATCHED_SHA256:
        raise ValueError(
            f"patched get_dispatch_layout.py SHA-256 mismatch: expected "
            f"{LAYOUT_PATCHED_SHA256}, got {actual_patched_layout_sha}"
        )
    if patched_layout.count("T.sync_threads()") != 2:
        raise ValueError(
            f"expected 2 explicit T.sync_threads() calls in patched get_dispatch_layout.py, "
            f"got {patched_layout.count('T.sync_threads()')}"
        )
    for name, text, needles in (
        (
            "EndToEnd.lean (#2600)",
            bundle["end_to_end"],
            (
                PIN_COMMIT,
                LAYOUT_BARRIERS_PATCH_SHA256,
                LAYOUT_PATCHED_SHA256,
                "layout-explicit-barriers.patch",
                "parametricCombineS4Launch",
                "deepep_end_to_end_repaired",
                "deepep_cached_end_to_end_repaired",
                "deepep_end_to_end_repaired_concrete_witness",
                "deepep_cached_end_to_end_repaired_concrete_witness",
            ),
        ),
        (
            "END_TO_END_REPORT.md (#2600)",
            bundle["end_to_end_report"],
            (
                PIN_COMMIT,
                LAYOUT_BARRIERS_PATCH_SHA256,
                LAYOUT_PATCHED_SHA256,
                "layout-explicit-barriers.patch",
                "parametricCombineS4Launch",
                "deepep_end_to_end_repaired",
                "deepep_cached_end_to_end_repaired",
                "moeCombine_of_moeDispatch_general",
            ),
        ),
    ):
        for needle in needles:
            if needle not in text:
                raise ValueError(f"{name} missing required #2600 disclosure/anchor: {needle}")

    # 10. Zero `open private` in Client.lean and EndToEnd.lean (outside comments)
    for name, src in (("Client.lean", bundle["client"]), ("EndToEnd.lean", bundle["end_to_end"])):
        code = strip_lean_comments(src)
        if re.search(r"\bopen\s+private\b", code):
            raise ValueError(f"{name} must not use `open private`")


def run_self_test(bundle: dict[str, str]) -> int:
    mutations: list[tuple[str, dict[str, str]]] = [
        (
            "source-sha256 combine.py digest mutated",
            {
                **bundle,
                "source_sha256": bundle["source_sha256"].replace(
                    "3b8c8125c4522df4b0a8ad062f03e372382bcca457be2eb89acc8998b995d768",
                    "0" * 64,
                ),
            },
        ),
        (
            "combine-cta.cu digest mutated",
            {**bundle, "combine_cta_cu": bundle["combine_cta_cu"] + "\n// mutated\n"},
        ),
        (
            "combine-cta.patch scope downgraded to gpu",
            {
                **bundle,
                "combine_cta_patch": bundle["combine_cta_patch"].replace(
                    'scope="cta"', 'scope="gpu"'
                ),
            },
        ),
        (
            "dispatch-release.patch DC:265 release reverted to relaxed",
            {
                **bundle,
                "dispatch_release_patch": bundle["dispatch_release_patch"].replace(
                    '+                            T.st(channel_head_idx[responsible_channel, lane_id], min_head, sem="release", scope="sys")',
                    '+                            T.st(channel_head_idx[responsible_channel, lane_id], min_head, sem="relaxed", scope="sys")',
                ),
            },
        ),
        (
            "EventControlFlow.md K27 DC:39 anchor removed",
            {
                **bundle,
                "event_cf": bundle["event_cf"].replace(
                    "| `DC:39` | `T.barrier_blocks(barrier_signal)`", "| `DC:39` | `removed`"
                ),
            },
        ),
        (
            "Kernels.lean #1606 hand-written disclosure removed",
            {**bundle, "kernels": bundle["kernels"].replace("#1606", "#0000")},
        ),
        (
            "REPORT.md E-TS19 disclosure removed",
            {**bundle, "report": bundle["report"].replace("E-TS19", "E-TS00")},
        ),
        (
            "Kernels.lean A10 prose bridge disclosure removed",
            {
                **bundle,
                "kernels": bundle["kernels"].replace(
                    "deepep_v1_calls_read_by_main_rows", "removed_a10"
                ),
            },
        ),
        (
            "notify-combine-barrier-acquire.patch acquire semantics downgraded",
            {
                **bundle,
                "notify_combine_patch": bundle["notify_combine_patch"].replace(
                    'sem="acquire"', 'sem="relaxed"'
                ),
            },
        ),
        (
            "NotifyCombineContract.lean DC:51-69 anchor removed",
            {
                **bundle,
                "notify_combine": bundle["notify_combine"].replace("DC:51–69", "DC:99–99"),
            },
        ),
        (
            "REPORT.md notify-combine-barrier-acquire.patch SHA-256 corrupted",
            {
                **bundle,
                "report": bundle["report"].replace(NOTIFY_COMBINE_PATCH_SHA256, "b" * 64),
            },
        ),
        (
            "layout-explicit-barriers.patch barrier removed",
            {
                **bundle,
                "layout_barriers_patch": bundle["layout_barriers_patch"].replace(
                    "+                T.sync_threads()", "+                pass", 1
                ),
            },
        ),
        (
            "END_TO_END_REPORT.md layout patch SHA-256 corrupted",
            {
                **bundle,
                "end_to_end_report": bundle["end_to_end_report"].replace(
                    LAYOUT_BARRIERS_PATCH_SHA256, "c" * 64
                ),
            },
        ),
        (
            "Client.lean open private injected",
            {**bundle, "client": bundle["client"] + "\nopen private foo from Bar\n"},
        ),
    ]
    for label, mutated in mutations:
        try:
            check_bundle(mutated)
        except ValueError:
            continue
        raise AssertionError(f"Self-test mutation went undetected: {label}")
    return len(mutations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run negative mutation self-tests after checking the live bundle.",
    )
    args = parser.parse_args(argv)
    bundle = load_bundle()
    check_bundle(bundle)
    if args.self_test:
        count = run_self_test(bundle)
        print(
            f"DeepEP v1 Part 2 (TileScale {PIN_COMMIT[:8]} K22/K27/K28) sources verified; "
            f"{count} self-test mutations rejected."
        )
    else:
        print(f"DeepEP v1 Part 2 (TileScale {PIN_COMMIT[:8]} K22/K27/K28) sources verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
