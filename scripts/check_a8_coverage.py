#!/usr/bin/env python3
"""Check the A8 applicability census (#1653) from source text alone.

A ledger row may use a barrier in another kernel, e.g. K10 relies on K11.
The TSV records those associations explicitly. This does not inspect proofs,
trust prints, the platform, or the signed Statement hash.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

from check_registry_affected_kernels import _section7_blocks

ROOT = Path(__file__).resolve().parents[1]
# Ledger group -> (signed statement count, required A8 kernel labels).
# Both the T05 ring and the T06 full host use the K11 native barrier.
GROUPS = {
    "K1": (6, {"K1"}),
    "K10": (2, {"K11"}),
    "K11": (1, {"K11"}),
    "K12,K13,K14": (6, {"K11"}),
    "K15,K16": (19, {"K15", "K16"}),
    "D2": (1, {"D2 all_to_all_v_2d_kernel"}),
    "D4": (3, {"D4 reduce_topk_reduce_scatter_a2a_intra_node_kernel"}),
    "D5": (11, {"D5 reduce_topk_allreduce_kernel"}),
}
COUNTS = {key: count for key, (count, _) in GROUPS.items()}
# §7 A8 Affected kernels, from "The 49" through the final scope exclusion.
APPLICABILITY_SHA256 = "f0086aadc9ae187c2d0cbe2e1e04a459c729575ac0da23462b0fc83ce3d8cfd8"


def registry_labels(document):
    blocks = [body for heading, body in _section7_blocks(document)
              if heading == "### A8 `p2p_native_atomic_supported`"]
    if len(blocks) != 1:
        raise ValueError("expected one A8 entry in §7")
    cells = re.findall(r"^\| Affected kernels \| (.*) \|$", blocks[0], re.M)
    if len(cells) != 1:
        raise ValueError("expected one A8 Affected kernels cell")
    # The census sentence also mentions ledger rows that are not kernel labels.
    labels, marker, rest = cells[0].partition("The 49 signed statements listed by name")
    if hashlib.sha256((marker + rest).encode("utf-8")).hexdigest() != APPLICABILITY_SHA256:
        raise ValueError("missing or changed A8 applicability sentence")
    return set(re.findall(r"\bK\d+\b", labels)) | {
        f"{key} {name}" for key, name in re.findall(r"\b(D\d+) `(\w+)`", labels)}


def lean_labels(source):
    lists = re.findall(
        r"^def p2p_native_atomic_supported : TrustAssumption :=\s+"
        r"semantic `p2p_native_atomic_supported Assumption\.p2p_native_atomic_supported\s+"
        r'"[^"\n]*"\s+(\[[^\]]*\])\s*$', source, re.M)
    if len(lists) != 1:
        raise ValueError("expected one literal A8 affectedKernels list")
    labels = json.loads(lists[0])
    if not all(isinstance(label, str) and label for label in labels):
        raise ValueError("invalid Lean A8 label")
    if len(labels) != len(set(labels)):
        raise ValueError("duplicate Lean A8 label")
    return set(labels)


def check(census, frozen, ledger, document, source):
    labels = lean_labels(source)
    documented = registry_labels(document)
    if labels != documented:
        raise ValueError(f"§7 and Lean A8 labels disagree: {sorted(labels ^ documented)}")
    required = {"K1", "K11", "K15", "K16", "K25", "K26", "K28"}
    signed = {line.partition("\t")[0] for line in frozen.splitlines() if not line.startswith("#")}
    rows = {}
    for key, line in re.findall(r"^\| ([KD]\d+) (`.*)$", ledger, re.M):
        if key in rows:
            raise ValueError(f"duplicate ledger row {key}")
        rows[key] = line
    records = csv.reader(census.splitlines(), delimiter="\t")
    if next(records, None) != ["statement", "ledger_rows", "kernel_labels"]:
        raise ValueError("invalid A8 census header")
    seen = set()
    counts = Counter()
    for name, keys, paths in records:
        if not name or name not in signed or name in seen:
            raise ValueError(f"unknown or duplicate signed statement {name}")
        seen.add(name)
        counts[keys] += 1
        kernels = set(paths.split(","))
        if keys not in GROUPS or kernels != GROUPS[keys][1]:
            raise ValueError(f"{name}: wrong kernel labels for {keys}: {paths}")
        required.update(kernels)
        for key in keys.split(","):
            if key not in rows:
                raise ValueError(f"{name}: missing ledger row {key}")
            # K1 and D2 explicitly require ledger text in addition to the
            # general ledger-or-registration rule (owner list 34, step a-3).
            if not re.search(r"\bA8\b", rows[key]) and (
                    key in {"K1", "D2"} or not kernels <= labels):
                raise ValueError(f"{name}: missing A8 coverage for {key}")
    if counts != COUNTS:
        raise ValueError(f"expected the 49 A8 statements by ledger group, found {dict(counts)}")
    if required - labels:
        raise ValueError(f"missing required A8 labels: {sorted(required - labels)}")


def inputs(root):
    return [(root / path).read_text(encoding="utf-8") for path in (
        "scripts/census/a8.tsv", "documents/dist/FrozenStatements.tsv",
        "documents/TargetLedger.md", "documents/dist/PrimitiveSources.md",
        "VeriTile/Dist/Assumptions.lean")]


if __name__ == "__main__":
    try:
        check(*inputs(ROOT))
    except (OSError, ValueError, IndexError, csv.Error) as error:
        sys.exit(f"A8 coverage: {error}")
    print("A8 applicability: 49 signed statements covered, §7 and Lean labels agree")
