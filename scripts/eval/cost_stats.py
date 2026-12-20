#!/usr/bin/env python3
"""Collect repository evaluation metrics and generate documents/eval/EvaluationTables.md.

Every number emitted in `documents/eval/EvaluationTables.md` is computed directly
from tracked repository files using only the Python standard library.
Regenerating `documents/eval/EvaluationTables.md` is an explicit manual step
pinned to a named snapshot commit (`--write --snapshot-commit <sha>`), not a
live whole-tree gate; `--check` verifies `EvaluationTables.md` byte-for-byte
against the immutable snapshot commit recorded in its header so unrelated
commits on `main` never turn checks red.

Metrics are either computed directly from tracked repository files or read from
prospectively recorded JSON logs (`experiments/eval/check_cost.json` and
`experiments/eval/human_hours.json`). Historical metrics that were not logged
prospectively are reported explicitly as unrecorded and are never estimated or
reconstructed post hoc.

Usage:
  python3 -B scripts/eval/cost_stats.py --write --snapshot-commit REV [--output PATH] [--root PATH]
  python3 -B scripts/eval/cost_stats.py --check [--snapshot-commit REV] [--output PATH] [--root PATH]
  python3 -B scripts/eval/cost_stats.py --json  [--snapshot-commit REV] [--root PATH]
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
import difflib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import reuse_rate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("documents/eval/EvaluationTables.md")

STATE_LINE_RE = re.compile(
    r"^\*\*State\.\*\* Updated on (\d{4}-\d{2}-\d{2}) against fork `main` at `([0-9a-f]{7,40})`\."
)
SNAPSHOT_COMMIT_RE = re.compile(r"^Snapshot commit:\s*`([0-9a-f]{7,40})`", re.M)
SAME_FINDING_RE = re.compile(r"^same findings? as ([KDL]\d+)$")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
BUG_TABLE_CLASSES = ("model counterexample", "observed failure")
MAIN_DIST_ROWS = tuple(f"K{i}" for i in (*range(1, 20), 21)) + tuple(
    f"D{i}" for i in range(1, 7)
)

LEAN_AREA_ORDER = (
    "VeriTile/Triton",
    "VeriTile/Dist",
    "VeriTile/TileLang",
    "VeriTile/Equiv",
    "VeriTile/Interp",
    "VeriTile/Other",
    "bench/dist",
    "bench/examples",
    "bench/nanogpt",
    "bench/tilelang",
    "bench/equiv",
    "bench/tritonbench_g",
    "tests/lean",
    "tests/interp",
    "Other (experiments/, scripts/, verso/)",
)

PROSPECTIVE_TIMING_PATH = Path("experiments/eval/check_cost.json")
PROSPECTIVE_HUMAN_HOURS_PATH = Path("experiments/eval/human_hours.json")

_FORBIDDEN_PROSPECTIVE_TOKENS = (
    "/" + "home/",
    "/" + "Users/",
    "/" + "mnt/",
    "/" + "dev/" + "shm/",
    "/" + "tmp/",
    "local" + "host",
    "@",
)
_FORBIDDEN_ENV_KEYS = frozenset(
    {"hostname", "host", "node", "user", "username", "cwd", "root", "path"}
)
_ISO_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def _tables(lines: list[str]):
    i, heading = 0, None
    while i < len(lines):
        if lines[i].startswith("## "):
            heading = i
        if (
            lines[i].startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|\s*:?---", lines[i + 1])
        ):
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            yield heading, _cells(lines[i]), [_cells(line) for line in lines[i + 2 : j]]
            i = j
        else:
            i += 1


def _strip_md_links(text: str) -> str:
    return MD_LINK_RE.sub(r"\1", text).strip()


def _strip_emphasis(text: str) -> str:
    return text.strip().strip("*").strip()


def _fmt_int(value: int) -> str:
    return f"{value:,}"


def _fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def _split_top_level_semicolons(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    in_bt = False
    for idx, ch in enumerate(text):
        if ch == "`":
            in_bt = not in_bt
        elif not in_bt:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == ";" and depth == 0:
                parts.append(text[start:idx].strip())
                start = idx + 1
    parts.append(text[start:].strip())
    return parts


def _normalize_connected(raw: str) -> str:
    s = raw.strip()
    for prefix in (
        "yes",
        "partial",
        "no, hand transcription",
        "no, abstract model",
        "project kernel",
        "none",
    ):
        if s == prefix or s.startswith(prefix + ":") or s.startswith(prefix + " ("):
            return prefix
    return "mixed (sub-rows)"


def collect_target_ledger(root: Path) -> dict:
    """Parse coverage, connection, main-26, and findings counts from TargetLedger.md."""
    ledger_path = root / "documents/TargetLedger.md"
    text = ledger_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    state_date, state_commit = None, None
    for line in lines:
        m = STATE_LINE_RE.match(line)
        if m:
            state_date, state_commit = m.group(1), m.group(2)
            break
    if state_date is None or state_commit is None:
        raise ValueError("TargetLedger.md is missing its **State.** line")

    found = list(_tables(lines))
    legend = next((body for _, h, body in found if h == ["Value", "Meaning"]), None)
    if not legend:
        raise ValueError("TargetLedger.md is missing the result-value legend table")
    result_values = [row[0].strip("`") for row in legend]

    summary_table = next(
        ((h, body) for _, h, body in found if h[:2] == ["Group", "Rows"]), None
    )
    if not summary_table:
        raise ValueError("TargetLedger.md is missing the Summary table")
    _, summary_body = summary_table
    summary_group_names = [
        row[0] for row in summary_body if _strip_emphasis(row[0]).lower() != "total"
    ]

    class_legend = next(
        (body for _, h, body in found if h[:2] == ["Class", "Meaning"]), None
    )
    if not class_legend:
        raise ValueError("TargetLedger.md is missing the finding-class legend table")
    finding_classes = [row[0].strip("`") for row in class_legend]

    kernel_sections = [
        (lines[h] if h is not None else "", header, body)
        for h, header, body in found
        if header[:3] == ["Kernel", "Source", "Result"]
    ]
    if len(kernel_sections) != len(summary_group_names):
        raise ValueError(
            f"TargetLedger.md has {len(summary_group_names)} Summary groups "
            f"but {len(kernel_sections)} kernel tables"
        )

    groups = []
    totals_by_result = {v: 0 for v in result_values}
    connected_counts: Counter[str] = Counter()
    main26_set = set(MAIN_DIST_ROWS)
    main26_results: Counter[str] = Counter()
    main26_connected: Counter[str] = Counter()
    finding_counts = {c: 0 for c in finding_classes}
    finding_rows_by_class: dict[str, set[str]] = {c: set() for c in finding_classes}
    row_classes: dict[str, list[str]] = {}
    cross_refs: list[tuple[str, str]] = []

    for group_label, (_, header, body) in zip(summary_group_names, kernel_sections):
        by_val = {v: 0 for v in result_values}
        c_idx = header.index("Connected") if "Connected" in header else None
        f_idx = header.index("Findings") if "Findings" in header else None

        for row in body:
            m_res = re.match(r"`([^`]*)`", row[2])
            if not m_res or m_res.group(1) not in by_val:
                raise ValueError(f"Unrecognized Result cell in TargetLedger.md: {row[0]!r}")
            res = m_res.group(1)
            by_val[res] += 1
            totals_by_result[res] += 1

            m_id = re.match(r"^([KDL]\d+)\b", row[0])
            row_id = m_id.group(1) if m_id else row[0]

            if c_idx is not None and len(row) > c_idx:
                conn = _normalize_connected(row[c_idx])
                connected_counts[conn] += 1
                if row_id in main26_set:
                    main26_connected[conn] += 1

            if row_id in main26_set:
                main26_results[res] += 1

            if f_idx is not None and len(row) > f_idx:
                cell = row[f_idx].strip()
                if cell == "none":
                    row_classes[row_id] = []
                else:
                    same = SAME_FINDING_RE.fullmatch(cell)
                    if same:
                        cross_refs.append((row_id, same.group(1)))
                    else:
                        parsed = []
                        for part in _split_top_level_semicolons(cell):
                            cm = re.match(r"^`([^`]*)`", part)
                            if not cm or cm.group(1) not in finding_counts:
                                raise ValueError(
                                    f"Unrecognized Findings entry in TargetLedger.md row {row_id}: {part!r}"
                                )
                            cls = cm.group(1)
                            parsed.append(cls)
                            finding_counts[cls] += 1
                            if m_id:
                                finding_rows_by_class[cls].add(row_id)
                        row_classes[row_id] = parsed

        groups.append(
            {
                "group": group_label,
                "rows": len(body),
                "by_result": by_val,
            }
        )

    for row_id, target_id in cross_refs:
        for cls in row_classes.get(target_id, ()):
            finding_rows_by_class[cls].add(row_id)

    total_rows = sum(g["rows"] for g in groups)
    total_findings = sum(finding_counts.values())
    paper_bug_table_total = sum(finding_counts.get(c, 0) for c in BUG_TABLE_CLASSES)

    return {
        "state_date": state_date,
        "state_commit": state_commit,
        "result_values": result_values,
        "groups": groups,
        "total_rows": total_rows,
        "totals_by_result": totals_by_result,
        "connected_counts": dict(sorted(connected_counts.items())),
        "main26": {
            "total": sum(main26_results.values()),
            "by_result": {v: main26_results.get(v, 0) for v in result_values},
            "connected_yes": main26_connected.get("yes", 0),
            "by_connected": dict(sorted(main26_connected.items())),
        },
        "findings": {
            "classes": finding_classes,
            "by_class": finding_counts,
            "paper_bug_table_classes": list(BUG_TABLE_CLASSES),
            "paper_bug_table_total": paper_bug_table_total,
            "total": total_findings,
        },
    }


def collect_mutants(root: Path) -> dict:
    """Parse signed E.1 mutation proposals and judged E.2 / GPU side-by-side results."""
    proposals_path = root / "experiments/eval/mutants/proposals.json"
    proposals = json.loads(proposals_path.read_text(encoding="utf-8"))
    by_classification = Counter(rec["classification"] for rec in proposals)

    report_path = root / "experiments/interp_gpu/reports/dist-mutants-001.md"
    lines = report_path.read_text(encoding="utf-8").splitlines()
    side_table = next(
        (
            body
            for _, h, body in _tables(lines)
            if h[:3] == ["Source", "E.1 operator", "E.2 verdict"]
        ),
        None,
    )
    if side_table is None:
        raise ValueError("dist-mutants-001.md is missing its side-by-side mutant table")
    if len(side_table) != len(proposals):
        raise ValueError(
            f"Mutant row count mismatch: proposals.json has {len(proposals)}, "
            f"dist-mutants-001.md has {len(side_table)}"
        )

    rows = []
    e2_tallies: Counter[str] = Counter()
    gpu_rejected_tallies: Counter[str] = Counter()

    for prop, raw_row in zip(proposals, side_table):
        source = _strip_md_links(raw_row[0])
        operator = _strip_md_links(raw_row[1]).strip("`")
        verdict = _strip_md_links(raw_row[2])
        counterexample = _strip_md_links(raw_row[3])
        gpu_cell = _strip_md_links(raw_row[4])

        if verdict.startswith("rejected"):
            verdict_kind = "rejected"
        elif verdict.startswith("surviving"):
            verdict_kind = "surviving"
        elif verdict.startswith("benign"):
            verdict_kind = "benign"
        else:
            verdict_kind = "undetected"
        e2_tallies[verdict_kind] += 1

        if verdict_kind == "rejected":
            rate_m = re.match(r"^(\d+)/(\d+)\b", gpu_cell)
            if rate_m:
                hits = int(rate_m.group(1))
                if hits > 0:
                    gpu_rejected_tallies["triggered"] += 1
                else:
                    gpu_rejected_tallies["zero_triggers"] += 1
            elif "compile-rejected" in gpu_cell:
                gpu_rejected_tallies["compile_rejected"] += 1
            elif "timed out" in gpu_cell:
                gpu_rejected_tallies["timed_out_not_covered"] += 1
            else:
                gpu_rejected_tallies["other"] += 1

        rows.append(
            {
                "source": source,
                "operator": operator,
                "classification": prop["classification"],
                "e2_verdict_kind": verdict_kind,
                "e2_verdict": verdict,
                "counterexample": counterexample,
                "gpu_result": gpu_cell,
            }
        )

    return {
        "total_proposals": len(proposals),
        "by_classification": dict(sorted(by_classification.items())),
        "by_e2_verdict": dict(sorted(e2_tallies.items())),
        "rejected_gpu_outcomes": dict(sorted(gpu_rejected_tallies.items())),
        "rows": rows,
    }


def _parse_int_cell(cell: str) -> int:
    return int(_strip_emphasis(cell).replace(",", ""))


def collect_gpu_vs_verifier(root: Path) -> dict:
    """Parse seq-full-001, V3 speedup/agreement results, and GPU batch/report counts."""
    seq_path = root / "experiments/interp_gpu/reports/seq-full-001.md"
    seq_lines = seq_path.read_text(encoding="utf-8").splitlines()
    seq_tables = list(_tables(seq_lines))

    results_body = next(
        (
            body
            for _, h, body in seq_tables
            if h == [
                "Family",
                "Cases",
                "Expected tensors",
                "Bit-identical",
                "Within-tolerance",
                "Failed",
            ]
        ),
        None,
    )
    if results_body is None:
        raise ValueError("seq-full-001.md is missing its family results table")

    seq_families = []
    seq_total = None
    for row in results_body:
        entry = {
            "family": _strip_emphasis(row[0]),
            "cases": _parse_int_cell(row[1]),
            "expected_tensors": _parse_int_cell(row[2]),
            "bit_identical": _parse_int_cell(row[3]),
            "within_tolerance": _parse_int_cell(row[4]),
            "failed": _parse_int_cell(row[5]),
        }
        if (
            entry["bit_identical"] + entry["within_tolerance"] + entry["failed"]
            != entry["expected_tensors"]
        ):
            raise ValueError(f"seq-full-001.md tensor sum mismatch in row {entry['family']!r}")
        if entry["family"].lower() == "total":
            seq_total = entry
        else:
            seq_families.append(entry)
    if seq_total is None:
        raise ValueError("seq-full-001.md family table missing Total row")

    cov_body = next(
        (body for _, h, body in seq_tables if h[:3] == ["Family", "Primary tasks", "Specs"]),
        None,
    )
    if cov_body is None:
        raise ValueError("seq-full-001.md is missing its Coverage table")
    cov_total_row = next(
        (r for r in cov_body if _strip_emphasis(r[0]).lower() == "total"), None
    )
    if cov_total_row is None:
        raise ValueError("seq-full-001.md Coverage table missing Total row")
    prim_m = re.fullmatch(r"(\d+)/(\d+)", cov_total_row[1].strip())
    if not prim_m:
        raise ValueError(f"Unexpected primary tasks total cell: {cov_total_row[1]!r}")
    seq_coverage = {
        "primary_covered": int(prim_m.group(1)),
        "primary_total": int(prim_m.group(2)),
        "specs": _parse_int_cell(cov_total_row[2]),
        "cpu_cases": _parse_int_cell(cov_total_row[3]),
        "cpu_tensors": _parse_int_cell(cov_total_row[4]),
        "bound_specs": _parse_int_cell(cov_total_row[5]),
        "gpu_cases": _parse_int_cell(cov_total_row[6]),
        "gpu_outputs_requested": _parse_int_cell(cov_total_row[7]),
    }

    # V3 equivalence & paired timing results.
    v3_path = root / "bench/equiv/speedup/results.md"
    v3_tables = list(_tables(v3_path.read_text(encoding="utf-8").splitlines()))
    v3_summary_body = next(
        (body for _, h, body in v3_tables if h[:3] == ["Pair", "Equivalence theorem", "Assumptions"]),
        None,
    )
    v3_agree_body = next(
        (body for _, h, body in v3_tables if h[:2] == ["Pair", "GPU agreement (3 cases)"]),
        None,
    )
    v3_batch_i_body = next(
        (
            body
            for _, h, body in v3_tables
            if h[:5] == ["Family", "Batch manifest", "Report", "Judge", "GPU bundle status"]
        ),
        None,
    )
    if v3_summary_body is None or v3_agree_body is None:
        raise ValueError("bench/equiv/speedup/results.md is missing expected V3 tables")

    agree_by_pair = {
        _strip_md_links(row[0]): {
            "gpu_agreement": _strip_md_links(row[1]),
            "interp_reference": _strip_md_links(row[2]),
            "timing_batch": _strip_md_links(row[3]).strip("`"),
        }
        for row in v3_agree_body
    }
    batch_i_by_id = (
        {
            _strip_md_links(row[1]).strip("`"): {
                "family": _strip_md_links(row[0]),
                "gpu_bundle_status": _strip_md_links(row[4]),
            }
            for row in v3_batch_i_body
        }
        if v3_batch_i_body is not None
        else {}
    )
    v3_pairs = []
    for row in v3_summary_body:
        pair_id = _strip_md_links(row[0])
        theorems = [
            _strip_md_links(part).strip().strip("`")
            for part in _split_top_level_semicolons(row[1])
            if part.strip()
        ]
        medians_ms = _strip_md_links(row[3])
        is_pending = medians_ms.lower() == "pending gpu run"
        extra = agree_by_pair.get(pair_id, {})
        bt_m = re.search(r"`([^`]+)`", pair_id)
        batch_id = bt_m.group(1) if bt_m else ""
        batch_meta = batch_i_by_id.get(batch_id, {})
        gpu_agreement = (
            extra.get("gpu_agreement")
            or batch_meta.get("gpu_bundle_status")
            or ("pending GPU run" if is_pending else "")
        )
        interp_reference = extra.get("interp_reference") or ("—" if is_pending else "")
        timing_batch = extra.get("timing_batch") or (batch_id if batch_meta else "")
        v3_pairs.append(
            {
                "pair": pair_id,
                "status": "pending" if is_pending else "measured",
                "theorem": "; ".join(theorems),
                "theorems": theorems,
                "assumptions": _strip_md_links(row[2]),
                "medians_ms": medians_ms,
                "speedup": _strip_md_links(row[4]),
                "gpu_agreement": gpu_agreement,
                "interp_reference": interp_reference,
                "timing_batch": timing_batch,
            }
        )

    # Tracked GPU batches and judged reports inventory.
    batches_dir = root / "experiments/interp_gpu/batches"
    reports_dir = root / "experiments/interp_gpu/reports"
    batch_modes: Counter[str] = Counter()
    manifest_mode_by_name: dict[str, str] = {}
    superseded_refs: set[str] = set()
    batch_names: set[str] = set()
    if (root / ".git").exists():
        raw_batches = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "experiments/interp_gpu/batches/"],
            cwd=root,
            text=True,
        )
        for rel in raw_batches.split("\0"):
            if not rel:
                continue
            parts = Path(rel).parts
            if len(parts) >= 5:
                batch_names.add(parts[3])
        raw_reports = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "experiments/interp_gpu/reports/*.md"],
            cwd=root,
            text=True,
        )
        report_files = sorted(r for r in raw_reports.split("\0") if r and (root / r).is_file())
    else:
        if batches_dir.is_dir():
            batch_names = {p.name for p in batches_dir.iterdir() if p.is_dir()}
        report_files = (
            sorted(
                p.relative_to(root).as_posix()
                for p in reports_dir.glob("*.md")
                if p.is_file()
            )
            if reports_dir.is_dir()
            else []
        )

    for bname in sorted(batch_names):
        bj = batches_dir / bname / "batch.json"
        if bj.is_file():
            data = json.loads(bj.read_text(encoding="utf-8"))
            mode_str = str(data.get("mode", "unspecified"))
            batch_modes[mode_str] += 1
            manifest_mode_by_name[bname] = mode_str
            sup = data.get("supersedes")
            if isinstance(sup, str) and sup.strip():
                superseded_refs.add(sup.strip())
            elif isinstance(sup, list):
                for item in sup:
                    if isinstance(item, str) and item.strip():
                        superseded_refs.add(item.strip())
        else:
            batch_modes["no_batch_json"] += 1

    superseded_batches = sorted(superseded_refs & set(manifest_mode_by_name))
    superseded_set = set(superseded_batches)
    active_modes: Counter[str] = Counter()
    superseded_modes: Counter[str] = Counter()
    for bname, mode_str in manifest_mode_by_name.items():
        if bname in superseded_set:
            superseded_modes[mode_str] += 1
        else:
            active_modes[mode_str] += 1

    measured_pair_count = sum(1 for p in v3_pairs if p["status"] == "measured")
    pending_pair_count = sum(1 for p in v3_pairs if p["status"] == "pending")

    return {
        "seq_full_001": {
            "families": seq_families,
            "total": seq_total,
            "coverage": seq_coverage,
        },
        "v3_speedup": {
            "pair_count": len(v3_pairs),
            "measured_pair_count": measured_pair_count,
            "pending_pair_count": pending_pair_count,
            "pairs": v3_pairs,
        },
        "gpu_inventory": {
            "batch_count": len(batch_names),
            "batches_by_mode": dict(sorted(batch_modes.items())),
            "batch_manifest_count": len(manifest_mode_by_name),
            "non_manifest_dir_count": len(batch_names) - len(manifest_mode_by_name),
            "active_batch_manifest_count": len(manifest_mode_by_name) - len(superseded_batches),
            "superseded_batch_manifest_count": len(superseded_batches),
            "active_batches_by_mode": dict(sorted(active_modes.items())),
            "superseded_batches_by_mode": dict(sorted(superseded_modes.items())),
            "superseded_batches": superseded_batches,
            "report_count": len(report_files),
        },
    }


def _classify_lean_area(rel_path: str) -> str:
    if rel_path.startswith("VeriTile/Triton/"):
        return "VeriTile/Triton"
    if rel_path.startswith("VeriTile/Dist/"):
        return "VeriTile/Dist"
    if rel_path.startswith("VeriTile/TileLang/"):
        return "VeriTile/TileLang"
    if rel_path.startswith("VeriTile/Equiv/"):
        return "VeriTile/Equiv"
    if rel_path.startswith("VeriTile/Interp/"):
        return "VeriTile/Interp"
    if rel_path.startswith("VeriTile/") or rel_path.startswith("VeriTile"):
        return "VeriTile/Other"
    if rel_path.startswith("bench/dist/"):
        return "bench/dist"
    if rel_path.startswith("bench/examples/"):
        return "bench/examples"
    if rel_path.startswith("bench/nanogpt/"):
        return "bench/nanogpt"
    if rel_path.startswith("bench/tilelang/"):
        return "bench/tilelang"
    if rel_path.startswith("bench/equiv/"):
        return "bench/equiv"
    if rel_path.startswith("bench/tritonbench_g/"):
        return "bench/tritonbench_g"
    if rel_path.startswith("tests/lean/"):
        return "tests/lean"
    if rel_path.startswith("tests/interp/"):
        return "tests/interp"
    return "Other (experiments/, scripts/, verso/)"


def collect_lean_census(metrics: dict[str, dict]) -> dict:
    """Aggregate tracked Lean file, code-line, declaration, and audit counts by area."""
    buckets = {
        area: {
            "area": area,
            "files": 0,
            "total_lines": 0,
            "nonblank_lines": 0,
            "code_lines": 0,
            "theorems": 0,
            "defs": 0,
            "axioms_clean": 0,
            "print_trust": 0,
        }
        for area in LEAN_AREA_ORDER
    }
    for info in metrics.values():
        area = _classify_lean_area(info["path"])
        b = buckets[area]
        b["files"] += 1
        b["total_lines"] += info["total_lines"]
        b["nonblank_lines"] += info["nonblank_lines"]
        b["code_lines"] += info["code_lines"]
        b["theorems"] += info["theorems"]
        b["defs"] += info["defs"]
        b["axioms_clean"] += info["axioms_clean"]
        b["print_trust"] += info["print_trust"]

    areas = [buckets[a] for a in LEAN_AREA_ORDER if buckets[a]["files"] > 0]
    total = {
        "area": "Total",
        "files": sum(a["files"] for a in areas),
        "total_lines": sum(a["total_lines"] for a in areas),
        "nonblank_lines": sum(a["nonblank_lines"] for a in areas),
        "code_lines": sum(a["code_lines"] for a in areas),
        "theorems": sum(a["theorems"] for a in areas),
        "defs": sum(a["defs"] for a in areas),
        "axioms_clean": sum(a["axioms_clean"] for a in areas),
        "print_trust": sum(a["print_trust"] for a in areas),
    }
    return {"areas": areas, "total": total}


def _read_tsv(path: Path, expected_header: list[str]) -> list[list[str]]:
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    reader = csv.reader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(reader, None)
    if header != expected_header:
        raise ValueError(f"{path.name}: expected header {expected_header}, got {header}")
    return list(reader)


def collect_trust_base(root: Path) -> dict:
    """Collect frozen statements/definitions, source-trust prints, registry, and manifest sizes."""
    fs_rows = _read_tsv(
        root / "documents/dist/FrozenStatements.tsv",
        ["statement", "module", "sha256", "signed"],
    )
    by_prefix: Counter[str] = Counter()
    for _, mod, _, _ in fs_rows:
        parts = mod.split(".")
        pref = ".".join(parts[:2]) if len(parts) >= 2 else mod
        by_prefix[pref] += 1

    fd_rows = _read_tsv(
        root / "documents/dist/FrozenDefinitions.tsv",
        ["definition", "sha256"],
    )

    st_rows = _read_tsv(
        root / "documents/dist/SourceTrust.tsv",
        ["row", "signed_ids", "in_trust_print", "in_text_only", "contrast_only", "scope"],
    )
    stp_rows = _read_tsv(
        root / "documents/dist/SourceTrustPrints.tsv",
        ["id", "statement", "printed_names"],
    )
    none_prints = 0
    nonempty_prints = 0
    printed_assumption_counts: Counter[str] = Counter()
    for _, _, names in stp_rows:
        if names == "none":
            none_prints += 1
        else:
            nonempty_prints += 1
            for name in names.split(","):
                printed_assumption_counts[name] += 1

    ps_text = (root / "documents/dist/PrimitiveSources.md").read_text(encoding="utf-8")
    registry_assumptions = re.findall(r"^### (A\d+) `(\w+)`", ps_text, re.M)

    km_rows = _read_tsv(
        root / "scripts/kernel-manifest.tsv",
        ["id", "file", "theorem", "kind", "status", "source", "source_ref", "config", "label", "notes"],
    )
    km_proven = [r for r in km_rows if r[4] == "proven"]
    km_by_area: Counter[str] = Counter()
    for r in km_proven:
        if r[1].startswith("VeriTile/"):
            km_by_area["VeriTile (library TrustReport)"] += 1
        elif r[1].startswith("bench/examples/"):
            km_by_area["bench/examples"] += 1
        elif r[1].startswith("tests/lean/"):
            km_by_area["tests/lean"] += 1
        else:
            km_by_area["other"] += 1

    return {
        "frozen_statements_total": len(fs_rows),
        "frozen_statements_by_prefix": dict(sorted(by_prefix.items())),
        "frozen_definitions_total": len(fd_rows),
        "source_trust_ledger_rows": len(st_rows),
        "source_trust_signed_clients": len(stp_rows),
        "source_trust_clients_printing_none": none_prints,
        "source_trust_clients_printing_assumptions": nonempty_prints,
        "source_trust_distinct_printed_assumptions": len(printed_assumption_counts),
        "source_trust_printed_assumption_counts": dict(
            sorted(printed_assumption_counts.items())
        ),
        "primitive_sources_registered_assumptions": len(registry_assumptions),
        "kernel_manifest_total": len(km_rows),
        "kernel_manifest_proven": len(km_proven),
        "kernel_manifest_proven_by_area": dict(sorted(km_by_area.items())),
    }


def parse_snapshot_commit(text: str) -> str | None:
    """Extract the pinned snapshot commit SHA from an EvaluationTables.md header."""
    m = SNAPSHOT_COMMIT_RE.search(text)
    return m.group(1) if m else None


def resolve_short_sha(repo_root: Path, rev: str) -> str:
    """Resolve a git revision to its canonical 9-character commit SHA."""
    return subprocess.check_output(
        ["git", "rev-parse", "--short=9", f"{rev}^{{commit}}"],
        cwd=repo_root,
        text=True,
    ).strip()


def export_git_snapshot(repo_root: Path, rev: str, dest: Path) -> str:
    """Export an immutable git tree at `rev` into `dest` via `git archive`."""
    short_sha = resolve_short_sha(repo_root, rev)
    proc = subprocess.Popen(
        ["git", "archive", "--format=tar", short_sha],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(dest, filter="data")
            else:
                tf.extractall(dest)
    finally:
        proc.stdout.close()
    stderr_bytes = proc.stderr.read()
    proc.stderr.close()
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(
            rc, ["git", "archive", "--format=tar", short_sha], stderr=stderr_bytes
        )
    return short_sha


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_no_local_leaks(obj: object, *, context: str) -> None:
    """Reject local paths, hostnames, emails, or user identifiers inside JSON values."""
    if isinstance(obj, str):
        for token in _FORBIDDEN_PROSPECTIVE_TOKENS:
            if token in obj:
                raise ValueError(f"{context}: forbidden local token {token!r} in {obj!r}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_local_leaks(item, context=f"{context}[{idx}]")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _check_no_local_leaks(value, context=f"{context}.{key}")


def collect_check_cost(
    root: Path, check_cost_path: Path | None = None
) -> dict:
    """Parse and strictly validate prospective Lean check-time and peak-RSS records."""
    path = check_cost_path if check_cost_path is not None else (root / PROSPECTIVE_TIMING_PATH)
    rel_display = PROSPECTIVE_TIMING_PATH.as_posix()
    if not path.is_file():
        return {"present": False, "path": rel_display}

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{rel_display}: top-level JSON value must be an object")
    _check_no_local_leaks(raw, context=rel_display)

    if raw.get("schema_version") != 1:
        raise ValueError(f"{rel_display}: unsupported schema_version {raw.get('schema_version')!r}")
    if raw.get("recording_policy") != "prospective_measured":
        raise ValueError(
            f"{rel_display}: recording_policy must be 'prospective_measured', "
            f"got {raw.get('recording_policy')!r}"
        )

    for key in ("recorded_utc", "commit", "lean_version", "measurement_method"):
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{rel_display}: missing or empty string field {key!r}")

    dirty = raw.get("dirty", False)
    if not isinstance(dirty, bool):
        raise ValueError(f"{rel_display}: 'dirty' must be a boolean, got {dirty!r}")

    env = raw.get("environment")
    if not isinstance(env, dict):
        raise ValueError(f"{rel_display}: 'environment' must be an object")
    bad_env_keys = sorted(k for k in env if str(k).lower() in _FORBIDDEN_ENV_KEYS)
    if bad_env_keys:
        raise ValueError(f"{rel_display}: forbidden environment keys {bad_env_keys}")
    if not isinstance(env.get("os"), str) or not env["os"].strip():
        raise ValueError(f"{rel_display}: environment.os must be a non-empty string")
    if not isinstance(env.get("arch"), str) or not env["arch"].strip():
        raise ValueError(f"{rel_display}: environment.arch must be a non-empty string")
    if not isinstance(env.get("cpu_model"), str) or not env["cpu_model"].strip():
        raise ValueError(f"{rel_display}: environment.cpu_model must be a non-empty string")
    if not _is_int(env.get("cpu_count")) or env["cpu_count"] <= 0:
        raise ValueError(f"{rel_display}: environment.cpu_count must be a positive integer")
    mem_total_gib = env.get("mem_total_gib")
    if not _is_number(mem_total_gib) or float(mem_total_gib) <= 0:
        raise ValueError(
            f"{rel_display}: environment.mem_total_gib must be a positive number, got {mem_total_gib!r}"
        )
    threads = env.get("lean_num_threads")
    if threads is not None and (not _is_int(threads) or threads <= 0):
        raise ValueError(f"{rel_display}: environment.lean_num_threads must be positive or null")
    load_start = env.get("load_avg_1m_start")
    if load_start is not None and (not _is_number(load_start) or load_start < 0):
        raise ValueError(f"{rel_display}: environment.load_avg_1m_start must be non-negative or null")

    raw_targets = raw.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError(f"{rel_display}: 'targets' must be a non-empty list")

    targets: list[dict] = []
    for idx, item in enumerate(raw_targets):
        ctx = f"{rel_display}: targets[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{ctx} must be an object")
        for s_key in ("area", "label", "path", "command"):
            val = item.get(s_key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{ctx} missing or empty string field {s_key!r}")
        t_path = item["path"]
        if t_path.startswith("/") or ".." in Path(t_path).parts:
            raise ValueError(f"{ctx} path must be repo-relative: {t_path!r}")

        for n_key in ("wall_s", "user_s", "sys_s"):
            val = item.get(n_key)
            if not _is_number(val) or float(val) < 0:
                raise ValueError(f"{ctx} {n_key} must be a non-negative number, got {val!r}")

        max_rss_kib = item.get("max_rss_kib")
        if not _is_int(max_rss_kib) or max_rss_kib <= 0:
            raise ValueError(f"{ctx} max_rss_kib must be a positive integer, got {max_rss_kib!r}")
        max_rss_mib = item.get("max_rss_mib")
        if not _is_number(max_rss_mib) or float(max_rss_mib) <= 0:
            raise ValueError(f"{ctx} max_rss_mib must be a positive number, got {max_rss_mib!r}")
        expected_mib = round(max_rss_kib / 1024.0, 1)
        if abs(float(max_rss_mib) - expected_mib) > 0.15:
            raise ValueError(
                f"{ctx} max_rss_mib ({max_rss_mib}) disagrees with max_rss_kib ({max_rss_kib} -> {expected_mib})"
            )

        exit_code = item.get("exit_code")
        if not _is_int(exit_code) or exit_code != 0:
            raise ValueError(f"{ctx} exit_code must be 0, got {exit_code!r}")

        targets.append(
            {
                "area": item["area"],
                "label": item["label"],
                "path": t_path,
                "command": item["command"],
                "wall_s": float(item["wall_s"]),
                "user_s": float(item["user_s"]),
                "sys_s": float(item["sys_s"]),
                "max_rss_kib": max_rss_kib,
                "max_rss_mib": float(max_rss_mib),
                "exit_code": 0,
            }
        )

    raw_summary = raw.get("summary")
    if not isinstance(raw_summary, dict):
        raise ValueError(f"{rel_display}: 'summary' must be an object")

    walls = [t["wall_s"] for t in targets]
    rss_mibs = [t["max_rss_mib"] for t in targets]
    expected_summary = {
        "target_count": len(targets),
        "total_wall_s": round(sum(walls), 3),
        "median_wall_s": round(statistics.median(walls), 3),
        "max_wall_s": round(max(walls), 3),
        "max_rss_mib": round(max(rss_mibs), 1),
        "median_rss_mib": round(statistics.median(rss_mibs), 1),
    }
    if raw_summary.get("target_count") != expected_summary["target_count"]:
        raise ValueError(
            f"{rel_display}: summary.target_count={raw_summary.get('target_count')!r} "
            f"!= {expected_summary['target_count']}"
        )
    for key in ("total_wall_s", "median_wall_s", "max_wall_s", "max_rss_mib", "median_rss_mib"):
        val = raw_summary.get(key)
        if not _is_number(val) or float(val) < 0:
            raise ValueError(f"{rel_display}: summary.{key} must be a non-negative number")
        tol = 0.01 if key.endswith("_s") else 0.15
        if abs(float(val) - expected_summary[key]) > tol:
            raise ValueError(
                f"{rel_display}: summary.{key}={val} disagrees with recomputed {expected_summary[key]}"
            )

    total_cpu_s = round(sum(t["user_s"] + t["sys_s"] for t in targets), 2)
    return {
        "present": True,
        "path": rel_display,
        "schema_version": 1,
        "recording_policy": raw["recording_policy"],
        "recorded_utc": raw["recorded_utc"],
        "commit": raw["commit"],
        "dirty": dirty,
        "lean_version": raw["lean_version"],
        "measurement_method": raw["measurement_method"],
        "environment": {
            "os": env["os"],
            "arch": env["arch"],
            "cpu_model": env["cpu_model"],
            "cpu_count": env["cpu_count"],
            "mem_total_gib": float(mem_total_gib),
            "lean_num_threads": threads,
            "load_avg_1m_start": load_start,
        },
        "targets": targets,
        "summary": {
            **expected_summary,
            "total_cpu_s": total_cpu_s,
        },
    }


def collect_human_hours(
    root: Path, human_hours_path: Path | None = None
) -> dict:
    """Parse and strictly validate the prospective human-hours log."""
    path = (
        human_hours_path
        if human_hours_path is not None
        else (root / PROSPECTIVE_HUMAN_HOURS_PATH)
    )
    rel_display = PROSPECTIVE_HUMAN_HOURS_PATH.as_posix()
    if not path.is_file():
        return {"present": False, "path": rel_display}

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{rel_display}: top-level JSON value must be an object")
    _check_no_local_leaks(raw, context=rel_display)

    if raw.get("schema_version") != 1:
        raise ValueError(f"{rel_display}: unsupported schema_version {raw.get('schema_version')!r}")
    if raw.get("recording_policy") != "prospective_only_no_posthoc_reconstruction":
        raise ValueError(
            f"{rel_display}: recording_policy must be "
            f"'prospective_only_no_posthoc_reconstruction', got {raw.get('recording_policy')!r}"
        )
    for key in ("historical_pre_log_status", "log_started_utc"):
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{rel_display}: missing or empty string field {key!r}")
    if not _ISO_DATE_PREFIX_RE.match(raw["log_started_utc"]):
        raise ValueError(
            f"{rel_display}: log_started_utc must start with YYYY-MM-DD, "
            f"got {raw['log_started_utc']!r}"
        )
    try:
        log_start_date = date.fromisoformat(raw["log_started_utc"][:10])
    except ValueError as exc:
        raise ValueError(
            f"{rel_display}: invalid log_started_utc calendar date {raw['log_started_utc']!r}"
        ) from exc

    raw_entries = raw.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError(f"{rel_display}: 'entries' must be a list")

    entries: list[dict] = []
    by_activity: dict[str, float] = {}
    for idx, item in enumerate(raw_entries):
        ctx = f"{rel_display}: entries[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{ctx} must be an object")
        for s_key in ("date_utc", "ticket_or_pr", "participant", "activity"):
            val = item.get(s_key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{ctx} missing or empty string field {s_key!r}")
        if not _ISO_DATE_PREFIX_RE.match(item["date_utc"]):
            raise ValueError(f"{ctx} date_utc must start with YYYY-MM-DD, got {item['date_utc']!r}")
        try:
            entry_date = date.fromisoformat(item["date_utc"][:10])
        except ValueError as exc:
            raise ValueError(
                f"{ctx} invalid date_utc calendar date {item['date_utc']!r}"
            ) from exc
        if entry_date < log_start_date:
            raise ValueError(
                f"{ctx} date_utc {item['date_utc']!r} is earlier than log_started_utc "
                f"date {log_start_date.isoformat()!r} (prospective-only log rejects backdated entries)"
            )
        notes = item.get("notes")
        if not isinstance(notes, str):
            raise ValueError(f"{ctx} missing string field 'notes'")
        hours = item.get("hours")
        if not _is_number(hours) or float(hours) < 0:
            raise ValueError(f"{ctx} hours must be a non-negative number, got {hours!r}")
        h_val = round(float(hours), 2)
        entries.append(
            {
                "date_utc": item["date_utc"],
                "ticket_or_pr": item["ticket_or_pr"],
                "participant": item["participant"],
                "activity": item["activity"],
                "hours": h_val,
                "notes": notes,
            }
        )
        by_activity[item["activity"]] = round(
            by_activity.get(item["activity"], 0.0) + h_val, 2
        )

    return {
        "present": True,
        "path": rel_display,
        "schema_version": 1,
        "recording_policy": raw["recording_policy"],
        "historical_pre_log_status": raw["historical_pre_log_status"],
        "log_started_utc": raw["log_started_utc"],
        "entry_count": len(entries),
        "total_hours": round(sum(e["hours"] for e in entries), 2),
        "hours_by_activity": dict(sorted(by_activity.items())),
        "entries": entries,
    }


def collect_prospective_status(
    root: Path,
    reuse_data: dict,
    check_cost: dict | None = None,
    human_hours: dict | None = None,
) -> list[dict]:
    """Report prospective evaluation metrics honestly without reconstruction."""
    if check_cost is None:
        check_cost = collect_check_cost(root)
    if human_hours is None:
        human_hours = collect_human_hours(root)

    if check_cost["present"]:
        s = check_cost["summary"]
        wall_status = (
            f"prospectively recorded in `{PROSPECTIVE_TIMING_PATH.as_posix()}` "
            f"(commit `{check_cost['commit']}`, {_fmt_int(s['target_count'])} targets; "
            f"total {s['total_wall_s']:.2f} s, median {s['median_wall_s']:.2f} s, "
            f"max {s['max_wall_s']:.2f} s)"
        )
        wall_policy = (
            "Measured prospectively via `/usr/bin/time -v lake env lean <path>` over "
            "prebuilt `.olean` dependencies (`scripts/eval/measure_check_cost.py`); "
            "not a cold full-repo build."
        )
        rss_status = (
            f"prospectively recorded in `{PROSPECTIVE_TIMING_PATH.as_posix()}` "
            f"(commit `{check_cost['commit']}`, {_fmt_int(s['target_count'])} targets; "
            f"median {s['median_rss_mib']:,.1f} MiB, max {s['max_rss_mib']:,.1f} MiB)"
        )
        rss_policy = (
            "Measured prospectively via GNU `/usr/bin/time -v` Maximum resident set "
            "size (KiB) per isolated `lake env lean` process; never estimated or reconstructed."
        )
    else:
        wall_status = "not recorded in repository state"
        wall_policy = (
            "Prospective recording only; never estimated or reconstructed from ad-hoc builds."
        )
        rss_status = "not recorded in repository state"
        rss_policy = "Prospective recording only; never estimated or reconstructed."

    if human_hours["present"]:
        if human_hours["entry_count"] == 0:
            hours_status = (
                f"prospective log initialized in `{PROSPECTIVE_HUMAN_HOURS_PATH.as_posix()}` "
                f"(0 prospective entries since `{human_hours['log_started_utc']}`; "
                "historical pre-log effort unrecorded)"
            )
        else:
            hours_status = (
                f"prospective log active in `{PROSPECTIVE_HUMAN_HOURS_PATH.as_posix()}` "
                f"({_fmt_int(human_hours['entry_count'])} prospective entries, "
                f"{human_hours['total_hours']:.2f} h since `{human_hours['log_started_utc']}`; "
                "historical pre-log effort unrecorded)"
            )
        hours_policy = (
            "Prospective log (`experiments/eval/human_hours.json`); historical pre-log "
            "effort was not logged prospectively and is never reconstructed post hoc "
            "(see [MLSys2027Plan.md](../MLSys2027Plan.md))."
        )
    else:
        hours_status = "not recorded in repository state"
        hours_policy = (
            "Historical effort was not logged prospectively and is never reconstructed "
            "post hoc (see [MLSys2027Plan.md](../MLSys2027Plan.md))."
        )

    pr2312 = reuse_data["pr2312_softmax"]
    if pr2312["present"]:
        pr2312_status = (
            f"landed (`Reuse.lean`: Triton {_fmt_int(pr2312['triton_lemma_lines'])}, "
            f"TileLang {_fmt_int(pr2312['tilelang_lemma_lines'])}, "
            f"shared {_fmt_int(pr2312['shared_lemma_lines'])}, "
            f"union {_fmt_int(pr2312['union_lemma_lines'])} lemma lines; "
            f"{_fmt_pct(pr2312['shared_of_tilelang_pct'])} of TileLang, "
            f"{_fmt_pct(pr2312['shared_of_union_pct'])} of union)"
        )
        pr2312_policy = (
            f"Recorded verbatim from `lake env lean {pr2312['reuse_file']}` in "
            f"`{pr2312['output_file']}` and checked by "
            "`python3 -B scripts/eval/reuse_rate.py --check-lean`."
        )
    else:
        pr2312_status = "pending #2312 landing"
        pr2312_policy = (
            "Detected dynamically by `scripts/eval/reuse_rate.py`; "
            "automatically populated once #2312 lands."
        )

    return [
        {
            "metric": "Lean verification wall-clock check time (per target / kernel)",
            "status": wall_status,
            "policy": wall_policy,
        },
        {
            "metric": "Lean checker peak RSS memory (per target / kernel)",
            "status": rss_status,
            "policy": rss_policy,
        },
        {
            "metric": "Human proof-authoring and review hours",
            "status": hours_status,
            "policy": hours_policy,
        },
        {
            "metric": f"PR #2312 Softmax cross-frontend reuse (`{pr2312['reuse_file']}`)",
            "status": pr2312_status,
            "policy": pr2312_policy,
        },
    ]


def collect_all(
    root: Path = ROOT,
    snapshot_commit: str | None = None,
    reuse_output_path: Path | None = None,
    check_cost_path: Path | None = None,
    human_hours_path: Path | None = None,
) -> dict:
    """Collect all repository evaluation tables into one deterministic dict."""
    module_index = reuse_rate.build_module_index(root)
    metrics, _ = module_index
    reuse_data = reuse_rate.collect_reuse(
        root, module_index=module_index, reuse_output_path=reuse_output_path
    )
    check_cost = collect_check_cost(root, check_cost_path=check_cost_path)
    human_hours = collect_human_hours(root, human_hours_path=human_hours_path)
    return {
        "snapshot_commit": snapshot_commit,
        "coverage": collect_target_ledger(root),
        "mutants": collect_mutants(root),
        "gpu_vs_verifier": collect_gpu_vs_verifier(root),
        "reuse": reuse_data,
        "lean_census": collect_lean_census(metrics),
        "trust_base": collect_trust_base(root),
        "check_cost": check_cost,
        "human_hours": human_hours,
        "prospective": collect_prospective_status(
            root, reuse_data, check_cost=check_cost, human_hours=human_hours
        ),
    }


def _resolve_prospective_artifact(
    snap_root: Path, repo_root: Path, rel_path: Path, override: Path | None
) -> Path:
    if override is not None:
        return override
    in_snap = snap_root / rel_path
    return in_snap if in_snap.is_file() else (repo_root / rel_path)


def collect_snapshot(
    repo_root: Path,
    rev: str,
    reuse_output_path: Path | None = None,
    check_cost_path: Path | None = None,
    human_hours_path: Path | None = None,
) -> dict:
    """Export `rev` via `git archive` and collect metrics strictly from that snapshot."""
    with tempfile.TemporaryDirectory(prefix="veritile-eval-snapshot-") as tmp:
        snap_root = Path(tmp)
        short_sha = export_git_snapshot(repo_root, rev, snap_root)
        resolved_reuse_out = _resolve_prospective_artifact(
            snap_root,
            repo_root,
            Path(reuse_rate.REUSE_LEAN_OUTPUT_PATH),
            reuse_output_path,
        )
        resolved_check_cost = _resolve_prospective_artifact(
            snap_root, repo_root, PROSPECTIVE_TIMING_PATH, check_cost_path
        )
        resolved_human_hours = _resolve_prospective_artifact(
            snap_root, repo_root, PROSPECTIVE_HUMAN_HOURS_PATH, human_hours_path
        )
        return collect_all(
            snap_root,
            snapshot_commit=short_sha,
            reuse_output_path=resolved_reuse_out,
            check_cost_path=resolved_check_cost,
            human_hours_path=resolved_human_hours,
        )


def render_markdown(data: dict) -> str:
    """Render `documents/eval/EvaluationTables.md` purely from collected data."""
    cov = data["coverage"]
    mut = data["mutants"]
    gpu = data["gpu_vs_verifier"]
    reu = data["reuse"]
    cen = data["lean_census"]
    trb = data["trust_base"]
    cc = data.get("check_cost", {"present": False, "path": PROSPECTIVE_TIMING_PATH.as_posix()})
    hh = data.get("human_hours", {"present": False, "path": PROSPECTIVE_HUMAN_HOURS_PATH.as_posix()})
    pro = data["prospective"]

    snap = data.get("snapshot_commit")
    if snap:
        gen_comment = (
            f"<!-- Generated by scripts/eval/cost_stats.py --write --snapshot-commit {snap}. "
            "Do not edit by hand. -->"
        )
        snap_line = (
            f"Snapshot commit: `{snap}`. Regenerating this document is a manual step "
            "before writing (`python3 -B scripts/eval/cost_stats.py --write --snapshot-commit <sha>`), "
            "not a live whole-tree gate."
        )
    else:
        gen_comment = (
            "<!-- Generated by scripts/eval/cost_stats.py --write. Do not edit by hand. -->"
        )
        snap_line = (
            "Snapshot commit: `working-tree`. Regenerating this document is a manual step "
            "before writing (`python3 -B scripts/eval/cost_stats.py --write --snapshot-commit <sha>`), "
            "not a live whole-tree gate."
        )

    out: list[str] = [
        gen_comment,
        "# Evaluation Tables (E.4)",
        "",
        "Generated from an immutable repository snapshot by "
        "[`scripts/eval/cost_stats.py`](../../scripts/eval/cost_stats.py) and "
        "[`scripts/eval/reuse_rate.py`](../../scripts/eval/reuse_rate.py), and verified "
        "byte-for-byte against the recorded snapshot commit by "
        "[`scripts/eval/test_stats.py`](../../scripts/eval/test_stats.py) and "
        "`python3 -B scripts/eval/cost_stats.py --check`. "
        "No number in this document is hand-typed; prospective check-cost measurements "
        "and human-hours logs are read from tracked JSON artifacts, and unrecorded "
        "historical metrics are never estimated or reconstructed.",
        "",
        snap_line,
        "",
        f"Source ledger state: [TargetLedger.md](../TargetLedger.md) updated on "
        f"`{cov['state_date']}` against fork `main` at `{cov['state_commit']}`.",
        "",
        "## 1. Target-Kernel Coverage",
        "",
        f"Parsed from [TargetLedger.md](../TargetLedger.md) across all "
        f"{_fmt_int(cov['total_rows'])} kernel rows.",
        "",
    ]

    # Table 1a: Coverage by ledger group.
    val_headers = [f"`{v}`" for v in cov["result_values"]]
    out.append("| Group | Rows | " + " | ".join(val_headers) + " |")
    out.append("| --- | ---: | " + " | ".join("---:" for _ in val_headers) + " |")
    for g in cov["groups"]:
        vals = [_fmt_int(g["by_result"][v]) for v in cov["result_values"]]
        out.append(f"| {g['group']} | {_fmt_int(g['rows'])} | " + " | ".join(vals) + " |")
    tot_vals = [_fmt_int(cov["totals_by_result"][v]) for v in cov["result_values"]]
    out.append(
        f"| **Total** | **{_fmt_int(cov['total_rows'])}** | "
        + " | ".join(f"**{v}**" for v in tot_vals)
        + " |"
    )

    m26 = cov["main26"]
    out.extend(
        [
            "",
            f"### Main distributed rows ({_fmt_int(m26['total'])} rows: K1–K19, K21, D1–D6) and source connection",
            "",
            "| Slice | Count | Breakdown |",
            "| --- | ---: | --- |",
            f"| Main distributed rows by result | {_fmt_int(m26['total'])} | "
            + ", ".join(
                f"`{v}`: {_fmt_int(m26['by_result'][v])}"
                for v in cov["result_values"]
                if m26["by_result"][v] > 0
            )
            + " |",
            f"| Main distributed rows with `Connected = yes` | {_fmt_int(m26['connected_yes'])} | "
            + ", ".join(
                f"`{k}`: {_fmt_int(v)}" for k, v in m26["by_connected"].items()
            )
            + " |",
            f"| All ledger rows by `Connected` | {_fmt_int(cov['total_rows'])} | "
            + ", ".join(
                f"`{k}`: {_fmt_int(v)}" for k, v in cov["connected_counts"].items()
            )
            + " |",
            "",
            "## 2. Findings and Mutation Evaluation",
            "",
            "### 2a. Target-ledger findings summary",
            "",
            f"Counted across all {_fmt_int(cov['total_rows'])} kernel rows in "
            "[TargetLedger.md](../TargetLedger.md) (paired `same finding(s) as <ID>` "
            "cross-references are not double-counted). Only `model counterexample` and "
            "`observed failure` enter the paper's bug table.",
            "",
            "| Finding class | Count | Paper bug table |",
            "| --- | ---: | --- |",
        ]
    )
    bug_set = set(cov["findings"]["paper_bug_table_classes"])
    for cls in cov["findings"]["classes"]:
        cnt = cov["findings"]["by_class"][cls]
        in_bug = "yes" if cls in bug_set else "no"
        out.append(f"| `{cls}` | {_fmt_int(cnt)} | {in_bug} |")
    out.append(
        f"| **Total** | **{_fmt_int(cov['findings']['total'])}** | "
        f"**{_fmt_int(cov['findings']['paper_bug_table_total'])} in bug table** |"
    )

    # Table 2b: E.1 mutants & E.2 / GPU verdicts.
    out.extend(
        [
            "",
            "### 2b. E.1 mutation operators, E.2 Lean verdicts, and GPU trigger rates",
            "",
            f"Combined from [`experiments/eval/mutants/proposals.json`](../../experiments/eval/mutants/proposals.json) "
            f"({_fmt_int(mut['total_proposals'])} signed proposals; [MutationOperators.md](../MutationOperators.md)) "
            f"and the judged side-by-side table in "
            f"[`dist-mutants-001.md`](../../experiments/interp_gpu/reports/dist-mutants-001.md).",
            "",
            "| Source | E.1 operator | Signed classification | E.2 verdict | GPU triggers / runs |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in mut["rows"]:
        out.append(
            f"| {row['source']} | `{row['operator']}` | {row['classification']} "
            f"| {row['e2_verdict']} | {row['gpu_result']} |"
        )
    e2 = mut["by_e2_verdict"]
    rej_gpu = mut["rejected_gpu_outcomes"]
    out.extend(
        [
            "",
            f"- **E.2 tally ({_fmt_int(mut['total_proposals'])} proposals):** "
            f"`{_fmt_int(e2.get('rejected', 0))}` rejected, "
            f"`{_fmt_int(e2.get('surviving', 0))}` surviving under the model, "
            f"`{_fmt_int(e2.get('benign', 0))}` benign control, "
            f"`{_fmt_int(e2.get('undetected', 0))}` undetected source restriction.",
            f"- **GPU outcomes among E.2-rejected mutants ({_fmt_int(e2.get('rejected', 0))} rows):** "
            f"`{_fmt_int(rej_gpu.get('triggered', 0))}` triggered on GPU, "
            f"`{_fmt_int(rej_gpu.get('zero_triggers', 0))}` zero observed triggers (`0/N`), "
            f"`{_fmt_int(rej_gpu.get('compile_rejected', 0))}` compile-rejected (not run), "
            f"`{_fmt_int(rej_gpu.get('timed_out_not_covered', 0))}` timed out (not covered).",
            "",
            "## 3. GPU vs. Verifier Empirical Comparison",
            "",
            "### 3a. Sequential corpus (`seq-full-001`)",
            "",
            "Parsed from [`seq-full-001.md`](../../experiments/interp_gpu/reports/seq-full-001.md). "
            f"Coverage: {_fmt_int(gpu['seq_full_001']['coverage']['primary_covered'])}/"
            f"{_fmt_int(gpu['seq_full_001']['coverage']['primary_total'])} primary tasks, "
            f"{_fmt_int(gpu['seq_full_001']['coverage']['specs'])} registered specs "
            f"({_fmt_int(gpu['seq_full_001']['coverage']['bound_specs'])} GPU-bound), "
            f"{_fmt_int(gpu['seq_full_001']['coverage']['cpu_cases'])} CPU reference cases / "
            f"{_fmt_int(gpu['seq_full_001']['coverage']['cpu_tensors'])} CPU tensors. "
            "Empirical measurement only (not a theorem).",
            "",
            "| Family | Cases | Expected tensors | Bit-identical | Within-tolerance | Failed |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for fam in gpu["seq_full_001"]["families"]:
        out.append(
            f"| {fam['family']} | {_fmt_int(fam['cases'])} | {_fmt_int(fam['expected_tensors'])} "
            f"| {_fmt_int(fam['bit_identical'])} | {_fmt_int(fam['within_tolerance'])} "
            f"| {_fmt_int(fam['failed'])} |"
        )
    st = gpu["seq_full_001"]["total"]
    out.append(
        f"| **Total** | **{_fmt_int(st['cases'])}** | **{_fmt_int(st['expected_tensors'])}** "
        f"| **{_fmt_int(st['bit_identical'])}** | **{_fmt_int(st['within_tolerance'])}** "
        f"| **{_fmt_int(st['failed'])}** |"
    )

    # Table 3b: V3 equivalence & paired timing.
    v3_info = gpu["v3_speedup"]
    if v3_info["pending_pair_count"] > 0:
        v3_scope_text = (
            f"{_fmt_int(v3_info['measured_pair_count'])} measured V3 pairs; "
            f"{_fmt_int(v3_info['pending_pair_count'])} Batch I rows pending GPU run"
        )
    else:
        v3_scope_text = f"{_fmt_int(v3_info['measured_pair_count'])} measured pairs"
    out.extend(
        [
            "",
            "### 3b. V3 equivalence pairs and paired H800 timing",
            "",
            "Parsed from [`bench/equiv/speedup/results.md`](../../bench/equiv/speedup/results.md) "
            f"({v3_scope_text}). "
            "Speedup ratios remain withheld pending owner sign-off on #258.",
            "",
            "| Pair | Equivalence theorem | Assumptions | GPU agreement | Interpreter ref | Original / candidate median (ms) | Speedup |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for p in v3_info["pairs"]:
        thm_cell = "; ".join(f"`{t}`" for t in p["theorems"])
        out.append(
            f"| {p['pair']} | {thm_cell} | {p['assumptions']} | {p['gpu_agreement']} "
            f"| {p['interp_reference']} | {p['medians_ms']} | {p['speedup']} |"
        )

    # Table 3c: Tracked GPU batches & reports census.
    inv = gpu["gpu_inventory"]
    active_mode_str = ", ".join(
        f"`{k}`: {_fmt_int(v)}" for k, v in inv["active_batches_by_mode"].items()
    )
    if inv["superseded_batch_manifest_count"] > 0:
        sup_mode_str = ", ".join(
            f"`{k}`: {_fmt_int(v)}" for k, v in inv["superseded_batches_by_mode"].items()
        )
        sup_line = (
            f"- **Active vs. superseded `batch.json` manifests (via `supersedes`):** "
            f"{_fmt_int(inv['active_batch_manifest_count'])} active ({active_mode_str}); "
            f"{_fmt_int(inv['superseded_batch_manifest_count'])} superseded ({sup_mode_str})."
        )
    else:
        sup_line = (
            f"- **Active vs. superseded `batch.json` manifests (via `supersedes`):** "
            f"{_fmt_int(inv['active_batch_manifest_count'])} active"
            + (f" ({active_mode_str})" if active_mode_str else "")
            + "; 0 superseded."
        )
    out.extend(
        [
            "",
            "### 3c. Tracked GPU batch and report inventory",
            "",
            f"- **Tracked GPU batch directories (`experiments/interp_gpu/batches/`):** "
            f"{_fmt_int(inv['batch_count'])} ("
            + ", ".join(f"`{k}`: {_fmt_int(v)}" for k, v in inv["batches_by_mode"].items())
            + ").",
            sup_line,
            f"- **Tracked GPU Markdown reports (`experiments/interp_gpu/reports/`):** "
            f"{_fmt_int(inv['report_count'])}.",
            "",
            "## 4. Cross-Frontend Reuse (Triton vs. TileLang / TileScale)",
            "",
            "Section 4a reports **module-import-closure lines** computed by "
            "[`scripts/eval/reuse_rate.py`](../../scripts/eval/reuse_rate.py) over the "
            "tracked Lean import graph (comment-stripped non-blank code lines and "
            "`theorem`/`lemma` declarations; distinct from Section 4b's reachable-theorem-line "
            "metric in `Reuse.lean`). Formulas for Section 4a:",
            "",
            f"- **Direct shared line share (TileLang side):** `{reu['formula']['tilelang_direct_line_share_pct']}`",
            f"- **Direct shared theorem share (TileLang side):** `{reu['formula']['tilelang_direct_thm_share_pct']}`",
            f"- **Transitive `bench.*` shared line share:** `{reu['formula']['tilelang_trans_bench_line_share_pct']}`",
            "- Shared `VeriTile.*` core library modules (`T_closure ∩ L_closure ∩ VeriTile.*`) "
            "are reported in their own column so core library size never inflates benchmark reuse rates.",
            "",
            "### 4a. Paired benchmarks (module-import-closure lines)",
            "",
            "| Pair | Family | Triton code lines (thms) | TileLang/TileScale code lines (thms) | Direct shared `bench.*` lines (thms) | Direct line share | Direct thm share | Transitive shared `bench.*` lines (thms) | Shared `VeriTile.*` modules |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for p in reu["pairs"]:
        out.append(
            f"| `{p['name']}` | {p['family']} "
            f"| {_fmt_int(p['triton_code_lines'])} ({_fmt_int(p['triton_theorems'])}) "
            f"| {_fmt_int(p['tilelang_code_lines'])} ({_fmt_int(p['tilelang_theorems'])}) "
            f"| {_fmt_int(p['direct_shared_lines'])} ({_fmt_int(p['direct_shared_theorems'])}) "
            f"| {_fmt_pct(p['tilelang_direct_line_share_pct'])} "
            f"| {_fmt_pct(p['tilelang_direct_thm_share_pct'])} "
            f"| {_fmt_int(p['trans_shared_bench_lines'])} ({_fmt_int(p['trans_shared_bench_theorems'])}) "
            f"| {_fmt_int(p['shared_veritile_mod_count'])} |"
        )
    rt = reu["totals"]
    out.append(
        f"| **Total ({_fmt_int(rt['landed_pairs'])} landed pairs, deduplicated shared)** | **All** "
        f"| **{_fmt_int(rt['triton_code_lines'])} ({_fmt_int(rt['triton_theorems'])})** "
        f"| **{_fmt_int(rt['tilelang_code_lines'])} ({_fmt_int(rt['tilelang_theorems'])})** "
        f"| **{_fmt_int(rt['direct_shared_lines'])} ({_fmt_int(rt['direct_shared_theorems'])})** "
        f"| **{_fmt_pct(rt['tilelang_direct_line_share_pct'])}** "
        f"| **{_fmt_pct(rt['tilelang_direct_thm_share_pct'])}** "
        f"| **{_fmt_int(rt['trans_shared_bench_lines'])} ({_fmt_int(rt['trans_shared_bench_theorems'])})** "
        f"| **{_fmt_int(rt['shared_veritile_mod_count'])}** |"
    )
    out.extend(
        [
            "",
            f"Deduplicated shared core library footprint across all {_fmt_int(rt['landed_pairs'])} "
            f"landed pairs: {_fmt_int(rt['shared_veritile_mod_count'])} `VeriTile.*` modules "
            f"({_fmt_int(rt['shared_veritile_lines'])} code lines, "
            f"{_fmt_int(rt['shared_veritile_theorems'])} theorems/lemmas).",
            "",
            "### 4b. PR `#2312` Softmax Reachable-Theorem Reuse (`Reuse.lean`)",
            "",
        ]
    )
    pr = reu["pr2312_softmax"]
    if pr["present"]:
        out.extend(
            [
                f"Authoritative reachable-theorem-line counts from "
                f"[`{pr['reuse_file']}`](../../{pr['reuse_file']}), recorded verbatim in "
                f"[`{pr['output_file']}`](../../{pr['output_file']}) and verified against "
                "live Lean by `python3 -B scripts/eval/reuse_rate.py --check-lean`. "
                "Unlike Section 4a's module-import-closure lines, `Reuse.lean` walks "
                "theorem proof terms reachable from the real-output correctness proofs "
                "inside `bench.examples.OnlineSoftmax`, `bench.examples.SoftmaxStable`, "
                "`bench.tilelang.examples.softmax`, `bench.tilelang.examples.reduce`, and "
                "`VeriTile.Triton.Math`, counting each physical `(module, line)` at most once.",
                "",
                "| Metric (`Reuse.lean` reachable theorem lines) | Value |",
                "| --- | ---: |",
                f"| Triton softmax reachable lemma lines | {_fmt_int(pr['triton_lemma_lines'])} |",
                f"| TileLang softmax reachable lemma lines | {_fmt_int(pr['tilelang_lemma_lines'])} |",
                f"| Shared reachable lemma lines (Triton ∩ TileLang) | {_fmt_int(pr['shared_lemma_lines'])} |",
                f"| Union reachable lemma lines (Triton ∪ TileLang) | {_fmt_int(pr['union_lemma_lines'])} |",
                f"| Shared share of TileLang (`{_fmt_int(pr['shared_lemma_lines'])} / {_fmt_int(pr['tilelang_lemma_lines'])}`) | {_fmt_pct(pr['shared_of_tilelang_pct'])} |",
                f"| Shared share of union (`{_fmt_int(pr['shared_lemma_lines'])} / {_fmt_int(pr['union_lemma_lines'])}`) | {_fmt_pct(pr['shared_of_union_pct'])} |",
                "",
                f"Verbatim `Reuse.lean` output: `{pr['raw_line']}`.",
            ]
        )
    else:
        out.append(
            f"Status: `{pr['status']}` (`{pr['reuse_file']}` is not present in this snapshot)."
        )

    eq_pkgs = reu["equiv_packages"]
    extra_eq_pkgs = [p for p in eq_pkgs if not p["path"].startswith("bench/equiv/")]
    in_equiv_pkgs = [p for p in eq_pkgs if p["path"].startswith("bench/equiv/")]
    if extra_eq_pkgs:
        extra_paths = ", ".join(f"`{p['path']}/`" for p in extra_eq_pkgs)
        extra_pkg_word = "package" if len(extra_eq_pkgs) == 1 else "packages"
        extra_pronoun = "its" if len(extra_eq_pkgs) == 1 else "their"
        out.extend(
            [
                "",
                f"### 4c. Equivalence and cross-frontend bridge packages (`bench/equiv/`, {extra_paths})",
                "",
                f"Includes {_fmt_int(len(in_equiv_pkgs))} packages under `bench/equiv/` "
                f"({_fmt_int(sum(p['files'] for p in in_equiv_pkgs))} files) and "
                f"{_fmt_int(len(extra_eq_pkgs))} cross-frontend {extra_pkg_word} outside `bench/equiv/` "
                f"({extra_paths}: {_fmt_int(sum(p['files'] for p in extra_eq_pkgs))} files, "
                f"counted under {extra_pronoun} path-prefix area in Section 5).",
                "",
                "| Package | Kind | `.lean` files | Code lines | Theorems/lemmas | Defs/abbrevs/structs/inductives/classes |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
    else:
        out.extend(
            [
                "",
                "### 4c. Equivalence and cross-frontend bridge packages (`bench/equiv/`)",
                "",
                "| Package | Kind | `.lean` files | Code lines | Theorems/lemmas | Defs/abbrevs/structs/inductives/classes |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
    for pkg in eq_pkgs:
        out.append(
            f"| `{pkg['name']}` | {pkg['kind']} | {_fmt_int(pkg['files'])} "
            f"| {_fmt_int(pkg['code_lines'])} | {_fmt_int(pkg['theorems'])} "
            f"| {_fmt_int(pkg['defs'])} |"
        )
    out.append(
        f"| **Total ({_fmt_int(len(eq_pkgs))} packages)** | — "
        f"| **{_fmt_int(sum(p['files'] for p in eq_pkgs))}** "
        f"| **{_fmt_int(sum(p['code_lines'] for p in eq_pkgs))}** "
        f"| **{_fmt_int(sum(p['theorems'] for p in eq_pkgs))}** "
        f"| **{_fmt_int(sum(p['defs'] for p in eq_pkgs))}** |"
    )

    # Table 5: Proof cost & codebase size.
    out.extend(
        [
            "",
            "## 5. Codebase and Proof-Size Census",
            "",
            "Static census over all tracked `.lean` files. `Code lines` counts non-blank "
            "lines after stripping `--` line comments and nested `/- -/` block comments; "
            "`Defs/abbrevs/structs/inductives/classes` counts `def`, `abbrev`, `structure`, "
            "`inductive`, and `class` declarations.",
            "",
            "| Area | `.lean` files | Total lines | Code lines | Theorems/lemmas | Defs/abbrevs/structs/inductives/classes | `#axiomsClean` | `#print_trust_assumptions` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for area in cen["areas"]:
        out.append(
            f"| `{area['area']}` | {_fmt_int(area['files'])} | {_fmt_int(area['total_lines'])} "
            f"| {_fmt_int(area['code_lines'])} | {_fmt_int(area['theorems'])} "
            f"| {_fmt_int(area['defs'])} | {_fmt_int(area['axioms_clean'])} "
            f"| {_fmt_int(area['print_trust'])} |"
        )
    ct = cen["total"]
    out.append(
        f"| **Total** | **{_fmt_int(ct['files'])}** | **{_fmt_int(ct['total_lines'])}** "
        f"| **{_fmt_int(ct['code_lines'])}** | **{_fmt_int(ct['theorems'])}** "
        f"| **{_fmt_int(ct['defs'])}** | **{_fmt_int(ct['axioms_clean'])}** "
        f"| **{_fmt_int(ct['print_trust'])}** |"
    )

    # Table 6: Trust-base & signed-scope size.
    out.extend(
        [
            "",
            "## 6. Trust-Base and Signed-Scope Size",
            "",
            "Parsed from [FrozenStatements.tsv](../dist/FrozenStatements.tsv), "
            "[FrozenDefinitions.tsv](../dist/FrozenDefinitions.tsv), "
            "[SourceTrust.tsv](../dist/SourceTrust.tsv), "
            "[SourceTrustPrints.tsv](../dist/SourceTrustPrints.tsv) "
            "([SourceTrust.md](../generated/SourceTrust.md)), "
            "[PrimitiveSources.md](../dist/PrimitiveSources.md), and "
            "[`scripts/kernel-manifest.tsv`](../../scripts/kernel-manifest.tsv).",
            "",
            "| Trust-base artifact | Count | Breakdown |",
            "| --- | ---: | --- |",
            f"| Frozen signed statements (`FrozenStatements.tsv`) | {_fmt_int(trb['frozen_statements_total'])} | "
            + ", ".join(
                f"`{k}`: {_fmt_int(v)}"
                for k, v in trb["frozen_statements_by_prefix"].items()
            )
            + " |",
            f"| Frozen dependency definitions (`FrozenDefinitions.tsv`) | {_fmt_int(trb['frozen_definitions_total'])} | "
            "SHA-256 fingerprinted project constants in signed statement closures |",
            f"| Signed distributed clients (`SourceTrustPrints.tsv`) | {_fmt_int(trb['source_trust_signed_clients'])} | "
            f"{_fmt_int(trb['source_trust_ledger_rows'])} main ledger rows; "
            f"{_fmt_int(trb['source_trust_clients_printing_none'])} print `none`, "
            f"{_fmt_int(trb['source_trust_clients_printing_assumptions'])} print explicit assumptions "
            f"({_fmt_int(trb['source_trust_distinct_printed_assumptions'])} distinct assumption names) |",
            f"| Registered primitive assumptions (`PrimitiveSources.md`) | {_fmt_int(trb['primitive_sources_registered_assumptions'])} | "
            "Documented `A`-numbered registry entries |",
            f"| Proven kernel-manifest theorems (`kernel-manifest.tsv`) | {_fmt_int(trb['kernel_manifest_proven'])} | "
            + ", ".join(
                f"{k}: {_fmt_int(v)}"
                for k, v in trb["kernel_manifest_proven_by_area"].items()
            )
            + " |",
            "",
            "## 7. Prospective Check Time, Peak Memory, and Human Hours",
            "",
            "Per project evaluation policy, verification cost and effort metrics are "
            "recorded prospectively in tracked JSON artifacts and are never estimated "
            "or reconstructed post hoc.",
            "",
            "| Metric | Repository status | Recording boundary |",
            "| --- | --- | --- |",
        ]
    )
    for item in pro:
        out.append(f"| {item['metric']} | {item['status']} | {item['policy']} |")

    if cc.get("present"):
        env = cc["environment"]
        s = cc["summary"]
        threads_str = (
            f"`LEAN_NUM_THREADS={env['lean_num_threads']}`"
            if env.get("lean_num_threads") is not None
            else "`LEAN_NUM_THREADS` default"
        )
        load_str = (
            f"1m load {env['load_avg_1m_start']:.2f} at start"
            if env.get("load_avg_1m_start") is not None
            else "1m load unrecorded"
        )
        dirty_suffix = " (dirty working tree)" if cc.get("dirty") else ""
        out.extend(
            [
                "",
                "### 7a. Lean Verification Check Time and Peak RSS Memory",
                "",
                f"Prospectively measured from [`{cc['path']}`](../../{cc['path']}) by "
                "[`scripts/eval/measure_check_cost.py`](../../scripts/eval/measure_check_cost.py) "
                f"at commit `{cc['commit']}`{dirty_suffix} on `{cc['recorded_utc']}` "
                f"(`{cc['lean_version']}`; {env['os']} {env['arch']}, "
                f"{env['cpu_model']}, {_fmt_int(env['cpu_count'])} CPUs, "
                f"{env['mem_total_gib']:.1f} GiB RAM, {threads_str}, {load_str}).",
                "",
                "| Area | Target | Module | Wall time (s) | User + Sys (s) | Peak RSS (MiB) |",
                "| --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for t in cc["targets"]:
            cpu_s = t["user_s"] + t["sys_s"]
            out.append(
                f"| `{t['area']}` | {t['label']} | `{t['path']}` "
                f"| {t['wall_s']:.2f} | {cpu_s:.2f} | {t['max_rss_mib']:,.1f} |"
            )
        out.extend(
            [
                f"| **Summary ({_fmt_int(s['target_count'])} targets)** | total / median / max | — "
                f"| **{s['total_wall_s']:.2f} / {s['median_wall_s']:.2f} / {s['max_wall_s']:.2f}** "
                f"| **{s['total_cpu_s']:.2f}** "
                f"| **median {s['median_rss_mib']:,.1f} / max {s['max_rss_mib']:,.1f}** |",
                "",
                f"Measurement method: {cc['measurement_method']}",
            ]
        )

    if hh.get("present"):
        out.extend(
            [
                "",
                "### 7b. Prospective Human-Hours Log",
                "",
                f"Parsed from [`{hh['path']}`](../../{hh['path']}) "
                f"(prospective log started `{hh['log_started_utc']}`). "
                f"Historical pre-log status: {hh['historical_pre_log_status']}. "
                "Entry schema: `date_utc`, `ticket_or_pr`, `participant`, `activity`, `hours`, `notes`.",
                "",
            ]
        )
        if hh["entry_count"] == 0:
            out.append(
                f"Prospective entries logged since `{hh['log_started_utc']}`: **0** "
                "(total: `0.00` hours). Historical pre-log authoring and review effort "
                "remains unrecorded and is never reconstructed post hoc."
            )
        else:
            out.extend(
                [
                    "| Date (UTC) | Ticket / PR | Participant | Activity | Hours | Notes |",
                    "| --- | --- | --- | --- | ---: | --- |",
                ]
            )
            for entry in hh["entries"]:
                out.append(
                    f"| `{entry['date_utc']}` | {entry['ticket_or_pr']} | {entry['participant']} "
                    f"| `{entry['activity']}` | {entry['hours']:.2f} | {entry['notes']} |"
                )
            out.append(
                f"| **Total ({_fmt_int(hh['entry_count'])} entries)** | — | — | — "
                f"| **{hh['total_hours']:.2f}** | — |"
            )

    out.extend(
        [
            "",
            "## Regeneration",
            "",
            "Regenerating this snapshot document is a manual step before writing (not a live whole-tree gate):",
            "",
            "```sh",
            f"python3 -B scripts/eval/cost_stats.py --write --snapshot-commit {snap or '<sha>'}",
            "python3 -B scripts/eval/cost_stats.py --check",
            "python3 -B scripts/eval/reuse_rate.py --check-lean",
            "python3 -B -m unittest discover -s scripts/eval -t . -p test_*.py",
            "# Optional: re-measure single-file Lean check times and peak RSS prospectively:",
            "python3 -B scripts/eval/measure_check_cost.py --write",
            "```",
            "",
        ]
    )
    return "\n".join(out)


def check_output(
    out_path: Path, rendered_bytes: bytes, root: Path = ROOT
) -> tuple[int, str]:
    """Compare `out_path` byte-for-byte against `rendered_bytes`."""
    display_path = (
        out_path.relative_to(root) if out_path.is_relative_to(root) else out_path
    )
    if not out_path.is_file():
        return 1, f"missing generated file: {display_path}\n"
    actual_bytes = out_path.read_bytes()
    if actual_bytes != rendered_bytes:
        diff = list(
            difflib.unified_diff(
                actual_bytes.decode("utf-8", errors="replace").splitlines(True),
                rendered_bytes.decode("utf-8").splitlines(True),
                fromfile=str(display_path),
                tofile="regenerated",
                n=2,
            )
        )
        msg = (
            f"drift detected in {display_path} "
            f"(run `python3 -B scripts/eval/cost_stats.py --write --snapshot-commit <sha>`):\n"
            + "".join(diff[:60])
        )
        return 1, msg
    return 0, f"up to date: {display_path}\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write",
        action="store_true",
        help="regenerate documents/eval/EvaluationTables.md",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="fail non-zero if documents/eval/EvaluationTables.md differs from its recorded snapshot",
    )
    mode.add_argument(
        "--json",
        action="store_true",
        help="print the full collected JSON payload to stdout",
    )
    parser.add_argument(
        "--snapshot-commit",
        default=None,
        help="git commit/ref to export via `git archive` and measure immutably",
    )
    parser.add_argument(
        "--reuse-output",
        type=Path,
        default=None,
        help="override path to recorded Reuse.lean output file",
    )
    parser.add_argument(
        "--check-cost",
        type=Path,
        default=None,
        help="override path to recorded prospective check_cost.json file",
    )
    parser.add_argument(
        "--human-hours",
        type=Path,
        default=None,
        help="override path to recorded prospective human_hours.json file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="target Markdown file (defaults to <root>/documents/eval/EvaluationTables.md)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="repository root",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    out_path = args.output if args.output is not None else (root / DEFAULT_OUTPUT)

    display_path = (
        out_path.relative_to(root) if out_path.is_relative_to(root) else out_path
    )

    if args.check:
        if not out_path.is_file():
            sys.stderr.write(f"missing generated file: {display_path}\n")
            return 1
        snap_rev = args.snapshot_commit
        if snap_rev is None and (root / ".git").exists():
            snap_rev = parse_snapshot_commit(out_path.read_text(encoding="utf-8"))
        if snap_rev is not None:
            data = collect_snapshot(
                root,
                snap_rev,
                reuse_output_path=args.reuse_output,
                check_cost_path=args.check_cost,
                human_hours_path=args.human_hours,
            )
        else:
            data = collect_all(
                root,
                reuse_output_path=args.reuse_output,
                check_cost_path=args.check_cost,
                human_hours_path=args.human_hours,
            )
        rendered_bytes = render_markdown(data).encode("utf-8")
        code, msg = check_output(out_path, rendered_bytes, root=root)
        stream = sys.stdout if code == 0 else sys.stderr
        stream.write(msg)
        return code

    if args.snapshot_commit is not None:
        data = collect_snapshot(
            root,
            args.snapshot_commit,
            reuse_output_path=args.reuse_output,
            check_cost_path=args.check_cost,
            human_hours_path=args.human_hours,
        )
    else:
        data = collect_all(
            root,
            reuse_output_path=args.reuse_output,
            check_cost_path=args.check_cost,
            human_hours_path=args.human_hours,
        )

    if args.json:
        print(json.dumps(data, indent=2, sort_keys=False))
        return 0

    rendered = render_markdown(data)
    rendered_bytes = rendered.encode("utf-8")

    if args.write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(rendered_bytes)
        print(f"wrote {display_path}")
        return 0

    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
