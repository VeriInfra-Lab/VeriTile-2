#!/usr/bin/env python3
"""Verify MoE cooperative-launch evidence and TargetLedger claims (DL-13 / #1698).

Checks:
1. `documents/dist/MoECooperativeLaunch.md` states the verbatim DL-13 claim
   boundary and records, for every one of the six A9 MoE kernels across D2-D6
   (eleven `barrier_on_this_grid` call sites from PrimitiveSources.md:1633):
   - the kernel name and row ID;
   - the exact host cooperative-launch selection line(s);
   - the non-cooperative fallback condition (`triton.__version__ < 3.3.0` and
     `unsafe_barrier_on_this_grid`);
   - all eleven pinned `barrier_on_this_grid` call lines.
2. Each cited host line (`launch_cooperative_grid_options()`, `use_cooperative=True`)
   and all eleven `barrier_on_this_grid(` call sites match the actual vendored
   pinned Python files under `bench/dist/moe/`.
3. Every affected MoE row (D2, D3, D4, D5, D6) in `documents/TargetLedger.md`
   Section 3 states `cooperative launch only` and links to
   `MoECooperativeLaunch.md`.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_REL = Path("documents/dist/MoECooperativeLaunch.md")
LEDGER_REL = Path("documents/TargetLedger.md")

CLAIM_BOUNDARY = (
    "MoE rows assume a cooperative launch in which the grid barrier is a "
    "memory-ordering rendezvous; the non-cooperative fallback is not covered."
)

# (row_id, kernel, vendored_rel, header_offset, host_options_line, host_use_coop_line, barrier_lines)
KERNEL_SPECS = (
    (
        "D2",
        "all_to_all_v_2d_kernel",
        Path("bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py"),
        0,
        693,
        None,
        (273,),
    ),
    (
        "D2",
        "all_to_all_v_2d_kernel_v2",
        Path("bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py"),
        0,
        611,
        None,
        (359, 381, 409),
    ),
    (
        "D3",
        "all_to_all_v_2d_inter_node_kernel",
        Path("bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py"),
        3,
        556,
        None,
        (178, 273, 308),
    ),
    (
        "D4",
        "reduce_topk_reduce_scatter_a2a_intra_node_kernel",
        Path("bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py"),
        3,
        755,
        754,
        (617,),
    ),
    (
        "D5",
        "reduce_topk_allreduce_kernel",
        Path("bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py"),
        3,
        688,
        687,
        (624,),
    ),
    (
        "D6",
        "_copy_and_reset_and_barrier_all_kernel",
        Path("bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py"),
        3,
        343,
        342,
        (62, 82),
    ),
)

AFFECTED_ROWS = ("D2", "D3", "D4", "D5", "D6")


def _table_cells(line):
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def _parse_markdown_tables(text):
    lines = text.splitlines()
    i, heading = 0, ""
    while i < len(lines):
        if lines[i].startswith("## "):
            heading = lines[i].strip()
        if lines[i].startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("| ---"):
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            yield heading, _table_cells(lines[i]), [_table_cells(row) for row in lines[i + 2:j]]
            i = j
        else:
            i += 1


def check_evidence_doc(root):
    errors = []
    doc_path = root / EVIDENCE_REL
    if not doc_path.is_file():
        return [f"missing evidence document {EVIDENCE_REL}"]
    text = doc_path.read_text()

    if CLAIM_BOUNDARY not in text:
        errors.append(f"{EVIDENCE_REL}: missing verbatim DL-13 claim boundary")

    kernel_table = None
    for _, header, body in _parse_markdown_tables(text):
        if len(header) >= 7 and header[0] == "Row" and header[1] == "Kernel":
            kernel_table = body
            break
    if kernel_table is None:
        return errors + [f"{EVIDENCE_REL}: missing per-kernel evidence table (`Row | Kernel | ...`)"]

    rows_by_key = {}
    for row in kernel_table:
        if len(row) < 7:
            continue
        key = (row[0].strip(), row[1].strip("` "))
        rows_by_key[key] = row

    total_calls = 0
    for row_id, kernel, vendored_rel, offset, opt_line, use_line, barrier_lines in KERNEL_SPECS:
        total_calls += len(barrier_lines)
        key = (row_id, kernel)
        row = rows_by_key.get(key)
        if row is None:
            errors.append(f"{EVIDENCE_REL}: missing table row for {row_id} `{kernel}`")
            continue
        host_cell, fallback_cell, calls_cell = row[4], row[5], row[6]
        if "launch_cooperative_grid_options()" not in host_cell or f"L{opt_line}" not in host_cell:
            errors.append(
                f"{EVIDENCE_REL}: {row_id} `{kernel}` host cell must cite `launch_cooperative_grid_options()` at L{opt_line}"
            )
        if use_line is not None and (f"L{use_line}" not in host_cell or "use_cooperative=True" not in host_cell):
            errors.append(
                f"{EVIDENCE_REL}: {row_id} `{kernel}` host cell must cite `use_cooperative=True` at L{use_line}"
            )
        if "triton.__version__ < 3.3.0" not in fallback_cell or "unsafe_barrier_on_this_grid" not in fallback_cell:
            errors.append(
                f"{EVIDENCE_REL}: {row_id} `{kernel}` fallback cell must state `triton.__version__ < 3.3.0` and `unsafe_barrier_on_this_grid`"
            )
        for bl in barrier_lines:
            if not re.search(rf"\bL{bl}\b", calls_cell):
                errors.append(f"{EVIDENCE_REL}: {row_id} `{kernel}` missing A9 call site L{bl}")

        # Cross-check against the vendored pinned source file.
        src_path = root / vendored_rel
        if not src_path.is_file():
            errors.append(f"missing vendored source {vendored_rel}")
            continue
        src_lines = src_path.read_text().splitlines()

        def _line_at(up_line):
            idx = up_line + offset - 1
            return src_lines[idx] if 0 <= idx < len(src_lines) else ""

        if "launch_cooperative_grid_options()" not in _line_at(opt_line):
            errors.append(
                f"{vendored_rel}:{opt_line + offset} (upstream L{opt_line}): expected `launch_cooperative_grid_options()`"
            )
        if use_line is not None and "use_cooperative=True" not in _line_at(use_line):
            errors.append(
                f"{vendored_rel}:{use_line + offset} (upstream L{use_line}): expected `use_cooperative=True`"
            )
        for bl in barrier_lines:
            if "barrier_on_this_grid(" not in _line_at(bl):
                errors.append(
                    f"{vendored_rel}:{bl + offset} (upstream L{bl}): expected `barrier_on_this_grid(`"
                )

    if len(KERNEL_SPECS) != 6 or total_calls != 11:
        errors.append(f"internal spec mismatch: expected 6 kernels / 11 calls, got {len(KERNEL_SPECS)} / {total_calls}")
    return errors


def check_target_ledger(root):
    errors = []
    ledger_path = root / LEDGER_REL
    if not ledger_path.is_file():
        return [f"missing ledger {LEDGER_REL}"]
    text = ledger_path.read_text()

    moe_header = None
    moe_rows = None
    for heading, header, body in _parse_markdown_tables(text):
        if heading.startswith("## 3. MoE") and header[:3] == ["Kernel", "Source", "Result"]:
            moe_header = header
            moe_rows = body
            break
    if moe_rows is None:
        return [f"{LEDGER_REL}: missing `## 3. MoE` kernel table"]
    if "Notes" not in moe_header:
        return [f"{LEDGER_REL}: `## 3. MoE` kernel table missing `Notes` column"]
    notes_idx = moe_header.index("Notes")

    by_id = {}
    for row in moe_rows:
        if not row:
            continue
        m = re.match(r"^(D\d+)\b", row[0])
        if m:
            by_id[m.group(1)] = row

    for row_id in AFFECTED_ROWS:
        row = by_id.get(row_id)
        if row is None:
            errors.append(f"{LEDGER_REL}: missing MoE row {row_id}")
            continue
        notes = row[notes_idx] if len(row) > notes_idx else ""
        if "cooperative launch only" not in notes:
            errors.append(f"{LEDGER_REL}: row {row_id} Notes must state `cooperative launch only`")
        if "MoECooperativeLaunch.md" not in notes:
            errors.append(f"{LEDGER_REL}: row {row_id} Notes must link to `MoECooperativeLaunch.md`")
    return errors


def check(root=ROOT):
    root = Path(root)
    return check_evidence_doc(root) + check_target_ledger(root)


def main(argv=None):
    target = Path(argv[0]) if argv else ROOT
    errors = check(target)
    for err in errors:
        print(err, file=sys.stderr)
    if errors:
        return 1
    print("MoE cooperative-launch evidence and TargetLedger D2-D6 rows match (6 kernels, 11 calls).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
