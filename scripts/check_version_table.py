#!/usr/bin/env python3
"""Check documents/dist/VersionTable.md against cited repository sources (#1696).

Verifies that:
1. The canonical version table exists and states the claim boundary verbatim.
2. Every row has a declared status (`match`, `mismatch`, `unpinned`, `cpu-only`)
   and every `mismatch` row has a non-empty, substantive consequence.
3. Pinned commits, documentation versions, and GPU host versions in the table
   agree with the cited repository files (`PrimitiveSources.md`,
   `LitmusTable.md`, `TileLangSubset.md`, `scripts/gpurun/env.py`,
   `lean-toolchain`, `lake-manifest.json`, `scripts/setup-comparator.sh`, and
   `experiments/interp_gpu/reports/*.md`).
4. `documents/dist/PrimitiveSources.md` §10 item 5 links cleanly to
   `VersionTable.md`.
"""
import ast
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
VERSION_TABLE = Path("documents/dist/VersionTable.md")
PRIMITIVE_SOURCES = Path("documents/dist/PrimitiveSources.md")
LITMUS_TABLE = Path("documents/dist/LitmusTable.md")
TILELANG_SUBSET = Path("documents/TileLangSubset.md")
GPURUN_ENV = Path("scripts/gpurun/env.py")
LEAN_TOOLCHAIN = Path("lean-toolchain")
LAKE_MANIFEST = Path("lake-manifest.json")
SETUP_COMPARATOR = Path("scripts/setup-comparator.sh")
DIST_REPORT = Path("experiments/interp_gpu/reports/dist-tutorials-001.md")
SEQ_REPORT = Path("experiments/interp_gpu/reports/seq-full-001.md")
TILELANG_REPORT = Path("experiments/interp_gpu/reports/tilelang-gemm-sm90.md")

CLAIM_BOUNDARY = (
    "Semantics are read from NVSHMEM 3.6.5, the CUDA C++ memory model pages "
    "as accessed, and the docstrings at the pinned commits; other versions are "
    "outside the claim."
)
MAIN_HEADER = [
    "Source",
    "Version of record / pinned commit",
    "Installed on GPU host",
    "Status",
    "Consequence of mismatch (or boundary)",
]
PLACEHOLDER_RE = re.compile(r"^(?:[-—–]+|n/?a|none|tbd|todo|\?+)$", re.IGNORECASE)
LINK_RE = re.compile(r"\]\(([^)\s]+)\)")


def parse_cells(line):
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def parse_tables(text):
    """Yield (header_cells, body_rows) for each Markdown pipe table."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if (
            lines[i].startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|\s*:?---", lines[i + 1])
        ):
            header = parse_cells(lines[i])
            j = i + 2
            rows = []
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(parse_cells(lines[j]))
                j += 1
            yield header, rows
            i = j
        else:
            i += 1


def extract_gpurun_pins(source_text):
    """Read PINS dict literal from scripts/gpurun/env.py without executing it."""
    tree = ast.parse(source_text)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PINS":
                    return ast.literal_eval(node.value)
    return {}


def find_row(rows, predicate):
    for row in rows:
        if predicate(row[0]):
            return row
    return None


def require_match(pattern, text, label, errors):
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        errors.append(f"could not extract {label} from cited source")
        return None
    return match.group(1)


def check_local_links(root, doc_rel, text, errors):
    doc_path = (root / doc_rel).resolve()
    for match in LINK_RE.finditer(text):
        href = match.group(1).strip("<>")
        url = urlsplit(href)
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            continue
        target = (doc_path.parent / unquote(url.path)).resolve()
        if not target.is_relative_to(root.resolve()) or not target.exists():
            errors.append(f"{doc_rel}: broken relative link {href}")


def check(root=ROOT):
    """Return a list of error strings; empty means all checks passed."""
    root = Path(root)
    errors = []

    vt_path = root / VERSION_TABLE
    if not vt_path.is_file():
        return [f"missing canonical version table: {VERSION_TABLE}"]

    vt_text = vt_path.read_text(encoding="utf-8")
    if CLAIM_BOUNDARY not in vt_text:
        errors.append(
            f"{VERSION_TABLE}: missing required claim boundary sentence"
        )

    check_local_links(root, VERSION_TABLE, vt_text, errors)

    tables = list(parse_tables(vt_text))
    legend = next((rows for hdr, rows in tables if hdr == ["Status", "Meaning"]), None)
    if not legend:
        errors.append(f"{VERSION_TABLE}: missing Status legend table `| Status | Meaning |`")
        allowed_statuses = {"match", "mismatch", "unpinned", "cpu-only"}
    else:
        allowed_statuses = {row[0].strip("`") for row in legend if row}
        for required_status in ("match", "mismatch", "unpinned", "cpu-only"):
            if required_status not in allowed_statuses:
                errors.append(
                    f"{VERSION_TABLE}: Status legend missing `{required_status}`"
                )

    main_rows = next((rows for hdr, rows in tables if hdr == MAIN_HEADER), None)
    if not main_rows:
        errors.append(
            f"{VERSION_TABLE}: missing main version table with columns {MAIN_HEADER}"
        )
        return errors

    mismatch_count = 0
    for idx, row in enumerate(main_rows, 1):
        if len(row) != len(MAIN_HEADER):
            errors.append(
                f"{VERSION_TABLE}: row {idx} has {len(row)} columns, expected {len(MAIN_HEADER)}"
            )
            continue
        source, record, installed, status_cell, consequence = row
        if not source:
            errors.append(f"{VERSION_TABLE}: row {idx} has empty Source")
        if not record:
            errors.append(f"{VERSION_TABLE}: row {source!r} has empty Version of record")
        if not installed:
            errors.append(f"{VERSION_TABLE}: row {source!r} has empty Installed on GPU host")

        m_status = re.fullmatch(r"`([^`]+)`", status_cell)
        status = m_status.group(1) if m_status else None
        if status not in allowed_statuses:
            errors.append(
                f"{VERSION_TABLE}: row {source!r} has invalid Status {status_cell!r}"
            )
        if status == "mismatch":
            mismatch_count += 1
        if not consequence or PLACEHOLDER_RE.fullmatch(consequence):
            errors.append(
                f"{VERSION_TABLE}: row {source!r} ({status}) has empty or placeholder consequence"
            )
        elif status == "mismatch" and len(consequence) < 15:
            errors.append(
                f"{VERSION_TABLE}: mismatch row {source!r} consequence is too short to be informative: {consequence!r}"
            )

    if mismatch_count == 0:
        errors.append(f"{VERSION_TABLE}: expected at least one `mismatch` row")

    # Check GPU environments summary table against scripts/gpurun/env.py
    env_rows = next(
        (rows for hdr, rows in tables if hdr and hdr[0] == "Environment"),
        None,
    )
    pins = extract_gpurun_pins((root / GPURUN_ENV).read_text(encoding="utf-8"))
    if not pins:
        errors.append(f"{GPURUN_ENV}: could not parse PINS")
    if env_rows is None:
        errors.append(f"{VERSION_TABLE}: missing GPU environments summary table")
    else:
        listed_envs = {row[0].strip("`"): row for row in env_rows if row}
        for env_name, (_mod, pin_text, _exact) in pins.items():
            if env_name not in listed_envs:
                errors.append(
                    f"{VERSION_TABLE}: GPU environments table missing {env_name!r} from {GPURUN_ENV}"
                )
            else:
                row_text = " ".join(listed_envs[env_name])
                if pin_text not in row_text:
                    errors.append(
                        f"{VERSION_TABLE}: GPU environments row {env_name!r} does not include gpurun pin {pin_text!r}"
                    )

    # Helper to assert token presence in a matched main-table row
    def check_row_tokens(row_desc, predicate, col_idx, tokens, origin):
        row = find_row(main_rows, predicate)
        if row is None:
            errors.append(f"{VERSION_TABLE}: missing row for {row_desc}")
            return None
        cell = row[col_idx]
        for token in tokens:
            if token and token not in cell:
                errors.append(
                    f"{VERSION_TABLE}: row {row[0]!r} column {MAIN_HEADER[col_idx]!r} "
                    f"missing {token!r} (from {origin})"
                )
        return row

    # 1. Cross-check PrimitiveSources.md pins & §10 item 5 link
    ps_text = (root / PRIMITIVE_SOURCES).read_text(encoding="utf-8")
    td_sha = require_match(
        r"Triton-distributed `7908e4e` \(full hash\s+`([0-9a-f]{40})`\)",
        ps_text,
        "Triton-distributed full hash",
        errors,
    )
    ts_api_sha = require_match(
        r"TileScale `71e7145` \(full hash\s+`([0-9a-f]{40})`\)",
        ps_text,
        "TileScale API full hash",
        errors,
    )
    triton_base_sha = require_match(
        r"Triton `v3\.5\.1` \(commit\s+`([0-9a-f]{40})`\)",
        ps_text,
        "Triton v3.5.1 full hash",
        errors,
    )
    ts_deepep_sha = require_match(
        r"TileScale `9ba8a605` \(full hash\s+`([0-9a-f]{40})`",
        ps_text,
        "TileScale DeepEP full hash",
        errors,
    )
    tl_sha = require_match(
        r"TileLang at `35850c06`\s+\(full hash `([0-9a-f]{40})`\)",
        ps_text,
        "TileLang full hash",
        errors,
    )
    bundled_triton_short = require_match(
        r"bundles Triton at another commit, `([0-9a-f]{7})`",
        ps_text,
        "bundled Triton commit",
        errors,
    )
    nv_ver = require_match(
        r"NVSHMEM version of record\*\*[^\n]*\n[^\n]*: (\d+\.\d+\.\d+)",
        ps_text,
        "NVSHMEM version of record",
        errors,
    )
    nv_hdr_ver = require_match(
        r"installed NVSHMEM (\d+\.\d+\.\d+)\s+headers",
        ps_text,
        "inspected NVSHMEM header version",
        errors,
    )
    cupg_ver = require_match(
        r"CUDA Programming Guide (v\d+\.\d+)",
        ps_text,
        "CUDA Programming Guide version",
        errors,
    )

    check_row_tokens("NVSHMEM manual", lambda s: "NVSHMEM manual" in s, 1, [nv_ver], PRIMITIVE_SOURCES)
    nv_hdr_row = check_row_tokens(
        "NVSHMEM device headers",
        lambda s: "NVSHMEM device headers" in s,
        1,
        [nv_hdr_ver],
        PRIMITIVE_SOURCES,
    )
    if nv_hdr_row and nv_hdr_row[3] != "`mismatch`":
        errors.append(f"{VERSION_TABLE}: NVSHMEM device headers row must have status `mismatch`")

    check_row_tokens(
        "Triton-distributed",
        lambda s: s == "Triton-distributed",
        1,
        [td_sha],
        PRIMITIVE_SOURCES,
    )
    check_row_tokens(
        "Triton (base pin)",
        lambda s: "Triton (base pin" in s,
        1,
        ["v3.5.1", triton_base_sha],
        PRIMITIVE_SOURCES,
    )
    triton_bundled_row = check_row_tokens(
        "Triton (bundled in Triton-distributed)",
        lambda s: "Triton (bundled" in s,
        1,
        ["v3.5.1", bundled_triton_short],
        PRIMITIVE_SOURCES,
    )
    if triton_bundled_row and triton_bundled_row[3] != "`mismatch`":
        errors.append(f"{VERSION_TABLE}: bundled Triton row must have status `mismatch`")

    check_row_tokens(
        "TileScale (API pin)",
        lambda s: "TileScale (API pin)" in s,
        1,
        [ts_api_sha],
        PRIMITIVE_SOURCES,
    )
    ts_deepep_row = check_row_tokens(
        "TileScale (DeepEP v1)",
        lambda s: "TileScale (DeepEP" in s,
        1,
        [ts_deepep_sha, "71e71457"],
        PRIMITIVE_SOURCES,
    )
    if ts_deepep_row and ts_deepep_row[3] != "`mismatch`":
        errors.append(f"{VERSION_TABLE}: TileScale DeepEP row must have status `mismatch`")

    cupg_row = check_row_tokens(
        "CUDA Programming Guide",
        lambda s: "CUDA Programming Guide" in s,
        1,
        [cupg_ver],
        PRIMITIVE_SOURCES,
    )
    if cupg_row and cupg_row[3] != "`mismatch`":
        errors.append(f"{VERSION_TABLE}: CUDA Programming Guide row must have status `mismatch`")

    # Verify PrimitiveSources.md §10 item 5 links to VersionTable.md
    sec10_match = re.search(r"^## 10\. Still open\b(.*)$", ps_text, re.MULTILINE | re.DOTALL)
    if not sec10_match:
        errors.append(f"{PRIMITIVE_SOURCES}: missing `## 10. Still open` section")
    else:
        sec10 = sec10_match.group(1)
        item5_match = re.search(r"^5\.\s+(.*?)(?=^6\.\s+|\Z)", sec10, re.MULTILINE | re.DOTALL)
        if not item5_match:
            errors.append(f"{PRIMITIVE_SOURCES}: missing item 5 in §10")
        elif "[VersionTable.md](VersionTable.md)" not in item5_match.group(1):
            errors.append(
                f"{PRIMITIVE_SOURCES}: §10 item 5 must link to `[VersionTable.md](VersionTable.md)`"
            )

    # 2. Cross-check LitmusTable.md §10 (libcu++ unstable)
    lt_text = (root / LITMUS_TABLE).read_text(encoding="utf-8")
    if "`unstable`" in lt_text:
        libcu_row = check_row_tokens(
            "libcu++",
            lambda s: "libcu++" in s,
            1,
            ["`unstable`"],
            LITMUS_TABLE,
        )
        if libcu_row and libcu_row[3] != "`mismatch`":
            errors.append(f"{VERSION_TABLE}: libcu++ row must have status `mismatch`")

    # 3. Cross-check TileLangSubset.md (TileLang + TVM commits)
    tls_text = (root / TILELANG_SUBSET).read_text(encoding="utf-8")
    tls_tl_sha = require_match(
        r"github\.com/tile-ai/tilelang/blob/([0-9a-f]{40})/",
        tls_text,
        "TileLang commit in TileLangSubset.md",
        errors,
    )
    tls_tvm_sha = require_match(
        r"github\.com/TileLang/tvm/blob/([0-9a-f]{40})/",
        tls_text,
        "TVM commit in TileLangSubset.md",
        errors,
    )
    check_row_tokens(
        "TileLang",
        lambda s: s.startswith("TileLang"),
        1,
        [tl_sha, tls_tl_sha, tls_tvm_sha],
        TILELANG_SUBSET,
    )

    # 4. Cross-check GPU reports (dist-tutorials-001.md, seq-full-001.md, tilelang-gemm-sm90.md)
    dist_rep = (root / DIST_REPORT).read_text(encoding="utf-8")
    gpu_cuda = require_match(r"CUDA `(\d+\.\d+)`", dist_rep, "GPU CUDA", errors)
    gpu_driver = require_match(r"driver `([0-9.]+)`", dist_rep, "GPU driver", errors)
    gpu_python = require_match(r"Python `([0-9.]+)`", dist_rep, "GPU Python", errors)
    gpu_torch_dist = require_match(r"PyTorch `([^`]+)`", dist_rep, "triton-dist PyTorch", errors)
    gpu_triton_dist_ver = require_match(r"Triton `([0-9.]+)`", dist_rep, "triton-dist Triton", errors)
    gpu_td_pkg = require_match(r"`triton_dist` `([^`]+)`", dist_rep, "triton_dist version", errors)
    gpu_nv_lib = require_match(r"NVSHMEM library `([0-9.]+)`", dist_rep, "NVSHMEM library", errors)
    gpu_nv_bind = require_match(r"NVSHMEM bindings `([0-9.]+)`", dist_rep, "NVSHMEM bindings", errors)

    check_row_tokens("NVSHMEM manual", lambda s: "NVSHMEM manual" in s, 2, [gpu_nv_lib], DIST_REPORT)
    check_row_tokens("NVSHMEM bindings", lambda s: "NVSHMEM Python bindings" in s, 2, [gpu_nv_bind], DIST_REPORT)
    check_row_tokens("Triton-distributed", lambda s: s == "Triton-distributed", 2, [gpu_td_pkg], DIST_REPORT)
    check_row_tokens("Triton (bundled)", lambda s: "Triton (bundled" in s, 2, [gpu_triton_dist_ver], DIST_REPORT)
    check_row_tokens("CUDA toolkit & driver", lambda s: "CUDA toolkit" in s, 2, [gpu_cuda, gpu_driver], DIST_REPORT)
    check_row_tokens("PyTorch", lambda s: "PyTorch" in s, 2, [gpu_torch_dist], DIST_REPORT)
    check_row_tokens("Python & OS", lambda s: s.startswith("Python"), 2, [gpu_python], DIST_REPORT)
    check_row_tokens("GPU hardware", lambda s: "GPU hardware" in s, 2, ["NVIDIA H800 PCIe", "sm_90"], DIST_REPORT)

    seq_rep = (root / SEQ_REPORT).read_text(encoding="utf-8")
    gpu_torch_seq = require_match(r"PyTorch (\d+\.\d+\.\d+\+cu\d+)", seq_rep, "seq PyTorch", errors)
    gpu_triton_seq = require_match(r"Triton (\d+\.\d+\.\d+)", seq_rep, "seq Triton", errors)
    check_row_tokens("PyTorch", lambda s: "PyTorch" in s, 2, [gpu_torch_seq], SEQ_REPORT)
    check_row_tokens("Triton (base pin)", lambda s: "Triton (base pin" in s, 2, [gpu_triton_seq], SEQ_REPORT)

    tl_rep = (root / TILELANG_REPORT).read_text(encoding="utf-8")
    gpu_tl_pkg = require_match(r"TileLang ([0-9.]+\+cuda\.git[0-9a-f]+)", tl_rep, "GPU TileLang", errors)
    check_row_tokens("TileLang", lambda s: s.startswith("TileLang"), 2, [gpu_tl_pkg], TILELANG_REPORT)

    # Check gpurun PINS substrings also appear in main table's GPU installed column
    installed_all = "\n".join(row[2] for row in main_rows if len(row) > 2)
    for env_name, (_mod, pin_text, _exact) in pins.items():
        if pin_text not in installed_all:
            errors.append(
                f"{VERSION_TABLE}: main table Installed on GPU host column missing gpurun pin {pin_text!r} ({env_name})"
            )

    # 5. Cross-check Lean / Mathlib / comparator pins
    lean_tc = (root / LEAN_TOOLCHAIN).read_text(encoding="utf-8").strip()
    manifest = json.loads((root / LAKE_MANIFEST).read_text(encoding="utf-8"))
    mathlib_pkg = next((p for p in manifest.get("packages", []) if p.get("name") == "mathlib"), None)
    mathlib_rev = mathlib_pkg["rev"] if mathlib_pkg else None
    mathlib_tag = mathlib_pkg["inputRev"] if mathlib_pkg else None

    comp_text = (root / SETUP_COMPARATOR).read_text(encoding="utf-8")
    comp_rev = require_match(r"^COMPARATOR_REV=([0-9a-f]{40})$", comp_text, "COMPARATOR_REV", errors)
    landrun_rev = require_match(r"^LANDRUN_REV=([0-9a-f]{40})$", comp_text, "LANDRUN_REV", errors)

    check_row_tokens(
        "Lean & Mathlib",
        lambda s: s.startswith("Lean,"),
        1,
        [lean_tc, mathlib_tag, mathlib_rev, comp_rev, landrun_rev],
        f"{LEAN_TOOLCHAIN} / {LAKE_MANIFEST} / {SETUP_COMPARATOR}",
    )

    return errors


def main():
    errors = check(ROOT)
    if errors:
        for err in errors:
            print(f"error: {err}", file=sys.stderr)
        return 1
    vt_text = (ROOT / VERSION_TABLE).read_text(encoding="utf-8")
    main_rows = next(rows for hdr, rows in parse_tables(vt_text) if hdr == MAIN_HEADER)
    mismatches = sum(1 for row in main_rows if len(row) > 3 and row[3] == "`mismatch`")
    print(
        f"[ok] {VERSION_TABLE}: {len(main_rows)} rows ({mismatches} mismatches with consequences) "
        f"agree with cited sources and PrimitiveSources §10 item 5."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
