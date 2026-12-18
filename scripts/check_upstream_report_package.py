#!/usr/bin/env python3
"""Validate documents/dist/UpstreamReportPackage.md (ticket #1705, limits DL-51).

Checks that:
- documents/dist/UpstreamReportPackage.md exists and states the verbatim DL-51
  claim boundary, the 'Not sent upstream' banner, the signed DL-60 (#1709)
  four-value classification notice, the owner list 47 item 3(c) upstream HEAD
  audit (5faca681), and the F22 (#1798) exclusion guard;
- the package explicitly records F26 (T06:202) and F27 (RS:540) as already
  fixed upstream at 5faca681 and excluded from filing;
- no stale "provisional pending #1709" wording remains anywhere in the package;
- every required tutorial, MoE, and DDP allreduce finding row (K1-K4, K6, K8,
  K12, K17-K19, K21, D1-D6, DDP-allreduce) has an entry, with no duplicate
  entry IDs and no forbidden excluded entries (K25, K26, F22 withdrawn on
  #1798; standalone F26, F27 fixed upstream at 5faca681);
- every entry has non-empty pinned source lines, upstream HEAD (5faca681)
  file & line reference, reading, Lean negative (or explicit
  documentation/reading-level none), hardware evidence, valid signed DL-60
  class (#1709), 'Not sent upstream' owner status, and draft issue summary;
- the Summary table (including its Upstream HEAD (5faca681) column) and
  Counts by DL-60 class (#1709) section match the detailed entries and
  per-class counts exactly;
- every cited Lean theorem name actually exists in its cited .lean file, and
  every cited FrozenStatements.tsv declaration appears in FrozenStatements.tsv;
- no local host paths or upstream-write commands appear in the package.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path('documents/dist/UpstreamReportPackage.md')
FROZEN_STATEMENTS = Path('documents/dist/FrozenStatements.tsv')

CLAIM_BOUNDARY = (
    'The defects are findings under our reading of the documentation; '
    'none has been reported to or confirmed by the kernel authors.'
)
NOT_SENT_BANNER = 'Not sent upstream'
UPSTREAM_HEAD_SHORT = '5faca681'
UPSTREAM_HEAD_FULL = '5faca681ba50fd6ac5fc7e99db6b885cdd0add2b'
UPSTREAM_HEAD_FIELD = f'Upstream file & line today ({UPSTREAM_HEAD_SHORT})'
REQUIRED_IDS = (
    'K1', 'K2', 'K3', 'K4', 'K6', 'K8', 'K12',
    'K17', 'K18', 'K19', 'K21',
    'D1', 'D2', 'D3', 'D4', 'D5', 'D6',
    'DDP-allreduce',
)
VALID_CLASSES = frozenset({
    'model counterexample',
    'undocumented reliance',
    'observed failure',
    'source-read defect',
})
FORBIDDEN_ENTRY_IDS = frozenset({
    'K25',
    'K26',
    'F22',
    'K25-K26',
    'F26',
    'F27',
})

HEADING_RE = re.compile(r'^###\s+([A-Za-z0-9_-]+)\s+[—-]\s+(.+)$')
FIELD_RE = re.compile(r'^- \*\*([^*]+?):\*\*\s*(.*)$')
SOURCE_LINE_RE = re.compile(r'(?::\d+|\bL\d+|\blines?\s+\d+)')
CLASS_RE = re.compile(r'^`([^`]+)`')
STALE_PROVISIONAL_RE = re.compile(
    r'\bprovisional\s+(?:dl-60|pending\s+`?#1709`?|primary\s+class|counts?\b)|'
    r'\bpending\s+`?#1709`?',
    re.IGNORECASE,
)
COUNT_BULLET_RE = re.compile(r'^- `([^`]+)`:\s*\*\*(\d+)\*\*(?:\s*\(([^)]*)\))?')
TOTAL_BULLET_RE = re.compile(r'^- \*\*Total entries:\*\*\s*\*\*(\d+)\*\*')
BACKTICK_TOKEN_RE = re.compile(r'`([A-Za-z0-9_-]+)`')
# Matches "`thm1`, `thm2` in `path/to/File.lean`" (one or more backticked names).
LEAN_CITE_RE = re.compile(
    r'((?:`[A-Za-z_][A-Za-z0-9_.\']*`(?:\s*,\s*`[A-Za-z_][A-Za-z0-9_.\']*`)*))\s+in\s+`([^`]+\.lean)`'
)
BACKTICK_IDENT_RE = re.compile(r'`([A-Za-z_][A-Za-z0-9_.\']*)`')
BACKTICK_LEAN_PATH_RE = re.compile(r'`([^`\s]+\.lean)`')
FROZEN_CITE_RE = re.compile(r'\(in\s+`FrozenStatements\.tsv`:\s*([^)]+)\)')
LOCAL_PATH_RE = re.compile(
    r'(?:/home/|/Users/|/tmp/|/mnt/|/dev/shm/|/root/|(?:^|[\s(`"\'])~/)',
    re.MULTILINE,
)
UPSTREAM_WRITE_CMD_RE = re.compile(
    r'\b(?:gh\s+(?:issue\s+create|pr\s+create|api)|git\s+push|curl)\b',
    re.IGNORECASE,
)
FORK_REL_LINK_RE = re.compile(r'\]\(\.\./\.\./')
BUG_TABLE_CLASSES = frozenset({'model counterexample', 'observed failure'})

REQUIRED_FIELDS = (
    'Kernel & pinned source',
    UPSTREAM_HEAD_FIELD,
    'Reading it depends on',
    'Lean negative theorem',
    'Hardware evidence',
    'DL-60 class (#1709)',
    'Owner-decision status',
    'Draft issue summary & minimal reproducer',
)


def load_frozen_statements(root: Path) -> set[str]:
    path = root / FROZEN_STATEMENTS
    if not path.is_file():
        return set()
    names: set[str] = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#') or line.startswith('statement\t'):
            continue
        names.add(line.split('\t', 1)[0].strip())
    return names


def parse_entries(text: str) -> tuple[list[tuple[str, dict[str, str]]], list[str]]:
    entries: list[tuple[str, dict[str, str]]] = []
    errors: list[str] = []
    current_id: str | None = None
    current_fields: dict[str, str] = {}
    current_field: str | None = None

    for line_no, raw in enumerate(text.splitlines(), 1):
        heading = HEADING_RE.match(raw)
        if heading:
            if current_id is not None:
                entries.append((current_id, current_fields))
            current_id = heading.group(1).strip()
            current_fields = {}
            current_field = None
            continue
        if raw.startswith('## ') or raw.startswith('---'):
            if current_id is not None:
                entries.append((current_id, current_fields))
                current_id = None
                current_fields = {}
                current_field = None
            continue
        if current_id is None:
            continue
        field_match = FIELD_RE.match(raw)
        if field_match:
            key = field_match.group(1).strip()
            val = field_match.group(2).strip()
            if key in current_fields:
                errors.append(f'line {line_no}: duplicate field {key!r} in entry {current_id}')
            current_fields[key] = val
            current_field = key
        elif current_field is not None and raw.strip():
            sep = '\n' if current_fields[current_field] else ''
            current_fields[current_field] += sep + raw.strip()

    if current_id is not None:
        entries.append((current_id, current_fields))
    return entries, errors


def parse_fixed_upstream_section(text: str) -> tuple[str | None, list[str]]:
    """Extract the `## Already fixed upstream at 5faca681...` section body."""
    lines = text.splitlines()
    start_idx = None
    for idx, line in enumerate(lines):
        if line.startswith('## Already fixed upstream') and UPSTREAM_HEAD_SHORT in line:
            start_idx = idx + 1
            break
    if start_idx is None:
        return None, [
            f'missing `## Already fixed upstream at `{UPSTREAM_HEAD_SHORT}`...` section'
        ]
    body_lines: list[str] = []
    for idx in range(start_idx, len(lines)):
        if lines[idx].startswith('## '):
            break
        body_lines.append(lines[idx])
    return '\n'.join(body_lines), []


def parse_summary_table(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Parse `## Summary table` rows as `(entry_id, dl60_class)` pairs."""
    lines = text.splitlines()
    errors: list[str] = []
    start_idx = None
    for idx, line in enumerate(lines):
        if line.strip() == '## Summary table':
            start_idx = idx + 1
            break
    if start_idx is None:
        return [], ['missing `## Summary table` section']

    header_idx = None
    for idx in range(start_idx, len(lines)):
        if lines[idx].startswith('## ') or lines[idx].startswith('### '):
            break
        if lines[idx].startswith('|') and idx + 1 < len(lines) and lines[idx + 1].startswith('| ---'):
            header_idx = idx
            break
    if header_idx is None:
        return [], ['missing markdown table under `## Summary table`']

    headers = [c.strip() for c in lines[header_idx].strip().split('|')[1:-1]]
    if 'Entry' not in headers:
        return [], ['Summary table missing `Entry` column']
    head_col = None
    for idx, h in enumerate(headers):
        if UPSTREAM_HEAD_SHORT in h and 'Upstream HEAD' in h:
            head_col = idx
            break
    if head_col is None:
        return [], [f'Summary table missing `Upstream HEAD ({UPSTREAM_HEAD_SHORT})` column']
    class_col = None
    for idx, h in enumerate(headers):
        if h in ('DL-60 class (`#1709`)', 'DL-60 class (#1709)'):
            class_col = idx
            break
    if class_col is None:
        return [], ['Summary table missing `DL-60 class (`#1709`)` column']
    entry_col = headers.index('Entry')

    rows: list[tuple[str, str]] = []
    for idx in range(header_idx + 2, len(lines)):
        line = lines[idx]
        if not line.startswith('|'):
            break
        cols = [c.strip() for c in line.strip().split('|')[1:-1]]
        if len(cols) <= max(entry_col, class_col, head_col):
            errors.append(f'line {idx + 1}: malformed Summary table row')
            continue
        if not cols[head_col]:
            errors.append(f'line {idx + 1}: Summary table empty Upstream HEAD cell')
            continue
        eid_match = CLASS_RE.match(cols[entry_col])
        cls_match = CLASS_RE.match(cols[class_col])
        if not eid_match:
            errors.append(f'line {idx + 1}: Summary table Entry cell {cols[entry_col]!r} must be backticked')
            continue
        if not cls_match:
            errors.append(f'line {idx + 1}: Summary table class cell {cols[class_col]!r} must be backticked')
            continue
        rows.append((eid_match.group(1), cls_match.group(1)))
    return rows, errors


def parse_counts_section(text: str) -> tuple[dict[str, tuple[int, list[str]]], int | None, list[str]]:
    """Parse `### Counts by DL-60 class (#1709)` bullets."""
    lines = text.splitlines()
    errors: list[str] = []
    start_idx = None
    for idx, line in enumerate(lines):
        if line.strip() in ('### Counts by DL-60 class (`#1709`)', '### Counts by DL-60 class (#1709)'):
            start_idx = idx + 1
            break
    if start_idx is None:
        return {}, None, ['missing `### Counts by DL-60 class (`#1709`)` section']

    counts: dict[str, tuple[int, list[str]]] = {}
    total: int | None = None
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        if line.startswith('## ') or line.startswith('### ') or line.startswith('---'):
            break
        m_cls = COUNT_BULLET_RE.match(line)
        if m_cls:
            cls_name = m_cls.group(1)
            cls_count = int(m_cls.group(2))
            listed = BACKTICK_TOKEN_RE.findall(m_cls.group(3) or '')
            if cls_name in counts:
                errors.append(f'line {idx + 1}: duplicate DL-60 class count bullet {cls_name!r}')
            counts[cls_name] = (cls_count, listed)
            continue
        m_tot = TOTAL_BULLET_RE.match(line)
        if m_tot:
            total = int(m_tot.group(1))
    if total is None:
        errors.append('Counts section missing `- **Total entries:** **<N>**` bullet')
    return counts, total, errors


def lean_decl_exists(lean_text: str, name: str) -> bool:
    short = name.rsplit('.', 1)[-1]
    escaped_full = re.escape(name)
    escaped_short = re.escape(short)
    pat = re.compile(
        r'^\s*(?:@\[[^\]]*\]\s*)*'
        r'(?:private\s+|protected\s+)?'
        r'(?:theorem|lemma|def|abbrev|structure|inductive|instance)\s+'
        rf'(?:(?:[\w.]*\.)?{escaped_short}|{escaped_full})\b',
        re.MULTILINE,
    )
    return bool(pat.search(lean_text))


def check_package(
    root: Path = ROOT,
    package_path: Path | None = None,
) -> tuple[list[str], dict[str, object]]:
    target = package_path if package_path is not None else (root / PACKAGE)
    errors: list[str] = []
    if not target.is_file():
        return [f'{target}: missing upstream report package'], {}

    text = target.read_text(encoding='utf-8')
    rel = str(target.relative_to(root)) if target.is_relative_to(root) else str(target)

    header = text.split('\n## ', 1)[0]
    if CLAIM_BOUNDARY not in header:
        errors.append(f'{rel}: missing verbatim DL-51 claim boundary in header: {CLAIM_BOUNDARY!r}')
    if NOT_SENT_BANNER not in header:
        errors.append(f'{rel}: missing {NOT_SENT_BANNER!r} banner in header')
    if '#1709' not in header:
        errors.append(f'{rel}: missing signed DL-60 (#1709) notice in header')
    if 'F22' not in header or '#1798' not in header:
        errors.append(f'{rel}: missing F22 / #1798 do-not-report guard in header')
    if UPSTREAM_HEAD_FULL not in header:
        errors.append(
            f'{rel}: missing audited upstream HEAD commit {UPSTREAM_HEAD_FULL!r} in header'
        )
    if 'owner list 47 item 3' not in header.lower():
        errors.append(f'{rel}: missing owner list 47 item 3(c) send-scope notice in header')

    fixed_body, fixed_errors = parse_fixed_upstream_section(text)
    errors.extend(f'{rel}: {err}' for err in fixed_errors)
    if fixed_body is not None:
        for fixed_id in ('F26', 'F27'):
            if fixed_id not in fixed_body:
                errors.append(
                    f'{rel}: Already-fixed-upstream section missing {fixed_id!r} exclusion record'
                )

    stale_match = STALE_PROVISIONAL_RE.search(text)
    if stale_match:
        errors.append(
            f'{rel}: contains stale provisional DL-60 wording {stale_match.group(0)!r} '
            f'(#1709 is closed)'
        )
    if LOCAL_PATH_RE.search(text):
        errors.append(f'{rel}: contains forbidden local filesystem path')
    write_cmd_match = UPSTREAM_WRITE_CMD_RE.search(text)
    if write_cmd_match:
        errors.append(
            f'{rel}: contains forbidden upstream-write command {write_cmd_match.group(0)!r}'
        )

    entries, parse_errors = parse_entries(text)
    errors.extend(f'{rel}: {err}' for err in parse_errors)

    seen_ids: set[str] = set()
    entry_classes: dict[str, str] = {}
    ids_by_class: dict[str, list[str]] = {cls: [] for cls in VALID_CLASSES}
    class_counts: Counter[str] = Counter()
    lean_cache: dict[Path, str] = {}
    frozen = load_frozen_statements(root)
    checked_theorems = 0

    for entry_id, fields in entries:
        if entry_id in FORBIDDEN_ENTRY_IDS:
            errors.append(
                f'{rel}: forbidden excluded entry {entry_id!r} must stay out of the report package '
                f'(withdrawn F22 / #1798 or fixed upstream F26/F27)'
            )
            continue
        if entry_id in seen_ids:
            errors.append(f'{rel}: duplicate entry ID {entry_id!r}')
            continue
        seen_ids.add(entry_id)

        for req_field in REQUIRED_FIELDS:
            if not fields.get(req_field, '').strip():
                errors.append(f'{rel}: entry {entry_id} missing or empty field {req_field!r}')

        source_val = fields.get('Kernel & pinned source', '')
        if source_val and not SOURCE_LINE_RE.search(source_val):
            errors.append(f'{rel}: entry {entry_id} source field has no line reference')

        head_val = fields.get(UPSTREAM_HEAD_FIELD, '')
        if head_val:
            if UPSTREAM_HEAD_SHORT not in head_val:
                errors.append(
                    f'{rel}: entry {entry_id} {UPSTREAM_HEAD_FIELD!r} must cite {UPSTREAM_HEAD_SHORT!r}'
                )
            if not SOURCE_LINE_RE.search(head_val):
                errors.append(
                    f'{rel}: entry {entry_id} {UPSTREAM_HEAD_FIELD!r} has no line reference'
                )

        owner_val = fields.get('Owner-decision status', '')
        if owner_val and NOT_SENT_BANNER not in owner_val:
            errors.append(f'{rel}: entry {entry_id} owner status must state {NOT_SENT_BANNER!r}')

        draft_val = fields.get('Draft issue summary & minimal reproducer', '')
        if draft_val and FORK_REL_LINK_RE.search(draft_val):
            errors.append(
                f'{rel}: entry {entry_id} draft issue block contains fork-internal relative link'
            )

        class_val = fields.get('DL-60 class (#1709)', '')
        class_match = CLASS_RE.match(class_val)
        if not class_match or class_match.group(1) not in VALID_CLASSES:
            errors.append(
                f'{rel}: entry {entry_id} has invalid DL-60 class {class_val!r}; '
                f'expected backticked one of {sorted(VALID_CLASSES)}'
            )
        else:
            cls_name = class_match.group(1)
            class_counts[cls_name] += 1
            entry_classes[entry_id] = cls_name
            ids_by_class[cls_name].append(entry_id)
            if cls_name in BUG_TABLE_CLASSES and draft_val and '*Evidence:*' not in draft_val:
                errors.append(
                    f'{rel}: entry {entry_id} ({cls_name}) draft issue block missing `*Evidence:*` line'
                )

        lean_val = fields.get('Lean negative theorem', '')
        if lean_val:
            cites = LEAN_CITE_RE.findall(lean_val)
            has_explicit_none = lean_val.lower().startswith('none (documentation/reading-level only')
            if not cites and not has_explicit_none:
                errors.append(
                    f'{rel}: entry {entry_id} Lean negative field must cite '
                    f'`<theorem>` in `<file.lean>` or start with '
                    f'"none (documentation/reading-level only"'
                )
            for names_blob, rel_lean in cites:
                lean_file = root / rel_lean
                if not lean_file.is_file():
                    errors.append(f'{rel}: entry {entry_id} cites missing Lean file {rel_lean!r}')
                    continue
                if lean_file not in lean_cache:
                    lean_cache[lean_file] = lean_file.read_text(encoding='utf-8')
                lean_text = lean_cache[lean_file]
                for thm_name in BACKTICK_IDENT_RE.findall(names_blob):
                    checked_theorems += 1
                    if not lean_decl_exists(lean_text, thm_name):
                        errors.append(
                            f'{rel}: entry {entry_id} cites nonexistent Lean declaration '
                            f'{thm_name!r} in {rel_lean!r}'
                        )
            for rel_lean in BACKTICK_LEAN_PATH_RE.findall(lean_val):
                if not (root / rel_lean).is_file():
                    msg = f'{rel}: entry {entry_id} cites missing Lean file {rel_lean!r}'
                    if msg not in errors:
                        errors.append(msg)
            for frozen_blob in FROZEN_CITE_RE.findall(lean_val):
                for fq_name in BACKTICK_IDENT_RE.findall(frozen_blob):
                    if frozen and fq_name not in frozen:
                        errors.append(
                            f'{rel}: entry {entry_id} cites {fq_name!r} as in '
                            f'FrozenStatements.tsv, but it is not listed there'
                        )

    missing_ids = [rid for rid in REQUIRED_IDS if rid not in seen_ids]
    if missing_ids:
        errors.append(f'{rel}: missing required entries: {", ".join(missing_ids)}')

    summary_rows, summary_errors = parse_summary_table(text)
    errors.extend(f'{rel}: {err}' for err in summary_errors)
    if not summary_errors:
        summary_seen: set[str] = set()
        for eid, s_cls in summary_rows:
            if eid in FORBIDDEN_ENTRY_IDS:
                errors.append(
                    f'{rel}: Summary table contains forbidden excluded entry {eid!r} '
                    f'(withdrawn F22 / #1798 or fixed upstream F26/F27)'
                )
                continue
            if eid in summary_seen:
                errors.append(f'{rel}: Summary table has duplicate entry {eid!r}')
                continue
            summary_seen.add(eid)
            if s_cls not in VALID_CLASSES:
                errors.append(
                    f'{rel}: Summary table entry {eid!r} has invalid DL-60 class {s_cls!r}; '
                    f'expected one of {sorted(VALID_CLASSES)}'
                )
            elif eid in entry_classes and entry_classes[eid] != s_cls:
                errors.append(
                    f'{rel}: Summary table class for {eid!r} is {s_cls!r}, '
                    f'but detailed entry states {entry_classes[eid]!r}'
                )
        if summary_seen != seen_ids:
            only_summary = sorted(summary_seen - seen_ids)
            only_entries = sorted(seen_ids - summary_seen)
            if only_summary:
                errors.append(
                    f'{rel}: Summary table lists entries absent from detailed sections: {", ".join(only_summary)}'
                )
            if only_entries:
                errors.append(
                    f'{rel}: detailed entries missing from Summary table: {", ".join(only_entries)}'
                )

    stated_counts, stated_total, count_errors = parse_counts_section(text)
    errors.extend(f'{rel}: {err}' for err in count_errors)
    if not count_errors:
        for cls_name in sorted(VALID_CLASSES):
            actual_n = class_counts.get(cls_name, 0)
            if cls_name not in stated_counts:
                errors.append(f'{rel}: Counts section missing bullet for signed DL-60 class {cls_name!r}')
                continue
            stated_n, listed_ids = stated_counts[cls_name]
            if stated_n != actual_n:
                errors.append(
                    f'{rel}: Counts section states {cls_name!r}={stated_n}, '
                    f'but entries give {actual_n}'
                )
            if listed_ids != ids_by_class[cls_name]:
                errors.append(
                    f'{rel}: Counts section lists {listed_ids} for {cls_name!r}, '
                    f'but entries give {ids_by_class[cls_name]}'
                )
        for cls_name in sorted(set(stated_counts) - set(VALID_CLASSES)):
            errors.append(f'{rel}: Counts section lists unknown DL-60 class {cls_name!r}')
        if stated_total is not None and stated_total != len(seen_ids):
            errors.append(
                f'{rel}: Counts section states Total entries={stated_total}, '
                f'but package has {len(seen_ids)} entries'
            )

    stats = {
        'package': rel,
        'entries': len(seen_ids),
        'checked_theorems': checked_theorems,
        'class_counts': dict(class_counts),
    }
    return errors, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='repository root directory')
    parser.add_argument('--package', type=Path, default=None, help='override path to UpstreamReportPackage.md')
    args = parser.parse_args(argv)

    errors, stats = check_package(root=args.root, package_path=args.package)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1
    counts = ', '.join(f'{k}={v}' for k, v in sorted(stats['class_counts'].items()))
    print(
        f"[ok] {stats['package']}: {stats['entries']} entries, "
        f"{stats['checked_theorems']} Lean theorem citations verified ({counts})"
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
