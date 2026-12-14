#!/usr/bin/env python3
"""Validate documents/dist/UpstreamReportPackage.md (ticket #1705, limits DL-51).

Checks that:
- documents/dist/UpstreamReportPackage.md exists and states the verbatim DL-51
  claim boundary and the 'Not sent upstream' banner;
- every required tutorial and MoE finding row (K1-K4, K6, K8, K12, K17-K19,
  K21, D1-D6) has an entry, with no duplicate entry IDs;
- every entry has non-empty pinned source lines, reading, Lean negative (or
  explicit documentation/reading-level none), hardware evidence, valid
  provisional DL-60 class (#1709), 'Not sent upstream' owner status, and draft
  issue summary;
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
REQUIRED_IDS = (
    'K1', 'K2', 'K3', 'K4', 'K6', 'K8', 'K12',
    'K17', 'K18', 'K19', 'K21',
    'D1', 'D2', 'D3', 'D4', 'D5', 'D6',
)
VALID_CLASSES = frozenset({
    'model counterexample',
    'undocumented reliance',
    'observed failure',
})

HEADING_RE = re.compile(r'^###\s+([A-Za-z0-9_-]+)\s+[—-]\s+(.+)$')
FIELD_RE = re.compile(r'^- \*\*([^*]+?):\*\*\s*(.*)$')
SOURCE_LINE_RE = re.compile(r'(?::\d+|\bL\d+|\blines?\s+\d+)')
CLASS_RE = re.compile(r'^`([^`]+)`')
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

REQUIRED_FIELDS = (
    'Kernel & pinned source',
    'Reading it depends on',
    'Lean negative theorem',
    'Hardware evidence',
    'Provisional DL-60 class (#1709)',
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
        errors.append(f'{rel}: missing provisional DL-60 (#1709) notice in header')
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
    class_counts: Counter[str] = Counter()
    lean_cache: dict[Path, str] = {}
    frozen = load_frozen_statements(root)
    checked_theorems = 0

    for entry_id, fields in entries:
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

        owner_val = fields.get('Owner-decision status', '')
        if owner_val and NOT_SENT_BANNER not in owner_val:
            errors.append(f'{rel}: entry {entry_id} owner status must state {NOT_SENT_BANNER!r}')

        class_val = fields.get('Provisional DL-60 class (#1709)', '')
        class_match = CLASS_RE.match(class_val)
        if not class_match or class_match.group(1) not in VALID_CLASSES:
            errors.append(
                f'{rel}: entry {entry_id} has invalid DL-60 class {class_val!r}; '
                f'expected backticked one of {sorted(VALID_CLASSES)}'
            )
        else:
            class_counts[class_match.group(1)] += 1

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
