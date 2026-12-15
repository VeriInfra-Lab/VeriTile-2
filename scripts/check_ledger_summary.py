#!/usr/bin/env python3
"""Self-check documents/TargetLedger.md against its rows, frozen tables, and git base (#836, #1707).

Checks performed in default mode:
1. Summary table:
   - The result values are the backticked first cells of `| Value | Meaning |`.
   - The Summary header must be `Group`, `Rows` and those values in legend order.
   - Each group row describes the corresponding `##` section whose table starts
     `| Kernel | Source | Result |`: `Rows` equals the section's row count, each
     value column equals the count of rows with that Result, and any named row
     identifiers (K11, K12–K14, D1) match those rows exactly.
   - The final Summary row must be `Total`, matching the sum of group rows across
     `Rows` and every result-value column (and the sum across value columns).
2. Findings column and Findings summary (#1709):
   - Every kernel table (`| Kernel | Source | Result | ...`) must carry a
     `Findings` column.
   - Each `Findings` cell must be `none`, a paired-row cross-reference
     `same finding(s) as <ID>` (validating `<ID>` exists and carries counted
     findings, without double-counting), or one or more top-level `;`-separated
     entries starting with a backticked recognized finding class
     (`model counterexample`, `undocumented reliance`, `observed failure`, or
     `source-read defect`).
   - The Findings summary table (`| Finding class | Count | Paper bug table | Notes |`)
     must match the per-class row counts, total count, paper bug-table count
     (`model counterexample` + `observed failure` only), and named row IDs.
3. Signed lists:
   - Every `Signed` list / signed declaration claim in the ledger (including
     `**Proved (signed, ...):**`) is parsed and checked against
     `documents/dist/FrozenStatements.tsv` (scoped to the row's linked
     `bench/...` modules when present).
   - A coverage guard reports a parse error for any unrecognized bold heading
     or sign-off parenthetical mentioning `signed` that yields zero claims
     unless it matches the short explicit non-claim allowlist.
   - Assumption registrations named in a `Signed` clause (e.g. D4 A21/A22) are
     checked against `documents/dist/FrozenDefinitions.tsv`.
   - File-level `<File>.lean` signed claims (e.g. Cross-entropy `Spec.lean`) are
     checked to have at least one row for that module in `FrozenStatements.tsv`.
4. State line(s):
   - Every `**State.**` line must match
     `**State.** Updated on YYYY-MM-DD against fork \`main\` at \`<sha>\`.`
     with a valid calendar date and (when git metadata is available) a base commit
     that exists in the repository and is an ancestor of `HEAD`.

Use `--update-state` (with optional `--base <rev>` and `--date <YYYY-MM-DD>`) to
refresh the `**State.**` line(s) in place.
"""
import argparse
import datetime
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / 'documents/TargetLedger.md'
FROZEN_STATEMENTS = ROOT / 'documents/dist/FrozenStatements.tsv'
FROZEN_DEFINITIONS = ROOT / 'documents/dist/FrozenDefinitions.tsv'

ROW_ID = re.compile(r'\b([KDL])(\d+)(?:–\1?(\d+))?\b')
IDENT = re.compile(r'`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)`')
BENCH_LINK = re.compile(r'\(\.\./(bench/[^)#\s]+)\.lean(?:#[^)]*)?\)')
STATE_LINE = re.compile(
    r'^(\*\*State\.\*\* Updated on )(\d{4}-\d{2}-\d{2})( against fork `main` at `)([0-9a-f]{7,40})(`\.)'
)
EXTRA_FINDING_CLASSES = ('source-read defect',)
BUG_TABLE_CLASSES = ('model counterexample', 'observed failure')
SAME_FINDING_RE = re.compile(r'^same findings? as ([KDL]\d+)$')

# Explicit allowlist for bold headings that mention `signed` as negation or prose
# rather than introducing a list of signed declarations.
ALLOWED_NON_CLAIM_SIGNED_BOLD = (
    # Negated headings, e.g. "(evidence only, not a signed row, #187)".
    re.compile(r'(?i)\bnot\s+(?:a\s+)?signed\b'),
    # Prose headings referring to already-signed artifacts ("the signed statements",
    # "the signed BF16 half").
    re.compile(r'(?i)\bthe\s+signed\b'),
)

# Explicit allowlist for parentheticals starting with `(signed...` that refer to
# a signed spec, primitive, assumption, or link badge rather than listing signed
# declarations. Never applied when the parenthetical is followed by `:` or inside
# an unrecognized bold heading.
ALLOWED_NON_CLAIM_SIGNED_PARENS = (
    # Bare status tag `(signed)` or ticket badge `(signed, #165)` on an evidence link.
    re.compile(r'(?i)^\s*signed(?:,\s*#\d+)?\s*$'),
    # Prose references to signed specs/primitives/decisions, e.g. "(signed S7 `...`)",
    # "(signed with §5.9)", "(signed GPU-scope `SyncEdge` ...)", "(signed under decision list ...)".
    re.compile(r'(?i)^\s*signed\s+(?:S\d|with\s+§|GPU-scope\b|under\s+decision\s+list\b)'),
    # Connected-column prose describing what the signed rows abstract ("(signed rows: ...)").
    re.compile(r'(?i)^\s*signed\s+rows:\s'),
    # Assumption sign-off metadata checked via FrozenDefinitions ("(signed on YYYY-MM-DD, owner list ...)").
    re.compile(r'(?i)^\s*signed\s+on\s+\d{4}-\d{2}-\d{2},\s*owner\s+list\b'),
)


def cells(line):
    return [c.strip() for c in re.split(r'(?<!\\)\|', line.strip())[1:-1]]


def tables(lines):
    """Yield (index of the heading above, header cells, body rows as cell lists)."""
    i, heading = 0, None
    while i < len(lines):
        if lines[i].startswith('## '):
            heading = i
        if lines[i].startswith('|') and i + 1 < len(lines) and lines[i + 1].startswith('| ---'):
            j = i + 2
            while j < len(lines) and lines[j].startswith('|'):
                j += 1
            yield heading, cells(lines[i]), [cells(line) for line in lines[i + 2:j]]
            i = j
        else:
            i += 1


def ids(text):
    """Row identifiers named in `text`, with ranges such as K12–K14 expanded."""
    found = set()
    for letter, first, last in ROW_ID.findall(text):
        found.update(f'{letter}{n}' for n in range(int(first), int(last or first) + 1))
    return found


def natural(name):
    return name[0], int(name[1:])


def strip_emphasis(cell):
    return cell.strip().strip('*').strip()


def read_frozen_statements(path=FROZEN_STATEMENTS):
    """Read FrozenStatements.tsv as `{statement: module}`."""
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if parts[0] == 'statement':
            continue
        if len(parts) >= 2:
            rows[parts[0]] = parts[1]
    return rows


def read_frozen_definitions(path=FROZEN_DEFINITIONS):
    """Read FrozenDefinitions.tsv as a set of declaration names."""
    defs = set()
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if parts[0] == 'definition':
            continue
        defs.add(parts[0])
    return defs


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], text=True, capture_output=True)


def has_git_metadata(repo):
    if repo is None:
        return False
    return git(repo, 'rev-parse', '--git-dir').returncode == 0


def resolve_base_commit(repo, rev=None):
    """Resolve `rev` (or merge-base with fork/main, origin/main, else HEAD) to a 9-char SHA."""
    if not has_git_metadata(repo):
        raise ValueError(f'{repo}: no git metadata available to resolve base commit')
    if rev is not None:
        verified = git(repo, 'rev-parse', '--verify', '--quiet', f'{rev}^{{commit}}')
        if verified.returncode != 0:
            raise ValueError(f'base commit {rev!r} is not a valid git commit')
        commit = verified.stdout.strip()
        if git(repo, 'merge-base', '--is-ancestor', commit, 'HEAD').returncode != 0:
            raise ValueError(f'base commit {rev!r} is not an ancestor of HEAD')
    else:
        commit = None
        for ref in ('fork/main', 'origin/main'):
            if git(repo, 'rev-parse', '--verify', '--quiet', f'{ref}^{{commit}}').returncode == 0:
                merged = git(repo, 'merge-base', 'HEAD', ref)
                if merged.returncode == 0 and merged.stdout.strip():
                    commit = merged.stdout.strip()
                    break
        if commit is None:
            head = git(repo, 'rev-parse', '--verify', '--quiet', 'HEAD^{commit}')
            if head.returncode != 0:
                raise ValueError('cannot resolve HEAD commit')
            commit = head.stdout.strip()
    short = git(repo, 'rev-parse', '--short=9', commit)
    if short.returncode != 0 or not short.stdout.strip():
        raise ValueError(f'cannot abbreviate commit {commit!r}')
    return short.stdout.strip()


def check_summary(text):
    """Return mismatch messages for the Summary table (including its Total row)."""
    lines = text.splitlines()
    found = list(tables(lines))
    legend = next((body for _, header, body in found if header == ['Value', 'Meaning']), None)
    if not legend:
        return ['no result-value table `| Value | Meaning |`']
    values = [row[0].strip('`') for row in legend]
    summary = next(((header, body) for _, header, body in found if header[:2] == ['Group', 'Rows']), None)
    if summary is None:
        return ['no Summary table with columns `Group | Rows | ...`']
    header, summary = summary
    if header[2:] != [f'`{v}`' for v in values]:
        return [f'Summary columns {header[2:]} are not the result values {values} in legend order']
    sections = [(lines[heading] if heading is not None else '(no heading)', body)
                for heading, header, body in found
                if header[:3] == ['Kernel', 'Source', 'Result']]
    errors = []
    total_row = None
    if summary and strip_emphasis(summary[-1][0]).lower() == 'total':
        total_row = summary[-1]
        group_rows = summary[:-1]
    else:
        group_rows = summary
        errors.append('Summary table is missing a `Total` row')

    if len(sections) != len(group_rows):
        errors.append(f'{len(group_rows)} Summary group row(s) but {len(sections)} kernel table(s)')

    actual_total_rows = 0
    actual_value_totals = {v: 0 for v in values}
    for row, (title, body) in zip(group_rows, sections):
        group, by_value = row[0], {v: [] for v in values}
        actual_total_rows += len(body)
        for kernel in body:
            result = re.match(r'`([^`]*)`', kernel[2]) if len(kernel) > 2 else None
            if not result or result[1] not in by_value:
                errors.append(f'{title}: row {kernel[0]!r} has no legend value as its Result')
                continue
            name = re.match(r'([KDL]\d+)\b', kernel[0])
            by_value[result[1]].append(name[1] if name else kernel[0])
            actual_value_totals[result[1]] += 1
        stated = [re.match(r'\d+', strip_emphasis(c)) for c in row[1:]]
        if len(row) != 2 + len(values) or not all(stated):
            errors.append(f'Summary row {group!r}: every cell after the group must start with a count')
            continue
        if int(stated[0][0]) != len(body):
            errors.append(f'Summary {group!r} Rows: states {stated[0][0]}, {title!r} has {len(body)} row(s)')
        for value, cell, count in zip(values, row[2:], stated[1:]):
            actual = by_value[value]
            if int(count[0]) != len(actual):
                errors.append(f'Summary {group!r} `{value}`: states {count[0]}, rows give {len(actual)}'
                              f' ({", ".join(actual) or "none"})')
            named = ids(cell)
            if named and named != set(actual):
                errors.append(f'Summary {group!r} `{value}`: names {", ".join(sorted(named, key=natural))},'
                              f' rows give {", ".join(actual) or "none"}')

    if total_row is not None:
        stated_total = [re.match(r'\d+', strip_emphasis(c)) for c in total_row[1:]]
        if len(total_row) != 2 + len(values) or not all(stated_total):
            errors.append("Summary 'Total': every cell after 'Total' must start with a count")
        else:
            stated_rows = int(stated_total[0][0])
            if stated_rows != actual_total_rows:
                errors.append(f"Summary 'Total' Rows: states {stated_rows}, group sections sum to {actual_total_rows}")
            value_sum = 0
            for value, count in zip(values, stated_total[1:]):
                n = int(count[0])
                value_sum += n
                expected = actual_value_totals[value]
                if n != expected:
                    errors.append(f"Summary 'Total' `{value}`: states {n}, group sections sum to {expected}")
            if value_sum != stated_rows:
                errors.append(f"Summary 'Total': value columns sum to {value_sum}, but Rows states {stated_rows}")

    return errors


def _split_top_level_semicolons(text):
    """Split `text` on `;` outside balanced `(...)` and backticks.

    Returns `(parts, error)` where `error` is `None` on valid nesting.
    """
    parts = []
    start = 0
    depth = 0
    in_bt = False
    for i, ch in enumerate(text):
        if ch == '`':
            in_bt = not in_bt
        elif not in_bt:
            if ch == '(':
                depth += 1
            elif ch == ')':
                if depth == 0:
                    return [], 'unmatched `)` in Findings cell'
                depth -= 1
            elif ch == ';' and depth == 0:
                parts.append(text[start:i].strip())
                start = i + 1
    if in_bt:
        return [], 'unclosed backtick in Findings cell'
    if depth != 0:
        return [], 'unclosed `(` in Findings cell'
    parts.append(text[start:].strip())
    return parts, None


def parse_findings_cell(cell, allowed_classes):
    """Parse one `Findings` cell.

    Returns `(classes, cross_ref_target, errors)`.
    """
    raw = cell.strip()
    if not raw:
        return [], None, ['empty Findings cell (expected `none`, `same finding(s) as <ID>`, or finding entries)']
    if raw == 'none':
        return [], None, []
    same = SAME_FINDING_RE.fullmatch(raw)
    if same:
        return [], same.group(1), []
    parts, split_err = _split_top_level_semicolons(raw)
    if split_err is not None:
        return [], None, [split_err]
    classes = []
    errors = []
    for part in parts:
        if not part:
            errors.append('empty entry in Findings cell')
            continue
        match = re.match(r'^`([^`]*)`', part)
        if not match:
            errors.append(f'Findings entry {part!r} must start with a backticked finding class')
            continue
        cls = match.group(1)
        if cls not in allowed_classes:
            errors.append(
                f'unknown finding class {cls!r} (allowed: {", ".join(allowed_classes)})'
            )
            continue
        classes.append(cls)
    return classes, None, errors


def check_findings(text):
    """Verify kernel-table `Findings` cells and the Findings summary table (#1709)."""
    lines = text.splitlines()
    found = list(tables(lines))
    class_legend = next(
        (body for _, header, body in found if header[:2] == ['Class', 'Meaning']),
        None,
    )
    if not class_legend:
        return ['no finding-class table `| Class | Meaning | ...`']
    classes = [row[0].strip('`') for row in class_legend]
    for extra in EXTRA_FINDING_CLASSES:
        if extra not in classes:
            classes.append(extra)

    sections = [
        (lines[heading] if heading is not None else '(no heading)', header, body)
        for heading, header, body in found
        if header[:3] == ['Kernel', 'Source', 'Result']
    ]
    errors = []
    actual_counts = {c: 0 for c in classes}
    rows_by_class = {c: set() for c in classes}
    row_classes = {}
    all_row_ids = set()
    cross_refs = []
    cross_ref_ids = set()

    for title, header, body in sections:
        if 'Findings' not in header:
            errors.append(f'{title}: kernel table is missing a `Findings` column')
            continue
        f_idx = header.index('Findings')
        for row in body:
            label = row[0] if row else '(empty row)'
            id_match = re.match(r'^([KDL]\d+)\b', label)
            row_id = id_match.group(1) if id_match else label
            if id_match:
                all_row_ids.add(row_id)
            if len(row) <= f_idx:
                errors.append(f'{title}: row {label!r} is missing its `Findings` cell')
                continue
            parsed, ref_target, cell_errors = parse_findings_cell(row[f_idx], classes)
            for err in cell_errors:
                errors.append(f'{title}: row {label!r}: {err}')
            if ref_target is not None:
                cross_refs.append((title, label, row_id, ref_target))
                cross_ref_ids.add(row_id)
            else:
                row_classes[row_id] = parsed
                for cls in parsed:
                    actual_counts[cls] += 1
                    if id_match:
                        rows_by_class[cls].add(row_id)

    for title, label, row_id, target_id in cross_refs:
        if target_id == row_id:
            errors.append(f'{title}: row {label!r}: Findings cross-reference points to itself')
        elif target_id not in all_row_ids:
            errors.append(f'{title}: row {label!r}: Findings cross-reference target {target_id!r} not found')
        elif target_id in cross_ref_ids:
            errors.append(f'{title}: row {label!r}: Findings cross-reference target {target_id!r} is also a cross-reference')
        elif not row_classes.get(target_id):
            errors.append(f'{title}: row {label!r}: Findings cross-reference target {target_id!r} has no counted findings')
        else:
            for cls in row_classes[target_id]:
                rows_by_class[cls].add(row_id)

    summary = next(
        ((header, body) for _, header, body in found if header[:2] == ['Finding class', 'Count']),
        None,
    )
    if summary is None:
        errors.append('no Findings summary table with columns `Finding class | Count | ...`')
        return errors

    header, body = summary
    total_row = None
    if body and strip_emphasis(body[-1][0]).lower() == 'total':
        total_row = body[-1]
        class_rows = body[:-1]
    else:
        class_rows = body
        errors.append('Findings summary table is missing a `Total` row')

    stated_classes = [row[0].strip('`') for row in class_rows]
    if stated_classes != classes:
        errors.append(
            f'Findings summary classes {stated_classes} do not match expected classes {classes}'
        )

    bug_table_classes = []
    stated_sum = 0
    for row in class_rows:
        cls = row[0].strip('`')
        if cls not in actual_counts:
            continue
        count_match = re.match(r'^\d+$', strip_emphasis(row[1])) if len(row) > 1 else None
        if not count_match:
            errors.append(f'Findings summary `{cls}`: Count cell {row[1]!r} must be an integer')
            continue
        stated = int(count_match.group(0))
        stated_sum += stated
        actual = actual_counts[cls]
        if stated != actual:
            errors.append(f'Findings summary `{cls}`: states {stated}, rows give {actual}')
        if len(row) >= 3 and row[2].strip().lower().startswith('yes'):
            bug_table_classes.append(cls)
        if len(row) >= 4:
            note_prefix = row[3].split(';', 1)[0]
            named = ids(note_prefix)
            if named and named != rows_by_class[cls]:
                errors.append(
                    f'Findings summary `{cls}`: names {", ".join(sorted(named, key=natural))},'
                    f' rows give {", ".join(sorted(rows_by_class[cls], key=natural)) or "none"}'
                )

    if len(header) >= 3 and tuple(bug_table_classes) != BUG_TABLE_CLASSES:
        errors.append(
            f'Findings summary paper bug table classes {bug_table_classes} must be {list(BUG_TABLE_CLASSES)}'
        )

    if total_row is not None:
        total_match = re.match(r'^\d+$', strip_emphasis(total_row[1])) if len(total_row) > 1 else None
        actual_total = sum(actual_counts.values())
        if not total_match:
            errors.append("Findings summary 'Total': Count cell must be an integer")
        else:
            stated_total = int(total_match.group(0))
            if stated_total != actual_total:
                errors.append(
                    f"Findings summary 'Total': states {stated_total}, rows give {actual_total}"
                )
            if stated_total != stated_sum:
                errors.append(
                    f"Findings summary 'Total': class counts sum to {stated_sum}, but Total states {stated_total}"
                )
        if len(total_row) >= 3:
            bug_match = re.match(r'^\d+', strip_emphasis(total_row[2]))
            expected_bug = sum(actual_counts[c] for c in BUG_TABLE_CLASSES if c in actual_counts)
            if not bug_match:
                errors.append("Findings summary 'Total': Paper bug table cell must start with a count")
            elif int(bug_match.group(0)) != expected_bug:
                errors.append(
                    f"Findings summary 'Total' paper bug table: states {bug_match.group(0)},"
                    f' expected {expected_bug}'
                )

    return errors


def _balanced_paren(text, pos):
    if pos >= len(text) or text[pos] != '(':
        return pos
    depth = 0
    for i in range(pos, len(text)):
        if text[i] == '(':
            depth += 1
        elif text[i] == ')':
            depth -= 1
            if depth == 0:
                return i + 1
    return pos


def _clause_end(text, start, stop_chars=()):
    """Return index of sentence end (`.` followed by space/EOL/`|`) or any char in `stop_chars` outside backticks."""
    in_bt = False
    for i in range(start, len(text)):
        c = text[i]
        if c == '`':
            in_bt = not in_bt
        elif not in_bt:
            if c in stop_chars:
                return i
            if c == '.' and (i + 1 == len(text) or text[i + 1] in ' |'):
                return i
    return len(text)


def _strip_parens(text):
    """Remove balanced `(...)` parentheticals outside backticks."""
    out = []
    depth = 0
    in_bt = False
    for c in text:
        if c == '`':
            in_bt = not in_bt
            if depth == 0:
                out.append(c)
        elif not in_bt:
            if c == '(':
                depth += 1
            elif c == ')' and depth > 0:
                depth -= 1
            elif depth == 0:
                out.append(c)
        elif depth == 0:
            out.append(c)
    return ''.join(out)


def _iter_parens(line):
    """Yield `(start, end, inner, top_inner)` for balanced `(...)` outside backticks and link targets."""
    stack = []
    in_bt = False
    found = []
    for idx, ch in enumerate(line):
        if ch == '`':
            in_bt = not in_bt
        elif not in_bt:
            if ch == '(':
                stack.append(idx)
            elif ch == ')' and stack:
                start = stack.pop()
                if start > 0 and line[start - 1] == ']':
                    continue
                inner = line[start + 1:idx]
                found.append((start, idx + 1, inner, _strip_parens(inner)))
    found.sort(key=lambda item: item[0])
    return found


def _overlaps(span, spans):
    s, e = span
    return any(s < oe and os < e for os, oe in spans)


def _row_bench_prefixes(line):
    """Benchmark module prefixes linked from a ledger line."""
    prefixes = set()
    for match in BENCH_LINK.finditer(line):
        mod = match.group(1).replace('/', '.')
        parts = mod.split('.')
        if len(parts) >= 4 and parts[1] == 'dist':
            prefixes.add('.'.join(parts[:4]))
        elif len(parts) >= 3 and parts[1] == 'nanogpt':
            prefixes.add('.'.join(parts[:3]))
        prefixes.add(mod)
    return prefixes


def extract_signed_claims(line):
    """Extract signed claims from one ledger line.

    Returns `(claims, parse_errors)` where each claim is `(kind, name)` with
    `kind` in `{'stmt', 'def', 'module'}`.
    """
    claims = []
    parse_errors = []
    handled_spans = []

    # 1. Explicit Signed headings: `**Signed** (...):`, `**Signed (...):**`,
    #    `**Signed (...).**`, `**Signed:**`, `**Proved (signed, ...):**`,
    #    and unbolded `Signed (...):`.
    for match in re.finditer(
        r'(?:\*\*Signed\*\*|\*\*Signed\b|\*\*Proved\s*\(\s*signed\b|(?<!\w)Signed\s*\()',
        line,
    ):
        pos = match.start()
        if line[pos:pos + 10] == '**Signed**':
            p = pos + 10
            while p < len(line) and line[p] == ' ':
                p += 1
            if p < len(line) and line[p] == '(':
                p = _balanced_paren(line, p)
            if p < len(line) and line[p] == ':':
                p += 1
                clause = line[p:_clause_end(line, p, stop_chars=(';',))]
                with_idx = clause.find(', with ')
                if with_idx != -1:
                    clause = clause[:with_idx]
                reg_idx = clause.find(', and the registrations of ')
                if reg_idx != -1:
                    reg_part = clause[reg_idx:]
                    which_idx = reg_part.find(', which ')
                    if which_idx != -1:
                        reg_part = reg_part[:which_idx]
                    for name in IDENT.findall(reg_part):
                        claims.append(('def', name))
                    clause = clause[:reg_idx]
                names = IDENT.findall(clause)
                if not names:
                    parse_errors.append('Signed list names no declarations')
                for name in names:
                    claims.append(('stmt', name))
                handled_spans.append((pos, p))
        elif line[pos:pos + 11] == '**Signed:**':
            p = pos + 11
            nxt = line.find('**', p)
            span = line[p:nxt if nxt != -1 else len(line)]
            names = [m.group(1) for m in re.finditer(
                r'`([A-Za-z_][A-Za-z0-9_.]*)`(?:,\s*[^:.]+)?:\s*approved by the owner', span
            )]
            if not names:
                parse_errors.append('`**Signed:**` clause names no approved declarations')
            for name in names:
                claims.append(('stmt', name))
            handled_spans.append((pos, p))
        elif line[pos:pos + 8] == '**Signed':
            p = pos + 8
            while p < len(line) and line[p] == ' ':
                p += 1
            if p < len(line) and line[p] == '(':
                p = _balanced_paren(line, p)
                if line[p:p + 3] == ':**':
                    p += 3
                    clause = line[p:_clause_end(line, p, stop_chars=(';',))]
                    names = IDENT.findall(clause)
                    if not names:
                        parse_errors.append('`**Signed (...):**` list names no declarations')
                    for name in names:
                        claims.append(('stmt', name))
                    handled_spans.append((pos, p))
                elif line[p:p + 3] == '.**':
                    p += 3
                    sent = line[p:_clause_end(line, p)]
                    if ':' in sent:
                        names = IDENT.findall(sent.split(':', 1)[1])
                    elif ' are stated' in sent:
                        names = IDENT.findall(sent.split(' are stated', 1)[0])
                    else:
                        names = []
                    if names:
                        for name in names:
                            claims.append(('stmt', name))
                    elif not re.search(r'\bis the signed\s+`[A-Za-z_][A-Za-z0-9_.]*`\.\s*$', line[:pos]):
                        parse_errors.append('`**Signed (...).**` list names no declarations')
                    handled_spans.append((pos, p))
        elif line[pos:pos + 8] == '**Proved':
            open_p = line.find('(', pos)
            p = _balanced_paren(line, open_p)
            if p > open_p and line[p:p + 3] == ':**':
                p += 3
                clause = line[p:_clause_end(line, p, stop_chars=(';',))]
                names = IDENT.findall(_strip_parens(clause))
                if not names:
                    parse_errors.append('`**Proved (signed, ...):**` list names no declarations')
                for name in names:
                    claims.append(('stmt', name))
                handled_spans.append((pos, p))
        elif line[pos:pos + 6] == 'Signed':
            p = _balanced_paren(line, line.find('(', pos))
            if p < len(line) and line[p] == ':':
                p += 1
                clause = line[p:_clause_end(line, p, stop_chars=(';',))]
                names = IDENT.findall(clause)
                if not names:
                    parse_errors.append('`Signed (...):` list names no declarations')
                for name in names:
                    claims.append(('stmt', name))
                handled_spans.append((pos, p))

    # 2. Inline `<name>, <name> and <name> signed:` (K2 and nanoGPT rows).
    for match in re.finditer(
        r'((?:`[A-Za-z_][A-Za-z0-9_.]*`(?:\s*,\s*|\s+and\s+))*`[A-Za-z_][A-Za-z0-9_.]*`)\s+signed:',
        line,
    ):
        for name in IDENT.findall(match.group(1)):
            claims.append(('stmt', name))
        handled_spans.append((match.start(), match.end()))

    # 3. Inline `signed (<meta>: <name>, ...)` (LayerNorm).
    for match in re.finditer(r'\bsigned\s*\([^:)]*:\s*([^)]+)\)', line):
        names = IDENT.findall(match.group(1))
        for name in names:
            claims.append(('stmt', name))
        if names:
            handled_spans.append((match.start(), match.end()))

    # 4. Inline `signed YYYY-MM-DD: <name>, ...;` (K12 WholeGrid).
    for match in re.finditer(r'\bsigned\s+\d{4}-\d{2}-\d{2}:\s*', line):
        end = _clause_end(line, match.end(), stop_chars=(';', ')'))
        clause = line[match.end():end]
        names = IDENT.findall(clause)
        if not names:
            parse_errors.append('`signed YYYY-MM-DD:` list names no declarations')
        for name in names:
            claims.append(('stmt', name))
        handled_spans.append((match.start(), end))

    # 5. Inline `is the signed `<name>`` (K12/K13/K14 follow-up rows).
    for match in re.finditer(r'\bis the signed\s+`([A-Za-z_][A-Za-z0-9_.]*)`', line):
        claims.append(('stmt', match.group(1)))
        handled_spans.append((match.start(), match.end()))

    # 6. Inline `` `<File>.lean` signed `` (Cross-entropy `Spec.lean`).
    for match in re.finditer(r'`([A-Za-z0-9_]+\.lean)`\s+signed\b', line):
        claims.append(('module', match.group(1)))
        handled_spans.append((match.start(), match.end()))

    # 7. Coverage guard: any bold heading or sign-off parenthetical mentioning
    #    `signed` that yielded zero claims above must be reported unless it is
    #    on the explicit non-claim allowlist.
    for match in re.finditer(r'\*\*([^*\n]+)\*\*', line):
        span = (match.start(), match.end())
        if _overlaps(span, handled_spans):
            continue
        inner = match.group(1)
        if not re.search(r'(?i)\bsigned\b', inner):
            continue
        if any(pat.search(inner) for pat in ALLOWED_NON_CLAIM_SIGNED_BOLD):
            continue
        parse_errors.append(
            f'unrecognized signed bold heading {match.group(0)!r} yielded 0 claims'
        )
        handled_spans.append(span)

    for start, end, inner, top_inner in _iter_parens(line):
        span = (start, end)
        if _overlaps(span, handled_spans):
            continue
        if not re.search(r'(?i)(?:^\s*signed\b|(?:^|[,;]\s*)signed\s*[,:])', top_inner):
            continue
        if re.search(r'(?i)\bnot\s+(?:a\s+)?signed\b', top_inner):
            continue
        followed_by_colon = end < len(line) and line[end] == ':'
        if not followed_by_colon and any(pat.search(inner) for pat in ALLOWED_NON_CLAIM_SIGNED_PARENS):
            continue
        parse_errors.append(
            f'unrecognized signed parenthetical {line[start:end]!r} yielded 0 claims'
        )
        handled_spans.append(span)

    return claims, parse_errors


def _match_statement(name, frozen_statements, prefixes):
    hits = [s for s in frozen_statements if s == name or s.endswith('.' + name)]
    if not hits:
        return [], []
    if prefixes:
        scoped = [s for s in hits if any(
            frozen_statements[s] == p or frozen_statements[s].startswith(p + '.')
            for p in prefixes
        )]
        return scoped, hits
    return hits, hits


def check_signed(text, frozen_statements=None, frozen_definitions=None):
    """Verify every `Signed` list in `text` against FrozenStatements.tsv / FrozenDefinitions.tsv."""
    if frozen_statements is None:
        frozen_statements = read_frozen_statements()
    if frozen_definitions is None:
        frozen_definitions = read_frozen_definitions()
    errors = []
    for lineno, line in enumerate(text.splitlines(), 1):
        claims, parse_errors = extract_signed_claims(line)
        label = cells(line)[0] if line.startswith('|') and cells(line) else f'line {lineno}'
        for err in parse_errors:
            errors.append(f'L{lineno} ({label}): {err}')
        if not claims:
            continue
        prefixes = _row_bench_prefixes(line)
        for kind, name in claims:
            if kind == 'stmt':
                scoped, all_hits = _match_statement(name, frozen_statements, prefixes)
                if not all_hits:
                    errors.append(
                        f'L{lineno} ({label}): signed statement {name!r} is not in documents/dist/FrozenStatements.tsv'
                    )
                elif not scoped:
                    other_mods = sorted({frozen_statements[s] for s in all_hits})
                    errors.append(
                        f'L{lineno} ({label}): signed statement {name!r} has no row in '
                        f'documents/dist/FrozenStatements.tsv under this row\'s modules '
                        f'({", ".join(sorted(prefixes))}); found only in {", ".join(other_mods)}'
                    )
            elif kind == 'def':
                hits = [d for d in frozen_definitions if d == name or d.endswith('.' + name)]
                if not hits:
                    errors.append(
                        f'L{lineno} ({label}): signed definition {name!r} is not in documents/dist/FrozenDefinitions.tsv'
                    )
            elif kind == 'module':
                stem = name[:-5]  # strip .lean
                matching_mods = [p for p in prefixes if p == stem or p.endswith('.' + stem)]
                mod_hits = [s for s, mod in frozen_statements.items() if mod in matching_mods]
                if not mod_hits:
                    errors.append(
                        f'L{lineno} ({label}): signed module {name!r} has no rows in documents/dist/FrozenStatements.tsv'
                    )
    return errors


def check_state(text, repo=ROOT):
    """Validate every `**State.**` line's format, date, and git base commit reachability."""
    errors = []
    state_lines = [
        (lineno, line)
        for lineno, line in enumerate(text.splitlines(), 1)
        if line.startswith('**State.**')
    ]
    if not state_lines:
        return ['missing `**State.**` line']
    check_git = has_git_metadata(repo)
    for lineno, line in state_lines:
        match = STATE_LINE.match(line)
        if not match:
            errors.append(
                f"L{lineno}: malformed **State.** line (expected "
                "'**State.** Updated on YYYY-MM-DD against fork `main` at `<sha>`.')"
            )
            continue
        date_str, sha = match.group(2), match.group(4)
        try:
            datetime.date.fromisoformat(date_str)
        except ValueError:
            errors.append(f'L{lineno}: **State.** line has invalid date {date_str!r}')
        if check_git:
            verified = git(repo, 'rev-parse', '--verify', '--quiet', f'{sha}^{{commit}}')
            if verified.returncode != 0:
                errors.append(
                    f'L{lineno}: **State.** base commit {sha!r} is not a valid commit in repository history'
                )
            elif git(repo, 'merge-base', '--is-ancestor', verified.stdout.strip(), 'HEAD').returncode != 0:
                errors.append(
                    f'L{lineno}: **State.** base commit {sha!r} is not an ancestor of HEAD'
                )
    return errors


def update_state_text(text, *, date_str, base_sha):
    """Rewrite every `**State.**` line in `text` to `date_str` and `base_sha`."""
    try:
        datetime.date.fromisoformat(date_str)
    except ValueError as err:
        raise ValueError(f'invalid --date {date_str!r}; expected YYYY-MM-DD') from err
    if not re.fullmatch(r'[0-9a-f]{7,40}', base_sha):
        raise ValueError(f'invalid base commit SHA {base_sha!r}')
    count = 0
    out_lines = []
    for line in text.splitlines(keepends=True):
        if line.startswith('**State.**'):
            match = STATE_LINE.match(line)
            if not match:
                raise ValueError(f'cannot update malformed **State.** line: {line.strip()!r}')
            line = (
                match.group(1) + date_str + match.group(3) + base_sha + match.group(5)
                + line[match.end():]
            )
            count += 1
        out_lines.append(line)
    if count == 0:
        raise ValueError('no **State.** line found to update')
    return ''.join(out_lines), count


def check(text, *, frozen_statements=None, frozen_definitions=None, repo=ROOT):
    """Return all mismatch messages for Summary, Findings, Signed lists, and State lines."""
    errors = []
    errors.extend(check_summary(text))
    errors.extend(check_findings(text))
    errors.extend(check_signed(text, frozen_statements=frozen_statements, frozen_definitions=frozen_definitions))
    errors.extend(check_state(text, repo=repo))
    return errors


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('ledger', nargs='?', default=str(LEDGER), help='path to TargetLedger.md')
    parser.add_argument('--frozen-statements', default=str(FROZEN_STATEMENTS),
                        help='path to FrozenStatements.tsv')
    parser.add_argument('--frozen-definitions', default=str(FROZEN_DEFINITIONS),
                        help='path to FrozenDefinitions.tsv')
    parser.add_argument('--repo', default=str(ROOT), help='git repository root for State commit checks')
    parser.add_argument('--update-state', action='store_true',
                        help='rewrite the **State.** line(s) in place with the resolved base commit and date')
    parser.add_argument('--base', default=None,
                        help='git revision for --update-state (default: merge-base with fork/main, origin/main, or HEAD)')
    parser.add_argument('--date', default=None,
                        help='YYYY-MM-DD date for --update-state (default: today)')
    return parser


def main(argv=None):
    if isinstance(argv, (str, Path)):
        argv = [str(argv)]
    elif argv is None:
        argv = sys.argv[1:]
    args = build_parser().parse_args(list(argv))
    path = Path(args.ledger).resolve()
    display = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    repo = Path(args.repo).resolve()

    if args.update_state:
        date_str = args.date or datetime.date.today().isoformat()
        try:
            base_sha = resolve_base_commit(repo, args.base)
            updated, count = update_state_text(path.read_text(), date_str=date_str, base_sha=base_sha)
        except ValueError as err:
            print(f'{display}: {err}', file=sys.stderr)
            return 1
        path.write_text(updated)
        print(f'{display}: updated {count} State line(s) to {date_str} against fork `main` at `{base_sha}`.')
        return 0

    frozen_statements = read_frozen_statements(args.frozen_statements)
    frozen_definitions = read_frozen_definitions(args.frozen_definitions)
    errors = check(
        path.read_text(),
        frozen_statements=frozen_statements,
        frozen_definitions=frozen_definitions,
        repo=repo,
    )
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f'{display}: ledger self-check failed ({len(errors)} error(s)); '
              'recount the Summary table from the Result column, fix Findings/Signed entries, or run --update-state.',
              file=sys.stderr)
        return 1
    print(f'{display}: Summary table (including Total), Findings summary, Signed lists, and State line(s) match.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
