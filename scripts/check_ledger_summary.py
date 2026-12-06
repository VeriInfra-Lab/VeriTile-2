#!/usr/bin/env python3
"""Fail when the Summary table of documents/TargetLedger.md disagrees with its rows (#836).

The result values are the backticked first cells of the `| Value | Meaning |`
table. The Summary header must be `Group`, `Rows` and those values in order.
The i-th Summary row describes the i-th `##` section whose table starts
`| Kernel | Source | Result |`. A row's result is the first
backticked value in its Result cell and must be a legend value. Each Summary
cell starts with its count; `Rows` must equal the section's row count and each
value column the number of rows with that value. If a value cell names row
identifiers (K11, K12–K14, D1), they must be exactly the rows with that value.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / 'documents/TargetLedger.md'
ROW_ID = re.compile(r'\b([KDL])(\d+)(?:–\1?(\d+))?\b')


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


def check(text):
    """Return a list of mismatch messages; empty when the Summary matches the rows."""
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
    if len(sections) != len(summary):
        errors.append(f'{len(summary)} Summary row(s) but {len(sections)} kernel table(s)')
    for row, (title, body) in zip(summary, sections):
        group, by_value = row[0], {v: [] for v in values}
        for kernel in body:
            result = re.match(r'`([^`]*)`', kernel[2]) if len(kernel) > 2 else None
            if not result or result[1] not in by_value:
                errors.append(f'{title}: row {kernel[0]!r} has no legend value as its Result')
                continue
            name = re.match(r'([KDL]\d+)\b', kernel[0])
            by_value[result[1]].append(name[1] if name else kernel[0])
        stated = [re.match(r'\d+', c) for c in row[1:]]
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
    return errors


def main(path=LEDGER):
    path = Path(path).resolve()
    errors = check(path.read_text())
    path = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f'{path}: the Summary table disagrees with the rows; recount it from the Result column.',
              file=sys.stderr)
        return 1
    print(f'{path}: the Summary table matches the rows.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(*sys.argv[1:]))
