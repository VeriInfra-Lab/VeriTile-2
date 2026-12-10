#!/usr/bin/env python3
"""Check that the equivalence-library table names exactly the declarations of its regression target.

Table side: backticked `VeriTile.` names in the Lemma and Negative examples columns of
documents/equiv/EquivalenceLibrary.md. Lean side: the names after `#axiomsClean` and
`#check @` in tests/lean/equiv/Regression.lean. Lean itself fails the build on a name
that does not exist; this check fails when the two lists differ (#245). It also fails
when a negative example has no statement pin, an `example` proved by `:= <name>`.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / 'documents/equiv/EquivalenceLibrary.md'
SUITE = ROOT / 'tests/lean/equiv/Regression.lean'
NAME = re.compile(r'`(VeriTile\.[^`\s]+)`')


def table_names(text, columns=(1, 5)):
    rows = [line.split('|')[1:-1] for line in text.splitlines() if line.startswith('| V1.')]
    return {name for row in rows for column in columns for name in NAME.findall(row[column])}


def suite_names(text):
    return set(re.findall(r'^#(?:axiomsClean |check @)(\S+)', text, re.MULTILINE))


def main():
    text, source = TABLE.read_text(), SUITE.read_text()
    table, suite = table_names(text), suite_names(source)
    pinned = set(re.findall(r':=\s+(VeriTile\.[^\s]+)', source))
    errors = [f'{TABLE.relative_to(ROOT)}: not checked in the regression target: {n}' for n in sorted(table - suite)]
    errors += [f'{SUITE.relative_to(ROOT)}: not in the lemma table: {n}' for n in sorted(suite - table)]
    errors += [f'{SUITE.relative_to(ROOT)}: negative example without a statement pin: {n}'
               for n in sorted(table_names(text, (5,)) - pinned)]
    if not table:
        errors.append(f'{TABLE.relative_to(ROOT)}: no table rows found')
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f'[ok] {len(table)} names in the equivalence-library table match its regression target')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
