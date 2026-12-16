#!/usr/bin/env python3
"""Check that every signed statement under bench/dist/ has one #stmtSurfaceSubset command.

Reads documents/dist/FrozenStatements.tsv, selects every signed statement whose
declaring module lives under bench.dist.*, and verifies that its Lean source file
contains exact count == 1 active `#stmtSurfaceSubset <name> ⊆ [...]` command
resolving to that statement (ignoring `--` and nested `/- ... -/` comments, string
literals, and `#guard_msgs ... in` guarded commands).
"""
from pathlib import Path
import re
import sys

from check_frozen_statements import ROOT, STATEMENT_HEADER, STATEMENTS, read
from check_test_sorry import LEX_PART, views

BENCH_DIST_PREFIX = ('bench', 'dist')
IDENT = rf'{LEX_PART}(?:\.{LEX_PART})*'
# Top-level scope commands (matched per line on comment/string-blanked code).
NAMESPACE_CMD = re.compile(rf'^\s*namespace\s+({IDENT})\s*$')
SECTION_CMD = re.compile(rf'^\s*(?:noncomputable\s+)?section(?:\s+({IDENT}))?\s*$')
END_CMD = re.compile(rf'^\s*end(?:\s+({IDENT}))?\s*$')
# Active `#stmtSurfaceSubset <ident> ⊆ [...]` command.
STMT_SURFACE_CMD = re.compile(
    rf'(?<![\w.])#stmtSurfaceSubset\s+(?P<ident>{IDENT})\s*⊆\s*\[(?P<allow>[^\[\]]*)\]',
    re.DOTALL,
)
# Prefix that suppresses elaboration errors on the following command.
MODIFIER_IN = r'(?:(?:set_option|open)\b[^#\n]*?\bin\s+)'
GUARD_PREFIX = re.compile(
    rf'#guard_msgs\s*(?:\([^)]*\)\s*)?\bin\s+(?:{MODIFIER_IN})*$',
    re.DOTALL,
)


def _split_ident(ident):
    """Split a Lean dotted identifier into plain name components, stripping `«»`."""
    parts = re.findall(LEX_PART, ident)
    return tuple(part[1:-1] if part.startswith('«') and part.endswith('»') else part for part in parts)


def _is_bench_dist_module(module):
    return tuple(module.split('.'))[:2] == BENCH_DIST_PREFIX


def _line_namespaces(code):
    """Return the active Lean namespace tuple before each 1-based line in comment-blanked code."""
    stack = []  # list of ('ns' | 'sec', component_or_none)
    by_line = {}
    for lineno, line in enumerate(code.splitlines(), 1):
        by_line[lineno] = tuple(name for kind, name in stack if kind == 'ns' and name is not None)
        if m := NAMESPACE_CMD.match(line):
            for part in _split_ident(m.group(1)):
                stack.append(('ns', part))
        elif m := SECTION_CMD.match(line):
            if m.group(1):
                for part in _split_ident(m.group(1)):
                    stack.append(('sec', part))
            else:
                stack.append(('sec', None))
        elif m := END_CMD.match(line):
            if m.group(1):
                for part in reversed(_split_ident(m.group(1))):
                    if stack and stack[-1][1] == part:
                        stack.pop()
            elif stack:
                stack.pop()
    return by_line


def _is_guarded(code, start):
    """True when the command at `start` is immediately prefixed by `#guard_msgs ... in`."""
    window_start = max(0, start - 512)
    prefix = code[window_start:start]
    # Limit to the text after the last blank line or preceding `#` command (excluding `#guard_msgs`).
    return bool(GUARD_PREFIX.search(prefix))


def parse_stmt_surface_subsets(text):
    """Return `(line, ident_parts, active_ns_parts)` for each active `#stmtSurfaceSubset` in `text`."""
    code, _ = views(text)
    ns_by_line = _line_namespaces(code)
    found = []
    for match in STMT_SURFACE_CMD.finditer(code):
        if _is_guarded(code, match.start()):
            continue
        lineno = code.count('\n', 0, match.start()) + 1
        ident_parts = _split_ident(match.group('ident'))
        found.append((lineno, ident_parts, ns_by_line.get(lineno, ())))
    return found


def resolve_candidate(ident_parts, active_ns, targets):
    """Resolve `ident_parts` in `active_ns` against `targets`, returning the matched FQN or None."""
    if not ident_parts:
        return None
    if ident_parts[0] == '_root_':
        name = '.'.join(ident_parts[1:])
        return name if name in targets else None
    for depth in range(len(active_ns), -1, -1):
        name = '.'.join(active_ns[:depth] + ident_parts)
        if name in targets:
            return name
    return None


def bench_dist_statements(tsv_path=STATEMENTS):
    """Return `[(statement, module), ...]` for every signed statement under `bench.dist.*`."""
    _, rows = read(tsv_path, STATEMENT_HEADER)
    return [
        (statement, module)
        for _, (statement, module, _, _) in sorted(rows.items())
        if _is_bench_dist_module(module)
    ]


def check(root=ROOT, tsv_path=None):
    """Return `(checked_count, module_count, errors)` for all `bench/dist/` signed statements."""
    tsv = tsv_path if tsv_path is not None else root / 'documents/dist/FrozenStatements.tsv'
    entries = bench_dist_statements(tsv)
    by_module = {}
    for statement, module in entries:
        by_module.setdefault(module, []).append(statement)

    errors = []
    for module, statements in sorted(by_module.items()):
        rel_path = module.replace('.', '/') + '.lean'
        path = root / rel_path
        if not path.is_file():
            for statement in statements:
                errors.append(f'{statement} ({module}, {rel_path}): declaring file does not exist')
            continue
        targets = set(statements)
        hits = {statement: [] for statement in statements}
        for lineno, ident_parts, active_ns in parse_stmt_surface_subsets(path.read_text(encoding='utf-8')):
            resolved = resolve_candidate(ident_parts, active_ns, targets)
            if resolved is not None:
                hits[resolved].append(lineno)
        for statement in statements:
            lines = hits[statement]
            if not lines:
                errors.append(f'{statement} ({module}, {rel_path}): missing #stmtSurfaceSubset')
            elif len(lines) > 1:
                joined = ', '.join(str(line) for line in lines)
                errors.append(
                    f'{statement} ({module}, {rel_path}): expected 1 #stmtSurfaceSubset, '
                    f'found {len(lines)} (lines {joined})'
                )
    return len(entries), len(by_module), errors


def main(root=ROOT, tsv_path=None):
    try:
        checked, modules, errors = check(root, tsv_path)
    except (OSError, ValueError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        return 1
    if checked == 0:
        print('[FAIL] No bench/dist/ signed statements found in FrozenStatements.tsv.', file=sys.stderr)
        return 1
    for error in errors:
        print(f'[FAIL] {error}', file=sys.stderr)
    if errors:
        print(
            f'[FAIL] {len(errors)} bench/dist/ signed statement(s) failed the #stmtSurfaceSubset check '
            f'({checked} checked across {modules} module(s)).',
            file=sys.stderr,
        )
        return 1
    print(
        f'[ok] {checked} bench/dist/ signed statement(s) across {modules} module(s) '
        'each have exactly one #stmtSurfaceSubset line.'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
