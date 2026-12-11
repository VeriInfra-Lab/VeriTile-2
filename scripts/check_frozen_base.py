#!/usr/bin/env python3
"""Check that no row recorded on the main branch changed in the frozen tables.

check_frozen_statements.py compares the two tables only with the build of the
same branch, so a branch that edits a table, or runs --fill or
--accept-definitions, still passes it. This check reads both tables at their
fixed paths documents/dist/FrozenStatements.tsv and FrozenDefinitions.tsv,
once at `git merge-base HEAD <main>` and once in the working tree, and fails
when a row recorded at the merge base was deleted or its fingerprint or its
`signed` text changed. It also fails when a table, or a directory on its path,
is a symbolic link.

A statement whose fingerprint and `signed` text are unchanged may change only
its module to one outside VeriTile.Staging: the move to a main target that
documents/ContributorGuide.md prescribes. It is printed as `[moved]`;
check_frozen_statements.py checks that the new module declares it. New rows
pass here; check_frozen_statements.py accepts them only with `-` or with the
computed fingerprint.

The PENDING baseline of scripts/check_frozen_witnesses.py (#834) may only shrink
(#1053): the check fails when the working tree lists a name that the script at
the merge base does not. The script must assign PENDING exactly once, to a
frozenset('''...'''.split()) literal. Only a merge base whose history never had
the script (the PR that introduced it, #847) sets no constraint; once the gate
is in the merge base's history, the script and its list must exist both at the
merge base and in the working tree, so deleting or renaming it fails.

Similarly, SELF_WITNESSED in scripts/check_frozen_witnesses.py (#1089) must be
assigned exactly once to a frozenset('''...'''.split()) literal once present at
the merge base. Removing a name is always allowed (when a real witness replaces
SELF); adding a new name fails unless owner approval is passed via
VERITILE_FROZEN_OVERRIDE naming that statement.

Similarly, PROP_PREMISE_EXEMPT in scripts/check_frozen_witnesses.py (#1182, #1215)
may only shrink once present at the merge base: it must be assigned exactly once
to a dict literal `{...}` or read-only `types.MappingProxyType({...})` mapping
`(statement, witness)` string pairs to string reasons, with no item-assignment,
deletion, or mutating method calls. Adding a new `(statement, witness)` pair fails
unless owner approval is passed via VERITILE_FROZEN_OVERRIDE using the key
`statement:witness`.

The hosted skip list scripts/ci-hosted-skip.txt (owner decision of 2026-12-11,
list 5, item 5) may only shrink once present at the merge base: a module added
to it fails unless VERITILE_FROZEN_OVERRIDE names it as `hosted-skip:<module>`,
and deleting the file fails (empty it instead).
A widened list would silently drop signed statements from the hosted checks.

<main> is --main, else fork/main, else origin/main; if none exists, or HEAD
has no merge base with it, the check fails.

Override, for the coordinator's sign-off and re-sign batches only:
VERITILE_FROZEN_OVERRIDE=name,name,... allows exactly the named rows (first
column, either table, an added SELF_WITNESSED statement name, or
`statement:witness` for an added PROP_PREMISE_EXEMPT entry, or
`hosted-skip:<module>` for a module added to the hosted skip list) to change or
disappear, and every named row must differ.
Whenever the variable is set, the check says so and prints each overridden
row. scripts/local_gate.sh unsets it, so the gate always checks without it;
the coordinator runs the override check separately.
"""
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys

from check_frozen_statements import DEFINITION_HEADER, ROOT, STATEMENT_HEADER, read

OVERRIDE = 'VERITILE_FROZEN_OVERRIDE'
STATEMENTS = 'documents/dist/FrozenStatements.tsv'
DEFINITIONS = 'documents/dist/FrozenDefinitions.tsv'
WITNESSES = 'scripts/check_frozen_witnesses.py'
HOSTED_SKIP = 'scripts/ci-hosted-skip.txt'
GATE_INTRODUCED = 'a795f15bcba9a909f2dfd9922e9fb14fe69b338e'  # added WITNESSES (#847)


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], text=True, capture_output=True)


def rows(relative, header, text):
    return {row[0]: row for row in read(Path(relative), header, text)[1].values()}


def has_binding(text, var_name):
    """Whether `text` binds `var_name`."""
    if text is None:
        return False
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.Name) and n.id == var_name and not isinstance(n.ctx, ast.Load)
               for n in ast.walk(tree))


def frozenset_names(text, where, var_name, label):
    """The names in `var_name = frozenset('''...'''.split())` of `text`.

    Requires exactly one binding of `var_name` anywhere in the script, of the form
    `<var_name> = frozenset('''...'''.split())`; a second or augmented assignment fails.
    """
    fail = ValueError(f'cannot find {label} in {WITNESSES} at {where}: it needs exactly one '
                      f"assignment {var_name} = frozenset('''...'''.split())")
    if text is None:
        raise fail
    try:
        tree = ast.parse(text)
    except SyntaxError:
        raise fail from None
    bound = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == var_name and not isinstance(n.ctx, ast.Load)]
    single = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1 and n.targets[0] in bound]
    if len(bound) != 1 or len(single) != 1:
        raise fail
    value = single[0].value
    match value:
        case ast.Call(func=ast.Name(id='frozenset'), keywords=[], args=[ast.Call(
                func=ast.Attribute(value=ast.Constant(value=str() as names), attr='split'), args=[], keywords=[])]):
            return set(names.split())
    raise fail


def pending(text, where):
    """The names on the PENDING baseline of the witness gate's source `text`."""
    return frozenset_names(text, where, 'PENDING', 'the PENDING baseline')


def self_witnessed(text, where):
    """The names on the SELF_WITNESSED list of the witness gate's source `text`."""
    return frozenset_names(text, where, 'SELF_WITNESSED', 'the SELF_WITNESSED list')


def has_prop_premise_exempt(text):
    """Whether `text` binds PROP_PREMISE_EXEMPT at top level."""
    return has_binding(text, 'PROP_PREMISE_EXEMPT')


def prop_premise_exempt(text, where, *, require_mapping_proxy=False):
    """The `(statement, witness)` keys in PROP_PREMISE_EXEMPT of `text`.

    Requires exactly one top-level assignment `PROP_PREMISE_EXEMPT = types.MappingProxyType({...})`
    (also accepting legacy `{...}` at historical merge bases when `require_mapping_proxy=False`)
    with string-literal tuple keys and string-literal values, and rejects any item assignment,
    deletion, or mutating method call on `PROP_PREMISE_EXEMPT`.
    """
    fail = ValueError(f'cannot find PROP_PREMISE_EXEMPT in {WITNESSES} at {where}: it needs exactly one '
                      "assignment PROP_PREMISE_EXEMPT = types.MappingProxyType({(statement, witness): reason, ...}) "
                      "with no runtime mutations")
    if text is None:
        raise fail
    try:
        tree = ast.parse(text)
    except SyntaxError:
        raise fail from None
    bound = [n for n in ast.walk(tree)
             if isinstance(n, ast.Name) and n.id == 'PROP_PREMISE_EXEMPT' and not isinstance(n.ctx, ast.Load)]
    single = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1 and n.targets[0] in bound]
    if len(bound) != 1 or len(single) != 1:
        raise fail
    # Reject any subscript store/del (`PROP_PREMISE_EXEMPT[k] = v`, `del PROP_PREMISE_EXEMPT[k]`)
    # or non-read-only attribute access (`PROP_PREMISE_EXEMPT.update(...)`, `.setdefault(...)`, etc.).
    read_only_attrs = {'items', 'keys', 'values', 'get', 'copy'}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name) and node.value.id == 'PROP_PREMISE_EXEMPT'
                and not isinstance(node.ctx, ast.Load)):
            raise fail
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name) and node.value.id == 'PROP_PREMISE_EXEMPT'
                and node.attr not in read_only_attrs):
            raise fail
    value = single[0].value
    match value:
        case ast.Call(func=ast.Attribute(value=ast.Name(id='types'), attr='MappingProxyType'),
                      args=[ast.Dict() as mapping], keywords=[]):
            pass
        case ast.Dict() as mapping if not require_mapping_proxy:
            pass
        case _:
            raise fail
    keys = set()
    for k, v in zip(mapping.keys, mapping.values):
        match (k, v):
            case (ast.Tuple(elts=[ast.Constant(value=str() as stmt), ast.Constant(value=str() as wit)]),
                  ast.Constant(value=str())):
                keys.add((stmt, wit))
            case _:
                raise fail
    return keys


def skip_modules(text):
    """The modules (first column) of a hosted skip list."""
    return {line.split('\t')[0] for line in text.splitlines() if line.strip() and not line.startswith('#')}


def staging(module):
    return module == 'VeriTile.Staging' or module.startswith('VeriTile.Staging.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--main', help='main branch ref (default: fork/main, else origin/main)')
    parser.add_argument('--repo', type=Path, default=ROOT, help='repository to check (default: this one)')
    parser.add_argument('--witness-anchor', default=GATE_INTRODUCED,
                        help='commit anchor after which the witness script must exist (default: GATE_INTRODUCED)')
    args = parser.parse_args()
    repo = args.repo
    candidates = [args.main] if args.main else ['fork/main', 'origin/main']
    ref = next((r for r in candidates if not git(repo, 'rev-parse', '--verify', '--quiet', r + '^{commit}').returncode),
               None)
    if ref is None:
        raise ValueError(f'no main ref found among {", ".join(candidates)}')
    merged = git(repo, 'merge-base', 'HEAD', ref)
    if merged.returncode:
        raise ValueError(f'no merge base of HEAD and {ref}')
    base = merged.stdout.strip()
    if OVERRIDE in os.environ:
        print(f'[override] {OVERRIDE} is set: {os.environ[OVERRIDE]!r}')
    allowed = {name.strip() for name in os.environ.get(OVERRIDE, '').split(',') if name.strip()}
    changed, errors, overridden, moved, counts = set(), [], [], [], []
    for relative, header, key in ((STATEMENTS, STATEMENT_HEADER, slice(1, 4)), (DEFINITIONS, DEFINITION_HEADER, slice(1, 2))):
        parts = relative.split('/')
        links = [p for p in ('/'.join(parts[:i]) for i in range(1, len(parts) + 1)) if (repo / p).is_symlink()]
        if links:
            raise ValueError(f'{links[0]} is a symbolic link; the frozen tables must be regular files at {relative}')
        # A table absent at the merge base has no recorded rows; one absent now has none left.
        shown = git(repo, 'show', f'{base}:{relative}') \
            if not git(repo, 'cat-file', '-e', f'{base}:{relative}').returncode else None
        if shown and shown.returncode:
            raise ValueError(f'cannot read {relative} at {base}')
        old = rows(relative, header, shown.stdout if shown else '')
        path = repo / relative
        new = rows(relative, header, path.read_text() if path.exists() else '')
        table = parts[-1]
        counts.append(f'{len(old)} {table} row(s), {len(set(new) - set(old))} new')
        for name, row in old.items():
            now = new.get(name)
            if now and now[key] == row[key]:
                continue
            if now and key.stop == 4 and now[2:4] == row[2:4] and not staging(now[1]):
                moved.append(f'{name}: {row[1]} → {now[1]}')
                continue
            line = f'{table}: {name}: recorded {" ".join(row[key])}, now ' + (' '.join(now[key]) if now else 'deleted')
            changed.add(name)
            (overridden if name in allowed else errors).append(line)
    # Check PENDING, SELF_WITNESSED, and PROP_PREMISE_EXEMPT before finalizing override accounting so
    # VERITILE_FROZEN_OVERRIDE can record owner-approved SELF_WITNESSED and PROP_PREMISE_EXEMPT additions.
    touched = git(repo, 'log', '-1', '--format=%H', base, '--', WITNESSES)
    if touched.returncode:
        raise ValueError(f'cannot read the history of {WITNESSES} at {base}')
    if touched.stdout.strip() or not git(repo, 'merge-base', '--is-ancestor', args.witness_anchor, base).returncode:
        shown = git(repo, 'show', f'{base}:{WITNESSES}')
        script = repo / WITNESSES
        wt_text = script.read_text() if script.is_file() else None
        now = pending(wt_text, 'the working tree')
        if shown.returncode:
            raise ValueError(f'the witness gate {WITNESSES} is missing at the merge base {base[:12]}; '
                             'a branch may not delete or rename it')
        added = sorted(now - pending(shown.stdout, base[:12]))
        if added:
            raise ValueError(f'the PENDING baseline in {WITNESSES} may only shrink (#1053), but it gained, since the '
                             f'merge base {base[:12]} with {ref}:\n' + '\n'.join(added))
        counts.append(f'{len(now)} PENDING name(s), 0 new')
        if has_binding(shown.stdout, 'SELF_WITNESSED'):
            base_self = self_witnessed(shown.stdout, base[:12])
            now_self = self_witnessed(wt_text, 'the working tree')
            added_self = sorted(now_self - base_self)
            for name in added_self:
                changed.add(name)
                line = f'SELF_WITNESSED: {name}: added since merge base {base[:12]}'
                (overridden if name in allowed else errors).append(line)
            counts.append(f'{len(now_self)} SELF_WITNESSED name(s), {len(added_self)} new')
        elif has_binding(wt_text, 'SELF_WITNESSED'):
            now_self = self_witnessed(wt_text, 'the working tree')
            counts.append(f'{len(now_self)} SELF_WITNESSED name(s) (baseline introduced)')
        if has_prop_premise_exempt(shown.stdout):
            base_exempt = prop_premise_exempt(shown.stdout, base[:12], require_mapping_proxy=False)
            now_exempt = prop_premise_exempt(wt_text, 'the working tree', require_mapping_proxy=True)
            added_exempt = sorted(now_exempt - base_exempt)
            for stmt, wit in added_exempt:
                token = f'{stmt}:{wit}'
                changed.add(token)
                line = f'PROP_PREMISE_EXEMPT: {token}: added since merge base {base[:12]}'
                (overridden if token in allowed else errors).append(line)
            counts.append(f'{len(now_exempt)} PROP_PREMISE_EXEMPT entry(s), {len(added_exempt)} new')
        elif has_prop_premise_exempt(wt_text):
            now_exempt = prop_premise_exempt(wt_text, 'the working tree', require_mapping_proxy=True)
            counts.append(f'{len(now_exempt)} PROP_PREMISE_EXEMPT entry(s) (baseline introduced)')
    shown = git(repo, 'show', f'{base}:{HOSTED_SKIP}')
    if not shown.returncode:  # a merge base without the list sets no constraint
        path = repo / HOSTED_SKIP
        if not path.is_file():
            # deleting it would lift this rule for the next PR, which could add a new list
            raise ValueError(f'{HOSTED_SKIP} exists at the merge base {base[:12]} but not in the working tree; '
                             'empty the list instead of deleting it')
        now_skip = skip_modules(path.read_text())
        added_skip = sorted(now_skip - skip_modules(shown.stdout))
        for module in added_skip:
            token = f'hosted-skip:{module}'
            changed.add(token)
            line = f'{HOSTED_SKIP}: {module}: added since merge base {base[:12]}'
            (overridden if token in allowed else errors).append(line)
        counts.append(f'{len(now_skip)} hosted-skip module(s), {len(added_skip)} new')
    for name in sorted(allowed - changed):
        errors.append(f'{OVERRIDE} names {name}, which did not change')
    for line in moved:
        print(f'[moved] {line}')
    for line in overridden:
        print(f'[override] {line}')
    if errors:
        raise ValueError(f'frozen rows recorded at the merge base {base[:12]} with {ref} changed:\n' +
                         '\n'.join(errors) + f'\nOnly a coordinator sign-off may change them, by naming the rows in '
                         f'{OVERRIDE} (see --help).')
    print(f'[ok] frozen tables keep every row of the merge base {base[:12]} with {ref} ({"; ".join(counts)})')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        raise SystemExit(1)
