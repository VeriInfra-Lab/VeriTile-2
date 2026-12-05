#!/usr/bin/env python3
"""Conservative source import-closure impact check for a merge lane (#969).

Exit 0 means the full fingerprint check may be skipped on this lane; exit 1
means it must run. Uncertainty always requires the full check. This does not
replace check_frozen_base.py, the witness gate, or the periodic main check.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess

if __package__:
    from .check_frozen_statements import STATEMENT_HEADER, read
else:
    from check_frozen_statements import STATEMENT_HEADER, read

ROOT = Path(__file__).resolve().parents[1]
TABLE = 'documents/dist/FrozenStatements.tsv'
DEFINITIONS = 'documents/dist/FrozenDefinitions.tsv'
PROJECT_ROOTS = {'VeriTile', 'bench', 'tests'}


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, text=True, stderr=subprocess.PIPE).rstrip('\n')


def module_source(module):
    parts = module.split('.')
    if not parts or any(not part or '/' in part or '\\' in part or '«' in part or '»' in part for part in parts):
        raise ValueError(f'unsupported module name: {module}')
    return '/'.join(parts) + '.lean'


def source_file(root, relative, tracked):
    path = root / relative
    if relative not in tracked or not path.is_file() or path.resolve() != path:
        raise ValueError(f'missing, untracked or aliased import: {relative}')
    return path


class LeanDeps:
    """Use Lean's actual source-header parser, not a regex or stale .olean graph."""

    def __init__(self, root):
        self.root = root
        # Coordinator lanes link their build directory to a separate artifact
        # store. Resolve that one directory; the reached sources must still
        # be ordinary tracked files of this checkout, not of the store.
        self.logical_local = root / '.lake/build/lib/lean'
        self.local = self.logical_local.resolve()
        prefix = Path(subprocess.check_output(['lake', 'env', 'lean', '--print-prefix'], cwd=root,
                                              text=True).strip()).resolve()
        self.lean = prefix / 'bin/lean'
        lean_path = subprocess.check_output(['lake', 'env', 'printenv', 'LEAN_PATH'], cwd=root,
                                            text=True).strip()
        self.env = dict(os.environ, LEAN_PATH=lean_path)
        self.external = [(prefix / 'lib/lean').resolve()]
        packages = (root / '.lake/packages').resolve()
        found_local = False
        for entry in lean_path.split(os.pathsep):
            path = Path(entry).resolve()
            if path == self.local:
                found_local = True
                continue
            if path in self.external:
                continue
            if not path.is_relative_to(packages):
                raise ValueError(f'unexpected Lean path: {path}')
            self.external.append(path)
        if not found_local or any(self.local.is_relative_to(path) or path.is_relative_to(self.local)
                                  for path in [*self.external, packages]):
            raise ValueError('missing or ambiguous local Lean artifact directory')

    def __call__(self, path):
        output = subprocess.check_output([str(self.lean), '--deps', str(path)], cwd=self.root,
                                         env=self.env, text=True)
        result = []
        for line in output.splitlines():
            dependency = Path(line)
            if not dependency.is_absolute() or dependency.suffix != '.olean':
                raise ValueError(f'unexpected Lean dependency output: {line}')
            # Lean can print either spelling of the lane's artifact path.
            # Only the directory alias is supported. A per-module alias
            # could turn a local dependency into an apparently external one.
            local_base = next((base for base in (self.logical_local, self.local)
                               if dependency.is_relative_to(base)), None)
            if local_base is not None:
                relative = dependency.relative_to(local_base)
                if dependency.resolve() != self.local / relative:
                    raise ValueError(f'aliased local Lean artifact: {dependency}')
                result.append(relative.with_suffix('.lean').as_posix())
                continue
            dependency = dependency.resolve()
            if dependency.is_relative_to(self.local):
                raise ValueError(f'unexpected alias into local Lean artifacts: {dependency}')
            for directory in self.external:
                if dependency.is_relative_to(directory):
                    # If the checkout also claims that module, do not silently
                    # assume resolution to the external package was intentional.
                    candidate = dependency.relative_to(directory).with_suffix('.lean').as_posix()
                    if (self.root / candidate).exists():
                        raise ValueError(f'ambiguous local/external module: {candidate}')
                    break
            else:
                raise ValueError(f'unexpected dependency location: {dependency}')
        return result


def import_closure(root, roots, tracked, deps):
    """All project source paths reachable from signed roots, including roots."""
    seen, pending = set(), set(roots)
    with ThreadPoolExecutor(max_workers=8) as pool:
        while pending:
            batch = sorted(pending)
            paths = [source_file(root, relative, tracked) for relative in batch]
            seen.update(batch)
            children = pool.map(deps, paths)
            pending = {child for group in children for child in group} - seen
    return seen


def head_files(root, head):
    """Modes and blob ids, rather than trusting index stat/assume-unchanged flags."""
    files = {}
    for entry in git(root, 'ls-tree', '-r', '-z', head).split('\0'):
        if not entry:
            continue
        metadata, path = entry.split('\t', 1)
        mode, kind, oid = metadata.split()
        if kind == 'blob' and mode in ('100644', '100755'):
            files[path] = oid
    return files


def exact_head_sources(root, head, paths):
    objects = head_files(root, head)
    algorithm = git(root, 'rev-parse', '--show-object-format')
    for relative in sorted(paths):
        path = source_file(root, relative, objects)
        content = path.read_bytes()
        digest = hashlib.new(algorithm, b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        if digest != objects[relative]:
            raise ValueError(f'working source differs from HEAD: {relative}')


def changed_paths(root, base, head):
    fields = git(root, 'diff', '--name-status', '--no-renames', '-z', base, head, '--').split('\0')
    if fields[-1:] == ['']:
        fields.pop()
    if len(fields) % 2:
        raise ValueError('unexpected git diff output')
    return list(zip(fields[::2], fields[1::2]))


def eligible_file(status, path):
    """Only ordinary project Lean sources and Markdown may be skipped.

    Unknown inputs, config, all check scripts, tables, removals and type changes
    are conservative full-check triggers. A changed Markdown under scripts
    or check/workflow configuration also forces the check.
    """
    parts = PurePosixPath(path).parts
    if status not in ('M', 'A') or not parts or parts[0] in ('scripts', '.github'):
        return False
    if path.endswith('.lean'):
        return parts[0] in PROJECT_ROOTS
    return path.endswith('.md')


def decide(root, base, deps_factory=LeanDeps):
    """Return (may_skip, explanation). Any failed prerequisite returns False."""
    root = root.resolve()
    try:
        head = git(root, 'rev-parse', 'HEAD')
        base = git(root, 'rev-parse', '--verify', base + '^{commit}')
        main = None
        for ref in ('fork/main', 'origin/main'):
            try:
                main = git(root, 'rev-parse', '--verify', ref + '^{commit}')
                break
            except subprocess.CalledProcessError:
                pass
        if base != main or base == head:
            return False, 'base is not the pinned main ancestor of a distinct lane head'
        if subprocess.run(['git', 'merge-base', '--is-ancestor', base, head], cwd=root,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            return False, 'lane does not contain the pinned main base'
        if git(root, 'status', '--porcelain', '-z', '--untracked-files=all'):
            return False, 'working tree is not clean'
        changes = changed_paths(root, base, head)
        if not changes:
            return False, 'no distinct tree change'
        indexed = [entry for entry in git(root, 'ls-files', '-v', '-z').split('\0') if entry]
        if any(not entry.startswith('H ') for entry in indexed):
            return False, 'index has non-ordinary entries (assume-unchanged, sparse or unresolved)'
        tracked = {entry[2:] for entry in indexed}
        for status, path in changes:
            if not eligible_file(status, path):
                return False, f'protected or unknown change: {path}'
            source_file(root, path, tracked)
        table = source_file(root, TABLE, tracked)
        roots = {module_source(row[1]) for row in read(table, STATEMENT_HEADER)[1].values()}
        if not roots:
            return False, 'no signed roots'
        closure = import_closure(root, roots, tracked, deps_factory(root))
        affected = sorted({path for _, path in changes} & closure)
        if affected:
            return False, 'signed import closure touched: ' + ', '.join(affected)
        # Git status can hide an assume-unchanged file. Verify the actual
        # checked-out source bytes (and the root table) against the pinned tree.
        exact_head_sources(root, head, closure | {TABLE, DEFINITIONS} | {path for _, path in changes})
        # Do not approve a checkout altered during the header walk.
        if git(root, 'rev-parse', 'HEAD') != head or git(root, 'status', '--porcelain', '-z', '--untracked-files=all'):
            return False, 'checkout changed during impact check'
        return True, f'{len(changes)} changed file(s) outside {len(closure)} signed import-closure source files'
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return False, f'cannot establish unaffected closure: {error}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, help='exact main commit used to create this merge lane')
    parser.add_argument('--repo', type=Path, default=ROOT)
    args = parser.parse_args()
    skip, reason = decide(args.repo, args.base)
    print(('[SKIP] ' if skip else '[RUN] ') + reason)
    return 0 if skip else 1


if __name__ == '__main__':
    raise SystemExit(main())
