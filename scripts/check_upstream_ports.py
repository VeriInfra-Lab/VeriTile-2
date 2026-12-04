#!/usr/bin/env python3
"""Check that every change to upstream's Triton code is a byte-identical upstream port.

VeriTile/Triton/ and its root module VeriTile/Triton.lean were imported from
upstream VeriInfra-Lab/VeriTile at the import pin PIN, a commit of this
repository. A file there may differ from the pin only in one of two ways:

- It is listed in documents/dist/UpstreamTritonPorts.tsv (columns `path`,
  `upstream_commit`, `upstream_blob`), and its git blob hash in the working
  tree equals `upstream_blob`, the file's blob at that upstream commit.
- It is one of HEADER_FILES, which fork commit e4deb736d gave a provenance
  header. Such a file must start with exactly the three comment lines
  `-- Source: `, `-- Licence: ` and `-- Changes: `, and the rest of it must be
  byte-identical to the file at the pin.

The check fails on any other changed, added or deleted file under
VeriTile/Triton/ or at VeriTile/Triton.lean, on a listed file whose blob
differs, and on a table that is missing, empty or malformed. It does not fetch
upstream: when `upstream_commit` is in the local object store, the check also
requires `upstream_blob` to be the file at that commit; otherwise review checks it.
"""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
TABLE = 'documents/dist/UpstreamTritonPorts.tsv'
COLUMNS = ['path', 'upstream_commit', 'upstream_blob']
PREFIX = 'VeriTile/Triton/'
ROOT_MODULE = 'VeriTile/Triton.lean'
PIN = '3a0d07615a31b28e46ceff9660ce44351c425a73'
HEADER_FILES = ('VeriTile/Triton/DSL/UniformJitFunctions.lean', 'VeriTile/Triton/Random/Philox.lean')
PROVENANCE = ('-- Source: ', '-- Licence: ', '-- Changes: ')
SHA = re.compile(r'[0-9a-f]{40}')


def run(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True)


def git(repo, *args):
    result = run(repo, *args)
    if result.returncode:
        raise ValueError(f'git {" ".join(args)}: {result.stderr.decode(errors="replace").strip()}')
    return result.stdout


def blob(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def read_table(repo):
    """Rows of the table as {path: (commit, blob)}, or a list of errors."""
    path = repo / TABLE
    if not path.is_file():
        return None, [f'{TABLE}: missing']
    lines = path.read_text(encoding='utf-8').splitlines()
    if not lines or lines[0].split('\t') != COLUMNS:
        return None, [f'{TABLE}: the header must be {chr(9).join(COLUMNS)!r}']
    rows, errors = {}, []
    for number, line in enumerate(lines[1:], 2):
        fields = line.split('\t')
        if len(fields) != 3:
            errors.append(f'{TABLE}:{number}: expected 3 columns, found {len(fields)}')
            continue
        name, commit, sha = fields
        if not (name.startswith(PREFIX) or name == ROOT_MODULE) or '..' in name.split('/'):
            errors.append(f'{TABLE}:{number}: {name!r} is neither a path under {PREFIX} nor {ROOT_MODULE}')
        elif not (SHA.fullmatch(commit) and SHA.fullmatch(sha)):
            errors.append(f'{TABLE}:{number}: upstream_commit and upstream_blob must be 40 lowercase hex digits')
        elif name in rows:
            errors.append(f'{TABLE}:{number}: {name} is listed twice')
        else:
            rows[name] = commit, sha
    if not rows and not errors:
        errors.append(f'{TABLE}: no rows')
    return rows, errors


def check(repo, pin=PIN, header_files=HEADER_FILES):
    """Return (errors, summary lines)."""
    rows, errors = read_table(repo)
    if rows is None:
        return errors, []
    changed = git(repo, 'diff', '--name-only', '--no-renames', '-z', pin, '--', PREFIX, ROOT_MODULE).split(b'\0')
    changed += git(repo, 'ls-files', '-z', '--others', '--exclude-standard', '--', PREFIX, ROOT_MODULE).split(b'\0')
    changed = sorted({name.decode() for name in changed if name})
    for name, (commit, sha) in sorted(rows.items()):
        file = repo / name
        if run(repo, 'cat-file', '-e', f'{commit}^{{commit}}').returncode == 0:
            upstream = run(repo, 'rev-parse', '-q', '--verify', f'{commit}:{name}').stdout.decode().strip()
            if upstream != sha:
                errors.append(f'{name}: upstream_blob {sha} in {TABLE} is not the file at {commit[:9]} '
                              f'({upstream or "absent there"})')
        if not file.is_file():
            errors.append(f'{name}: listed in {TABLE} but missing from the tree')
        elif blob(file.read_bytes()) != sha:
            errors.append(f'{name}: blob {blob(file.read_bytes())} differs from upstream_blob {sha} in {TABLE}')
    headers = 0
    for name in changed:
        if name in rows:
            continue
        if name not in header_files:
            errors.append(f'{name}: differs from the import pin {pin[:9]} and has no row in {TABLE}')
            continue
        file = repo / name
        lines = file.read_bytes().split(b'\n') if file.is_file() else []
        head, rest = lines[:3], b'\n'.join(lines[3:])
        if len(head) < 3 or not all(line.startswith(p.encode()) for line, p in zip(head, PROVENANCE)):
            errors.append(f'{name}: does not start with the three provenance comment lines')
        elif blob(rest) != git(repo, 'rev-parse', f'{pin}:{name}').decode().strip():
            errors.append(f'{name}: differs from the import pin {pin[:9]} beyond its provenance header')
        else:
            headers += 1
    return errors, [f'{len(rows)} listed port(s) match their upstream blobs; '
                    f'{headers} provenance-header file(s) match the import pin; '
                    f'nothing else under {PREFIX} or at {ROOT_MODULE} differs from it']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', type=Path, default=ROOT, help='repository to check (default: this one)')
    errors, summary = check(parser.parse_args().repo)
    for line in errors:
        print(line, file=sys.stderr)
    if errors:
        print(f'{len(errors)} error(s)', file=sys.stderr)
        return 1
    print('\n'.join(summary))
    return 0


if __name__ == '__main__':
    sys.exit(main())
