#!/usr/bin/env python3
"""Check that every change to upstream's Triton code is a byte-identical upstream port.

VeriTile/Triton/ and its root module VeriTile/Triton.lean follow upstream
VeriInfra-Lab/VeriTile at the import pin PIN, an upstream commit (PR #1752 moved
it from the fork commit 3a0d07615 to upstream a1fb905b3). The pin is not in this
repository's history, so the check needs it in the local object store and fails
until upstream is fetched. A file there may differ from the pin only in one of
three ways:

- It is listed in documents/dist/UpstreamTritonPorts.tsv (columns `path`,
  `upstream_commit`, `upstream_blob`), and its git blob hash in the working
  tree equals `upstream_blob`, the file's blob at that upstream commit.
- It is one of HEADER_FILES, which fork commit e4deb736d gave a provenance
  header. Such a file must start with exactly the three comment lines
  `-- Source: `, `-- Licence: ` and `-- Changes: `, and the rest of it must be
  byte-identical to the file at the pin.
- It is listed in documents/dist/UpstreamTritonDeviations.tsv (columns `path`,
  `upstream_blob`, `fork_blob`, `reason`): an owner-approved temporary
  deviation. `upstream_blob` must be the file at the pin, the working-tree file
  must hash to `fork_blob`, and `reason` must name the owner decision. So the
  check fails again when the file or its upstream changes. The table may have
  no rows; the check prints every row so a removal round can find them all.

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
DEVIATIONS = 'documents/dist/UpstreamTritonDeviations.tsv'
DEVIATION_COLUMNS = ['path', 'upstream_blob', 'fork_blob', 'reason']
PREFIX = 'VeriTile/Triton/'
ROOT_MODULE = 'VeriTile/Triton.lean'
PIN = 'a1fb905b38178542ba1682a2f2909ebecc7a01ab'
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


def read_table(repo, table=TABLE, columns=COLUMNS, required=True):
    """Rows of a table as {path: (fields after path)}, or a list of errors.

    The two fields after `path` are 40-digit hashes and the last field is nonempty. An
    optional table may be absent or have no rows."""
    path = repo / table
    if not path.is_file():
        return (None, [f'{table}: missing']) if required else ({}, [])
    lines = path.read_text(encoding='utf-8').splitlines()
    if not lines or lines[0].split('\t') != columns:
        return None, [f'{table}: the header must be {chr(9).join(columns)!r}']
    rows, errors = {}, []
    for number, line in enumerate(lines[1:], 2):
        fields = line.split('\t')
        if len(fields) != len(columns):
            errors.append(f'{table}:{number}: expected {len(columns)} columns, found {len(fields)}')
            continue
        name, *rest = fields
        if not (name.startswith(PREFIX) or name == ROOT_MODULE) or '..' in name.split('/'):
            errors.append(f'{table}:{number}: {name!r} is neither a path under {PREFIX} nor {ROOT_MODULE}')
        elif not (SHA.fullmatch(rest[0]) and SHA.fullmatch(rest[1])):
            errors.append(f'{table}:{number}: {columns[1]} and {columns[2]} must be 40 lowercase hex digits')
        elif not rest[-1].strip():
            errors.append(f'{table}:{number}: {name} has an empty {columns[-1]}')
        elif name in rows:
            errors.append(f'{table}:{number}: {name} is listed twice')
        else:
            rows[name] = tuple(rest)
    if not rows and not errors and required:
        errors.append(f'{table}: no rows')
    return rows, errors


def check(repo, pin=PIN, header_files=HEADER_FILES):
    """Return (errors, summary lines)."""
    rows, errors = read_table(repo)
    deviations, deviation_errors = read_table(repo, DEVIATIONS, DEVIATION_COLUMNS, required=False)
    errors += deviation_errors
    if rows is None or deviations is None:
        return errors, []
    if run(repo, 'cat-file', '-e', f'{pin}^{{tree}}').returncode:
        return errors + [f'import pin {pin[:9]} is not in the local object store; fetch it from upstream: '
                         f'git fetch https://github.com/VeriInfra-Lab/VeriTile {pin}'], []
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
    for name, (upstream_sha, fork_sha, reason) in sorted(deviations.items()):
        upstream = run(repo, 'rev-parse', '-q', '--verify', f'{pin}:{name}').stdout.decode().strip()
        file = repo / name
        if name in rows:
            errors.append(f'{name}: both a port row in {TABLE} and a deviation in {DEVIATIONS}')
        elif upstream != upstream_sha:
            errors.append(f'{name}: deviation upstream_blob {upstream_sha} in {DEVIATIONS} is not the file at the '
                          f'import pin {pin[:9]} ({upstream or "absent there"})')
        elif not file.is_file():
            errors.append(f'{name}: listed in {DEVIATIONS} but missing from the tree')
        elif blob(file.read_bytes()) != fork_sha:
            errors.append(f'{name}: blob {blob(file.read_bytes())} differs from the approved fork_blob {fork_sha} '
                          f'in {DEVIATIONS}')
    headers = 0
    for name in changed:
        if name in rows or name in deviations:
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
                    f'{headers} provenance-header file(s) match the import pin {pin[:9]}; '
                    f'{len(deviations)} approved deviation(s) match their fork blobs; '
                    f'nothing else under {PREFIX} or at {ROOT_MODULE} differs from it',
                    *(f'deviation: {name}\t{reason}' for name, (_, _, reason) in sorted(deviations.items()))]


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
