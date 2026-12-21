#!/usr/bin/env python3
"""Prepare signed-root/runner builds and the independent comparator snapshot.

This is the serial boundary before the overlapping fingerprint/replay/
interpreter/Python phase. Source-mutating probes require a private checkout.
"""
import os
from pathlib import Path
import subprocess
import sys

from check_comparator import prepare
from check_frozen_statements import ROOT, STATEMENTS, STATEMENT_HEADER, read, skipped_on_hosted


def prepare_check(root, destination):
    """Give a writer a private Git index, source tree and Lake output tree."""
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    subprocess.run(['git', 'clone', '-q', '--shared', '--no-checkout', str(root), str(destination)],
                   check=True)
    subprocess.run(['git', 'checkout', '-q', '--detach', head], cwd=destination, check=True)
    # Git checkout dates the sources at checkout time. Keep their actual freshness
    # relative to the copied build, including on filesystems without reflinks.
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).split(b'\0')
    for relative in filter(None, map(os.fsdecode, paths)):
        source = (root / relative).lstat()
        os.utime(destination / relative, ns=(source.st_atime_ns, source.st_mtime_ns),
                 follow_symlinks=False)
    # Retain the prepared package repositories, including their tracked symlinks.
    # The project build and its Lake trace files must be private to this writer.
    lake = destination / '.lake'
    lake.mkdir()
    for entry in (root / '.lake').iterdir():
        if entry.name == 'packages':
            (lake / 'packages').symlink_to(entry.resolve(strict=True), target_is_directory=True)
        else:
            # Follow a lane's top-level build link, preserving links inside it.
            subprocess.run(['cp', '-aH', '--reflink=auto', '--', entry, lake], check=True)


def main():
    modules = sorted({row[1] for row in read(STATEMENTS, STATEMENT_HEADER)[1].values()})
    if not modules:
        raise ValueError('no signed statement modules')
    # VERITILE_HOSTED_SKIP (hosted runners only): leave out the modules the runner cannot build
    skipped = skipped_on_hosted(modules)
    modules = [module for module in modules if module not in skipped]
    # The main targets were built before this step. The fingerprint checker
    # still performs its own build, trace/hash and freshness checks unchanged.
    subprocess.run(['lake', 'build', 'VeriTileStaging', 'veritile-run',
                    'InterpFamilyA1', *modules], cwd=ROOT, check=True)
    workspace = Path(os.environ['VERITILE_REPLAY_WORKSPACE']).resolve()
    prepare(workspace)
    if os.environ.get('VERITILE_PREPARE_FIXED') == '1':
        subprocess.run(['bash', 'scripts/check_tree_clean.sh'], cwd=ROOT, check=True)
        for name in ('witnesses', 'fork-tests'):
            prepare_check(ROOT, workspace / name)
    print(f'[ok] signed roots and interpreter runners built; independent replay snapshot prepared ({len(modules)} root modules)')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        raise SystemExit(1)
