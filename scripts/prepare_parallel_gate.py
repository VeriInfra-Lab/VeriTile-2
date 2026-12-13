#!/usr/bin/env python3
"""Prepare signed-root/runner builds and the independent comparator snapshot.

This is the serial boundary before the overlapping fingerprint/replay/
interpreter/Python phase. No source-mutating negative test enters that phase.
"""
import os
from pathlib import Path
import subprocess
import sys

from check_comparator import prepare
from check_frozen_statements import ROOT, STATEMENTS, STATEMENT_HEADER, read, skipped_on_hosted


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
    prepare(Path(os.environ['VERITILE_REPLAY_WORKSPACE']).resolve())
    print(f'[ok] signed roots and interpreter runners built; independent replay snapshot prepared ({len(modules)} root modules)')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        raise SystemExit(1)
