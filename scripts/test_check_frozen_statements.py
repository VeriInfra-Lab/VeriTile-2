"""The frozen check against a concurrent `lake build` that deletes .olean files (#1003).

Lake and Lean are replaced by canned output, so the test exercises the
snapshot taken before the fingerprint program reads the .olean files.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from unittest import mock

import check_frozen_statements as frozen

STATEMENT = 'VeriTile.Probe.signed'
DEFINITION = 'VeriTile.Probe.helper'
CLOSURE = 'VeriTile.Probe'  # the statement module: hashed by the fingerprint program
OUTSIDE = 'tests.lean.Other'  # built in the same tree, but not imported by any statement module


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class ConcurrentDeletion(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lib = self.root / '.lake/build/lib/lean'
        for module, digest in ((CLOSURE, 1), (OUTSIDE, 2)):
            olean = self.olean(module)
            olean.parent.mkdir(parents=True, exist_ok=True)
            olean.write_bytes(module.encode())
            olean.with_suffix('.trace').write_text(json.dumps({'outputs': {'o': [f'{digest:016x}.olean']}}))
        self.tsv = self.root / 'FrozenStatements.tsv'
        self.tsv.write_text('statement\tmodule\tsha256\tsigned\n'
                            f'{STATEMENT}\t{CLOSURE}\t{sha("type")}\ttest\n')
        self.definitions = self.root / 'FrozenDefinitions.tsv'
        self.definitions.write_text(f'definition\tsha256\n{DEFINITION}\t{sha("def : body")}\n')

    def olean(self, module):
        return self.lib.joinpath(*module.split('.')).with_suffix('.olean')

    def lake(self, command, **kwargs):
        if command[:2] == ['lake', 'env']:
            # The fingerprint program hashes only the modules the statement modules import.
            out = (f'S\t{STATEMENT}\t{CLOSURE}\ttype\n'
                   f'M\t{STATEMENT}\t{DEFINITION}\n'
                   f'D\t{DEFINITION}\tdef : body\n'
                   f'H\t{CLOSURE}\t{self.olean(CLOSURE)}\t1\n')
            return subprocess.CompletedProcess(command, 0, out, '')
        return subprocess.CompletedProcess(command, 0, '', '')

    def check(self, vanishing):
        """Run the check; `vanishing` is deleted after the listing, before its metadata is read."""
        real = frozen.identity

        def identity(olean):
            if olean == self.olean(vanishing) and olean.exists():
                olean.unlink()
            return real(olean)

        out = io.StringIO()
        argv = ['check_frozen_statements.py', '--tsv', str(self.tsv), '--definitions', str(self.definitions)]
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.object(frozen.subprocess, 'run', side_effect=self.lake), \
                mock.patch.object(frozen, 'identity', side_effect=identity), \
                mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(out):
            frozen.main()
        return out.getvalue()

    def test_vanished_file_outside_the_closure_passes(self):
        self.assertEqual(self.check(OUTSIDE),
                         '[ok] 1 frozen statement(s) and 1 definition(s) under them match their recorded fingerprints\n')
        self.assertFalse(self.olean(OUTSIDE).exists())

    def test_vanished_closure_file_fails(self):
        # The command line turns OSError, like ValueError, into [FAIL] and exit code 1.
        with self.assertRaises(OSError):
            self.check(CLOSURE)


if __name__ == '__main__':
    unittest.main()
