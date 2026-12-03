"""The frozen check against a concurrent `lake build` that deletes .olean files (#1003),
and split across Lean processes (#969).

Lake and Lean are replaced by canned output, so the tests exercise the
snapshot taken before the fingerprint program reads the .olean files and the
merge of the programs' output.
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


class Tree(unittest.TestCase):
    """A build tree with one statement module and one module outside every closure."""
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


class ConcurrentDeletion(Tree):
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


class Shards(Tree):
    """Statement b's fingerprint and a definition under a, b and c differ from their records."""
    NAMES = ['VeriTile.Probe.a', 'VeriTile.Probe.b', 'VeriTile.Probe.c']

    def setUp(self):
        super().setUp()
        self.programs = []
        self.killed = None  # this statement's program prints its full output, then exits non-zero
        self.tsv.write_text('statement\tmodule\tsha256\tsigned\n' + ''.join(
            f'{name}\t{CLOSURE}\t{sha("old" if name.endswith("b") else name)}\ttest\n' for name in self.NAMES))
        self.definitions.write_text(f'definition\tsha256\n{DEFINITION}\t{sha("old")}\n'
                                    f'VeriTile.Probe.only_c\t{sha("def : c")}\n')

    def lake(self, command, **kwargs):
        if command[:2] != ['lake', 'env']:
            return subprocess.CompletedProcess(command, 0, '', '')
        program = Path(command[-1]).read_text()
        self.programs.append(program)
        signed = next(line for line in program.splitlines() if line.startswith('#frozenStatements ['))
        out = ''
        for name in self.NAMES:
            if f'"{name}"' in signed:
                out += f'S\t{name}\t{CLOSURE}\t{name}\nM\t{name}\t{DEFINITION}\nD\t{DEFINITION}\tdef : body\n'
                if name.endswith('c'):
                    out += f'M\t{name}\tVeriTile.Probe.only_c\nD\tVeriTile.Probe.only_c\tdef : c\n'
        if program.endswith('#frozenOutputHashes\n'):
            out += f'H\t{CLOSURE}\t{self.olean(CLOSURE)}\t1\n'
        return subprocess.CompletedProcess(command, -9 if f'"{self.killed}"' in signed else 0, out, '')

    def report(self, jobs):
        self.programs.clear()
        argv = ['x', '--tsv', str(self.tsv), '--definitions', str(self.definitions), '--jobs', str(jobs)]
        with mock.patch.object(frozen, 'ROOT', self.root), \
                mock.patch.object(frozen.subprocess, 'run', side_effect=self.lake), \
                mock.patch.object(sys, 'argv', argv), self.assertRaises(ValueError) as failure:
            frozen.main()
        return str(failure.exception)

    def test_report_does_not_depend_on_the_split(self):
        serial = self.report(1)
        self.assertEqual(len(self.programs), 1)
        self.assertIn(f'{DEFINITION}: definition changed since it was recorded; affects {", ".join(self.NAMES)}',
                      serial)
        self.assertIn('VeriTile.Probe.b: statement changed since sign-off', serial)
        for jobs in (2, 3, 8):
            with self.subTest(jobs=jobs):
                self.assertEqual(self.report(jobs), serial)
                self.assertEqual(len(self.programs), 3)
                self.assertEqual(sum(p.endswith('#frozenOutputHashes\n') for p in self.programs), 1)

    def test_a_failing_program_other_than_the_first_fails(self):
        self.killed = self.NAMES[-1]
        for jobs in (1, 3):
            with self.subTest(jobs=jobs):
                report = self.report(jobs)
                self.assertTrue(report.startswith('fingerprint program' +
                                                  ('' if jobs == 1 else f' for {self.killed} (return code -9)') +
                                                  ' did not elaborate:\n'), report)


if __name__ == '__main__':
    unittest.main()
