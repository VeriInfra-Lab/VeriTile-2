#!/usr/bin/env python3
"""The gate prints a failing step's distinct `error:` lines before its tail (#1299).

Runs scripts/local_gate.sh --no-lean with every python3 command stubbed: check_docs.py prints the
failing log and exits 1, check_ledger_summary.py prints the passing log and exits 0.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAILING = 'python3 scripts/check_docs.py'
PASSING = 'python3 scripts/check_ledger_summary.py'


class FailingStepReport(unittest.TestCase):
    def gate(self, failing, passing=()):
        """The gate's report lines under each of the two stubbed commands."""
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, 'failing').write_text(''.join(f'{line}\n' for line in failing))
            Path(temp, 'passing').write_text(''.join(f'{line}\n' for line in passing))
            stubs = Path(temp, 'bin')
            stubs.mkdir()
            (stubs / 'python3').write_text(f'#!/bin/sh\ncase "$*" in\n'
                                           f'  scripts/check_docs.py) cat "{temp}/failing"; exit 1 ;;\n'
                                           f'  scripts/check_ledger_summary.py) cat "{temp}/passing" ;;\nesac\n')
            (stubs / 'python3').chmod(0o755)
            env = dict(os.environ, PATH=f'{stubs}:{os.environ["PATH"]}', TMPDIR=temp, VERITILE_GATE_JOBS='1')
            result = subprocess.run([shutil.which('bash'), str(ROOT / 'scripts/local_gate.sh'), '--no-lean'],
                                    cwd=ROOT, env=env, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        blocks, current = {}, None
        for line in result.stdout.splitlines():
            if line.startswith('exit '):
                current = blocks.setdefault(line, [])
            elif current is not None and line.startswith('    '):
                current.append(line[4:])
        self.assertEqual(blocks[f'exit 0  {PASSING}'], [])
        return blocks[f'exit 1  {FAILING}']

    def test_an_early_error_appears_once_before_the_tail(self):
        log = ['a.lean:3:0: error: Unknown identifier hnbi', *(f'trace {i}' for i in range(25)),
               'a.lean:3:0: error: Unknown identifier hnbi', 'build failed: error: 1 job']
        self.assertEqual(self.gate(log, passing=['warning: not an error: here']),
                         ['a.lean:3:0: error: Unknown identifier hnbi', 'build failed: error: 1 job', *log[-20:]])

    def test_at_most_40_distinct_error_lines(self):
        errors = [f'm{i}.lean: error: e{i}' for i in range(45)]
        log = [*errors, *errors, 'done']
        self.assertEqual(self.gate(log), [*errors[:40], '… 5 more', *log[-20:]])

    def test_a_log_without_error_lines_prints_only_the_tail(self):
        log = [f'line {i}' for i in range(30)]
        self.assertEqual(self.gate(log), log[-20:])


if __name__ == '__main__':
    unittest.main()
