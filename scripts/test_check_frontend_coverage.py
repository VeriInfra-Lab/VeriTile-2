"""Exercise the public check on the actual table and on one controlled row."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_frontend_coverage as coverage


class CoverageTests(unittest.TestCase):
    def test_repository(self):
        counts = coverage.check(coverage.ROOT, (coverage.ROOT / coverage.TABLE).read_text())
        size = len(coverage.roster(coverage.ROOT))
        for col in counts:
            self.assertEqual(col['complete'] + col['gap'] + col['out'], size)
            self.assertLessEqual(col['complete'], col['files'])
            self.assertLessEqual(col['complete'], col['signed'])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'bench').mkdir()
        for name in ('x.py', 'Kernels.lean', 'check.py', 'Proof.lean'):
            (self.root / 'bench' / name).touch()
        frozen = self.root / 'documents/dist/FrozenStatements.tsv'
        frozen.parent.mkdir(parents=True)
        frozen.write_text('result\tbench.Proof\tdigest\tdate\n')
        self.head = coverage.HEADER + '\n| --- | --- | --- | --- | --- |\n'
        self.row = ('| X | [project](../bench/x.py) [ref](../bench/Kernels.lean) '
                    '[check](../bench/check.py) [proof](../bench/Proof.lean) '
                    '[pass #12](https://github.com/VeriInfra-Lab/VeriTile-2/issues/12) signed | '
                    'no-source no-ref no-check no-proof no-run unsigned — pending | out | out |\n')

    def run_table(self, rows):
        with patch.object(coverage, 'roster', return_value={'X': (0, 1)}):
            return coverage.check(self.root, self.head + rows)

    def test_complete_gap_and_out(self):
        counts = self.run_table(self.row)
        self.assertEqual([c['complete'] for c in counts], [1, 0, 0, 0])
        self.assertEqual([c['gap'] for c in counts], [0, 1, 0, 0])
        self.assertEqual([c['out'] for c in counts], [0, 0, 1, 1])
        partial = self.row.replace('pass #12', 'partial #12').replace(' signed |', ' signed — control |')
        self.assertEqual(self.run_table(partial)[0]['gap'], 1)

    def test_missing_artifact(self):
        for name, role in [('x.py', 'source'), ('Kernels.lean', 'ref'),
                           ('check.py', 'check'), ('Proof.lean', 'proof')]:
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, f'invalid {role} path'):
                self.run_table(self.row.replace(name, 'absent-' + name))

    def test_bad_row(self):
        for old, new in [(' signed |', ' unsigned |'), ('issues/12', 'issues/13'),
                         (' — pending', ''), ('no-source', 'out'), ('| out |', '| |'),
                         ('bench/x.py', 'bench/../bench/x.py'), ('Proof.lean', 'x.py')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.run_table(self.row.replace(old, new))
        for rows in ('', self.row * 2):
            with self.assertRaises(ValueError):
                self.run_table(rows)

    def test_shared_evidence_is_a_gap(self):
        rows = self.row.replace(' signed |', ' signed — shared |')
        with patch.object(coverage, 'roster', return_value={'X': (0, 1), 'Y': (0, 1)}):
            counts = coverage.check(self.root, self.head + rows + rows.replace('| X |', '| Y |'))
        self.assertEqual(counts[0]['gap'], 2)
        self.assertEqual(counts[0]['complete'], 0)
