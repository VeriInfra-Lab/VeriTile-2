"""Exercise the public check on the actual table and on one controlled row."""
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import check_frontend_coverage as coverage


class CoverageTests(unittest.TestCase):
    def test_repository(self):
        document = (coverage.ROOT / coverage.TABLE).read_text()
        counts = coverage.check(coverage.ROOT, document)
        size = len(coverage.roster(coverage.ROOT))
        self.assertEqual(size, 67)
        # Owner list 79 item 3c: project-written cells turn the 7 + 7 no-counterpart exclusions into gaps.
        self.assertEqual([size - c['out'] for c in counts], [30, 33, 37, 34])
        projects = [sum(coverage.PROJECT_WRITTEN in line.split('|')[col] for line in document.splitlines()
                        if line.startswith('| K')) for col in (4, 5)]
        self.assertEqual([30 + projects[0], 27 + projects[1]], [37, 34])  # cross-check against the cells
        for col in counts:
            self.assertEqual(col['complete'] + col['gap'] + col['out'], size)
            self.assertLessEqual(col['complete'], col['files'])
            self.assertLessEqual(col['signed'], size - col['out'])

    def test_deepep_exclusions_and_k20_suffix(self):
        document = (coverage.ROOT / coverage.TABLE).read_text()
        rows = {line.split('|')[1].strip(): line for line in document.splitlines()
                if line.startswith('| K')}
        marker = 'out — no counterpart at 7908e4e'
        project = {n for n, row in rows.items() if coverage.PROJECT_WRITTEN in row.split('|')[4]}
        self.assertEqual({n for n, row in rows.items() if marker in row}, set())
        self.assertEqual(project, {f'K{i}' for i in range(22, 29)})
        k22 = rows['K22'].split('|')[4]
        # A project-written cell needs the project label and the phrase; otherwise the row expects the marker.
        for old, new in [(k22, k22.replace('[project](', '[third-party](')),
                         (k22, k22.replace(coverage.PROJECT_WRITTEN, 'project-written'))]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                coverage.check(coverage.ROOT, document.replace(old, new, 1))
        k20 = rows['K20'].split('|')[4]
        for field in ('T08/K20.lean', 'Proofs/K20Suffix.lean', 'partial #1894', 'unsigned'):
            self.assertIn(field, k20)
        # Without a project-written source, K22 falls back to the exact exclusion marker.
        for old, new in [(k22, ' out '), (k22, ' ' + marker.replace('7908e4e', 'other') + ' '),
                         (k20, f' {marker} ')]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                coverage.check(coverage.ROOT, document.replace(old, new, 1))

    def test_tilescale_no_counterpart_exclusions(self):
        document = (coverage.ROOT / coverage.TABLE).read_text()
        rows = {line.split('|')[1].strip(): line for line in document.splitlines()
                if line.startswith('| K')}
        marker = 'out — no counterpart at 71e71457 / 9ba8a605'
        # Owner list 79 item 3c: all seven #2683 exclusions now hold project-written sources.
        self.assertEqual(coverage.TILESCALE_NO_COUNTERPART, set())
        self.assertEqual({n for n, row in rows.items() if marker in row}, set())
        for name in ('K12', 'K14', 'K15', 'K16', 'K18', 'K20', 'K21'):
            cell = rows[name].split('|')[5]
            self.assertTrue(cell.strip().startswith('[project]('), name)
            self.assertIn('project-written (项目自写)', cell)
        k12_tilescale = rows['K12'].split('|')[5]
        k13_tilescale = rows['K13'].split('|')[5]
        for old, new in [(k12_tilescale, f' {marker} '), (k12_tilescale, ' out '),
                         (k13_tilescale, f' {marker} ')]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                coverage.check(coverage.ROOT, document.replace(old, new, 1))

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

    def run_table(self, rows, names=('X',), extra=''):
        with patch.object(coverage, 'roster', return_value=dict.fromkeys(names, (0, 1))), \
             patch.object(coverage, 'supplementary', return_value={'Y': (0, 1)} if extra else {}):
            return coverage.check(self.root, self.head + rows + coverage.SUPPLEMENT + '\n' + self.head + extra)

    def test_pinned_tilelang_absence(self):
        doc = (coverage.ROOT / coverage.TABLE).read_text()
        for name, replacement in [('adam_update_triton', 'out'),
                                  ('add_example', 'out — missing'),
                                  ('fp4_to_bf16', 'out — missing'),
                                  ('chunk_retention', 'out — missing'),
                                  ('relu_triton_kernel', 'out — missing'),
                                  ('relu_strided_buffer', 'out — missing'),
                                  ('triton_mul2', 'out — missing'),
                                  ('add_value', 'out — missing'),
                                  ('logsumexp_fwd', 'out — missing')]:
            with self.subTest(name=name):
                row = next(r for r in doc.splitlines() if r.startswith(f'| {name} |'))
                cells = row.split('|')
                cells[3] = f' {replacement} '
                with self.assertRaisesRegex(ValueError, name + ' / TileLang'):
                    coverage.check(coverage.ROOT, doc.replace(row, '|'.join(cells)))

    def test_recorded_tilelang_gaps(self):
        doc = (coverage.ROOT / coverage.TABLE).read_text()
        self.assertEqual(len(coverage.TILELANG_GAPS), 8)
        self.assertLessEqual(coverage.TILELANG_GAPS, coverage.NO_TILELANG)
        for name in sorted(coverage.TILELANG_GAPS):
            with self.subTest(name=name):
                row = next(r for r in doc.splitlines() if r.startswith(f'| {name} |'))
                cells = row.split('|')
                self.assertRegex(cells[3], r'^ out — \S')
                # out needs a reason, and the partial cell it replaced is no longer accepted.
                for replacement in ('out', 'no-source no-ref no-check no-proof no-run unsigned — partial'):
                    cells[3] = f' {replacement} '
                    with self.assertRaisesRegex(ValueError, name + ' / TileLang'):
                        coverage.check(coverage.ROOT, doc.replace(row, '|'.join(cells)))

    def test_counts_are_independent(self):
        gap = self.row.replace(' signed |', ' signed — proof on hand model |')
        self.assertEqual(self.run_table(gap)[0]['signed'], 1)
        self.assertEqual(self.run_table(gap)[0]['complete'], 0)
        (self.root / 'documents/dist/FrozenStatements.tsv').write_text('')
        counts = self.run_table(self.row.replace(' signed |', ' unsigned |'))
        self.assertEqual(counts[0]['complete'], 1)
        self.assertEqual(counts[0]['signed'], 0)

    def test_signed_abstract_models_remain_gaps(self):
        document = (coverage.ROOT / coverage.TABLE).read_text()
        marker = 'abstract model (signed), '
        counts = coverage.check(coverage.ROOT, document)
        for name in ('K10', 'K19', 'D1', 'D2', 'D4', 'D6'):
            with self.subTest(name=name):
                row = next(line for line in document.splitlines() if line.startswith(f'| {name} |'))
                self.assertIn(' signed — ' + marker, row.split('|')[4])
                changed = document.replace(row, row.replace(marker, '', 1))
                other = coverage.check(coverage.ROOT, changed)
                self.assertEqual(other[2]['complete'], counts[2]['complete'] + 1)
                self.assertEqual(other[2]['signed'], counts[2]['signed'])
                self.assertEqual(other[3], counts[3])

    def test_supplement_checked_but_excluded(self):
        extra = self.row.replace('| X |', '| Y |')
        self.assertEqual(self.run_table(self.row, extra=extra), self.run_table(self.row))
        with self.assertRaisesRegex(ValueError, 'invalid proof path'):
            self.run_table(self.row, extra=extra.replace('Proof.lean', 'Gone.lean'))

    def test_both_directions_required(self):
        name = 'nanoGPT linear'
        fields = self.row.replace('| X |', f'| {name} |').split('|')
        with self.assertRaisesRegex(ValueError, 'directions'):
            self.run_table('|'.join(fields), (name,))
        for i in (2, 3):
            fields[i] = fields[i] + '<br>' + fields[i]
        row = '|'.join(fields)
        self.assertEqual(self.run_table(row, (name,))[0]['complete'], 1)
        with self.assertRaisesRegex(ValueError, 'invalid proof path'):
            self.run_table(row.replace('Proof.lean', 'Gone.lean', 1), (name,))

    def test_complete_gap_and_out(self):
        counts = self.run_table(self.row)
        self.assertEqual([c['complete'] for c in counts], [1, 0, 0, 0])
        self.assertEqual([c['gap'] for c in counts], [0, 1, 0, 0])
        self.assertEqual([c['out'] for c in counts], [0, 0, 1, 1])
        partial = self.row.replace('pass #12', 'partial #12').replace(' signed |', ' signed — control |')
        self.assertEqual(self.run_table(partial)[0]['gap'], 1)

    def test_refused_reference_with_gpu_pass_is_a_gap(self):
        refused = self.row.replace(' signed |', ' signed — head store only, refused (#2580) |')
        col = self.run_table(refused)[0]
        self.assertEqual((col['files'], col['signed']), (1, 1))
        self.assertEqual((col['complete'], col['gap']), (0, 1))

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

    def test_gpu_pass_tag(self):
        # Owner list 81 item 15 (a): the 11 judged GPU PASS cells of #2897 carry gpu-pass; K14 failed and stays no-run.
        document = (coverage.ROOT / coverage.TABLE).read_text()
        self.assertEqual(len(re.findall(r'\[gpu-pass #', document)), 11)
        k14 = next(line for line in document.splitlines() if line.startswith('| K14 |')).split('|')[5]
        self.assertIn(' no-run unsigned — ', k14)
        project = self.row.replace('pass #12', 'gpu-pass #2889').replace('issues/12', 'issues/2889').replace(
            ' signed |', ' unsigned — ' + coverage.PROJECT_WRITTEN + ' |')
        (self.root / 'documents/dist/FrozenStatements.tsv').write_text('')
        self.assertEqual(self.run_table(project)[0]['complete'], 1)
        for old, new in [(coverage.PROJECT_WRITTEN, 'project-written'), ('[project](', '[third-party](')]:
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, 'gpu-pass needs'):
                self.run_table(project.replace(old, new, 1))
        with self.subTest('non-PASS ticket'), self.assertRaisesRegex(ValueError, 'no judged GPU PASS'):
            self.run_table(project.replace('2889', '2865'))
        with self.subTest('malformed'), self.assertRaisesRegex(ValueError, 'invalid GPU conclusion'):
            self.run_table(project.replace('issues/2889', 'issues/2888'))

    def test_shared_evidence_is_a_gap(self):
        rows = self.row.replace(' signed |', ' signed — shared |')
        counts = self.run_table(rows + rows.replace('| X |', '| Y |'), ('X', 'Y'))
        self.assertEqual(counts[0]['gap'], 2)
        self.assertEqual(counts[0]['complete'], 0)
