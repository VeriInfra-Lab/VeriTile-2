"""Unit tests for scripts/check_bench_dist_stmt_surface_subset.py."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from check_bench_dist_stmt_surface_subset import check, main


def _tsv(rows):
    header = 'statement\tmodule\tsha256\tsigned\n'
    body = ''.join(f'{stmt}\t{mod}\tdeadbeef\tsigned\n' for stmt, mod in rows)
    return header + body


class BenchDistStmtSurfaceSubsetTests(unittest.TestCase):
    def _tree(self, rows, files):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        tsv = root / 'documents/dist/FrozenStatements.tsv'
        tsv.parent.mkdir(parents=True, exist_ok=True)
        tsv.write_text(_tsv(rows), encoding='utf-8')
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')
        return root

    def test_top_level_fqn_and_multiline_allowlist_pass(self):
        root = self._tree(
            [
                ('VeriTile.Dist.non_bench', 'VeriTile.Dist.Access'),
                ('VeriTile.Bench.Demo.thm_a', 'bench.dist.demo.Correct'),
                ('VeriTile.Bench.Demo.thm_b', 'bench.dist.demo.Correct'),
            ],
            {
                'bench/dist/demo/Correct.lean': (
                    'namespace VeriTile.Bench.Demo\n'
                    'theorem thm_a : True := trivial\n'
                    'theorem thm_b : True := trivial\n'
                    'end VeriTile.Bench.Demo\n\n'
                    '#stmtSurfaceSubset VeriTile.Bench.Demo.thm_a ⊆ []\n'
                    '#stmtSurfaceSubset VeriTile.Bench.Demo.thm_b ⊆\n'
                    '  [VeriTile.Dist.Config,\n'
                    '   VeriTile.Dist.Run]\n'
                )
            },
        )
        self.assertEqual(check(root), (2, 1, []))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(root), 0)
        self.assertIn('2 bench/dist/ signed statement(s)', out.getvalue())

    def test_in_namespace_short_name_and_nested_section_pass(self):
        root = self._tree(
            [
                ('VeriTile.Bench.T07.AllSchedules.GlobalShape.t07_completes', 'bench.dist.t07.AllSchedules'),
            ],
            {
                'bench/dist/t07/AllSchedules.lean': (
                    'namespace VeriTile.Bench.T07.AllSchedules\n'
                    'noncomputable section\n'
                    'namespace GlobalShape\n'
                    'theorem t07_completes : True := trivial\n'
                    '#stmtSurfaceSubset t07_completes ⊆ [VeriTile.Dist.Completes]\n'
                    'end GlobalShape\n'
                    'end\n'
                    'end VeriTile.Bench.T07.AllSchedules\n'
                )
            },
        )
        self.assertEqual(check(root), (1, 1, []))

    def test_missing_stmt_surface_subset_fails_and_names_statement(self):
        root = self._tree(
            [
                ('VeriTile.Bench.Demo.present', 'bench.dist.demo.Correct'),
                ('VeriTile.Bench.Demo.missing', 'bench.dist.demo.Correct'),
            ],
            {
                'bench/dist/demo/Correct.lean': (
                    'namespace VeriTile.Bench.Demo\n'
                    'theorem present : True := trivial\n'
                    'theorem missing : True := trivial\n'
                    'end VeriTile.Bench.Demo\n'
                    '#stmtSurfaceSubset VeriTile.Bench.Demo.present ⊆ []\n'
                )
            },
        )
        checked, modules, errors = check(root)
        self.assertEqual((checked, modules), (2, 1))
        self.assertEqual(len(errors), 1)
        self.assertIn('VeriTile.Bench.Demo.missing', errors[0])
        self.assertIn('missing #stmtSurfaceSubset', errors[0])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(root), 1)
        self.assertIn('VeriTile.Bench.Demo.missing', err.getvalue())

    def test_duplicate_stmt_surface_subset_fails(self):
        root = self._tree(
            [('VeriTile.Bench.Demo.dup', 'bench.dist.demo.Correct')],
            {
                'bench/dist/demo/Correct.lean': (
                    'namespace VeriTile.Bench.Demo\n'
                    'theorem dup : True := trivial\n'
                    '#stmtSurfaceSubset dup ⊆ []\n'
                    'end VeriTile.Bench.Demo\n'
                    '#stmtSurfaceSubset VeriTile.Bench.Demo.dup ⊆ []\n'
                )
            },
        )
        checked, modules, errors = check(root)
        self.assertEqual((checked, modules), (1, 1))
        self.assertEqual(len(errors), 1)
        self.assertIn('VeriTile.Bench.Demo.dup', errors[0])
        self.assertIn('found 2', errors[0])

    def test_comments_strings_and_guard_msgs_do_not_count(self):
        root = self._tree(
            [
                ('VeriTile.Bench.Demo.line_comment', 'bench.dist.demo.Correct'),
                ('VeriTile.Bench.Demo.block_comment', 'bench.dist.demo.Correct'),
                ('VeriTile.Bench.Demo.string_lit', 'bench.dist.demo.Correct'),
                ('VeriTile.Bench.Demo.guarded', 'bench.dist.demo.Correct'),
                ('VeriTile.Bench.Demo.guarded_opts', 'bench.dist.demo.Correct'),
                ('VeriTile.Bench.Demo.after_unrelated_guard', 'bench.dist.demo.Correct'),
                ('VeriTile.Bench.Demo.wrong_scope', 'bench.dist.demo.Correct'),
            ],
            {
                'bench/dist/demo/Correct.lean': (
                    'namespace VeriTile.Bench.Demo\n'
                    '-- #stmtSurfaceSubset line_comment ⊆ []\n'
                    '/- nested /- #stmtSurfaceSubset block_comment ⊆ [] -/ -/\n'
                    'def s := "#stmtSurfaceSubset VeriTile.Bench.Demo.string_lit ⊆ []"\n'
                    '/-- error: ignored -/\n'
                    '#guard_msgs in\n'
                    '#stmtSurfaceSubset guarded ⊆ []\n'
                    '#guard_msgs (drop error) in\n'
                    'open VeriTile in\n'
                    '#stmtSurfaceSubset guarded_opts ⊆ []\n'
                    '#guard_msgs in\n'
                    '#print_trust_assumptions after_unrelated_guard\n'
                    'open VeriTile in\n'
                    '#stmtSurfaceSubset after_unrelated_guard ⊆ []\n'
                    'end VeriTile.Bench.Demo\n'
                    '#stmtSurfaceSubset wrong_scope ⊆ []\n'
                )
            },
        )
        checked, modules, errors = check(root)
        self.assertEqual((checked, modules), (7, 1))
        self.assertEqual(len(errors), 6)
        for name in ('line_comment', 'block_comment', 'string_lit', 'guarded', 'guarded_opts', 'wrong_scope'):
            self.assertTrue(any(f'VeriTile.Bench.Demo.{name}' in err for err in errors), name)
        self.assertFalse(any('after_unrelated_guard' in err for err in errors))

    def test_empty_bench_dist_set_fails(self):
        root = self._tree(
            [('VeriTile.Dist.only_core', 'VeriTile.Dist.Access')],
            {},
        )
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(root), 1)
        self.assertIn('No bench/dist/ signed statements found', err.getvalue())

    def test_missing_declaring_file_fails(self):
        root = self._tree(
            [('VeriTile.Bench.Demo.ghost', 'bench.dist.demo.Missing')],
            {},
        )
        checked, modules, errors = check(root)
        self.assertEqual((checked, modules), (1, 1))
        self.assertIn('does not exist', errors[0])


if __name__ == '__main__':
    unittest.main()
