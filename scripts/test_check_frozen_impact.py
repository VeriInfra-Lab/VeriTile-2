"""The lane optimization is always conservative; fixtures never edit real tables."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripts import check_frozen_impact as impact
# The gate imports scripts by its own directory when run as a script.


class FrozenImpactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.git('init', '-q')
        self.git('config', 'user.email', 'fixture@example.invalid')
        self.git('config', 'user.name', 'Fixture')
        files = {
            impact.TABLE: 'statement\tmodule\tsha256\tsigned\nSigned\tVeriTile.Signed\tdeadbeef\tfixture\n',
            'documents/dist/FrozenDefinitions.tsv': 'definition\tsha256\n',
            'VeriTile/Signed.lean': 'import VeriTile.Core\n',
            'VeriTile/Core.lean': 'import VeriTile.Deep\n',
            'VeriTile/Deep.lean': 'def x := 1\n',
            'VeriTile/Unrelated.lean': 'def y := 2\n',
            'documents/Notes.md': 'notes\n',
            'scripts/check_frozen_statements.py': '# check\n',
            'scripts/helper.py': '# helper\n',
            'lean-toolchain': 'leanprover/lean4:fixture\n',
            'lakefile.toml': 'name = "Fixture"\n',
            'lake-manifest.json': '{}\n',
            'library/lakefile.toml': 'name = "Library"\n',
            '.github/workflows/staging.yml': 'name: fixture\n',
        }
        for name, content in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        self.git('add', '.')
        self.git('commit', '-qm', 'base')
        self.base = self.git('rev-parse', 'HEAD')
        self.git('update-ref', 'refs/remotes/origin/main', self.base)
        self.graph = {'VeriTile/Signed.lean': ['VeriTile/Core.lean'],
                      'VeriTile/Core.lean': ['VeriTile/Deep.lean']}

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.root, text=True).strip()

    def change(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.read_text() + '\nchanged\n' if path.exists() else 'def new := 1\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'lane')

    def decide(self, base=None, factory=None):
        return impact.decide(self.root, self.base if base is None else base,
                             deps_factory=factory or (lambda root: lambda path:
                                 self.graph.get(path.relative_to(root).as_posix(), [])))

    def test_transitive_import_forces_full_check(self):
        self.change('VeriTile/Deep.lean')
        self.assertEqual(self.decide(), (False, 'signed import closure touched: VeriTile/Deep.lean'))

    def test_unchanged_closure_allows_skip(self):
        self.change('VeriTile/Unrelated.lean')
        self.assertEqual(self.decide(), (True, '1 changed file(s) outside 3 signed import-closure source files'))

    def test_new_unrelated_module_and_markdown(self):
        self.change('VeriTile/New.lean')
        self.change('documents/Notes.md')
        self.assertTrue(self.decide()[0])

    def test_protected_inputs_always_run_even_with_no_imports(self):
        for path in ('scripts/check_frozen_statements.py', 'scripts/helper.py',
                     'lean-toolchain', 'lakefile.toml', 'lake-manifest.json', 'library/lakefile.toml',
                     '.github/workflows/staging.yml', impact.TABLE,
                     'documents/dist/FrozenDefinitions.tsv'):
            with self.subTest(path=path):
                self.git('reset', '--hard', self.base)
                self.change(path)
                self.assertEqual(self.decide(), (False, f'protected or unknown change: {path}'))

    def test_main_dirty_wrong_base_and_missing_module_are_not_skipped(self):
        self.assertFalse(self.decide()[0])  # main itself always runs
        self.change('VeriTile/Unrelated.lean')
        self.assertFalse(self.decide(base='HEAD')[0])
        (self.root / 'VeriTile/Unrelated.lean').write_text('dirty\n')
        self.assertFalse(self.decide()[0])
        self.git('restore', 'VeriTile/Unrelated.lean')
        self.graph['VeriTile/Core.lean'] = ['VeriTile/Missing.lean']
        self.assertIn('missing, untracked or aliased import', self.decide()[1])

    def test_assume_unchanged_cannot_hide_signed_source_change(self):
        self.change('VeriTile/Unrelated.lean')
        self.git('update-index', '--assume-unchanged', 'VeriTile/Deep.lean')
        (self.root / 'VeriTile/Deep.lean').write_text('def x := 99\n')
        self.assertEqual(self.git('status', '--porcelain'), '')
        self.assertIn('index has non-ordinary entries', self.decide()[1])

    def test_dependency_parser_failure_is_full(self):
        self.change('VeriTile/Unrelated.lean')
        def failure(_):
            raise ValueError('failed to resolve Lean import')
        self.assertFalse(self.decide(factory=lambda _: failure)[0])

    def test_deletions_and_symlink_changes_are_full(self):
        self.git('rm', 'VeriTile/Unrelated.lean')
        self.git('commit', '-qm', 'delete')
        self.assertFalse(self.decide()[0])
        self.git('reset', '--hard', self.base)
        path = self.root / 'VeriTile/Unrelated.lean'
        path.unlink()
        path.symlink_to('Deep.lean')
        self.git('add', '.')
        self.git('commit', '-qm', 'aliased')
        self.assertFalse(self.decide()[0])


if __name__ == '__main__':
    unittest.main()
