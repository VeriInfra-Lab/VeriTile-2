"""The lane optimization is always conservative; fixtures never edit real tables."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts import check_frozen_impact as impact
from scripts import check_frozen_statements as frozen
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


@unittest.skipUnless(shutil.which('lake'), 'lake unavailable')
class RealLeanDepsTests(unittest.TestCase):
    """Real Lean parsing and the actual fingerprint import header, not stubs.

    The full gate executes these after preparing all signed-root oleans; the
    documents/Python-only gate deliberately runs only FrozenImpactTests.
    """

    def test_signed_roots_match_fingerprint_import_header(self):
        root = impact.ROOT
        modules = sorted({row[1] for row in frozen.read(root / impact.TABLE,
                                                        frozen.STATEMENT_HEADER)[1].values()})
        self.assertTrue(modules)
        # This is also directly runnable outside the gate.
        subprocess.run(['lake', 'build', *modules], cwd=root, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        tracked = set(impact.head_files(root, impact.git(root, 'rev-parse', 'HEAD')))
        closure = impact.import_closure(root, {impact.module_source(module) for module in modules},
                                        tracked, impact.LeanDeps(root))
        # Reuse precisely the frozen program's own module-hash command and its
        # import header; don't maintain a second list/filter of those modules.
        program = 'import Lean\n' + ''.join(f'import {module}\n' for module in modules)
        program += frozen.LEAN + '\n#frozenOutputHashes\n'
        with tempfile.TemporaryDirectory(prefix='veritile-impact-header-') as temp:
            path = Path(temp) / 'Imports.lean'
            path.write_text(program)
            checked = subprocess.run(['lake', 'env', 'lean', str(path)], cwd=root,
                                     text=True, capture_output=True)
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        hashed = {impact.module_source(line.split('\t')[1]) for line in checked.stdout.splitlines()
                  if line.startswith('H\t')}
        self.assertTrue(hashed)
        self.assertEqual(closure, hashed, 'source closure differs from the fingerprint import header')

    def test_linked_build_directory_preserves_actual_impact(self):
        with tempfile.TemporaryDirectory(prefix='veritile-impact-real-') as temp:
            root = Path(temp).resolve() / 'project'
            root.mkdir()

            def git(*args):
                return impact.git(root, *args)

            def write(relative, text):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)

            git('init', '-q')
            git('config', 'user.email', 'fixture@example.invalid')
            git('config', 'user.name', 'Fixture')
            for name, content in {
                '.gitignore': '/.lake/\n/lake-manifest.json\n',
                'lean-toolchain': (impact.ROOT / 'lean-toolchain').read_text(),
                'lakefile.toml': 'name = "ImpactFixture"\n[[lean_lib]]\nname = "VeriTile"\n',
                impact.TABLE: 'statement\tmodule\tsha256\tsigned\n'
                              'signedValue\tVeriTile.Signed\tdeadbeef\tfixture\n',
                impact.DEFINITIONS: 'definition\tsha256\n',
                'VeriTile.lean': 'import VeriTile.Signed\nimport VeriTile.Unrelated\n',
                'VeriTile/Core.lean': 'def coreValue : Nat := 1\n',
                'VeriTile/Signed.lean': 'import VeriTile.Core\ndef signedValue : Nat := coreValue\n',
                'VeriTile/Unrelated.lean': 'def unrelatedValue : Nat := 2\n',
            }.items():
                write(name, content)
            git('add', '.')
            git('commit', '-qm', 'base')
            base = git('rev-parse', 'HEAD')
            git('update-ref', 'refs/remotes/origin/main', base)
            subprocess.run(['lake', 'build', 'VeriTile'], cwd=root, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

            def commit(relative, content):
                write(relative, content)
                git('add', relative)
                git('commit', '-qm', 'lane')

            commit('VeriTile/Unrelated.lean', 'def unrelatedValue : Nat := 3\n')
            expected = (True, '1 changed file(s) outside 2 signed import-closure source files')
            self.assertEqual(impact.decide(root, base), expected)
            # Like the coordinator's lanes, the artifacts are outside the
            # checkout. The actual source closure and HEAD checks stay local.
            build = root / '.lake/build'
            store = Path(temp).resolve() / 'artifacts'
            build.rename(store)
            build.symlink_to(store, target_is_directory=True)
            self.assertEqual(impact.decide(root, base), expected)

            # Permit the directory link, not a module artifact that aliases a
            # different module and could otherwise obscure its source name.
            artifact = store / 'lib/lean/VeriTile/Core.olean'
            saved = artifact.with_suffix('.olean.saved')
            artifact.rename(saved)
            artifact.symlink_to(artifact.with_name('Unrelated.olean'))
            try:
                skip, reason = impact.decide(root, base)
                self.assertFalse(skip)
                self.assertIn('aliased local Lean artifact', reason)
            finally:
                artifact.unlink()
                saved.rename(artifact)
            self.assertEqual(impact.decide(root, base), expected)

            commit('VeriTile/Core.lean', 'def coreValue : Nat := 4\n')
            self.assertEqual(impact.decide(root, base),
                             (False, 'signed import closure touched: VeriTile/Core.lean'))


if __name__ == '__main__':
    unittest.main()
