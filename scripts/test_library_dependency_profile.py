"""Keep the library-only dependency view synchronized with the public package."""
from pathlib import Path
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
# Root-package only: downstream VeriTileBench owns modules named bench.examples.* and
# bench.tritonbench_g.*. TritonBenchG holds the frozen interpreter-corpus snapshot; the
# InterpFamily* libraries and veritile-run import it (owner decision (9) item 20, #1449).
OMITTED_LIBS = {'TritonBenchSpecExamples', 'TritonBenchG', 'InterpFamilyA1', 'InterpFamilyA2',
                'InterpFamilyB1', 'InterpFamilyB2', 'InterpFamilyC1', 'InterpFamilyC2'}
OMITTED_EXES = {'veritile-run'}


class LibraryDependencyProfileTests(unittest.TestCase):
    def test_profile_retains_library_configuration_and_omits_only_downstream_names(self):
        source = tomllib.loads((ROOT / 'lakefile.toml').read_text())
        actual = tomllib.loads((ROOT / 'library/lakefile.toml').read_text())
        expected = {**source, 'srcDir': '..', 'buildDir': '../.lake/build',
                    'manifestFile': '../lake-manifest.json'}
        expected['lean_lib'] = [row for row in source['lean_lib']
                                if row['name'] not in OMITTED_LIBS]
        expected['lean_exe'] = [row for row in source.get('lean_exe', [])
                                if row['name'] not in OMITTED_EXES]
        if not expected['lean_exe']:
            del expected['lean_exe']  # TOML writes no empty array of tables
        self.assertEqual(actual, expected)
        self.assertEqual(len(source['lean_lib']) - len(actual['lean_lib']), len(OMITTED_LIBS))
        self.assertEqual(len(source.get('lean_exe', [])) - len(actual.get('lean_exe', [])),
                         len(OMITTED_EXES))
        for row in actual['lean_lib']:
            self.assertFalse(any(glob.startswith(('bench.examples.', 'bench.tritonbench_g.'))
                                 for glob in row.get('globs', [])), row['name'])

    def test_vendored_tritonbench_g_compiles_at_o0_without_o3_shadowing(self):
        libs = tomllib.loads((ROOT / 'lakefile.toml').read_text())['lean_lib']
        by_name = {row['name']: row for row in libs}
        self.assertIn('TritonBenchG', by_name)
        tb = by_name['TritonBenchG']
        self.assertIn('bench.tritonbench_g.+', tb.get('globs', []))
        self.assertIn('-O0', tb.get('moreLeancArgs', []))
        for row in libs:
            if row['name'] == 'TritonBenchG':
                continue
            if any(g.startswith('bench.tritonbench_g.') for g in row.get('globs', [])):
                self.assertIn('-O0', row.get('moreLeancArgs', []),
                              f'{row["name"]} lists bench.tritonbench_g.* without -O0')
        view = tomllib.loads((ROOT / 'library/lakefile.toml').read_text())['lean_lib']
        self.assertNotIn('TritonBenchG', {row['name'] for row in view})


if __name__ == '__main__':
    unittest.main()
