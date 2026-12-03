"""Keep the library-only dependency view synchronized with the public package."""
from pathlib import Path
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LibraryDependencyProfileTests(unittest.TestCase):
    def test_profile_retains_library_configuration_and_omits_only_examples(self):
        source = tomllib.loads((ROOT / 'lakefile.toml').read_text())
        actual = tomllib.loads((ROOT / 'library/lakefile.toml').read_text())
        expected = {**source, 'srcDir': '..', 'buildDir': '../.lake/build',
                    'manifestFile': '../lake-manifest.json'}
        expected['lean_lib'] = [row for row in source['lean_lib']
                                if row['name'] != 'TritonBenchSpecExamples']
        self.assertEqual(actual, expected)
        self.assertEqual(len(source['lean_lib']) - len(actual['lean_lib']), 1)
        for row in actual['lean_lib']:
            self.assertFalse(any(glob.startswith('bench.examples.') for glob in row.get('globs', [])))

    def test_vendored_tritonbench_g_compiles_at_o0_without_o3_shadowing(self):
        for rel in ('lakefile.toml', 'library/lakefile.toml'):
            libs = tomllib.loads((ROOT / rel).read_text())['lean_lib']
            by_name = {row['name']: row for row in libs}
            self.assertIn('TritonBenchG', by_name, rel)
            tb = by_name['TritonBenchG']
            self.assertIn('bench.tritonbench_g.+', tb.get('globs', []), rel)
            self.assertIn('-O0', tb.get('moreLeancArgs', []), rel)
            for row in libs:
                if row['name'] == 'TritonBenchG':
                    continue
                if any(g.startswith('bench.tritonbench_g.') for g in row.get('globs', [])):
                    self.assertIn(
                        '-O0',
                        row.get('moreLeancArgs', []),
                        f'{rel}: {row["name"]} lists bench.tritonbench_g.* without -O0',
                    )


if __name__ == '__main__':
    unittest.main()
