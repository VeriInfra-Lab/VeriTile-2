"""Fixtures for check_upstream_ports.py: one passing tree and one per failure mode."""
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_upstream_ports as ports

SCRIPT = Path(ports.__file__)
PORTED = 'VeriTile/Triton/DSL/Ported.lean'
OTHER = 'VeriTile/Triton/Float/Other.lean'
HEADER = 'VeriTile/Triton/Random/Header.lean'
DEVIATED = 'VeriTile/Triton/Float/Deviated.lean'
PROVENANCE = b'-- Source: a@b c:1\n-- Licence: MIT\n-- Changes: transcribed to Lean\n'
COMMIT = 'c' * 40


class Fixture(unittest.TestCase):
    """A repository whose pin is a tree with three files, and whose working tree ports one of them."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        subprocess.run(['git', 'init', '-q', str(self.repo)], check=True)
        for name in (PORTED, OTHER, HEADER, DEVIATED, ports.ROOT_MODULE):
            self.write(name, f'-- pinned {name}\n'.encode())
        subprocess.run(['git', '-C', str(self.repo), 'add', '-A'], check=True)
        self.pin = subprocess.run(['git', '-C', str(self.repo), 'write-tree'], check=True,
                                  capture_output=True, text=True).stdout.strip()
        self.write(PORTED, b'-- upstream fix\n')
        self.write(HEADER, PROVENANCE + (self.repo / HEADER).read_bytes())
        self.table([(PORTED, COMMIT, ports.blob(b'-- upstream fix\n'))])
        self.write(DEVIATED, b'-- approved fork change\n')
        self.deviations([self.deviation()])

    def deviation(self, reason='DL-72 (owner list 41 item 10)'):
        return (DEVIATED, ports.blob(f'-- pinned {DEVIATED}\n'.encode()), ports.blob(b'-- approved fork change\n'), reason)

    def deviations(self, rows):
        self.write(ports.DEVIATIONS, ''.join('\t'.join(row) + '\n' for row in [ports.DEVIATION_COLUMNS, *rows]).encode())

    def write(self, name, data):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def table(self, rows, columns=ports.COLUMNS):
        self.write(ports.TABLE, ''.join('\t'.join(row) + '\n' for row in [columns, *rows]).encode())

    def upstream_commit(self, data):
        """A commit in the fixture's object store whose PORTED holds data, standing for an upstream commit."""
        kept = (self.repo / PORTED).read_bytes()
        self.write(PORTED, data)
        git = ['git', '-C', str(self.repo), '-c', 'user.name=t', '-c', 'user.email=t@t']
        subprocess.run([*git, 'add', PORTED], check=True)
        tree = subprocess.run([*git, 'write-tree'], check=True, capture_output=True, text=True).stdout.strip()
        self.write(PORTED, kept)
        return subprocess.run([*git, 'commit-tree', tree, '-m', 'upstream'], check=True,
                              capture_output=True, text=True).stdout.strip()

    def errors(self, check=ports.check):
        return check(self.repo, pin=self.pin, header_files=(HEADER,))[0]

    def assert_fails(self, fragment, check=ports.check):
        errors = self.errors(check)
        self.assertTrue(any(fragment in line for line in errors), errors)


class Passing(Fixture):
    def test_listed_port_and_header_file_pass(self):
        errors, summary = ports.check(self.repo, pin=self.pin, header_files=(HEADER,))
        self.assertEqual(errors, [])
        self.assertIn('1 listed port(s)', summary[0])
        self.assertIn('1 provenance-header file(s)', summary[0])
        self.assertIn('1 approved deviation(s)', summary[0])
        self.assertEqual(summary[1:], [f'deviation: {DEVIATED}\tDL-72 (owner list 41 item 10)'])

    def test_deviation_table_absent_or_empty_passes(self):
        self.write(DEVIATED, f'-- pinned {DEVIATED}\n'.encode())
        self.deviations([])
        self.assertEqual(self.errors(), [])
        (self.repo / ports.DEVIATIONS).unlink()
        self.assertEqual(self.errors(), [])


class Failures(Fixture):
    def test_byte_change_to_a_listed_file(self):
        self.write(PORTED, b'-- upstream fix \n')
        self.assert_fails(f'{PORTED}: blob ')

    def test_listed_file_missing(self):
        (self.repo / PORTED).unlink()
        self.assert_fails('missing from the tree')

    def test_wrong_blob_in_the_table(self):
        self.table([(PORTED, COMMIT, 'b' * 40)])
        self.assert_fails(f'{PORTED}: blob ')

    def test_unlisted_change(self):
        self.write(OTHER, b'-- local edit\n')
        self.assert_fails(f'{OTHER}: differs from the import pin')

    def test_unlisted_new_file(self):
        self.write('VeriTile/Triton/New.lean', b'-- new\n')
        self.assert_fails('VeriTile/Triton/New.lean: differs from the import pin')

    def test_unlisted_deletion(self):
        (self.repo / OTHER).unlink()
        self.assert_fails(f'{OTHER}: differs from the import pin')

    def test_header_file_changed_beyond_its_header(self):
        self.write(HEADER, PROVENANCE + b'-- edited\n')
        self.assert_fails('beyond its provenance header')

    def test_header_file_without_the_header(self):
        self.write(HEADER, b'-- Source: x\n' + (self.repo / HEADER).read_bytes()[len(PROVENANCE):])
        self.assert_fails('does not start with the three provenance comment lines')

    def test_missing_table(self):
        (self.repo / ports.TABLE).unlink()
        self.assert_fails('missing')

    def test_empty_table(self):
        self.write(ports.TABLE, b'')
        self.assert_fails('the header must be')

    def test_table_with_header_only(self):
        self.table([])
        self.assert_fails('no rows')

    def test_wrong_header(self):
        self.table([(PORTED, COMMIT, ports.blob(b'-- upstream fix\n'))], columns=['path', 'commit', 'blob'])
        self.assert_fails('the header must be')

    def test_short_row(self):
        self.table([(PORTED, ports.blob(b'-- upstream fix\n'))])
        self.assert_fails('expected 3 columns, found 2')

    def test_abbreviated_blob(self):
        self.table([(PORTED, COMMIT, ports.blob(b'-- upstream fix\n')[:9])])
        self.assert_fails('40 lowercase hex digits')

    def test_path_outside_the_upstream_tree(self):
        self.table([(PORTED, COMMIT, ports.blob(b'-- upstream fix\n')),
                    ('VeriTile/Dist/X.lean', COMMIT, 'a' * 40)])
        self.assert_fails('is neither a path under VeriTile/Triton/ nor VeriTile/Triton.lean')

    def test_change_to_the_root_module(self):
        self.write(ports.ROOT_MODULE, b'-- local edit\n')
        self.assert_fails(f'{ports.ROOT_MODULE}: differs from the import pin')

    def test_upstream_blob_is_not_the_file_at_upstream_commit(self):
        self.table([(PORTED, self.upstream_commit(b'-- upstream fix\n'), ports.blob(b'-- upstream fix\n'))])
        self.assertEqual(self.errors(), [])
        self.table([(PORTED, self.upstream_commit(b'-- older upstream\n'), ports.blob(b'-- upstream fix\n'))])
        self.assert_fails(f'{PORTED}: upstream_blob ')

    def test_changed_deviation_file(self):
        self.write(DEVIATED, b'-- approved fork change, edited again\n')
        self.assert_fails(f'{DEVIATED}: blob ')

    def test_deviation_whose_upstream_blob_changed(self):
        self.deviations([(DEVIATED, 'd' * 40, ports.blob(b'-- approved fork change\n'), 'DL-72')])
        self.assert_fails(f'{DEVIATED}: deviation upstream_blob ')

    def test_deviation_without_a_reason(self):
        self.deviations([self.deviation(reason=' ')])
        self.assert_fails('has an empty reason')

    def test_deviation_missing_from_the_tree(self):
        (self.repo / DEVIATED).unlink()
        self.assert_fails('listed in documents/dist/UpstreamTritonDeviations.tsv but missing')

    def test_deviation_and_port_row_for_one_file(self):
        self.table([(PORTED, COMMIT, ports.blob(b'-- upstream fix\n')),
                    (DEVIATED, COMMIT, ports.blob(b'-- approved fork change\n'))])
        self.assert_fails('both a port row')

    def test_unlisted_change_without_deviation_row(self):
        self.deviations([])
        self.assert_fails(f'{DEVIATED}: differs from the import pin')

    def test_pin_absent_from_the_object_store(self):
        errors = ports.check(self.repo, pin='e' * 40, header_files=(HEADER,))[0]
        self.assertTrue(errors[-1].startswith('import pin eeeeeeeee is not in the local object store'), errors)

    def test_duplicate_row(self):
        row = (PORTED, COMMIT, ports.blob(b'-- upstream fix\n'))
        self.table([row, row])
        self.assert_fails('listed twice')


class Mutations(Fixture):
    """A check with one comparison removed must be caught by the fixture for that comparison."""

    def mutant(self, old, new):
        source = SCRIPT.read_text()
        self.assertEqual(source.count(old), 1, old)
        module = types.ModuleType('mutant')
        module.__file__ = str(SCRIPT)
        exec(compile(source.replace(old, new), str(SCRIPT), 'exec'), module.__dict__)
        return module.check

    def test_skipping_the_hash_comparison_is_caught(self):
        check = self.mutant('elif blob(file.read_bytes()) != sha:', 'elif False:')
        self.write(PORTED, b'-- upstream fix \n')
        self.assertEqual(self.errors(check), [])
        with self.assertRaises(AssertionError):
            self.assert_fails(f'{PORTED}: blob ', check=check)

    def test_skipping_the_deviation_blob_comparison_is_caught(self):
        check = self.mutant('elif blob(file.read_bytes()) != fork_sha:', 'elif False:')
        self.write(DEVIATED, b'-- approved fork change, edited again\n')
        self.assertEqual(self.errors(check), [])
        with self.assertRaises(AssertionError):
            self.assert_fails(f'{DEVIATED}: blob ', check=check)

    def test_skipping_the_unlisted_file_check_is_caught(self):
        check = self.mutant("errors.append(f'{name}: differs from the import pin {pin[:9]} and has no row in {TABLE}')",
                            'pass')
        self.write(OTHER, b'-- local edit\n')
        self.assertEqual(self.errors(check), [])
        with self.assertRaises(AssertionError):
            self.assert_fails(f'{OTHER}: differs from the import pin', check=check)

    def test_dropping_the_root_module_from_the_diff_is_caught(self):
        check = self.mutant("pin, '--', PREFIX, ROOT_MODULE)", "pin, '--', PREFIX)")
        self.write(ports.ROOT_MODULE, b'-- local edit\n')
        self.assertEqual(self.errors(check), [])
        with self.assertRaises(AssertionError):
            self.assert_fails(f'{ports.ROOT_MODULE}: differs from the import pin', check=check)


if __name__ == '__main__':
    unittest.main()
