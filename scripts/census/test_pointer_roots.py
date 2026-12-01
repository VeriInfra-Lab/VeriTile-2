"""Regression cases for the pinned pointer census and its offline tables."""
from collections import Counter
import unittest

from scripts.census import check_pointer_roots as census


class PointerRootsTest(unittest.TestCase):
    def test_cast_provenance_nested_offsets_and_rebinding(self):
        source = """def kernel(p, team, n):
    p = tl.cast(p, tl.pointer_type(tl.int8))
    q = libshmem_device.remote_mc_ptr(team, p)
    a = tl.load(q + n * 16 + 8)
    q = n
    b = q + 1
    c = tl.cast(n, tl.uint32, bitcast=True)
"""
        def selectors(text):
            return census.cast_sites(census.function(text, 'kernel'))

        expected = Counter({
            ('cast', 2, 'tl.cast(p, tl.pointer_type(tl.int8))'): 1,
            ('add', 4, 'q + n * 16'): 1,
            ('add', 4, 'q + n * 16 + 8'): 1,
            ('scalar-keyword', 7, 'tl.cast(n, tl.uint32, bitcast=True)'): 1,
        })
        self.assertEqual(selectors(source), expected)
        for old, changed in [('remote_mc_ptr', 'other_ptr'), ('16 + 8', '16 + 1'),
                             ('q = n', 'q = p'), (', bitcast=True', '')]:
            with self.subTest(changed=changed):
                self.assertNotEqual(selectors(source.replace(old, changed)), expected)

    def test_published_fixture_and_readback(self):
        doc = (census.ROOT / 'documents/dist/PointerCasts.md').read_text()
        current = census.roots((census.ROOT / census.CENSUS).read_text())
        rows = census.fixture_rows(census.SITE_FIXTURE)
        census.check_tables(doc, current, rows)
        for old, changed in [('| AR add:594 |', '| AR add:595 |'),
                             ('| Root 22 | 29 |', '| Root 22 | 28 |')]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                census.check_tables(doc.replace(old, changed, 1), current, rows)
        with self.assertRaises(ValueError):
            census.check_tables(doc, current, rows[:-1] + rows[:1])


if __name__ == '__main__':
    unittest.main()
