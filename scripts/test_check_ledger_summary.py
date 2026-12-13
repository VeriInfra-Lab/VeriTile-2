"""The ledger summary check: the real ledger passes, and a copy with one changed row fails."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from check_ledger_summary import LEDGER, check, main


class LedgerSummary(unittest.TestCase):
    def test_ledger_matches(self):
        self.assertEqual(check(LEDGER.read_text()), [])

    def test_changed_row_result_fails(self):
        text = LEDGER.read_text()
        row = next(line for line in text.splitlines() if line.startswith('| K15 '))
        self.assertIn('| `provable as written` |', row)
        mutated = text.replace(row, row.replace('| `provable as written` |', '| `not started` |', 1))
        errors = check(mutated)
        self.assertIn("Summary 'Tutorials 01–08' `provable as written`: states 6, rows give 5"
                      ' (K5, K7, K9, K11, K16)', errors)
        self.assertTrue(any('names K5, K7, K9, K11, K15, K16, rows give' in e for e in errors))
        self.assertTrue(any("`not started`: states 1, rows give 2" in e for e in errors))
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / 'TargetLedger.md'
            copy.write_text(mutated)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(copy), 1)
        self.assertIn('recount it from the Result column', err.getvalue())

    def test_removed_row_and_unknown_value_fail(self):
        text = LEDGER.read_text()
        row = next(line for line in text.splitlines() if line.startswith('| D2 '))
        self.assertIn("Summary 'MoE' Rows: states 8", check(text.replace(row + '\n', ''))[0])
        errors = check(text.replace(row, row.replace('`proved on an abstract model`', '`proved`', 1)))
        self.assertTrue(any("row 'D2 " in e and 'no legend value' in e for e in errors))


if __name__ == '__main__':
    unittest.main()
