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
        self.assertIn('| `findings only` |', row)
        mutated = text.replace(row, row.replace('| `findings only` |', '| `not started` |', 1))
        errors = check(mutated)
        self.assertIn("Summary 'Tutorials 01–08' `findings only`: states 9, rows give 8"
                      ' (K1, K3, K4, K6, K8, K16, K17, K19)', errors)
        self.assertTrue(any('names K1, K3, K4, K6, K8, K15, K16, K17, K19, rows give' in e for e in errors))
        self.assertTrue(any("`not started`: states 4, rows give 5" in e for e in errors))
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
        errors = check(text.replace(row, row.replace('`not started`', '`proved`', 1)))
        self.assertTrue(any("row 'D2 " in e and 'no legend value' in e for e in errors))


if __name__ == '__main__':
    unittest.main()
