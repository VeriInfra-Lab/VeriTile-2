"""Unit tests for scripts/check_ledger_summary.py (#836, #1707)."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from check_ledger_summary import (
    FROZEN_DEFINITIONS,
    FROZEN_STATEMENTS,
    LEDGER,
    ROOT,
    _row_bench_prefixes,
    check,
    check_signed,
    check_state,
    check_summary,
    extract_signed_claims,
    main,
    read_frozen_statements,
)


class LedgerSummary(unittest.TestCase):
    def test_ledger_matches(self):
        self.assertEqual(check(LEDGER.read_text()), [])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(LEDGER)]), 0)
        self.assertIn('Summary table (including Total), Signed lists, and State line(s) match.', out.getvalue())

    def test_all_bench_frozen_statements_covered(self):
        frozen = read_frozen_statements(FROZEN_STATEMENTS)
        bench = {s for s in frozen if s.startswith('VeriTile.Bench.')}
        covered = set()
        for line in LEDGER.read_text().splitlines():
            claims, parse_errors = extract_signed_claims(line)
            self.assertEqual(parse_errors, [])
            prefixes = _row_bench_prefixes(line)
            for kind, name in claims:
                if kind == 'stmt':
                    for stmt, mod in frozen.items():
                        if (stmt == name or stmt.endswith('.' + name)) and any(
                            mod == p or mod.startswith(p + '.') for p in prefixes
                        ):
                            covered.add(stmt)
                elif kind == 'module':
                    stem = name[:-5]
                    matching_mods = [p for p in prefixes if p == stem or p.endswith('.' + stem)]
                    for stmt, mod in frozen.items():
                        if mod in matching_mods:
                            covered.add(stmt)
        self.assertEqual(bench - covered, set())

    def test_changed_row_result_fails(self):
        text = LEDGER.read_text()
        row = next(line for line in text.splitlines() if line.startswith('| K15 '))
        self.assertIn('| `provable as written` |', row)
        mutated = text.replace(row, row.replace('| `provable as written` |', '| `not started` |', 1))
        errors = check_summary(mutated)
        self.assertIn("Summary 'Tutorials 01–08' `provable as written`: states 6, rows give 5"
                      ' (K5, K7, K9, K11, K16)', errors)
        self.assertTrue(any('names K5, K7, K9, K11, K15, K16, rows give' in e for e in errors))
        self.assertTrue(any("`not started`: states 1, rows give 2" in e for e in errors))
        self.assertTrue(any("Summary 'Total' `provable as written`: states 18, group sections sum to 17" in e
                            for e in errors))
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / 'TargetLedger.md'
            copy.write_text(mutated)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(copy), 1)
        self.assertIn('recount the Summary table from the Result column', err.getvalue())

    def test_removed_row_and_unknown_value_fail(self):
        text = LEDGER.read_text()
        row = next(line for line in text.splitlines() if line.startswith('| D2 '))
        errors_removed = check_summary(text.replace(row + '\n', ''))
        self.assertIn("Summary 'MoE' Rows: states 8", errors_removed[0])
        self.assertTrue(any("Summary 'Total' Rows: states 59, group sections sum to 58" in e for e in errors_removed))
        errors = check_summary(text.replace(row, row.replace('`proved on an abstract model`', '`proved`', 1)))
        self.assertTrue(any("row 'D2 " in e and 'no legend value' in e for e in errors))

    def test_wrong_and_missing_total_row_fail(self):
        text = LEDGER.read_text()
        total = '| Total | 59 | 18 | 11 | 8 | 4 | 2 | 16 |'
        self.assertIn(total, text)
        wrong_rows = text.replace(total, '| Total | 58 | 18 | 11 | 8 | 4 | 2 | 16 |', 1)
        errors = check_summary(wrong_rows)
        self.assertTrue(any("Summary 'Total' Rows: states 58, group sections sum to 59" in e for e in errors))
        self.assertTrue(any("Summary 'Total': value columns sum to 59, but Rows states 58" in e for e in errors))

        wrong_col = text.replace(total, '| Total | 59 | 17 | 11 | 8 | 4 | 2 | 16 |', 1)
        errors = check_summary(wrong_col)
        self.assertTrue(any("Summary 'Total' `provable as written`: states 17, group sections sum to 18" in e
                            for e in errors))

        missing_total = text.replace(total + '\n', '', 1)
        errors = check_summary(missing_total)
        self.assertIn('Summary table is missing a `Total` row', errors)

    def test_signed_missing_from_frozen_statements_fails(self):
        text = LEDGER.read_text()
        cases = [
            ('`complete_output_matches`', '`complete_output_matches_bogus`', 'complete_output_matches_bogus'),
            ('`RouteB.launch_implementsAll_completes`', '`RouteB.launch_nonexistent`', 'RouteB.launch_nonexistent'),
            ('`BF16.source_model`', '`BF16.source_model_bogus`', 'BF16.source_model_bogus'),
            ('`FullHost.full_judgment`', '`FullHost.full_judgment_bogus`', 'FullHost.full_judgment_bogus'),
            ('`WholeGridNegative.erased_not_drf`', '`WholeGridNegative.erased_bogus`',
             'WholeGridNegative.erased_bogus'),
            ('`forwardStats_exec`', '`forwardStats_exec_bogus`', 'forwardStats_exec_bogus'),
        ]
        for old, new, expected in cases:
            with self.subTest(mutated=expected):
                self.assertIn(old, text)
                mutated = text.replace(old, new)
                errors = check_signed(mutated)
                self.assertTrue(
                    any(expected in e and 'FrozenStatements.tsv' in e for e in errors),
                    f'expected missing-statement error for {expected}, got {errors}',
                )

    def test_signed_wrong_benchmark_module_fails(self):
        text = LEDGER.read_text()
        # `k3_implementsAll` exists in FrozenStatements.tsv under T03, not T01.
        mutated = text.replace('`complete_output_matches`', '`k3_implementsAll`')
        errors = check_signed(mutated)
        self.assertTrue(
            any('k3_implementsAll' in e and 'under this row\'s modules' in e for e in errors),
            f'expected module-scope error, got {errors}',
        )

    def test_signed_definition_missing_fails(self):
        text = LEDGER.read_text()
        mutated = text.replace('`d4_ring_signal_fence_cumulative`', '`d4_ring_signal_fence_bogus`', 1)
        errors = check_signed(mutated)
        self.assertTrue(
            any('d4_ring_signal_fence_bogus' in e and 'FrozenDefinitions.tsv' in e for e in errors),
            f'expected missing-definition error, got {errors}',
        )

    def test_state_line_validation_fails_on_bad_format_date_or_commit(self):
        text = LEDGER.read_text()
        state_line = next(line for line in text.splitlines() if line.startswith('**State.**'))

        bad_commit = text.replace(state_line, state_line.replace('`c4c86c859`', '`deadbeef0`', 1), 1)
        errors = check_state(bad_commit, repo=ROOT)
        self.assertTrue(any('deadbeef0' in e and 'not a valid commit' in e for e in errors), errors)

        bad_date = text.replace(state_line, state_line.replace('2026-12-14', '2026-02-30', 1), 1)
        errors = check_state(bad_date, repo=ROOT)
        self.assertTrue(any('invalid date' in e and '2026-02-30' in e for e in errors), errors)

        malformed = text.replace(state_line, '**State.** Updated sometime recently.', 1)
        errors = check_state(malformed, repo=ROOT)
        self.assertTrue(any('malformed **State.** line' in e for e in errors), errors)

        no_state = '\n'.join(line for line in text.splitlines() if not line.startswith('**State.**')) + '\n'
        self.assertEqual(check_state(no_state, repo=ROOT), ['missing `**State.**` line'])

    def test_update_state_rewrites_cleanly_and_passes_recheck(self):
        text = LEDGER.read_text()
        stale = text.replace('2026-12-14 against fork `main` at `c4c86c859`',
                             '2026-12-01 against fork `main` at `deadbeef0`')
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / 'TargetLedger.md'
            copy.write_text(stale)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(copy)]), 1)

            with contextlib.redirect_stdout(io.StringIO()) as out:
                rc = main(['--update-state', '--base', 'HEAD', '--date', '2026-12-14', str(copy)])
            self.assertEqual(rc, 0)
            self.assertIn('updated 2 State line(s) to 2026-12-14', out.getvalue())

            updated = copy.read_text()
            state_lines = [line for line in updated.splitlines() if line.startswith('**State.**')]
            self.assertEqual(len(state_lines), 2)
            for line in state_lines:
                self.assertNotIn('deadbeef0', line)
                self.assertIn('Updated on 2026-12-14 against fork `main` at `', line)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(copy)]), 0)

            # Invalid --base or --date fails without modifying the file.
            before = copy.read_text()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['--update-state', '--base', 'deadbeef0', str(copy)]), 1)
                self.assertEqual(main(['--update-state', '--date', '2026-13-45', str(copy)]), 1)
            self.assertEqual(copy.read_text(), before)


if __name__ == '__main__':
    unittest.main()
