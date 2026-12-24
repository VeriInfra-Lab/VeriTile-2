"""Unit tests for scripts/check_ledger_summary.py (#836, #1707)."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_ledger_summary import (
    FROZEN_DEFINITIONS,
    FROZEN_STATEMENTS,
    LEDGER,
    ROOT,
    STATE_LINE,
    _row_bench_prefixes,
    check,
    check_findings,
    check_signed,
    check_state,
    check_summary,
    extract_signed_claims,
    main,
    parse_findings_cell,
    read_frozen_statements,
)


class LedgerSummary(unittest.TestCase):
    def test_ledger_matches(self):
        self.assertEqual(check(LEDGER.read_text()), [])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(LEDGER)]), 0)
        self.assertIn(
            'Summary table (including Total), Findings summary, Signed lists, and State line(s) match.',
            out.getvalue(),
        )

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

    def test_row_without_id_is_counted_not_named(self):
        # The TileScale D6 port row has no K/D/L id: the MoE cell names D1-D6 and L1 only, and the count covers the port.
        text = LEDGER.read_text()
        row = next(line for line in text.splitlines() if line.startswith('| TileScale port of D6 '))
        self.assertIn('| `proved on an abstract model` |', row)
        self.assertFalse([e for e in check_summary(text) if e.startswith("Summary 'MoE'")])
        mutated = text.replace(row, row.replace('| `proved on an abstract model` |', '| `not started` |', 1))
        errors = [e for e in check_summary(mutated) if e.startswith("Summary 'MoE'")]
        self.assertIn("Summary 'MoE' `proved on an abstract model`: states 8, rows give 7"
                      ' (D1, D2, D3, D4, D5, D6, L1)', errors)
        self.assertFalse([e for e in errors if 'names' in e])

    def test_changed_row_result_fails(self):
        text = LEDGER.read_text()
        row = next(line for line in text.splitlines() if line.startswith('| K11 '))
        self.assertIn('| `provable as written` |', row)
        mutated = text.replace(row, row.replace('| `provable as written` |', '| `not started` |', 1))
        errors = check_summary(mutated)
        self.assertIn("Summary 'Tutorials 01–08' `provable as written`: states 4, rows give 3"
                      ' (K5, K7, K9)', errors)
        self.assertTrue(any('names K5, K7, K9, K11, rows give' in e for e in errors))
        self.assertTrue(any("`not started`: states 11, rows give 12" in e for e in errors))
        self.assertTrue(any("Summary 'Total' `provable as written`: states 21, group sections sum to 20" in e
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
        self.assertIn("Summary 'MoE' Rows: states 15", errors_removed[0])
        self.assertTrue(any("Summary 'Total' Rows: states 77, group sections sum to 76" in e for e in errors_removed))
        errors = check_summary(text.replace(row, row.replace('`proved on an abstract model`', '`proved`', 1)))
        self.assertTrue(any("row 'D2 " in e and 'no legend value' in e for e in errors))

    def test_wrong_and_missing_total_row_fail(self):
        text = LEDGER.read_text()
        total = '| Total | 77 | 21 | 18 | 8 | 5 | 3 | 22 |'
        self.assertIn(total, text)
        wrong_rows = text.replace(total, '| Total | 76 | 21 | 18 | 8 | 5 | 3 | 22 |', 1)
        errors = check_summary(wrong_rows)
        self.assertTrue(any("Summary 'Total' Rows: states 76, group sections sum to 77" in e for e in errors))
        self.assertTrue(any("Summary 'Total': value columns sum to 77, but Rows states 76" in e for e in errors))

        wrong_col = text.replace(total, '| Total | 77 | 20 | 18 | 8 | 5 | 3 | 22 |', 1)
        errors = check_summary(wrong_col)
        self.assertTrue(any("Summary 'Total' `provable as written`: states 20, group sections sum to 21" in e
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

    def test_k19_proved_signed_clause_extracted_and_mutation_fails(self):
        text = LEDGER.read_text()
        k19_row = next(line for line in text.splitlines() if line.startswith('| K19 '))
        claims, parse_errors = extract_signed_claims(k19_row)
        self.assertEqual(parse_errors, [])
        self.assertEqual(
            claims,
            [
                ('stmt', 'ring_implements_all'),
                ('stmt', 'ring_gemm_reduce_scatter'),
                ('stmt', 'no_early_ring_before_counter'),
                ('stmt', 'ringN_gemm_reduce_scatter'),
                ('stmt', 'ringN_implements_all'),
                ('stmt', 'ringN_completes'),
                ('stmt', 'ringN_can_complete_from_every_prefix'),
                ('stmt', 'no_early_ringN_before_counter'),
                ('stmt', 'no_early_k21N_before_delivery'),
                ('stmt', 'stale_inFlagN_allows_early_ring'),
                ('stmt', 'ringN_step_bound'),
                ('stmt', 'ring_gemm_reduce_scatter_ownRank'),
                ('stmt', 'ring_implements_all_ownRank'),
                ('stmt', 'ring_completes_ownRank'),
                ('stmt', 'ring_can_complete_from_every_prefix_ownRank'),
                ('stmt', 'no_early_ring_before_counter_ownRank'),
                ('stmt', 'no_early_k21_before_delivery_ownRank'),
                ('stmt', 'stale_inFlag_allows_early_ring_ownRank'),
            ],
        )
        for old, new in [
            ('`ring_implements_all`', '`ring_implements_allMUT`'),
            ('`no_early_ring_before_counter`', '`no_early_ring_MUT`'),
        ]:
            with self.subTest(mutated=new):
                self.assertIn(old, k19_row)
                mutated_row = k19_row.replace(old, new, 1)
                mutated = text.replace(k19_row, mutated_row, 1)
                errors = check_signed(mutated)
                expected = new.strip('`')
                self.assertTrue(
                    any('K19' in e and expected in e and 'FrozenStatements.tsv' in e for e in errors),
                    f'expected K19 missing-statement error for {expected}, got {errors}',
                )
                with tempfile.TemporaryDirectory() as temp:
                    copy = Path(temp) / 'TargetLedger.md'
                    copy.write_text(mutated)
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(main([str(copy)]), 1)
                    self.assertIn(expected, err.getvalue())

    def test_unrecognized_signed_marker_coverage_guard_fails(self):
        text = LEDGER.read_text()
        k19_row = next(line for line in text.splitlines() if line.startswith('| K19 '))
        bad_markers = [
            '**Verified (signed, #999, 2026-12-14):** `foo`.',
            '**Signed-list:** `foo`.',
            '**Checked (signed, #999, 2026-12-14):** no backticks here.',
            'Extra claim (signed, #999, 2026-12-14) `foo`.',
            'Extra claim (signed, #165): `foo`.',
            '**Proved (signed, K-T08.2, #165, 2026-12-10):** no backticks here.',
        ]
        for marker in bad_markers:
            with self.subTest(marker=marker):
                mutated_row = k19_row[:-1] + ' ' + marker + ' |'
                mutated = text.replace(k19_row, mutated_row, 1)
                errors = check_signed(mutated)
                self.assertTrue(
                    any('K19' in e and ('yielded 0 claims' in e or 'names no declarations' in e) for e in errors),
                    f'expected coverage-guard parse error for {marker!r}, got {errors}',
                )
                with tempfile.TemporaryDirectory() as temp:
                    copy = Path(temp) / 'TargetLedger.md'
                    copy.write_text(mutated)
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(main([str(copy)]), 1)
                    self.assertTrue(
                        'yielded 0 claims' in err.getvalue() or 'names no declarations' in err.getvalue(),
                        err.getvalue(),
                    )

        # Allowlisted non-claim prose/negations must not trigger parse errors.
        allowed_lines = [
            'Notes: (#1288, not signed; see below).',
            'Notes: (signed S7 `AllToAllV` output).',
            'Notes: **What the signed BF16 half says:** real-valued.',
            'Notes: **Model (evidence only, not a signed row, #187):** prose.',
            '| Ev | [Test.lean](../tests/lean/Test.lean) (signed, #165) | Notes |',
        ]
        for line in allowed_lines:
            with self.subTest(allowed=line):
                _, parse_errors = extract_signed_claims(line)
                self.assertEqual(parse_errors, [])

    def test_state_line_validation_fails_on_bad_format_date_or_commit(self):
        text = LEDGER.read_text()
        state_line = next(line for line in text.splitlines() if line.startswith('**State.**'))
        match = STATE_LINE.match(state_line)
        self.assertIsNotNone(match)
        cur_date, cur_sha = match.group(2), match.group(4)

        bad_commit = text.replace(state_line, state_line.replace(f'`{cur_sha}`', '`deadbeef0`', 1), 1)
        errors = check_state(bad_commit, repo=ROOT)
        self.assertTrue(any('deadbeef0' in e and 'not a valid commit' in e for e in errors), errors)

        bad_date = text.replace(state_line, state_line.replace(cur_date, '2026-02-30', 1), 1)
        errors = check_state(bad_date, repo=ROOT)
        self.assertTrue(any('invalid date' in e and '2026-02-30' in e for e in errors), errors)

        malformed = text.replace(state_line, '**State.** Updated sometime recently.', 1)
        errors = check_state(malformed, repo=ROOT)
        self.assertTrue(any('malformed **State.** line' in e for e in errors), errors)

        no_state = '\n'.join(line for line in text.splitlines() if not line.startswith('**State.**')) + '\n'
        self.assertEqual(check_state(no_state, repo=ROOT), ['missing `**State.**` line'])

    def test_update_state_rewrites_cleanly_and_passes_recheck(self):
        text = LEDGER.read_text()
        state_line = next(line for line in text.splitlines() if line.startswith('**State.**'))
        match = STATE_LINE.match(state_line)
        self.assertIsNotNone(match)
        stale_line = (
            match.group(1) + '2026-12-01' + match.group(3) + 'deadbeef0' + match.group(5)
            + state_line[match.end():]
        )
        stale = text.replace(state_line, stale_line, 1)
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

    def test_findings_cell_parsing_and_dedup(self):
        allowed = ('model counterexample', 'undocumented reliance', 'observed failure', 'source-read defect')
        self.assertEqual(parse_findings_cell('none', allowed), ([], None, []))
        self.assertEqual(parse_findings_cell('same finding as K15', allowed), ([], 'K15', []))
        self.assertEqual(parse_findings_cell('same findings as K3', allowed), ([], 'K3', []))
        classes, ref, errs = parse_findings_cell(
            '`model counterexample` (1a; E-CU2): races; `undocumented reliance` (LIT-c05; D1, D7): nbi put',
            allowed,
        )
        self.assertEqual(errs, [])
        self.assertIsNone(ref)
        self.assertEqual(classes, ['model counterexample', 'undocumented reliance'])

        # Duplicating K15's finding on K16 instead of cross-referencing must fail count check.
        text = LEDGER.read_text()
        k16_row = next(line for line in text.splitlines() if line.startswith('| K16 '))
        self.assertIn('| same finding as K15 |', k16_row)
        dup_row = k16_row.replace(
            '| same finding as K15 |',
            '| `model counterexample` (1b): duplicate n-word finding |',
            1,
        )
        mc_row = next(line for line in text.splitlines() if line.startswith('| `model counterexample` | ') and line.split('|')[2].strip().isdigit())
        mc_n = int(mc_row.split('|')[2].strip())
        tot_row = next(line for line in text.splitlines() if line.startswith('| Total | ') and 'in bug table' in line)
        tot_n = int(tot_row.split('|')[2].strip())
        errors = check_findings(text.replace(k16_row, dup_row, 1))
        self.assertTrue(any(f'Findings summary `model counterexample`: states {mc_n}, rows give {mc_n + 1}' in e for e in errors), errors)
        self.assertTrue(any(f"Findings summary 'Total': states {tot_n}, rows give {tot_n + 1}" in e for e in errors), errors)

        # Invalid cross-references must fail.
        for bad_ref, expected in [
            ('same finding as K99', "target 'K99' not found"),
            ('same finding as K5', "target 'K5' has no counted findings"),
            ('same finding as K16', 'points to itself'),
            ('same finding as K4', "target 'K4' is also a cross-reference"),
        ]:
            with self.subTest(bad_ref=bad_ref):
                mut = text.replace(k16_row, k16_row.replace('| same finding as K15 |', f'| {bad_ref} |', 1), 1)
                errs = check_findings(mut)
                self.assertTrue(any(expected in e for e in errs), errs)

    def test_findings_summary_mismatch_and_bug_table_checks_fail(self):
        text = LEDGER.read_text()
        mc_row = next(line for line in text.splitlines() if line.startswith('| `model counterexample` | ') and line.split('|')[2].strip().isdigit())
        mc_n = int(mc_row.split('|')[2].strip())
        total_row = next(line for line in text.splitlines() if line.startswith('| Total | ') and 'in bug table' in line)
        tot_n = int(total_row.split('|')[2].strip())
        bug_n = int(total_row.split('|')[3].strip().split()[0])
        mut_count = text.replace(mc_row, mc_row.replace(f'| {mc_n} |', f'| {mc_n + 1} |', 1), 1)
        errors = check_findings(mut_count)
        self.assertTrue(any(f'Findings summary `model counterexample`: states {mc_n + 1}, rows give {mc_n}' in e for e in errors), errors)
        self.assertTrue(any(f'class counts sum to {tot_n + 1}, but Total states {tot_n}' in e for e in errors), errors)
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / 'TargetLedger.md'
            copy.write_text(mut_count)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main([str(copy)]), 1)
            self.assertIn(f'Findings summary `model counterexample`: states {mc_n + 1}, rows give {mc_n}', err.getvalue())

        mut_bug = text.replace(total_row, total_row.replace(f'| {bug_n} in bug table |', f'| {bug_n + 1} in bug table |', 1), 1)
        errors = check_findings(mut_bug)
        self.assertTrue(any(f"Findings summary 'Total' paper bug table: states {bug_n + 1}, expected {bug_n}" in e for e in errors), errors)

        ur_row = next(line for line in text.splitlines() if line.startswith('| `undocumented reliance` | ') and line.split('|')[2].strip().isdigit())
        mut_ur_bug = text.replace(ur_row, ur_row.replace('| no (listed separately) |', '| yes |', 1), 1)
        errors = check_findings(mut_ur_bug)
        self.assertTrue(any('paper bug table classes' in e for e in errors), errors)

        mut_names = text.replace(mc_row, mc_row.replace(', D6 (1)', '', 1), 1)
        errors = check_findings(mut_names)
        self.assertTrue(any('Findings summary `model counterexample`: names' in e and 'D6' in e for e in errors), errors)

    def test_findings_unknown_class_malformed_and_missing_column_fail(self):
        text = LEDGER.read_text()
        k5_row = next(line for line in text.splitlines() if line.startswith('| K5 '))
        self.assertIn('| none |', k5_row)

        for bad_cell, expected in [
            ('`candidate` (foo): uncounted', "unknown finding class 'candidate'"),
            ('', 'empty Findings cell'),
            ('model counterexample (1a): missing backticks', 'must start with a backticked finding class'),
            ('`model counterexample` (1a: unclosed paren', 'unclosed `(` in Findings cell'),
        ]:
            with self.subTest(bad_cell=bad_cell):
                mut = text.replace(k5_row, k5_row.replace('| none |', f'| {bad_cell} |', 1), 1)
                errors = check_findings(mut)
                self.assertTrue(any(expected in e for e in errors), errors)

        # Missing Findings column from a kernel table header must fail.
        header = '| Kernel | Source | Result | Connected | Findings | Evidence | Notes |'
        mut_missing_col = text.replace(
            header,
            '| Kernel | Source | Result | Connected | Evidence | Notes |',
            1,
        )
        errors = check_findings(mut_missing_col)
        self.assertTrue(any('kernel table is missing a `Findings` column' in e for e in errors), errors)


if __name__ == '__main__':
    unittest.main()
