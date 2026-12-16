#!/usr/bin/env python3
"""Unit tests and RED mutation checks for `tutorial_04_08_interp/compare.py`.

Runs the real Lean VeriTile interpreter (`VeriTile.Interp`) and distributed S4
explorer (`VeriTile.Dist.Explore`) via `runner.lean` once for the test suite,
verifies full agreement on all 6 `tutorial-04-08` cases, and executes explicit
RED mutation checks proving that deliberate discrepancies in T04, T08, and S4
exploration reports are detected and classified.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCRIPTS = ROOT / 'scripts'
for p in (str(SCRIPTS), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gpurun import run as gpurun_run  # noqa: E402
from interp import compare as interp_compare  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import compare  # noqa: E402


class Tutorial0408InterpCompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = gpurun_run.load_batch(compare.BATCH_DIR)
        cls.payload = compare.build_lean_payload(cls.batch, sample_count=4)
        cls.lean_data = compare.run_lean_interpreter(cls.payload)

    def test_payload_matches_all_six_batch_cases(self):
        self.assertEqual([c['id'] for c in self.payload['t04']],
                         ['tutorial04/normal', 'tutorial04/boundary', 'tutorial04/special'])
        self.assertEqual([c['id'] for c in self.payload['t08']],
                         ['tutorial08/normal', 'tutorial08/boundary', 'tutorial08/special'])

    def test_live_lean_comparison_passes_and_records_exact_limits(self):
        report = compare.compare_results(self.batch, self.lean_data)
        self.assertTrue(report['passed'], msg=json.dumps(report, indent=2))
        by_id = {t['id']: t for t in report['tests']}
        for tid in ('tutorial04/normal', 'tutorial04/boundary', 'tutorial04/special'):
            entry = by_id[tid]
            self.assertTrue(entry['agreement'])
            self.assertTrue(entry['exhaustive_full_cta_probe']['truncated'])
            self.assertEqual(entry['exhaustive_delivery_only_combine']['complete_schedules'], 2520)
            self.assertEqual(entry['exhaustive_delivery_only_combine']['distinct_finals'], 1)
            self.assertTrue(entry['cta_first_unquiet_vs_quiet']['unquiet_all_ctas_done'])
            self.assertEqual(entry['cta_first_unquiet_vs_quiet']['unquiet_pending_transfers'], 8)
            self.assertFalse(entry['cta_first_unquiet_vs_quiet']['quiet_all_ctas_done'])
            self.assertEqual(entry['cta_first_unquiet_vs_quiet']['quiet_pending_transfers'], 8)
            self.assertTrue(entry['s4_unquiet_summary']['unpacked_h4_matches_row_packed'])
            for out_rec in entry['outputs'].values():
                self.assertTrue(out_rec['exact_sha256_match'])
        for tid in ('tutorial08/normal', 'tutorial08/boundary', 'tutorial08/special'):
            entry = by_id[tid]
            self.assertTrue(entry['agreement'])
            self.assertFalse(entry['k19_admits']['source_rounded'])
            self.assertFalse(entry['k19_admits']['fpvalue_fp32'])
            self.assertFalse(entry['k19_admits']['fpvalue_bf16'])
            self.assertTrue(entry['union_modes_equal_python_allowed_set'])
            self.assertEqual(entry['s4_handoff_cleared']['complete_schedules'], 6)
            self.assertFalse(entry['s4_handoff_cleared']['truncated'])
            self.assertTrue(entry['s4_handoff_stale_ready']['observed_stale_sentinel'])
        self.assertTrue(by_id['tutorial08/normal']['bf16_storage_strict_subset_of_python'])
        self.assertTrue(by_id['tutorial08/boundary']['bf16_storage_strict_subset_of_python'])
        self.assertFalse(by_id['tutorial08/special']['bf16_storage_strict_subset_of_python'])

        with tempfile.TemporaryDirectory() as tmp:
            lean_file = Path(tmp) / 'lean.json'
            lean_file.write_text(json.dumps(self.lean_data))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = compare.main(['--lean-output', str(lean_file)])
            self.assertEqual(rc, 0)
            self.assertIn('passed=True', buf.getvalue())

    def test_red_mutation_t04_bf16_and_gather_index_detected(self):
        mutated = copy.deepcopy(self.lean_data)
        # Flip 1 BF16 word in tutorial04/normal rank 0 combined output (unquiet mode).
        mutated['t04'][0]['s4_unquiet']['combined_bits'][0][0] ^= 0x0001
        # Corrupt 1 int32 entry in tutorial04/boundary rank 1 K7 gather_index.
        mutated['t04'][1]['gather_index'][1][0] += 1

        report = compare.compare_results(self.batch, mutated)
        self.assertFalse(report['passed'])
        by_id = {t['id']: t for t in report['tests']}
        self.assertFalse(by_id['tutorial04/normal']['agreement'])
        self.assertTrue(any(m['class'] == 'semantics' and m.get('output') == 'combined'
                            for m in by_id['tutorial04/normal']['mismatches']))
        self.assertFalse(by_id['tutorial04/boundary']['agreement'])
        self.assertTrue(any(m['class'] == 'semantics' and m.get('output') == 'gather_index'
                            for m in by_id['tutorial04/boundary']['mismatches']))

        with tempfile.TemporaryDirectory() as tmp:
            lean_file = Path(tmp) / 'mutated.json'
            lean_file.write_text(json.dumps(mutated))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = compare.main(['--lean-output', str(lean_file), '--json'])
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(buf.getvalue())['passed'])

    def test_red_mutation_t04_cta_first_quiet_and_h4_check_detected(self):
        mutated = copy.deepcopy(self.lean_data)
        mutated['t04'][2]['cta_first_unquiet_vs_quiet']['quiet_all_ctas_done'] = True
        mutated['t04'][2]['s4_quiet']['unpacked_h4_matches_row_packed'] = False
        report = compare.compare_results(self.batch, mutated)
        self.assertFalse(report['passed'])
        by_id = {t['id']: t for t in report['tests']}
        modes = {m['mode'] for m in by_id['tutorial04/special']['mismatches']}
        self.assertIn('cta_first_unquiet_vs_quiet', modes)
        self.assertIn('s4_quiet', modes)

    def test_red_mutation_t08_semantics_and_tolerance_detected(self):
        # 1. Corrupt rank 0 reduced BF16 cell to sentinel 0x7fcd -> semantics.
        mut_sem = copy.deepcopy(self.lean_data)
        mut_sem['t08'][0]['reduced_bf16_storage'][0][0][0] = 0x7FCD
        rep_sem = compare.compare_results(self.batch, mut_sem)
        self.assertFalse(rep_sem['passed'])
        by_id = {t['id']: t for t in rep_sem['tests']}
        self.assertFalse(by_id['tutorial08/normal']['agreement'])
        self.assertTrue(any(m['class'] == 'semantics' for m in by_id['tutorial08/normal']['mismatches']))

        # 2. Perturb one logical cell of tutorial08/normal rank 0 by ~3% (outside 1e-2 gate,
        #    inside BF16 tolerance band) -> tolerance.
        mut_tol = copy.deepcopy(self.lean_data)
        orig_bits = mut_tol['t08'][0]['reduced_bf16_storage'][0][0][0]
        val = interp_compare.decode(Tensor('bf16', (1,), struct.pack('<H', orig_bits)))[0][0]
        bumped = val + (0.03 * abs(val) + 0.04)
        bumped_bits = struct.unpack('<H', compare.batch_judge._bf16_bytes(bumped))[0]
        mut_tol['t08'][0]['reduced_bf16_storage'][0][0][0] = bumped_bits
        rep_tol = compare.compare_results(self.batch, mut_tol)
        self.assertFalse(rep_tol['passed'])
        by_id_tol = {t['id']: t for t in rep_tol['tests']}
        self.assertTrue(any(m['class'] == 'tolerance' for m in by_id_tol['tutorial08/normal']['mismatches']))

    def test_red_mutation_t08_s4_handoff_limits_detected(self):
        mutated = copy.deepcopy(self.lean_data)
        mutated['t08'][1]['s4_handoff_cleared']['truncated'] = True
        mutated['t08'][2]['s4_handoff_stale_ready']['observed_stale_sentinel'] = False
        report = compare.compare_results(self.batch, mutated)
        self.assertFalse(report['passed'])
        by_id = {t['id']: t for t in report['tests']}
        self.assertTrue(any(m['class'] == 'liveness' for m in by_id['tutorial08/boundary']['mismatches']))
        self.assertTrue(any(m['class'] == 'semantics' for m in by_id['tutorial08/special']['mismatches']))


if __name__ == '__main__':
    unittest.main()
