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
from interp import compare as interp_compare, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import compare  # noqa: E402


def _write_synthetic_gpu_bundle(bundle_dir, batch, lean_data, overrides=None):
    """Write a minimal valid GPU result bundle matching `lean_data` (with optional overrides)."""
    overrides = overrides or {}
    t04_by_id = {e['id']: e for e in lean_data['t04']}
    t08_by_id = {e['id']: e for e in lean_data['t08']}
    for test in batch['tests']:
        tid = test['id']
        launch = test['launch']
        tdir = Path(bundle_dir) / tid
        distinct = {}
        for r in range(test['ranks']):
            tensors = {'topology': compare.batch_judge._topology_tensor(test, r)}
            if launch['tutorial'] == '04':
                entry = t04_by_id[tid]
                m, n, g, topk = launch['M'], launch['N'], launch['G'], launch['topk']
                max_m = m * topk
                mode = entry['s4_unquiet']
                tensors.update({
                    'gather_index': compare._int_list_to_i32_tensor(entry['gather_index'][r], (max_m,)),
                    'dispatch_splits': compare._int_list_to_i32_tensor(mode['dispatch_splits'][r], (g + 2,)),
                    'dispatch_buf': compare._u16_list_to_bf16_tensor(mode['dispatch_buf_bits'][r], (2 * max_m, n)),
                    'combined': compare._u16_list_to_bf16_tensor(mode['combined_bits'][r], (max_m, n)),
                })
            else:
                entry = t08_by_id[tid]
                m_local = launch['M'] // 2
                rows_logical = m_local // launch['row_repeat']
                cols_logical = launch['N'] // launch['col_repeat']
                bits = entry['reduced_bf16_storage'][r][0]
                if tid == 'tutorial08/special':
                    # Mirror H800's 0x7FFF NaN payload on all-NaN tutorial08/special.
                    bits = [0x7FFF] * len(bits)
                tensors['reduced'] = compare._expand_t08_logical(
                    bits, rows_logical, cols_logical,
                    launch['row_repeat'], launch['col_repeat'], m_local, launch['N'],
                )
            for spec in test['outputs']:
                name = spec['name']
                ten = overrides.get((tid, r, name), tensors[name])
                key = f'rank{r}/{name}'
                digest = ten.sha256()
                out_path = tdir / 'out' / key / (digest + '.tensor')
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(out_path, ten)
                distinct[key] = {digest: test['repeats']}
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / 'meta.json').write_text(json.dumps({'status': 'ok', 'distinct': distinct}))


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
            self.assertEqual(entry['status'], 'agree')
            self.assertTrue(entry['agreement'])
            self.assertFalse(entry['nan_only'])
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
                self.assertEqual(out_rec['status'], 'agree')
        for tid in ('tutorial08/normal', 'tutorial08/boundary', 'tutorial08/special'):
            entry = by_id[tid]
            if tid == 'tutorial08/special':
                self.assertEqual(entry['status'], 'nan_only')
                self.assertFalse(entry['agreement'])
                self.assertTrue(entry['nan_only'])
                self.assertEqual(entry['mismatches'], [])
            else:
                self.assertEqual(entry['status'], 'agree')
                self.assertTrue(entry['agreement'])
                self.assertFalse(entry['nan_only'])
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
            rendered = buf.getvalue()
            self.assertIn('passed=True', rendered)
            self.assertIn('| `tutorial08/special` | T08 | nan_only |', rendered)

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
        self.assertEqual(by_id['tutorial08/special']['status'], 'mismatch')

    def test_gpu_bundle_cross_check_and_red_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lean_file = tmp_path / 'lean.json'
            lean_file.write_text(json.dumps(self.lean_data))

            # 1. Clean GPU bundle (with 0x7FFF NaN payload on tutorial08/special) passes,
            #    while reporting tutorial08/special as `nan_only`.
            ok_bundle = tmp_path / 'gpu_ok'
            _write_synthetic_gpu_bundle(ok_bundle, self.batch, self.lean_data)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = compare.main(['--lean-output', str(lean_file), '--gpu-bundle', str(ok_bundle), '--json'])
            self.assertEqual(rc, 0)
            rep_ok = json.loads(buf.getvalue())
            self.assertTrue(rep_ok['passed'])
            ok_by_id = {t['id']: t for t in rep_ok['tests']}
            self.assertEqual(ok_by_id['tutorial08/special']['status'], 'nan_only')
            self.assertFalse(ok_by_id['tutorial08/special']['agreement'])
            spec_v = ok_by_id['tutorial08/special']['outputs']['reduced_bf16_storage/rank0/reduced']['variants'][0]
            self.assertFalse(spec_v['gpu_exact_sha256_match'])
            self.assertTrue(spec_v['gpu_compare_passed'])

            # 2. Perturbing a GPU output on T04 and T08 must enter `mismatches` and exit 1.
            t04_test = next(t for t in self.batch['tests'] if t['id'] == 'tutorial04/normal')
            t04_bits = list(self.lean_data['t04'][0]['s4_unquiet']['combined_bits'][0])
            t04_bits[0] ^= 0x0001
            bad_t04 = compare._u16_list_to_bf16_tensor(
                t04_bits, (t04_test['launch']['M'] * t04_test['launch']['topk'], t04_test['launch']['N']),
            )

            t08_bits = list(self.lean_data['t08'][0]['reduced_bf16_storage'][0][0])
            t08_bits[0] ^= 0x0001
            bad_t08 = compare._expand_t08_logical(t08_bits, 4, 8, 32, 64, 128, 512)

            bad_special_bits = [0x3F80] + [0x7FFF] * (4 * 8 - 1)  # 1.0 instead of NaN
            bad_special = compare._expand_t08_logical(bad_special_bits, 4, 8, 32, 64, 128, 512)

            bad_bundle = tmp_path / 'gpu_bad'
            _write_synthetic_gpu_bundle(
                bad_bundle, self.batch, self.lean_data,
                overrides={
                    ('tutorial04/normal', 0, 'combined'): bad_t04,
                    ('tutorial08/normal', 0, 'reduced'): bad_t08,
                    ('tutorial08/special', 0, 'reduced'): bad_special,
                },
            )
            buf_bad = io.StringIO()
            with contextlib.redirect_stdout(buf_bad):
                rc_bad = compare.main(['--lean-output', str(lean_file), '--gpu-bundle', str(bad_bundle), '--json'])
            self.assertEqual(rc_bad, 1)
            rep_bad = json.loads(buf_bad.getvalue())
            self.assertFalse(rep_bad['passed'])
            bad_by_id = {t['id']: t for t in rep_bad['tests']}
            for tid in ('tutorial04/normal', 'tutorial08/normal', 'tutorial08/special'):
                self.assertEqual(bad_by_id[tid]['status'], 'mismatch')
                self.assertFalse(bad_by_id[tid]['agreement'])
                self.assertTrue(any(m.get('source') == 'gpu_bundle' for m in bad_by_id[tid]['mismatches']), tid)


if __name__ == '__main__':
    unittest.main()
