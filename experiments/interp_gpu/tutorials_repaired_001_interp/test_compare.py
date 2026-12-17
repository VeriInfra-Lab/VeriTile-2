#!/usr/bin/env python3
"""Unit tests and RED mutation checks for `tutorials_repaired_001_interp/compare.py` (#1921).

Runs the real Lean VeriTile interpreter (`VeriTile.Interp`) and distributed S4
explorer (`VeriTile.Dist.Explore`) via `runner.lean` once for the test suite,
verifies full agreement on all 6 repaired T04/T08 cases of `tutorials-repaired-001`
(`t04/fixed/{normal,boundary}`, `t08/mesh_fixed/{normal,boundary}`, and
`t08/ring_repaired/{normal,boundary}` — where `ring_reduce_scatter_repaired.py` is
our own newly written single-CTA fused ring, not the upstream form), validates
GPU-bundle cross-checking via an in-memory/temp synthetic bundle, and runs explicit
RED mutation checks proving that deliberate discrepancies in interpreter outputs,
GPU outputs, and S4 exploration reports are detected and cause exit code 1.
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
    """Materialize a minimal protocol-1 GPU bundle for the 6 T04/T08 cases from `lean_data`."""
    overrides = overrides or {}
    t04_by_id = {e['id']: e for e in lean_data['t04']}
    t08_by_id = {e['id']: e for e in lean_data['t08']}
    for test in compare.target_tests(batch):
        tid = test['id']
        tdir = Path(bundle_dir) / tid
        distinct = {}
        launch = test['launch']
        for r in range(test['ranks']):
            tensors = {'topology': compare.batch_judge._topology_tensor(test, r)}
            if launch['tutorial'] == '04':
                entry = t04_by_id[tid]
                m, n, g, topk = launch['M'], launch['N'], launch['G'], launch['topk']
                max_m = m * topk
                q = entry['s4_quiet']
                tensors['gather_index'] = compare._int_list_to_i32_tensor(entry['gather_index'][r], (max_m,))
                tensors['dispatch_splits'] = compare._int_list_to_i32_tensor(q['dispatch_splits'][r], (g + 2,))
                tensors['dispatch_buf'] = compare._u16_list_to_bf16_tensor(q['dispatch_buf_bits'][r], (2 * max_m, n))
                tensors['combined'] = compare._u16_list_to_bf16_tensor(q['combined_bits'][r], (max_m, n))
            else:
                entry = t08_by_id[tid]
                m, n = launch['M'], launch['N']
                row_rep, col_rep = launch['row_repeat'], launch['col_repeat']
                m_local = m // 2
                tensors['reduced'] = compare._expand_t08_logical(
                    entry['reduced_bf16_storage'][r][0],
                    m_local // row_rep,
                    n // col_rep,
                    row_rep,
                    col_rep,
                    m_local,
                    n,
                )
            for spec in test['outputs']:
                name = spec['name']
                key = f'rank{r}/{name}'
                items = overrides.get((tid, r, name), [(tensors[name], test['repeats'])])
                distinct[key] = {}
                for ten, count in items:
                    digest = ten.sha256()
                    out_path = tdir / 'out' / key / (digest + '.tensor')
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    tensorfile.write(out_path, ten)
                    distinct[key][digest] = count
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / 'meta.json').write_text(json.dumps({
            'id': tid,
            'status': 'ok',
            'ranks': test['ranks'],
            'repeats': test['repeats'],
            'distinct': distinct,
        }))


class TutorialsRepaired001InterpCompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = gpurun_run.load_batch(compare.BATCH_DIR)
        cls.payload = compare.build_lean_payload(cls.batch, sample_count=4, ring_sample_count=8)
        cls.lean_data = compare.run_lean_interpreter(cls.payload)

    def test_payload_selects_all_six_repaired_t04_t08_cases(self):
        self.assertEqual([c['id'] for c in self.payload['t04']],
                         ['t04/fixed/normal', 't04/fixed/boundary'])
        self.assertEqual([c['id'] for c in self.payload['t08']],
                         ['t08/mesh_fixed/normal', 't08/mesh_fixed/boundary',
                          't08/ring_repaired/normal', 't08/ring_repaired/boundary'])

    def test_live_lean_comparison_and_synthetic_gpu_bundle_pass(self):
        report = compare.compare_results(self.batch, self.lean_data)
        self.assertTrue(report['passed'], msg=json.dumps(report, indent=2))
        by_id = {t['id']: t for t in report['tests']}
        for tid in ('t04/fixed/normal', 't04/fixed/boundary'):
            entry = by_id[tid]
            self.assertEqual(entry['verdict'], 'equal')
            self.assertTrue(entry['agreement'])
            self.assertTrue(entry['exhaustive_full_cta_probe']['truncated'])
            self.assertEqual(entry['exhaustive_delivery_only_combine']['complete_schedules'], 2520)
            self.assertEqual(entry['exhaustive_delivery_only_combine']['distinct_finals'], 1)
            self.assertFalse(entry['cta_first_unquiet_vs_quiet']['quiet_all_ctas_done'])
            self.assertTrue(entry['cta_first_unquiet_vs_quiet']['unquiet_all_ctas_done'])
            self.assertEqual(entry['cta_first_unquiet_vs_quiet']['quiet_pending_transfers'], 8)
            self.assertTrue(entry['s4_quiet_summary']['unpacked_h4_matches_row_packed'])
            for out_rec in entry['outputs'].values():
                self.assertEqual(out_rec['set_relation'], 'equal')
        for tid in ('t08/mesh_fixed/normal', 't08/mesh_fixed/boundary',
                    't08/ring_repaired/normal', 't08/ring_repaired/boundary'):
            entry = by_id[tid]
            self.assertEqual(entry['verdict'], 'subset')
            self.assertTrue(entry['agreement'])
            self.assertTrue(entry['bf16_storage_strict_subset_of_judge'])
            self.assertTrue(entry['union_modes_equal_judge_allowed_set'])
            self.assertEqual(entry['s4_handoff_cleared']['complete_schedules'], 6)
            self.assertFalse(entry['s4_handoff_cleared']['truncated'])
            self.assertTrue(entry['s4_handoff_stale_ready']['observed_stale_sentinel'])
            for out_rec in entry['outputs'].values():
                self.assertEqual(out_rec['bf16_storage_relation_vs_judge'], 'subset')
                self.assertEqual(out_rec['union_relation_vs_judge'], 'equal')
        for tid in ('t08/ring_repaired/normal', 't08/ring_repaired/boundary'):
            ring2 = by_id[tid]['s4_ring2']
            self.assertTrue(ring2['exhaustive_fuel8_truncated'])
            self.assertEqual(ring2['sampled_complete'], 8)
            self.assertEqual(ring2['sampled_stuck'], 0)
            self.assertEqual(ring2['sampled_cutoff'], 0)
            self.assertEqual(ring2['distinct_finals'], 1)
            self.assertTrue(ring2['all_finals_match_bf16_k21'])
            self.assertTrue(ring2['stale_red_flag_observed_sentinel'])

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _write_synthetic_gpu_bundle(bundle, self.batch, self.lean_data)
            lean_file = Path(tmp) / 'lean.json'
            lean_file.write_text(json.dumps(self.lean_data))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = compare.main(['--lean-output', str(lean_file), '--gpu-bundle', str(bundle)])
            self.assertEqual(rc, 0)
            self.assertIn('passed=True, gpu_checked=True', buf.getvalue())

    def test_red_mutation_t04_quiet_output_and_cta_probe_detected(self):
        mutated = copy.deepcopy(self.lean_data)
        mutated['t04'][0]['s4_quiet']['combined_bits'][0][0] ^= 0x0001
        mutated['t04'][1]['cta_first_unquiet_vs_quiet']['quiet_all_ctas_done'] = True

        report = compare.compare_results(self.batch, mutated)
        self.assertFalse(report['passed'])
        by_id = {t['id']: t for t in report['tests']}
        self.assertFalse(by_id['t04/fixed/normal']['agreement'])
        self.assertTrue(by_id['t04/fixed/normal']['verdict'].startswith('mismatch:'))
        self.assertTrue(any(m['class'] == 'semantics' and m.get('output') == 'combined'
                            for m in by_id['t04/fixed/normal']['mismatches']))
        self.assertFalse(by_id['t04/fixed/boundary']['agreement'])
        self.assertTrue(any(m['mode'] == 'cta_first_unquiet_vs_quiet'
                            for m in by_id['t04/fixed/boundary']['mismatches']))

        with tempfile.TemporaryDirectory() as tmp:
            lean_file = Path(tmp) / 'mut.json'
            lean_file.write_text(json.dumps(mutated))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = compare.main(['--lean-output', str(lean_file), '--json'])
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(buf.getvalue())['passed'])

    def test_red_mutation_t08_semantics_tolerance_and_ring2_detected(self):
        # 1. Corrupt rank 0 reduced BF16 cell of t08/mesh_fixed/normal to sentinel 0x7fcd -> semantics.
        mut_sem = copy.deepcopy(self.lean_data)
        mut_sem['t08'][0]['reduced_bf16_storage'][0][0][0] = 0x7FCD
        rep_sem = compare.compare_results(self.batch, mut_sem)
        self.assertFalse(rep_sem['passed'])
        by_id = {t['id']: t for t in rep_sem['tests']}
        self.assertTrue(any(m['class'] == 'semantics' for m in by_id['t08/mesh_fixed/normal']['mismatches']))

        # 2. Perturb one logical cell of t08/mesh_fixed/boundary by ~3% -> tolerance.
        mut_tol = copy.deepcopy(self.lean_data)
        orig_bits = mut_tol['t08'][1]['reduced_bf16_storage'][0][0][0]
        val = interp_compare.decode(Tensor('bf16', (1,), struct.pack('<H', orig_bits)))[0][0]
        bumped = val + (0.03 * abs(val) + 0.04)
        bumped_bits = struct.unpack('<H', compare.batch_judge._bf16_bytes(bumped))[0]
        mut_tol['t08'][1]['reduced_bf16_storage'][0][0][0] = bumped_bits
        rep_tol = compare.compare_results(self.batch, mut_tol)
        self.assertFalse(rep_tol['passed'])
        by_id_tol = {t['id']: t for t in rep_tol['tests']}
        self.assertTrue(any(m['class'] == 'tolerance' for m in by_id_tol['t08/mesh_fixed/boundary']['mismatches']))

        # 3. Corrupt 2-rank fused ring S4 check on t08/ring_repaired/{normal,boundary}.
        mut_ring = copy.deepcopy(self.lean_data)
        mut_ring['t08'][2]['s4_ring2']['expected_out0_bits'] ^= 0x0001
        mut_ring['t08'][3]['s4_ring2']['stale_red_flag_observed_sentinel'] = False
        rep_ring = compare.compare_results(self.batch, mut_ring)
        self.assertFalse(rep_ring['passed'])
        by_id_ring = {t['id']: t for t in rep_ring['tests']}
        self.assertTrue(any(m['mode'] == 's4_ring2' for m in by_id_ring['t08/ring_repaired/normal']['mismatches']))
        self.assertTrue(any(m['mode'] == 's4_ring2' for m in by_id_ring['t08/ring_repaired/boundary']['mismatches']))

    def test_red_mutation_gpu_bundle_output_and_flaky_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Perturb 1 BF16 word in GPU output for t08/ring_repaired/normal rank 0 and mark t04 flaky.
            ring_test = next(t for t in self.batch['tests'] if t['id'] == 't08/ring_repaired/normal')
            ring_launch = ring_test['launch']
            ring_ok = compare._expand_t08_logical(
                self.lean_data['t08'][2]['reduced_bf16_storage'][0][0],
                (ring_launch['M'] // 2) // ring_launch['row_repeat'],
                ring_launch['N'] // ring_launch['col_repeat'],
                ring_launch['row_repeat'],
                ring_launch['col_repeat'],
                ring_launch['M'] // 2,
                ring_launch['N'],
            )
            bad_bytes = bytearray(ring_ok.data)
            bad_bytes[0:2] = struct.pack('<H', 0x7FCD)
            ring_bad = Tensor('bf16', ring_ok.shape, bytes(bad_bytes))

            t04_ok = compare._int_list_to_i32_tensor(self.lean_data['t04'][0]['gather_index'][0], (16,))
            t04_alt = compare._int_list_to_i32_tensor(
                [self.lean_data['t04'][0]['gather_index'][0][0] + 1] + self.lean_data['t04'][0]['gather_index'][0][1:],
                (16,),
            )

            bundle = Path(tmp) / 'bad_bundle'
            _write_synthetic_gpu_bundle(
                bundle,
                self.batch,
                self.lean_data,
                overrides={
                    ('t08/ring_repaired/normal', 0, 'reduced'): [(ring_bad, 3)],
                    ('t04/fixed/normal', 0, 'gather_index'): [(t04_ok, 2), (t04_alt, 1)],
                },
            )
            lean_file = Path(tmp) / 'lean.json'
            lean_file.write_text(json.dumps(self.lean_data))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = compare.main(['--lean-output', str(lean_file), '--gpu-bundle', str(bundle), '--json'])
            self.assertEqual(rc, 1)
            rep = json.loads(buf.getvalue())
            self.assertFalse(rep['passed'])
            by_id = {t['id']: t for t in rep['tests']}
            self.assertTrue(any(m['class'] == 'flaky' for m in by_id['t04/fixed/normal']['mismatches']))
            self.assertTrue(any(m['class'] == 'semantics' for m in by_id['t08/ring_repaired/normal']['mismatches']))


if __name__ == '__main__':
    unittest.main()
