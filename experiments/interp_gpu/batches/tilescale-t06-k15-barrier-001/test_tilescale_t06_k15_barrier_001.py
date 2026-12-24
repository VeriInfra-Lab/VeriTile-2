"""CPU-only unit tests for `tilescale-t06-k15-barrier-001` (Refs #2587, K15)."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

ts_request = run.load_entry('harness.py::request', HERE)
H = ts_request.__globals__
ts_judge = run.load_entry('judge.py::judge', HERE)
J = ts_judge.__globals__
COMMIT = 'c' * 40
POSITIVE = 'k15_barrier/four_rounds'
PAIRED = 'k15_barrier/two_rounds'
NEGATIVE = 'k15_barrier/negative_stale_target'


def _int32(vals):
    return tensorfile.Tensor('int32', (len(vals),), struct.pack(f'<{len(vals)}i', *vals))


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def _store(tdir, key, tensor, outputs, distinct):
    digest = tensor.sha256()
    path = tdir / 'out' / key / f'{digest}.tensor'
    path.parent.mkdir(parents=True, exist_ok=True)
    tensorfile.write(path, tensor)
    outputs[key] = digest
    distinct.setdefault(key, {})
    distinct[key][digest] = distinct[key].get(digest, 0) + 1


def write_bundle(root, batch, commit, *, override=None, a8_ok=True):
    """Write a bundle whose outputs are the references; `override(test_id, rank, rep, name, t)` may replace them."""
    root = Path(root)
    _dump(root / 'env.json', {
        'gpus': [{'name': 'NVIDIA H800', 'sm': 90, 'free_memory_gib': 60.0}] * 2,
        'driver': '550.54.15', 'cuda': '12.4', 'python': '3.11.9', 'os': 'Linux', 'kernel': '6.1.0',
        'versions': {'torch': '2.5.1', 'tilelang': '0.1.6+git71e7145'}, 'env': 'tilescale',
    })
    (root / 'DONE').write_text('ok\n', encoding='utf-8')
    for test in batch['tests']:
        tdir = root / test['id']
        negative = test['launch']['variant'] in J['NEGATIVE_VARIANTS']
        refs = J['reference_outputs'](test, use_mutated=negative)
        runs, distinct = [], {}
        for rep in range(test['repeats']):
            outputs = {}
            for r in range(test['ranks']):
                for name, tensor in refs[r].items():
                    if override:
                        tensor = override(test['id'], r, rep, name, tensor)
                    _store(tdir, f'rank{r}/{name}', tensor, outputs, distinct)
                topo = tensorfile.Tensor('int32', (4,), struct.pack(
                    '<4i', r, test['ranks'], 1, H['VARIANT_CODES'][test['launch']['variant']]))
                _store(tdir, f'rank{r}/topology', topo, outputs, distinct)
            runs.append({'status': 'ok', 'exit_code': 0, 'rank_status': ['ok'] * test['ranks'], 'outputs': outputs})
        plat = platform_record(test)
        if not a8_ok:
            plat['cudaDevP2PAttrNativeAtomicSupported'] = dict.fromkeys(plat['cudaDevP2PAttrNativeAtomicSupported'], False)
        _dump(tdir / 'meta.json', {
            'status': 'ok', 'launcher': test['launcher'], 'ranks': test['ranks'], 'repeats': test['repeats'],
            'inputs': {s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True} for s in test['inputs']},
            'platform': plat, 'runs': runs, 'distinct': distinct,
        })
    _dump(root / 'manifest.json', {
        'protocol': batch['protocol'], 'mode': batch['mode'], 'batch_id': batch['batch_id'], 'request_commit': commit,
        'limits_exceeded': False, 'env_mismatch': [], 'tests': {t['id']: 'ok' for t in batch['tests']},
    })


def flags_of(test_id, use_mutated=False):
    test = next(t for t in ts_request()['tests'] if t['id'] == test_id)
    return [list(struct.unpack('<4i', v['flags'].data)) for v in J['reference_outputs'](test, use_mutated=use_mutated).values()]


class TestK15Barrier001(unittest.TestCase):
    def judge_with(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(tmp, ts_request(), COMMIT, **kwargs)
            return ts_judge(tmp, COMMIT)

    def test_batch_json_matches_request_and_schema(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, ts_request())
        self.assertIsNone(dist.check_request(batch))
        self.assertEqual({t['launch']['source_sha256'] for t in batch['tests']}, {H['SOURCE_SHA256']})

    def test_references_are_the_predicted_flag_words(self):
        self.assertEqual(flags_of(POSITIVE), [[4, 4, 4, 4]] * 2)
        self.assertEqual(flags_of(PAIRED), [[2, 2, 2, 2]] * 2)
        self.assertEqual(flags_of(NEGATIVE), [[3, 3, 3, 3]] * 2)
        self.assertEqual(flags_of(NEGATIVE, use_mutated=True), [[2, 2, 2, 2]] * 2)

    def test_k15_reference_equals_two_k16_rounds_per_target(self):
        spec = importlib.util.spec_from_file_location('k16_ref', ROOT / 'bench/tilelang/tutorials/T06/k16_non_atomic_barrier_once.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        calls = [[bank, t] for t in (1, 2, 3) for bank in (0, 2)]
        self.assertEqual(J['_source']().reference_barrier_two_bank(2, [1, 2, 3]), mod.reference_barrier_once(2, 4, calls))

    def test_check_launch_rejects_tampering(self):
        test = ts_request()['tests'][0]
        H['check_launch'](0, 2, test['launch'])
        for field, value in (('source_sha256', '0' * 64), ('variant', 'other'), ('flag_words', 2), ('targets', [1, 1]), ('spec_targets', [2, 3])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                H['check_launch'](0, 2, {**test['launch'], field: value})

    def test_verify_pinned_module_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'mod.py'
            p.write_text('x = 1\n', encoding='utf-8')
            H['verify_pinned_module'](SimpleNamespace(__file__=str(p)), sha256(p.read_bytes()).hexdigest(), 'tilelang')
            with self.assertRaises(ValueError):
                H['verify_pinned_module'](SimpleNamespace(__file__=str(p)), '0' * 64, 'tilelang')

    def test_judge_passes_agreeing_bundle(self):
        rep = self.judge_with()
        self.assertTrue(rep['passed'])
        self.assertEqual({k: v['status'] for k, v in rep['tests'].items()},
                         {POSITIVE: 'pass', PAIRED: 'pass', NEGATIVE: 'expected_mismatch'})
        self.assertIn('PASS', J['format_markdown'](rep))

    def test_judge_fails_a_disagreeing_positive_case(self):
        # Fails if the positive branch always passes (#2822 review follow-up 2).
        for tid in (POSITIVE, PAIRED):
            with self.subTest(test=tid):
                rep = self.judge_with(override=lambda t, r, rep_, n, x: _int32([1, 0, 0, 0]) if (t, r) == (tid, 1) else x)
                self.assertFalse(rep['passed'])
                self.assertEqual(rep['tests'][tid]['status'], 'mismatch')
                self.assertEqual([k for k, v in rep['tests'].items() if not v['passed']], [tid])

    def test_judge_fails_control_matching_the_prediction(self):
        rep = self.judge_with(override=lambda t, r, rep_, n, x: _int32(flags_of(NEGATIVE)[r]) if t == NEGATIVE else x)
        self.assertFalse(rep['passed'])
        self.assertEqual(rep['tests'][NEGATIVE]['status'], 'unexpected_match')

    def test_judge_fails_control_with_unpredicted_output(self):
        rep = self.judge_with(override=lambda t, r, rep_, n, x: _int32([7, 7, 7, 7]) if t == NEGATIVE else x)
        self.assertEqual(rep['tests'][NEGATIVE]['status'], 'mismatch')
        self.assertFalse(rep['passed'])

    def test_judge_fails_flaky_and_unwritten_outputs(self):
        rep = self.judge_with(override=lambda t, r, rep_, n, x: _int32([9, 9, 9, 9]) if (t, r, rep_) == (NEGATIVE, 0, 1) else x)
        self.assertEqual(rep['tests'][NEGATIVE]['status'], 'flaky_mismatch')
        sentinel = tensorfile.filled('int32', (4,), '0x80000000')
        rep = self.judge_with(override=lambda t, r, rep_, n, x: sentinel if t == POSITIVE else x)
        self.assertEqual(rep['tests'][POSITIVE]['status'], 'sentinel_untouched')

    def test_judge_fails_a8_violation(self):
        rep = self.judge_with(a8_ok=False)
        self.assertFalse(rep['passed'])
        self.assertEqual({v['status'] for v in rep['tests'].values()}, {'a8_violation'})

    def test_judge_rejects_wrong_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(tmp, ts_request(), COMMIT)
            with self.assertRaises(J['BundleError']):
                ts_judge(tmp, 'd' * 40)

    def test_cross_frontend_pair_agrees_and_disagrees(self):
        td_batch = run.load_batch(J['TRITON_DIR'])
        for td_flags, expected in (([2, 2, 2, 2], True), ([2, 2, 2, 1], False)):
            with self.subTest(td_flags=td_flags), tempfile.TemporaryDirectory() as tmp:
                ts_dir, td_dir = Path(tmp) / 'ts', Path(tmp) / 'td'
                write_bundle(ts_dir, ts_request(), COMMIT)
                for _, _, td_id, td_name in J['CROSS_FRONTEND_PAIRS']:
                    outputs, distinct = {}, {}
                    for r in range(2):
                        _store(td_dir / td_id, f'rank{r}/{td_name}', _int32(td_flags), outputs, distinct)
                    _dump(td_dir / td_id / 'meta.json', {'runs': [{'outputs': outputs}]})
                fake = {'tests': [{'id': t['id'], 'ok': True} for t in td_batch['tests']]}
                real_load_entry = run.load_entry
                with mock.patch.object(run, 'load_entry', side_effect=lambda e, d: (lambda *a: fake)
                                       if e == 'judge.py::judge_bundle' else real_load_entry(e, d)):
                    rep = ts_judge(ts_dir, COMMIT, td_dir, 'e' * 40)
                self.assertEqual(rep['passed'], expected)
                self.assertEqual([p['status'] for p in rep['cross_frontend_pairs'].values()],
                                 ['agree' if expected else 'disagree'])


if __name__ == '__main__':
    unittest.main()
