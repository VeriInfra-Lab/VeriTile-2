"""CPU-only unit tests for `tilescale-t06-k12-p2p-002` (Refs #2587, K12)."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import compare as interp_compare, tensorfile

ts_request = run.load_entry('harness.py::request', HERE)
H = ts_request.__globals__
ts_judge = run.load_entry('judge.py::judge', HERE)
J = ts_judge.__globals__
COMMIT = 'c' * 40
REFUSED = 'k12_p2p/logical_nodes_wide'
SWEEP = ['k12_p2p/sweep_m32_n256', 'k12_p2p/sweep_m32_n512', 'k12_p2p/sweep_m32_n768', 'k12_p2p/sweep_m48_n512']
OTHER = 'tvm.error.InternalError: something else'
PAIRED = 'k12_p2p/logical_nodes'
NEGATIVE = 'k12_p2p/negative_offset_self'


def _perturb(t):
    """Flip the low mantissa bit of the first element."""
    return tensorfile.Tensor(t.dtype, t.shape, bytes([t.data[0] ^ 1]) + t.data[1:])


def _test(test_id):
    return next(t for t in ts_request()['tests'] if t['id'] == test_id)


def _values(t):
    head = tensorfile.Tensor(t.dtype, (4,), t.data[:8])
    return list(interp_compare.decode(head)[0])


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


def write_refusal(tdir, test, refusal):
    """A `compile_error` record like `-001`'s wide case, one traceback per rank.

    `refusal`: 'refused' (the pinned message on every rank), 'other_message' (another message on every rank),
    'mixed' (rank 1 prints another message) or 'one_rank' (rank 1 ends ok)."""
    expected = test['expected_refusal']
    messages = {'other_message': [OTHER, OTHER], 'mixed': [expected, OTHER]}.get(refusal, [expected, expected])
    ranks = ['compile_error'] * test['ranks'] if refusal != 'one_rank' else ['compile_error', 'ok']
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / 'stderr.log').write_text(''.join(f'Traceback (most recent call last):\n{m}\n' for m in messages), encoding='utf-8')
    plat = platform_record(test)
    plat['nvshmem_transport'] = None
    _dump(tdir / 'meta.json', {
        'status': 'compile_error', 'launcher': test['launcher'], 'ranks': test['ranks'], 'repeats': test['repeats'],
        'inputs': {s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True} for s in test['inputs']},
        'platform': plat, 'distinct': {},
        'runs': [{'status': 'compile_error', 'exit_code': 1, 'rank_status': ranks, 'outputs': {}}],
    })


def write_compiled(tdir, test):
    """A compile-only sweep case that compiled: each rank wrote only its topology, with code 3."""
    runs, distinct = [], {}
    for _ in range(test['repeats']):
        outputs = {}
        for r in range(test['ranks']):
            topo = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, test['ranks'], 1, H['COMPILE_ONLY_CODE']))
            _store(tdir, f'rank{r}/topology', topo, outputs, distinct)
        runs.append({'status': 'ok', 'exit_code': 0, 'rank_status': ['ok'] * test['ranks'], 'outputs': outputs})
    _dump(tdir / 'meta.json', {
        'status': 'ok', 'launcher': test['launcher'], 'ranks': test['ranks'], 'repeats': test['repeats'],
        'inputs': {s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True} for s in test['inputs']},
        'platform': platform_record(test), 'runs': runs, 'distinct': distinct,
    })


def write_bundle(root, batch, commit, *, override=None, a8_ok=True, refusal='refused', sweep='compiled'):
    """Write a bundle whose outputs are the references; `override(test_id, rank, rep, name, t)` may replace them.

    The wide case is refused as predicted unless `refusal` is 'compiled' (it runs and matches the reference).
    Each sweep case compiles unless `sweep` (one mode, or a dict by test id) names a `write_refusal` mode."""
    root = Path(root)
    _dump(root / 'env.json', {
        'gpus': [{'name': 'NVIDIA H800', 'sm': 90, 'free_memory_gib': 60.0}] * 2,
        'driver': '550.54.15', 'cuda': '12.4', 'python': '3.11.9', 'os': 'Linux', 'kernel': '6.1.0',
        'versions': {'torch': '2.5.1', 'tilelang': '0.1.6+git71e7145'}, 'env': 'tilescale',
    })
    (root / 'DONE').write_text('ok\n', encoding='utf-8')
    status = {}
    for test in batch['tests']:
        tdir = root / test['id']
        status[test['id']] = 'ok'
        mode = (sweep.get(test['id'], 'compiled') if isinstance(sweep, dict) else sweep) if test.get('prediction') == 'record' else refusal
        if test.get('prediction') == 'record' and mode == 'compiled':
            write_compiled(tdir, test)
            continue
        if test.get('expected_refusal') and mode != 'compiled':
            write_refusal(tdir, test, mode)
            status[test['id']] = 'compile_error'
            continue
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
        'limits_exceeded': False, 'env_mismatch': [], 'tests': status,
    })


class TestK12P2P002(unittest.TestCase):
    def judge_with(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(tmp, ts_request(), COMMIT, **kwargs)
            return ts_judge(tmp, COMMIT)

    def test_batch_json_matches_request_and_schema(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, ts_request())
        self.assertIsNone(dist.check_request(batch))
        self.assertEqual({t['launch']['source_sha256'] for t in batch['tests']}, {H['SOURCE_SHA256']})

    def test_references_put_the_peer_slice_and_keep_the_own_slice(self):
        test = _test(PAIRED)
        spec = test['inputs'][0]
        x = J['gen_inputs'].generate(spec['dtype'], spec['shape'], spec['gen'])
        flat = struct.unpack(f'<{len(x.data)}b', x.data)
        rows, n = spec['shape'][1], spec['shape'][2]
        m = rows // 2
        ref = J['reference_outputs'](test)
        mut = J['reference_outputs'](_test(NEGATIVE), use_mutated=True)
        for r in range(2):
            out = list(interp_compare.decode(ref[r]['output'])[0])
            peer = 1 - r
            # Rank `peer` (node `peer`) sends its input slice for node r into slice `peer` of rank r.
            self.assertEqual(out[peer * m * n:(peer + 1) * m * n], [float(v) for v in flat[(peer * rows + r * m) * n:(peer * rows + (r + 1) * m) * n]])
            self.assertEqual(set(out[r * m * n:(r + 1) * m * n]), {992.0})
            own = list(interp_compare.decode(mut[r]['output'])[0])
            self.assertEqual(own[r * m * n:(r + 1) * m * n], [float(v) for v in flat[(r * rows + r * m) * n:(r * rows + (r + 1) * m) * n]])
            self.assertEqual(set(own[peer * m * n:(peer + 1) * m * n]), {992.0})
        self.assertEqual(J['reference_outputs'](_test(NEGATIVE))[0]['output'].data, ref[0]['output'].data)

    def test_source_reference_refuses_a_bad_world(self):
        with self.assertRaises(ValueError):
            J['_source']().reference_inter_node_p2p([[[1]]] * 3, [[[0]]] * 3, 2)

    def test_check_launch_rejects_tampering(self):
        test = ts_request()['tests'][0]
        H['check_launch'](0, 2, test['launch'])
        for field, value in (('source_sha256', '0' * 64), ('variant', 'other'), ('offset', 1), ('local_world_size', 2), ('output_init', 0.0)):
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
                         {REFUSED: 'expected_refusal', PAIRED: 'pass', NEGATIVE: 'expected_mismatch',
                          **dict.fromkeys(SWEEP, 'compiled')})
        markdown = J['format_markdown'](rep)
        self.assertIn('PASS', markdown)
        self.assertEqual(markdown.count('`RECORD`'), len(SWEEP))

    def test_judge_fails_a_disagreeing_positive_case(self):
        # Fails if the positive branch always passes (#2822 review follow-up 2).
        for tid in (PAIRED,):
            with self.subTest(test=tid):
                rep = self.judge_with(override=lambda t, r, rep_, n, x: _perturb(x) if (t, r, n) == (tid, 1, 'output') else x)
                self.assertFalse(rep['passed'])
                self.assertEqual(rep['tests'][tid]['status'], 'mismatch')
                self.assertEqual([k for k, v in rep['tests'].items() if not v['passed']], [tid])

    def test_judge_fails_control_matching_the_prediction(self):
        rep = self.judge_with(override=lambda t, r, rep_, n, x: J['reference_outputs'](_test(NEGATIVE))[r][n] if t == NEGATIVE else x)
        self.assertFalse(rep['passed'])
        self.assertEqual(rep['tests'][NEGATIVE]['status'], 'unexpected_match')

    def test_judge_fails_control_with_unpredicted_output(self):
        rep = self.judge_with(override=lambda t, r, rep_, n, x: _perturb(x) if (t, n) == (NEGATIVE, 'output') else x)
        self.assertEqual(rep['tests'][NEGATIVE]['status'], 'mismatch')
        self.assertFalse(rep['passed'])

    def test_judge_fails_flaky_and_unwritten_outputs(self):
        rep = self.judge_with(override=lambda t, r, rep_, n, x: _perturb(x) if (t, r, rep_, n) == (NEGATIVE, 0, 1, 'output') else x)
        self.assertEqual(rep['tests'][NEGATIVE]['status'], 'flaky_mismatch')
        rep = self.judge_with(override=lambda t, r, rep_, n, x: tensorfile.filled(x.dtype, x.shape, '0x7fcd')
                              if (t, n) == (PAIRED, 'output') else x)
        self.assertEqual(rep['tests'][PAIRED]['status'], 'sentinel_untouched')

    def test_judge_fails_a8_violation(self):
        rep = self.judge_with(a8_ok=False)
        self.assertFalse(rep['passed'])
        self.assertEqual({k: v['status'] for k, v in rep['tests'].items() if k in (PAIRED, NEGATIVE)}, {PAIRED: 'a8_violation', NEGATIVE: 'a8_violation'})

    def test_wide_case_is_an_expected_refusal_with_the_001_message(self):
        test = _test(REFUSED)
        self.assertEqual(test['expected_refusal'], "tvm.error.InternalError: Can't fetch the lanes of a scalable vector at a compile time.")
        self.assertEqual((test['launch']['M_per_rank'], test['launch']['N']), (32, 1024))
        self.assertEqual([t['id'] for t in ts_request()['tests'] if t.get('expected_refusal')], [REFUSED, *SWEEP])
        self.assertNotIn('prediction', test)

    def test_sweep_cases_are_compile_only_records(self):
        cases = [_test(tid) for tid in SWEEP]
        self.assertEqual([(t['launch']['M_per_rank'], t['launch']['N']) for t in cases], [(32, 256), (32, 512), (32, 768), (48, 512)])
        self.assertEqual({t['launch']['M_per_rank'] * t['launch']['N'] for t in cases} & {16384, 24576}, {16384, 24576})
        for t in cases:
            self.assertEqual((t['prediction'], t['launch']['compile_only'], t['repeats']), ('record', True, 1))
            self.assertEqual([o['name'] for o in t['outputs']], ['topology'])
            H['check_launch'](0, 2, t['launch'])
        with self.assertRaises(ValueError):
            H['check_launch'](0, 2, {**_test(NEGATIVE)['launch'], 'compile_only': True})

    def test_sweep_refusals_are_recorded_and_keep_the_batch_passing(self):
        rep = self.judge_with(sweep='refused')
        self.assertTrue(rep['passed'])
        self.assertEqual({tid: rep['tests'][tid]['status'] for tid in SWEEP}, dict.fromkeys(SWEEP, 'expected_refusal'))
        rep = self.judge_with(sweep={SWEEP[0]: 'compiled', SWEEP[2]: 'refused'})
        self.assertTrue(rep['passed'])

    def test_judge_fails_a_sweep_case_refused_with_another_message(self):
        for mode in ('other_message', 'mixed', 'one_rank'):
            with self.subTest(mode=mode):
                rep = self.judge_with(sweep={SWEEP[1]: mode})
                self.assertFalse(rep['passed'])
                self.assertEqual([k for k, v in rep['tests'].items() if not v['passed']], [SWEEP[1]])
                self.assertEqual(rep['tests'][SWEEP[1]]['status'], 'other_compile_error')

    def test_judge_fails_a_wide_case_that_compiles_or_is_refused_otherwise(self):
        # Fails if the refusal branch always passes.
        for refusal, status in (('compiled', 'unexpected_compile'), ('other_message', 'other_compile_error'),
                                ('mixed', 'other_compile_error'),
                                ('one_rank', 'other_compile_error')):
            with self.subTest(refusal=refusal):
                rep = self.judge_with(refusal=refusal)
                self.assertFalse(rep['passed'])
                self.assertEqual([k for k, v in rep['tests'].items() if not v['passed']], [REFUSED])
                self.assertEqual(rep['tests'][REFUSED]['status'], status)

    def test_judge_rejects_wrong_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(tmp, ts_request(), COMMIT)
            with self.assertRaises(J['BundleError']):
                ts_judge(tmp, 'd' * 40)

if __name__ == '__main__':
    unittest.main()
