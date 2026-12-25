"""CPU-only unit tests for `tilescale-t05-ring-reduce-001` (Refs #2587, K10)."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
TRITON_DIR = HERE.parent / 'dist-tutorials-002'
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import gen_inputs, tensorfile

ts_request = run.load_entry('harness.py::request', HERE)
verify_pinned_module = ts_request.__globals__['verify_pinned_module']
ts_judge = run.load_entry('judge.py::judge', HERE)
ts_ref = ts_judge.__globals__['reference_outputs']
ts_markdown = ts_judge.__globals__['format_markdown']
BundleError = ts_judge.__globals__['BundleError']

K10_SOURCE_PATH = ROOT / 'bench/tilelang/tutorials/T05/k10_ring_reduce.py'
COMMIT_TS = 'a' * 40
COMMIT_TD = 'b' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def _corrupt_bf16(tensor, marker=0x4280):
    n = tensorfile.count(tensor.shape)
    bits = list(struct.unpack(f'<{n}H', tensor.data))
    bits[0] = marker if bits[0] != marker else (marker ^ 0x8000)
    return tensorfile.Tensor('bf16', tensor.shape, struct.pack(f'<{n}H', *bits))


def _topo_tensor(rank, ranks, variant_code=1):
    return tensorfile.Tensor('int32', (4,), struct.pack('<4i', rank, ranks, 1, variant_code))


def _write_ts_bundle(
    root,
    batch,
    commit,
    *,
    overrides=None,
    a8_ok=True,
    flaky_test=None,
):
    overrides = overrides or {}
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    _dump(root / 'env.json', {
        'gpus': [{'name': 'NVIDIA H800', 'sm': 90, 'free_memory_gib': 60.0}] * 2,
        'driver': '550.54.15',
        'cuda': '12.4',
        'python': '3.11.9',
        'os': 'Linux',
        'kernel': '6.1.0',
        'versions': {'torch': '2.5.1', 'tilelang': '0.1.6+git71e7145'},
        'env': 'tilescale',
    })
    (root / 'DONE').write_text('ok\n', encoding='utf-8')

    manifest_tests = {}
    for test in batch['tests']:
        tid = test['id']
        manifest_tests[tid] = 'ok'
        tdir = root / tid
        variant = test['launch']['variant']
        is_neg = variant == 'single_split'
        vcode = 2 if is_neg else 1
        base_refs = ts_ref(test, use_mutated=is_neg)

        runs = []
        distinct = {}
        for rep in range(test['repeats']):
            outputs_map = {}
            for r in range(test['ranks']):
                if tid in overrides:
                    t = overrides[tid](r, rep, base_refs[r]['reduced'])
                elif flaky_test == tid and rep == 1 and r == 0:
                    t = _corrupt_bf16(base_refs[r]['reduced'], marker=0x4300)
                else:
                    t = base_refs[r]['reduced']
                key = f'rank{r}/reduced'
                d = t.sha256()
                tpath = tdir / 'out' / key / f'{d}.tensor'
                tpath.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(tpath, t)
                outputs_map[key] = d
                distinct.setdefault(key, {})
                distinct[key][d] = distinct[key].get(d, 0) + 1

                topo = _topo_tensor(r, test['ranks'], variant_code=vcode)
                tkey = f'rank{r}/topology'
                td = topo.sha256()
                tpp = tdir / 'out' / tkey / f'{td}.tensor'
                tpp.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(tpp, topo)
                outputs_map[tkey] = td
                distinct.setdefault(tkey, {})
                distinct[tkey][td] = distinct[tkey].get(td, 0) + 1

            runs.append({
                'status': 'ok',
                'exit_code': 0,
                'rank_status': ['ok'] * test['ranks'],
                'outputs': outputs_map,
            })

        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        plat = platform_record(test)
        if not a8_ok:
            plat['cudaDevP2PAttrNativeAtomicSupported'] = {
                k: False for k in plat['cudaDevP2PAttrNativeAtomicSupported']
            }
        _dump(tdir / 'meta.json', {
            'status': 'ok',
            'launcher': test['launcher'],
            'ranks': test['ranks'],
            'repeats': test['repeats'],
            'inputs': inputs_meta,
            'platform': plat,
            'runs': runs,
            'distinct': distinct,
        })

    _dump(root / 'manifest.json', {
        'protocol': batch['protocol'],
        'mode': batch['mode'],
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'limits_exceeded': False,
        'env_mismatch': [],
        'tests': manifest_tests,
    })


def _write_triton_t05_bundle(root, td_batch, commit, *, override_t05=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    _dump(root / 'env.json', {
        'gpus': [{'name': 'NVIDIA H800', 'sm': 90, 'free_memory_gib': 60.0}] * 2,
        'driver': '550.54.15',
        'cuda': '12.4',
        'python': '3.11.9',
        'os': 'Linux',
        'kernel': '6.1.0',
        'versions': {'torch': '2.5.1', 'triton_dist': '0.1+git7908e4e'},
        'env': 'triton-dist',
    })
    (root / 'DONE').write_text('ok\n', encoding='utf-8')

    ts_exact = next(t for t in ts_request()['tests'] if t['id'] == 'k10_ring_reduce/exact_aligned')
    ref_t05 = ts_ref(ts_exact, use_mutated=False)

    manifest_tests = {}
    for test in td_batch['tests']:
        tid = test['id']
        manifest_tests[tid] = 'ok'
        tdir = root / tid
        if tid != 't05/exact_aligned':
            _dump(tdir / 'meta.json', {'status': 'ok', 'platform': platform_record(test)})
            continue
        runs = []
        distinct = {}
        for rep in range(test['repeats']):
            outputs_map = {}
            for r in range(test['ranks']):
                t = override_t05(r, rep, ref_t05[r]['reduced']) if override_t05 else ref_t05[r]['reduced']
                key = f'rank{r}/reduced'
                d = t.sha256()
                tpath = tdir / 'out' / key / f'{d}.tensor'
                tpath.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(tpath, t)
                outputs_map[key] = d
                distinct.setdefault(key, {})
                distinct[key][d] = distinct[key].get(d, 0) + 1
            runs.append({
                'status': 'ok',
                'exit_code': 0,
                'rank_status': ['ok'] * test['ranks'],
                'outputs': outputs_map,
            })
        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        _dump(tdir / 'meta.json', {
            'status': 'ok',
            'launcher': test['launcher'],
            'ranks': test['ranks'],
            'repeats': test['repeats'],
            'inputs': inputs_meta,
            'platform': platform_record(test),
            'runs': runs,
            'distinct': distinct,
        })

    _dump(root / 'manifest.json', {
        'protocol': td_batch['protocol'],
        'mode': td_batch['mode'],
        'batch_id': td_batch['batch_id'],
        'request_commit': commit,
        'limits_exceeded': False,
        'env_mismatch': [],
        'tests': manifest_tests,
    })


class TestTileScaleT05RingReduce001(unittest.TestCase):
    def test_batch_json_matches_request_and_schema(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, ts_request())
        self.assertEqual(batch['requires'].get('free_memory_per_gpu_gib'), 1)
        self.assertIsNone(dist.check_request(batch))

    def test_exact_aligned_matches_dist_tutorials_002_inputs_and_outputs(self):
        td_batch = run.load_batch(TRITON_DIR)
        td_t05 = next(t for t in td_batch['tests'] if t['id'] == 't05/exact_aligned')
        ts_exact = next(t for t in ts_request()['tests'] if t['id'] == 'k10_ring_reduce/exact_aligned')
        self.assertEqual(ts_exact['inputs'], td_t05['inputs'])
        ts_data_outs = [o for o in ts_exact['outputs'] if o['name'] != 'topology']
        self.assertEqual(ts_data_outs, td_t05['outputs'])

    def test_verify_pinned_module_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'mod.py'
            p.write_text('x = 1\n', encoding='utf-8')
            mod = SimpleNamespace(__file__=str(p))
            good = sha256(p.read_bytes()).hexdigest()
            verify_pinned_module(mod, good, 'tilelang')
            with self.assertRaises(ValueError):
                verify_pinned_module(mod, '0' * 64, 'tilelang')

    def test_reference_matches_k10_source_reference(self):
        spec = importlib.util.spec_from_file_location('k10_src_ref', K10_SOURCE_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Build a small synthetic test mirroring exact_aligned and compare bit-for-bit.
        inp = gen_inputs.generate('int8', [2, 8, 4], {'class': 'normal', 'seed': 5001})
        vals = struct.unpack('<64b', inp.data)
        nested = []
        for r in range(2):
            rows = []
            for row in range(8):
                rows.append([float(vals[(r * 8 + row) * 4 + c]) for c in range(4)])
            nested.append(rows)
        src_out = mod.reference_reduce_scatter(nested, begin_offset=0, bf16=True)
        mini_test = {
            'ranks': 2,
            'inputs': [{'name': 'x', 'dtype': 'int8', 'shape': [2, 8, 4], 'gen': {'class': 'normal', 'seed': 5001}}],
            'launch': {'M_per_rank': 4, 'N': 4, 'num_splits': 2, 'begin_offset': 0, 'input_cast': 'bf16', 'input_scale': 1.0},
        }
        judge_out = ts_ref(mini_test, use_mutated=False)
        for r in range(2):
            bits = struct.unpack('<16H', judge_out[r]['reduced'].data)
            floats = [struct.unpack('<f', struct.pack('<I', b << 16))[0] for b in bits]
            flat_src = [v for row in src_out[r] for v in row]
            self.assertEqual(floats, flat_src)

    def test_judge_pass_and_expected_mismatch(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_ts_bundle(tmp, batch, COMMIT_TS)
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertTrue(rep['passed'])
            self.assertEqual(rep['tests']['k10_ring_reduce/exact_aligned']['status'], 'pass')
            self.assertEqual(rep['tests']['k10_ring_reduce/bf16_normal']['status'], 'pass')
            self.assertEqual(rep['tests']['k10_ring_reduce/negative_single_split']['status'], 'expected_mismatch')
            md = ts_markdown(rep)
            self.assertIn('PASS', md)

    def test_judge_rejects_positive_mismatch(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_ts_bundle(
                tmp, batch, COMMIT_TS,
                overrides={'k10_ring_reduce/exact_aligned': lambda r, rep, t: _corrupt_bf16(t) if r == 0 else t},
            )
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k10_ring_reduce/exact_aligned']['status'], 'mismatch')
            self.assertFalse(rep['tests']['k10_ring_reduce/exact_aligned']['passed'])

    def test_judge_rejects_negative_unmatched_mismatch(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_ts_bundle(
                tmp, batch, COMMIT_TS,
                overrides={'k10_ring_reduce/negative_single_split': lambda r, rep, t: _corrupt_bf16(t, marker=0x4480)},
            )
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k10_ring_reduce/negative_single_split']['status'], 'mismatch')
            self.assertFalse(rep['tests']['k10_ring_reduce/negative_single_split']['passed'])

    def test_judge_rejects_unexpected_match_on_negative(self):
        batch = ts_request()
        neg_test = next(t for t in batch['tests'] if t['id'] == 'k10_ring_reduce/negative_single_split')
        pos_refs = ts_ref(neg_test, use_mutated=False)
        with tempfile.TemporaryDirectory() as tmp:
            _write_ts_bundle(
                tmp, batch, COMMIT_TS,
                overrides={'k10_ring_reduce/negative_single_split': lambda r, rep, _t: pos_refs[r]['reduced']},
            )
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k10_ring_reduce/negative_single_split']['status'], 'unexpected_match')

    def test_judge_rejects_flaky_mismatch(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_ts_bundle(tmp, batch, COMMIT_TS, flaky_test='k10_ring_reduce/negative_single_split')
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k10_ring_reduce/negative_single_split']['status'], 'flaky_mismatch')

    def test_judge_rejects_a8_violation(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_ts_bundle(tmp, batch, COMMIT_TS, a8_ok=False)
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            for row in rep['tests'].values():
                self.assertEqual(row['status'], 'a8_violation')

    def test_judge_cross_frontend_agree_and_disagree(self):
        batch = ts_request()
        td_batch = run.load_batch(TRITON_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            ts_dir = Path(tmp) / 'ts'
            td_dir = Path(tmp) / 'td'
            _write_ts_bundle(ts_dir, batch, COMMIT_TS)
            _write_triton_t05_bundle(td_dir, td_batch, COMMIT_TD)
            rep = ts_judge(ts_dir, COMMIT_TS, triton_bundle=td_dir, triton_commit=COMMIT_TD)
            self.assertTrue(rep['passed'])
            pairs = rep['cross_frontend_pairs']
            self.assertEqual(pairs['t05/exact_aligned__vs__k10_ring_reduce/exact_aligned']['status'], 'agree')
            self.assertEqual(
                pairs['t05/exact_aligned__vs__k10_ring_reduce/negative_single_split']['status'],
                'expected_mismatch',
            )
            self.assertIn('Cross-front-end comparison', ts_markdown(rep))

            # Perturb Triton-distributed output and verify cross-frontend judge catches disagreement.
            td_bad = Path(tmp) / 'td_bad'
            _write_triton_t05_bundle(
                td_bad, td_batch, COMMIT_TD,
                override_t05=lambda r, rep, t: _corrupt_bf16(t) if r == 0 else t,
            )
            rep_bad = ts_judge(ts_dir, COMMIT_TS, triton_bundle=td_bad, triton_commit=COMMIT_TD)
            self.assertFalse(rep_bad['passed'])
            self.assertEqual(
                rep_bad['cross_frontend_pairs']['t05/exact_aligned__vs__k10_ring_reduce/exact_aligned']['status'],
                'mismatch',
            )


if __name__ == '__main__':
    unittest.main()
