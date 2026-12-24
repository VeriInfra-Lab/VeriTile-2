"""CPU-only unit tests for `tilescale-t05-cas-barrier-001` (Refs #2587, K11)."""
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
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

ts_request = run.load_entry('harness.py::request', HERE)
verify_pinned_module = ts_request.__globals__['verify_pinned_module']
ts_judge = run.load_entry('judge.py::judge', HERE)
ts_ref = ts_judge.__globals__['reference_outputs']
ts_markdown = ts_judge.__globals__['format_markdown']

K11_SOURCE_PATH = ROOT / 'bench/tilelang/tutorials/T05/k11_atomic_cas_barrier.py'
COMMIT_TS = 'c' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def _int32_tensor(vals):
    return tensorfile.Tensor('int32', (len(vals),), struct.pack(f'<{len(vals)}i', *vals))


def _topo_tensor(rank, ranks, variant_code=1):
    return tensorfile.Tensor('int32', (4,), struct.pack('<4i', rank, ranks, 1, variant_code))


def _write_bundle(root, batch, commit, *, overrides=None, a8_ok=True, flaky_test=None):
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
        is_neg = variant == 'nonzero_reset'
        vcode = 2 if is_neg else 1
        base_refs = ts_ref(test, use_mutated=is_neg)

        runs = []
        distinct = {}
        for rep in range(test['repeats']):
            outputs_map = {}
            for r in range(test['ranks']):
                if tid in overrides:
                    t = overrides[tid](r, rep, base_refs[r]['flags'])
                elif flaky_test == tid and rep == 1 and r == 0:
                    t = _int32_tensor([9, 9])
                else:
                    t = base_refs[r]['flags']
                key = f'rank{r}/flags'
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


class TestTileScaleT05CasBarrier001(unittest.TestCase):
    def test_batch_json_matches_request_and_schema(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, ts_request())
        self.assertEqual(batch['requires'].get('free_memory_per_gpu_gib'), 1)
        self.assertIsNone(dist.check_request(batch))

    def test_verify_pinned_module_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'mod.py'
            p.write_text('x = 1\n', encoding='utf-8')
            mod = SimpleNamespace(__file__=str(p))
            good = sha256(p.read_bytes()).hexdigest()
            verify_pinned_module(mod, good, 'tilelang')
            with self.assertRaises(ValueError):
                verify_pinned_module(mod, '0' * 64, 'tilelang')

    def test_reference_matches_k11_source_reference(self):
        spec = importlib.util.spec_from_file_location('k11_src_ref', K11_SOURCE_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        for test in ts_request()['tests']:
            launch = test['launch']
            use_mut = launch['variant'] == 'nonzero_reset'
            src_out = mod.reference_barrier_all_intra_node(
                launch['local_world_size'],
                rounds=launch['rounds'],
                signal_value=launch['signal_value'],
                reset_value=launch['reset_value'],
            )
            judge_out = ts_ref(test, use_mutated=use_mut)
            for r in range(test['ranks']):
                got = list(struct.unpack(f"<{test['ranks']}i", judge_out[r]['flags'].data))
                self.assertEqual(got, src_out['flags'][r])

    def test_judge_pass_and_expected_mismatch(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_bundle(tmp, batch, COMMIT_TS)
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertTrue(rep['passed'])
            self.assertEqual(rep['tests']['k11_barrier/single_round']['status'], 'pass')
            self.assertEqual(rep['tests']['k11_barrier/multi_round_reuse']['status'], 'pass')
            self.assertEqual(rep['tests']['k11_barrier/negative_nonzero_reset']['status'], 'expected_mismatch')
            self.assertIn('PASS', ts_markdown(rep))

    def test_judge_rejects_positive_mismatch(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_bundle(
                tmp, batch, COMMIT_TS,
                overrides={'k11_barrier/single_round': lambda r, rep, t: _int32_tensor([1, 0]) if r == 0 else t},
            )
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k11_barrier/single_round']['status'], 'mismatch')
            self.assertFalse(rep['tests']['k11_barrier/single_round']['passed'])

    def test_judge_rejects_negative_unmatched_mismatch(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_bundle(
                tmp, batch, COMMIT_TS,
                overrides={'k11_barrier/negative_nonzero_reset': lambda r, rep, _t: _int32_tensor([7, 7])},
            )
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k11_barrier/negative_nonzero_reset']['status'], 'mismatch')
            self.assertFalse(rep['tests']['k11_barrier/negative_nonzero_reset']['passed'])

    def test_judge_rejects_unexpected_match_on_negative(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_bundle(
                tmp, batch, COMMIT_TS,
                overrides={'k11_barrier/negative_nonzero_reset': lambda r, rep, _t: _int32_tensor([0, 0])},
            )
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k11_barrier/negative_nonzero_reset']['status'], 'unexpected_match')

    def test_judge_rejects_flaky_mismatch(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_bundle(tmp, batch, COMMIT_TS, flaky_test='k11_barrier/negative_nonzero_reset')
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k11_barrier/negative_nonzero_reset']['status'], 'flaky_mismatch')

    def test_judge_rejects_a8_violation(self):
        batch = ts_request()
        with tempfile.TemporaryDirectory() as tmp:
            _write_bundle(tmp, batch, COMMIT_TS, a8_ok=False)
            rep = ts_judge(tmp, COMMIT_TS)
            self.assertFalse(rep['passed'])
            for row in rep['tests'].values():
                self.assertEqual(row['status'], 'a8_violation')


if __name__ == '__main__':
    unittest.main()
