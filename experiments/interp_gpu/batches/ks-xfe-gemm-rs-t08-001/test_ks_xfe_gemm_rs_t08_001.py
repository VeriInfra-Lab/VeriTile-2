"""CPU-only unit tests for `ks-xfe-gemm-rs-t08-001` and cross-front-end pairing (Refs #297)."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
harness_run = run.load_entry('harness.py::run', HERE)
judge_fn = run.load_entry('judge.py::judge', HERE)
ts_dir = HERE.parent / 'ks-gemm-rs-001'
ts_request = run.load_entry('harness.py::request', ts_dir)
ts_judge_fn = run.load_entry('judge.py::judge', ts_dir)
ts_ref_fn = run.load_entry('judge.py::reference_outputs', ts_dir)
COMMIT_TD = 'e' * 40
COMMIT_TS = 'f' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _corrupt_fp16(val):
    """Perturb an fp16 scalar far outside `1e-2 + 1e-2 * |val|` while remaining finite."""
    x = float(val)
    delta = max(4.0, abs(x) * 0.5)
    return x - delta if x > 1000.0 else x + delta


def _make_t08_bundle(root, refs_by_id, *, corrupt_test=None):
    batch = harness_request()
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=COMMIT_TD, limits_exceeded=[], env_mismatch=[])
    _dump(root / 'env.json', {
        'versions': {'triton_dist': '3.7.1+git7908e4ea', 'torch': '2.8.0+cu126',
                     'nvshmem_library': '3.6.5', 'nvshmem_bindings': '0.3.0'},
        'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
        'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
    })
    for test in batch['tests']:
        tid = test['id']
        tdir = root / tid
        refs = refs_by_id[tid]
        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        meta = {
            'runs': [], 'distinct': {}, 'platform': platform_record(test),
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': test['repeats'],
        }
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for _rep in range(test['repeats']):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0')
                    out_t = refs[r]
                    if tid == corrupt_test and r == 0:
                        vals = list(struct.unpack(f'<{len(out_t.data) // 2}e', out_t.data))
                        vals[0] = _corrupt_fp16(vals[0])
                        out_t = tensorfile.Tensor('fp16', out_t.shape, struct.pack(f'<{len(vals)}e', *vals))
                    topo_t = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, 2, 1, 1))
                    for name, tensor in (('output', out_t), ('topology', topo_t)):
                        key = f'rank{r}/{name}'
                        digest = tensor.sha256()
                        counts = meta['distinct'].setdefault(key, {})
                        counts[digest] = counts.get(digest, 0) + 1
                        for dest in (work / (key + '.tensor'), tdir / 'out' / key / (digest + '.tensor')):
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            tensorfile.write(dest, tensor)
                rec = dist.one_run(test, work, 0)
                meta['runs'].append(rec)
        meta['status'] = manifest['tests'][tid] = 'ok'
        _dump(tdir / 'meta.json', meta)
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


def _make_ts_bundle(root, refs_by_id, *, corrupt_overlapped=False):
    batch = ts_request()
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=COMMIT_TS, limits_exceeded=[], env_mismatch=[])
    _dump(root / 'env.json', {
        'versions': {'tilelang': '0.0.2+cuda.git71e71457', 'torch': '2.9.1+cu126'},
        'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
        'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
    })
    for test in batch['tests']:
        tid = test['id']
        tdir = root / tid
        refs = refs_by_id[tid]
        mode_code = 1 if test['launch']['mode'] == 'overlapped' else 2
        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        meta = {
            'runs': [], 'distinct': {}, 'platform': platform_record(test),
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': test['repeats'],
        }
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for _rep in range(test['repeats']):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0')
                    out_t = refs[r]
                    if corrupt_overlapped and tid == 'gemm_rs/overlapped/exact' and r == 0:
                        vals = list(struct.unpack(f'<{len(out_t.data) // 2}e', out_t.data))
                        vals[0] = _corrupt_fp16(vals[0])
                        out_t = tensorfile.Tensor('fp16', out_t.shape, struct.pack(f'<{len(vals)}e', *vals))
                    topo_t = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, 2, 1, mode_code))
                    for name, tensor in (('output', out_t), ('topology', topo_t)):
                        key = f'rank{r}/{name}'
                        digest = tensor.sha256()
                        counts = meta['distinct'].setdefault(key, {})
                        counts[digest] = counts.get(digest, 0) + 1
                        for dest in (work / (key + '.tensor'), tdir / 'out' / key / (digest + '.tensor')):
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            tensorfile.write(dest, tensor)
                rec = dist.one_run(test, work, 0)
                meta['runs'].append(rec)
        meta['status'] = manifest['tests'][tid] = 'ok'
        _dump(tdir / 'meta.json', meta)
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


class KSXfeGemmRST08Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td_batch = harness_request()
        cls.ts_batch = ts_request()
        cls.td_refs = {t['id']: ts_ref_fn(t) for t in cls.td_batch['tests']}
        cls.ts_refs = {t['id']: ts_ref_fn(t) for t in cls.ts_batch['tests']}

    def test_batch_schema_and_shared_input_hashes_with_tilescale(self):
        loaded = run.load_batch(HERE)
        self.assertEqual(loaded, self.td_batch)
        self.assertEqual(loaded['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})

        td_by_id = {t['id']: t for t in self.td_batch['tests']}
        ts_by_id = {t['id']: t for t in self.ts_batch['tests']}
        self.assertEqual(td_by_id['xfe_t08/exact']['inputs'], ts_by_id['gemm_rs/overlapped/exact']['inputs'])
        self.assertEqual(td_by_id['xfe_t08/exact']['inputs'], ts_by_id['gemm_rs/two_phase_control/exact']['inputs'])
        self.assertEqual(td_by_id['xfe_t08/normal']['inputs'], ts_by_id['gemm_rs/overlapped/normal']['inputs'])

        for test in loaded['tests']:
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertTrue(all(v['match'] for v in checks.values()))

    def test_harness_mock_execution_and_tampered_module_rejection(self):
        test = self.td_batch['tests'][0]
        torch_mod = MagicMock()
        td_utils, td_common, t08_mod = MagicMock(), MagicMock(), MagicMock()
        td_utils.initialize_distributed.return_value = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
        td_utils.has_fullmesh_nvlink.return_value = True
        in_a = MagicMock(shape=(2, 256, 64))
        in_b = MagicMock(shape=(2, 64, 512))
        out_y = MagicMock(shape=(128, 512))
        out_topo = MagicMock(shape=(4,), device='cuda:0')

        mod_map = {
            'triton_dist.utils': td_utils,
            'triton_dist.kernels.nvidia.common_ops': td_common,
        }
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, {'torch': torch_mod}), \
                patch.object(harness_run.__globals__['importlib'], 'import_module', side_effect=mod_map.__getitem__), \
                patch.dict(harness_run.__globals__, verify_pinned_module=lambda *a: None, _load_t08=lambda: t08_mod):
            harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])
        t08_mod.create_gemm_rs_context.assert_called_once()
        t08_mod.gemm_rs_multi_node.assert_called_once()
        t08_mod.create_gemm_rs_context.return_value.finalize.assert_called_once()
        td_utils.finalize_distributed.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.py'
            bad.write_text('# tampered\n')
            tampered = SimpleNamespace(__file__=str(bad), initialize_distributed=MagicMock())
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod}), \
                    patch.object(harness_run.__globals__['importlib'], 'import_module', return_value=tampered):
                with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                    harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])
            tampered.initialize_distributed.assert_not_called()

    def test_cross_frontend_pair_judging_agree_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            td_root = Path(tmp) / 'td'
            ts_root = Path(tmp) / 'ts'
            _make_t08_bundle(td_root, self.td_refs)
            _make_ts_bundle(ts_root, self.ts_refs)

            report_td = judge_fn(td_root, COMMIT_TD, ts_root, COMMIT_TS)
            self.assertEqual(report_td['tests']['xfe_t08/exact']['status'], 'pass')
            self.assertEqual(report_td['tests']['xfe_t08/normal']['status'], 'pass')
            for pair_key, pair_row in report_td['cross_frontend_pairs'].items():
                self.assertEqual(pair_row['status'], 'agree', pair_key)

            report_ts = ts_judge_fn(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            for pair_key, pair_row in report_ts['cross_frontend_pairs'].items():
                self.assertEqual(pair_row['status'], 'agree', pair_key)

        with tempfile.TemporaryDirectory() as tmp:
            td_root = Path(tmp) / 'td'
            ts_root = Path(tmp) / 'ts'
            _make_t08_bundle(td_root, self.td_refs)
            _make_ts_bundle(ts_root, self.ts_refs, corrupt_overlapped=True)
            report_td = judge_fn(td_root, COMMIT_TD, ts_root, COMMIT_TS)
            self.assertEqual(
                report_td['cross_frontend_pairs']['xfe_t08/exact__vs__gemm_rs/overlapped/exact']['status'],
                'mismatch',
            )
            self.assertEqual(
                report_td['cross_frontend_pairs']['xfe_t08/exact__vs__gemm_rs/two_phase_control/exact']['status'],
                'agree',
            )

    def test_reference_matches_t08_lean_witnesses(self):
        """Tie T08 judge's pure-Python reference to concrete T08 Lean theorem instances.

        References:
        1. `bench/equiv/gemm_rs_overlap/Concrete.lean:44-54,130-145,153-176`
           (`concreteA`/`concreteB` L44-54, `concrete_expected_outputs` L130-145,
           `concrete_gemm_rs_equiv` for `RingHandoff.launch` L153-176): 4 ranks,
           `M=4, N=2, K=8`, exact outputs `(98, 126)`, `(122, 158)`, `(146, 190)`, `(170, 222)`.
        2. `bench/equiv/gemm_rs_overlap/Concrete.lean:202-224`
           (`concreteA_rat` L202-203, `concreteB_rat` L206-207, `concrete_t08_correct_match`
           for `T08.Overlap.tree` / `gemmReduceScatter` L211-224): 4 ranks, `M=4, N=1, K=8`,
           exact outputs `38`, `50`, `62`, `74`.
        """
        ref_fn = judge_fn.__globals__['ts_reference_outputs']

        # 1. Concrete.lean:44-54,130-145,153-176 (`RingHandoff.launch` concrete 4-rank witness).
        a_flat = [1 + p + r + 2 * k for p in range(4) for r in range(4) for k in range(2)]
        b_flat = [1 + p + k + c for p in range(4) for k in range(2) for c in range(2)]
        a_4r = tensorfile.Tensor('int8', (4, 4, 2), struct.pack('<32b', *a_flat))
        b_4r = tensorfile.Tensor('int8', (4, 2, 2), struct.pack('<16b', *b_flat))
        test_ring = {
            'ranks': 4,
            'launch': {'M': 4, 'N': 2, 'K': 8, 'input_cast': 'fp16'},
            'inputs': [
                {'name': 'A', 'dtype': 'int8', 'shape': [4, 4, 2], 'gen': {'class': 'normal', 'seed': 11}, 'sha256': a_4r.sha256()},
                {'name': 'B', 'dtype': 'int8', 'shape': [4, 2, 2], 'gen': {'class': 'normal', 'seed': 12}, 'sha256': b_4r.sha256()},
            ],
        }
        with patch.object(ref_fn.__globals__['gen_inputs'], 'generate', side_effect=[a_4r, b_4r]):
            out_ring = ref_fn(test_ring)
        expected_ring = {0: (98.0, 126.0), 1: (122.0, 158.0), 2: (146.0, 190.0), 3: (170.0, 222.0)}
        for r, exp_pair in expected_ring.items():
            self.assertEqual(struct.unpack('<2e', out_ring[r].data), exp_pair, r)

        # 2. Concrete.lean:202-224 (`concrete_t08_correct_match`: `T08.Overlap.tree` -> 38, 50, 62, 74).
        a_rat = [r + 1 + q + k for q in range(4) for r in range(4) for k in range(2)]
        b_rat = [k + 1 for _q in range(4) for k in range(2)]
        a_t08 = tensorfile.Tensor('int8', (4, 4, 2), struct.pack('<32b', *a_rat))
        b_t08 = tensorfile.Tensor('int8', (4, 2, 1), struct.pack('<8b', *b_rat))
        test_t08 = {
            'ranks': 4,
            'launch': {'M': 4, 'N': 1, 'K': 8, 'input_cast': 'fp16'},
            'inputs': [
                {'name': 'A', 'dtype': 'int8', 'shape': [4, 4, 2], 'gen': {'class': 'normal', 'seed': 13}, 'sha256': a_t08.sha256()},
                {'name': 'B', 'dtype': 'int8', 'shape': [4, 2, 1], 'gen': {'class': 'normal', 'seed': 14}, 'sha256': b_t08.sha256()},
            ],
        }
        with patch.object(ref_fn.__globals__['gen_inputs'], 'generate', side_effect=[a_t08, b_t08]):
            out_t08 = ref_fn(test_t08)
        expected_t08 = {0: (38.0,), 1: (50.0,), 2: (62.0,), 3: (74.0,)}
        for r, exp_val in expected_t08.items():
            self.assertEqual(struct.unpack('<1e', out_t08[r].data), exp_val, r)

    def test_forbidden_outcome_every_test_standalone(self):
        """Corrupting output on EVERY standalone T08 entry yields `value_mismatch`."""
        with tempfile.TemporaryDirectory() as tmp:
            td_root = Path(tmp) / 'td'
            _make_t08_bundle(td_root, self.td_refs)
            cli = [sys.executable, str(HERE / 'judge.py'), str(td_root), '--request-commit', COMMIT_TD]
            clean_report = json.loads(subprocess.check_output(cli, text=True))
            for test in self.td_batch['tests']:
                self.assertEqual(clean_report['tests'][test['id']]['status'], 'pass', test['id'])

        seen = set()
        for test in self.td_batch['tests']:
            tid = test['id']
            seen.add(tid)
            with tempfile.TemporaryDirectory() as tmp:
                td_root = Path(tmp) / 'td'
                _make_t08_bundle(td_root, self.td_refs, corrupt_test=tid)
                report = judge_fn(td_root, COMMIT_TD)
                row = report['tests'][tid]
                self.assertEqual(row['status'], 'value_mismatch', tid)
                self.assertGreater(row['mismatches'], 0, tid)
                for other in self.td_batch['tests']:
                    if other['id'] != tid:
                        self.assertEqual(report['tests'][other['id']]['status'], 'pass', (tid, other['id']))
        self.assertEqual(seen, {'xfe_t08/exact', 'xfe_t08/normal'})


if __name__ == '__main__':
    unittest.main()
