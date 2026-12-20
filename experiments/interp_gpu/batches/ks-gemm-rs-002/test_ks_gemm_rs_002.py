"""CPU-only unit tests for protocol-1 GPU batch `ks-gemm-rs-002` (Refs #297, #2362)."""
from hashlib import sha1, sha256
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
T08_DIR = HERE.parent / 'ks-xfe-gemm-rs-t08-001'
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
harness_run = run.load_entry('harness.py::run', HERE)
verify_pinned_module = run.load_entry('harness.py::verify_pinned_module', HERE)
verify_pinned_source = run.load_entry('harness.py::verify_pinned_source', HERE)
judge_fn = run.load_entry('judge.py::judge', HERE)
reference_outputs = run.load_entry('judge.py::reference_outputs', HERE)
t08_request = run.load_entry('harness.py::request', T08_DIR)
COMMIT = 'b' * 40
T08_COMMIT = 'd' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _corrupt_fp16(val):
    """Perturb an fp16 scalar far outside `1e-2 + 1e-2 * |val|` while remaining finite."""
    x = float(val)
    delta = max(4.0, abs(x) * 0.5)
    return x - delta if x > 1000.0 else x + delta


def _make_bundle(root, *, corrupt_test=None, flaky_test=None, compile_err_test=None, refs_cache=None):
    batch = harness_request()
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=COMMIT, limits_exceeded=[], env_mismatch=[])
    _dump(root / 'env.json', {
        'versions': {'tilelang': '0.0.2+cuda.git71e71457', 'torch': '2.9.1+cu126'},
        'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
        'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
    })
    for test in batch['tests']:
        tid = test['id']
        tdir = root / tid
        mode_code = 1 if test['launch']['mode'] == 'overlapped' else 2
        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        meta = {
            'runs': [], 'distinct': {}, 'platform': platform_record(test),
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': test['repeats'],
        }
        if tid == compile_err_test:
            meta['status'] = manifest['tests'][tid] = 'compile_error'
            meta['runs'] = [{'status': 'compile_error', 'exit_code': run.COMPILE_ERROR_EXIT,
                             'rank_status': ['compile_error', 'ok'], 'outputs': {}}]
            _dump(tdir / 'meta.json', meta)
            continue

        refs = refs_cache[tid] if refs_cache and tid in refs_cache else reference_outputs(test)
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for rep in range(test['repeats']):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0')
                    out_t = refs[r]
                    if (tid == corrupt_test and r == 0) or (tid == flaky_test and r == 0 and rep == 1):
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


def _make_t08_bundle(root, *, corrupt_test=None):
    batch = t08_request()
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=T08_COMMIT, limits_exceeded=[], env_mismatch=[])
    _dump(root / 'env.json', {
        'versions': {
            'triton_dist': '3.7.1+git7908e4ea', 'torch': '2.8.0+cu126',
            'nvshmem_library': '3.6.5', 'nvshmem_bindings': '0.3.0',
        },
        'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
        'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
    })
    for test in batch['tests']:
        tid = test['id']
        tdir = root / tid
        refs = reference_outputs(test)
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


class KSGemmRS002Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        batch = harness_request()
        cls.refs_cache = {t['id']: reference_outputs(t) for t in batch['tests']}

    def test_batch_schema_and_input_hashes(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, harness_request())
        self.assertEqual(batch['batch_id'], 'ks-gemm-rs-002')
        self.assertEqual(batch['supersedes'], 'ks-gemm-rs-001')
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale'})
        self.assertEqual(len(batch['tests']), 4)
        for test in batch['tests']:
            self.assertEqual(test['launcher'], 'tilescale')
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertEqual(set(checks), {'A', 'B'})
                self.assertTrue(all(v['match'] for v in checks.values()))

    def test_pin_verification_rejects_tampering(self):
        mod = SimpleNamespace(__file__=__file__)
        verify_pinned_module(mod, sha256(Path(__file__).read_bytes()).hexdigest(), 'self')
        with self.assertRaises(ValueError):
            verify_pinned_module(mod, '0' * 64, 'self')
        with self.assertRaises(ValueError):
            verify_pinned_module(SimpleNamespace(), '0' * 64, 'missing')

        data = Path(__file__).read_bytes()
        blob = sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        verify_pinned_source(Path(__file__), sha256(data).hexdigest(), blob, 'self')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            verify_pinned_source(Path(__file__), '0' * 64, blob, 'self')
        with self.assertRaisesRegex(ValueError, 'Git blob SHA-1 mismatch'):
            verify_pinned_source(Path(__file__), sha256(data).hexdigest(), '0' * 40, 'self')
        with self.assertRaisesRegex(ValueError, 'not found'):
            verify_pinned_source(HERE / 'does_not_exist.py', '0' * 64, '0' * 40, 'missing')

    def test_harness_mock_overlapped_and_two_phase(self):
        batch = harness_request()
        for idx, expected_mode_code in ((0, 1), (3, 2)):
            test = batch['tests'][idx]
            torch_mod, dist_mod, tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod = (
                MagicMock() for _ in range(7)
            )
            torch_mod.distributed = dist_mod
            host_mod.init_dist.return_value = (0, 2, 'grp')
            topo_mod.has_fullmesh_nvlink.return_value = True
            rs_utils_mod.create_reduce_scater_2d_ctx.return_value.get_scatter_bufs_and_signal_for_each_node.return_value = (
                [MagicMock(), MagicMock()], MagicMock()
            )
            in_a = MagicMock(shape=(2, 256, 64))
            in_b = MagicMock(shape=(2, 64, 512))
            out_y = MagicMock(shape=(128, 512))
            out_topo = MagicMock(shape=(4,), device='cuda:0')
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                    patch.dict(harness_run.__globals__, runtime=lambda: (tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod)):
                harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])
            if expected_mode_code == 1:
                overlapped_mod.gemm_rs_op.assert_called_once()
                rs_utils_mod.intra_node_scatter.assert_not_called()
            else:
                overlapped_mod.gemm_rs_op.assert_not_called()
                rs_utils_mod.intra_node_scatter.assert_called_once()
                rs_utils_mod.ring_reduce.assert_called_once()
            tl_mod.get_allocator.return_value.close.assert_called_once()
            dist_mod.destroy_process_group.assert_called_once()

    def test_compile_error_classification(self):
        test = harness_request()['tests'][0]
        torch_mod, dist_mod, tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod = (
            MagicMock() for _ in range(7)
        )
        torch_mod.distributed = dist_mod
        host_mod.init_dist.return_value = (0, 2, 'grp')
        overlapped_mod.gemm_kernel.side_effect = RuntimeError('tvmsynth failure')
        in_a = MagicMock(shape=(2, 256, 64))
        in_b = MagicMock(shape=(2, 64, 512))
        out_y = MagicMock(shape=(128, 512))
        out_topo = MagicMock(shape=(4,), device='cuda:0')
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                patch.dict(harness_run.__globals__, runtime=lambda: (tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod)):
            with self.assertRaises(harness_run.__globals__['KSGemmRSCompileError']):
                harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])

    def test_judge_pass_mismatch_flaky_and_compile_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(root, refs_cache=self.refs_cache)
            cli = [sys.executable, str(HERE / 'judge.py'), tmp, '--request-commit', COMMIT]
            report = json.loads(subprocess.check_output(cli, text=True))
            for tid, row in report['tests'].items():
                self.assertEqual(row['status'], 'pass', tid)
                self.assertFalse(row['flaky'])
            with self.assertRaises(ValueError):
                judge_fn(root, 'c' * 40)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(root, corrupt_test='gemm_rs/overlapped/exact',
                         flaky_test='gemm_rs/overlapped/boundary',
                         compile_err_test='gemm_rs/overlapped/normal',
                         refs_cache=self.refs_cache)
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['tests']['gemm_rs/overlapped/exact']['status'], 'value_mismatch')
            self.assertEqual(report['tests']['gemm_rs/overlapped/boundary']['status'], 'flaky_mismatch')
            self.assertEqual(report['tests']['gemm_rs/overlapped/normal']['status'], 'compile_error')
            self.assertEqual(report['tests']['gemm_rs/two_phase_control/exact']['status'], 'pass')

    def test_cross_frontend_pairing_with_t08_001(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            t08_root = Path(tmp) / 't08'
            _make_bundle(ts_root, refs_cache=self.refs_cache)
            _make_t08_bundle(t08_root)
            report = judge_fn(ts_root, COMMIT, t08_root, T08_COMMIT)
            pairs = report['cross_frontend_pairs']
            self.assertEqual(
                set(pairs),
                {
                    'gemm_rs/overlapped/exact__vs__xfe_t08/exact',
                    'gemm_rs/overlapped/normal__vs__xfe_t08/normal',
                    'gemm_rs/two_phase_control/exact__vs__xfe_t08/exact',
                },
            )
            for key, row in pairs.items():
                self.assertEqual(row['status'], 'agree', key)

        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            t08_root = Path(tmp) / 't08'
            _make_bundle(ts_root, refs_cache=self.refs_cache)
            _make_t08_bundle(t08_root, corrupt_test='xfe_t08/exact')
            report = judge_fn(ts_root, COMMIT, t08_root, T08_COMMIT)
            pairs = report['cross_frontend_pairs']
            self.assertEqual(pairs['gemm_rs/overlapped/exact__vs__xfe_t08/exact']['status'], 'mismatch')
            self.assertEqual(pairs['gemm_rs/two_phase_control/exact__vs__xfe_t08/exact']['status'], 'mismatch')
            self.assertEqual(pairs['gemm_rs/overlapped/normal__vs__xfe_t08/normal']['status'], 'agree')

    def test_reference_matches_lean_witnesses(self):
        """Tie pure-Python `reference_outputs` to concrete Lean theorem instances.

        References:
        1. `bench/tilelang/overlap/gemm_reducescatter_proof/Correct.lean:330-352`
           (`fixture` L330-335, `two_rank_run` L337-352): 2 ranks, `A` on rank `q` is `q + 1`,
           `B` is `1`, exact reduced-scattered output `3` on both ranks.
        2. `bench/equiv/gemm_rs_overlap/Concrete.lean:44-54,130-145,153-176`
           (`concreteA` L44-47, `concreteB` L51-54, `concrete_expected_outputs` L130-145,
           `concrete_gemm_rs_equiv` L153-176): 4 ranks, `M=4, N=2, K=8`, exact outputs
           `(98, 126)`, `(122, 158)`, `(146, 190)`, `(170, 222)`.
        """
        a_2r = tensorfile.Tensor('int8', (2, 2, 1), struct.pack('<4b', 1, 1, 2, 2))
        b_2r = tensorfile.Tensor('int8', (2, 1, 1), struct.pack('<2b', 1, 1))
        test_2r = {
            'ranks': 2,
            'launch': {'M': 2, 'N': 1, 'K': 2, 'input_cast': 'fp16'},
            'inputs': [
                {'name': 'A', 'dtype': 'int8', 'shape': [2, 2, 1], 'gen': {'class': 'normal', 'seed': 1}, 'sha256': a_2r.sha256()},
                {'name': 'B', 'dtype': 'int8', 'shape': [2, 1, 1], 'gen': {'class': 'normal', 'seed': 2}, 'sha256': b_2r.sha256()},
            ],
        }
        with patch.object(reference_outputs.__globals__['gen_inputs'], 'generate', side_effect=[a_2r, b_2r]):
            out_2r = reference_outputs(test_2r)
        self.assertEqual(struct.unpack('<1e', out_2r[0].data), (3.0,))
        self.assertEqual(struct.unpack('<1e', out_2r[1].data), (3.0,))

        a_flat = [1 + p + r + 2 * k for p in range(4) for r in range(4) for k in range(2)]
        b_flat = [1 + p + k + c for p in range(4) for k in range(2) for c in range(2)]
        expected_4r = {0: (98.0, 126.0), 1: (122.0, 158.0), 2: (146.0, 190.0), 3: (170.0, 222.0)}
        for dtype, fmt, cast_mode in (('int8', 'b', 'fp16'), ('fp16', 'e', 'none')):
            a_4r = tensorfile.Tensor(dtype, (4, 4, 2), struct.pack(f'<32{fmt}', *a_flat))
            b_4r = tensorfile.Tensor(dtype, (4, 2, 2), struct.pack(f'<16{fmt}', *b_flat))
            test_4r = {
                'ranks': 4,
                'launch': {'M': 4, 'N': 2, 'K': 8, 'input_cast': cast_mode},
                'inputs': [
                    {'name': 'A', 'dtype': dtype, 'shape': [4, 4, 2], 'gen': {'class': 'normal', 'seed': 3}, 'sha256': a_4r.sha256()},
                    {'name': 'B', 'dtype': dtype, 'shape': [4, 2, 2], 'gen': {'class': 'normal', 'seed': 4}, 'sha256': b_4r.sha256()},
                ],
            }
            with patch.object(reference_outputs.__globals__['gen_inputs'], 'generate', side_effect=[a_4r, b_4r]):
                out_4r = reference_outputs(test_4r)
            for r, exp_pair in expected_4r.items():
                self.assertEqual(struct.unpack('<2e', out_4r[r].data), exp_pair, (cast_mode, r))

    def test_forbidden_outcome_every_test(self):
        """Corrupting one output on EVERY entry in `batch['tests']` yields `value_mismatch`."""
        batch = harness_request()
        seen = set()
        for test in batch['tests']:
            tid = test['id']
            seen.add(tid)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_bundle(root, corrupt_test=tid, refs_cache=self.refs_cache)
                report = judge_fn(root, COMMIT)
                self.assertEqual(report['tests'][tid]['status'], 'value_mismatch', tid)
                self.assertGreater(report['tests'][tid]['mismatch_count'], 0, tid)
                for other in batch['tests']:
                    if other['id'] != tid:
                        self.assertEqual(report['tests'][other['id']]['status'], 'pass', (tid, other['id']))
        self.assertEqual(
            seen,
            {
                'gemm_rs/overlapped/exact',
                'gemm_rs/overlapped/normal',
                'gemm_rs/overlapped/boundary',
                'gemm_rs/two_phase_control/exact',
            },
        )


if __name__ == '__main__':
    unittest.main()
