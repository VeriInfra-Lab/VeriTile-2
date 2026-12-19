"""CPU-only unit tests for protocol-1 GPU batch `ks-allgather-gemm-001` (Refs #297)."""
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
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import compare as interp_compare, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
harness_run = run.load_entry('harness.py::run', HERE)
verify_pinned_module = run.load_entry('harness.py::verify_pinned_module', HERE)
verify_pinned_source = run.load_entry('harness.py::verify_pinned_source', HERE)
judge_fn = run.load_entry('judge.py::judge', HERE)
reference_outputs = run.load_entry('judge.py::reference_outputs', HERE)
bf16_pack_floats = run.load_entry('judge.py::_bf16_pack_floats', HERE)
COMMIT = 'b' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _variant_code(launch):
    if launch['variant'] == 'fixed':
        return 2 if launch['persistent'] else 1
    return 3


def _bump_first_bf16(tensor, delta=4.0):
    vals, _ = interp_compare.decode(tensor)
    mutated = list(vals)
    mutated[0] = float(mutated[0]) + delta
    return tensorfile.Tensor('bf16', tensor.shape, bf16_pack_floats(mutated))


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
        code = _variant_code(test['launch'])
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
                        out_t = _bump_first_bf16(out_t, 4.0)
                    topo_t = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, 2, 1, code))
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


class KSAllGatherGemm001Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        batch = harness_request()
        cls.refs_cache = {t['id']: reference_outputs(t) for t in batch['tests']}

    def test_batch_schema_and_input_hashes(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, harness_request())
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale'})
        self.assertEqual(len(batch['tests']), 5)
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

    def test_harness_mock_fixed_and_original(self):
        batch = harness_request()
        for idx, is_fixed in ((0, True), (2, True), (3, False), (4, False)):
            test = batch['tests'][idx]
            M, N, K = test['launch']['M'], test['launch']['N'], test['launch']['K']
            torch_mod, dist_mod, tl_mod, host_mod, topo_mod, target_mod = (
                MagicMock() for _ in range(6)
            )
            torch_mod.distributed = dist_mod
            host_mod.init_dist.return_value = (0, 2, 'grp')
            topo_mod.has_fullmesh_nvlink.return_value = True
            in_a = MagicMock(shape=(2, M // 2, K))
            in_b = MagicMock(shape=(2, K, N // 2))
            out_y = MagicMock(shape=(M, N // 2))
            out_topo = MagicMock(shape=(4,), device='cuda:0')
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                    patch.dict(harness_run.__globals__, runtime=lambda _v: (tl_mod, host_mod, topo_mod, target_mod)):
                harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])
            target_mod.gemm_kernel.assert_called_once()
            target_mod.ag_gemm_op.assert_called_once()
            if is_fixed:
                target_mod.allgather_pull_producer_kernel.assert_called_once()
                self.assertEqual(len(target_mod.ag_gemm_op.call_args.args), 15)
            else:
                target_mod.allgather_pull_producer_kernel.assert_not_called()
                self.assertEqual(len(target_mod.ag_gemm_op.call_args.args), 14)
            tl_mod.get_allocator.return_value.close.assert_called_once()
            dist_mod.destroy_process_group.assert_called_once()

    def test_compile_error_and_original_persistent_rejection(self):
        test = harness_request()['tests'][0]
        torch_mod, dist_mod, tl_mod, host_mod, topo_mod, target_mod = (
            MagicMock() for _ in range(6)
        )
        torch_mod.distributed = dist_mod
        host_mod.init_dist.return_value = (0, 2, 'grp')
        target_mod.gemm_kernel.side_effect = RuntimeError('tvmsynth failure')
        in_a = MagicMock(shape=(2, 128, 128))
        in_b = MagicMock(shape=(2, 128, 256))
        out_y = MagicMock(shape=(256, 256))
        out_topo = MagicMock(shape=(4,), device='cuda:0')
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                patch.dict(harness_run.__globals__, runtime=lambda _v: (tl_mod, host_mod, topo_mod, target_mod)):
            with self.assertRaises(harness_run.__globals__['KSAllGatherGemmCompileError']):
                harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])

        bad_launch = dict(harness_request()['tests'][3]['launch'], persistent=True)
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}):
            with self.assertRaisesRegex(ValueError, 'O4 zero-divisor'):
                harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, bad_launch)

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
            _make_bundle(root, corrupt_test='ag_gemm/fixed/exact',
                         flaky_test='ag_gemm/original/boundary',
                         compile_err_test='ag_gemm/fixed/normal',
                         refs_cache=self.refs_cache)
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['tests']['ag_gemm/fixed/exact']['status'], 'value_mismatch')
            self.assertEqual(report['tests']['ag_gemm/original/boundary']['status'], 'flaky_mismatch')
            self.assertEqual(report['tests']['ag_gemm/fixed/normal']['status'], 'compile_error')
            self.assertEqual(report['tests']['ag_gemm/fixed/boundary']['status'], 'pass')
            self.assertEqual(report['tests']['ag_gemm/original/exact']['status'], 'pass')


if __name__ == '__main__':
    unittest.main()
