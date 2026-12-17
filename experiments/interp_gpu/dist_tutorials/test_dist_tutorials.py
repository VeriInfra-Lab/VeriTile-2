#!/usr/bin/env python3
"""Offline unit tests for `dist-tutorials-001` (#143): no GPU, torch, or NVSHMEM required."""
import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / 'scripts'
for path in (SCRIPTS, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from gpurun import run as gpurun_run
from interp import gen_inputs, tensorfile
from interp.tensorfile import Tensor

from experiments.interp_gpu.dist_tutorials import harness, judge
from experiments.interp_gpu.smoke.platform_fixture import platform_record

MOCK_KERNELS = '''
import struct
from pathlib import Path
from interp.tensorfile import Tensor

HERE = Path(__file__).parent

def _pack_i64(vals):
    return Tensor('int64', (len(vals),), struct.pack(f'<{len(vals)}q', *vals))

def run_t01(rank, ranks, inputs, outputs, launch):
    num_inputs = launch['num_inputs']
    queue_size = launch['queue_size']
    outputs['received'] = inputs[f'send{(rank - 1) % ranks}']
    words = [0 if s >= num_inputs else 2 * ((num_inputs - 1 - s) // queue_size) + 2 for s in range(queue_size)]
    outputs['signal'] = _pack_i64(words)

def run_t02(rank, ranks, inputs, outputs, launch):
    x = inputs['x']
    outputs['gathered'] = Tensor(x.dtype, (launch['M'], launch['N']), x.data)
    if launch['variant'] == 'cp_engine':
        sig = [0 if src == rank else 1 for src in range(ranks)]
    else:
        sig = [launch.get('signal_target', 1)] * ranks
    outputs['signal'] = _pack_i64(sig)
'''


def _small_mock_batch():
    """Fast 5-test mock copy of dist-tutorials-001 exercising all variants and outputs."""
    t01_inputs = [
        judge._input_spec('send0', 'fp32', [32], 'normal', 14390),
        judge._input_spec('send1', 'fp32', [32], 'normal', 14391),
    ]
    t01_outputs = [
        {'name': 'received', 'dtype': 'fp32', 'shape': [32], 'sentinel': judge.SENTINEL_FP32},
        {'name': 'signal', 'dtype': 'int64', 'shape': [4], 'sentinel': judge.SENTINEL_I64},
    ]
    t01_launch = {'num_inputs': 8, 'queue_size': 4, 'block_size': 4,
                  'num_producer_sms': 2, 'num_consumer_sms': 2, 'num_warps': 4}

    t02_inputs = [judge._input_spec('x', 'fp16', [2, 4, 8], 'normal', 14392)]
    t02_outputs = [
        {'name': 'gathered', 'dtype': 'fp16', 'shape': [8, 8], 'sentinel': judge.SENTINEL_FP16},
        {'name': 'signal', 'dtype': 'int64', 'shape': [2], 'sentinel': judge.SENTINEL_I64},
    ]
    t02_launch = {'M': 8, 'N': 8, 'signal_target': 1}

    tests = []
    for variant in ('original', 'fixed'):
        tests.append({
            'id': f'tutorial01/{variant}', 'frontend': 'mock', 'entry': 'mock_kernels.py::run_t01',
            'launch': {'variant': variant, **t01_launch},
            'inputs': t01_inputs, 'outputs': t01_outputs,
            'reference': {'kind': 'none'}, 'ranks': 2, 'launcher': 'mock', 'repeats': 2,
        })
    for variant in ('original', 'fixed', 'cp_engine'):
        tests.append({
            'id': f'tutorial02/{variant}', 'frontend': 'mock', 'entry': 'mock_kernels.py::run_t02',
            'launch': {'variant': variant, **t02_launch},
            'inputs': t02_inputs, 'outputs': t02_outputs,
            'reference': {'kind': 'none'}, 'ranks': 2, 'launcher': 'mock', 'repeats': 2,
        })
    return {
        'protocol': 1, 'batch_id': 'dist-tutorials-001', 'mode': 'dist', 'supersedes': None,
        'requires': {}, 'timeout_s': 60, 'tests': tests,
    }


def _h800_env(ranks=2):
    return {
        'python': '3.11.17', 'os': 'Ubuntu 20.04.6 LTS', 'kernel': '5.15.0-70-generic',
        'nodes': 1, 'cuda': '12.6', 'driver': '565.57.01',
        'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * ranks,
        'versions': {
            'torch': '2.8.0+cu126', 'triton': '3.7.1', 'triton_dist': '3.7.1+git7908e4ea',
            'tilelang': None, 'nvshmem_library': '3.6.5', 'nvshmem_bindings': '0.3.0',
        },
    }


class BatchManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.canonical = judge.build_batch()

    def test_committed_batch_matches_canonical_and_validates(self):
        actual = judge.verify_batch(judge.BATCH_DIR, expected=self.canonical)
        self.assertEqual([t['id'] for t in actual['tests']], [
            'tutorial01/original', 'tutorial01/fixed',
            'tutorial02/original', 'tutorial02/fixed', 'tutorial02/cp_engine',
        ])
        self.assertEqual(actual['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})
        for test in actual['tests']:
            self.assertEqual((test['ranks'], test['repeats'], test['launcher'], test['frontend']),
                             (2, 10, 'triton-dist', 'triton-dist'))

    def test_four_rank_parameterization_validates(self):
        batch = judge.build_batch(ranks=4, repeats=3)
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / 'batch'
            bdir.mkdir()
            (bdir / 'batch.json').write_text(json.dumps(batch))
            loaded = gpurun_run.load_batch(bdir)
        self.assertEqual(loaded['requires']['gpus'], 4)
        self.assertEqual(loaded['tests'][0]['ranks'], 4)
        self.assertEqual(len(loaded['tests'][0]['inputs']), 4)
        self.assertEqual(loaded['tests'][2]['inputs'][0]['shape'], [4, 128, 512])

    def test_corrupt_input_hash_is_rejected(self):
        batch = copy.deepcopy(self.canonical)
        batch['tests'][0]['inputs'][0]['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / 'batch'
            bdir.mkdir()
            (bdir / 'batch.json').write_text(json.dumps(batch))
            with self.assertRaisesRegex(ValueError, 'input hash mismatch'):
                judge.verify_batch(bdir)

    def test_t01_terminal_signals_match_proved_table(self):
        sig = judge.t01_terminal_signals(2025, 32)
        self.assertEqual((sig.dtype, sig.shape), ('int64', (32,)))
        words = list(struct.unpack('<32q', sig.data))
        self.assertEqual(words, [128] * 9 + [126] * 23)


class HarnessTests(unittest.TestCase):
    @staticmethod
    def _write_stub_utils(tmp_dir, content=b'# stub triton_dist/utils.py\n'):
        path = Path(tmp_dir) / 'utils.py'
        path.write_bytes(content)
        return path, sha256(content).hexdigest()

    def test_t01_harness_abi_and_cleanup_both_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            utils_path, utils_sha = self._write_stub_utils(tmp)
            for variant in ('original', 'fixed'):
                for rank in range(2):
                    with self.subTest(variant=variant, rank=rank):
                        runtime = mock.MagicMock()
                        runtime.__file__ = str(utils_path)
                        torch = mock.MagicMock()
                        runtime.initialize_distributed.return_value = SimpleNamespace(rank=lambda: rank, size=lambda: 2)
                        queue, signal = mock.Mock(), mock.Mock()
                        runtime.nvshmem_create_tensor.side_effect = [queue, signal]
                        kernel = mock.MagicMock()
                        inputs = {'send0': object(), 'send1': object()}
                        outputs = {'received': object(), 'signal': mock.Mock()}
                        launch = {'variant': variant, **harness.T01_DEFAULTS}
                        with mock.patch.dict(sys.modules, {'torch': torch, 'triton_dist.utils': runtime}), \
                                mock.patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2'}), \
                                mock.patch.object(harness, 'UTILS_SHA256', utils_sha), \
                                mock.patch.object(harness, 'pinned_t01_kernel', return_value=kernel) as loader:
                            harness.run_tutorial01(rank, 2, inputs, outputs, launch)
                        loader.assert_called_once_with(variant)
                        kernel.__getitem__.assert_called_once_with((20,))
                        kernel.__getitem__.return_value.assert_called_once_with(
                            rank, 2, inputs[f'send{rank}'], outputs['received'],
                            2025, queue, signal, 32, 128, 16, 4, num_warps=4,
                        )
                        queue.fill_.assert_called_once_with(-1)
                        signal.fill_.assert_called_once_with(0)
                        outputs['signal'].copy_.assert_called_once_with(signal)
                        self.assertEqual(runtime.nvshmem_barrier_all_on_stream.call_count, 2)
                        self.assertEqual(runtime.nvshmem_free_tensor_sync.call_args_list,
                                         [mock.call(signal), mock.call(queue)])
                        runtime.finalize_distributed.assert_called_once()

    def test_t01_harness_cleans_up_on_kernel_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            utils_path, utils_sha = self._write_stub_utils(tmp)
            runtime = mock.MagicMock()
            runtime.__file__ = str(utils_path)
            torch = mock.MagicMock()
            runtime.initialize_distributed.return_value = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
            queue, signal = mock.Mock(), mock.Mock()
            runtime.nvshmem_create_tensor.side_effect = [queue, signal]
            kernel = mock.MagicMock()
            kernel.__getitem__.return_value.side_effect = RuntimeError('launch boom')
            with mock.patch.dict(sys.modules, {'torch': torch, 'triton_dist.utils': runtime}), \
                    mock.patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2'}), \
                    mock.patch.object(harness, 'UTILS_SHA256', utils_sha), \
                    mock.patch.object(harness, 'pinned_t01_kernel', return_value=kernel):
                with self.assertRaisesRegex(RuntimeError, 'launch boom'):
                    harness.run_tutorial01(0, 2, {'send0': object(), 'send1': object()},
                                           {'received': object(), 'signal': mock.Mock()},
                                           {'variant': 'fixed', **harness.T01_DEFAULTS})
            self.assertEqual(runtime.nvshmem_free_tensor_sync.call_args_list, [mock.call(signal), mock.call(queue)])
            runtime.finalize_distributed.assert_called_once()

    def test_t02_harness_abi_all_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            utils_path, utils_sha = self._write_stub_utils(tmp)
            for variant, ranks in (('original', 2), ('fixed', 2), ('cp_engine', 2), ('fixed', 4)):
                with self.subTest(variant=variant, ranks=ranks):
                    rank = ranks - 1
                    runtime = mock.MagicMock()
                    runtime.__file__ = str(utils_path)
                    torch = mock.MagicMock()
                    runtime.initialize_distributed.return_value = SimpleNamespace(rank=lambda: rank, size=lambda: ranks)
                    ag_bufs = [mock.MagicMock() for _ in range(ranks)]
                    sig_bufs = [mock.MagicMock() for _ in range(ranks)]
                    runtime.nvshmem_create_tensors.side_effect = [ag_bufs, sig_bufs]
                    mod = mock.MagicMock()
                    local_slice = mock.Mock()
                    local_slice.element_size.return_value = 2
                    x_input = mock.MagicMock()
                    x_input.__getitem__.return_value = local_slice
                    outputs = {'gathered': mock.Mock(), 'signal': mock.Mock()}
                    launch = {'variant': variant, 'M': 512, 'N': 512, 'signal_target': 1}
                    with mock.patch.dict(sys.modules, {'torch': torch, 'triton_dist.utils': runtime}), \
                            mock.patch.dict(os.environ, {'LOCAL_WORLD_SIZE': str(ranks)}), \
                            mock.patch.object(harness, 'UTILS_SHA256', utils_sha), \
                            mock.patch.object(harness, 'pinned_t02_module', return_value=mod) as loader:
                        harness.run_tutorial02(rank, ranks, {'x': x_input}, outputs, launch)
                    loader.assert_called_once_with(variant)
                    ag_bufs[rank].copy_.assert_called_once_with(outputs['gathered'])
                    sig_bufs[rank].fill_.assert_called_once_with(0)
                    if variant == 'cp_engine':
                        mod.cp_engine_producer_all_gather_full_mesh_pull.assert_called_once_with(
                            rank, ranks, local_slice, ag_bufs, torch.cuda.current_stream.return_value, sig_bufs
                        )
                        sig_bufs[rank].__getitem__.assert_not_called()
                    else:
                        expected_dispatch = ranks if variant == 'original' else ranks - 1
                        if variant == 'fixed':
                            sig_bufs[rank].__getitem__.assert_called_once_with(rank)
                            sig_bufs[rank].__getitem__.return_value.fill_.assert_called_once_with(1)
                        else:
                            sig_bufs[rank].__getitem__.assert_not_called()
                        k = mod.nvshmem_device_producer_all_gather_2d_put_block_kernel
                        k.__getitem__.assert_called_once_with((ranks,))
                        k.__getitem__.return_value.assert_called_once_with(
                            ag_bufs[rank], sig_bufs[rank], (512 // ranks) * 512, 2, 1, rank, ranks, expected_dispatch
                        )
                    outputs['gathered'].copy_.assert_called_once_with(ag_bufs[rank])
                    outputs['signal'].copy_.assert_called_once_with(sig_bufs[rank])
                    self.assertEqual(runtime.nvshmem_barrier_all_on_stream.call_count, 2)
                    self.assertEqual(runtime.nvshmem_free_tensor_sync.call_args_list,
                                     [mock.call(sig_bufs[rank]), mock.call(ag_bufs[rank])])
                    runtime.finalize_distributed.assert_called_once()

    def test_verify_pinned_module_and_tampered_triton_dist_utils_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            utils_path, utils_sha = self._write_stub_utils(tmp, b'# tampered triton_dist/utils.py\n')
            td_pkg = types.ModuleType('triton_dist')
            td_pkg.utils = lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError('parent attribute must not shadow triton_dist.utils')
            )
            td_utils = types.ModuleType('triton_dist.utils')
            td_utils.__file__ = str(utils_path)
            td_utils.NVSHMEM_SIGNAL_DTYPE = 'int64'
            td_utils.initialize_distributed = mock.Mock(
                side_effect=AssertionError('entered distributed init after bypassed verify_pinned_module')
            )
            td_utils.finalize_distributed = mock.Mock()
            td_utils.nvshmem_barrier_all_on_stream = mock.Mock()
            td_utils.nvshmem_create_tensor = mock.Mock()
            td_utils.nvshmem_create_tensors = mock.Mock()
            td_utils.nvshmem_free_tensor_sync = mock.Mock()

            self.assertEqual(harness.verify_pinned_module(td_utils, utils_sha, 'triton_dist/utils.py'), utils_sha)
            with self.assertRaisesRegex(ValueError, r'installed triton_dist/utils\.py differs from Triton-distributed 7908e4ea'):
                harness.verify_pinned_module(td_utils, harness.UTILS_SHA256, 'triton_dist/utils.py')
            no_file = types.ModuleType('triton_dist.utils')
            no_file.__file__ = None
            with self.assertRaisesRegex(ValueError, 'no inspectable source file'):
                harness.verify_pinned_module(no_file, harness.UTILS_SHA256, 'triton_dist/utils.py')
            missing_file = types.ModuleType('triton_dist.utils')
            missing_file.__file__ = str(Path(tmp) / 'missing_utils.py')
            with self.assertRaisesRegex(ValueError, 'source file not found'):
                harness.verify_pinned_module(missing_file, harness.UTILS_SHA256, 'triton_dist/utils.py')

            mods = {'torch': mock.MagicMock(), 'triton_dist': td_pkg, 'triton_dist.utils': td_utils}
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2'}), \
                    mock.patch.object(
                        harness, 'pinned_t01_kernel',
                        side_effect=AssertionError('loaded T01 kernel after bypassed verify_pinned_module'),
                    ) as t01_loader, \
                    mock.patch.object(
                        harness, 'pinned_t02_module',
                        side_effect=AssertionError('loaded T02 module after bypassed verify_pinned_module'),
                    ) as t02_loader:
                with self.assertRaisesRegex(
                    ValueError,
                    r'installed triton_dist/utils\.py differs from Triton-distributed 7908e4ea',
                ):
                    harness.run_tutorial01(
                        0, 2,
                        {'send0': object(), 'send1': object()},
                        {'received': object(), 'signal': mock.Mock()},
                        {'variant': 'fixed', **harness.T01_DEFAULTS},
                    )
                with self.assertRaisesRegex(
                    ValueError,
                    r'installed triton_dist/utils\.py differs from Triton-distributed 7908e4ea',
                ):
                    harness.run_tutorial02(
                        0, 2,
                        {'x': mock.MagicMock()},
                        {'gathered': mock.Mock(), 'signal': mock.Mock()},
                        {'variant': 'fixed', 'M': 512, 'N': 512, 'signal_target': 1},
                    )
                t01_loader.assert_not_called()
                t02_loader.assert_not_called()
            td_utils.initialize_distributed.assert_not_called()

    def test_tampered_source_rejected_before_loading_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'tampered.py'
            bad.write_text('raise RuntimeError("must never execute")\n')
            with mock.patch.object(harness, 'definitions') as loader:
                with mock.patch.object(harness, 'tutorial_file', return_value=bad):
                    with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
                        harness.pinned_t01_kernel('original')
                    with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
                        harness.pinned_t02_module('original')
                with mock.patch.object(harness, 'T01_FIXED_REL', bad):
                    with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
                        harness.pinned_t01_kernel('fixed')
                with mock.patch.object(harness, 'T02_FIXED_REL', bad):
                    with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
                        harness.pinned_t02_module('fixed')
                loader.assert_not_called()

    def test_harness_rejects_invalid_launch_arguments(self):
        with self.assertRaisesRegex(ValueError, '2..8 ranks'):
            harness.run_tutorial01(0, 1, {}, {}, {'variant': 'fixed'})
        with self.assertRaisesRegex(ValueError, '2..8 ranks'):
            harness.run_tutorial02(0, 9, {}, {}, {'variant': 'fixed', 'M': 18, 'N': 8})
        with mock.patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '1'}):
            with self.assertRaisesRegex(ValueError, 'LOCAL_WORLD_SIZE'):
                harness.run_tutorial02(0, 2, {}, {}, {'variant': 'fixed', 'M': 8, 'N': 8})
        with self.assertRaisesRegex(ValueError, 'divisible by ranks'):
            harness.run_tutorial02(0, 2, {'x': object()}, {'gathered': object(), 'signal': object()},
                                   {'variant': 'fixed', 'M': 7, 'N': 8})
        with self.assertRaisesRegex(ValueError, 'signal value 1'):
            harness.run_tutorial02(0, 2, {'x': object()}, {'gathered': object(), 'signal': object()},
                                   {'variant': 'cp_engine', 'M': 8, 'N': 8, 'signal_target': 2})


class JudgeEndToEndTests(unittest.TestCase):
    COMMIT = 'c' * 40

    def _run_mock_bundle(self, root, batch=None):
        batch = _small_mock_batch() if batch is None else batch
        (root / 'mock_kernels.py').write_text(MOCK_KERNELS)
        batch_dir = root / 'batch'
        batch_dir.mkdir(exist_ok=True)
        (batch_dir / 'batch.json').write_text(json.dumps(batch, indent=2))
        out_dir = root / 'bundle'
        with mock.patch.object(gpurun_run, 'request_commit', return_value=self.COMMIT):
            rc = gpurun_run.run_batch(batch_dir, out_dir, root=root, env={'gpus': [], 'versions': {}})
        self.assertEqual(rc, 0)
        return batch_dir, out_dir

    def _promote_to_gpu_fixture(self, batch_dir, bundle_dir):
        """Rewrite a disposable mock bundle into the shape of a real sm_90 triton-dist bundle."""
        req = json.loads((batch_dir / 'batch.json').read_text())
        req['requires'] = {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'}
        for test in req['tests']:
            test['launcher'] = 'triton-dist'
            test['frontend'] = 'triton-dist'
            meta_path = bundle_dir / test['id'] / 'meta.json'
            meta = json.loads(meta_path.read_text())
            meta['launcher'] = 'triton-dist'
            meta['platform'] = platform_record(test)
            meta_path.write_text(json.dumps(meta))
        (batch_dir / 'batch.json').write_text(json.dumps(req))
        (bundle_dir / 'env.json').write_text(json.dumps(_h800_env(2)))

    def test_end_to_end_mock_and_gpu_envelope_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir, bundle_dir = self._run_mock_bundle(Path(tmp))
            report = judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT, allow_mock=True)
            self.assertTrue(report['passed'])
            self.assertFalse(report['escalate'])
            verdicts = {t['test']: t['verdict'] for t in report['tests']}
            self.assertEqual(verdicts, {
                'tutorial01/original': 'explorer-match (non-DRF original; reported only)',
                'tutorial01/fixed': 'pass',
                'tutorial02/original': 'explorer-match (non-DRF original; reported only)',
                'tutorial02/fixed': 'pass',
                'tutorial02/cp_engine': 'pass',
            })
            # Without allow_mock, CPU env must be rejected.
            with self.assertRaisesRegex(ValueError, 'missing required'):
                judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT, allow_mock=False)

            # With full H800 sm_90 envelope, strict judgment and CLI succeed.
            self._promote_to_gpu_fixture(batch_dir, bundle_dir)
            strict = judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT)
            self.assertTrue(strict['passed'])
            cli = subprocess.run(
                [sys.executable, str(ROOT / 'experiments/interp_gpu/dist_tutorials/judge.py'),
                 '--batch', str(batch_dir), '--bundle', str(bundle_dir), '--request-commit', self.COMMIT],
                env=gpurun_run.child_env(), text=True, capture_output=True,
            )
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn('PASS (no escalations)', cli.stdout)

            # The environment override is only for mocks. A real request still needs every rank.
            path = bundle_dir / 'tutorial02/cp_engine/meta.json'
            meta = json.loads(path.read_text())
            meta['platform']['nvshmem_transport'][-1].pop()
            path.write_text(json.dumps(meta))
            for allow_mock in (False, True):
                with self.subTest(allow_mock=allow_mock), self.assertRaisesRegex(ValueError, 'invalid platform record'):
                    judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT, allow_mock=allow_mock)

    def test_a8_decision_rule_fails_k1_and_leaves_k2_passing(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir, bundle_dir = self._run_mock_bundle(Path(tmp))
            self._promote_to_gpu_fixture(batch_dir, bundle_dir)
            # Attribute 0 on 1->0 fails K1 (tutorial01/*) naming A8 and 1->0, leaving K2 (tutorial02/*) unaffected.
            for test_id in ('tutorial01/original', 'tutorial01/fixed',
                            'tutorial02/original', 'tutorial02/fixed', 'tutorial02/cp_engine'):
                path = bundle_dir / test_id / 'meta.json'
                meta = json.loads(path.read_text())
                meta['platform']['cudaDevP2PAttrNativeAtomicSupported']['1->0'] = False
                path.write_text(json.dumps(meta))
            report = judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT)
            self.assertFalse(report['passed'])
            by_id = {t['test']: t for t in report['tests']}
            for k1_id in ('tutorial01/original', 'tutorial01/fixed'):
                self.assertTrue(by_id[k1_id]['escalate'])
                self.assertIn('A8', by_id[k1_id]['verdict'])
                self.assertIn('1->0', by_id[k1_id]['verdict'])
            self.assertFalse(by_id['tutorial02/fixed']['escalate'])
            self.assertEqual(by_id['tutorial02/fixed']['verdict'], 'pass')
            self.assertEqual(by_id['tutorial02/cp_engine']['verdict'], 'pass')
            # Missing 1->0 entry rejects the bundle naming A8 and 1->0.
            path = bundle_dir / 'tutorial01/fixed/meta.json'
            meta = json.loads(path.read_text())
            del meta['platform']['cudaDevP2PAttrNativeAtomicSupported']['1->0']
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, r'platform.*A8.*1->0'):
                judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT)

    def _replace_output(self, bundle_dir, test_id, key, new_tensor, repeat_indices=None):
        """Replace stored output tensor (and update meta.json digests cleanly) to simulate a GPU outcome."""
        test_dir = bundle_dir / test_id
        meta_path = test_dir / 'meta.json'
        meta = json.loads(meta_path.read_text())
        out_dir = test_dir / 'out' / key
        new_digest = new_tensor.sha256()
        if repeat_indices is None:
            for old in out_dir.iterdir():
                old.unlink()
            tensorfile.write(out_dir / f'{new_digest}.tensor', new_tensor)
            for rec in meta['runs']:
                rec['outputs'][key] = new_digest
            meta['distinct'][key] = {new_digest: len(meta['runs'])}
        else:
            tensorfile.write(out_dir / f'{new_digest}.tensor', new_tensor)
            counts = {}
            for idx, rec in enumerate(meta['runs']):
                if idx in repeat_indices:
                    rec['outputs'][key] = new_digest
                d = rec['outputs'][key]
                counts[d] = counts.get(d, 0) + 1
            meta['distinct'][key] = counts
            for p in list(out_dir.iterdir()):
                if p.stem not in counts:
                    p.unlink()
        meta_path.write_text(json.dumps(meta))

    def test_outputs_outside_model_allowed_set_are_escalated(self):
        cases = [
            ('tutorial01/fixed', 'rank0/received', 'fp32', (32,), lambda data: struct.pack('<f', 12345.0) + data[4:]),
            ('tutorial01/original', 'rank1/received', 'fp32', (32,), lambda data: data[:-4] + struct.pack('<f', -999.0)),
            ('tutorial01/fixed', 'rank0/signal', 'int64', (4,), lambda _: struct.pack('<4q', 4, 4, 4, 3)),
            ('tutorial02/fixed', 'rank0/gathered', 'fp16', (8, 8), lambda data: bytes.fromhex('ad7e') + data[2:]),
            ('tutorial02/fixed', 'rank1/signal', 'int64', (2,), lambda _: struct.pack('<2q', 1, 0)),
            ('tutorial02/cp_engine', 'rank0/signal', 'int64', (2,), lambda _: struct.pack('<2q', 1, 1)),
        ]
        for test_id, key, dtype, shape, mutate in cases:
            with self.subTest(test_id=test_id, key=key):
                with tempfile.TemporaryDirectory() as tmp:
                    batch_dir, bundle_dir = self._run_mock_bundle(Path(tmp))
                    old_file = next((bundle_dir / test_id / 'out' / key).iterdir())
                    old_tensor = tensorfile.read(old_file)
                    bad_tensor = Tensor(dtype, shape, mutate(old_tensor.data))
                    self._replace_output(bundle_dir, test_id, key, bad_tensor)
                    report = judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT, allow_mock=True)
                    self.assertFalse(report['passed'])
                    self.assertTrue(report['escalate'])
                    entry = next(t for t in report['tests'] if t['test'] == test_id)
                    self.assertTrue(entry['escalate'])
                    self.assertEqual(entry['verdict'], 'escalate: outside model-allowed set')
                    obs = entry['outputs'][key]['observed'][0]
                    self.assertFalse(obs['in_model_allowed'])
                    self.assertIsNotNone(obs['first_diff'])
                    if test_id == 'tutorial02/fixed' and key == 'rank0/gathered':
                        self.assertEqual(obs['compare']['footprint'], 1)
                    if test_id == 'tutorial01/original':
                        self.assertIn('non-DRF', entry['escalation_reasons'][0])
                    rendered = judge.render_report(report)
                    self.assertIn('ESCALATION REQUIRED', rendered)
                    self.assertIn(key, rendered)

    def test_flaky_repeat_and_execution_failures_are_escalated(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir, bundle_dir = self._run_mock_bundle(Path(tmp))
            old_file = next((bundle_dir / 'tutorial01/original/out/rank0/received').iterdir())
            old_tensor = tensorfile.read(old_file)
            bad = Tensor('fp32', (32,), struct.pack('<f', 42.0) + old_tensor.data[4:])
            self._replace_output(bundle_dir, 'tutorial01/original', 'rank0/received', bad, repeat_indices={1})
            manifest_path = bundle_dir / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['tests']['tutorial02/original'] = 'timeout'
            manifest['tests']['tutorial02/cp_engine'] = 'skipped_env'
            manifest_path.write_text(json.dumps(manifest))

            report = judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT, allow_mock=True)
            self.assertFalse(report['passed'])
            self.assertTrue(report['escalate'])
            by_id = {t['test']: t for t in report['tests']}
            self.assertTrue(by_id['tutorial01/original']['flaky'])
            self.assertTrue(by_id['tutorial01/original']['escalate'])
            self.assertEqual(by_id['tutorial02/original']['verdict'], 'escalate: execution failure (timeout)')
            self.assertTrue(by_id['tutorial02/original']['escalate'])
            self.assertEqual(by_id['tutorial02/cp_engine']['verdict'], 'skipped_env')
            self.assertTrue(by_id['tutorial02/cp_engine']['escalate'])
            cli = subprocess.run(
                [sys.executable, str(ROOT / 'experiments/interp_gpu/dist_tutorials/judge.py'),
                 '--batch', str(batch_dir), '--bundle', str(bundle_dir),
                 '--request-commit', self.COMMIT, '--allow-mock'],
                env=gpurun_run.child_env(), text=True, capture_output=True,
            )
            self.assertEqual(cli.returncode, 1)

    def test_integrity_failures_raise_and_cli_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir, bundle_dir = self._run_mock_bundle(Path(tmp))
            self._promote_to_gpu_fixture(batch_dir, bundle_dir)

            # Wrong request commit
            with self.assertRaisesRegex(ValueError, 'request_commit'):
                judge.judge_bundle(batch_dir, bundle_dir, request_commit='a' * 40)

            # sm_80 GPU rejected
            env_path = bundle_dir / 'env.json'
            good_env = json.loads(env_path.read_text())
            bad_gpu = copy.deepcopy(good_env)
            bad_gpu['gpus'][0]['sm'] = 80
            env_path.write_text(json.dumps(bad_gpu))
            with self.assertRaisesRegex(ValueError, 'environment does not satisfy'):
                judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT)

            # Wrong triton_dist version pin rejected
            bad_ver = copy.deepcopy(good_env)
            bad_ver['versions']['triton_dist'] = '3.7.1+git00000000'
            env_path.write_text(json.dumps(bad_ver))
            with self.assertRaisesRegex(ValueError, 'environment does not satisfy'):
                judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT)
            env_path.write_text(json.dumps(good_env))

            # Tampered raw tensor bytes rejected
            tensor_file = next((bundle_dir / 'tutorial01/fixed/out/rank0/received').iterdir())
            orig_bytes = tensor_file.read_bytes()
            tensor_file.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
            with self.assertRaises(ValueError):
                judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT)
            tensor_file.write_bytes(orig_bytes)

            # Missing DONE file rejected (and CLI exits 2)
            (bundle_dir / 'DONE').unlink()
            with self.assertRaisesRegex(ValueError, 'missing DONE'):
                judge.judge_bundle(batch_dir, bundle_dir, request_commit=self.COMMIT)
            cli = subprocess.run(
                [sys.executable, str(ROOT / 'experiments/interp_gpu/dist_tutorials/judge.py'),
                 '--batch', str(batch_dir), '--bundle', str(bundle_dir), '--request-commit', self.COMMIT],
                env=gpurun_run.child_env(), text=True, capture_output=True,
            )
            self.assertEqual(cli.returncode, 2)


if __name__ == '__main__':
    unittest.main()
