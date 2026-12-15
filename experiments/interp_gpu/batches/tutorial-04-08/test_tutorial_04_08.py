#!/usr/bin/env python3
"""CPU-only unit tests for the `tutorial-04-08` batch, harness, model, and judge."""
import contextlib
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / 'scripts'
for p in (str(ROOT), str(SCRIPTS), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import run as gpurun_run  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

COMMIT = 'c' * 40


class FakeTensor:
    """Minimal tensor stand-in to exercise harness control flow without torch/GPU."""
    device = 'cuda:0'

    def __init__(self, shape, dtype='bf16', tag=()):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.tag = tag
        self.copied_from = None

    def contiguous(self):
        return self

    def zero_(self):
        return self

    def to(self, dtype):
        return FakeTensor(self.shape, dtype, (*self.tag, 'to'))

    def view(self, *shape):
        if shape == (-1,):
            return FakeTensor((tensorfile.count(self.shape),), self.dtype, (*self.tag, 'flat'))
        return FakeTensor(shape, self.dtype, (*self.tag, 'view'))

    def reshape(self, *shape):
        if -1 in shape:
            known = 1
            for d in shape:
                if d != -1:
                    known *= d
            total = tensorfile.count(self.shape)
            shape = tuple(total // known if d == -1 else d for d in shape)
        return FakeTensor(shape, self.dtype, (*self.tag, 'reshape'))

    def flatten(self):
        return FakeTensor((tensorfile.count(self.shape),), self.dtype, (*self.tag, 'flatten'))

    def sum(self, dim=1):
        return FakeTensor((self.shape[0],), 'int32', (*self.tag, 'sum'))

    def tolist(self):
        return [2, 2]

    def repeat_interleave(self, count, dim=0):
        if dim != 0:
            raise ValueError('unexpected repeat_interleave dim')
        return FakeTensor((self.shape[0] * count, *self.shape[1:]), self.dtype, (*self.tag, f'rep{count}'))

    def copy_(self, src):
        self.copied_from = src
        return self

    def __getitem__(self, idx):
        if isinstance(idx, int):
            return FakeTensor(self.shape[1:], self.dtype, (*self.tag, idx))
        if isinstance(idx, slice):
            start = 0 if idx.start is None else idx.start
            stop = self.shape[0] if idx.stop is None else idx.stop
            return FakeTensor((stop - start, *self.shape[1:]), self.dtype, (*self.tag, f'{start}:{stop}'))
        if isinstance(idx, tuple) and len(idx) == 2:
            r, c = idx
            rows = self.shape[0] if isinstance(r, slice) and r.stop is None else (
                (r.stop - (r.start or 0)) if isinstance(r, slice) else 1)
            cols = self.shape[1] if isinstance(c, slice) and c.stop is None else (
                (c.stop - (c.start or 0)) if isinstance(c, slice) else 1)
            return FakeTensor((rows, cols), self.dtype, (*self.tag, 'slice2d'))
        return FakeTensor((2,), self.dtype, (*self.tag, 'index'))

    def __mul__(self, other):
        return self

    def __sub__(self, other):
        return self


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def _build_valid_bundle(bundle_dir, batch=None, commit=COMMIT):
    """Build a complete, valid synthetic protocol-v1 dist bundle matching the model."""
    batch = gpurun_run.load_batch(HERE) if batch is None else batch
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _write_json(bundle_dir / 'env.json', {
        'python': '3.11.17',
        'os': 'Ubuntu 20.04.6 LTS',
        'kernel': '5.15.0',
        'nodes': 1,
        'cuda': '12.6',
        'driver': '565.57.01',
        'gpus': [
            {'name': 'NVIDIA H800 PCIe', 'sm': 90},
            {'name': 'NVIDIA H800 PCIe', 'sm': 90},
        ],
        'versions': {
            'torch': '2.8.0+cu126',
            'triton': '3.7.1',
            'triton_dist': '3.7.1+git7908e4ea',
            'tilelang': None,
            'nvshmem_library': '3.6.5',
            'nvshmem_bindings': '0.3.0',
        },
    })
    manifest_tests = {}
    for test in batch['tests']:
        tid = test['id']
        manifest_tests[tid] = 'ok'
        model = judge.model_allowed_outputs(test)
        tdir = bundle_dir / tid
        outputs_map = {}
        distinct_map = {}
        for rank in range(test['ranks']):
            for spec in test['outputs']:
                name = spec['name']
                key = f'rank{rank}/{name}'
                ref = model['allowed'][rank][name][0]
                digest = ref.sha256()
                out_path = tdir / 'out' / key / (digest + '.tensor')
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tensorfile.write(out_path, ref)
                outputs_map[key] = digest
                distinct_map[key] = {digest: test['repeats']}
        runs = [{
            'status': 'ok',
            'exit_code': 0,
            'wall_time_s': 0.5,
            'rank_status': ['ok'] * test['ranks'],
            'outputs': dict(outputs_map),
        } for _ in range(test['repeats'])]
        meta = {
            'platform': platform_record(test),
            'status': 'ok',
            'ranks': test['ranks'],
            'launcher': test['launcher'],
            'repeats': test['repeats'],
            'wall_time_s': 0.5 * test['repeats'],
            'inputs': {
                s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
                for s in test['inputs']
            },
            'runs': runs,
            'distinct': distinct_map,
        }
        _write_json(tdir / 'meta.json', meta)
    _write_json(bundle_dir / 'manifest.json', {
        'batch_id': batch['batch_id'],
        'protocol': 1,
        'mode': 'dist',
        'request_commit': commit,
        'started': '2026-12-14T00:00:00Z',
        'finished': '2026-12-14T00:01:00Z',
        'env_mismatch': [],
        'limits_exceeded': [],
        'tests': manifest_tests,
    })
    (bundle_dir / 'DONE').write_text('')
    return batch


def _replace_output(bundle_dir, test_id, key, new_tensor, repeat_indices=None):
    """Replace output tensor for `key` on selected repeats (default: all repeats)."""
    tdir = Path(bundle_dir) / test_id
    meta_path = tdir / 'meta.json'
    meta = json.loads(meta_path.read_text())
    digest = new_tensor.sha256()
    out_path = tdir / 'out' / key / (digest + '.tensor')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensorfile.write(out_path, new_tensor)
    targets = range(len(meta['runs'])) if repeat_indices is None else repeat_indices
    for idx in targets:
        meta['runs'][idx]['outputs'][key] = digest
    counts = {}
    for rec in meta['runs']:
        d = rec['outputs'][key]
        counts[d] = counts.get(d, 0) + 1
    meta['distinct'][key] = counts
    meta_path.write_text(json.dumps(meta, indent=2))
    return digest


class BatchManifestTests(unittest.TestCase):
    def test_batch_json_validates_with_gpurun_and_matches_generator(self):
        loaded = gpurun_run.load_batch(HERE)
        generated = judge.build_batch_spec()
        self.assertEqual(loaded, generated)
        self.assertEqual(loaded['protocol'], 1)
        self.assertEqual(loaded['batch_id'], 'tutorial-04-08')
        self.assertEqual(loaded['mode'], 'dist')
        self.assertEqual(loaded['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})
        ids = [t['id'] for t in loaded['tests']]
        self.assertEqual(ids, [
            'tutorial04/normal', 'tutorial04/boundary', 'tutorial04/special',
            'tutorial08/normal', 'tutorial08/boundary', 'tutorial08/special',
        ])
        for test in loaded['tests']:
            self.assertEqual(test['ranks'], 2)
            self.assertEqual(test['repeats'], 5)
            self.assertEqual(test['launcher'], 'triton-dist')
            self.assertEqual(test['frontend'], 'triton-dist')
            entry = gpurun_run.load_entry(test['entry'], ROOT)
            self.assertTrue(callable(entry))
            for spec in test['inputs']:
                tensor = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
                self.assertEqual(tensor.sha256(), spec['sha256'])


class HarnessTests(unittest.TestCase):
    def test_checked_refuses_modified_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / harness.T04_FILE
            bad.write_text('raise RuntimeError("must not execute")')
            with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                harness.checked(bad, harness.T04_SHA256, 'tutorial 04')

    def test_unsupported_tutorial_and_rank_count_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unsupported tutorial'):
            harness.run(0, 2, {}, {}, {'tutorial': '99'})
        with self.assertRaisesRegex(ValueError, 'expects ranks=2'):
            harness.run(0, 4, {}, {}, {'tutorial': '04', 'M': 8, 'N': 128, 'G': 8, 'topk': 2, 'rounds': 1})
        with self.assertRaisesRegex(ValueError, 'expects ranks=2'):
            harness.run(0, 4, {}, {}, {'tutorial': '08', 'M': 256, 'N': 512, 'K_local': 64, 'BLOCK_M': 128,
                                       'BLOCK_N': 256, 'BLOCK_K': 64, 'GROUP_M': 8, 'stages': 3,
                                       'row_repeat': 32, 'col_repeat': 64})

    def test_harness_t04_mock_execution(self):
        batch = gpurun_run.load_batch(HERE)
        test = batch['tests'][0]  # tutorial04/normal
        with tempfile.TemporaryDirectory() as tmp:
            t04_file = Path(tmp) / harness.T04_FILE
            t04_file.write_text(
                'CALLS = []\n'
                'def splits_to_cumsum(s): return s\n'
                'def calc_gather_index(e, st, ed): return e.flatten()\n'
                'class _K:\n'
                '    def __getitem__(self, grid):\n'
                '        def _launch(*args, **kw):\n'
                '            CALLS.append((grid, kw["MODE"], kw["call_count"], kw["act_pos"], kw["rank"]))\n'
                '        return _launch\n'
                'all_to_all_kernel = _K()\n'
            )
            fake_torch = MagicMock()
            fake_torch.bfloat16 = 'bf16'
            fake_torch.float32 = 'fp32'
            fake_torch.int32 = 'int32'
            fake_torch.cuda.current_device.return_value = 1
            fake_torch.bincount.side_effect = lambda x, minlength: FakeTensor((minlength,), 'int32', ('bincount',))
            fake_torch.index_select.side_effect = lambda t, dim, index: FakeTensor((16, 128), 'bf16', ('scattered',))
            fake_torch.arange.side_effect = lambda *a, **kw: FakeTensor((2,), 'int32', ('arange',))
            fake_torch.concat.side_effect = lambda vec: FakeTensor((4, 128), 'bf16', ('concat',))
            fake_torch.tensor.side_effect = lambda vals, dtype: vals

            td_pkg = types.ModuleType('triton_dist')
            td_utils = MagicMock()
            td_utils.NVSHMEM_SIGNAL_DTYPE = 'int64'
            group = td_utils.initialize_distributed.return_value
            group.rank.return_value, group.size.return_value = 1, 2
            td_utils.nvshmem_create_tensor.side_effect = lambda shape, dtype: FakeTensor(shape, dtype, ('symm',))
            td_pkg.utils = td_utils

            inputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['inputs']}
            outputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['outputs']}

            out_buf = io.StringIO()
            with patch.dict(sys.modules, {'torch': fake_torch, 'triton_dist': td_pkg, 'triton_dist.utils': td_utils}), \
                 patch.dict(os.environ, RANK='1', WORLD_SIZE='2', LOCAL_WORLD_SIZE='2', LOCAL_RANK='1'), \
                 patch.object(harness, 'tutorial_path', return_value=t04_file), \
                 patch.object(harness, 'T04_SHA256', sha256(t04_file.read_bytes()).hexdigest()), \
                 contextlib.redirect_stdout(out_buf):
                harness.run(1, 2, inputs, outputs, test['launch'])
                calls = list(sys.modules['veritile_t04_pinned'].CALLS)

            self.assertEqual(calls, [
                ((2,), 0, 2, 0, 1), ((2,), 1, 3, 0, 1),
                ((2,), 0, 4, 1, 1), ((2,), 1, 5, 1, 1),
                ((2,), 0, 6, 0, 1), ((2,), 1, 7, 0, 1),
            ])
            self.assertEqual(td_utils.nvshmem_create_tensor.call_count, 7)
            self.assertEqual(td_utils.nvshmem_free_tensor_sync.call_count, 7)
            td_utils.finalize_distributed.assert_called_once_with()
            self.assertEqual(outputs['topology'].copied_from, [1, 2, 2, 1, 1, 1])
            for name in ('gather_index', 'dispatch_splits', 'dispatch_buf', 'combined'):
                self.assertIsNotNone(outputs[name].copied_from, f'{name} was not written')

    def test_harness_t08_mock_execution(self):
        batch = gpurun_run.load_batch(HERE)
        test = batch['tests'][4]  # tutorial08/boundary (K_local=72)
        with tempfile.TemporaryDirectory() as tmp:
            t08_file = Path(tmp) / harness.T08_FILE
            rs_file = Path(tmp) / 'reduce_scatter.py'
            rs_file.write_text('# stub rs\n')
            t08_file.write_text(
                'SEEN = {}\n'
                'class _Barrier:\n'
                '    def __init__(self): self.freed = False\n'
                '    def finalize(self): self.freed = True\n'
                'class _RSCtx:\n'
                '    def __init__(self):\n'
                '        self.reset_called = 0\n'
                '        self.barrier = _Barrier()\n'
                '    def reset_barriers(self): self.reset_called += 1\n'
                'class _Ctx:\n'
                '    def __init__(self):\n'
                '        self.rs_ctx = _RSCtx()\n'
                '        self.freed = False\n'
                '    def finalize(self): self.freed = True\n'
                'def create_gemm_rs_context(M, N, rank, ranks, local, dtype, stream, **kw):\n'
                '    SEEN["ctx_args"] = (M, N, rank, ranks, local, kw)\n'
                '    SEEN["ctx"] = _Ctx()\n'
                '    return SEEN["ctx"]\n'
                'def gemm_rs_multi_node(a, b, ctx):\n'
                '    SEEN["shapes"] = (a.shape, b.shape)\n'
                '    return a\n'
            )
            fake_torch = MagicMock()
            fake_torch.bfloat16 = 'bf16'
            fake_torch.int32 = 'int32'
            fake_torch.cuda.current_device.return_value = 0
            fake_torch.tensor.side_effect = lambda vals, dtype: vals

            rs_mod = types.ModuleType('triton_dist.kernels.nvidia.reduce_scatter')
            rs_mod.__file__ = str(rs_file)
            td_pkg = types.ModuleType('triton_dist')
            td_kernels = types.ModuleType('triton_dist.kernels')
            td_nvidia = types.ModuleType('triton_dist.kernels.nvidia')
            td_nv_utils = MagicMock()
            td_nv_utils.has_fullmesh_nvlink.return_value = True
            td_utils = MagicMock()
            group = td_utils.initialize_distributed.return_value
            group.rank.return_value, group.size.return_value = 0, 2
            td_pkg.nv_utils = td_nv_utils
            td_pkg.utils = td_utils
            td_pkg.kernels = td_kernels
            td_kernels.nvidia = td_nvidia
            td_nvidia.reduce_scatter = rs_mod

            inputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['inputs']}
            outputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['outputs']}

            out_buf = io.StringIO()
            with patch.dict(sys.modules, {
                'torch': fake_torch, 'triton_dist': td_pkg, 'triton_dist.utils': td_utils,
                'triton_dist.nv_utils': td_nv_utils, 'triton_dist.kernels': td_kernels,
                'triton_dist.kernels.nvidia': td_nvidia,
                'triton_dist.kernels.nvidia.reduce_scatter': rs_mod,
            }), patch.dict(os.environ, RANK='0', WORLD_SIZE='2', LOCAL_WORLD_SIZE='2', LOCAL_RANK='0'), \
                 patch.object(harness, 'tutorial_path', return_value=t08_file), \
                 patch.object(harness, 'T08_SHA256', sha256(t08_file.read_bytes()).hexdigest()), \
                 patch.object(harness, 'RS_SHA256', sha256(rs_file.read_bytes()).hexdigest()), \
                 contextlib.redirect_stdout(out_buf):
                harness.run(0, 2, inputs, outputs, test['launch'])
                seen = dict(sys.modules['veritile_t08_pinned'].SEEN)

            self.assertEqual(seen['shapes'], ((256, 72), (512, 72)))
            self.assertEqual(seen['ctx'].rs_ctx.reset_called, 1)
            self.assertTrue(seen['ctx'].freed)
            self.assertTrue(seen['ctx'].rs_ctx.barrier.freed)
            td_utils.finalize_distributed.assert_called_once_with()
            self.assertEqual(outputs['topology'].copied_from, [0, 2, 2, 1, 0, 0])
            self.assertIsNotNone(outputs['reduced'].copied_from)


class ModelAndJudgeTests(unittest.TestCase):
    def test_model_explores_schedules_for_both_tutorials(self):
        batch = gpurun_run.load_batch(HERE)
        t04 = judge.model_allowed_outputs(batch['tests'][0])
        self.assertEqual(t04['schedules_explored'], 24)
        for rank in (0, 1):
            for name in ('topology', 'gather_index', 'dispatch_splits', 'dispatch_buf', 'combined'):
                self.assertEqual(len(t04['allowed'][rank][name]), 1)
        t08 = judge.model_allowed_outputs(batch['tests'][3])
        self.assertEqual(t08['schedules_explored'], 16)
        for rank in (0, 1):
            self.assertGreaterEqual(len(t08['allowed'][rank]['reduced']), 1)

    def test_pass_verdict_and_cli_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertTrue(report['passed'])
            self.assertEqual(report['tutorials']['04'], {'verdict': 'pass', 'classes': []})
            self.assertEqual(report['tutorials']['08'], {'verdict': 'pass', 'classes': []})
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), '--request-commit', COMMIT])
            self.assertEqual(rc, 0)
            self.assertIn('| Tutorial 04 | pass | — |', buf.getvalue())
            self.assertIn('| Tutorial 08 | pass | — |', buf.getvalue())

    def test_classified_mismatch_semantics_t04_and_t08(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            batch = _build_valid_bundle(bundle)
            # Corrupt one BF16 element in T04 combined output (rank 0).
            t04_test = batch['tests'][0]
            t04_ref = judge.model_allowed_outputs(t04_test)['allowed'][0]['combined'][0]
            bad_t04 = Tensor(t04_ref.dtype, t04_ref.shape, b'\x80\x3f' + t04_ref.data[2:])
            _replace_output(bundle, 'tutorial04/normal', 'rank0/combined', bad_t04)

            # Corrupt T08 reduced output with sentinel bytes (footprint violation).
            t08_spec = batch['tests'][3]['outputs'][1]
            sentinel_t08 = tensorfile.filled(t08_spec['dtype'], t08_spec['shape'], t08_spec['sentinel'])
            _replace_output(bundle, 'tutorial08/normal', 'rank1/reduced', sentinel_t08)

            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            self.assertEqual(report['tutorials']['04']['verdict'], 'mismatch')
            self.assertIn('semantics', report['tutorials']['04']['classes'])
            self.assertEqual(report['tutorials']['08']['verdict'], 'mismatch')
            self.assertIn('semantics', report['tutorials']['08']['classes'])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), '--request-commit', COMMIT, '--json'])
            self.assertEqual(rc, 1)
            parsed = json.loads(buf.getvalue())
            self.assertFalse(parsed['passed'])

    def test_classified_mismatch_t08_tolerance_vs_torn_band(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            batch = _build_valid_bundle(bundle)
            t08_test = batch['tests'][3]
            ref = judge.model_allowed_outputs(t08_test)['allowed'][0]['reduced'][0]
            vals, _ = interp_compare.decode(ref)
            # Perturb every element in band (0, 0) uniformly by +2.5% of max magnitude (outside 1% gate, inside 5% tolerance band).
            v0 = vals[0]
            bumped = v0 + (0.03 * abs(v0) + 0.04)
            bumped_bytes = judge._bf16_bytes(bumped)
            raw = bytearray(ref.data)
            for r in range(32):
                for c in range(64):
                    idx = (r * 512 + c) * 2
                    raw[idx:idx + 2] = bumped_bytes
            tol_tensor = Tensor(ref.dtype, ref.shape, bytes(raw))
            _replace_output(bundle, 'tutorial08/normal', 'rank0/reduced', tol_tensor)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            entry = next(t for t in report['tests'] if t['id'] == 'tutorial08/normal')
            self.assertEqual(entry['classes'], ['tolerance'])

            # Now tear a single element inside the band -> must classify as semantics (band_replication).
            raw_torn = bytearray(ref.data)
            raw_torn[0:2] = judge._bf16_bytes(vals[0] + 0.001 if abs(vals[0]) < 1 else vals[0] * 1.005)
            # Ensure it actually differs in bytes from ref.element(0).
            if raw_torn[0:2] == ref.data[0:2]:
                bits = struct.unpack('<H', ref.data[0:2])[0] ^ 1
                raw_torn[0:2] = struct.pack('<H', bits)
            torn = Tensor(ref.dtype, ref.shape, bytes(raw_torn))
            _replace_output(bundle, 'tutorial08/normal', 'rank0/reduced', torn)
            report2 = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            entry2 = next(t for t in report2['tests'] if t['id'] == 'tutorial08/normal')
            self.assertEqual(entry2['classes'], ['semantics'])

    def test_classified_mismatch_flaky_and_environment_and_liveness(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            batch = _build_valid_bundle(bundle)
            # Make repeat 4 of tutorial04/boundary differ -> flaky + semantics.
            ref_b = judge.model_allowed_outputs(batch['tests'][1])['allowed'][1]['gather_index'][0]
            bad_g = Tensor(ref_b.dtype, ref_b.shape, (99).to_bytes(4, 'little', signed=True) + ref_b.data[4:])
            _replace_output(bundle, 'tutorial04/boundary', 'rank1/gather_index', bad_g, repeat_indices=[4])

            # Make topology wrong on tutorial04/special -> environment.
            bad_topo = judge._int32_tensor([0, 2, 1, 2, 0, 0])
            _replace_output(bundle, 'tutorial04/special', 'rank0/topology', bad_topo)

            # Mark tutorial08/special as timeout -> liveness.
            manifest_path = bundle / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['tests']['tutorial08/special'] = 'timeout'
            manifest_path.write_text(json.dumps(manifest))
            path = bundle / 'tutorial08/special/meta.json'
            meta = json.loads(path.read_text())
            meta.update(status='timeout', runs=[])
            _write_json(path, meta)

            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            by_id = {t['id']: t for t in report['tests']}
            self.assertEqual(by_id['tutorial04/boundary']['classes'], ['flaky', 'semantics'])
            self.assertEqual(by_id['tutorial04/special']['classes'], ['environment'])
            self.assertEqual(by_id['tutorial08/special']['classes'], ['liveness'])

    def test_missing_platform_rejects_prospective_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)
            path = bundle / 'tutorial08/normal/meta.json'
            meta = json.loads(path.read_text())
            meta.pop('platform')
            _write_json(path, meta)
            with self.assertRaisesRegex(judge.BundleError, 'platform'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)

    def test_missing_or_corrupt_bundle_raises_bundle_error_and_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)

            # 1. Missing DONE.
            (bundle / 'DONE').unlink()
            with self.assertRaisesRegex(judge.BundleError, 'missing DONE'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                self.assertEqual(judge.main([str(bundle), '--request-commit', COMMIT]), 2)
            (bundle / 'DONE').write_text('')

            # 2. Request commit mismatch.
            with self.assertRaisesRegex(judge.BundleError, 'request_commit mismatch'):
                judge.judge_bundle(HERE, bundle, request_commit='d' * 40)

            # 3. Corrupt tensor bytes (hash mismatch).
            meta_path = bundle / 'tutorial04/normal/meta.json'
            meta = json.loads(meta_path.read_text())
            digest = meta['runs'][0]['outputs']['rank0/combined']
            tpath = bundle / 'tutorial04/normal/out/rank0/combined' / (digest + '.tensor')
            orig_bytes = tpath.read_bytes()
            tpath.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
            with self.assertRaisesRegex(judge.BundleError, 'corrupt tensor'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            tpath.write_bytes(orig_bytes)

            # 4. Inconsistent distinct counts.
            meta['distinct']['rank0/combined'][digest] -= 1
            meta_path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(judge.BundleError, 'distinct repeat counts'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            meta['distinct']['rank0/combined'][digest] += 1
            meta_path.write_text(json.dumps(meta))

            # 5. Input hash mismatch in meta.json.
            meta['inputs']['tokens']['match'] = False
            meta_path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(judge.BundleError, 'input hash check mismatch'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            meta['inputs']['tokens']['match'] = True
            meta_path.write_text(json.dumps(meta))

            # 6. Environment mismatch (only 1 GPU in env.json).
            env_path = bundle / 'env.json'
            env_data = json.loads(env_path.read_text())
            env_data['gpus'] = env_data['gpus'][:1]
            env_path.write_text(json.dumps(env_data))
            with self.assertRaisesRegex(judge.BundleError, 'env.json fails batch requires'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)


if __name__ == '__main__':
    unittest.main()
