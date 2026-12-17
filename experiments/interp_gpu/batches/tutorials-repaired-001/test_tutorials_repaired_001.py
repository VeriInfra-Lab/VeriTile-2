#!/usr/bin/env python3
"""CPU-only unit tests for protocol-1 GPU batch `tutorials-repaired-001` (Issue #1867)."""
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

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import platform_facts, run as gpurun_run  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

COMMIT = 'a' * 40
T08_MANDATORY_PHRASE = 'our own newly written single-CTA fused ring, not the upstream form'


class FakeTensor:
    """Minimal tensor stand-in to exercise harness control flow without torch/GPU."""
    device = 'cuda:0'

    def __init__(self, shape, dtype='bf16', tag=()):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.tag = tag
        self.copied_from = None
        self.filled = []

    def numel(self):
        return tensorfile.count(self.shape)

    def contiguous(self):
        return self

    def zero_(self):
        self.filled.append(0)
        return self

    def fill_(self, value):
        self.filled.append(value)
        return self

    def to(self, dtype):
        return FakeTensor(self.shape, dtype, (*self.tag, 'to'))

    def view(self, *shape):
        if shape == (-1,):
            return FakeTensor((self.numel(),), self.dtype, (*self.tag, 'flat'))
        return FakeTensor(shape, self.dtype, (*self.tag, 'view'))

    def reshape(self, *shape):
        if -1 in shape:
            known = 1
            for d in shape:
                if d != -1:
                    known *= d
            total = self.numel()
            shape = tuple(total // known if d == -1 else d for d in shape)
        return FakeTensor(shape, self.dtype, (*self.tag, 'reshape'))

    def flatten(self):
        return FakeTensor((self.numel(),), self.dtype, (*self.tag, 'flatten'))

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
                (r.stop - (r.start or 0)) if isinstance(r, slice) else 1
            )
            cols = self.shape[1] if isinstance(c, slice) and c.stop is None else (
                (c.stop - (c.start or 0)) if isinstance(c, slice) else 1
            )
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
    """Build a complete, valid synthetic protocol-1 dist bundle matching all references."""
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
        if test['launcher'] == judge.LOGICAL_LAUNCHER:
            meta.update(
                topology='logical-nodes',
                logical_nodes=test['logical_nodes'],
                local_ranks=test['ranks'] // test['logical_nodes'],
            )
        _write_json(tdir / 'meta.json', meta)
    _write_json(bundle_dir / 'manifest.json', {
        'batch_id': batch['batch_id'],
        'protocol': 1,
        'mode': 'dist',
        'request_commit': commit,
        'started': '2026-12-16T00:00:00Z',
        'finished': '2026-12-16T00:01:00Z',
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
    def test_batch_json_validates_and_matches_generator(self):
        loaded = gpurun_run.load_batch(HERE)
        generated = judge.build_batch_spec()
        self.assertEqual(loaded, generated)
        self.assertEqual(loaded['protocol'], 1)
        self.assertEqual(loaded['batch_id'], 'tutorials-repaired-001')
        self.assertEqual(loaded['mode'], 'dist')
        self.assertIsNone(loaded['supersedes'])
        self.assertEqual(loaded['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})

        ids = [t['id'] for t in loaded['tests']]
        self.assertEqual(ids, [
            't03/fixed/one_node/push_1d',
            't03/fixed/one_node/push_2d',
            't03/fixed/logical_nodes/push_1d',
            't03/fixed/logical_nodes/push_2d',
            't03/chunked/logical_nodes/push_1d',
            't03/chunked/logical_nodes/push_2d',
            't04/fixed/normal',
            't04/fixed/boundary',
            't06/fixed/one_node',
            't06/fixed/logical_nodes',
            't08/mesh_fixed/normal',
            't08/mesh_fixed/boundary',
            't08/ring_repaired/normal',
            't08/ring_repaired/boundary',
        ])
        for test in loaded['tests']:
            self.assertEqual(test['ranks'], 2)
            self.assertEqual(test['repeats'], 3)
            self.assertEqual(test['frontend'], 'triton-dist')
            entry = gpurun_run.load_entry(test['entry'], ROOT)
            self.assertTrue(callable(entry))
            for spec in test['inputs']:
                tensor = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
                self.assertEqual(tensor.sha256(), spec['sha256'])

    def test_pinned_repaired_files_match_sha256(self):
        pins = [
            (harness.T03_FIXED_PATH, harness.T03_FIXED_SHA256, 'T03 fixed'),
            (harness.T03_CHUNKED_PATH, harness.T03_CHUNKED_SHA256, 'T03 chunked'),
            (harness.T04_FIXED_PATH, harness.T04_FIXED_SHA256, 'T04 fixed'),
            (harness.T06_FIXED_PATH, harness.T06_FIXED_SHA256, 'T06 fixed'),
            (harness.T08_MESH_FIXED_PATH, harness.T08_MESH_FIXED_SHA256, 'T08 mesh fixed'),
            (harness.T08_RS_MESH_FIXED_PATH, harness.T08_RS_MESH_FIXED_SHA256, 'T08 rs mesh fixed'),
            (harness.T08_RING_REPAIRED_PATH, harness.T08_RING_REPAIRED_SHA256, 'T08 ring repaired'),
        ]
        for path, digest, label in pins:
            self.assertTrue(path.is_file(), f'missing pinned file {path}')
            self.assertEqual(harness.verify_pinned_file(path, digest, label), path)

    def test_t08_mandatory_wording_present_everywhere(self):
        for filename in ('batch.json', 'harness.py', 'judge.py', 'README.md'):
            text = (HERE / filename).read_text(encoding='utf-8')
            self.assertIn(
                T08_MANDATORY_PHRASE,
                text,
                f'{filename} must explicitly state that T08 ring_reduce_scatter_repaired.py is '
                f'"{T08_MANDATORY_PHRASE}"',
            )

    def test_a8_classification_matches_ledger_rows(self):
        batch = gpurun_run.load_batch(HERE)
        for test in batch['tests']:
            tut = test['launch']['tutorial']
            cites = platform_facts.test_cites_a8(batch, test)
            if tut == '06':
                self.assertTrue(cites, f"{test['id']} must cite A8")
                self.assertEqual(platform_facts.test_a8_links(batch, test), ['0->1', '1->0'])
            else:
                self.assertFalse(cites, f"{test['id']} should not cite A8")


class HarnessTests(unittest.TestCase):
    def test_verify_pinned_file_rejects_modified_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'tampered.py'
            bad.write_text('raise RuntimeError("must not execute")\n')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                harness.verify_pinned_file(bad, harness.T04_FIXED_SHA256, 'T04 fixed')

    def test_invalid_selectors_and_arguments_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unsupported tutorial'):
            harness.run(0, 2, {}, {}, {'tutorial': '99'})
        with self.assertRaisesRegex(ValueError, 'unsupported T03 variant'):
            harness.run(0, 2, {}, {}, {'tutorial': '03', 'variant': 'orig', 'kernel': 'push_1d'})
        with self.assertRaisesRegex(ValueError, 'unsupported T03 kernel'):
            harness.run(0, 2, {}, {}, {'tutorial': '03', 'variant': 'fixed', 'kernel': 'push_3d'})
        with self.assertRaisesRegex(ValueError, 'online_quant_fp8=False'):
            harness.run(0, 2, {}, {}, {
                'tutorial': '04', 'M': 8, 'N': 128, 'G': 8, 'topk': 2, 'rounds': 1, 'online_quant_fp8': True,
            })
        with self.assertRaisesRegex(ValueError, 'expects ranks=2'):
            harness.run(0, 4, {}, {}, {'tutorial': '06', 'variant': 'fixed'})
        with self.assertRaisesRegex(ValueError, 'unsupported T08 variant'):
            harness.run(0, 2, {}, {}, {'tutorial': '08', 'variant': 'upstream_ring'})
        with self.assertRaisesRegex(ValueError, 'ring_block_size'):
            harness.run(0, 2, {}, {}, {
                'tutorial': '08', 'variant': 'ring_repaired',
                'M': 256, 'N': 512, 'K_local': 64, 'BLOCK_M': 128, 'BLOCK_N': 256,
                'BLOCK_K': 64, 'GROUP_M': 8, 'stages': 3, 'row_repeat': 32, 'col_repeat': 64,
                'ring_block_size': 300,
            })

    def test_harness_t03_mock_execution(self):
        batch = gpurun_run.load_batch(HERE)
        test = next(t for t in batch['tests'] if t['id'] == 't03/chunked/logical_nodes/push_2d')
        with tempfile.TemporaryDirectory() as tmp:
            t03_file = Path(tmp) / '03-inter-node-allgather-chunked.py'
            t03_file.write_text(
                'from dataclasses import dataclass\n'
                '@dataclass\n'
                'class AllGatherContext:\n'
                '    rank: int\n'
                '    node: int\n'
                '    num_ranks: int\n'
                '    num_nodes: int\n'
                '    symm_signals: object\n'
                '    signal_value: int = 15\n'
                'def all_gather_push_2d(ctx, buf):\n'
                '    ctx.called = (ctx.rank, ctx.node, ctx.num_ranks, ctx.num_nodes, len(ctx.symm_signals))\n'
                '    return buf\n'
                'raise AssertionError("top-level script body must NOT execute under load_definitions")\n'
            )
            fake_torch = MagicMock()
            fake_torch.int8 = 'int8'
            fake_torch.int32 = 'int32'
            fake_torch.cuda.current_device.return_value = 0
            fake_torch.tensor.side_effect = lambda vals, dtype: vals

            td_pkg = types.ModuleType('triton_dist')
            td_utils = MagicMock()
            td_utils.NVSHMEM_SIGNAL_DTYPE = 'int64'
            group = td_utils.initialize_distributed.return_value
            group.rank.return_value, group.size.return_value = 1, 2
            created = []

            def _create(shape, dtype):
                t = FakeTensor(shape, dtype, ('symm',))
                created.append(t)
                return t

            td_utils.nvshmem_create_tensor.side_effect = _create
            td_pkg.utils = td_utils

            inputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['inputs']}
            outputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['outputs']}

            out_buf = io.StringIO()
            with patch.dict(sys.modules, {'torch': fake_torch, 'triton_dist': td_pkg, 'triton_dist.utils': td_utils}), \
                 patch.dict(os.environ, RANK='1', WORLD_SIZE='2', LOCAL_WORLD_SIZE='1', LOCAL_RANK='0'), \
                 patch.object(harness, 'T03_CHUNKED_PATH', t03_file), \
                 patch.object(harness, 'T03_CHUNKED_SHA256', sha256(t03_file.read_bytes()).hexdigest()), \
                 contextlib.redirect_stdout(out_buf):
                harness.run(1, 2, inputs, outputs, test['launch'])

            self.assertEqual(len(created), 3)
            self.assertEqual(created[1].shape, (2,))
            self.assertEqual(created[1].filled, [0])
            self.assertEqual(created[2].shape, (2,))
            self.assertEqual(created[2].filled, [0])
            self.assertEqual(td_utils.nvshmem_free_tensor_sync.call_count, 3)
            self.assertEqual(td_utils.nvshmem_barrier_all_on_stream.call_count, 2)
            td_utils.finalize_distributed.assert_called_once_with()
            self.assertEqual(outputs['topology'].copied_from, [1, 2, 1, 2, 0, 0])
            self.assertIs(outputs['gathered'].copied_from, created[0])

    def test_harness_t04_mock_execution(self):
        batch = gpurun_run.load_batch(HERE)
        test = next(t for t in batch['tests'] if t['id'] == 't04/fixed/normal')
        with tempfile.TemporaryDirectory() as tmp:
            t04_file = Path(tmp) / '04-deepseek-infer-all2all-fixed.py'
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
                 patch.object(harness, 'T04_FIXED_PATH', t04_file), \
                 patch.object(harness, 'T04_FIXED_SHA256', sha256(t04_file.read_bytes()).hexdigest()), \
                 contextlib.redirect_stdout(out_buf):
                harness.run(1, 2, inputs, outputs, test['launch'])
                calls = list(sys.modules['tutorials_repaired_001_t04_fixed'].CALLS)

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

    def test_harness_t06_mock_execution_logical_nodes(self):
        batch = gpurun_run.load_batch(HERE)
        test = next(t for t in batch['tests'] if t['id'] == 't06/fixed/logical_nodes')
        with tempfile.TemporaryDirectory() as tmp:
            t06_file = Path(tmp) / '06-inter-node-reduce-scatter-fixed.py'
            t06_file.write_text(
                'SEEN = {}\n'
                'class _Bar:\n'
                '    local_rank = 1\n'
                '    num_local_ranks = 2\n'
                '    freed = False\n'
                '    def finalize(self): self.freed = True\n'
                'class _Ctx:\n'
                '    def __init__(self):\n'
                '        self.barrier = _Bar()\n'
                '        self.freed = False\n'
                '    def finalize(self): self.freed = True\n'
                'def create_reduce_scater_2d_ctx(M, N, rank, world, local, dtype, overlap_with_gemm=True):\n'
                '    SEEN["args"] = (M, N, rank, world, local, overlap_with_gemm)\n'
                '    SEEN["ctx"] = _Ctx()\n'
                '    return SEEN["ctx"]\n'
                'def reduce_scatter_2d_op(x, ctx):\n'
                '    SEEN["shape"] = x.shape\n'
                '    return x[:256]\n'
            )
            fake_torch = MagicMock()
            fake_torch.bfloat16 = 'bf16'
            fake_torch.int32 = 'int32'
            fake_torch.cuda.current_device.return_value = 0
            fake_torch.tensor.side_effect = lambda vals, dtype: vals

            td_pkg = types.ModuleType('triton_dist')
            td_utils = MagicMock()
            group = td_utils.initialize_distributed.return_value
            group.rank.return_value, group.size.return_value = 1, 2
            td_utils.supports_p2p_native_atomic.return_value = True
            td_pkg.utils = td_utils

            inputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['inputs']}
            outputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['outputs']}

            out_buf = io.StringIO()
            with patch.dict(sys.modules, {'torch': fake_torch, 'triton_dist': td_pkg, 'triton_dist.utils': td_utils}), \
                 patch.dict(os.environ, RANK='1', WORLD_SIZE='2', LOCAL_WORLD_SIZE='1', LOCAL_RANK='0'), \
                 patch.object(harness, 'T06_FIXED_PATH', t06_file), \
                 patch.object(harness, 'T06_FIXED_SHA256', sha256(t06_file.read_bytes()).hexdigest()), \
                 contextlib.redirect_stdout(out_buf):
                harness.run(1, 2, inputs, outputs, test['launch'])
                seen = dict(sys.modules['tutorials_repaired_001_t06_fixed'].SEEN)

            self.assertEqual(seen['args'], (512, 128, 1, 2, 1, False))
            self.assertTrue(seen['ctx'].freed)
            self.assertTrue(seen['ctx'].barrier.freed)
            td_utils.finalize_distributed.assert_called_once_with()
            self.assertEqual(outputs['topology'].copied_from, [1, 2, 1, 2, 0, 0])
            self.assertEqual(outputs['barrier'].copied_from, [1, 2, 1])
            self.assertIsNotNone(outputs['reduced'].copied_from)

    def test_harness_t08_mesh_fixed_mock_execution(self):
        batch = gpurun_run.load_batch(HERE)
        test = next(t for t in batch['tests'] if t['id'] == 't08/mesh_fixed/boundary')
        with tempfile.TemporaryDirectory() as tmp:
            rs_file = Path(tmp) / 'reduce_scatter_mesh_fixed.py'
            rs_file.write_text('TAG = "mesh_fixed_helper"\n')
            t08_file = Path(tmp) / '08-overlapping-gemm-reduce-scatter-fixed.py'
            t08_file.write_text(
                'from reduce_scatter_mesh_fixed import TAG\n'
                'SEEN = {"tag": TAG}\n'
                'class _Bar:\n'
                '    freed = False\n'
                '    def finalize(self): self.freed = True\n'
                'class _RSCtx:\n'
                '    def __init__(self): self.barrier = _Bar()\n'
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

            td_pkg = types.ModuleType('triton_dist')
            td_nv_utils = MagicMock()
            td_nv_utils.has_fullmesh_nvlink.return_value = True
            td_utils = MagicMock()
            group = td_utils.initialize_distributed.return_value
            group.rank.return_value, group.size.return_value = 0, 2
            td_pkg.nv_utils = td_nv_utils
            td_pkg.utils = td_utils

            inputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['inputs']}
            outputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['outputs']}

            out_buf = io.StringIO()
            with patch.dict(sys.modules, {
                'torch': fake_torch, 'triton_dist': td_pkg,
                'triton_dist.utils': td_utils, 'triton_dist.nv_utils': td_nv_utils,
            }), patch.dict(os.environ, RANK='0', WORLD_SIZE='2', LOCAL_WORLD_SIZE='2', LOCAL_RANK='0'), \
                 patch.object(harness, 'T08_RS_MESH_FIXED_PATH', rs_file), \
                 patch.object(harness, 'T08_RS_MESH_FIXED_SHA256', sha256(rs_file.read_bytes()).hexdigest()), \
                 patch.object(harness, 'T08_MESH_FIXED_PATH', t08_file), \
                 patch.object(harness, 'T08_MESH_FIXED_SHA256', sha256(t08_file.read_bytes()).hexdigest()), \
                 contextlib.redirect_stdout(out_buf):
                harness.run(0, 2, inputs, outputs, test['launch'])
                seen = dict(sys.modules['tutorials_repaired_001_t08_mesh_fixed'].SEEN)

            self.assertEqual(seen['tag'], 'mesh_fixed_helper')
            self.assertEqual(seen['shapes'], ((256, 72), (512, 72)))
            self.assertTrue(seen['ctx'].freed)
            self.assertTrue(seen['ctx'].rs_ctx.barrier.freed)
            td_utils.finalize_distributed.assert_called_once_with()
            self.assertEqual(outputs['topology'].copied_from, [0, 2, 2, 1, 0, 0])
            self.assertIsNotNone(outputs['reduced'].copied_from)

    def test_harness_t08_ring_repaired_mock_execution(self):
        batch = gpurun_run.load_batch(HERE)
        test = next(t for t in batch['tests'] if t['id'] == 't08/ring_repaired/normal')
        with tempfile.TemporaryDirectory() as tmp:
            rs_file = Path(tmp) / 'reduce_scatter_mesh_fixed.py'
            rs_file.write_text('TAG = "mesh_fixed_helper"\n')
            t08_file = Path(tmp) / '08-overlapping-gemm-reduce-scatter-fixed.py'
            t08_file.write_text(
                'SEEN = {}\n'
                'def gemm_rs_producer_persistent(a, b, c, barrier, workspace, world_size, local_world_size, num_gemm_sms, **kw):\n'
                '    SEEN["prod"] = (a.shape, b.shape, c.shape, barrier.shape, world_size, local_world_size, num_gemm_sms, kw)\n'
            )
            ring_file = Path(tmp) / 'ring_reduce_scatter_repaired.py'
            ring_file.write_text(
                'SEEN = {}\n'
                'def reduce_scatter_ring_fused_op(rank, num_ranks, input_tensor, input_flag, symm_reduce_tensor, symm_reduce_flag, output=None, rs_stream=None, block_size=2):\n'
                '    SEEN["ring"] = (rank, num_ranks, input_tensor.shape, input_flag.shape, symm_reduce_tensor.shape, symm_reduce_flag.shape, output.shape, block_size)\n'
                '    return output\n'
            )
            fake_torch = MagicMock()
            fake_torch.bfloat16 = 'bf16'
            fake_torch.int32 = 'int32'
            fake_torch.cuda.current_device.return_value = 0
            fake_torch.cuda.get_device_properties.return_value.multi_processor_count = 114
            fake_torch.zeros.side_effect = lambda shape, dtype, device: FakeTensor(shape, dtype, ('zeros',))
            fake_torch.empty.side_effect = lambda shape, dtype, device: FakeTensor(shape, dtype, ('empty',))
            fake_torch.tensor.side_effect = lambda vals, dtype: vals

            td_pkg = types.ModuleType('triton_dist')
            td_utils = MagicMock()
            td_utils.NVSHMEM_SIGNAL_DTYPE = 'int64'
            group = td_utils.initialize_distributed.return_value
            group.rank.return_value, group.size.return_value = 0, 2
            created = []

            def _create(shape, dtype):
                t = FakeTensor(shape, dtype, ('symm',))
                created.append(t)
                return t

            td_utils.nvshmem_create_tensor.side_effect = _create
            td_pkg.utils = td_utils

            inputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['inputs']}
            outputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['outputs']}

            out_buf = io.StringIO()
            with patch.dict(sys.modules, {'torch': fake_torch, 'triton_dist': td_pkg, 'triton_dist.utils': td_utils}), \
                 patch.dict(os.environ, RANK='0', WORLD_SIZE='2', LOCAL_WORLD_SIZE='2', LOCAL_RANK='0'), \
                 patch.object(harness, 'T08_RS_MESH_FIXED_PATH', rs_file), \
                 patch.object(harness, 'T08_RS_MESH_FIXED_SHA256', sha256(rs_file.read_bytes()).hexdigest()), \
                 patch.object(harness, 'T08_MESH_FIXED_PATH', t08_file), \
                 patch.object(harness, 'T08_MESH_FIXED_SHA256', sha256(t08_file.read_bytes()).hexdigest()), \
                 patch.object(harness, 'T08_RING_REPAIRED_PATH', ring_file), \
                 patch.object(harness, 'T08_RING_REPAIRED_SHA256', sha256(ring_file.read_bytes()).hexdigest()), \
                 contextlib.redirect_stdout(out_buf):
                harness.run(0, 2, inputs, outputs, test['launch'])
                prod_seen = dict(sys.modules['tutorials_repaired_001_t08_mesh_fixed'].SEEN)
                ring_seen = dict(sys.modules['tutorials_repaired_001_t08_ring_repaired'].SEEN)

            self.assertEqual(len(created), 4)
            self.assertEqual(created[1].filled, [0])
            self.assertEqual(created[3].filled, [0])
            self.assertEqual(td_utils.nvshmem_free_tensor_sync.call_count, 4)
            self.assertEqual(td_utils.nvshmem_barrier_all_on_stream.call_count, 2)
            self.assertEqual(prod_seen['prod'][:7], ((256, 64), (512, 64), (256, 512), (2,), 2, 2, 113))
            self.assertEqual(ring_seen['ring'], (0, 2, (256, 512), (2,), (256, 512), (2,), (128, 512), 1024))
            self.assertIn('our own newly written single-CTA fused ring', out_buf.getvalue())
            td_utils.finalize_distributed.assert_called_once_with()
            self.assertEqual(outputs['topology'].copied_from, [0, 2, 2, 1, 0, 0])
            self.assertIsNotNone(outputs['reduced'].copied_from)


class JudgePassAndNegativeTests(unittest.TestCase):
    def test_pass_verdict_and_cli_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertTrue(report['passed'])
            for tut in ('03', '04', '06', '08'):
                self.assertEqual(report['tutorials'][tut], {'verdict': 'pass', 'classes': []})
            by_id = {t['id']: t for t in report['tests']}
            self.assertEqual(by_id['t03/fixed/one_node/push_1d']['coverage'], 'single_node')
            self.assertEqual(by_id['t03/fixed/logical_nodes/push_2d']['coverage'], 'logical_nodes_single_host')
            self.assertEqual(by_id['t06/fixed/logical_nodes']['coverage'], 'logical_nodes_single_host')

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), '--request-commit', COMMIT])
            self.assertEqual(rc, 0)
            for tut in ('03', '04', '06', '08'):
                self.assertIn(f'| Tutorial {tut} | pass | — |', buf.getvalue())

    def test_a8_failure_on_t06_fails_verdict_even_when_outputs_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)
            meta_path = bundle / 't06/fixed/logical_nodes/meta.json'
            meta = json.loads(meta_path.read_text())
            meta['platform']['cudaDevP2PAttrNativeAtomicSupported']['0->1'] = False
            _write_json(meta_path, meta)

            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            self.assertEqual(report['tutorials']['06']['verdict'], 'mismatch')
            self.assertEqual(report['tutorials']['06']['classes'], ['platform_a8'])
            entry = next(t for t in report['tests'] if t['id'] == 't06/fixed/logical_nodes')
            self.assertEqual(entry['verdict'], 'mismatch')
            self.assertEqual(entry['classes'], ['platform_a8'])
            self.assertTrue(any('A8' in msg and '0->1' in msg for msg in entry['a8_failures']))

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), '--request-commit', COMMIT, '--json'])
            self.assertEqual(rc, 1)

    def test_non_a8_tests_unaffected_when_native_atomics_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)
            for tid in ('t03/fixed/one_node/push_1d', 't04/fixed/normal', 't08/ring_repaired/normal'):
                meta_path = bundle / tid / 'meta.json'
                meta = json.loads(meta_path.read_text())
                meta['platform']['cudaDevP2PAttrNativeAtomicSupported']['0->1'] = False
                meta['platform']['cudaDevP2PAttrNativeAtomicSupported']['1->0'] = False
                _write_json(meta_path, meta)

            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertTrue(report['passed'])

    def test_missing_platform_record_raises_bundle_error_and_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)
            meta_path = bundle / 't08/ring_repaired/normal/meta.json'
            meta = json.loads(meta_path.read_text())
            meta.pop('platform')
            _write_json(meta_path, meta)
            with self.assertRaisesRegex(judge.BundleError, 'platform'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(judge.main([str(bundle), '--request-commit', COMMIT]), 2)

    def test_semantic_mismatches_across_all_four_tutorials(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            batch = _build_valid_bundle(bundle)
            by_id = {t['id']: t for t in batch['tests']}

            # T03: corrupt segment 1 of gathered on rank 0.
            t03_ref = judge.model_allowed_outputs(by_id['t03/fixed/logical_nodes/push_2d'])['allowed'][0]['gathered'][0]
            bad_t03_data = bytearray(t03_ref.data)
            bad_t03_data[32] ^= 0x01
            _replace_output(
                bundle, 't03/fixed/logical_nodes/push_2d', 'rank0/gathered',
                Tensor(t03_ref.dtype, t03_ref.shape, bytes(bad_t03_data)),
            )

            # T04: corrupt one BF16 element of combined on rank 0.
            t04_ref = judge.model_allowed_outputs(by_id['t04/fixed/normal'])['allowed'][0]['combined'][0]
            bad_t04 = Tensor(t04_ref.dtype, t04_ref.shape, b'\x80\x3f' + t04_ref.data[2:])
            _replace_output(bundle, 't04/fixed/normal', 'rank0/combined', bad_t04)

            # T06: corrupt one BF16 sum in reduced on rank 1.
            t06_ref = judge.model_allowed_outputs(by_id['t06/fixed/one_node'])['allowed'][1]['reduced'][0]
            bad_t06_bits = struct.unpack('<H', t06_ref.data[:2])[0] ^ 0x0001
            bad_t06 = Tensor(t06_ref.dtype, t06_ref.shape, struct.pack('<H', bad_t06_bits) + t06_ref.data[2:])
            _replace_output(bundle, 't06/fixed/one_node', 'rank1/reduced', bad_t06)

            # T08 ring_repaired: sentinel footprint violation on rank 1.
            t08_spec = by_id['t08/ring_repaired/normal']['outputs'][1]
            sentinel_t08 = tensorfile.filled(t08_spec['dtype'], t08_spec['shape'], t08_spec['sentinel'])
            _replace_output(bundle, 't08/ring_repaired/normal', 'rank1/reduced', sentinel_t08)

            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            for tut in ('03', '04', '06', '08'):
                self.assertEqual(report['tutorials'][tut]['verdict'], 'mismatch')
                self.assertIn('semantics', report['tutorials'][tut]['classes'])

            t03_entry = next(t for t in report['tests'] if t['id'] == 't03/fixed/logical_nodes/push_2d')
            obs = t03_entry['outputs']['rank0/gathered']['observed'][0]
            self.assertEqual(obs['detail']['differing_segments'], [1])

    def test_t08_tolerance_vs_torn_band_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            batch = _build_valid_bundle(bundle)
            test = next(t for t in batch['tests'] if t['id'] == 't08/mesh_fixed/normal')
            ref = judge.model_allowed_outputs(test)['allowed'][0]['reduced'][0]
            vals, _ = interp_compare.decode(ref)

            # Uniform +3% band perturbation -> tolerance.
            v0 = vals[0]
            bumped_bytes = judge._bf16_bytes(v0 + (0.03 * abs(v0) + 0.04))
            raw = bytearray(ref.data)
            for r in range(32):
                for c in range(64):
                    idx = (r * 512 + c) * 2
                    raw[idx:idx + 2] = bumped_bytes
            _replace_output(bundle, 't08/mesh_fixed/normal', 'rank0/reduced', Tensor(ref.dtype, ref.shape, bytes(raw)))
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            entry = next(t for t in report['tests'] if t['id'] == 't08/mesh_fixed/normal')
            self.assertEqual(entry['classes'], ['tolerance'])

            # Tear a single element inside a band -> semantics (band_replication).
            raw_torn = bytearray(ref.data)
            bits = struct.unpack('<H', ref.data[0:2])[0] ^ 1
            raw_torn[0:2] = struct.pack('<H', bits)
            _replace_output(
                bundle, 't08/mesh_fixed/normal', 'rank0/reduced',
                Tensor(ref.dtype, ref.shape, bytes(raw_torn)),
            )
            report2 = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            entry2 = next(t for t in report2['tests'] if t['id'] == 't08/mesh_fixed/normal')
            self.assertEqual(entry2['classes'], ['semantics'])

    def test_flaky_environment_liveness_and_runtime_classifications(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            batch = _build_valid_bundle(bundle)
            by_id = {t['id']: t for t in batch['tests']}

            # Flaky + semantics on repeat 2 of t04/fixed/boundary.
            ref_b = judge.model_allowed_outputs(by_id['t04/fixed/boundary'])['allowed'][1]['gather_index'][0]
            bad_g = Tensor(ref_b.dtype, ref_b.shape, (99).to_bytes(4, 'little', signed=True) + ref_b.data[4:])
            _replace_output(bundle, 't04/fixed/boundary', 'rank1/gather_index', bad_g, repeat_indices=[2])

            # Wrong barrier report on t06/fixed/one_node -> environment.
            _replace_output(bundle, 't06/fixed/one_node', 'rank0/barrier', judge._int32_tensor([0, 2, 0]))

            # Mark t08/ring_repaired/boundary as timeout -> liveness.
            manifest_path = bundle / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['tests']['t08/ring_repaired/boundary'] = 'timeout'
            manifest['tests']['t03/chunked/logical_nodes/push_1d'] = 'runtime_error'
            manifest_path.write_text(json.dumps(manifest))

            for tid, st in (('t08/ring_repaired/boundary', 'timeout'), ('t03/chunked/logical_nodes/push_1d', 'runtime_error')):
                mpath = bundle / tid / 'meta.json'
                meta = json.loads(mpath.read_text())
                meta.update(status=st, runs=[])
                _write_json(mpath, meta)

            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            res = {t['id']: t for t in report['tests']}
            self.assertEqual(res['t04/fixed/boundary']['classes'], ['flaky', 'semantics'])
            self.assertEqual(res['t06/fixed/one_node']['classes'], ['environment'])
            self.assertEqual(res['t08/ring_repaired/boundary']['classes'], ['liveness'])
            self.assertEqual(res['t03/chunked/logical_nodes/push_1d']['classes'], ['runtime'])

    def test_bundle_integrity_errors_raise_bundle_error_and_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)

            # 1. Missing DONE.
            (bundle / 'DONE').unlink()
            with self.assertRaisesRegex(judge.BundleError, 'missing DONE'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(judge.main([str(bundle), '--request-commit', COMMIT]), 2)
            (bundle / 'DONE').write_text('')

            # 2. Request commit mismatch.
            with self.assertRaisesRegex(judge.BundleError, 'request_commit mismatch'):
                judge.judge_bundle(HERE, bundle, request_commit='b' * 40)

            # 3. Missing logical-nodes topology metadata on logical-nodes test.
            log_meta_path = bundle / 't06/fixed/logical_nodes/meta.json'
            log_meta = json.loads(log_meta_path.read_text())
            log_meta.pop('topology')
            _write_json(log_meta_path, log_meta)
            with self.assertRaisesRegex(judge.BundleError, 'logical-nodes'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            log_meta['topology'] = 'logical-nodes'
            _write_json(log_meta_path, log_meta)

            # 4. Unexpected logical-nodes topology on single-node test.
            one_meta_path = bundle / 't03/fixed/one_node/push_1d/meta.json'
            one_meta = json.loads(one_meta_path.read_text())
            one_meta['topology'] = 'logical-nodes'
            _write_json(one_meta_path, one_meta)
            with self.assertRaisesRegex(judge.BundleError, 'single-node test'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            one_meta.pop('topology')
            _write_json(one_meta_path, one_meta)

            # 5. Corrupt tensor bytes.
            t04_meta_path = bundle / 't04/fixed/normal/meta.json'
            t04_meta = json.loads(t04_meta_path.read_text())
            digest = t04_meta['runs'][0]['outputs']['rank0/combined']
            tpath = bundle / 't04/fixed/normal/out/rank0/combined' / (digest + '.tensor')
            orig = tpath.read_bytes()
            tpath.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
            with self.assertRaisesRegex(judge.BundleError, 'corrupt tensor'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            tpath.write_bytes(orig)

            # 6. Environment mismatch (only 1 GPU in env.json).
            env_path = bundle / 'env.json'
            env_data = json.loads(env_path.read_text())
            env_data['gpus'] = env_data['gpus'][:1]
            _write_json(env_path, env_data)
            with self.assertRaisesRegex(judge.BundleError, 'env.json fails batch requires'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)


if __name__ == '__main__':
    unittest.main()
