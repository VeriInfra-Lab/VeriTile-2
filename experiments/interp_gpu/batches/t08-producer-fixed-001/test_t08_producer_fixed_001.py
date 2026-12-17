#!/usr/bin/env python3
"""CPU-only unit tests for protocol-1 GPU batch `t08-producer-fixed-001` (Issue #1966)."""
import contextlib
from hashlib import sha256
import io
import json
import math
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
UPSTREAM_T08_BODY_SHA256 = 'a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb'
T08_RING_MANDATORY_PHRASE = 'our own newly written single-CTA fused ring, not the upstream form'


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
        raise ValueError(f'unexpected index {idx!r}')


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
        _write_json(tdir / 'meta.json', meta)
    _write_json(bundle_dir / 'manifest.json', {
        'batch_id': batch['batch_id'],
        'protocol': 1,
        'mode': 'dist',
        'request_commit': commit,
        'started': '2026-12-17T00:00:00Z',
        'finished': '2026-12-17T00:01:00Z',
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
        self.assertEqual(loaded['batch_id'], 't08-producer-fixed-001')
        self.assertEqual(loaded['mode'], 'dist')
        self.assertIsNone(loaded['supersedes'])
        self.assertEqual(loaded['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})

        ids = [t['id'] for t in loaded['tests']]
        self.assertEqual(ids, [
            't08/producer_fixed/normal',
            't08/producer_fixed/boundary',
            't08/original/normal',
            't08/original/boundary',
        ])
        by_id = {t['id']: t for t in loaded['tests']}
        for case in ('normal', 'boundary'):
            pf = by_id[f't08/producer_fixed/{case}']
            orig = by_id[f't08/original/{case}']
            # Paired control at exact same sizes and inputs.
            self.assertEqual(pf['inputs'], orig['inputs'])
            self.assertEqual(pf['outputs'], orig['outputs'])
            self.assertEqual(
                {k: v for k, v in pf['launch'].items() if k != 'variant'},
                {k: v for k, v in orig['launch'].items() if k != 'variant'},
            )

        for test in loaded['tests']:
            self.assertEqual(test['ranks'], 2)
            self.assertEqual(test['repeats'], 3)
            self.assertEqual(test['launcher'], 'triton-dist')
            self.assertEqual(test['frontend'], 'triton-dist')
            self.assertEqual(test['timeout_s'], judge.PER_TEST_TIMEOUT_S)
            self.assertGreater(test['timeout_s'], 0)
            entry = gpurun_run.load_entry(test['entry'], ROOT)
            self.assertTrue(callable(entry))
            for spec in test['inputs']:
                tensor = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
                self.assertEqual(tensor.sha256(), spec['sha256'])

    def test_pinned_sources_match_sha256_and_keep_upstream_consumer(self):
        self.assertEqual(
            harness.verify_pinned_file(
                harness.T08_PRODUCER_FIXED_PATH,
                harness.T08_PRODUCER_FIXED_SHA256,
                'T08 producer-fixed',
            ),
            harness.T08_PRODUCER_FIXED_PATH,
        )
        self.assertEqual(
            harness.verify_pinned_file(
                harness.T08_ORIGINAL_PATH,
                harness.T08_ORIGINAL_SHA256,
                'T08 original',
            ),
            harness.T08_ORIGINAL_PATH,
        )
        # Original file body below the 3-line attribution header matches installed 7908e4ea.
        orig_lines = harness.T08_ORIGINAL_PATH.read_bytes().splitlines(keepends=True)
        self.assertEqual(sha256(b''.join(orig_lines[3:])).hexdigest(), UPSTREAM_T08_BODY_SHA256)

        # Producer-fixed differs from original only in line 3 header and sem="release" -> sem="acq_rel".
        pf_lines = harness.T08_PRODUCER_FIXED_PATH.read_text(encoding='utf-8').splitlines()
        orig_text_lines = harness.T08_ORIGINAL_PATH.read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(pf_lines), len(orig_text_lines))
        diffs = [
            (i + 1, o, p)
            for i, (o, p) in enumerate(zip(orig_text_lines, pf_lines))
            if o != p
        ]
        self.assertEqual(len(diffs), 2)
        self.assertEqual(diffs[0][0], 3)
        self.assertIn('sem="release"', diffs[1][1])
        self.assertIn('sem="acq_rel"', diffs[1][2])
        # Both files import the unmodified upstream consumer.
        for path in (harness.T08_PRODUCER_FIXED_PATH, harness.T08_ORIGINAL_PATH):
            text = path.read_text(encoding='utf-8')
            self.assertIn('from triton_dist.kernels.nvidia.reduce_scatter import', text)
            self.assertNotIn('reduce_scatter_mesh_fixed', text)
            self.assertNotIn('ring_reduce_scatter_repaired', text)

    def test_ring_wording_rule_respected_wherever_mentioned(self):
        for filename in ('batch.json', 'harness.py', 'judge.py', 'README.md'):
            text = (HERE / filename).read_text(encoding='utf-8')
            if 'ring_reduce_scatter_repaired' in text:
                self.assertIn(
                    T08_RING_MANDATORY_PHRASE,
                    text,
                    f'{filename} mentions ring_reduce_scatter_repaired without mandatory provenance wording',
                )

    def test_ledger_rows_and_all_finite_references(self):
        batch = gpurun_run.load_batch(HERE)
        for test in batch['tests']:
            self.assertEqual(platform_facts.test_ledger_rows(batch, test), ('K19', 'K21'))
            self.assertFalse(platform_facts.test_cites_a8(batch, test))
            model = judge.model_allowed_outputs(test)
            self.assertEqual(model['schedules_explored'], 16)
            for r in range(2):
                refs = model['allowed'][r]['reduced']
                self.assertGreaterEqual(len(refs), 1)
                for ref in refs:
                    vals, _ = interp_compare.decode(ref)
                    self.assertTrue(all(math.isfinite(v) for v in vals))


class HarnessTests(unittest.TestCase):
    def test_verify_pinned_file_rejects_modified_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'tampered.py'
            bad.write_text('raise RuntimeError("must not execute")\n')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                harness.verify_pinned_file(bad, harness.T08_PRODUCER_FIXED_SHA256, 'T08 producer-fixed')

    def test_invalid_selectors_and_geometry_rejected(self):
        base = {
            'tutorial': '08', 'variant': 'producer_fixed',
            'M': 256, 'N': 512, 'K_local': 64,
            'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64,
            'GROUP_M': 8, 'stages': 3, 'row_repeat': 32, 'col_repeat': 64,
        }
        with self.assertRaisesRegex(ValueError, 'expects ranks=2'):
            harness.run(0, 4, {}, {}, base)
        with self.assertRaisesRegex(ValueError, 'unsupported tutorial'):
            harness.run(0, 2, {}, {}, dict(base, tutorial='04'))
        with self.assertRaisesRegex(ValueError, 'unsupported T08 variant'):
            harness.run(0, 2, {}, {}, dict(base, variant='mesh_fixed'))
        with self.assertRaisesRegex(ValueError, 'invalid T08 geometry'):
            harness.run(0, 2, {}, {}, dict(base, K_local=63))

    def _run_mock_variant(
        self,
        test_id,
        rank,
        fullmesh=True,
        local_world_size='2',
        tamper_rs=False,
        wrong_bind=False,
        shadow_rs_attr=False,
    ):
        batch = gpurun_run.load_batch(HERE)
        test = next(t for t in batch['tests'] if t['id'] == test_id)
        variant = test['launch']['variant']
        with tempfile.TemporaryDirectory() as tmp:
            rs_file = Path(tmp) / 'reduce_scatter.py'
            rs_file.write_text('# upstream reduce_scatter stub\n')
            rs_sha = sha256(rs_file.read_bytes()).hexdigest()
            expected_rs_sha = '0' * 64 if tamper_rs else rs_sha

            t08_file = Path(tmp) / f'{variant}.py'
            bind_line = (
                'def reduce_scatter_2d_op(*a, **kw): return None\n'
                if wrong_bind else
                'from triton_dist.kernels.nvidia.reduce_scatter import create_reduce_scater_2d_ctx, reduce_scatter_2d_op\n'
            )
            t08_file.write_text(
                bind_line
                + 'SEEN = {}\n'
                + 'class _Bar:\n'
                + '    freed = False\n'
                + '    def finalize(self): self.freed = True\n'
                + 'class _RSCtx:\n'
                + '    def __init__(self):\n'
                + '        self.barrier = _Bar()\n'
                + '        self.reset_calls = 0\n'
                + '    def reset_barriers(self): self.reset_calls += 1\n'
                + 'class _Ctx:\n'
                + '    def __init__(self):\n'
                + '        self.rs_ctx = _RSCtx()\n'
                + '        self.freed = False\n'
                + '    def finalize(self): self.freed = True\n'
                + 'def create_gemm_rs_context(M, N, rank, ranks, local, dtype, stream, **kw):\n'
                + '    SEEN["ctx_args"] = (M, N, rank, ranks, local, kw)\n'
                + '    SEEN["ctx"] = _Ctx()\n'
                + '    return SEEN["ctx"]\n'
                + 'def gemm_rs_multi_node(a, b, ctx):\n'
                + '    SEEN["shapes"] = (a.shape, b.shape)\n'
                + '    SEEN["reset_before_call"] = ctx.rs_ctx.reset_calls\n'
                + '    return FakeResult(a)\n'
                + 'class FakeResult:\n'
                + '    def __init__(self, a): self.a = a\n'
            )
            t08_sha = sha256(t08_file.read_bytes()).hexdigest()

            fake_torch = MagicMock()
            fake_torch.bfloat16 = 'bf16'
            fake_torch.int32 = 'int32'
            fake_torch.cuda.current_device.return_value = rank
            fake_torch.tensor.side_effect = lambda vals, dtype: vals

            td_pkg = types.ModuleType('triton_dist')
            td_kernels = types.ModuleType('triton_dist.kernels')
            td_nvidia = types.ModuleType('triton_dist.kernels.nvidia')
            td_rs = types.ModuleType('triton_dist.kernels.nvidia.reduce_scatter')
            td_rs.__file__ = str(rs_file)
            td_rs.create_reduce_scater_2d_ctx = object()
            td_rs.reduce_scatter_2d_op = object()

            td_nv_utils = MagicMock()
            td_nv_utils.has_fullmesh_nvlink.return_value = fullmesh
            td_utils = MagicMock()
            group = td_utils.initialize_distributed.return_value
            group.rank.return_value, group.size.return_value = rank, 2
            td_pkg.nv_utils = td_nv_utils
            td_pkg.utils = td_utils
            td_pkg.kernels = td_kernels
            td_kernels.nvidia = td_nvidia
            if shadow_rs_attr:
                def _shadowing_reduce_scatter(*_args, **_kwargs):
                    raise AssertionError('shadowing function attribute must not be treated as submodule')

                td_nvidia.reduce_scatter = _shadowing_reduce_scatter
            else:
                td_nvidia.reduce_scatter = td_rs

            inputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['inputs']}
            outputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['outputs']}

            path_attr = 'T08_PRODUCER_FIXED_PATH' if variant == 'producer_fixed' else 'T08_ORIGINAL_PATH'
            sha_attr = 'T08_PRODUCER_FIXED_SHA256' if variant == 'producer_fixed' else 'T08_ORIGINAL_SHA256'
            mod_name = (
                't08_producer_fixed_001_producer_fixed'
                if variant == 'producer_fixed' else
                't08_producer_fixed_001_original'
            )

            out_buf = io.StringIO()
            with patch.dict(sys.modules, {
                'torch': fake_torch,
                'triton_dist': td_pkg,
                'triton_dist.utils': td_utils,
                'triton_dist.nv_utils': td_nv_utils,
                'triton_dist.kernels': td_kernels,
                'triton_dist.kernels.nvidia': td_nvidia,
                'triton_dist.kernels.nvidia.reduce_scatter': td_rs,
            }), patch.dict(
                os.environ,
                RANK=str(rank),
                WORLD_SIZE='2',
                LOCAL_WORLD_SIZE=local_world_size,
                LOCAL_RANK=str(rank % int(local_world_size)),
            ), patch.object(harness, 'TD_REDUCE_SCATTER_SHA256', expected_rs_sha), \
               patch.object(harness, path_attr, t08_file), \
               patch.object(harness, sha_attr, t08_sha), \
               contextlib.redirect_stdout(out_buf):
                harness.run(rank, 2, inputs, outputs, test['launch'])
                seen = dict(sys.modules[mod_name].SEEN)
            return seen, outputs, td_utils, out_buf.getvalue()

    def test_harness_producer_fixed_and_original_mock_execution(self):
        for test_id, rank, expected_k in (
            ('t08/producer_fixed/normal', 0, 64),
            ('t08/producer_fixed/boundary', 1, 72),
            ('t08/original/normal', 1, 64),
            ('t08/original/boundary', 0, 72),
        ):
            with self.subTest(test_id=test_id, rank=rank):
                seen, outputs, td_utils, stdout = self._run_mock_variant(test_id, rank)
                self.assertEqual(seen['shapes'], ((256, expected_k), (512, expected_k)))
                self.assertEqual(seen['reset_before_call'], 1)
                self.assertTrue(seen['ctx'].freed)
                self.assertTrue(seen['ctx'].rs_ctx.barrier.freed)
                self.assertEqual(td_utils.nvshmem_barrier_all_on_stream.call_count, 2)
                td_utils.finalize_distributed.assert_called_once_with()
                self.assertEqual(outputs['topology'].copied_from, [rank, 2, 2, 1, rank, rank])
                self.assertIsNotNone(outputs['reduced'].copied_from)
                self.assertIn('consumer_path=reduce_scatter_for_each_node', stdout)

    def test_harness_rejects_tampered_upstream_rs_wrong_binding_and_multinode(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            self._run_mock_variant('t08/producer_fixed/normal', 0, tamper_rs=True)
        with self.assertRaisesRegex(ValueError, 'did not bind upstream'):
            self._run_mock_variant('t08/producer_fixed/normal', 0, wrong_bind=True)
        with self.assertRaisesRegex(ValueError, 'requires single-node'):
            self._run_mock_variant('t08/producer_fixed/normal', 0, local_world_size='1')

    def test_harness_run_handles_shadowed_reduce_scatter_submodule(self):
        # Package-level function attribute `triton_dist.kernels.nvidia.reduce_scatter`
        # shadows the submodule in `sys.modules["triton_dist.kernels.nvidia.reduce_scatter"]`.
        for test_id, rank in (
            ('t08/producer_fixed/normal', 0),
            ('t08/original/normal', 1),
        ):
            with self.subTest(test_id=test_id, rank=rank):
                seen, outputs, td_utils, stdout = self._run_mock_variant(
                    test_id, rank, shadow_rs_attr=True
                )
                self.assertEqual(seen['reset_before_call'], 1)
                self.assertTrue(seen['ctx'].freed)
                td_utils.finalize_distributed.assert_called_once_with()
                self.assertEqual(outputs['topology'].copied_from, [rank, 2, 2, 1, rank, rank])
                self.assertIsNotNone(outputs['reduced'].copied_from)
                self.assertIn('consumer_path=reduce_scatter_for_each_node', stdout)

        # Guards in `import_installed_module` reject non-module objects and modules without `__file__`.
        fake_no_file = types.ModuleType('fake_no_file_mod')
        with patch.dict(sys.modules, {'fake_non_mod': lambda: None, 'fake_no_file_mod': fake_no_file}):
            with self.assertRaisesRegex(ImportError, 'non-module'):
                harness.import_installed_module('fake_non_mod')
            with self.assertRaisesRegex(ImportError, 'no __file__'):
                harness.import_installed_module('fake_no_file_mod')

    def test_harness_run_rejects_tampered_tutorial_before_execution(self):
        batch = gpurun_run.load_batch(HERE)
        for test_id, path_attr in (
            ('t08/producer_fixed/normal', 'T08_PRODUCER_FIXED_PATH'),
            ('t08/original/normal', 'T08_ORIGINAL_PATH'),
        ):
            with self.subTest(test_id=test_id):
                test = next(t for t in batch['tests'] if t['id'] == test_id)
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    rs_file = tmp_path / 'reduce_scatter.py'
                    rs_file.write_text('# upstream reduce_scatter stub\n')
                    rs_sha = sha256(rs_file.read_bytes()).hexdigest()

                    marker = tmp_path / 'executed.flag'
                    tampered_t08 = tmp_path / f'{test["launch"]["variant"]}_tampered.py'
                    tampered_t08.write_text(
                        'from pathlib import Path\n'
                        f'Path({str(marker)!r}).write_text("executed")\n'
                        'raise RuntimeError("tampered tutorial must not execute")\n'
                    )

                    fake_torch = MagicMock()
                    td_pkg = types.ModuleType('triton_dist')
                    td_kernels = types.ModuleType('triton_dist.kernels')
                    td_nvidia = types.ModuleType('triton_dist.kernels.nvidia')
                    td_rs = types.ModuleType('triton_dist.kernels.nvidia.reduce_scatter')
                    td_rs.__file__ = str(rs_file)
                    td_rs.create_reduce_scater_2d_ctx = object()
                    td_rs.reduce_scatter_2d_op = object()
                    td_nv_utils = MagicMock()
                    td_utils = MagicMock()
                    td_pkg.nv_utils = td_nv_utils
                    td_pkg.utils = td_utils
                    td_pkg.kernels = td_kernels
                    td_kernels.nvidia = td_nvidia
                    td_nvidia.reduce_scatter = td_rs

                    inputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['inputs']}
                    outputs = {s['name']: FakeTensor(s['shape'], s['dtype'], (s['name'],)) for s in test['outputs']}

                    with patch.dict(sys.modules, {
                        'torch': fake_torch,
                        'triton_dist': td_pkg,
                        'triton_dist.utils': td_utils,
                        'triton_dist.nv_utils': td_nv_utils,
                        'triton_dist.kernels': td_kernels,
                        'triton_dist.kernels.nvidia': td_nvidia,
                        'triton_dist.kernels.nvidia.reduce_scatter': td_rs,
                    }), patch.object(harness, 'TD_REDUCE_SCATTER_SHA256', rs_sha), \
                       patch.object(harness, path_attr, tampered_t08):
                        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                            harness.run(0, 2, inputs, outputs, test['launch'])

                    self.assertFalse(marker.exists(), 'tampered tutorial module executed before SHA-256 check')
                    td_utils.initialize_distributed.assert_not_called()


class JudgePassAndNegativeTests(unittest.TestCase):
    def test_pass_verdict_and_cli_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertTrue(report['passed'])
            for variant in ('producer_fixed', 'original'):
                self.assertEqual(report['variants'][variant], {'verdict': 'pass', 'classes': []})
            for entry in report['tests']:
                self.assertEqual(entry['coverage'], 'single_node')
                self.assertEqual(entry['verdict'], 'pass')
                self.assertEqual(entry['classes'], [])
                self.assertEqual(entry['schedules_explored'], 16)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), '--request-commit', COMMIT])
            self.assertEqual(rc, 0)
            self.assertIn('| `producer_fixed` | pass | — |', buf.getvalue())
            self.assertIn('| `original` | pass | — |', buf.getvalue())

            jbuf = io.StringIO()
            with contextlib.redirect_stdout(jbuf):
                rc_json = judge.main([str(bundle), '--request-commit', COMMIT, '--json'])
            self.assertEqual(rc_json, 0)
            self.assertTrue(json.loads(jbuf.getvalue())['passed'])

    def test_dl03_missing_or_invalid_platform_record_raises_bundle_error_and_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            _build_valid_bundle(bundle)
            meta_path = bundle / 't08/producer_fixed/normal/meta.json'
            meta = json.loads(meta_path.read_text())
            saved_platform = meta.pop('platform')
            _write_json(meta_path, meta)

            with self.assertRaisesRegex(judge.BundleError, 'platform'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(judge.main([str(bundle), '--request-commit', COMMIT]), 2)

            # Missing NVSHMEM transport repeat also fails DL-03.
            meta['platform'] = dict(saved_platform, nvshmem_transport=saved_platform['nvshmem_transport'][:2])
            _write_json(meta_path, meta)
            with self.assertRaisesRegex(judge.BundleError, 'platform'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)

    def test_wrong_output_sentinel_tolerance_and_torn_band_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            batch = _build_valid_bundle(bundle)
            by_id = {t['id']: t for t in batch['tests']}

            # 1. Sentinel footprint violation on t08/producer_fixed/normal -> semantics.
            spec = by_id['t08/producer_fixed/normal']['outputs'][1]
            sentinel_t08 = tensorfile.filled(spec['dtype'], spec['shape'], spec['sentinel'])
            _replace_output(bundle, 't08/producer_fixed/normal', 'rank1/reduced', sentinel_t08)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            entry = next(t for t in report['tests'] if t['id'] == 't08/producer_fixed/normal')
            self.assertEqual(entry['verdict'], 'mismatch')
            self.assertEqual(entry['classes'], ['semantics'])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(judge.main([str(bundle), '--request-commit', COMMIT]), 1)

            # 2. Uniform +3% band perturbation inside TOLERANCE_BAND on t08/original/normal -> tolerance.
            ref = judge.model_allowed_outputs(by_id['t08/original/normal'])['allowed'][0]['reduced'][0]
            vals, _ = interp_compare.decode(ref)
            v0 = vals[0]
            bumped_bytes = judge._bf16_bytes(v0 + (0.03 * abs(v0) + 0.04))
            raw = bytearray(ref.data)
            for r in range(32):
                for c in range(64):
                    idx = (r * 512 + c) * 2
                    raw[idx:idx + 2] = bumped_bytes
            _replace_output(bundle, 't08/original/normal', 'rank0/reduced', Tensor(ref.dtype, ref.shape, bytes(raw)))
            report2 = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            entry2 = next(t for t in report2['tests'] if t['id'] == 't08/original/normal')
            self.assertEqual(entry2['classes'], ['tolerance'])

            # 3. Single-element tear inside band on t08/producer_fixed/boundary -> semantics (band_replication).
            ref_b = judge.model_allowed_outputs(by_id['t08/producer_fixed/boundary'])['allowed'][0]['reduced'][0]
            raw_torn = bytearray(ref_b.data)
            bits = struct.unpack('<H', ref_b.data[0:2])[0] ^ 1
            raw_torn[0:2] = struct.pack('<H', bits)
            _replace_output(
                bundle, 't08/producer_fixed/boundary', 'rank0/reduced',
                Tensor(ref_b.dtype, ref_b.shape, bytes(raw_torn)),
            )
            report3 = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            entry3 = next(t for t in report3['tests'] if t['id'] == 't08/producer_fixed/boundary')
            self.assertEqual(entry3['classes'], ['semantics'])
            obs = entry3['outputs']['rank0/reduced']['observed'][0]
            self.assertEqual(obs['detail'].get('extra_violation'), 'band_replication')

            # 4. Large wrong output value exceeding TOLERANCE_BAND on t08/original/boundary -> semantics.
            ref_ob = judge.model_allowed_outputs(by_id['t08/original/boundary'])['allowed'][1]['reduced'][0]
            huge = judge._bf16_bytes(1000.0)
            _replace_output(
                bundle, 't08/original/boundary', 'rank1/reduced',
                Tensor(ref_ob.dtype, ref_ob.shape, huge * (128 * 512)),
            )
            report4 = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            entry4 = next(t for t in report4['tests'] if t['id'] == 't08/original/boundary')
            self.assertEqual(entry4['classes'], ['semantics'])

    def test_timeout_flaky_runtime_and_environment_classifications(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            batch = _build_valid_bundle(bundle)
            by_id = {t['id']: t for t in batch['tests']}

            # Flaky repeat on t08/producer_fixed/normal (repeat 2 has wrong value).
            ref_pf = judge.model_allowed_outputs(by_id['t08/producer_fixed/normal'])['allowed'][0]['reduced'][0]
            huge = judge._bf16_bytes(500.0)
            _replace_output(
                bundle, 't08/producer_fixed/normal', 'rank0/reduced',
                Tensor(ref_pf.dtype, ref_pf.shape, huge * (128 * 512)),
                repeat_indices=[2],
            )

            # Wrong topology on t08/producer_fixed/boundary -> environment.
            _replace_output(
                bundle, 't08/producer_fixed/boundary', 'rank0/topology',
                judge._int32_tensor([0, 2, 1, 2, 0, 0]),
            )

            # Timeout on t08/original/normal -> liveness; runtime_error on t08/original/boundary -> runtime.
            manifest_path = bundle / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['tests']['t08/original/normal'] = 'timeout'
            manifest['tests']['t08/original/boundary'] = 'runtime_error'
            manifest_path.write_text(json.dumps(manifest))

            for tid, st in (('t08/original/normal', 'timeout'), ('t08/original/boundary', 'runtime_error')):
                mpath = bundle / tid / 'meta.json'
                meta = json.loads(mpath.read_text())
                meta.update(status=st, runs=[])
                _write_json(mpath, meta)

            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            res = {t['id']: t for t in report['tests']}
            self.assertEqual(res['t08/producer_fixed/normal']['classes'], ['flaky', 'semantics'])
            self.assertEqual(res['t08/producer_fixed/boundary']['classes'], ['environment'])
            self.assertEqual(res['t08/original/normal']['classes'], ['liveness'])
            self.assertEqual(res['t08/original/normal']['verdict'], 'mismatch')
            self.assertEqual(res['t08/original/boundary']['classes'], ['runtime'])
            self.assertEqual(report['variants']['original']['verdict'], 'mismatch')
            self.assertEqual(report['variants']['original']['classes'], ['liveness', 'runtime'])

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

            # 3. Unexpected logical-nodes topology on single-node test.
            one_meta_path = bundle / 't08/producer_fixed/normal/meta.json'
            one_meta = json.loads(one_meta_path.read_text())
            one_meta['topology'] = 'logical-nodes'
            _write_json(one_meta_path, one_meta)
            with self.assertRaisesRegex(judge.BundleError, 'single-node test'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            one_meta.pop('topology')
            _write_json(one_meta_path, one_meta)

            # 4. Corrupt tensor bytes.
            digest = one_meta['runs'][0]['outputs']['rank0/reduced']
            tpath = bundle / 't08/producer_fixed/normal/out/rank0/reduced' / (digest + '.tensor')
            orig = tpath.read_bytes()
            tpath.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
            with self.assertRaisesRegex(judge.BundleError, 'corrupt tensor'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            tpath.write_bytes(orig)

            # 5. Environment mismatch (only 1 GPU in env.json).
            env_path = bundle / 'env.json'
            env_data = json.loads(env_path.read_text())
            env_data['gpus'] = env_data['gpus'][:1]
            _write_json(env_path, env_data)
            with self.assertRaisesRegex(judge.BundleError, 'env.json fails batch requires'):
                judge.judge_bundle(HERE, bundle, request_commit=COMMIT)


if __name__ == '__main__':
    unittest.main()
