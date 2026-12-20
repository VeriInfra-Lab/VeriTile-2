"""CPU-only unit tests for protocol-1 GPU batch `ks-gemm-rs-003` (Refs #297, #2391, #2395)."""
import difflib
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREV_DIR = HERE.parent / 'ks-gemm-rs-002'
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
harness_run = run.load_entry('harness.py::run', HERE)
harness_runtime = run.load_entry('harness.py::runtime', HERE)
verify_pinned_module = run.load_entry('harness.py::verify_pinned_module', HERE)
verify_pinned_source = run.load_entry('harness.py::verify_pinned_source', HERE)
restore_inter_rank_barrier = run.load_entry('harness.py::restore_inter_rank_barrier', HERE)
write_restored_rs_utils = run.load_entry('harness.py::write_restored_rs_utils', HERE)
judge_fn = run.load_entry('judge.py::judge', HERE)
classify_candidate = run.load_entry('judge.py::classify_candidate', HERE)
reference_outputs = run.load_entry('judge.py::reference_outputs', HERE)
prev_request = run.load_entry('harness.py::request', PREV_DIR)
COMMIT = 'b' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _corrupt_fp16(val):
    """Perturb an fp16 scalar far outside `1e-2 + 1e-2 * |val|` while remaining finite."""
    x = float(val)
    delta = max(4.0, abs(x) * 0.5)
    return x - delta if x > 1000.0 else x + delta


def _mode_code(launch):
    if launch['mode'] == 'two_phase':
        return 2
    return 3 if launch['barrier_mode'] == 'restored' else 1


def _make_bundle(
    root,
    *,
    corrupt_map=None,
    status_override=None,
    short_repeats=None,
    refs_cache=None,
):
    """Build a synthetic protocol-1 dist result bundle for `ks-gemm-rs-003`.

    `corrupt_map`: `{test_id: set_of_(repeat, rank)_pairs}` to corrupt.
    `status_override`: `{test_id: status}` for error statuses (`compile_error`, `runtime_error`, ...).
    `short_repeats`: `{test_id: actual_repeat_count}` to truncate repeats while keeping status `ok`.
    """
    corrupt_map = corrupt_map or {}
    status_override = status_override or {}
    short_repeats = short_repeats or {}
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
        mode_code = _mode_code(test['launch'])
        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        actual_repeats = short_repeats.get(tid, test['repeats'])
        meta = {
            'runs': [], 'distinct': {}, 'platform': platform_record(test),
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': actual_repeats,
        }
        if tid in status_override:
            err_status = status_override[tid]
            meta['status'] = manifest['tests'][tid] = err_status
            exit_code = run.COMPILE_ERROR_EXIT if err_status == 'compile_error' else 1
            meta['runs'] = [{'status': err_status, 'exit_code': exit_code,
                             'rank_status': [err_status, 'ok'], 'outputs': {}}]
            _dump(tdir / 'meta.json', meta)
            continue

        refs = refs_cache[tid] if refs_cache and tid in refs_cache else reference_outputs(test)
        corrupt_pairs = corrupt_map.get(tid, set())
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for rep in range(actual_repeats):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0')
                    out_t = refs[r]
                    if (rep, r) in corrupt_pairs:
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


class KSGemmRS003Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        batch = harness_request()
        cls.refs_cache = {t['id']: reference_outputs(t) for t in batch['tests']}

    def test_batch_schema_repeats_and_input_hashes(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, harness_request())
        self.assertEqual(batch['batch_id'], 'ks-gemm-rs-003')
        self.assertIsNone(batch['supersedes'])
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale'})

        by_id = {t['id']: t for t in batch['tests']}
        self.assertEqual(
            set(by_id),
            {
                'gemm_rs/overlapped/normal',
                'gemm_rs/overlapped/boundary',
                'gemm_rs/overlapped_barrier_restored/normal',
                'gemm_rs/overlapped_barrier_restored/boundary',
                'gemm_rs/two_phase_control/exact',
            },
        )
        for tid in (
            'gemm_rs/overlapped/normal',
            'gemm_rs/overlapped/boundary',
            'gemm_rs/overlapped_barrier_restored/normal',
            'gemm_rs/overlapped_barrier_restored/boundary',
        ):
            self.assertGreaterEqual(by_id[tid]['repeats'], 20, tid)
        self.assertEqual(by_id['gemm_rs/two_phase_control/exact']['repeats'], 5)

        # Upstream and barrier-restored pairs must share byte-identical inputs and match ks-gemm-rs-002.
        prev_by_id = {t['id']: t for t in prev_request()['tests']}
        self.assertEqual(by_id['gemm_rs/overlapped/normal']['inputs'], prev_by_id['gemm_rs/overlapped/normal']['inputs'])
        self.assertEqual(by_id['gemm_rs/overlapped/boundary']['inputs'], prev_by_id['gemm_rs/overlapped/boundary']['inputs'])
        self.assertEqual(
            by_id['gemm_rs/overlapped/normal']['inputs'],
            by_id['gemm_rs/overlapped_barrier_restored/normal']['inputs'],
        )
        self.assertEqual(
            by_id['gemm_rs/overlapped/boundary']['inputs'],
            by_id['gemm_rs/overlapped_barrier_restored/boundary']['inputs'],
        )
        self.assertEqual(
            by_id['gemm_rs/two_phase_control/exact']['inputs'],
            prev_by_id['gemm_rs/two_phase_control/exact']['inputs'],
        )

        for test in batch['tests']:
            self.assertEqual(test['launcher'], 'tilescale')
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertEqual(set(checks), {'A', 'B'})
                self.assertTrue(all(v['match'] for v in checks.values()))

    def test_modules_json_pins_64_lowercase_hex_and_match_002(self):
        mod_bytes = (HERE / 'modules.json').read_bytes()
        prev_bytes = (PREV_DIR / 'modules.json').read_bytes()
        self.assertEqual(mod_bytes, prev_bytes)
        pins = json.loads(mod_bytes.decode('utf-8'))
        self.assertEqual(len(pins), 16)
        for name, digest in pins.items():
            self.assertRegex(digest, r'^[0-9a-f]{64}$', name)
        expected_sha = sha256(mod_bytes).hexdigest()
        for test in harness_request()['tests']:
            self.assertEqual(test['launch']['modules_sha256'], expected_sha, test['id'])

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

    def test_surgical_barrier_restoration_patch(self):
        sample = (
            'import torch\n'
            'import torch.distributed as dist\n'
            'def reduce_scatter_for_each_node(input, ctx, output=None):\n'
            '    stream = torch.cuda.current_stream()\n'
            '    for n in range(0, 1):\n'
            '        # ring reduce intra node\n'
            '        rs_buf_cur_node = rs_per_node_buf[M_per_rank * cur_node_id : (cur_node_id + 1) * M_per_rank]\n'
            '        # nvshmem_barrier_all_on_stream(stream)\n'
            '        reduction_stream.wait_stream(stream)\n'
            '    return output\n'
            'def reduce_scatter_multi_node(input, ctx, output=None):\n'
            '    # nvshmem_barrier_all_on_stream(current_stream)\n'
            '    return output\n'
            'def reduce_scatter_2d_op(input, ctx, output=None):\n'
            '    # nvshmem_barrier_all_on_stream(torch.cuda.current_stream())\n'
            '    return output\n'
        )
        patched = restore_inter_rank_barrier(sample)
        diff = [
            line for line in difflib.unified_diff(
                sample.splitlines(), patched.splitlines(), lineterm='', n=0
            )
            if line.startswith(('+', '-')) and not line.startswith(('+++', '---'))
        ]
        self.assertEqual(
            diff,
            [
                '-        # nvshmem_barrier_all_on_stream(stream)',
                '+        stream.synchronize()',
                '+        dist.barrier()',
                '+        stream.synchronize()',
            ],
        )
        # Other commented barriers outside line 329 remain untouched.
        self.assertIn('# nvshmem_barrier_all_on_stream(current_stream)', patched)
        self.assertIn('# nvshmem_barrier_all_on_stream(torch.cuda.current_stream())', patched)

        # Missing target anchor raises ValueError.
        with self.assertRaisesRegex(ValueError, 'expected exactly 1 inter-rank barrier anchor.*found 0'):
            restore_inter_rank_barrier(sample.replace('# nvshmem_barrier_all_on_stream(stream)', '# removed'))

        # Duplicate anchor raises ValueError.
        with self.assertRaisesRegex(ValueError, 'expected exactly 1 inter-rank barrier anchor.*found 2'):
            restore_inter_rank_barrier(sample + sample)

        # Writing the restored copy into a temp dir never alters the pinned source file.
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / 'pinned' / 'reduce_scatter_utils.py'
            src_path.parent.mkdir(parents=True)
            src_path.write_text(sample, encoding='utf-8')
            before = src_path.read_bytes()
            scratch = Path(tmp) / 'scratch'
            scratch.mkdir()
            dest = write_restored_rs_utils(src_path, scratch)
            self.assertEqual(dest, scratch / 'reduce_scatter_utils.py')
            self.assertEqual(src_path.read_bytes(), before)
            self.assertEqual(dest.read_text(encoding='utf-8'), patched)

        with self.assertRaisesRegex(ValueError, 'unsupported barrier_mode'):
            harness_runtime(barrier_mode='invalid')

    def test_harness_mock_upstream_restored_and_two_phase(self):
        by_id = {t['id']: t for t in harness_request()['tests']}
        cases = (
            ('gemm_rs/overlapped/normal', 'upstream', 1, (2, 256, 64), (2, 64, 512), (128, 512)),
            ('gemm_rs/overlapped_barrier_restored/boundary', 'restored', 3, (2, 384, 128), (2, 128, 512), (192, 512)),
            ('gemm_rs/two_phase_control/exact', 'upstream', 2, (2, 256, 64), (2, 64, 512), (128, 512)),
        )
        for tid, expected_barrier, expected_mode_code, a_shape, b_shape, out_shape in cases:
            test = by_id[tid]
            torch_mod, dist_mod, tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod = (
                MagicMock() for _ in range(7)
            )
            torch_mod.distributed = dist_mod
            host_mod.init_dist.return_value = (0, 2, 'grp')
            topo_mod.has_fullmesh_nvlink.return_value = True
            rs_utils_mod.create_reduce_scater_2d_ctx.return_value.get_scatter_bufs_and_signal_for_each_node.return_value = (
                [MagicMock(), MagicMock()], MagicMock()
            )
            seen_runtime_args = []

            def fake_runtime(*, barrier_mode='upstream', scratch_dir=None):
                seen_runtime_args.append((barrier_mode, scratch_dir, Path(scratch_dir).is_dir()))
                return (tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod)

            in_a = MagicMock(shape=a_shape)
            in_b = MagicMock(shape=b_shape)
            out_y = MagicMock(shape=out_shape)
            out_topo = MagicMock(shape=(4,), device='cuda:0')
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                    patch.dict(harness_run.__globals__, runtime=fake_runtime):
                harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])

            self.assertEqual(len(seen_runtime_args), 1)
            self.assertEqual(seen_runtime_args[0][0], expected_barrier)
            self.assertTrue(seen_runtime_args[0][2])
            topo_tensor_arg = torch_mod.tensor.call_args.args[0]
            self.assertEqual(topo_tensor_arg, [0, 2, 1, expected_mode_code])
            if expected_mode_code in (1, 3):
                overlapped_mod.gemm_rs_op.assert_called_once()
                rs_utils_mod.intra_node_scatter.assert_not_called()
            else:
                overlapped_mod.gemm_rs_op.assert_not_called()
                rs_utils_mod.intra_node_scatter.assert_called_once()
                rs_utils_mod.ring_reduce.assert_called_once()
            tl_mod.get_allocator.return_value.close.assert_called_once()
            dist_mod.destroy_process_group.assert_called_once()

        # Invalid barrier_mode on two_phase control is rejected.
        bad_launch = dict(by_id['gemm_rs/two_phase_control/exact']['launch'], barrier_mode='restored')
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}):
            with self.assertRaisesRegex(ValueError, 'two_phase control requires barrier_mode'):
                harness_run(
                    0, 2,
                    {'A': MagicMock(shape=(2, 256, 64)), 'B': MagicMock(shape=(2, 64, 512))},
                    {'output': MagicMock(shape=(128, 512)), 'topology': MagicMock(shape=(4,))},
                    bad_launch,
                )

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
                patch.dict(
                    harness_run.__globals__,
                    runtime=lambda **_kw: (tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod),
                ):
            with self.assertRaises(harness_run.__globals__['KSGemmRSCompileError']):
                harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])

    def test_judge_candidate_confirmed_normal_only_boundary_only_and_both(self):
        # 1. normal-only upstream failures -> confirmed
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={'gemm_rs/overlapped/normal': {(2, 0), (7, 0)}},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'confirmed')
            norm = report['tests']['gemm_rs/overlapped/normal']
            self.assertEqual(norm['status'], 'flaky_mismatch')
            self.assertEqual(norm['failed_repeats'], 2)
            self.assertEqual(norm['failed_rank_repeats'], 2)
            self.assertAlmostEqual(norm['repeat_failure_rate'], 2 / 20)
            self.assertAlmostEqual(norm['rank_repeat_failure_rate'], 2 / 40)
            self.assertEqual(len(norm['max_abs_per_run']), 20)
            self.assertGreater(norm['max_abs_per_run'][2], 0.0)
            self.assertGreater(norm['max_abs_per_run'][7], 0.0)
            self.assertEqual(norm['max_abs_per_run'][0], 0.0)
            self.assertEqual(norm['max_abs'], max(norm['max_abs_per_run']))
            self.assertEqual(
                report['candidate']['upstream']['gemm_rs/overlapped/normal']['max_abs_per_run'],
                norm['max_abs_per_run'],
            )

        # 2. boundary-only upstream failures (1 repeat, both ranks fail) -> confirmed
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={'gemm_rs/overlapped/boundary': {(5, 0), (5, 1)}},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'confirmed')
            bnd = report['tests']['gemm_rs/overlapped/boundary']
            self.assertEqual(bnd['status'], 'flaky_mismatch')
            self.assertEqual(bnd['failed_repeats'], 1)
            self.assertEqual(bnd['failed_rank_repeats'], 2)
            self.assertAlmostEqual(bnd['repeat_failure_rate'], 1 / 20)
            self.assertAlmostEqual(bnd['rank_repeat_failure_rate'], 2 / 40)
            self.assertEqual(len(bnd['max_abs_per_run']), 20)
            self.assertGreater(bnd['max_abs_per_run'][5], 0.0)
            self.assertEqual(bnd['max_abs_per_run'][4], 0.0)

        # 3. both normal and boundary fail upstream -> confirmed (verified via CLI entrypoint too)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={
                    'gemm_rs/overlapped/normal': {(0, 0), (1, 1), (19, 0)},
                    'gemm_rs/overlapped/boundary': {(3, 1)},
                },
                refs_cache=self.refs_cache,
            )
            cli = [sys.executable, '-B', str(HERE / 'judge.py'), tmp, '--request-commit', COMMIT]
            report = json.loads(subprocess.check_output(cli, text=True))
            self.assertEqual(report['candidate']['verdict'], 'confirmed')
            self.assertEqual(report['tests']['gemm_rs/overlapped/normal']['failed_repeats'], 3)
            self.assertEqual(report['tests']['gemm_rs/overlapped/boundary']['failed_repeats'], 1)
            self.assertEqual(report['tests']['gemm_rs/overlapped_barrier_restored/normal']['failed_repeats'], 0)
            self.assertEqual(report['tests']['gemm_rs/overlapped_barrier_restored/boundary']['failed_repeats'], 0)
            self.assertEqual(report['tests']['gemm_rs/two_phase_control/exact']['status'], 'pass')

    def test_judge_candidate_withdrawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(root, refs_cache=self.refs_cache)
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'withdrawn')
            for tid, row in report['tests'].items():
                self.assertEqual(row['status'], 'pass', tid)
                self.assertFalse(row['flaky'], tid)
                self.assertEqual(row['failed_repeats'], 0, tid)
                self.assertEqual(row['failed_rank_repeats'], 0, tid)
                self.assertEqual(row['repeat_failure_rate'], 0.0, tid)
                self.assertEqual(row['rank_repeat_failure_rate'], 0.0, tid)
                self.assertEqual(len(row['max_abs_per_run']), row['repeats_expected'], tid)
            with self.assertRaises(ValueError):
                judge_fn(root, 'c' * 40)

    def test_judge_candidate_inconclusive_all_causes(self):
        # 1. Barrier-restored normal failure (even with upstream failure) -> inconclusive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={
                    'gemm_rs/overlapped/normal': {(0, 0)},
                    'gemm_rs/overlapped_barrier_restored/normal': {(4, 1)},
                },
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive')
            self.assertEqual(report['tests']['gemm_rs/overlapped_barrier_restored/normal']['failed_repeats'], 1)

        # 2. Barrier-restored boundary failure -> inconclusive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={'gemm_rs/overlapped_barrier_restored/boundary': {(9, 0)}},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive')

        # 3. Control failure -> inconclusive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={
                    'gemm_rs/overlapped/boundary': {(0, 0)},
                    'gemm_rs/two_phase_control/exact': {(0, 0)},
                },
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive')

        # 4. Compile error -> inconclusive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                status_override={'gemm_rs/overlapped/normal': 'compile_error'},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['tests']['gemm_rs/overlapped/normal']['status'], 'compile_error')
            self.assertEqual(report['candidate']['verdict'], 'inconclusive')

        # 5. Runtime error -> inconclusive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={'gemm_rs/overlapped/boundary': {(1, 0)}},
                status_override={'gemm_rs/overlapped_barrier_restored/boundary': 'runtime_error'},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['tests']['gemm_rs/overlapped_barrier_restored/boundary']['status'], 'runtime_error')
            self.assertEqual(report['candidate']['verdict'], 'inconclusive')

        # 6. Short repeats (< 20 on overlapped) -> short_repeats + inconclusive
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={'gemm_rs/overlapped/normal': {(1, 0)}},
                short_repeats={'gemm_rs/overlapped_barrier_restored/normal': 10},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['tests']['gemm_rs/overlapped_barrier_restored/normal']['status'], 'short_repeats')
            self.assertEqual(report['tests']['gemm_rs/overlapped_barrier_restored/normal']['repeats_ok'], 10)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive')

        # 7. Missing required entry or flaky-without-gate-failure in classify_candidate -> inconclusive
        passing_row = {
            'status': 'pass', 'repeats_expected': 20, 'repeats_ok': 20, 'total_rank_repeats': 40,
            'failed_repeats': 0, 'failed_rank_repeats': 0, 'repeat_failure_rate': 0.0,
            'rank_repeat_failure_rate': 0.0, 'max_abs': 0.0, 'max_abs_per_run': [0.0] * 20,
            'bit_identical': True, 'flaky': False,
        }
        ctrl_row = dict(passing_row, repeats_expected=5, repeats_ok=5, total_rank_repeats=10, max_abs_per_run=[0.0] * 5)
        full = {
            'gemm_rs/overlapped/normal': dict(passing_row),
            'gemm_rs/overlapped/boundary': dict(passing_row),
            'gemm_rs/overlapped_barrier_restored/normal': dict(passing_row),
            'gemm_rs/overlapped_barrier_restored/boundary': dict(passing_row),
            'gemm_rs/two_phase_control/exact': dict(ctrl_row),
        }
        self.assertEqual(classify_candidate(full)['verdict'], 'withdrawn')

        missing_one = dict(full)
        missing_one.pop('gemm_rs/overlapped_barrier_restored/boundary')
        self.assertEqual(classify_candidate(missing_one)['verdict'], 'inconclusive')

        flaky_only = dict(full)
        flaky_only['gemm_rs/overlapped/normal'] = dict(passing_row, status='flaky', flaky=True)
        self.assertEqual(classify_candidate(flaky_only)['verdict'], 'inconclusive')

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
        """Corrupting all repeats of rank 0 on EVERY entry yields `value_mismatch` and expected candidate verdict."""
        batch = harness_request()
        seen = set()
        for test in batch['tests']:
            tid = test['id']
            seen.add(tid)
            corrupt_pairs = {(rep, 0) for rep in range(test['repeats'])}
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_bundle(root, corrupt_map={tid: corrupt_pairs}, refs_cache=self.refs_cache)
                report = judge_fn(root, COMMIT)
                self.assertEqual(report['tests'][tid]['status'], 'value_mismatch', tid)
                self.assertEqual(report['tests'][tid]['failed_repeats'], test['repeats'], tid)
                self.assertEqual(report['tests'][tid]['failed_rank_repeats'], test['repeats'], tid)
                expected_verdict = (
                    'confirmed'
                    if tid in ('gemm_rs/overlapped/normal', 'gemm_rs/overlapped/boundary')
                    else 'inconclusive'
                )
                self.assertEqual(report['candidate']['verdict'], expected_verdict, tid)
                for other in batch['tests']:
                    if other['id'] != tid:
                        self.assertEqual(report['tests'][other['id']]['status'], 'pass', (tid, other['id']))
        self.assertEqual(
            seen,
            {
                'gemm_rs/overlapped/normal',
                'gemm_rs/overlapped/boundary',
                'gemm_rs/overlapped_barrier_restored/normal',
                'gemm_rs/overlapped_barrier_restored/boundary',
                'gemm_rs/two_phase_control/exact',
            },
        )


if __name__ == '__main__':
    unittest.main()
