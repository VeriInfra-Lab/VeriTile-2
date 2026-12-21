"""CPU-only unit tests for protocol-1 GPU batch `ks-gemm-rs-004` (Refs #2483, #2395, #297, #2391)."""
import contextlib
import difflib
from hashlib import sha1, sha256
import io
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
PREV_DIR = HERE.parent / 'ks-gemm-rs-003'
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import compare as interp_compare, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
harness_run = run.load_entry('harness.py::run', HERE)
harness_runtime = run.load_entry('harness.py::runtime', HERE)
query_visible_gpu_processes = run.load_entry('harness.py::query_visible_gpu_processes', HERE)
verify_pinned_module = run.load_entry('harness.py::verify_pinned_module', HERE)
verify_pinned_source = run.load_entry('harness.py::verify_pinned_source', HERE)
restore_inter_rank_barrier = run.load_entry('harness.py::restore_inter_rank_barrier', HERE)
write_restored_rs_utils = run.load_entry('harness.py::write_restored_rs_utils', HERE)
judge_fn = run.load_entry('judge.py::judge', HERE)
classify_candidate = run.load_entry('judge.py::classify_candidate', HERE)
reference_outputs = run.load_entry('judge.py::reference_outputs', HERE)
requires_bit_exact = run.load_entry('judge.py::requires_bit_exact', HERE)
prev_request = run.load_entry('harness.py::request', PREV_DIR)
GPU_PROCS_TAG = harness_run.__globals__['GPU_PROCS_TAG']
COMMIT = 'b' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _corrupt_fp16(val):
    """Perturb an fp16 scalar far outside `1e-2 + 1e-2 * |val|` while remaining finite."""
    x = float(val)
    delta = max(4.0, abs(x) * 0.5)
    return x - delta if x > 1000.0 else x + delta


def _within_tolerance_non_bit_exact_tensor(ref_tensor):
    """Return a copy of `ref_tensor` that passes FP16 tolerance (`passed=True`) yet is NOT bit-identical."""
    raw = bytearray(ref_tensor.data)
    vals = struct.unpack(f'<{len(raw) // 2}e', raw)
    # Find an element with |v| >= 4.0 where a 1-ULP step is strictly inside 1e-2 + 1e-2 * |v|,
    # or flip +0.0 <-> -0.0 (zero magnitude error, different bit pattern).
    for idx, val in enumerate(vals):
        bits = struct.unpack_from('<H', raw, idx * 2)[0]
        if abs(val) >= 4.0:
            new_bits = bits ^ 1
            cand = bytearray(raw)
            struct.pack_into('<H', cand, idx * 2, new_bits)
            t = tensorfile.Tensor(ref_tensor.dtype, ref_tensor.shape, bytes(cand))
            res = interp_compare.compare(t, ref_tensor, '0x7e01')
            if res['passed'] and not res['bit_identical']:
                return t
        if bits in (0x0000, 0x8000):
            cand = bytearray(raw)
            struct.pack_into('<H', cand, idx * 2, bits ^ 0x8000)
            t = tensorfile.Tensor(ref_tensor.dtype, ref_tensor.shape, bytes(cand))
            res = interp_compare.compare(t, ref_tensor, '0x7e01')
            if res['passed'] and not res['bit_identical']:
                return t
    raise AssertionError('could not construct within-tolerance non-bit-exact FP16 perturbation')


def _mode_code(launch):
    if launch['mode'] == 'two_phase':
        return 2
    return 3 if launch['barrier_mode'] == 'restored' else 1


def _make_bundle(
    root,
    *,
    corrupt_map=None,
    subtle_non_bit_exact_map=None,
    status_override=None,
    partial_ok_before_error=None,
    short_repeats=None,
    gpu_procs_map=None,
    stdout_log_map=None,
    refs_cache=None,
):
    """Build a synthetic protocol-1 dist result bundle for `ks-gemm-rs-004`."""
    corrupt_map = corrupt_map or {}
    subtle_non_bit_exact_map = subtle_non_bit_exact_map or {}
    status_override = status_override or {}
    partial_ok_before_error = partial_ok_before_error or {}
    short_repeats = short_repeats or {}
    gpu_procs_map = gpu_procs_map or {}
    stdout_log_map = stdout_log_map or {}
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
        refs = refs_cache[tid] if refs_cache and tid in refs_cache else reference_outputs(test)
        corrupt_pairs = corrupt_map.get(tid, set())
        subtle_pairs = subtle_non_bit_exact_map.get(tid, set())
        proc_overrides = gpu_procs_map.get(tid, {})

        def write_ok_repeats(count):
            with tempfile.TemporaryDirectory() as work:
                work = Path(work)
                for rep in range(count):
                    for r in range(2):
                        (work / f'rank{r}.exit').write_text('0')
                        out_t = refs[r]
                        if (rep, r) in subtle_pairs:
                            out_t = _within_tolerance_non_bit_exact_tensor(out_t)
                        elif (rep, r) in corrupt_pairs:
                            vals = list(struct.unpack(f'<{len(out_t.data) // 2}e', out_t.data))
                            vals[0] = _corrupt_fp16(vals[0])
                            out_t = tensorfile.Tensor('fp16', out_t.shape, struct.pack(f'<{len(vals)}e', *vals))
                        topo_t = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, 2, 1, mode_code))
                        p_vals = proc_overrides.get((rep, r), (1, 0, 0, 1, 0, 0))
                        proc_t = tensorfile.Tensor('int32', (6,), struct.pack('<6i', *p_vals))
                        for name, tensor in (('output', out_t), ('topology', topo_t), ('gpu_processes', proc_t)):
                            key = f'rank{r}/{name}'
                            digest = tensor.sha256()
                            counts = meta['distinct'].setdefault(key, {})
                            counts[digest] = counts.get(digest, 0) + 1
                            for dest in (work / (key + '.tensor'), tdir / 'out' / key / (digest + '.tensor')):
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                tensorfile.write(dest, tensor)
                    rec = dist.one_run(test, work, 0)
                    meta['runs'].append(rec)

        if tid in status_override:
            err_status = status_override[tid]
            prefix_ok = partial_ok_before_error.get(tid, 0)
            if prefix_ok:
                write_ok_repeats(prefix_ok)
            meta['status'] = manifest['tests'][tid] = err_status
            exit_code = run.COMPILE_ERROR_EXIT if err_status == 'compile_error' else 1
            meta['runs'].append({'status': err_status, 'exit_code': exit_code,
                                 'rank_status': [err_status, 'ok'], 'outputs': {}})
            _dump(tdir / 'meta.json', meta)
        else:
            write_ok_repeats(actual_repeats)
            meta['status'] = manifest['tests'][tid] = 'ok'
            _dump(tdir / 'meta.json', meta)

        if tid in stdout_log_map:
            (tdir / 'stdout.log').write_text(stdout_log_map[tid], encoding='utf-8')
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


class KSGemmRS004Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        batch = harness_request()
        cls.refs_cache = {t['id']: reference_outputs(t) for t in batch['tests']}

    def test_batch_schema_supersedes_003_and_reserved_pair_text(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, harness_request())
        self.assertEqual(batch['batch_id'], 'ks-gemm-rs-004')
        self.assertEqual(batch['supersedes'], 'ks-gemm-rs-003')
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'tilescale'})

        notes_text = '\n'.join(batch['notes'])
        self.assertIn('ks-gemm-rs-003', notes_text)
        self.assertIn('reserved', notes_text.lower())
        self.assertIn('foreign compute processes', notes_text.lower())
        self.assertIn('inconclusive (environment)', notes_text)
        self.assertIn('#1709 observed-failure class', notes_text)

        readme = (HERE / 'README.md').read_text(encoding='utf-8')
        self.assertIn('supersedes', readme.lower())
        self.assertIn('ks-gemm-rs-003', readme)
        self.assertIn('reserved', readme.lower())
        self.assertIn('foreign compute processes', readme.lower())
        self.assertIn('inconclusive (environment)', readme)
        self.assertIn('observed-failure', readme)
        self.assertIn('#1709', readme)

        by_id = {t['id']: t for t in batch['tests']}
        prev_by_id = {t['id']: t for t in prev_request()['tests']}
        self.assertEqual(set(by_id), set(prev_by_id))
        for tid, test in by_id.items():
            prev = prev_by_id[tid]
            self.assertEqual(test['launch'], prev['launch'], tid)
            self.assertEqual(test['inputs'], prev['inputs'], tid)
            self.assertEqual(test['repeats'], prev['repeats'], tid)
            self.assertEqual(test['ranks'], prev['ranks'], tid)
            self.assertEqual(test['launcher'], 'tilescale', tid)
            self.assertEqual(
                [o['name'] for o in test['outputs']],
                ['output', 'topology', 'gpu_processes'],
                tid,
            )
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertEqual(set(checks), {'A', 'B'})
                self.assertTrue(all(v['match'] for v in checks.values()))

    def test_modules_json_pins_64_lowercase_hex_and_match_003(self):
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
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / 'pinned' / 'reduce_scatter_utils.py'
            src_path.parent.mkdir(parents=True)
            src_path.write_text(sample, encoding='utf-8')
            before = src_path.read_bytes()
            scratch = Path(tmp) / 'scratch'
            scratch.mkdir()
            dest = write_restored_rs_utils(src_path, scratch)
            self.assertEqual(src_path.read_bytes(), before)
            self.assertEqual(dest.read_text(encoding='utf-8'), patched)

    def test_gpu_process_query_own_vs_foreign_and_probe_failure(self):
        gpu_csv = (
            '0, GPU-00000000-0000-0000-0000-000000000000\n'
            '1, GPU-11111111-1111-1111-1111-111111111111\n'
            '2, GPU-22222222-2222-2222-2222-222222222222\n'
            '3, GPU-33333333-3333-3333-3333-333333333333\n'
        )
        with tempfile.TemporaryDirectory() as proc_tmp:
            proc_root = Path(proc_tmp)
            # Fake process tree: launcher 500 -> rank0 501, rank1 502; foreign 9999 under init 1.
            (proc_root / '500').mkdir()
            (proc_root / '500' / 'cmdline').write_bytes(b'python\x00-m\x00torch.distributed.run\x00')
            (proc_root / '500' / 'stat').write_text('500 (python) S 1 0 0\n')
            for child in (501, 502):
                (proc_root / str(child)).mkdir()
                (proc_root / str(child) / 'stat').write_text(f'{child} (python) S 500 0 0\n')
            (proc_root / '9999').mkdir()
            (proc_root / '9999' / 'stat').write_text('9999 (foreign) S 1 0 0\n')

            # 1. Clean pair (GPUs 2,3): own ranks 501/502 on GPUs 2,3; unrelated foreign 9999 on GPU 0 ignored.
            apps_clean = (
                'GPU-00000000-0000-0000-0000-000000000000, 9999, 80280\n'
                'GPU-22222222-2222-2222-2222-222222222222, 501, 1024\n'
                'GPU-33333333-3333-3333-3333-333333333333, 502, 1024\n'
            )

            def mk_runner(apps_text, rc_gpu=0, rc_apps=0):
                def _run(cmd, **_kw):
                    if '--query-gpu=index,uuid' in cmd:
                        return subprocess.CompletedProcess(cmd, rc_gpu, gpu_csv, '')
                    return subprocess.CompletedProcess(cmd, rc_apps, apps_text, '')
                return _run

            clean = query_visible_gpu_processes(
                2,
                runner=mk_runner(apps_clean),
                env={'CUDA_VISIBLE_DEVICES': '2,3'},
                proc_root=proc_root,
                pid=501,
                ppid=500,
            )
            self.assertEqual(
                clean,
                {'query_ok': True, 'visible_gpu_count': 2, 'own_count': 2, 'foreign_count': 0, 'foreign_mem_mib': 0},
            )

            # 2. Foreign processes on visible pair GPUs 2,3 (including one with [N/A] memory).
            apps_dirty = (
                'GPU-22222222-2222-2222-2222-222222222222, 501, 1024\n'
                'GPU-22222222-2222-2222-2222-222222222222, 9999, 80280\n'
                'GPU-33333333-3333-3333-3333-333333333333, 8888, [N/A]\n'
            )
            dirty = query_visible_gpu_processes(
                2,
                runner=mk_runner(apps_dirty),
                env={'CUDA_VISIBLE_DEVICES': '2,3'},
                proc_root=proc_root,
                pid=501,
                ppid=500,
            )
            self.assertTrue(dirty['query_ok'])
            self.assertEqual(dirty['own_count'], 1)
            self.assertEqual(dirty['foreign_count'], 2)
            self.assertEqual(dirty['foreign_mem_mib'], 80280)

            # 3. Blind probe (nvidia-smi lists GPUs but 0 compute apps, e.g. PID namespace) -> query_ok=False (B1).
            blind = query_visible_gpu_processes(
                2,
                runner=mk_runner(''),
                env={'CUDA_VISIBLE_DEVICES': '2,3'},
                proc_root=proc_root,
                pid=501,
                ppid=500,
            )
            self.assertEqual(
                blind,
                {'query_ok': False, 'visible_gpu_count': 2, 'own_count': 0, 'foreign_count': 0, 'foreign_mem_mib': 0},
            )

            # 4. nvidia-smi failure -> query_ok=False.
            failed = query_visible_gpu_processes(
                2,
                runner=mk_runner('', rc_apps=1),
                env={'CUDA_VISIBLE_DEVICES': '0,1'},
                proc_root=proc_root,
                pid=501,
                ppid=500,
            )
            self.assertFalse(failed['query_ok'])

    def test_harness_mock_emits_start_end_gpu_procs_on_success_and_oom(self):
        by_id = {t['id']: t for t in harness_request()['tests']}
        test = by_id['gemm_rs/overlapped_barrier_restored/boundary']
        torch_mod, dist_mod, tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod = (
            MagicMock() for _ in range(7)
        )
        torch_mod.distributed = dist_mod
        host_mod.init_dist.return_value = (0, 2, 'grp')
        topo_mod.has_fullmesh_nvlink.return_value = True

        probe_results = iter([
            {'query_ok': True, 'visible_gpu_count': 2, 'own_count': 1, 'foreign_count': 0, 'foreign_mem_mib': 0},
            {'query_ok': True, 'visible_gpu_count': 2, 'own_count': 2, 'foreign_count': 1, 'foreign_mem_mib': 80280},
        ])
        in_a = MagicMock(shape=(2, 384, 128))
        in_b = MagicMock(shape=(2, 128, 512))
        out_y = MagicMock(shape=(192, 512))
        out_topo = MagicMock(shape=(4,), device='cuda:0')
        out_procs = MagicMock(shape=(6,), device='cuda:0')

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
                patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                patch.dict(
                    harness_run.__globals__,
                    runtime=lambda **_kw: (tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod),
                    query_visible_gpu_processes=lambda *_a, **_kw: next(probe_results),
                ):
            harness_run(
                0, 2,
                {'A': in_a, 'B': in_b},
                {'output': out_y, 'topology': out_topo, 'gpu_processes': out_procs},
                test['launch'],
            )

        tensor_args = [call.args[0] for call in torch_mod.tensor.call_args_list]
        self.assertIn([0, 2, 1, 3], tensor_args)
        self.assertIn([1, 0, 0, 1, 1, 80280], tensor_args)
        lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith(GPU_PROCS_TAG + ' ')]
        self.assertEqual(len(lines), 2)
        p_start = json.loads(lines[0].split(' ', 1)[1])
        p_end = json.loads(lines[1].split(' ', 1)[1])
        self.assertEqual((p_start['phase'], p_start['foreign_count']), ('start', 0))
        self.assertEqual((p_end['phase'], p_end['foreign_count'], p_end['foreign_mem_mib']), ('end', 1, 80280))

        # Even if get_allocator raises CUDA OOM, finally still emits the end GPU process line!
        tl_mod.get_allocator.side_effect = RuntimeError('CUDA out of memory')
        probe_oom = iter([
            {'query_ok': True, 'visible_gpu_count': 2, 'own_count': 1, 'foreign_count': 0, 'foreign_mem_mib': 0},
            {'query_ok': True, 'visible_gpu_count': 2, 'own_count': 1, 'foreign_count': 2, 'foreign_mem_mib': 160560},
        ])
        buf_oom = io.StringIO()
        with contextlib.redirect_stdout(buf_oom), \
                patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                patch.dict(
                    harness_run.__globals__,
                    runtime=lambda **_kw: (tl_mod, host_mod, topo_mod, overlapped_mod, rs_utils_mod),
                    query_visible_gpu_processes=lambda *_a, **_kw: next(probe_oom),
                ):
            with self.assertRaisesRegex(RuntimeError, 'CUDA out of memory'):
                harness_run(
                    0, 2,
                    {'A': in_a, 'B': in_b},
                    {'output': out_y, 'topology': out_topo, 'gpu_processes': out_procs},
                    test['launch'],
                )
        oom_lines = [ln for ln in buf_oom.getvalue().splitlines() if ln.startswith(GPU_PROCS_TAG + ' ')]
        self.assertEqual(len(oom_lines), 2)
        self.assertEqual(json.loads(oom_lines[1].split(' ', 1)[1])['foreign_count'], 2)

    def test_boundary_bit_exactness_enforced_even_within_fp16_tolerance(self):
        """Fails if boundary entries use FP16 tolerance instead of strict bit-exactness."""
        # 1. Upstream boundary has a within-tolerance non-bit-exact repeat -> MUST flag & yield confirmed (not withdrawn).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                subtle_non_bit_exact_map={'gemm_rs/overlapped/boundary': {(7, 0)}},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            bnd = report['tests']['gemm_rs/overlapped/boundary']
            self.assertTrue(bnd['exact_mode'])
            self.assertFalse(bnd['bit_identical'])
            self.assertEqual(bnd['non_bit_exact_repeats'], 1)
            self.assertEqual(bnd['non_bit_exact_rank_repeats'], 1)
            self.assertEqual(bnd['failed_repeats'], 1)
            self.assertEqual(bnd['failed_rank_repeats'], 1)
            self.assertEqual(bnd['status'], 'flaky_mismatch')
            self.assertEqual(report['candidate']['verdict'], 'confirmed')

        # 2. Barrier-restored boundary has a within-tolerance non-bit-exact repeat -> MUST yield inconclusive (never confirmed).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={'gemm_rs/overlapped/normal': {(0, 0)}},
                subtle_non_bit_exact_map={'gemm_rs/overlapped_barrier_restored/boundary': {(3, 1)}},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            rbnd = report['tests']['gemm_rs/overlapped_barrier_restored/boundary']
            self.assertFalse(rbnd['bit_identical'])
            self.assertEqual(rbnd['non_bit_exact_repeats'], 1)
            self.assertEqual(rbnd['failed_repeats'], 1)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive')

    def test_partial_boundary_non_bit_exact_and_foreign_process_reproduces_2460(self):
        """Reproduces #2460: 13 completed boundary repeats (10 non-bit-exact) before OOM + foreign process."""
        partial_corrupt = {(rep, 0) for rep in range(10)}
        foreign_log = (
            f'{GPU_PROCS_TAG} '
            + json.dumps({
                'phase': 'end', 'rank': 0, 'query_ok': True,
                'visible_gpu_count': 2, 'own_count': 0,
                'foreign_count': 2, 'foreign_mem_mib': 160560,
            })
            + '\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={
                    'gemm_rs/overlapped/normal': {(0, 0), (1, 0)},
                    'gemm_rs/overlapped/boundary': partial_corrupt,
                },
                status_override={
                    'gemm_rs/overlapped/boundary': 'runtime_error',
                    'gemm_rs/overlapped_barrier_restored/normal': 'runtime_error',
                    'gemm_rs/overlapped_barrier_restored/boundary': 'runtime_error',
                    'gemm_rs/two_phase_control/exact': 'runtime_error',
                },
                partial_ok_before_error={'gemm_rs/overlapped/boundary': 13},
                stdout_log_map={'gemm_rs/overlapped/boundary': foreign_log},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive (environment)')
            self.assertTrue(report['candidate']['environment_compromised'])
            self.assertEqual(report['candidate_pinned'], report['candidate'])
            self.assertIn('gemm_rs/overlapped/boundary', report['candidate']['foreign_gpu_process_entries'])
            bnd = report['tests']['gemm_rs/overlapped/boundary']
            self.assertEqual(bnd['status'], 'runtime_error')
            self.assertEqual(bnd['repeats_ok'], 13)
            self.assertEqual(bnd['non_bit_exact_repeats'], 10)
            self.assertEqual(bnd['failed_repeats'], 10)
            self.assertFalse(bnd['bit_identical'])
            self.assertGreater(bnd['max_abs'], 0.0)
            self.assertTrue(
                any('10/13 repeats non-bit-exact' in r for r in report['candidate']['reasons']),
                report['candidate']['reasons'],
            )

    def test_foreign_process_in_tensor_or_probe_failure_marks_inconclusive_environment(self):
        """Pinned reading (judge at 9304c8a64): any foreign process or failed probe decides."""
        # 1. Foreign process appears at end of a passing repeat in gpu_processes tensor.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={'gemm_rs/overlapped/normal': {(0, 0)}},
                gpu_procs_map={'gemm_rs/overlapped/normal': {(4, 1): (1, 0, 0, 1, 1, 80280)}},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate_pinned']['verdict'], 'inconclusive (environment)')
            self.assertTrue(report['tests']['gemm_rs/overlapped/normal']['gpu_processes']['foreign_detected'])
            self.assertEqual(report['tests']['gemm_rs/overlapped/normal']['gpu_processes']['max_foreign_mem_mib'], 80280)

        # 2. Foreign process already present at start of a repeat.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                gpu_procs_map={'gemm_rs/two_phase_control/exact': {(0, 0): (1, 1, 4096, 1, 1, 4096)}},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate_pinned']['verdict'], 'inconclusive (environment)')

        # 3. GPU process probe fails (query_ok == 0) -> inconclusive (environment).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                gpu_procs_map={'gemm_rs/overlapped/boundary': {(0, 0): (0, 0, 0, 1, 0, 0)}},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive (environment)')
            self.assertEqual(report['candidate_pinned'], report['candidate'])
            self.assertIn('gemm_rs/overlapped/boundary', report['candidate']['gpu_probe_failed_entries'])

        # 4. Blind probe in stdout.log (own_count == 0 even if query_ok=True) & truncated log line -> inconclusive (environment) without crashing.
        blind_and_truncated_log = (
            f'{GPU_PROCS_TAG} {{"phase":"start","rank":0,"query_ok":true,"own_count":0,"foreign_count":0,"foreign_mem_mib":0}}\n'
            f'{GPU_PROCS_TAG} {{"phase":"end","rank":0,"truncated\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                stdout_log_map={'gemm_rs/overlapped/normal': blind_and_truncated_log},
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive (environment)')
            self.assertEqual(report['candidate_pinned'], report['candidate'])
            self.assertIn('gemm_rs/overlapped/normal', report['candidate']['gpu_probe_failed_entries'])
            self.assertEqual(report['tests']['gemm_rs/overlapped/normal']['gpu_processes']['unparseable_lines'], 1)

    def test_foreign_process_alone_is_disclosed_not_decisive(self):
        """(a) Owner list 67: complete repeats and good probes -> foreign process changes no verdict, only discloses."""
        cases = (
            # (corrupt_map, foreign entry, expected verdict without the foreign process)
            ({'gemm_rs/overlapped/normal': {(0, 0)}}, 'gemm_rs/overlapped/normal', 'confirmed'),
            ({}, 'gemm_rs/two_phase_control/exact', 'withdrawn'),
            ({'gemm_rs/overlapped_barrier_restored/normal': {(2, 0)}}, 'gemm_rs/overlapped_barrier_restored/boundary', 'inconclusive'),
        )
        for corrupt, foreign_tid, expected in cases:
            reports = []
            for procs in ({}, {foreign_tid: {(4, 1): (1, 0, 0, 1, 2, 80280)}}):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _make_bundle(root, corrupt_map=corrupt, gpu_procs_map=procs, refs_cache=self.refs_cache)
                    reports.append(judge_fn(root, COMMIT))
            clean, shared = reports
            self.assertEqual(clean['candidate']['verdict'], expected, foreign_tid)
            self.assertEqual(shared['candidate']['verdict'], expected, foreign_tid)
            self.assertFalse(shared['candidate']['environment_compromised'], foreign_tid)
            self.assertEqual(shared['candidate']['foreign_gpu_process_entries'], [foreign_tid])
            self.assertEqual(shared['foreign_gpu_process_disclosure'][foreign_tid],
                             {'foreign_detected': True, 'max_foreign_count': 2, 'max_foreign_mem_mib': 80280})
            self.assertEqual(clean['candidate']['reasons'], shared['candidate']['reasons'][:-1], foreign_tid)
            self.assertTrue(shared['candidate']['reasons'][-1].startswith('disclosed, not decisive'), foreign_tid)
            self.assertEqual(shared['candidate_pinned']['verdict'], 'inconclusive (environment)', foreign_tid)
            self.assertEqual(clean['candidate_pinned'], clean['candidate'], foreign_tid)

    def test_foreign_process_with_failed_probe_stays_inconclusive_environment(self):
        """(b) Foreign process plus a failed probe -> inconclusive (environment) in both readings."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={'gemm_rs/overlapped/normal': {(0, 0)}},
                gpu_procs_map={
                    'gemm_rs/overlapped/normal': {(4, 1): (1, 0, 0, 1, 1, 80280)},
                    'gemm_rs/overlapped/boundary': {(0, 0): (0, 0, 0, 1, 0, 0)},
                },
                refs_cache=self.refs_cache,
            )
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'inconclusive (environment)')
            self.assertEqual(report['candidate_pinned'], report['candidate'])
            self.assertEqual(report['candidate']['gpu_probe_failed_entries'], ['gemm_rs/overlapped/boundary'])
            self.assertTrue(any(r.startswith('foreign GPU compute processes') for r in report['candidate']['reasons']))

    def test_foreign_process_with_oom_or_incomplete_stays_inconclusive(self):
        """(c) OOM (runtime_error) or short repeats -> inconclusive; with a foreign process, inconclusive (environment)."""
        upstream_fail = {'gemm_rs/overlapped/normal': {(0, 0)}}
        foreign = {'gemm_rs/overlapped/boundary': {(0, 0): (1, 2, 160560, 1, 2, 160560)}}
        cases = (
            {'status_override': {'gemm_rs/overlapped_barrier_restored/normal': 'runtime_error'}},
            {'status_override': {'gemm_rs/two_phase_control/exact': 'runtime_error'}},
            {'short_repeats': {'gemm_rs/overlapped_barrier_restored/boundary': 12}},
        )
        for kwargs in cases:
            for procs, expected in (({}, 'inconclusive'), (foreign, 'inconclusive (environment)')):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _make_bundle(root, corrupt_map=upstream_fail, gpu_procs_map=procs,
                                 refs_cache=self.refs_cache, **kwargs)
                    report = judge_fn(root, COMMIT)
                    self.assertEqual(report['candidate']['verdict'], expected, kwargs)
                    self.assertEqual(report['candidate_pinned'], report['candidate'], kwargs)

    def test_judge_candidate_confirmed_withdrawn_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(
                root,
                corrupt_map={
                    'gemm_rs/overlapped/normal': {(0, 0), (1, 1)},
                    'gemm_rs/overlapped/boundary': {(3, 1)},
                },
                refs_cache=self.refs_cache,
            )
            cli = [sys.executable, '-B', str(HERE / 'judge.py'), tmp, '--request-commit', COMMIT]
            report = json.loads(subprocess.check_output(cli, text=True))
            self.assertEqual(report['batch_id'], 'ks-gemm-rs-004')
            self.assertEqual(report['supersedes'], 'ks-gemm-rs-003')
            self.assertEqual(report['candidate']['verdict'], 'confirmed')
            self.assertFalse(report['candidate']['environment_compromised'])
            self.assertEqual(report['candidate_pinned'], report['candidate'])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(root, refs_cache=self.refs_cache)
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['candidate']['verdict'], 'withdrawn')
            for tid, row in report['tests'].items():
                self.assertEqual(row['status'], 'pass', tid)
                self.assertTrue(row['bit_identical'], tid)
                self.assertFalse(row['gpu_processes']['foreign_detected'], tid)

    def test_reference_matches_lean_witnesses(self):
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
        batch = harness_request()
        for test in batch['tests']:
            tid = test['id']
            corrupt_pairs = {(rep, 0) for rep in range(test['repeats'])}
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_bundle(root, corrupt_map={tid: corrupt_pairs}, refs_cache=self.refs_cache)
                report = judge_fn(root, COMMIT)
                self.assertEqual(report['tests'][tid]['status'], 'value_mismatch', tid)
                expected_verdict = (
                    'confirmed'
                    if tid in ('gemm_rs/overlapped/normal', 'gemm_rs/overlapped/boundary')
                    else 'inconclusive'
                )
                self.assertEqual(report['candidate']['verdict'], expected_verdict, tid)


if __name__ == '__main__':
    unittest.main()
