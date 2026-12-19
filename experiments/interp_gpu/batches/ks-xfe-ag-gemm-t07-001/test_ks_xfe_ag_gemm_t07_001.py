"""CPU-only unit tests for `ks-xfe-ag-gemm-t07-001` and cross-front-end pairing (Refs #297)."""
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
judge_fn = run.load_entry('judge.py::judge', HERE)
ts_dir = HERE.parent / 'ks-allgather-gemm-001'
ts_request = run.load_entry('harness.py::request', ts_dir)
ts_judge_fn = run.load_entry('judge.py::judge', ts_dir)
ts_ref_fn = run.load_entry('judge.py::reference_outputs', ts_dir)
bf16_pack_floats = run.load_entry('judge.py::_bf16_pack_floats', ts_dir)
COMMIT_TD = 'e' * 40
COMMIT_TS = 'f' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _corrupt_bf16(val):
    """Perturb a bf16 scalar far outside `1e-2 + 1e-2 * |val|` while remaining finite."""
    x = float(val)
    delta = max(4.0, abs(x) * 0.5)
    return x - delta if x > 1e6 else x + delta


def _bump_first_bf16(tensor):
    vals, _ = interp_compare.decode(tensor)
    mutated = list(vals)
    mutated[0] = _corrupt_bf16(mutated[0])
    return tensorfile.Tensor('bf16', tensor.shape, bf16_pack_floats(mutated))


def _ts_variant_code(launch):
    if launch['variant'] == 'fixed':
        return 2 if launch['persistent'] else 1
    return 3


def _make_t07_bundle(root, refs_by_id, *, corrupt_test=None):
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
                        out_t = _bump_first_bf16(out_t)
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


def _make_ts_bundle(root, refs_by_id, *, corrupt_original=False):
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
        code = _ts_variant_code(test['launch'])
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
                    if corrupt_original and tid == 'ag_gemm/original/exact' and r == 0:
                        out_t = _bump_first_bf16(out_t)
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


class KSXfeAgGemmT07Tests(unittest.TestCase):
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
        self.assertEqual(td_by_id['xfe_t07/exact']['inputs'], ts_by_id['ag_gemm/fixed/exact']['inputs'])
        self.assertEqual(td_by_id['xfe_t07/exact']['inputs'], ts_by_id['ag_gemm/original/exact']['inputs'])
        self.assertEqual(td_by_id['xfe_t07/normal']['inputs'], ts_by_id['ag_gemm/fixed/normal']['inputs'])

        for test in loaded['tests']:
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertTrue(all(v['match'] for v in checks.values()))

    def test_harness_mock_execution_and_tampered_module_rejection(self):
        test = self.td_batch['tests'][0]
        torch_mod = MagicMock()
        triton_mod, td_utils, t07_mod = MagicMock(), MagicMock(), MagicMock()
        td_utils.initialize_distributed.return_value = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
        td_utils.has_fullmesh_nvlink.return_value = True
        in_a = MagicMock(shape=(2, 128, 128))
        in_b = MagicMock(shape=(2, 128, 256))
        out_y = MagicMock(shape=(256, 256))
        out_topo = MagicMock(shape=(4,), device='cuda:0')

        mod_map = {
            'triton': triton_mod,
            'triton_dist.utils': td_utils,
        }
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, {'torch': torch_mod}), \
                patch.object(harness_run.__globals__['importlib'], 'import_module', side_effect=mod_map.__getitem__), \
                patch.dict(harness_run.__globals__, verify_pinned_module=lambda *a: None, _load_t07=lambda: t07_mod):
            harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])
        t07_mod.publish_ready.__getitem__.assert_called_once_with((1,))
        t07_mod.put_segment_signal.__getitem__.assert_called_once_with((1,))
        t07_mod.kernel_consumer_gemm_persistent.__getitem__.assert_called_once_with((2,))
        self.assertEqual(td_utils.nvshmem_free_tensor_sync.call_count, 2)
        td_utils.finalize_distributed.assert_called_once()

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.py'
            bad.write_text('# tampered\n')
            tampered = SimpleNamespace(__file__=str(bad), initialize_distributed=MagicMock())
            bad_map = {'triton': triton_mod, 'triton_dist.utils': tampered}
            with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                    patch.dict(sys.modules, {'torch': torch_mod}), \
                    patch.object(harness_run.__globals__['importlib'], 'import_module', side_effect=bad_map.__getitem__):
                with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                    harness_run(0, 2, {'A': in_a, 'B': in_b}, {'output': out_y, 'topology': out_topo}, test['launch'])
            tampered.initialize_distributed.assert_not_called()

    def test_cross_frontend_pair_judging_agree_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            td_root = Path(tmp) / 'td'
            ts_root = Path(tmp) / 'ts'
            _make_t07_bundle(td_root, self.td_refs)
            _make_ts_bundle(ts_root, self.ts_refs)

            cli = [sys.executable, str(HERE / 'judge.py'), str(td_root), '--request-commit', COMMIT_TD,
                   '--tilescale-bundle', str(ts_root), '--tilescale-request-commit', COMMIT_TS]
            report_td = json.loads(subprocess.check_output(cli, text=True))
            self.assertEqual(report_td['tests']['xfe_t07/exact']['status'], 'pass')
            self.assertEqual(report_td['tests']['xfe_t07/normal']['status'], 'pass')
            for pair_key, pair_row in report_td['cross_frontend_pairs'].items():
                self.assertEqual(pair_row['status'], 'agree', pair_key)

            report_ts = ts_judge_fn(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            for pair_key, pair_row in report_ts['cross_frontend_pairs'].items():
                self.assertEqual(pair_row['status'], 'agree', pair_key)

        with tempfile.TemporaryDirectory() as tmp:
            td_root = Path(tmp) / 'td'
            ts_root = Path(tmp) / 'ts'
            _make_t07_bundle(td_root, self.td_refs)
            _make_ts_bundle(ts_root, self.ts_refs, corrupt_original=True)
            report_td = judge_fn(td_root, COMMIT_TD, ts_root, COMMIT_TS)
            self.assertEqual(
                report_td['cross_frontend_pairs']['xfe_t07/exact__vs__ag_gemm/original/exact']['status'],
                'mismatch',
            )
            self.assertEqual(
                report_td['cross_frontend_pairs']['xfe_t07/exact__vs__ag_gemm/fixed/exact']['status'],
                'agree',
            )

        with tempfile.TemporaryDirectory() as tmp:
            td_root = Path(tmp) / 'td'
            ts_root = Path(tmp) / 'ts'
            _make_t07_bundle(td_root, self.td_refs, corrupt_test='xfe_t07/normal')
            _make_ts_bundle(ts_root, self.ts_refs)
            report_td = judge_fn(td_root, COMMIT_TD, ts_root, COMMIT_TS)
            self.assertEqual(report_td['tests']['xfe_t07/normal']['status'], 'value_mismatch')
            self.assertEqual(
                report_td['cross_frontend_pairs']['xfe_t07/normal__vs__ag_gemm/fixed/normal']['status'],
                'mismatch',
            )
            self.assertEqual(
                report_td['cross_frontend_pairs']['xfe_t07/exact__vs__ag_gemm/fixed/exact']['status'],
                'agree',
            )
            report_ts = ts_judge_fn(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertEqual(
                report_ts['cross_frontend_pairs']['ag_gemm/fixed/normal__vs__xfe_t07/normal']['status'],
                'mismatch',
            )
            self.assertEqual(
                report_ts['cross_frontend_pairs']['ag_gemm/fixed/exact__vs__xfe_t07/exact']['status'],
                'agree',
            )

    def test_reference_matches_t07_lean_witnesses(self):
        """Tie T07 judge's pure-Python reference to concrete T07 Lean value witnesses.

        References:
        1. `tests/lean/dist/T07FP16Exact.lean:528-563,636-644,673-676` (instantiating
           `bench/dist/tutorials/T07/FP16Exact.lean:876-903` `t07_implementsAll_fp16_exact`
           and `bench/dist/tutorials/T07/Correct.lean:72-81` `t07_implementsAll`):
           `closedShape` (`n=1, l=2, rows=128, M=256, N_per_rank=128, K=65`),
           `closedAVal r _ k = if k = 0 then r + 1 else 1`, `closedBVal d _ _ = d + 1`,
           `closed_run_two_orders` (L636-644) and `#guard`s (L673-676) proving
           `C[1][128, 5] = 132` (and quadrant outputs `65, 66, 130, 132`).
        2. `tests/lean/dist/T07FP16Exact.lean:319-335` (`fracAVal` L319-322,
           `fracBVal` L324-327, `frac_dot_exact_two_orders` L332-335):
           `[1/2, 1/4, 1/2] . [1/2, 1, 1/4] = 5/8` (`0.625`) on the direct `bf16` path.
        """
        ref_fn = judge_fn.__globals__['ts_reference_outputs']

        # 1. T07FP16Exact.lean:528-563,636-644,673-676 (`closedShape`, `closed_run_two_orders`, `#guard`s).
        rows, n_per_rank, K = 128, 128, 65
        a_flat = [
            (r + 1 if k == 0 else 1)
            for r in range(2) for _row in range(rows) for k in range(K)
        ]
        b_flat = [
            (d + 1)
            for d in range(2) for _k in range(K) for _col in range(n_per_rank)
        ]
        a_closed = tensorfile.Tensor('int8', (2, rows, K), struct.pack(f'<{len(a_flat)}b', *a_flat))
        b_closed = tensorfile.Tensor('int8', (2, K, n_per_rank), struct.pack(f'<{len(b_flat)}b', *b_flat))
        test_closed = {
            'ranks': 2,
            'launch': {'M': 2 * rows, 'N': 2 * n_per_rank, 'K': K, 'input_cast': 'bf16'},
            'inputs': [
                {'name': 'A', 'dtype': 'int8', 'shape': [2, rows, K], 'gen': {'class': 'normal', 'seed': 31}, 'sha256': a_closed.sha256()},
                {'name': 'B', 'dtype': 'int8', 'shape': [2, K, n_per_rank], 'gen': {'class': 'normal', 'seed': 32}, 'sha256': b_closed.sha256()},
            ],
        }
        with patch.object(ref_fn.__globals__['gen_inputs'], 'generate', side_effect=[a_closed, b_closed]):
            out_closed = ref_fn(test_closed)
        vals_r0, _ = interp_compare.decode(out_closed[0])
        vals_r1, _ = interp_compare.decode(out_closed[1])
        self.assertEqual(vals_r1[128 * n_per_rank + 5], 132.0)
        self.assertEqual(vals_r0[0 * n_per_rank + 0], 65.0)
        self.assertEqual(vals_r0[128 * n_per_rank + 0], 66.0)
        self.assertEqual(vals_r1[0 * n_per_rank + 0], 130.0)

        # 2. T07FP16Exact.lean:319-335 (`frac_dot_exact_two_orders`: 5/8 = 0.625, non-constant B).
        a_frac = tensorfile.Tensor('bf16', (1, 1, 3), bf16_pack_floats([0.5, 0.25, 0.5]))
        b_frac = tensorfile.Tensor('bf16', (1, 3, 1), bf16_pack_floats([0.5, 1.0, 0.25]))
        test_frac = {
            'ranks': 1,
            'launch': {'M': 1, 'N': 1, 'K': 3, 'input_cast': 'none'},
            'inputs': [
                {'name': 'A', 'dtype': 'bf16', 'shape': [1, 1, 3], 'gen': {'class': 'normal', 'seed': 33}, 'sha256': a_frac.sha256()},
                {'name': 'B', 'dtype': 'bf16', 'shape': [1, 3, 1], 'gen': {'class': 'normal', 'seed': 34}, 'sha256': b_frac.sha256()},
            ],
        }
        with patch.object(ref_fn.__globals__['gen_inputs'], 'generate', side_effect=[a_frac, b_frac]):
            out_frac = ref_fn(test_frac)
        frac_vals, _ = interp_compare.decode(out_frac[0])
        self.assertEqual(list(frac_vals), [0.625])

    def test_forbidden_outcome_every_test_standalone(self):
        """Corrupting output on EVERY standalone T07 entry yields `value_mismatch`."""
        with tempfile.TemporaryDirectory() as tmp:
            td_root = Path(tmp) / 'td'
            _make_t07_bundle(td_root, self.td_refs)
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
                _make_t07_bundle(td_root, self.td_refs, corrupt_test=tid)
                report = judge_fn(td_root, COMMIT_TD)
                row = report['tests'][tid]
                self.assertEqual(row['status'], 'value_mismatch', tid)
                self.assertGreater(row['mismatches'], 0, tid)
                for other in self.td_batch['tests']:
                    if other['id'] != tid:
                        self.assertEqual(report['tests'][other['id']]['status'], 'pass', (tid, other['id']))
        self.assertEqual(seen, {'xfe_t07/exact', 'xfe_t07/normal'})


if __name__ == '__main__':
    unittest.main()
