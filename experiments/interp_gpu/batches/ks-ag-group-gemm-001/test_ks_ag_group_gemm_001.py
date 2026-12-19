"""CPU-only unit tests for protocol-1 GPU batch `ks-ag-group-gemm-001` (Refs #297)."""
from hashlib import sha256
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
harness_build = run.load_entry('harness.py::build', HERE)
verify_pinned_module = run.load_entry('harness.py::verify_pinned_module', HERE)
judge_fn = run.load_entry('judge.py::judge', HERE)
expected_values = run.load_entry('judge.py::expected_values', HERE)
COMMIT = 'c' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _make_bundle(
    root,
    *,
    drop_wait_stale=False,
    break_fixture=False,
    swap_wrong=False,
    corrupt_test=None,
    force_positive_test=None,
):
    batch = harness_request()
    fixture_test = next(t for t in batch['tests'] if t['id'] == 'ag_group_gemm/fixture')
    fixture_exp = expected_values(fixture_test)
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
        exp = expected_values(test)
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
            for rep in range(test['repeats']):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0')
                    g_vals = exp[r]['G']
                    rdy_vals = exp[r]['Ready']
                    y_vals = list(exp[r]['Y'])
                    if tid == 'ag_group_gemm/negative_drop_wait' and drop_wait_stale and r == 0 and rep == 2:
                        y_vals[1] = 0  # stale read of peer token 1
                    if tid == 'ag_group_gemm/fixture' and break_fixture and r == 0:
                        y_vals[0] += 99
                    if tid == 'ag_group_gemm/negative_swap_experts' and swap_wrong and r == 1:
                        y_vals[0] += 1
                    if tid == corrupt_test and r == 0:
                        y_vals[0] += 99
                    if tid == force_positive_test:
                        # Force the unswapped positive control output on negative controls.
                        y_vals = list(fixture_exp[r]['Y'])
                    tensors = {
                        'G': tensorfile.Tensor('int32', (2, 2), struct.pack('<4i', *g_vals)),
                        'Ready': tensorfile.Tensor('int32', (2,), struct.pack('<2i', *rdy_vals)),
                        'Y': tensorfile.Tensor('int32', (2,), struct.pack('<2i', *y_vals)),
                    }
                    for name, tensor in tensors.items():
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


class KSAgGroupGemm001Tests(unittest.TestCase):
    def test_batch_schema_inputs_and_fixture_math(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, harness_request())
        self.assertEqual(len(batch['tests']), 5)
        self.assertEqual(len({t['launch']['source_sha256'] for t in batch['tests']}), 3)

        by_id = {t['id']: t for t in batch['tests']}
        fix = expected_values(by_id['ag_group_gemm/fixture'])
        self.assertEqual(fix[0]['Y'], (7, 10))
        self.assertEqual(fix[1]['Y'], (12, 19))
        self.assertEqual(fix[0]['G'], (1, 2, 3, 4))
        self.assertEqual(fix[0]['Ready'], (0, 1))
        self.assertEqual(fix[1]['Ready'], (1, 0))

        swapped = expected_values(by_id['ag_group_gemm/negative_swap_experts'])
        self.assertEqual(swapped[0]['Y'], (4, 17))
        self.assertEqual(swapped[1]['Y'], (9, 26))

        for test in batch['tests']:
            with tempfile.TemporaryDirectory() as tmp:
                checks = run.write_inputs(test, Path(tmp))
                self.assertTrue(all(v['match'] for v in checks.values()))

    def test_pins_and_compile_error(self):
        mod = SimpleNamespace(__file__=__file__)
        verify_pinned_module(mod, sha256(Path(__file__).read_bytes()).hexdigest(), 'self')
        with self.assertRaises(ValueError):
            verify_pinned_module(mod, '0' * 64, 'self')

        src = b'def allgather_group_gemm(): return 1'
        with self.assertRaises(harness_build.__globals__['KSAgGroupGemmCompileError']):
            harness_build(SimpleNamespace(compile=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('boom'))), None, src)

    def test_harness_mock_host_execution(self):
        test = harness_request()['tests'][0]
        torch_mod, dist_mod, tl_mod, host_mod, kernel = (MagicMock() for _ in range(5))
        torch_mod.distributed = dist_mod
        host_mod.init_dist.return_value = (0, 2, 'grp')
        outs = {k: MagicMock() for k in ('G', 'Ready', 'Y')}
        with patch.dict(os.environ, {'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '2'}), \
                patch.dict(sys.modules, {'torch': torch_mod, 'torch.distributed': dist_mod}), \
                patch.dict(harness_run.__globals__, runtime=lambda: (tl_mod, host_mod), build=lambda *a: kernel):
            harness_run(0, 2, {}, outs, test['launch'])
        kernel.initialize.assert_called_once()
        kernel.assert_called_once()
        self.assertEqual(tl_mod.tensor.call_count, 3)
        tl_mod.get_allocator.return_value.close.assert_called_once()
        dist_mod.destroy_process_group.assert_called_once()

    def test_judge_verdicts_and_control_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(root, drop_wait_stale=True)
            cli = [sys.executable, str(HERE / 'judge.py'), tmp, '--request-commit', COMMIT]
            report = json.loads(subprocess.check_output(cli, text=True))
            self.assertEqual(report['tests']['ag_group_gemm/fixture']['status'], 'pass')
            self.assertEqual(report['tests']['ag_group_gemm/normal']['status'], 'pass')
            self.assertEqual(report['tests']['ag_group_gemm/boundary']['status'], 'pass')
            self.assertEqual(report['tests']['ag_group_gemm/negative_drop_wait']['status'], 'numerical_trigger')
            self.assertEqual(report['tests']['ag_group_gemm/negative_drop_wait']['stale_reads'], 1)
            self.assertEqual(report['tests']['ag_group_gemm/negative_swap_experts']['status'], 'pass')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_bundle(root, break_fixture=True, swap_wrong=True)
            report = judge_fn(root, COMMIT)
            self.assertEqual(report['tests']['ag_group_gemm/fixture']['status'], 'value_mismatch')
            self.assertEqual(report['tests']['ag_group_gemm/negative_drop_wait']['status'], 'invalid_control')
            self.assertEqual(report['tests']['ag_group_gemm/negative_swap_experts']['status'], 'value_mismatch')

    def test_reference_matches_lean_witness(self):
        """Tie pure-Python `expected_values` to Lean witness `Kernels.lean:113-137`.

        Reference: `bench/tilelang/moe/allgather_group_gemm/Kernels.lean:113-137`:
        - `initial` (L113-121): `X = [[1, 2], [3, 4]]`, `W = [[[2, 1], [3, 2]], [[1, 4], [2, 5]]]`.
        - `expected` (L129-131) & `#guard` (L133-135): `y00=7, y01=10, y10=12, y11=19, ready0=1, ready1=1`.
        - Negative `#guard` (L137): `swapExperts = true` differs from `expected` (`Y = [4, 17]` / `[9, 26]`).
        """
        by_id = {t['id']: t for t in harness_request()['tests']}
        fix = expected_values(by_id['ag_group_gemm/fixture'])
        self.assertEqual(fix[0], {'G': (1, 2, 3, 4), 'Ready': (0, 1), 'Y': (7, 10)})
        self.assertEqual(fix[1], {'G': (1, 2, 3, 4), 'Ready': (1, 0), 'Y': (12, 19)})

        # Also exercise the generated-input unpacking branch of `expected_values` with the exact Lean `initial`.
        x_tensor = tensorfile.Tensor('int32', (2, 2), struct.pack('<4i', 1, 2, 3, 4))
        w_tensor = tensorfile.Tensor('int32', (2, 2, 2), struct.pack('<8i', 2, 1, 3, 2, 1, 4, 2, 5))
        synth_test = {
            'launch': {'input_mode': 'generated', 'variant': 'control'},
            'inputs': [
                {'name': 'X', 'dtype': 'int32', 'shape': [2, 2], 'gen': {'class': 'normal', 'seed': 0}},
                {'name': 'W', 'dtype': 'int32', 'shape': [2, 2, 2], 'gen': {'class': 'normal', 'seed': 1}},
            ],
        }
        with patch.object(
            expected_values.__globals__['gen_inputs'],
            'generate',
            side_effect=[x_tensor, w_tensor],
        ):
            gen_out = expected_values(synth_test)
        self.assertEqual(gen_out, fix)

        swapped = expected_values(by_id['ag_group_gemm/negative_swap_experts'])
        self.assertEqual(swapped[0]['Y'], (4, 17))
        self.assertEqual(swapped[1]['Y'], (9, 26))
        self.assertNotEqual((swapped[0]['Y'], swapped[1]['Y']), (fix[0]['Y'], fix[1]['Y']))

    def test_forbidden_outcome_every_test(self):
        """Corrupting or forcing positive output on EVERY batch entry yields a non-pass status."""
        batch = harness_request()
        seen = set()
        for test in batch['tests']:
            tid = test['id']
            seen.add(tid)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_bundle(root, corrupt_test=tid)
                report = judge_fn(root, COMMIT)
                row = report['tests'][tid]
                self.assertNotEqual(row['status'], 'pass', tid)
                if tid == 'ag_group_gemm/negative_drop_wait':
                    self.assertEqual(row['status'], 'unexpected_mismatch', tid)
                else:
                    self.assertEqual(row['status'], 'value_mismatch', tid)

            if tid == 'ag_group_gemm/negative_swap_experts':
                # Deterministic negative control: forcing unswapped positive control output must fail.
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _make_bundle(root, force_positive_test=tid)
                    report = judge_fn(root, COMMIT)
                    row = report['tests'][tid]
                    self.assertEqual(row['status'], 'value_mismatch', tid)
            elif tid == 'ag_group_gemm/negative_drop_wait':
                # Observational negative control: clean positive control output must not be 'pass' or 'numerical_trigger'.
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _make_bundle(root, force_positive_test=tid)
                    report = judge_fn(root, COMMIT)
                    row = report['tests'][tid]
                    self.assertEqual(row['status'], 'no_trigger', tid)
                    self.assertNotEqual(row['status'], 'pass', tid)

        self.assertEqual(
            seen,
            {
                'ag_group_gemm/fixture',
                'ag_group_gemm/normal',
                'ag_group_gemm/boundary',
                'ag_group_gemm/negative_drop_wait',
                'ag_group_gemm/negative_swap_experts',
            },
        )


if __name__ == '__main__':
    unittest.main()
