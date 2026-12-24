"""CPU-only unit tests for Protocol-1 GPU batch `t08-k20-put-scatter-002` (Issues #2621, #2708)."""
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
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import dist, run  # noqa: E402
from interp import compare as interp_compare, tensorfile  # noqa: E402

runner_mod = run.load_entry('runner.py::request', HERE).__globals__
runner_request = runner_mod['request']
runner_run = runner_mod['run']
runner_main = runner_mod['main']
judge_fn = run.load_entry('judge.py::judge', HERE)
ref_fn = run.load_entry('judge.py::reference_outputs', HERE)
staged_fn = run.load_entry('judge.py::staged_bf16_sum', HERE)
COMMIT = 'c' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def _perturb_bf16_tensor(t):
    vals = list(struct.unpack(f'<{len(t.data) // 2}H', t.data))
    # Flip to a distinct finite BF16 value (+64.0 vs 0.0 -> 0x4280 vs 0x0000).
    vals[0] = 0x4280 if vals[0] != 0x4280 else 0x4300
    return tensorfile.Tensor('bf16', t.shape, struct.pack(f'<{len(vals)}H', *vals))


def _make_bundle(root, refs_by_id, *, corrupt_test=None, neg_matches_ref=False):
    batch = runner_request()
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=COMMIT, limits_exceeded=[], env_mismatch=[])
    _dump(root / 'env.json', {
        'versions': {'triton_dist': '3.7.1+git7908e4ea', 'torch': '2.8.0+cu126',
                     'nvshmem_library': '3.6.5', 'nvshmem_bindings': '0.3.0'},
        'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
        'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 4,
    })
    for test in batch['tests']:
        tid = test['id']
        tdir = root / tid
        refs = refs_by_id[tid]
        is_neg = test['launch']['mode'] == 'neg_skip_intra_put'
        put_count = 0 if is_neg else 2
        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        meta = {
            'runs': [], 'distinct': {}, 'platform': platform_record(test),
            'inputs': inputs_meta, 'ranks': 4, 'launcher': test['launcher'],
            'logical_nodes': 2, 'local_ranks': 2, 'topology': 'logical-nodes',
            'repeats': test['repeats'],
        }
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for _rep in range(test['repeats']):
                for r in range(4):
                    (work / f'rank{r}.exit').write_text('0')
                    out_t = refs[r]
                    if (is_neg and not neg_matches_ref) or (tid == corrupt_test and r == 0):
                        out_t = _perturb_bf16_tensor(out_t)
                    topo_t = tensorfile.Tensor(
                        'int32', (6,), struct.pack('<6i', r, 4, r % 2, 2, 1, put_count)
                    )
                    for name, tensor in (('output', out_t), ('topology', topo_t)):
                        key = f'rank{r}/{name}'
                        digest = tensor.sha256()
                        counts = meta['distinct'].setdefault(key, {})
                        counts[digest] = counts.get(digest, 0) + 1
                        for dest in (work / (key + '.tensor'), tdir / 'out' / key / (digest + '.tensor')):
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            tensorfile.write(dest, tensor)
                meta['runs'].append(dist.one_run(test, work, 0))
        meta['status'] = manifest['tests'][tid] = 'ok'
        _dump(tdir / 'meta.json', meta)
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


class FakeTensor:
    device = 'cuda:0'

    def __init__(self, shape, data=None):
        self.shape = tuple(shape)
        self.data = data
        self.T = self
        self.zeroed = 0
        self.copied = None

    def to(self, dtype):
        return self

    def contiguous(self):
        return self

    def zero_(self):
        self.zeroed += 1
        return self

    def copy_(self, src):
        self.copied = src
        return self

    def __getitem__(self, idx):
        return FakeTensor(self.shape[1:])


class BatchTests(unittest.TestCase):
    def test_batch_json_matches_runner_check(self):
        self.assertEqual(runner_main(['--check']), 0)
        loaded = run.load_batch(HERE)
        self.assertEqual(loaded, runner_request())
        self.assertEqual([t['id'] for t in loaded['tests']], [
            'k20_put_scatter/exact',
            'k20_put_scatter/normal',
            'k20_put_scatter/neg_skip_intra_put',
        ])
        self.assertEqual(loaded['tests'][2]['launch']['expect_outcome'], 'fail')

    def test_rejects_tampered_pinned_source_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'reduce_scatter_mesh_put_fixed.py'
            bad.write_bytes(b'# tampered\n')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                runner_mod['verify_pinned_file'](
                    bad, runner_mod['T08_RS_PUT_FIXED_SHA256'], 'reduce_scatter_mesh_put_fixed.py'
                )

    def test_rejects_tampered_installed_triton_dist_module(self):
        spec = runner_request()['tests'][0]
        inputs = {'A': FakeTensor((4, 512, 64)), 'B': FakeTensor((4, 64, 256))}
        outputs = {'output': FakeTensor((128, 256)), 'topology': FakeTensor((6,))}
        with tempfile.TemporaryDirectory() as tmp:
            tampered_utils = Path(tmp) / 'utils.py'
            tampered_utils.write_bytes(b'# tampered utils\n')
            fake_utils = types.ModuleType('triton_dist.utils')
            fake_utils.__file__ = str(tampered_utils)
            fake_torch = types.ModuleType('torch')
            with patch.dict(sys.modules, {'torch': fake_torch, 'triton_dist.utils': fake_utils}), \
                    patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}):
                with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                    runner_run(0, 4, inputs, outputs, spec['launch'])

    def test_mocked_run_counts_puts_and_skips_negative_control(self):
        batch = runner_request()
        for test, expected_puts in ((batch['tests'][0], 2), (batch['tests'][2], 0)):
            with self.subTest(test=test['id']), tempfile.TemporaryDirectory() as tmp:
                utils_file = Path(tmp) / 'utils.py'
                ops_file = Path(tmp) / 'common_ops.py'
                utils_file.write_bytes(b'utils\n')
                ops_file.write_bytes(b'ops\n')
                utils_sha = runner_mod['sha256'](utils_file.read_bytes()).hexdigest()
                ops_sha = runner_mod['sha256'](ops_file.read_bytes()).hexdigest()

                fake_stream = MagicMock()
                fake_torch = types.ModuleType('torch')
                fake_torch.bfloat16 = 'bf16'
                fake_torch.int32 = 'int32'
                fake_torch.cuda = types.SimpleNamespace(
                    current_stream=lambda: fake_stream,
                    Stream=lambda **kw: MagicMock(),
                )
                fake_torch.tensor = lambda vals, dtype=None, device=None: vals

                fake_utils = types.ModuleType('triton_dist.utils')
                fake_utils.__file__ = str(utils_file)
                fake_utils.initialize_distributed = MagicMock(
                    return_value=types.SimpleNamespace(rank=lambda: 1, size=lambda: 4)
                )
                fake_utils.finalize_distributed = MagicMock()
                fake_utils.nvshmem_barrier_all_on_stream = MagicMock()
                fake_utils.has_fullmesh_nvlink = lambda: True

                fake_ops = types.ModuleType('triton_dist.kernels.nvidia.common_ops')
                fake_ops.__file__ = str(ops_file)

                scatter_bufs = [FakeTensor((512, 256)), FakeTensor((512, 256))]
                fake_ctx = types.SimpleNamespace(
                    rs_ctx=types.SimpleNamespace(
                        reset_barriers=MagicMock(),
                        scatter_bufs=scatter_bufs,
                    ),
                    finalize=MagicMock(),
                )

                class DummyKernel:
                    def __getitem__(self, grid):
                        return lambda *a, **kw: None

                fake_rs_mod = types.SimpleNamespace(kernel_intra_node_p2p_put=DummyKernel())

                def fake_gemm_rs(a, b, ctx):
                    for _ in range(2):
                        fake_rs_mod.kernel_intra_node_p2p_put[(1,)](0, 2, 128, 256, a, scatter_bufs[1])
                    return FakeTensor((128, 256))

                fake_t08_mod = types.SimpleNamespace(
                    create_gemm_rs_context=MagicMock(return_value=fake_ctx),
                    gemm_rs_multi_node=fake_gemm_rs,
                )

                inputs = {'A': FakeTensor((4, 512, 64)), 'B': FakeTensor((4, 64, 256))}
                outputs = {'output': FakeTensor((128, 256)), 'topology': FakeTensor((6,))}

                with patch.dict(
                    sys.modules,
                    {
                        'torch': fake_torch,
                        'triton_dist.utils': fake_utils,
                        'triton_dist.kernels.nvidia.common_ops': fake_ops,
                    },
                ), patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '1'}), \
                        patch.dict(runner_mod, {'TD_UTILS_SHA256': utils_sha, 'TD_COMMON_OPS_SHA256': ops_sha}), \
                        patch.dict(runner_mod, {'_load_t08_put': lambda: (fake_t08_mod, fake_rs_mod)}):
                    runner_run(1, 4, inputs, outputs, test['launch'])

                self.assertEqual(outputs['topology'].copied, [1, 4, 1, 2, 1, expected_puts])
                self.assertEqual(scatter_bufs[1].zeroed, 1)
                fake_ctx.finalize.assert_called_once()
                fake_utils.finalize_distributed.assert_called_once()

    def test_judge_passes_clean_and_rejects_corrupt_or_passing_negative(self):
        batch = runner_request()
        refs_by_id = {t['id']: ref_fn(t) for t in batch['tests']}

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'clean'
            _make_bundle(bundle, refs_by_id)
            report = judge_fn(bundle, COMMIT)
            self.assertEqual(report['overall'], 'pass')
            self.assertEqual(report['tests']['k20_put_scatter/exact']['status'], 'pass')
            self.assertTrue(report['tests']['k20_put_scatter/exact']['bit_identical'])
            self.assertEqual(report['tests']['k20_put_scatter/normal']['status'], 'pass')
            self.assertEqual(
                report['tests']['k20_put_scatter/neg_skip_intra_put']['classification'],
                'expected_fail_observed',
            )

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'corrupt_pos'
            _make_bundle(bundle, refs_by_id, corrupt_test='k20_put_scatter/exact')
            report = judge_fn(bundle, COMMIT)
            self.assertEqual(report['overall'], 'fail')
            self.assertEqual(report['tests']['k20_put_scatter/exact']['status'], 'value_mismatch')

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bad_neg'
            _make_bundle(bundle, refs_by_id, neg_matches_ref=True)
            report = judge_fn(bundle, COMMIT)
            self.assertEqual(report['overall'], 'fail')
            self.assertEqual(
                report['tests']['k20_put_scatter/neg_skip_intra_put']['classification'],
                'unexpected_negative_pass',
            )

    def test_staged_reference_accepts_kernel_order_under_cancellation(self):
        """#2708: rank 2 (104, 226) style cancellation from the -001 normal-mode bundle."""
        enc = staged_fn.__globals__['_float_to_bf16_bytes']
        bf16 = staged_fn.__globals__['_bf16']

        def gate_ok(gpu, ref):
            t = lambda vals: tensorfile.Tensor('bf16', (len(vals),), b''.join(enc(v) for v in vals))
            return interp_compare.compare(t(gpu), t(ref))['passed']

        cases = [(2.7607, 12.0784, -7.8538, -6.9854), (-11.9151, -16.4418, 9.5207, 10.3106)]
        # The GPU's kernel-order BF16 result: per-rank BF16 partials, intra-node then inter-node.
        gpu = [bf16(bf16(bf16(p0) + bf16(p1)) + bf16(bf16(p2) + bf16(p3))) for p0, p1, p2, p3 in cases]
        old_ref = [sum(c) for c in cases]  # -001: one rounding of the double sum
        new_ref = [staged_fn(c) for c in cases]
        self.assertEqual(gpu, [-0.0625, -8.75])
        for g, o, n in zip(gpu, old_ref, new_ref):
            self.assertFalse(gate_ok([g], [o]))
            self.assertTrue(gate_ok([g], [n]))
        # Negative-control style output: the intra-node peer's partial (P1, P3) is missing.
        neg = [bf16(bf16(p0) + bf16(p2)) for p0, _, p2, _ in cases]
        self.assertFalse(gate_ok(neg, new_ref))


if __name__ == '__main__':
    unittest.main()
