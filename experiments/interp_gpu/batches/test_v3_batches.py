"""CPU-only protocol, launch and rejection controls for V3.1 and V3.7."""
import inspect
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from gpurun import dist, run
from interp import tensorfile
import v3_batches as batches


def batch(mode):
    return run.load_batch(batches.HERE / batches.IDS[mode])


def runtime(calls):
    """Execute both Python entrypoints. Record device calls at the JIT boundary."""
    modules = {}
    for name in ('torch', 'triton.language.extra.cuda.libdevice', 'nvshmem.core', 'triton_dist.utils',
                 'triton_dist.language.extra', 'triton_dist.kernels.nvidia.allgather_gemm'):
        key = ''
        for part in name.split('.'):
            parent, key = key, (key + '.' + part if key else part)
            if key not in modules:
                modules[key] = MagicMock()
                if parent:
                    setattr(modules[parent], part, modules[key])

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def invoke(*args, **kw):
                params = {k: v for k, v in kw.items() if k not in ('num_warps', 'num_stages')}
                inspect.signature(self.fn).bind(*args, **params)
                calls.append((self.fn.__name__, grid, args, kw))
            return invoke

    for name in ('triton', 'triton_dist'):
        modules[name].jit = lambda fn=None, **kw: Kernel(fn) if fn is not None else Kernel
    torch = modules['torch']
    torch.float32, torch.float16, torch.int64 = 'fp32', 'fp16', 'int64'
    return modules


def tensor(shape, dtype):
    value = MagicMock(shape=tuple(shape), dtype=dtype, device='cuda')
    value.element_size.return_value = tensorfile.width(dtype)
    value.is_contiguous.return_value = True
    return value


class V3Batches(unittest.TestCase):
    def test_plan_and_request_controls(self):
        plan = json.loads(batches.MANIFEST.read_text())
        expected = list(batches.requests(plan))
        self.assertEqual([len(b['tests']) for b in expected], [3, 1, 6])
        for b in expected:
            batches.check(batches.HERE / b['batch_id'], b)
        agree, timing, distributed = expected
        self.assertEqual(agree['tests'][0]['inputs'], timing['tests'][0]['inputs'])
        self.assertEqual(agree['tests'][0]['pair'], timing['tests'][0]['pair'])
        self.assertEqual([t['ranks'] for t in distributed['tests']], [2] * 3 + [4] * 3)
        self.assertEqual(distributed['requires']['gpus'], 4)
        with tempfile.TemporaryDirectory() as tmp:
            desc = Path(tmp, 'batch.json')
            first = agree['tests'][0]
            first['inputs'][0]['sha256'] = '0' * 64
            desc.write_text(json.dumps(agree))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                batches.check(tmp, agree)
            first.update(ranks=2)
            desc.write_text(json.dumps(agree))
            with self.assertRaisesRegex(ValueError, 'one operator-selected GPU'):
                run.load_batch(tmp)
        plan['pairs'][1]['source_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
            list(batches.requests(plan))

    def test_softmax_entrypoints(self):
        calls = []
        modules = runtime(calls)
        torch = modules['torch']
        torch.empty.side_effect = lambda shape, device, dtype: tensor(shape, dtype)
        with patch.dict(sys.modules, modules):
            for test in batch('agree')['tests'] + batch('timing')['tests']:
                launch = test['launch']
                rows, width = launch['M'], launch['B']
                x, y = tensor((rows, width), 'fp32'), tensor((rows, width), 'fp32')
                args = ({'xReg': x}, {'yReg': y}, launch)
                orig, cand = (run.load_entry(test['pair'][name], batches.ROOT) for name in ('original', 'candidate'))
                calls.clear()
                torch.empty.reset_mock()
                orig(*args)
                cand(*args)
                self.assertEqual([c[0] for c in calls], ['_max', '_exp', '_sum', '_div', '_fused'])
                for _, grid, _, opts in calls:
                    self.assertEqual((grid, opts), ((rows,), dict(B=width, num_warps=4)))
                m, e, s = (calls[i][2][-1] for i in range(3))
                self.assertEqual([m.dtype, e.dtype, s.dtype], ['fp32', 'fp16', 'fp32'])
                self.assertEqual([c[2] for c in calls], [(x, m), (x, m, e), (e, s), (e, s, y), (x, y)])
                orig(*args)
                self.assertEqual(torch.empty.call_count, 3)
                for fn in (orig, cand):
                    with self.assertRaisesRegex(ValueError, 'full-row'):
                        fn(*args[:2], dict(launch, B=width - 1))
                    with self.assertRaisesRegex(ValueError, 'FP32'):
                        fn(args[0], {'yReg': tensor((rows, width), 'bf16')}, launch)

    def test_softmax_half_roundtrip(self):
        """Run the five kernel bodies on one row with scalar reductions and a software half cast."""
        modules = runtime([])
        tl = modules['triton.language']
        tl.float16, tl.float32 = 'fp16', 'fp32'
        tl.program_id.return_value = 0
        tl.arange.return_value = 0  # a vector load/store below addresses the entire row
        tl.max.side_effect = lambda v, axis: max(v)
        tl.sum.side_effect = lambda v, axis: sum(v)
        tl.load.side_effect = lambda p: p.data
        tl.store.side_effect = lambda p, value: setattr(p, 'data', value)

        def half(value):
            return struct.unpack('e', struct.pack('e', value))[0]

        class Vector(list):
            def __sub__(self, scalar):
                return Vector(v - scalar for v in self)

            def __truediv__(self, scalar):
                return Vector(v / scalar for v in self)

            def to(self, dtype):
                return Vector(map(half, self)) if dtype == 'fp16' else self

        class Buffer:
            def __add__(self, offset):
                if offset != 0:
                    raise ValueError('only row 0 in this fixture')
                return self

        modules['triton.language.extra.cuda.libdevice'].exp.side_effect = lambda v: Vector(map(math.exp, v))
        modules['triton'].jit = lambda fn: fn
        with patch.dict(sys.modules, modules):
            entry = batch('agree')['tests'][0]['pair']['candidate']
            kernels = run.load_entry(entry, batches.ROOT).__globals__
            x, m, e, s, original, candidate = (Buffer() for _ in range(6))
            x.data = Vector([2.0, 1.0, 0.0, -1.0] * 64)
            kernels['_max'](x, m, 256)
            kernels['_exp'](x, m, e, 256)
            kernels['_sum'](e, s, 256)
            kernels['_div'](e, s, original, 256)
            kernels['_fused'](x, candidate, 256)
        weights = [half(math.exp(v - 2.0)) for v in x.data]
        expected = [w / sum(weights) for w in weights]
        self.assertEqual(original.data, expected)
        self.assertEqual(candidate.data, expected)
        self.assertNotEqual(weights[1], math.exp(-1.0))

    def test_rank_entry_and_files(self):
        for rank in (0, 1):
            for test in batch('dist')['tests'][:3]:
                with self.subTest(rank=rank, test=test['id']), tempfile.TemporaryDirectory() as tmp:
                    self.drive_rank(rank, test, Path(tmp))

    def drive_rank(self, rank, test, tmp):
        calls = []
        modules = runtime(calls)
        utils = modules['triton_dist.utils']
        group = utils.initialize_distributed.return_value
        group.rank.return_value, group.size.return_value = rank, 2
        utils.nvshmem_create_tensor.side_effect = tensor
        rows = test['launch']['rows']
        inputs = [tensor(p['shape'], p['dtype']) for p in test['inputs']]
        inputs[0][rank].element_size.return_value = 2
        outputs = [tensor(p['shape'], p['dtype']) for p in test['outputs']]
        (tmp / 'spec.json').write_text(json.dumps(dict(test=test, root=str(batches.ROOT))))
        run.write_inputs(test, tmp)
        env = dict(RANK=str(rank), WORLD_SIZE='2', LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE='2')
        with patch.dict(sys.modules, modules), patch.dict(os.environ, env), \
                patch.object(run, 'to_torch', side_effect=outputs + inputs), \
                patch.object(run, 'from_torch', side_effect=lambda _, like: like):
            dist.rank_body(tmp)
            entry = run.load_entry(test['entry'], batches.ROOT)
            with self.assertRaisesRegex(ValueError, 'two ranks'):
                entry(rank, 1, {}, {}, test['launch'])
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                entry(rank, 2, {}, {}, dict(test['launch'], grid=[1]))
        self.assertEqual([c[0] for c in calls], [
            'publish_ready', 'put_segment_signal', 'await_forward', 'await_forward',
            'kernel_consumer_gemm_persistent', 'publish_ready', 'put_segment_signal',
            'kernel_consumer_gemm_persistent'])
        gathered, ready = calls[1][2][:2]
        self.assertEqual((gathered.shape, ready.shape, ready.dtype), ((rows * 2, 64), (2,), 'int64'))
        self.assertEqual([call.args[0] for call in ready.__getitem__.call_args_list],
                         [slice(rank, None), slice(0, None), slice(1, None), slice(rank, None)])
        self.assertEqual((ready.zero_.call_count, gathered.zero_.call_count), (2, 2))
        self.assertEqual(utils.nvshmem_barrier_all_on_stream.call_count, 4)
        self.assertEqual([c.args[0] for c in utils.nvshmem_free_tensor_sync.call_args_list], [ready, gathered])
        utils.finalize_distributed.assert_called_once_with()
        for send, gemm, out in zip((calls[1], calls[6]), (calls[4], calls[7]), outputs):
            self.assertEqual(send[2], (gathered, ready, rank, rows * 64, 2, 1, 1 - rank))
            self.assertEqual(gemm[1], (2,))
            self.assertEqual(gemm[2][:9], (gathered, inputs[1][rank], out, 2 * rows, 128, 64, rank, 2, ready))
            self.assertEqual(gemm[2][10:], (128, 128, 64, 8, False))
            self.assertEqual(gemm[3], dict(NUM_SMS=2, ready_value=1, local_world_size=2, num_stages=3, num_warps=8))
        for side in ('original', 'candidate'):
            result = tensorfile.read(tmp / 'run' / f'rank{rank}' / f'{side}.tensor')
            self.assertEqual(result.shape, (2 * rows, 128))


if __name__ == '__main__':
    unittest.main()
