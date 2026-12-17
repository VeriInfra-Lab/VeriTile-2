"""CPU-only tests of V3.8's actual host code and the development-side V3 CLI."""
import contextlib
import io
import json
import os
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from gpurun import run, timing
from interp import tensorfile
from test_v3_batches import batch, runtime
import v3_batches as batches
import v3_judge as judge


class Tile:
    device = 'cuda'
    is_cuda = True

    def __init__(self, shape, dtype='bf16', origin=()):
        self.shape, self.dtype, self.origin = shape, dtype, origin

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Tile((index.stop - index.start, 512), origin=(*self.origin, index.start // 128))
        return Tile(self.shape[1:], self.dtype, (*self.origin, index))

    @property
    def T(self):
        return Tile(self.shape[::-1], origin=(*self.origin, 'transpose'))

    def repeat_interleave(self, count, dim):
        if dim != 0:
            raise ValueError('wrong replication axis')
        return Tile((self.shape[0] * count, self.shape[1]), origin=(*self.origin, count))

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def zero_(self):
        return self

    def element_size(self):
        return 2

    def numel(self):
        return tensorfile.count(self.shape)

    itemsize = 2


def bindings(calls, rank):
    modules = runtime(calls)
    modules['triton'].cdiv.side_effect = lambda a, b: (a + b - 1) // b
    for key in ('nvshmem.bindings', 'nvshmem.bindings.nvshmem', 'triton_dist.kernels.nvidia.common_ops',
                'triton_dist.language.extra.libshmem_device',
                'triton_dist.language.extra.language_extra', 'triton_dist.profiler_utils'):
        parent, name = key.rsplit('.', 1)
        modules[key] = MagicMock()
        setattr(modules[parent], name, modules[key])
    modules['torch'].bfloat16 = 'bf16'
    utils = modules['triton_dist.utils']
    group = utils.initialize_distributed.return_value
    group.rank.return_value, group.size.return_value = rank, 4
    utils.NVSHMEM_SIGNAL_DTYPE = 'int64'
    slots = iter(('gemm', 'buf', 'ready', 'flags') * 2)
    utils.nvshmem_create_tensor.side_effect = lambda shape, dtype: Tile(shape, dtype, (next(slots),))
    return modules


class T08(unittest.TestCase):
    def test_request_expansion(self):
        tests = [test for test in batch('dist')['tests'] if test['id'].startswith('V3.8/')]
        self.assertEqual(len(tests), 3)
        for test in tests:
            batches.check_rs_layout(test)
            for field in ('inputs', 'outputs'):
                for index, port in enumerate(test[field]):
                    with self.subTest(case=test['id'], port=port['name']):
                        bad = deepcopy(test)
                        bad[field][index]['shape'][-1] -= 1
                        with self.assertRaisesRegex(ValueError, 'tile expansion'):
                            batches.check_rs_layout(bad)
            for key in ('physical_M', 'physical_N', 'BLOCK_M', 'BLOCK_N', 'K'):
                bad = deepcopy(test)
                bad['launch'][key] -= 1
                with self.assertRaisesRegex(ValueError, 'launch geometry'):
                    batches.check_rs_layout(bad)

        # A manifest and a request that agree on a wrong shape must still fail.
        plan = json.loads(batches.MANIFEST.read_text())
        plan['pairs'][2]['cases'][1]['outputs'][0]['shape'] = [128, 256]
        with self.assertRaisesRegex(ValueError, 'V3.8/boundary invalid V3.8 outputs'):
            list(batches.requests(plan))

    def test_transport(self):
        modules = bindings([], 0)
        modules['triton_dist'].jit = lambda fn: fn
        shmem = modules['triton_dist.language.extra'].libshmem_device
        intrinsics = modules['triton_dist.language.extra.language_extra']
        barrier = MagicMock()
        setattr(intrinsics, '__syncthreads', barrier)
        with patch.dict(sys.modules, modules):
            entry = 'experiments/interp_gpu/batches/v3-dist-001/t08_transport.py::'
            send = run.load_entry(entry + 'push', batches.ROOT)
            receive = run.load_entry(entry + 'receive', batches.ROOT)
            send('dst', 'src', 131072, 'slot', 3)
            shmem.putmem_signal_nbi_block.assert_called_once_with(
                'dst', 'src', 131072, 'slot', 1, shmem.NVSHMEM_SIGNAL_SET, 3)
            for lane in range(32):
                intrinsics.tid.return_value = lane
                receive('slot')
            shmem.signal_wait_until.assert_called_once_with('slot', shmem.NVSHMEM_CMP_EQ, 1)
            self.assertEqual(barrier.call_count, 32)

    def test_rank_entry(self):
        for test in batch('dist')['tests']:
            if test['ranks'] != 4:
                continue
            entry = run.load_entry(test['entry'], batches.ROOT)
            launch = test['launch']
            with self.assertRaises(ValueError):
                entry(0, 2, {}, {}, launch)
            for rank in range(4):
                calls = []
                modules = bindings(calls, rank)
                with patch.dict(os.environ, LOCAL_WORLD_SIZE='4', LOCAL_RANK=str(rank)), patch.dict(sys.modules, modules):
                    inputs = {t['name']: Tile(tuple(t['shape']), origin=(t['name'],)) for t in test['inputs']}
                    outputs = {t['name']: Tile(tuple(t['shape']), origin=(t['name'],)) for t in test['outputs']}
                    with self.assertRaises(ValueError):
                        entry(rank, 4, inputs, outputs, dict(launch, NUM_SMS=7))
                    entry(rank, 4, inputs, outputs, launch)
                utils = modules['triton_dist.utils']
                self.assertEqual([c.args for c in utils.nvshmem_create_tensor.call_args_list],
                                 [((512, 512), 'bf16'), ((512, 512), 'bf16'), ((4,), 'int64'), ((4,), 'int64')] * 2)
                self.assertEqual([c.args for c in modules['torch'].zeros.call_args_list], [((4,),)] * 2)
                self.assertEqual(utils.nvshmem_free_tensor_sync.call_count, 8)
                self.assertEqual(utils.nvshmem_barrier_all_on_stream.call_count, 4)
                utils.finalize_distributed.assert_called_once_with()
                for side in judge.SIDES:
                    name, grid, args, kw = calls.pop(0)
                    self.assertEqual(name, 'kernel_gemm_rs_producer_persistent')
                    self.assertEqual(grid(dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256)), (8,))
                    self.assertEqual(args[0].origin, ('A', rank, 128))
                    self.assertEqual(args[1].origin, ('B', rank, 'transpose', 256))
                    self.assertEqual([a.shape for a in args[:3]],
                                     [(512, launch['K']), (512, launch['K']), (512, 512)])
                    self.assertEqual(args[3:6], (512, 512, launch['K']))
                    self.assertEqual(args[6].shape, (4,))
                    self.assertEqual(kw, dict(NUM_SMS=8, num_stages=3, num_warps=8))
                    order = [(rank + 1 + k) % 4 for k in range(4)]

                    def check_wait(segment):
                        name, _, args, _ = calls.pop(0)
                        self.assertEqual((name, args[0].origin), ('wait_for_gemm_shard', ('ready', segment)))

                    if side == 'original':
                        for s in order:
                            check_wait(s)
                    for step, s in enumerate(order):
                        if side == 'candidate':
                            check_wait(s)
                        if step:
                            name, _, args, _ = calls.pop(0)
                            self.assertEqual((name, args[0].origin), ('receive', ('flags', s)))
                            name, _, args, _ = calls.pop(0)
                            self.assertEqual(name, 'add_continuous_kernel')
                            self.assertEqual([a.origin for a in args[:3]],
                                             [('gemm', s), ('buf', s), (side,) if step == 3 else ('buf', s)])
                            self.assertTrue(all(a.shape == (128, 512) for a in args[:3]))
                            self.assertEqual(args[3], 128 * 512)
                        if step < 3:
                            name, grid, args, _ = calls.pop(0)
                            self.assertEqual((name, grid), ('push', (1,)))
                            self.assertEqual(args[0].origin, ('buf', s))
                            self.assertEqual(args[1].origin, ('buf' if step else 'gemm', s))
                            self.assertEqual((args[2], args[3].origin, args[4]), (131072, ('flags', s), (rank + 3) % 4))
                self.assertFalse(calls)


COMMIT = 'a' * 40


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, tensorfile.Tensor):
        return tensorfile.write(path, value)
    path.write_text(json.dumps(value))


def bundles(root):
    """Temporary protocol fixtures only. Never send these as results."""
    cases = {c['id']: c for p in json.loads(batches.MANIFEST.read_text())['pairs'] for c in p['cases']}
    for mode in batches.IDS:
        request = batch(mode)
        tests = request['tests']
        path = root / mode
        write(path / 'manifest.json', dict(protocol=1, mode=mode, batch_id=request['batch_id'], request_commit=COMMIT,
                                          limits_exceeded=False, env_mismatch=[], tests={t['id']: 'ok' for t in tests}))
        write(path / 'env.json', dict(gpus=[dict(name='H800', sm=90)] * 4, driver='test', python='test', cuda='test',
                                     versions=dict(torch='test', triton='3.5.1', triton_dist='git7908e4e',
                                                   nvshmem_library='test', nvshmem_bindings='test')))
        (path / 'DONE').touch()
        for test in tests:
            case = test['id']
            output = cases[case]['outputs'][0]
            name = output['name'] + '.tensor'
            dtype, shape = output['dtype'], output['shape']
            tensor = tensorfile.Tensor(dtype, shape, bytes(tensorfile.width(dtype) * tensorfile.count(shape)))
            directory = path / case
            hashes = {s['name']: dict(expected_sha256=s['sha256'], sha256=s['sha256'], match=True) for s in test['inputs']}
            meta = dict(status='ok', repeats=test['repeats'], inputs=hashes)
            if mode == 'agree':
                meta['outputs'] = {s + '/' + name: write(directory / s / name, tensor) for s in judge.SIDES}
                write(root / 'refs' / case / name, tensor)
            elif mode == 'timing':
                meta.update(timing.metadata(test), active=None)
                for side, t in zip(judge.SIDES, (2.0, 1.0)):
                    meta['timing'][side].update(warmup_wall_times_s=[t] * 10, wall_times_s=[t] * 51, median_s=t)
            else:
                outputs = {}
                for rank in range(test['ranks']):
                    prefix = f'rank{rank}'
                    write(root / 'refs' / case / prefix / name, tensor)
                    for side in judge.SIDES:
                        key = prefix + '/' + side
                        outputs[key] = write(directory / 'out' / key / (tensor.sha256() + '.tensor'), tensor)
                record = dict(status='ok', exit_code=0, rank_status=['ok'] * test['ranks'], outputs=outputs)
                meta.update(ranks=test['ranks'], launcher=test['launcher'], runs=[record] * test['repeats'],
                            distinct={k: {v: test['repeats']} for k, v in outputs.items()})
            edges = {f'{i}->{j}' for i in range(4) for j in range(4) if i != j}
            transport = None
            if mode == 'dist':
                count = test['ranks']
                rank = dict(names=['P2P'], bitmap=1, reach=[[1]] * count)
                transport = [[rank] * count] * test['repeats']
            meta['platform'] = dict(devices=list(range(4)), nvlink=dict.fromkeys(edges, 0),
                                    cudaDevP2PAttrNativeAtomicSupported=dict.fromkeys(edges, False),
                                    nvshmem_transport=transport)
            write(directory / 'meta.json', meta)


class Judge(unittest.TestCase):
    def test_platform_required_before_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundles(root)
            for mode in batches.IDS:
                request = batch(mode)
                path = root / mode
                judge.load_bundle(path, request, COMMIT)
                record = path / request['tests'][0]['id'] / 'meta.json'
                meta = json.loads(record.read_text())
                del meta['platform']
                write(record, meta)
                with self.assertRaisesRegex(ValueError, 'invalid platform record'):
                    judge.load_bundle(path, request, COMMIT)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundles(root)
            args = ['--request-commit', COMMIT]
            for mode in batches.IDS:
                args.extend(['--' + mode, str(root / mode)])
            refs = ['--references', str(root / 'refs')]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(judge.main([]), 0)
                self.assertEqual(out.getvalue().count('waiting for hardware'), 3)
                self.assertNotIn('| agree |', out.getvalue())
                self.assertIn('| Case | Request ID |', out.getvalue())
                self.assertIn('| V3.1/normal | `v3-agree-001`, `v3-timing-001` |', out.getvalue())
                self.assertIn('| V3.1/rows129 | `v3-agree-001` |', out.getvalue())
                self.assertIn('| V3.8/boundary | `v3-dist-001` |', out.getvalue())
                rows = {line.split('|')[1].strip(): line for line in out.getvalue().splitlines()
                        if line.startswith('| V3.')}
                self.assertEqual(len(rows), 9)
                for key, row in rows.items():
                    expected = 'not timed (protocol v1, #1640)'
                    if key.startswith('V3.1/'):
                        expected = 'not run' if key == 'V3.1/normal' else '—'
                    self.assertTrue(row.endswith(f'| {expected} | {expected} |'), row)
                self.assertEqual(judge.main(args + refs), 0)
                self.assertEqual(out.getvalue().count('| agree |'), 9)
                self.assertIn('2×', out.getvalue())
            # Request rendering and input hashing were exercised by both CLI calls.
            with patch.object(batches, 'check'):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(judge.main(args[:6]), 0)
                self.assertIn('pair match only', out.getvalue())
                self.assertIn('withheld', out.getvalue())
                self.assertNotIn('2×', out.getvalue())
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    judge.main(args + ['--request-commit', 'f' * 40])
                self.assertEqual(error.exception.code, 2)
                meta_path = root / 'timing/V3.1/normal/meta.json'
                original = json.loads(meta_path.read_text())
                damaged = json.loads(meta_path.read_text())
                damaged['timing']['original']['wall_times_s'].pop()
                write(meta_path, damaged)
                with self.assertRaisesRegex(ValueError, 'invalid wall_times_s'):
                    judge.build({'timing': root / 'timing'}, request_commit=COMMIT)
                write(meta_path, original)
                target = root / 'agree/V3.1/normal'
                meta = json.loads((target / 'meta.json').read_text())
                port = 'candidate/yReg.tensor'
                value = tensorfile.read(target / port)
                bad = tensorfile.Tensor(value.dtype, value.shape, b'\x00\x00\x80\x3f' + value.data[4:])
                meta['outputs'][port] = write(target / port, bad)
                write(target / 'meta.json', meta)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(judge.main(args[:6] + refs), 1)
                self.assertIn('finding', out.getvalue())
                self.assertIn('withheld', out.getvalue())
                meta['outputs'][port] = None
                write(target / 'meta.json', meta)
                with self.assertRaisesRegex(ValueError, 'invalid candidate hash'):
                    judge.build({'agree': root / 'agree'}, request_commit=COMMIT)
                meta['inputs']['xReg']['sha256'] = 'b' * 64
                write(target / 'meta.json', meta)
                with self.assertRaisesRegex(ValueError, 'input hashes'):
                    judge.build({'agree': root / 'agree'}, request_commit=COMMIT)

    def test_identical_sentinel_only_outputs_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundles(root)
            test = batch('agree')['tests'][0]
            spec = test['outputs'][0]
            target = root / 'agree' / test['id']
            meta = json.loads((target / 'meta.json').read_text())
            empty = tensorfile.filled(spec['dtype'], spec['shape'], spec['sentinel'])
            for file in meta['outputs']:
                meta['outputs'][file] = write(target / file, empty)
            write(target / 'meta.json', meta)
            table, passed = judge.build({'agree': root / 'agree'}, request_commit=COMMIT)
            self.assertFalse(passed)
            self.assertIn('finding — footprint (repeat 0 original)', table)

    def test_distinct_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundles(root)
            key = 'V3.8/special'
            test = next(t for t in batch('dist')['tests'] if t['id'] == key)
            target = root / 'dist' / key
            meta = json.loads((target / 'meta.json').read_text())
            name = 'rank3/candidate'
            digest = meta['runs'][-1]['outputs'][name]
            meta['distinct'][name][digest] -= 1
            # Exhaust the iterator so the summary is checked after all repeats.
            with self.assertRaisesRegex(ValueError, 'dist hash counts differ'):
                list(judge.pairs(target, test, meta))

    def test_last_rank_last_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundles(root)
            key = 'V3.8/special'
            test = next(t for t in batch('dist')['tests'] if t['id'] == key)
            case = json.loads(batches.MANIFEST.read_text())['pairs'][2]['cases'][-1]
            target = root / 'dist' / key
            meta = json.loads((target / 'meta.json').read_text())
            name = 'rank3/candidate'
            digest = meta['runs'][-1]['outputs'][name]
            path = target / 'out' / name
            value = tensorfile.read(path / (digest + '.tensor'))
            bad = tensorfile.Tensor(value.dtype, value.shape, value.data[:-2] + b'\x80\x3f')
            meta['runs'][-1]['outputs'][name] = write(path / (bad.sha256() + '.tensor'), bad)
            meta['distinct'][name] = {digest: 4, bad.sha256(): 1}
            result = judge.judge(root / 'dist', test, meta, case, None)
            self.assertIn('flaky, tile replication (repeat 4 rank 3 candidate)', result)
            meta['runs'].pop()
            with self.assertRaisesRegex(ValueError, 'incomplete dist launch'):
                judge.judge(root / 'dist', test, meta, case, None)


if __name__ == '__main__':
    unittest.main()
