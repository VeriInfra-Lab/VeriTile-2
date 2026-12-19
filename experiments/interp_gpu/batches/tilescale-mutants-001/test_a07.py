"""Exercise A07 request loading, rank launch and judging without CUDA or TileScale."""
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
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

request = run.load_entry('harness.py::request', HERE)
judge = run.load_entry('judge.py::judge', HERE)
COMMIT = 'a' * 40


def dump(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))


def fixture(root, stale='remove-wait', reject='noncoherent-load', limits_exceeded=None):
    # Use the real rank-exit decoder and native tensor framing, with synthetic words.
    batch = request()
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    if limits_exceeded is None:
        limits_exceeded = []
    manifest.update(tests={}, request_commit=COMMIT, limits_exceeded=limits_exceeded, env_mismatch=[])
    dump(root / 'env.json', dict(versions=dict(tilelang='git71e7145', torch='test'),
                                 driver='test', cuda='test', python='test', os='test', kernel='test',
                                 gpus=[dict(sm=90)] * 2))
    for t in batch['tests']:
        op = t['id']
        folder = root / op
        meta = dict(runs=[], distinct={}, platform=platform_record(t), inputs={}, ranks=2,
                    launcher=t['launcher'], repeats=t['repeats'])
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for i in range(t['repeats']):
                for rank in range(2):
                    failed = op == reject and rank == 1
                    (work / f'rank{rank}.exit').write_text(str(run.COMPILE_ERROR_EXIT if failed else 0))
                    if op == reject:
                        continue
                    value = 0 if op == stale and i == 1 else 42
                    values = (42, 1, value) if rank else (0, 0, -1)
                    tensor = tensorfile.Tensor('int32', (3,), struct.pack('<iii', *values))
                    key = f'rank{rank}/words'
                    digest = tensor.sha256()
                    counts = meta['distinct'].setdefault(key, {})
                    counts[digest] = counts.get(digest, 0) + 1
                    for path in (work / (key + '.tensor'), folder / 'out' / key / (digest + '.tensor')):
                        path.parent.mkdir(parents=True, exist_ok=True)
                        tensorfile.write(path, tensor)
                record = dist.one_run(t, work, int(op == reject))
                meta['runs'].append(record)
                if record['status'] != 'ok':
                    break
        meta['status'] = manifest['tests'][op] = record['status']
        dump(folder / 'meta.json', meta)
    dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


class A07(unittest.TestCase):
    def test_request(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, request())
        specs = batch['tests']
        self.assertEqual(len({t['launch']['sha256'] for t in specs}), 4)
        test = specs[0]
        entry = run.load_entry(test['entry'], ROOT)
        with self.assertRaisesRegex(ValueError, 'source or TileScale'):
            entry(0, 2, {}, {}, dict(test['launch'], sha256='0' * 64))
        cmd = dist.LAUNCHERS[test['launcher']](test, Path('work'))
        self.assertEqual(Path(cmd[1]), HERE / 'launcher.py')
        main = run.load_entry('launcher.py::main', HERE)
        with patch.dict(os.environ, TILELANG_USE_NVSHMEM='1'), patch('os.execv') as launch:
            main(cmd[-1])
            self.assertEqual(os.environ['TILELANG_USE_DISTRIBUTED'], '1')
            self.assertNotIn('TILELANG_USE_NVSHMEM', os.environ)
            self.assertIn('--nproc-per-node=2', launch.call_args.args[1])
            self.assertEqual(launch.call_args.args[1][-3:], ['gpurun', '_rank', 'work'])
        for filename in ('harness.py', 'launcher.py', 'modules.json'):
            with patch.dict(test['launch']['host'], {filename: '0' * 64}):
                with self.assertRaisesRegex(ValueError, 'host files'):
                    dist.LAUNCHERS[test['launcher']](test, Path('work'))
        test['ranks'] = 1
        with self.assertRaisesRegex(ValueError, 'A07 needs'):
            dist.check_request(batch)

    def test_host(self):
        from unittest.mock import MagicMock

        test = request()['tests'][0]
        entry = run.load_entry(test['entry'], ROOT)
        torch, dist_api, tilelang, host = (MagicMock() for _ in range(4))
        torch.distributed = dist_api
        host.init_dist.return_value = (1, 2, 'local')
        words = MagicMock()
        data, tail, out = MagicMock(), MagicMock(), MagicMock()
        tilelang.tensor.side_effect = [data, tail]
        torch.full.return_value = out
        kernel = MagicMock()
        with patch.dict(sys.modules, {'torch': torch, 'torch.distributed': dist_api}), \
                patch.dict(entry.__globals__, runtime=lambda: (tilelang, host), build=lambda *args: kernel):
            entry(1, 2, {}, {'words': words}, test['launch'])
        alloc = tilelang.get_allocator.return_value
        self.assertEqual(tilelang.tensor.call_count, 2)
        for call in tilelang.tensor.call_args_list:
            self.assertEqual(call.kwargs['allocator'], alloc)
        kernel.initialize.assert_called_once_with(allocator=alloc)
        kernel.assert_called_once_with(data.zero_.return_value, tail.zero_.return_value, out)
        torch.cat.assert_called_once_with((data.zero_.return_value, tail.zero_.return_value, out))
        words.copy_.assert_called_once_with(torch.cat.return_value)
        self.assertEqual(dist_api.barrier.call_count, 3)
        alloc.close.assert_called_once()
        dist_api.destroy_process_group.assert_called_once()

    def test_compile_stage(self):
        build = run.load_entry('harness.py::build', HERE)
        source = b'def queue_tail_release_acquire(): return 1'
        def fail(*args, **kwargs):
            raise ValueError('synthetic frontend rejection')
        with self.assertRaises(build.__globals__['A07CompileError']):
            build(SimpleNamespace(compile=fail), None, source)

    def test_pins(self):
        verify = run.load_entry('harness.py::verify_pinned_module', HERE)
        pins = json.loads((HERE / 'modules.json').read_text())
        self.assertTrue({'tilelang.distributed.tensor', 'tilelang.distributed.allocator',
                         'tilelang.language.distributed.sync', 'tilelang.language.distributed.comm',
                         'tilelang.distributed.host', 'tilelang.jit'} <= pins.keys())
        for digest in pins.values():
            self.assertRegex(digest, '^[a-f0-9]{64}$')
        module = SimpleNamespace(__file__=__file__)
        verify(module, sha256(Path(__file__).read_bytes()).hexdigest(), 'sample')
        for mod in (module, SimpleNamespace()):
            with self.assertRaises(ValueError):
                verify(mod, '0' * 64, 'sample')

    def test_runtime_inventory(self):
        runtime = run.load_entry('harness.py::runtime', HERE)
        pins = json.loads((HERE / 'modules.json').read_text())
        modules = {name: SimpleNamespace(__name__=name) for name in pins}
        seen = {}

        def verify(module, digest, name):
            self.assertIs(module, modules[name])
            seen[name] = digest

        fake = SimpleNamespace(import_module=modules.__getitem__)
        with patch.dict(runtime.__globals__, importlib=fake, verify_pinned_module=verify):
            self.assertEqual(runtime(), (modules['tilelang'], modules['tilelang.distributed.host']))
            self.assertEqual(seen, pins)
            modules['tilelang.jit'] = modules['tilelang']
            with self.assertRaisesRegex(ValueError, 'inventory'):
                runtime()

    def test_verdicts(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fixture(root)
            cli = [sys.executable, str(HERE / 'judge.py'), work, '--request-commit', COMMIT]
            rows = json.loads(subprocess.check_output(cli, text=True))
            self.assertEqual(rows['remove-wait'], dict(status='numerical_trigger', stale_reads=1, repeats=5))
            self.assertEqual(rows['weaken-release']['status'], 'no_trigger')
            self.assertEqual(rows['noncoherent-load']['status'], 'compile_rejection')
            self.assertEqual(rows['control']['status'], 'no_trigger')
            with self.assertRaises(ValueError):
                judge(root, 'b' * 40)
            p = root / 'noncoherent-load/meta.json'
            record = json.loads(p.read_text())
            record['runs'][0]['rank_status'][1] = 'runtime_error'
            dump(p, record)
            with self.assertRaisesRegex(ValueError, 'compile evidence'):
                judge(root, COMMIT)

    def test_controls(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fixture(root, stale='control')
            rows = judge(root, COMMIT)
            self.assertEqual(rows['control']['status'], 'control_anomaly')
            self.assertEqual(rows['remove-wait']['status'], 'invalid_control')
            p = root / 'control/meta.json'
            meta = json.loads(p.read_text())
            meta['runs'].pop()
            dump(p, meta)
            with self.assertRaises(ValueError):
                judge(root, COMMIT)

    def test_corrupt_result(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fixture(root)
            p = next((root / 'control/out/rank1/words').glob('*.tensor'))
            tensorfile.write(p, tensorfile.Tensor('int32', (3,), struct.pack('<iii', 42, 1, 0)))
            with self.assertRaises(ValueError):
                judge(root, COMMIT)

    def test_limits_exceeded_list_and_bool(self):
        # gpurun/run.py writes limits_exceeded as a list ([] when clean).
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fixture(root, limits_exceeded=[])
            rows = judge(root, COMMIT)
            self.assertEqual(rows['control']['status'], 'no_trigger')
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fixture(root, limits_exceeded=False)
            rows = judge(root, COMMIT)
            self.assertEqual(rows['control']['status'], 'no_trigger')
        for bad in (['max_bytes'], True):
            with tempfile.TemporaryDirectory() as work:
                root = Path(work)
                fixture(root, limits_exceeded=bad)
                with self.assertRaisesRegex(ValueError, 'incomplete or unavailable bundle'):
                    judge(root, COMMIT)
