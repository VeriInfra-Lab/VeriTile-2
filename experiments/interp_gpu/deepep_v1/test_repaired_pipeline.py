"""CPU checks of the repaired-pipeline request `deepep-v1-variant-intranode-005` (K23, K24, K26, K27 and its control)."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dispatch_variant
import judge
import judge_repaired
sys.path.insert(0, str(judge.ROOT))
from experiments.interp_gpu.smoke.platform_fixture import add_platform
from gpurun import run

BATCH = judge.BATCHES / judge_repaired.NAME
SMALL_RING = judge.BATCHES / 'deepep-v1-variant-intranode-003'
PINS = json.loads((HERE / 'source-sha256.json').read_text())


def cpu_fixture(rank, ranks, inputs, outputs, launch, files):
    """What a rank must write: the reference outputs, its source record and, on a small ring, the ring line."""
    x, idx, weights = (judge.nested(inputs[name]) for name in ('x', 'topk_idx', 'topk_weights'))
    values = judge.expected(x, idx, weights, launch['num_experts'], launch['scale'])[rank]
    for name, blank in list(outputs.items()):
        outputs[name] = judge.fill(blank, values[name.removeprefix('cached_')])
    print(dispatch_variant.SOURCE_RECORD + json.dumps({'rank': rank, 'files': files}))
    if 'ring' in launch:
        print(f'deepep-ring rank={rank} channels=1 dispatch=24/24 combine=8/24')


def cpu_repaired(*args):
    cpu_fixture(*args, {**PINS['original'], **judge_repaired.REPAIRED})


def cpu_original(*args):
    cpu_fixture(*args, PINS['original'])


class Manifest(unittest.TestCase):
    def test_cases_are_the_small_ring_case_with_the_cached_step(self):
        batch, small = run.load_batch(BATCH), run.load_batch(SMALL_RING)
        base, = small['tests']
        self.assertEqual({k: v for k, v in batch.items() if k not in ('batch_id', 'tests')},
                         {k: v for k, v in small.items() if k not in ('batch_id', 'tests')})
        self.assertEqual([t['id'] for t in batch['tests']], [
            'repaired/rank_weighted', 'repaired/rank_weighted_ring24',
            'original/rank_weighted', 'original/rank_weighted_ring24'])
        names = [o['name'] for o in base['outputs']]
        for test in batch['tests']:
            with self.subTest(test=test['id']):
                self.assertEqual(test['entry'].split('::')[1], 'run_' + test['id'].split('/')[0])
                self.assertIn(test['entry'], judge_repaired.ENTRIES)
                self.assertEqual(test['inputs'], base['inputs'])
                self.assertEqual([o for o in test['outputs'] if o['name'] != 'cached_recv_x'], base['outputs'])
                cached, = (o for o in test['outputs'] if o['name'] == 'cached_recv_x')
                self.assertEqual({**cached, 'name': 'recv_x'}, base['outputs'][names.index('recv_x')])
                ring = {'ring': base['launch']['ring']} if test['id'].endswith('_ring24') else {}
                self.assertEqual(test['launch'], {'num_experts': 8, 'scale': [1, -0.5], 'cached': True, **ring})
                self.assertEqual((test['ranks'], test['repeats']), (base['ranks'], base['repeats']))


class Materialize(unittest.TestCase):
    def test_four_patches_give_the_pinned_repaired_files(self):
        """Apply the committed patches with the rank's own code to the vendored pinned files."""
        vendored = judge.ROOT / 'bench/tilelang/deepep_v1/intranode'
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp) / 'checkout'
            port = checkout / dispatch_variant.PORT / 'intranode'
            port.mkdir(parents=True)
            for name in ('dispatch.py', 'combine.py'):
                shutil.copy(vendored / name, port / name)
            git = ['git', '-C', str(checkout)]
            subprocess.run(['git', 'init', '-q', str(checkout)], check=True)
            subprocess.run([*git, 'add', '.'], check=True)
            subprocess.run([*git, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                            'commit', '-qm', 'pinned files'], check=True)
            pin = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()

            def hashes(directory):
                return {f'intranode/{name}': hashlib.sha256((directory / 'intranode' / name).read_bytes()).hexdigest()
                        for name in ('combine.py', 'dispatch.py')}

            with mock.patch.object(dispatch_variant, 'PIN', pin):
                src, repaired = dispatch_variant.materialize(checkout, Path(tmp) / 'a', combine=True, notify=True)
                _, cta = dispatch_variant.materialize(checkout, Path(tmp) / 'b', combine=True)
            self.assertEqual(hashes(src), {k: PINS['original'][k] for k in judge_repaired.REPAIRED})
            self.assertEqual(hashes(repaired), judge_repaired.REPAIRED)
            self.assertEqual(hashes(cta), PINS['deepep-v1-variant-intranode-002'])  # the notify patches come last
            text = (repaired / 'intranode/dispatch.py').read_text()
            self.assertEqual(text.count('T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")'), 3)
            text = (repaired / 'intranode/combine.py').read_text()
            self.assertEqual(text.count('T.ld(barrier_signal[tx], barrier_acq, sem="acquire", scope="sys")'), 1)

    def test_control_hashes_the_original_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, repaired = Path(tmp) / 'original', Path(tmp) / 'repaired'
            for folder, text in ((original, b'before\n'), (repaired, b'after\n')):
                folder.mkdir()
                (folder / 'kernel.py').write_bytes(text)
            for entry, selected, text in ((dispatch_variant.run_original, original, b'before\n'),
                                          (dispatch_variant.run_repaired, repaired, b'after\n')):
                with self.subTest(entry=entry.__name__), \
                        mock.patch('gpurun.dist.deepep_port', return_value=Path(tmp) / 'a/b/c'), \
                        mock.patch.object(dispatch_variant, 'materialize', return_value=(original, repaired)) as made, \
                        mock.patch('gpurun.run.load_entry') as load_entry, \
                        contextlib.redirect_stdout(io.StringIO()) as log:
                    entry(0, 2, {}, {}, {})
                load_entry.return_value.assert_called_once_with(selected, 0, 2, {}, {}, {}, verify_origin=True)
                self.assertEqual(made.call_args.kwargs['notify'], entry is dispatch_variant.run_repaired)
                record = json.loads(log.getvalue().split(dispatch_variant.SOURCE_RECORD, 1)[1])
                self.assertEqual(record['files'], {'kernel.py': hashlib.sha256(text).hexdigest()})


class Harness(unittest.TestCase):
    def test_cached_dispatch_runs_with_the_handle_and_feeds_the_combine(self):
        torch, port, utils = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
        group = mock.MagicMock(**{'rank.return_value': 1, 'size.return_value': 2})
        utils.init_dist.return_value = (1, 2, group)
        buffer = port.EPBuffer.return_value
        per_rank, per_expert, in_rank, recv_x, cached_x, src_idx, weights = (mock.MagicMock() for _ in range(7))
        handle = ('rank_prefix', 'channel_prefix', 'recv_channel_prefix', src_idx, in_rank, 'send_head')
        buffer.get_dispatch_layout.return_value = (per_rank, per_expert, in_rank)
        buffer.dispatch.side_effect = [(recv_x, mock.MagicMock(), weights, [], handle), cached_x]
        buffer.combine.return_value = (mock.MagicMock(), mock.MagicMock())
        modules = {'torch': torch, 'buffer': port, 'tilelang': mock.MagicMock(),
                   'tilelang.distributed': mock.MagicMock(), 'tilelang.distributed.utils': utils}
        inputs = {name: mock.MagicMock() for name in ('x', 'topk_idx', 'topk_weights')}
        x = inputs['x'].__getitem__.return_value.clone.return_value
        outputs = mock.MagicMock()
        test = run.load_batch(BATCH)['tests'][0]
        harness = run.load_entry('experiments/interp_gpu/deepep_v1/harness.py::run_port', judge.ROOT)
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, {'RANK': '1', 'WORLD_SIZE': '2'}), \
                mock.patch.object(sys, 'path', list(sys.path)), contextlib.redirect_stdout(io.StringIO()):
            harness(Path('port'), 1, 2, inputs, outputs, test['launch'])
        self.assertEqual(buffer.dispatch.call_args_list[1],
                         mock.call(x, handle, per_rank, in_rank, per_expert, None, None, 1))
        cached_x.__mul__.assert_called_once_with(-0.5)
        recv_x.__mul__.assert_not_called()
        buffer.combine.assert_called_once_with(cached_x.__mul__.return_value, handle, weights)
        kept = [call.args[0] for call in outputs.__getitem__.call_args_list]
        self.assertIn('cached_recv_x', kept)
        self.assertEqual(group.barrier.call_count, 4)


class Judge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.written = Path(temp.name) / 'bundle'
        batch = run.load_batch(BATCH)
        batch['requires'] = {}
        for test in batch['tests']:
            kind = test['id'].split('/')[0]
            test.update(frontend='mock', launcher='mock', entry=f'test_repaired_pipeline.py::cpu_{kind}')
        batch_dir = Path(temp.name) / 'batch'
        batch_dir.mkdir()
        (batch_dir / 'batch.json').write_text(json.dumps(batch))
        with contextlib.redirect_stdout(io.StringIO()):
            run.run_batch(batch_dir, cls.written, env={'gpus': [], 'versions': {}}, root=HERE)
        add_platform(cls.written, run.load_batch(BATCH)['tests'])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.bundle = shutil.copytree(self.written, Path(temp.name) / 'bundle')

    def verdicts(self):
        return {r['test']: (r['verdict'], r['differences']) for r in judge_repaired.judge_repaired(self.bundle)}

    def test_reference_bundle_is_equal_through_the_cli(self):
        cli = subprocess.run([sys.executable, '-B', str(HERE / 'judge_repaired.py'), str(self.bundle)],
                             capture_output=True, text=True)
        self.assertEqual(cli.returncode, 0, cli.stdout + cli.stderr)
        self.assertIn(judge_repaired.LIMIT, cli.stdout)
        self.assertEqual(cli.stdout.count(': equal (GPU status ok)'), 4)

    def test_swapped_sources_are_different(self):
        for test, wrong in (('repaired/rank_weighted', PINS['original']),
                            ('original/rank_weighted_ring24', {**PINS['original'], **judge_repaired.REPAIRED})):
            log = self.bundle / test / 'stdout.log'
            text = log.read_text()
            right = json.dumps({**json.loads(text.split(dispatch_variant.SOURCE_RECORD, 1)[1].splitlines()[0])['files']})
            log.write_text(text.replace(right, json.dumps(wrong)))
        verdicts = self.verdicts()
        self.assertIn('has the original hash', str(verdicts['repaired/rank_weighted'][1]))
        self.assertIn('differ from the pin', str(verdicts['original/rank_weighted_ring24'][1]))
        self.assertEqual(verdicts['repaired/rank_weighted_ring24'][0], 'equal')

    def test_a_wrong_cached_row_is_different(self):
        test = 'repaired/rank_weighted_ring24'
        key = 'rank0/cached_recv_x'
        meta_path = self.bundle / test / 'meta.json'
        meta = json.loads(meta_path.read_text())
        (sha256,) = meta['distinct'][key]
        recv_sha, = meta['distinct']['rank0/recv_x']
        # The not-yet-dispatched sentinel in place of the cached rows: what a run without the cached step leaves.
        sentinel = judge.tensorfile.read(self.bundle / test / 'out' / 'rank0/recv_x' / (recv_sha + '.tensor'))
        blank = judge.tensorfile.filled(sentinel.dtype, sentinel.shape, '0x7fcd')
        judge.tensorfile.write(self.bundle / test / 'out' / key / (blank.sha256() + '.tensor'), blank)
        meta['distinct'][key] = {blank.sha256(): 2}
        meta_path.write_text(json.dumps(meta))
        verdict, differences = self.verdicts()[test]
        self.assertEqual(verdict, 'different')
        self.assertEqual([d['output'] for d in differences], [key])

    def test_small_ring_line_is_required(self):
        log = self.bundle / 'original/rank_weighted_ring24' / 'stdout.log'
        log.write_text(log.read_text().replace('channels=1', 'channels=10', 1))
        self.assertIn('ring configuration', str(self.verdicts()['original/rank_weighted_ring24'][1]))


if __name__ == '__main__':
    unittest.main()
