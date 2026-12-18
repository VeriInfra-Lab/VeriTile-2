"""CPU-only client checks of V3.7 and V3.8 protocol 2 (#1640)."""
import contextlib
import io
from itertools import cycle
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from gpurun import dist, platform_facts, run, timing
from test_v3_batches import runtime, tensor
from test_v3_judge import Tile, bindings, bundles, COMMIT, write
import v3_batches as batches
import v3_judge as judge


class DistributedTiming(unittest.TestCase):
    def test_versioned_requests(self):
        plan = json.loads(batches.MANIFEST.read_text())
        old = list(batches.requests(plan))
        for request in old:
            self.assertEqual(run.load_batch(batches.HERE / request['batch_id']), request)
        for _, request in batches.rank_requests(plan):
            batches.check(batches.HERE / request['batch_id'], request)
            test, = request['tests']
            source, = [t for t in old[2]['tests'] if t['id'] == test['id']]
            self.assertEqual(test, dict(source, repeats=1, rank_timing=dict(warmup=10, repeats=51)))
            with tempfile.TemporaryDirectory() as tmp:
                for bad in (dict(request, protocol=1), dict(request, mode='timing'),
                            dict(request, tests=[dict(test, ranks=1)]),
                            dict(request, tests=[dict(test, repeats=51)]),
                            dict(request, tests=[dict(test, rank_timing=dict(warmup=0, repeats=51))])):
                    write(Path(tmp) / 'batch.json', bad)
                    with self.assertRaises(ValueError):
                        run.load_batch(tmp)

    def drive_rank(self, test, rank, work):
        calls = []
        n = test['ranks']
        mods = runtime(calls) if n == 2 else bindings(calls, rank)
        cuda, utils = mods['torch'].cuda, mods['triton_dist.utils']
        cuda.get_device_name.return_value = 'H800'
        if n == 2:
            group = utils.initialize_distributed.return_value
            group.rank.return_value, group.size.return_value = rank, n
            utils.nvshmem_create_tensor.side_effect = tensor
            inputs = [tensor(p['shape'], p['dtype']) for p in test['inputs']]
            inputs[0][rank].element_size.return_value = 2
        else:
            slots = cycle(('gemm', 'buf', 'ready', 'flags'))
            utils.nvshmem_create_tensor.side_effect = lambda shape, dtype: Tile(shape, dtype, (next(slots),))
            inputs = [Tile(tuple(p['shape'])) for p in test['inputs']]
        blank = [tensor(p['shape'], p['dtype']) for p in test['outputs']]
        for t in blank:
            t.clone.return_value = tensor(t.shape, t.dtype)
        events = []
        utils.nvshmem_barrier_all_on_stream.side_effect = lambda _: events.append('barrier')
        cuda.synchronize.side_effect = lambda: events.append('sync')
        ticks = []
        for i in range(-10, 51):
            # The slowest rank changes every iteration. Warm-ups are outliers.
            duration = 900 if i < 0 else (i + 1 if rank == i % n else .5)
            ticks.extend([0, 2 * duration, 0, duration])

        last_call = 0

        def clock():
            nonlocal last_call
            self.assertEqual(events[-1], 'sync')
            if len(ticks) % 2 == 0:
                self.assertEqual(len(calls), last_call)
            else:
                self.assertGreater(len(calls), last_call)
                last_call = len(calls)
            events.append('clock')
            return ticks.pop(0)

        env = dict(RANK=str(rank), WORLD_SIZE=str(n), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(n))
        with patch.dict(os.environ, env), patch.dict(sys.modules, mods), \
                patch.object(run, 'to_torch', side_effect=blank + inputs), \
                patch.object(timing.time, 'perf_counter', side_effect=clock):
            dist.rank_body(work)
        self.assertFalse(ticks)
        for t in blank:
            self.assertEqual(t.clone.return_value.copy_.call_count, 61)
        utils.initialize_distributed.assert_called_once_with()
        utils.finalize_distributed.assert_called_once_with()
        per_side = ['barrier', 'sync', 'clock', 'sync', 'clock', 'barrier']
        self.assertEqual(events, (per_side + (['sync'] if n == 2 else [])) * 122)
        if n == 2:
            self.assertEqual([x[0] for x in calls], ['publish_ready', 'put_segment_signal',
                'await_forward', 'await_forward', 'kernel_consumer_gemm_persistent',
                'publish_ready', 'put_segment_signal', 'kernel_consumer_gemm_persistent'] * 61)
        else:
            self.assertEqual(utils.nvshmem_free_tensor_sync.call_count, 4 * 122)
            self.assertEqual(sum(x[0] == 'kernel_gemm_rs_producer_persistent' for x in calls), 122)
        (work / 'run' / f'rank{rank}.exit').write_text('0')

    def bundle(self, root, opt, request):
        test, = request['tests']
        n = test['ranks']
        source = root / 'dist' / test['id'] / 'meta.json'
        facts = json.loads(source.read_text())['platform']
        transport = facts.pop('nvshmem_transport')[0]
        facts = {k: v[:n] if k == 'devices' else
                 {pair: value for pair, value in v.items() if max(map(int, pair.split('->'))) < n}
                 for k, v in facts.items()}
        machine = json.loads((root / 'dist/env.json').read_text())
        machine['gpus'] = machine['gpus'][:n]
        directory = root / opt
        batch = batches.HERE / request['batch_id']

        def start(command, **kwargs):
            self.assertIn(f'--nproc_per_node={n}', command)
            for rank in range(n):
                self.drive_rank(test, rank, Path(command[-1]))
            proc = MagicMock()
            proc.wait.return_value = 0
            return proc

        with patch.object(run, 'request_commit', return_value=COMMIT), \
                patch.object(dist, 'launch_script', return_value=Path('launch.sh')), \
                patch.object(platform_facts, 'read_transports', return_value=transport), \
                patch.object(platform_facts, '_probe', return_value=facts), \
                patch.object(dist.subprocess, 'Popen', side_effect=start) as launcher:
            self.assertEqual(run.run_batch(batch, directory, env=machine), 0)
        meta = json.loads((directory / test['id'] / 'meta.json').read_text())
        self.assertEqual(meta['status'], 'ok', meta.get('runner_error'))
        launcher.assert_called_once()
        self.assertFalse(list(directory.rglob('*.tensor')))
        self.assertNotIn('median_s', json.dumps(meta))
        self.assertNotIn('ratio', json.dumps(meta))

    def test_runner_and_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundles(root)
            plan = json.loads(batches.MANIFEST.read_text())
            options = dict(batches.rank_requests(plan))
            for opt, request in options.items():
                self.bundle(root, opt, request)
            args = ['--request-commit', COMMIT, '--dist', str(root / 'dist')]
            for opt in options:
                args.extend(['--' + opt, str(root / opt)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(judge.main(args + ['--references', str(root / 'refs')]), 0)
            self.assertEqual(out.getvalue().count('| 52 / 26 | 2× |'), 2)
            self.assertEqual(out.getvalue().count('[26, 78] / [13, 39]'), 2)
            with patch.object(batches, 'check'):
                paths = {k: root / k for k in ('dist', 't07')}
                text, ok = judge.build(paths, request_commit=COMMIT)
                self.assertTrue(ok)
                self.assertIn('52 / 26 | withheld', text)
                self.assertNotIn('×', text)
                text, _ = judge.build({'t07': root / 't07'}, request_commit=COMMIT)
                self.assertIn('withheld | withheld', text)
                record = root / 't07/V3.7/normal/meta.json'
                for change in (lambda m, r: r.pop(), lambda m, r: r[0].update(rank=1),
                               lambda m, r: r[0].update(device_model='other'),
                               lambda m, r: r[0].update(order=['candidate', 'original']),
                               lambda m, r: r[0].update(active=['wall_times_s', 50, 'candidate']),
                               lambda m, r: r[0]['launch'].update(rows=129),
                               lambda m, r: r[1]['timing']['original']['wall_times_s'].pop(),
                               lambda m, r: m['inputs']['A'].update(sha256='0' * 64)):
                    original = record.read_text()
                    meta = json.loads(original)
                    change(meta, meta['runs'][0]['rank_timing'])
                    write(record, meta)
                    with self.assertRaises(ValueError):
                        judge.build(paths, request_commit=COMMIT)
                    record.write_text(original)

    def test_per_bundle_request_commits(self):
        """Agreement and timing bundles pinned at different merged revisions (#1640)."""
        timing_commit = 'b' * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundles(root)
            plan = json.loads(batches.MANIFEST.read_text())
            options = dict(batches.rank_requests(plan))
            for opt, request in options.items():
                self.bundle(root, opt, request)
                manifest_path = root / opt / 'manifest.json'
                manifest = json.loads(manifest_path.read_text())
                manifest['request_commit'] = timing_commit
                write(manifest_path, manifest)

            base_args = ['--dist', str(root / 'dist')]
            for opt in options:
                base_args.extend(['--' + opt, str(root / opt)])

            # A single shared --request-commit rejects mixed pins (exit 2).
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                judge.main(base_args + ['--request-commit', COMMIT])
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn('missing/mismatched --request-commit', err.getvalue())

            # Explicit per-bundle pins accept both commits and withhold ratio without references.
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = judge.main(base_args + [
                    '--dist-request-commit', COMMIT,
                    '--t07-request-commit', timing_commit,
                    '--t08-request-commit', timing_commit,
                ])
            self.assertEqual(rc, 0)
            text = out.getvalue()
            self.assertEqual(text.count('| 52 / 26 | withheld |'), 2)
            self.assertIn(f'`v3-dist-001` at `{COMMIT}`', text)
            self.assertIn(f'`v3-t07-timing-001` at `{timing_commit}`', text)
            self.assertIn(f'`v3-t08-timing-001` at `{timing_commit}`', text)

            # Default --request-commit plus one per-bundle override works with references.
            out_ref = io.StringIO()
            with contextlib.redirect_stdout(out_ref):
                rc_ref = judge.main(base_args + [
                    '--request-commit', timing_commit,
                    '--dist-request-commit', COMMIT,
                    '--references', str(root / 'refs'),
                ])
            self.assertEqual(rc_ref, 0)
            self.assertEqual(out_ref.getvalue().count('| 52 / 26 | 2× |'), 2)

            # A wrong per-bundle override is still rejected.
            err_bad = io.StringIO()
            with contextlib.redirect_stderr(err_bad), self.assertRaises(SystemExit) as ctx_bad:
                judge.main(base_args + [
                    '--request-commit', timing_commit,
                    '--dist-request-commit', COMMIT,
                    '--t07-request-commit', 'c' * 40,
                ])
            self.assertEqual(ctx_bad.exception.code, 2)
