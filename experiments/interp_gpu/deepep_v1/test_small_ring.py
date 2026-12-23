"""CPU reference bundle for the small-ring dispatch/combine experiment."""
from dataclasses import dataclass
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dispatch_variant
import harness
import judge
import judge_variant
sys.path.insert(0, str(judge.ROOT))
from experiments.interp_gpu.smoke.platform_fixture import add_platform
from gpurun import run
from interp import gen_inputs


def dispatch_queue(selected, capacity):
    """DD 320–415 and 451–511. A sender reserves 24 slots; a receiver drains its observed tail."""
    tail = head = position = 0
    positive = None
    slots = []
    while position < len(selected) or head < tail:
        threshold = tail + 24 - capacity
        if position < len(selected) and threshold > 0 and positive is None:
            positive = threshold
        if position < len(selected) and head >= threshold:
            before = tail
            while position < len(selected) and tail - before < 24:
                slots.append(tail if selected[position] else -1)
                tail += selected[position]
                position += 1
        elif head < tail:
            head = tail
        else:
            raise ValueError(f'dispatch stalled at head={head}, tail={tail}, wait={threshold}')
    return slots, positive


def combine_queues(selections, capacity, send):
    """Run one receiver rank's reverse queues, 23 reduction warps and the publishing warp to a fixpoint."""
    tokens = len(selections[0])
    expected, counts, dispatch_waits = [], [], []
    for selected in selections:
        slots, wait = dispatch_queue(selected, capacity)
        counts.append(sum(selected))
        dispatch_waits.append(wait)
        # DC 47–68 encodes missing rows using the next selected slot, including a terminal sentinel.
        following = 2**25
        for token in reversed(range(tokens)):
            if slots[token] < 0:
                slots[token] = -following - 1
            else:
                following = slots[token]
        expected.append(slots)

    ranks = len(selections)
    head = [0] * ranks
    tail = [0] * ranks
    waits = [None] * ranks
    next_token = list(range(23))  # Warp IDs 1..23 take token (warp_id - 1), stride 23.
    warp_heads = [[0] * ranks for _ in next_token]
    while True:
        progress = False
        for peer in range(ranks):
            if tail[peer] < counts[peer]:
                chunk = min(send, counts[peer] - tail[peer])
                threshold = tail[peer] + chunk - capacity
                if threshold > 0 and waits[peer] is None:
                    waits[peer] = threshold
                if head[peer] >= threshold:
                    tail[peer] += chunk  # DC 172–224 publishes a complete send round.
                    progress = True
        for warp, token in enumerate(next_token):
            if token >= tokens:
                continue
            slots = [queue[token] for queue in expected]
            if all(slot < available for slot, available in zip(slots, tail)):
                warp_heads[warp] = [slot + 1 if slot >= 0 else -slot - 1 for slot in slots]
                next_token[warp] += 23  # DC 276–346: a warp retires after its last token.
                progress = True
        active = [warp_heads[w] for w, token in enumerate(next_token) if token < tokens]
        if not active and tail == counts:
            return dispatch_waits, waits
        if active:
            for peer in range(ranks):
                released = min(warp[peer] for warp in active)  # DC 257–265 excludes retired warps.
                if released > head[peer]:
                    head[peer] = released
                    progress = True
        if not progress:
            raise ValueError(f'combine stalled: tail={tail}, head={head}')


def cpu_reference(rank, ranks, inputs, outputs, launch, variant=judge_variant.NAME):
    x, idx, weights = (judge.nested(inputs[name]) for name in ('x', 'topk_idx', 'topk_weights'))
    ring = launch['ring']
    assert ring['num_sms'] == 2  # Each source's entire input belongs to channel 0.
    local = launch['num_experts'] // ranks
    selections = [[any(e >= 0 and e // local == dest for e in row) for row in idx[rank]] for dest in range(ranks)]
    dispatch, combine = combine_queues(selections, ring['recv_tokens'], ring['combine_send_tokens'])
    for dest in range(ranks):
        print('cpu-head-wait', rank, dest, sum(selections[dest]), dispatch[dest], combine[dest], flush=True)
    values = judge.expected(x, idx, weights, launch['num_experts'], launch['scale'])[rank]
    for name, blank in list(outputs.items()):
        outputs[name] = judge.fill(blank, values[name])
    # This is a CPU fixture for the judge. GPU ranks emit these fields from live objects.
    pins = json.loads((HERE / 'source-sha256.json').read_text())
    print(dispatch_variant.SOURCE_RECORD + json.dumps({'rank': rank, 'files': {**pins['original'], **pins[variant]}}))
    print(f'deepep-ring rank={rank} channels=1 dispatch=24/24 combine=8/24')


def cpu_reference_cta(rank, ranks, inputs, outputs, launch):
    """The same fixture recording the dispatch-release plus combine-cta sources of batch -004."""
    cpu_reference(rank, ranks, inputs, outputs, launch, variant=judge_variant.COMBINED)


class SmallRing(unittest.TestCase):
    def test_public_cli_rejects_empty_or_missing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'DONE').touch()
            # Invoke the actual script with a temporary batch table. The public CLI otherwise
            # accepts only the three committed batch names, all of which have at least one test.
            (root / judge_variant.NAME).mkdir()
            for tests in ([], None):
                batch = {'batch_id': judge_variant.NAME}
                if tests is not None:
                    batch['tests'] = tests
                (root / judge_variant.NAME / 'batch.json').write_text(json.dumps(batch))
                (root / 'manifest.json').write_text(json.dumps({'batch_id': judge_variant.NAME, 'tests': {}}))
                code = ('import pathlib,runpy,sys;sys.path.insert(0,sys.argv.pop(1));import judge;'
                        'judge.BATCHES=pathlib.Path(sys.argv[1]);runpy.run_path(str(pathlib.Path(judge.__file__)'
                        '.with_name("judge_variant.py")), run_name="__main__")')
                result = subprocess.run([sys.executable, '-B', '-c', code, str(HERE), tmp], text=True,
                                        capture_output=True)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn('no test results', result.stderr)

    def test_public_cli_rejects_missing_manifest_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle / 'DONE').touch()
            for fields, message in (({}, 'Missing result data'), ({'tests': {}}, 'missing test results')):
                (bundle / 'manifest.json').write_text(json.dumps({'batch_id': judge_variant.NAME, **fields}))
                proc = subprocess.run([sys.executable, '-B', str(HERE / 'judge_variant.py'), tmp],
                                      text=True, capture_output=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(message, proc.stderr)

    def test_recorded_input_judgment_prints_the_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'DONE').touch()
            batch = run.load_batch(judge.BATCHES / judge_variant.NAME)
            (root / 'manifest.json').write_text(json.dumps({'batch_id': batch['batch_id'],
                'tests': {test['id']: 'timeout' for test in batch['tests']}}))
            for test in batch['tests']:
                folder = root / test['id']
                folder.mkdir(parents=True)
                (folder / 'meta.json').write_text(json.dumps({'status': 'timeout'}))
            add_platform(root, batch['tests'])
            cli = subprocess.run([sys.executable, '-B', str(HERE / 'judge_variant.py'), tmp], text=True, capture_output=True)
            self.assertEqual(cli.returncode, 1)
            self.assertIn(judge_variant.RECORDED_LIMIT, cli.stdout)
            self.assertIn(judge_variant.RECORDED_LIMIT, (HERE / 'DispatchVariant.md').read_text())

    def test_config_reaches_the_buffer_and_both_kernels(self):
        @dataclass
        class Config:
            num_sms: int
            num_max_nvl_chunked_send_tokens: int
            num_max_nvl_chunked_recv_tokens: int

        module = mock.Mock()
        module.Config.get_dispatch_config.return_value = Config(20, 24, 256)
        module.Config.get_combine_config.return_value = Config(20, 10, 256)
        group, ctor = mock.Mock(), mock.Mock()
        group.size.return_value, group.rank.return_value = 2, 1
        ctor.side_effect = lambda *args, **cfg: mock.Mock(num_channels=1, **cfg)
        test, = run.load_batch(judge.BATCHES / judge_variant.SMALL_RING)['tests']
        with mock.patch.dict(sys.modules, {'deepep_utils': module}), contextlib.redirect_stdout(io.StringIO()) as log:
            harness.make_buffer(ctor, group, 2, 64, test['launch'])
        ctor.set_num_sms.assert_called_once_with(2)
        ctor.assert_called_once_with(group, 2**30, 2, 8, 64, dispatch_cfg=Config(2, 24, 24), combine_cfg=Config(2, 8, 24))
        self.assertEqual(log.getvalue().strip(), 'deepep-ring rank=1 channels=1 dispatch=24/24 combine=8/24')

    def test_old_combine_round_stalls_on_both_receivers(self):
        test, = run.load_batch(judge.BATCHES / judge_variant.SMALL_RING)['tests']
        spec = next(s for s in test['inputs'] if s['name'] == 'topk_idx')
        rows = judge.nested(gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen']))
        local = test['launch']['num_experts'] // test['ranks']
        stalls = ('tail=[20, 24], head=[3, 3]', 'tail=[20, 20], head=[2, 2]')
        for rank, idx in enumerate(rows):
            masks = [[any(e >= 0 and e // local == dest for e in row) for row in idx] for dest in range(test['ranks'])]
            with self.subTest(rank=rank), self.assertRaises(ValueError) as error:
                combine_queues(masks, capacity=24, send=10)
            self.assertEqual(str(error.exception), 'combine stalled: ' + stalls[rank])

    def test_cpu_bundle_shows_the_positive_waits_and_matches_recorded_tensors(self):
        batch = run.load_batch(judge.BATCHES / judge_variant.SMALL_RING)
        batch['requires'] = {}
        test, = batch['tests']
        self.assertEqual(test['entry'], 'experiments/interp_gpu/deepep_v1/dispatch_variant.py::run')
        test.update(frontend='mock', launcher='mock', entry='test_small_ring.py::cpu_reference')
        with tempfile.TemporaryDirectory() as tmp:
            batch_dir, bundle = Path(tmp) / 'batch', Path(tmp) / 'bundle'
            batch_dir.mkdir()
            (batch_dir / 'batch.json').write_text(json.dumps(batch))
            run.run_batch(batch_dir, bundle, env={'gpus': [], 'versions': {}}, root=HERE)
            add_platform(bundle, run.load_batch(judge.BATCHES / judge_variant.SMALL_RING)['tests'])
            log = bundle / test['id'] / 'stdout.log'
            contents = log.read_text()
            # Original source, dispatch destination, number routed, DD threshold, reverse DC threshold.
            for line in ('0 0 29 24 5', '0 1 24 None None', '1 0 29 24 5', '1 1 28 24 4'):
                self.assertEqual(contents.count('cpu-head-wait ' + line), 2, contents)
            cli = [sys.executable, '-B', str(HERE / 'judge_variant.py'), str(bundle), '--batch', judge_variant.SMALL_RING]
            result = subprocess.run(cli, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertIn('intranode/rank_weighted: equal', result.stdout)
            self.assertNotIn('thresholds are negative', result.stdout)
            log.write_text(contents.replace('channels=1', 'channels=10', 1))
            wrong = subprocess.run(cli, capture_output=True, text=True)
            self.assertNotEqual(wrong.returncode, 0)
            self.assertIn('incorrect executed ring configuration', wrong.stdout)

    def test_cta_batch_is_the_small_ring_with_both_patches(self):
        small = run.load_batch(judge.BATCHES / judge_variant.SMALL_RING)
        cta = run.load_batch(judge.BATCHES / judge_variant.SMALL_RING_CTA)
        self.assertEqual(cta['batch_id'], judge_variant.SMALL_RING_CTA)
        self.assertEqual(cta['tests'][0]['entry'], 'experiments/interp_gpu/deepep_v1/dispatch_variant.py::run_combine')
        for batch in (small, cta):
            del batch['batch_id'], batch['tests'][0]['entry']
        self.assertEqual(small, cta)  # same cases, ring, inputs, outputs, ranks and repeats as -003

    def test_cta_cpu_bundle_judged_equal_and_dispatch_only_sources_rejected(self):
        for entry, accepted in (('cpu_reference_cta', True), ('cpu_reference', False)):
            batch = run.load_batch(judge.BATCHES / judge_variant.SMALL_RING_CTA)
            batch['requires'] = {}
            test, = batch['tests']
            test.update(frontend='mock', launcher='mock', entry=f'test_small_ring.py::{entry}')
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as tmp:
                batch_dir, bundle = Path(tmp) / 'batch', Path(tmp) / 'bundle'
                batch_dir.mkdir()
                (batch_dir / 'batch.json').write_text(json.dumps(batch))
                run.run_batch(batch_dir, bundle, env={'gpus': [], 'versions': {}}, root=HERE)
                add_platform(bundle, run.load_batch(judge.BATCHES / judge_variant.SMALL_RING_CTA)['tests'])
                cli = [sys.executable, '-B', str(HERE / 'judge_variant.py'), str(bundle),
                       '--batch', judge_variant.SMALL_RING_CTA]
                result = subprocess.run(cli, capture_output=True, text=True)
                if accepted:
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                    self.assertIn('intranode/rank_weighted: equal', result.stdout)
                else:  # a run without the combine-cta patch must not count for this batch
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn('materialized files or hashes differ from the pin', result.stdout)
