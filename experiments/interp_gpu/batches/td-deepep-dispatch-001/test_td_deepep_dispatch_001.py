"""CPU-only tests for GPU batch `td-deepep-dispatch-001` (#2597, owner list 79 item 3c)."""
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import dist, run  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402

runner = run.load_entry('runner.py::request', HERE).__globals__
judge_mod = run.load_entry('judge.py::judge', HERE).__globals__
judge_fn, reference_outputs, AFFECTED = judge_mod['judge'], judge_mod['reference_outputs'], judge_mod['AFFECTED']
COMMIT = 'c' * 40


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def _flip(data):
    return bytes([data[0] ^ 1]) + data[1:]


def make_bundle(root, edit=lambda test, rank, name, data: data):
    """A bundle whose every output is the reference, then passed through `edit`."""
    batch = runner['request']()
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=COMMIT, limits_exceeded=[], env_mismatch=[])
    _dump(root / 'env.json', {
        'versions': {'triton_dist': '3.7.1+git7908e4ea', 'torch': '2.8.0+cu126',
                     'nvshmem_library': '3.6.5', 'nvshmem_bindings': '0.3.0'},
        'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
        'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
    })
    for test in batch['tests']:
        tdir = root / test['id']
        ref = reference_outputs(test)
        meta = {'runs': [], 'distinct': {}, 'platform': platform_record(test), 'ranks': 2,
                'launcher': test['launcher'], 'repeats': test['repeats'],
                'inputs': {s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
                           for s in test['inputs']}}
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for _ in range(test['repeats']):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0')
                    for spec in test['outputs']:
                        name = spec['name']
                        tensor = tensorfile.Tensor(spec['dtype'], tuple(spec['shape']), edit(test, r, name, ref[r][name]))
                        key, digest = f'rank{r}/{name}', tensor.sha256()
                        counts = meta['distinct'].setdefault(key, {})
                        counts[digest] = counts.get(digest, 0) + 1
                        for dest in (work / (key + '.tensor'), tdir / 'out' / key / (digest + '.tensor')):
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            tensorfile.write(dest, tensor)
                meta['runs'].append(dist.one_run(test, work, 0))
        meta['status'] = manifest['tests'][test['id']] = 'ok'
        _dump(tdir / 'meta.json', meta)
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


def controls_disagree(test, rank, name, data):
    """What a correct GPU run looks like: each control's first affected output differs on rank 0."""
    control = test['launch']['control']
    return _flip(data) if control and rank == 0 and name == AFFECTED[control][0] else data


def simulate_queues(test, seed):
    """Run the K25 channel queues of one test under a random interleaving, as the kernel steps them.

    Returns per receiver the received `(sender, token)` order and per sender `send_head`.
    Checks that the receiver order and `send_head` follow from the protocol and not only from the
    closed form in `reference_outputs`.
    """
    p, R = test['launch'], test['ranks']
    T, K, E, C, B, S = p['T'], p['K'], p['E'], p['C'], p['buffer'], p['max_send']
    by_name = {s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen']).data for s in test['inputs']}
    flat = list(memoryview(by_name['topk_idx']).cast('q'))
    idx = [[flat[(s * T + t) * K:(s * T + t + 1) * K] for t in range(T)] for s in range(R)]
    in_rank = [judge_mod['layout'](idx[s], E, R)[2] for s in range(R)]
    ranges = judge_mod['channel_ranges'](T, C)
    rng = random.Random(seed)
    head, tail, slots = {}, {}, {}
    send_head = [[[None] * R for _ in range(T)] for _ in range(R)]
    received = {(r, c, s): [] for r in range(R) for c in range(C) for s in range(R)}
    agents = []
    for s in range(R):
        for d in range(R):
            for c in range(C):
                q = (d, c, s)
                head[q] = tail[q] = 0

                def sender(s=s, d=d, c=c, q=q):
                    t, end = ranges[c]
                    cached = 0
                    while t < end:
                        while head[q] < S + cached - B:
                            yield
                        chunk = 0
                        while chunk < S and t < end:
                            send_head[s][t][d] = cached if in_rank[s][t][d] else -1
                            if in_rank[s][t][d]:
                                assert (q, cached % B) not in slots, 'overwrote an unread slot'
                                slots[q, cached % B] = t
                                cached += 1
                                chunk += 1
                            t += 1
                            yield
                        tail[q] = cached
                        yield

                def receiver(d=d, c=c, s=s, q=q):
                    todo = sum(in_rank[s][t][d] for t in range(*ranges[c]))
                    h = 0
                    while todo:
                        while tail[q] == h:
                            yield
                        received[q].append(slots.pop((q, h % B)))
                        h += 1
                        todo -= 1
                        head[q] = h
                        yield

                agents += [sender(), receiver()]
    while agents:
        agent = rng.choice(agents)
        try:
            next(agent)
        except StopIteration:
            agents.remove(agent)
    order = {r: [(s, t) for s in range(R) for c in range(C) for t in received[r, c, s]] for r in range(R)}
    return order, send_head


class BatchTests(unittest.TestCase):
    def test_batch_json_matches_runner(self):
        self.assertEqual(runner['main'](['--check']), 0)
        ids = [t['id'] for t in run.load_batch(HERE)['tests']]
        self.assertEqual(ids, ['dispatch/ragged', 'dispatch/wide', 'dispatch/sparse', 'control/layout_clamp',
                               'control/zero_expert_counts', 'control/zero_x', 'control/skip_cached_notify'])
        self.assertEqual(set(AFFECTED), {c for c in runner['CONTROLS'] if c})

    def test_rejects_tampered_source(self):
        with patch.dict(runner['SOURCES'], {'dispatch.py': '0' * 64}):
            with self.assertRaisesRegex(ValueError, 'dispatch.py SHA-256 mismatch'):
                runner['verify_sources']()

    def test_rejects_tampered_installed_triton_dist_utils(self):
        test = runner['request']()['tests'][0]

        class Shape:
            def __init__(self, shape):
                self.shape = shape
        outputs = {o['name']: Shape(o['shape']) for o in test['outputs']}
        inputs = dict.fromkeys(('topk_idx', 'x', 'topk_weights', 'x_round2'))
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / 'utils.py'
            fake.write_bytes(b'# tampered utils\n')
            utils = types.ModuleType('triton_dist.utils')
            utils.__file__ = str(fake)
            with patch.dict(sys.modules, {'torch': types.ModuleType('torch'), 'triton_dist.utils': utils}):
                with self.assertRaisesRegex(ValueError, 'differs from Triton-distributed'):
                    runner['run'](0, 2, inputs, outputs, test['launch'])

    def test_validate_rejects_wrong_world_and_shapes(self):
        test = runner['request']()['tests'][0]

        class Shape:
            def __init__(self, shape):
                self.shape = shape
        outputs = {o['name']: Shape(o['shape']) for o in test['outputs']}
        inputs = dict.fromkeys(('topk_idx', 'x', 'topk_weights', 'x_round2'))
        runner['_validate'](0, 2, inputs, outputs, test['launch'])
        with self.assertRaisesRegex(ValueError, 'needs 2 ranks'):
            runner['_validate'](0, 4, inputs, outputs, test['launch'])
        outputs['recv_x'] = Shape([1, 1])
        with self.assertRaisesRegex(ValueError, 'output names or shapes'):
            runner['_validate'](0, 2, inputs, outputs, test['launch'])

    def test_controls_change_their_kernel_input(self):
        # Each control must be able to disagree on its first affected output for these inputs.
        for test in runner['request']()['tests']:
            p, R = test['launch'], test['ranks']
            by_name = {s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen']).data for s in test['inputs']}
            flat = list(memoryview(by_name['topk_idx']).cast('q'))
            with self.subTest(test=test['id']):
                self.assertIn(-1, flat)                       # layout_clamp changes the layout
                self.assertTrue(any(by_name['x']))            # zero_x changes recv_x
                lay = [judge_mod['layout']([flat[(s * p['T'] + t) * p['K']:(s * p['T'] + t + 1) * p['K']]
                                            for t in range(p['T'])], p['E'], R) for s in range(R)]
                self.assertTrue(all(any(l[1]) for l in lay))  # zero_expert_counts changes notify
                self.assertTrue(all(sum(l[0]) for l in lay))  # cells after dispatch are not all zero


class ReferenceTests(unittest.TestCase):
    def test_layout_and_ranges_by_hand(self):
        per_rank, per_expert, in_rank = judge_mod['layout']([[0, 3], [-1, 1], [2, 2], [-1, -1]], 4, 2)
        self.assertEqual(per_expert, [1, 1, 2, 1])
        self.assertEqual(in_rank, [[True, True], [True, False], [False, True], [False, False]])
        self.assertEqual(per_rank, [2, 2])
        self.assertEqual(judge_mod['channel_ranges'](5, 4), [(0, 2), (2, 4), (4, 5), (5, 5)])

    def hand_case(self):
        """Two ranks, T = 2, K = 2, E = 4 (two local experts per rank), C = 1, align = 4, H = 1."""
        idx = [0, 2, 1, -1, 3, 2, -1, -1]  # rank 0: t0 [0, 2], t1 [1, -1]; rank 1: t0 [3, 2], t1 [-1, -1]
        w = [0.5, 0.25, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
        data = {'topk_idx': struct.pack('<8q', *idx), 'topk_weights': struct.pack('<8f', *w),
                'x': bytes(range(1, 9)), 'x_round2': bytes(range(11, 19))}
        test = {'launch': dict(T=2, H=1, K=2, E=4, C=1, align=4), 'ranks': 2,
                'inputs': [{'name': n, 'dtype': 'hand', 'shape': [], 'gen': {'hand': n}} for n in data]}
        stub = types.SimpleNamespace(generate=lambda dtype, shape, gen: types.SimpleNamespace(data=data[gen['hand']]))
        with patch.dict(judge_mod, gen_inputs=stub):
            return reference_outputs(test), w

    def test_notify_counts_are_aligned_by_hand(self):
        ref, _ = self.hand_case()
        # [received, aligned local expert counts, rank_prefix_matrix, channel_prefix_matrix]
        self.assertEqual(list(memoryview(ref[0]['notify']).cast('i')), [2, 4, 4, 2, 1, 2, 2, 2, 1])
        self.assertEqual(list(memoryview(ref[1]['notify']).cast('i')), [2, 4, 4, 2, 1, 2, 2, 0, 1])

    def test_recv_topk_uses_the_local_expert_window_by_hand(self):
        ref, w = self.hand_case()
        # Rank 0 owns experts 0 and 1, so expert 2 (just past its window) becomes -1 with weight 0.
        self.assertEqual(list(struct.unpack('<8q', ref[0]['recv_topk_idx'])), [0, -1, 1, -1, -1, -1, -1, -1])
        self.assertEqual(list(struct.unpack('<8f', ref[0]['recv_topk_weights'])), [w[0], 0, w[2], 0, 0, 0, 0, 0])
        self.assertEqual(list(struct.unpack('<8q', ref[1]['recv_topk_idx'])), [-1, 0, 1, 0, -1, -1, -1, -1])
        self.assertEqual(list(struct.unpack('<8f', ref[1]['recv_topk_weights'])), [0, w[1], w[4], w[5], 0, 0, 0, 0])

    def test_reference_matches_protocol_simulation(self):
        for test in runner['request']()['tests'][:3]:
            p, R, M = test['launch'], test['ranks'], test['ranks'] * test['launch']['T']
            ref = reference_outputs(test)
            for seed in range(3):
                order, send_head = simulate_queues(test, seed)
                for r in range(R):
                    with self.subTest(test=test['id'], seed=seed, rank=r):
                        meta = list(memoryview(ref[r]['dispatch_meta']).cast('i'))
                        src = [t for _, t in order[r]]
                        self.assertEqual(meta[:M], src + [-1] * (M - len(src)))
                        self.assertEqual(meta[M + R * p['C']:], [v for row in send_head[r] for v in row])

    def test_reference_rows_follow_rank_prefix(self):
        test = runner['request']()['tests'][0]
        ref = reference_outputs(test)
        T, H, R, C = test['launch']['T'], test['launch']['H'], 2, test['launch']['C']
        x = {s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen']).data for s in test['inputs']}['x']
        for r in range(R):
            notify = list(memoryview(ref[r]['notify']).cast('i'))
            n_recv, prefix = notify[0], notify[1 + 4:1 + 4 + R * R]
            first_from_1 = prefix[0 * R + r]  # rank_prefix_matrix[0, r]
            meta = list(memoryview(ref[r]['dispatch_meta']).cast('i'))
            self.assertEqual(sum(1 for v in meta[:R * T] if v >= 0), n_recv)
            if first_from_1 < n_recv:
                t = meta[first_from_1]
                self.assertEqual(ref[r]['recv_x'][first_from_1 * H * 2:(first_from_1 + 1) * H * 2],
                                 x[(1 * T + t) * H * 2:(1 * T + t + 1) * H * 2])


class JudgeTests(unittest.TestCase):
    def judge_with(self, edit):
        with tempfile.TemporaryDirectory() as tmp:
            make_bundle(Path(tmp), edit)
            return judge_fn(tmp, COMMIT)

    def test_expected_results_pass(self):
        report = self.judge_with(controls_disagree)
        self.assertEqual(report['overall'], 'pass', report)
        self.assertEqual({r['classification'] for r in report['tests'].values()}, {'pass', 'expected_fail_observed'})

    def test_positive_branch_fails_on_any_output_mismatch(self):
        # Fails if the judge's positive branch passes regardless of the outputs (#2822 review).
        names = [o['name'] for o in runner['request']()['tests'][0]['outputs']]
        for name in names:
            with self.subTest(output=name):
                def edit(test, rank, out, data, name=name):
                    data = controls_disagree(test, rank, out, data)
                    return _flip(data) if test['id'] == 'dispatch/wide' and rank == 1 and out == name else data
                report = self.judge_with(edit)
                self.assertEqual(report['overall'], 'fail')
                self.assertEqual(report['tests']['dispatch/wide']['classification'], 'value_mismatch')
                self.assertTrue(report['tests']['dispatch/ragged']['overall_ok'])

    def test_control_that_agrees_fails(self):
        report = self.judge_with(lambda test, rank, name, data: data)
        self.assertEqual(report['overall'], 'fail')
        for test_id, row in report['tests'].items():
            self.assertEqual(row['overall_ok'], test_id.startswith('dispatch/'), test_id)

    def test_control_with_unaffected_disagreement_fails(self):
        def edit(test, rank, name, data):
            data = controls_disagree(test, rank, name, data)
            return _flip(data) if test['id'] == 'control/zero_x' and name == 'layout' else data
        report = self.judge_with(edit)
        self.assertEqual(report['tests']['control/zero_x']['unexpected_disagreements'], ['layout'])
        self.assertEqual(report['overall'], 'fail')


if __name__ == '__main__':
    unittest.main()
