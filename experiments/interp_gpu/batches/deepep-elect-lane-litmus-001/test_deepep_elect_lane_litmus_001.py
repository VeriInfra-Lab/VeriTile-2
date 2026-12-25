"""CPU self-tests for `deepep-elect-lane-litmus-001` (no GPU, torch or TileScale needed)."""
import ast
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import run  # noqa: E402
from interp import tensorfile  # noqa: E402

harness = run.load_entry('harness.py::request', HERE).__globals__
judge_mod = run.load_entry('judge.py::judge', HERE).__globals__
COMMIT = 'c' * 40


def simulate(launch, lane_of=lambda mask, trial: (mask & -mask).bit_length() - 1):
    """Well-formed outputs: `lane_of(mask, trial)` is the elected lane of each warp."""
    blocks, threads, trials = launch['blocks'], launch['threads'], launch['trials']
    elected, leader = [], []
    for trial in range(trials):
        for block in range(blocks):
            for warp in range(threads // 32):
                if launch['kind'] == 'shuffle_elect':
                    on = judge_mod['participating'](launch['n'], warp)
                    lane = lane_of(0xFFFFFFFF, trial)
                    elected += [int(on and l == lane) for l in range(32)]
                    leader += [-1] * 32
                else:
                    mask = harness['mask_of'](launch['masks'], block, warp)
                    lane = lane_of(mask, trial)
                    for l in range(32):
                        inside = mask >> l & 1
                        elected.append(int(l == lane) if inside else -1)
                        leader.append(lane if inside else -1)
    return elected, leader


def source_for(launch):
    if launch['kind'] == 'shuffle_elect':
        return f"if (tl::tl_shuffle_elect<{launch['n']}>()) {{ elected[0] = 1; }}"
    return harness['ELECT_SYNC_SOURCE']


def write_bundle(folder, statuses=None, mutate=None, lane_of=None):
    statuses = statuses or {}
    batch = harness['request']()
    (folder / 'DONE').write_text('')
    (folder / 'env.json').write_text(json.dumps({'gpus': [{'sm': 90}], 'versions': {'tilelang': 'git9ba8a605'}}))
    manifest = {'batch_id': batch['batch_id'], 'protocol': 1, 'mode': 'compare', 'request_commit': COMMIT,
                'env_mismatch': [], 'limits_exceeded': [], 'tests': {}}
    for test in batch['tests']:
        status = statuses.get(test['id'], 'ok')
        manifest['tests'][test['id']] = status
        test_dir = folder / test['id']
        (test_dir / 'out').mkdir(parents=True)
        meta = {'status': status, 'outputs': {}}
        if status == 'ok':
            launch = test['launch']
            elected, leader = simulate(launch, *([lane_of] if lane_of else []))
            if mutate:
                mutate(test['id'], elected, leader)
            source = source_for(launch)
            shape = (launch['trials'], launch['blocks'], launch['threads'])
            tensors = {'elected': tensorfile.Tensor('int32', shape, struct.pack(f'<{len(elected)}i', *elected)),
                       'cuda_source': tensorfile.Tensor('uint8', (harness['SOURCE_CAPACITY'],), harness['encode_source'](source)),
                       'meta': tensorfile.Tensor('int32', (1,), struct.pack('<i', len(source.encode())))}
            if launch['kind'] == 'elect_sync':
                tensors['leader'] = tensorfile.Tensor('int32', shape, struct.pack(f'<{len(leader)}i', *leader))
            for name, tensor in tensors.items():
                tensorfile.write(test_dir / 'out' / f'{name}.tensor', tensor)
                meta['outputs'][f'out/{name}.tensor'] = tensor.sha256()
        (test_dir / 'meta.json').write_text(json.dumps(meta))
    (folder / 'manifest.json').write_text(json.dumps(manifest))


class RequestTests(unittest.TestCase):
    def test_batch_json_matches_request(self):
        self.assertEqual(json.loads((HERE / 'batch.json').read_text()), harness['request']())
        run.load_batch(HERE)

    def test_requires(self):
        self.assertEqual(harness['request']()['requires'],
                         {'sm': 90, 'gpus': 1, 'nodes': 1, 'env': 'tilescale-deepep', 'free_memory_per_gpu_gib': 1})

    def test_masks_cover_lane0_excluded_and_distinct_warps(self):
        launches = {t['id']: t['launch'] for t in harness['request']()['tests']}
        self.assertFalse(launches['elect_sync/no_lane0']['masks'][0] & 1)
        mixed = launches['elect_sync/mixed']
        per_block0 = {harness['mask_of'](mixed['masks'], 0, w) for w in range(mixed['threads'] // 32)}
        self.assertEqual(len(per_block0), 8)
        self.assertGreater(sum(1 for m in per_block0 if not m & 1), 4)
        self.assertEqual({launches[k]['n'] for k in launches if k.startswith('shuffle_elect/')}, {0, 32, 96})

    def test_module_pins_agree_with_k23_batch(self):
        mine = json.loads((HERE / 'modules.json').read_text())
        k23 = json.loads((HERE.parent / 'deepep-k23-barrier-exit-acquire-001/modules.json').read_text())
        for name, digest in mine['modules'].items():
            self.assertEqual(digest, k23['modules'][name], name)
        for rel, digest in mine['checkout_files'].items():
            self.assertEqual(digest, k23['checkout_files'][rel], rel)

    def test_check_launch(self):
        launch = harness['request']()['tests'][3]['launch']
        harness['check_launch'](launch)
        with self.assertRaises(ValueError):
            harness['check_launch'](dict(launch, masks=[1]))
        with self.assertRaises(ValueError):
            harness['check_launch'](dict(launch, trials=1))

    def test_elect_source_skips_non_members_and_uses_the_mask(self):
        src = harness['ELECT_SYNC_SOURCE']
        self.assertIn('elect.sync %%rx|%%px, %2;', src)
        self.assertIn('if (((mask >> lane) & 1u) == 0u)', src)
        self.assertIn(': "r"(mask)', src)

    def test_harness_imports_go_through_importlib(self):
        tree = ast.parse((HERE / 'harness.py').read_text())
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertNotIn('tilelang', imported)
        self.assertEqual(harness['signed'](0xFFFFFFFF), -1)
        self.assertEqual(harness['signed'](0x7FFFFFFE), 0x7FFFFFFE)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(judge_mod['platform_facts'], 'require_platform', return_value={})
        p.start()
        self.addCleanup(p.stop)

    def judge(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), **kwargs)
            return judge_mod['judge'](Path(tmp), COMMIT)

    def test_lowest_lane_records(self):
        report = self.judge()
        self.assertTrue(report['passed'])
        masks = {r['id']: r['masks'] for r in report['tests']}
        self.assertTrue(masks['elect_sync/no_lane0']['0xfffffffe']['always_lowest_member_lane'])
        self.assertFalse(masks['elect_sync/no_lane0']['0xfffffffe']['always_lane_0'])
        self.assertEqual(masks['shuffle_elect/n96_t384']['0xffffffff']['elections'], 32 * 8 * 4)

    def test_other_lanes_still_record(self):
        top = lambda mask, trial: mask.bit_length() - 1 if trial % 2 else (mask & -mask).bit_length() - 1
        report = self.judge(lane_of=top)
        self.assertTrue(report['passed'])
        full = {r['id']: r for r in report['tests']}['elect_sync/full']['masks']['0xffffffff']
        self.assertEqual(full['elected_lane_histogram'], {'0': 16 * 8 * 16, '31': 16 * 8 * 16})
        self.assertFalse(full['always_lane_0'])

    def test_two_leaders_or_outside_write_is_malformed(self):
        def mutate(test_id, elected, leader):
            if test_id == 'elect_sync/no_lane0':
                elected[0] = 0  # lane 0 is outside the mask
            if test_id == 'shuffle_elect/n32_t128':
                elected[5] = 1  # second elected lane in warp 0
            if test_id == 'elect_sync/mixed':
                leader[40] = 7
        report = self.judge(mutate=mutate)
        classes = {r['id']: r['class'] for r in report['tests']}
        self.assertFalse(report['passed'])
        self.assertEqual(classes['elect_sync/no_lane0'], 'malformed')
        self.assertEqual(classes['shuffle_elect/n32_t128'], 'malformed')
        self.assertEqual(classes['elect_sync/mixed'], 'malformed')
        self.assertEqual(classes['elect_sync/full'], 'recorded')

    def test_two_elected_lanes_in_elect_sync_is_malformed(self):
        def mutate(test_id, elected, leader):
            if test_id == 'elect_sync/full':
                elected[3] = 1  # lane 0 is the leader of warp 0; lane 3 also reports elected
        report = self.judge(mutate=mutate)
        rows = {r['id']: r for r in report['tests']}
        self.assertFalse(report['passed'])
        self.assertEqual(rows['elect_sync/full']['class'], 'malformed')
        self.assertIn('elected lanes [0, 3]', rows['elect_sync/full']['problems'][0])
        self.assertEqual(rows['elect_sync/no_lane0']['class'], 'recorded')

    def test_unavailable_and_bad_commit(self):
        report = self.judge(statuses={'elect_sync/mixed': 'compile_error'})
        self.assertEqual({r['id']: r['class'] for r in report['tests']}['elect_sync/mixed'], 'unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp))
            with self.assertRaises(judge_mod['BundleError']):
                judge_mod['judge'](Path(tmp), 'd' * 40)


if __name__ == '__main__':
    unittest.main()
