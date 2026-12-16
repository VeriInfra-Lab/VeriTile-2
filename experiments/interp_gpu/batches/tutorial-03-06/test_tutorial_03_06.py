#!/usr/bin/env python3
"""CPU-only self-tests for Ticket #280 (`tutorial-03-06` batch, judge, and hardware boundary).

    PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorial-03-06 -p 'test_*.py'
"""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / 'scripts'
INTERNODE_LOGICAL = ROOT / 'experiments/interp_gpu/internode_logical'

for path in (ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, env as gpurun_env, run as gpurun_run  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = _load_module('internode_logical_harness', INTERNODE_LOGICAL / 'harness.py')
t0306_judge = _load_module('tutorial_03_06_judge', HERE / 'judge.py')

BATCH_DIR = HERE
COMMIT_HEX = 'a' * 40


def h800_env(gpus=2, nodes=1, sm=90, triton_dist='3.7.1+git7908e4ea'):
    return {
        'python': '3.11.17',
        'os': 'Ubuntu 20.04.6 LTS',
        'kernel': '5.15.0-70-generic',
        'nodes': nodes,
        'cuda': '12.6',
        'driver': '565.57.01',
        'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': sm} for _ in range(gpus)],
        'versions': {
            'torch': '2.8.0+cu126',
            'triton': '3.7.1',
            'triton_dist': triton_dist,
            'tilelang': None,
            'nvshmem_library': '3.6.5',
            'nvshmem_bindings': '0.3.0',
        },
    }


MOCK_ENTRY = '''
import importlib.util, sys
if {scripts!r} not in sys.path:
    sys.path.insert(0, {scripts!r})
spec = importlib.util.spec_from_file_location('tutorial_03_06_judge', {judge_py!r})
t0306_judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t0306_judge)
from gpurun import run as gpurun_run

def run(rank, ranks, inputs, outputs, launch):
    batch = gpurun_run.load_batch({batch_dir!r})
    test, = [t for t in batch['tests'] if t['id'] == launch['of']]
    if t0306_judge.logical_judge.predicted_failure(test) and rank >= ranks // test['logical_nodes']:
        raise IndexError('list index out of range')
    outputs.update(t0306_judge.logical_judge.references(test)[rank])
'''


class BatchManifest(unittest.TestCase):
    def test_gpurun_loads_batch_and_pins_match(self):
        batch = gpurun_run.load_batch(BATCH_DIR)
        self.assertEqual(batch['protocol'], 1)
        self.assertEqual(batch['batch_id'], 'tutorial-03-06')
        self.assertEqual(batch['mode'], 'dist')
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})
        self.assertEqual(len(batch['tests']), 8)

        for test in batch['tests']:
            rel, _, fn = test['entry'].partition('::')
            self.assertEqual(ROOT / rel, Path(harness.__file__).resolve())
            self.assertTrue(callable(getattr(harness, fn)))
            for spec in test['inputs']:
                digest = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen']).sha256()
                self.assertEqual(digest, spec['sha256'])

    def test_single_node_controls_mirror_logical_node_tests(self):
        batch = gpurun_run.load_batch(BATCH_DIR)
        grouped = {}
        for test in batch['tests']:
            tut, side, case = test['id'].split('/')
            self.assertIn(tut, ('t03', 't06'))
            self.assertIn(side, ('one_node', 'logical_nodes'))
            if side == 'one_node':
                self.assertEqual(test['launcher'], 'triton-dist')
                self.assertNotIn('logical_nodes', test)
                self.assertEqual(t0306_judge.coverage_class(batch, test), 'single_node_control')
            else:
                self.assertEqual(test['launcher'], 'triton-dist-logical-nodes')
                self.assertEqual(test['logical_nodes'], 2)
                self.assertEqual(t0306_judge.coverage_class(batch, test), 'logical_nodes_single_host')
            grouped.setdefault((tut, side), {})[case] = {
                k: test[k] for k in ('entry', 'launch', 'inputs', 'outputs', 'ranks')
            }

        self.assertEqual(grouped[('t03', 'one_node')], grouped[('t03', 'logical_nodes')])
        self.assertEqual(grouped[('t06', 'one_node')], grouped[('t06', 'logical_nodes')])
        self.assertEqual(sorted(grouped[('t03', 'one_node')]), ['push_1d', 'push_2d'])
        self.assertEqual(sorted(grouped[('t06', 'one_node')]), ['harness_context', 'tutorial_context'])

    def test_predicted_failure_is_last_and_bounded(self):
        batch = gpurun_run.load_batch(BATCH_DIR)
        flags = [t0306_judge.logical_judge.predicted_failure(t) for t in batch['tests']]
        self.assertEqual(flags, [False] * 7 + [True])
        last = batch['tests'][-1]
        self.assertEqual((last['id'], last['timeout_s'], last['repeats']), ('t06/logical_nodes/tutorial_context', 240, 1))

    def test_shapes_and_bf16_exactness(self):
        batch = gpurun_run.load_batch(BATCH_DIR)
        for test in batch['tests']:
            if test['id'].startswith('t03/'):
                (inp,), gathered = test['inputs'], test['outputs'][1]
                self.assertEqual((inp['shape'], inp['shape'][0] % test['ranks']), (gathered['shape'], 0))
            else:
                (inp,), reduced = test['inputs'], test['outputs'][2]
                ranks, rows, cols = inp['shape']
                self.assertEqual((ranks, reduced['shape']), (test['ranks'], [rows // ranks, cols]))
                self.assertEqual(((rows // ranks) % 256, cols % 128), (0, 0))
                bound = max(abs(inp['gen'].get('low', -100)), abs(inp['gen'].get('high', 100)))
                self.assertLessEqual(ranks * bound, 256)

    def test_single_node_accepts_two_gpus_and_refuses_one_gpu(self):
        batch = gpurun_run.load_batch(BATCH_DIR)
        with mock.patch.object(dist, 'launch_script', return_value=Path('/td/scripts/launch.sh')):
            with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '4,5'}):
                self.assertEqual(gpurun_env.mismatches(batch['requires'], h800_env(gpus=2, nodes=1)), [])
                self.assertEqual([dist.refusals(t, h800_env(gpus=2, nodes=1), 1) for t in batch['tests']], [[]] * 8)
            with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '4'}):
                self.assertEqual(
                    gpurun_env.mismatches(batch['requires'], h800_env(gpus=1, nodes=1)),
                    ['needs 2 GPU(s) with sm_90; found [90]'],
                )
                for test in batch['tests']:
                    self.assertIn('needs 2 GPUs, one per rank; 1 visible', dist.refusals(test, h800_env(gpus=1, nodes=1), 1))

    def test_physical_two_node_request_returns_skipped_env(self):
        """Per coordinator rule 6790800538, requires.nodes=2 returns skipped_env on GPURUN_NODES=1."""
        batch = deepcopy(gpurun_run.load_batch(BATCH_DIR))
        batch['requires']['nodes'] = 2
        single_node_machine = h800_env(gpus=2, nodes=1)

        reasons = gpurun_env.mismatches(batch['requires'], single_node_machine)
        self.assertEqual(reasons, ['needs 2 nodes; GPURUN_NODES allows 1'])
        with mock.patch.object(dist, 'launch_script', return_value=Path('/td/scripts/launch.sh')):
            with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '4,5'}):
                for test in batch['tests']:
                    self.assertIn(
                        f"launcher {test['launcher']!r} starts ranks on one node; the batch requires 2",
                        dist.refusals(test, single_node_machine, 2),
                    )
                    self.assertEqual(t0306_judge.coverage_class(batch, test), 'hardware_unavailable_skipped_env')

        # Also verify the repository's existing multinode env-check batch refuses GPURUN_NODES=1.
        multinode_env_check = gpurun_run.load_batch(t0306_judge.BATCHES / 'env-check-multinode-001')
        self.assertEqual(
            gpurun_env.mismatches(multinode_env_check['requires'], single_node_machine),
            ['needs 2 nodes; GPURUN_NODES allows 1'],
        )

        # End-to-end gpurun.run.run_batch on the requires.nodes=2 variant marks every test skipped_env.
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            req_dir = temp / 'req'
            out_dir = temp / 'out'
            req_dir.mkdir()
            (req_dir / 'batch.json').write_text(json.dumps(batch))
            rc = gpurun_run.run_batch(req_dir, out_dir, env=single_node_machine, root=ROOT)
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / 'manifest.json').read_text())
            self.assertEqual(manifest['env_mismatch'], ['needs 2 nodes; GPURUN_NODES allows 1'])
            self.assertEqual(manifest['tests'], {t['id']: 'skipped_env' for t in batch['tests']})
            report = t0306_judge.judge_bundle(req_dir, out_dir)
            self.assertFalse(report['passed'])
            self.assertTrue(report['hardware_skipped'])
            self.assertTrue(all(r['coverage'] == 'hardware_unavailable_skipped_env' for r in report['results']))


class StrictJudge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        (cls.work / 'entry.py').write_text(MOCK_ENTRY.format(
            judge_py=str(HERE / 'judge.py'), scripts=str(SCRIPTS), batch_dir=str(BATCH_DIR)
        ))
        real_batch = gpurun_run.load_batch(BATCH_DIR)
        mock_batch = deepcopy(real_batch)
        mock_batch['requires'] = {}
        for test in mock_batch['tests']:
            test.update(frontend='mock', launcher='mock', entry='entry.py::run', launch={'of': test['id']})
            test.pop('logical_nodes', None)
        (cls.work / 'req').mkdir()
        (cls.work / 'req/batch.json').write_text(json.dumps(mock_batch))
        cls.base_bundle = cls.work / 'bundle'
        gpurun_run.run_batch(cls.work / 'req', cls.base_bundle, env=h800_env(gpus=2, nodes=1), root=cls.work)

        # Patch bundle metadata to match a real triton-dist / triton-dist-logical-nodes H800 run.
        manifest_path = cls.base_bundle / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['request_commit'] = COMMIT_HEX
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        for test in real_batch['tests']:
            meta_path = cls.base_bundle / test['id'] / 'meta.json'
            meta = json.loads(meta_path.read_text())
            meta['launcher'] = test['launcher']
            meta['platform'] = platform_record(test)
            if test['launcher'] == 'triton-dist-logical-nodes':
                meta['topology'] = 'logical-nodes'
                meta['logical_nodes'] = test['logical_nodes']
                meta['local_ranks'] = test['ranks'] // test['logical_nodes']
            meta_path.write_text(json.dumps(meta, indent=2) + '\n')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.bundle = shutil.copytree(self.base_bundle, Path(temp.name) / 'bundle')

    def edit(self, relpath, mutator):
        path = self.bundle / relpath
        data = json.loads(path.read_text())
        mutator(data)
        path.write_text(json.dumps(data))

    def plant(self, test_id, key, change):
        meta_rel = f'{test_id}/meta.json'
        meta = json.loads((self.bundle / meta_rel).read_text())
        (sha256,) = meta['distinct'][key]
        orig = tensorfile.read(self.bundle / test_id / 'out' / key / (sha256 + '.tensor'))
        wrong = Tensor(orig.dtype, orig.shape, change(orig.data))
        wrong_sha = wrong.sha256()
        tensorfile.write(self.bundle / test_id / 'out' / key / (wrong_sha + '.tensor'), wrong)
        for rec in meta['runs']:
            rec['outputs'][key] = wrong_sha
        meta['distinct'][key] = {wrong_sha: len(meta['runs'])}
        (self.bundle / meta_rel).write_text(json.dumps(meta))

    def test_valid_reference_bundle_passes_with_explicit_coverage_classes(self):
        report = t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)
        self.assertTrue(report['passed'])
        self.assertFalse(report['hardware_skipped'])
        by_id = {entry['test']: entry for entry in report['results']}
        for test_id, entry in by_id.items():
            if test_id == 't06/logical_nodes/tutorial_context':
                self.assertEqual(entry['verdict'], 'failed as predicted')
                self.assertEqual(entry['coverage'], 'logical_nodes_single_host')
                self.assertEqual(entry['topology'], 'logical-nodes')
            else:
                self.assertEqual(entry['verdict'], 'equal')
                if '/one_node/' in test_id:
                    self.assertEqual(entry['coverage'], 'single_node_control')
                    self.assertIsNone(entry['topology'])
                else:
                    self.assertEqual(entry['coverage'], 'logical_nodes_single_host')
                    self.assertEqual(entry['topology'], 'logical-nodes')

    def test_missing_platform_rejects_prospective_bundle(self):
        self.edit('t03/one_node/push_1d/meta.json', lambda m: m.pop('platform'))
        with self.assertRaisesRegex(ValueError, 'platform'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)

    def test_only_pinned_archive_can_replay_without_platform(self):
        self.edit('t03/one_node/push_1d/meta.json', lambda m: m.pop('platform'))
        digest = hashlib.sha256((self.bundle / 'manifest.json').read_bytes()).hexdigest()
        pins = dict(expected_commit=COMMIT_HEX, expected_manifest_sha256=digest)
        with self.assertRaisesRegex(ValueError, 'platform'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, **pins)
        entry = dict(batch_id=BATCH_DIR.name, request_commit=COMMIT_HEX, manifest_sha256=digest)
        with mock.patch.object(t0306_judge, 'RECORDED_SUITE', (entry,)):
            self.assertTrue(t0306_judge.judge_bundle(BATCH_DIR, self.bundle, **pins)['passed'])
            self.edit('manifest.json', lambda m: m.update(started='changed'))
            with self.assertRaisesRegex(ValueError, 'manifest sha256'):
                t0306_judge.judge_bundle(BATCH_DIR, self.bundle, **pins)

    def test_negative_controls_reject_missing_done_bad_env_and_bad_commit(self):
        (self.bundle / 'DONE').unlink()
        with self.assertRaisesRegex(ValueError, 'missing DONE'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)
        (self.bundle / 'DONE').write_text('')

        with self.assertRaisesRegex(ValueError, 'request_commit'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit='b' * 40)

        self.edit('env.json', lambda e: e['gpus'][0].update(sm=80))
        with self.assertRaisesRegex(ValueError, 'env.json fails request pins'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)

    def test_negative_control_rejects_multinode_env_for_single_host_batch(self):
        self.edit('env.json', lambda e: e.update(nodes=2))
        with self.assertRaisesRegex(ValueError, 'single-host result must record env.nodes == 1'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)

    def test_negative_controls_reject_wrong_triton_dist_pin_and_env_mismatch(self):
        self.edit('env.json', lambda e: e['versions'].update(triton_dist='3.7.1+git0000000'))
        with self.assertRaisesRegex(ValueError, 'env.json fails request pins'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)

        self.edit('env.json', lambda e: e['versions'].update(triton_dist='3.7.1+git7908e4ea'))
        self.edit('manifest.json', lambda m: m.update(env_mismatch=['pin mismatch']))
        with self.assertRaisesRegex(ValueError, 'non-empty manifest env_mismatch'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)

    def test_negative_controls_enforce_topology_labels_and_repeat_consistency(self):
        self.edit('t03/logical_nodes/push_2d/meta.json', lambda m: m.pop('topology'))
        with self.assertRaisesRegex(ValueError, 'missing required topology label'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)

        self.edit('t03/logical_nodes/push_2d/meta.json', lambda m: m.update(topology='logical-nodes'))
        self.edit('t03/one_node/push_2d/meta.json', lambda m: m.update(topology='logical-nodes'))
        with self.assertRaisesRegex(ValueError, 'one-node control must not carry logical-nodes'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)

        self.edit('t03/one_node/push_2d/meta.json', lambda m: m.pop('topology'))
        self.edit('t03/one_node/push_1d/meta.json', lambda m: m['runs'].pop())
        with self.assertRaisesRegex(ValueError, 'repeat count mismatch'):
            t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)

    def test_planted_output_defects_fail_verdict(self):
        # Missing peer segment in T03 logical_nodes/push_2d.
        self.plant('t03/logical_nodes/push_2d', 'rank0/gathered', lambda b: b[:32] + b'\x80' * 32)
        report = t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)
        self.assertFalse(report['passed'])
        by_id = {entry['test']: entry for entry in report['results']}
        self.assertEqual(by_id['t03/logical_nodes/push_2d']['verdict'], 'different')

    def test_planted_bf16_single_bit_flip_fails_t06_verdict(self):
        self.plant('t06/logical_nodes/harness_context', 'rank1/reduced', lambda b: bytes([b[0] ^ 1]) + b[1:])
        report = t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)
        self.assertFalse(report['passed'])
        by_id = {entry['test']: entry for entry in report['results']}
        self.assertEqual(by_id['t06/logical_nodes/harness_context']['verdict'], 'different')
        self.assertEqual(by_id['t06/logical_nodes/harness_context']['outputs']['rank1/reduced'][0]['max_ulp'], 1)

    def test_a8_decision_rule_fails_t06_and_leaves_t03_passing(self):
        for test in gpurun_run.load_batch(BATCH_DIR)['tests']:
            self.edit(f"{test['id']}/meta.json",
                      lambda m: m['platform']['cudaDevP2PAttrNativeAtomicSupported'].update({'0->1': False}))
        report = t0306_judge.judge_bundle(BATCH_DIR, self.bundle, expected_commit=COMMIT_HEX)
        self.assertFalse(report['passed'])
        by_id = {entry['test']: entry for entry in report['results']}
        for test_id, entry in by_id.items():
            if test_id.startswith('t03/'):
                self.assertEqual(entry['verdict'], 'equal')
            elif test_id == 't06/logical_nodes/tutorial_context':
                self.assertEqual(entry['verdict'], 'failed as predicted')
            else:
                self.assertIn('A8', entry['verdict'])
                self.assertIn('0->1', entry['verdict'])

    def test_pinned_archive_exempts_t06_from_a8_check(self):
        self.edit('t06/one_node/harness_context/meta.json',
                  lambda m: m['platform']['cudaDevP2PAttrNativeAtomicSupported'].update({'0->1': False, '1->0': True}))
        digest = hashlib.sha256((self.bundle / 'manifest.json').read_bytes()).hexdigest()
        pins = dict(expected_commit=COMMIT_HEX, expected_manifest_sha256=digest)

        unpatched = t0306_judge.judge_bundle(BATCH_DIR, self.bundle, **pins)
        self.assertFalse(unpatched['passed'])
        unpatched_entry = {r['test']: r for r in unpatched['results']}['t06/one_node/harness_context']
        self.assertIn('A8', unpatched_entry['verdict'])
        self.assertIn('0->1', unpatched_entry['verdict'])
        self.assertIn('a8_failures', unpatched_entry)
        self.assertTrue(unpatched_entry['a8_failures'])

        archive_entry = dict(batch_id=BATCH_DIR.name, request_commit=COMMIT_HEX, manifest_sha256=digest)
        with mock.patch.object(t0306_judge, 'RECORDED_SUITE', (archive_entry,)):
            archived = t0306_judge.judge_bundle(BATCH_DIR, self.bundle, **pins)
        self.assertTrue(archived['passed'])
        archived_entry = {r['test']: r for r in archived['results']}['t06/one_node/harness_context']
        self.assertNotIn('a8_failures', archived_entry)
        self.assertEqual(archived_entry['verdict'], 'equal')


if __name__ == '__main__':
    unittest.main()
