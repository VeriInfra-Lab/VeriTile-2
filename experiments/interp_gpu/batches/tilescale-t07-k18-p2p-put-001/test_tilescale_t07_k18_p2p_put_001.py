"""CPU unit tests for `tilescale-t07-k18-p2p-put-001` (Refs #2587, K18, project-written source)."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist as gpurun_dist, run as gpurun_run
from interp import tensorfile

harness_mod = gpurun_run.load_entry('harness.py::request', HERE).__globals__
judge_mod = gpurun_run.load_entry('judge.py::judge', HERE).__globals__


def _write_synthetic_bundle(root_dir, batch, commit, *, override_outputs=None, corrupt_a8=False, flaky_test=None):
    root_dir = Path(root_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    override_outputs = override_outputs or {}
    (root_dir / 'DONE').write_text('ok\n')
    env_doc = {
        'versions': {'tilelang': '0.0.2+cuda.git71e71457', 'torch': '2.9.1+cu126'},
        'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
        'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
    }
    (root_dir / 'env.json').write_text(json.dumps(env_doc))
    manifest = {
        'protocol': batch['protocol'], 'mode': batch['mode'], 'batch_id': batch['batch_id'],
        'request_commit': commit, 'limits_exceeded': [], 'env_mismatch': [],
        'tests': {t['id']: 'ok' for t in batch['tests']},
    }
    (root_dir / 'manifest.json').write_text(json.dumps(manifest))
    for test in batch['tests']:
        tdir = root_dir / test['id']
        tdir.mkdir(parents=True, exist_ok=True)
        use_mut = test['launch']['variant'] == 'single_node'
        refs = judge_mod['reference_outputs'](test, use_mutated=use_mut)
        runs = []
        for rep in range(test['repeats']):
            outs = {}
            for r in range(test['ranks']):
                vcode = 2 if use_mut else 1
                topo = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, test['ranks'], 1, vcode))
                per_rank_map = dict(refs[r])
                per_rank_map['topology'] = topo
                if (test['id'], r) in override_outputs:
                    per_rank_map.update(override_outputs[(test['id'], r)])
                if flaky_test == test['id'] and rep == test['repeats'] - 1 and r == 0:
                    orig = per_rank_map['signal_buffer']
                    vals = list(struct.unpack(f'<{orig.shape[0]}i', orig.data))
                    vals[0] += 1
                    per_rank_map['signal_buffer'] = tensorfile.Tensor('int32', orig.shape, struct.pack(f'<{len(vals)}i', *vals))
                for name, tensor in per_rank_map.items():
                    key = f'rank{r}/{name}'
                    out_dir = tdir / 'out' / key
                    out_dir.mkdir(parents=True, exist_ok=True)
                    digest = tensor.sha256()
                    tensorfile.write(out_dir / (digest + '.tensor'), tensor)
                    outs[key] = digest
            runs.append({'status': 'ok', 'exit_code': 0, 'rank_status': ['ok'] * test['ranks'], 'outputs': outs})
        plat = json.loads(json.dumps(platform_record(test)))
        if corrupt_a8:
            plat['cudaDevP2PAttrNativeAtomicSupported']['0->1'] = False
        meta = {
            'status': 'ok', 'launcher': test['launcher'], 'ranks': test['ranks'], 'repeats': test['repeats'],
            'inputs': {s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True} for s in test['inputs']},
            'runs': runs, 'platform': plat,
        }
        (tdir / 'meta.json').write_text(json.dumps(meta))
    return root_dir


class TestTileScaleT07K18P2PPut001(unittest.TestCase):
    def test_request_and_batch_schema(self):
        spec = harness_mod['request']()
        batch = json.loads((HERE / 'batch.json').read_text())
        self.assertEqual(batch, spec)
        gpurun_dist.check_request(batch)
        self.assertEqual([t['id'] for t in batch['tests']], [
            'k18_p2p_put/exact',
            'k18_p2p_put/normal',
            'k18_p2p_put/negative_single_node',
        ])
        self.assertEqual(batch['requires']['free_memory_per_gpu_gib'], 1)

    def test_reference_positive_vs_negative_differs(self):
        spec = harness_mod['request']()
        neg = spec['tests'][2]
        pos_refs = judge_mod['reference_outputs'](neg, use_mutated=False)
        mut_refs = judge_mod['reference_outputs'](neg, use_mutated=True)
        self.assertNotEqual(pos_refs[0]['ag_buffer'].data, mut_refs[0]['ag_buffer'].data)
        self.assertNotEqual(pos_refs[0]['signal_buffer'].data, mut_refs[0]['signal_buffer'].data)

    def test_judge_pass_fail_flaky_and_a8(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'b' * 40
        with tempfile.TemporaryDirectory() as tmp:
            rep = judge_mod['judge'](_write_synthetic_bundle(Path(tmp) / 'ok', batch, commit), commit)
            self.assertTrue(rep['passed'])
            self.assertEqual(rep['tests']['k18_p2p_put/exact']['status'], 'pass')
            self.assertEqual(rep['tests']['k18_p2p_put/negative_single_node']['status'], 'expected_mismatch')

            rep_flaky = judge_mod['judge'](
                _write_synthetic_bundle(Path(tmp) / 'flaky', batch, commit, flaky_test='k18_p2p_put/negative_single_node'),
                commit,
            )
            self.assertFalse(rep_flaky['passed'])
            self.assertEqual(rep_flaky['tests']['k18_p2p_put/negative_single_node']['status'], 'flaky_mismatch')

            pos_of_neg = judge_mod['reference_outputs'](batch['tests'][2], use_mutated=False)
            rep_bad = judge_mod['judge'](
                _write_synthetic_bundle(
                    Path(tmp) / 'bad', batch, commit,
                    override_outputs={
                        ('k18_p2p_put/negative_single_node', 0): pos_of_neg[0],
                        ('k18_p2p_put/negative_single_node', 1): pos_of_neg[1],
                    },
                ),
                commit,
            )
            self.assertFalse(rep_bad['passed'])
            self.assertEqual(rep_bad['tests']['k18_p2p_put/negative_single_node']['status'], 'unexpected_match')

            rep_a8 = judge_mod['judge'](_write_synthetic_bundle(Path(tmp) / 'a8', batch, commit, corrupt_a8=True), commit)
            self.assertFalse(rep_a8['passed'])
            self.assertEqual(rep_a8['tests']['k18_p2p_put/exact']['status'], 'a8_violation')

    def test_judge_rejects_positive_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'b' * 40
        pos_refs = judge_mod['reference_outputs'](batch['tests'][0], use_mutated=False)
        orig = pos_refs[0]['ag_buffer']
        bad_buf = tensorfile.Tensor(orig.dtype, orig.shape, bytes([0x5A] * len(orig.data)))
        self.assertNotEqual(bad_buf.data, orig.data)
        with tempfile.TemporaryDirectory() as tmp:
            b = _write_synthetic_bundle(
                Path(tmp) / 'pos_mis', batch, commit,
                override_outputs={('k18_p2p_put/exact', 0): {'ag_buffer': bad_buf}},
            )
            rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k18_p2p_put/exact']['status'], 'mismatch')

    def test_judge_rejects_negative_unmatched_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'b' * 40
        pos_refs = judge_mod['reference_outputs'](batch['tests'][2], use_mutated=False)
        mut_refs = judge_mod['reference_outputs'](batch['tests'][2], use_mutated=True)
        orig = mut_refs[0]['ag_buffer']
        sentinel_buf = tensorfile.Tensor(orig.dtype, orig.shape, bytes([0x5A] * len(orig.data)))
        self.assertNotEqual(sentinel_buf.data, pos_refs[0]['ag_buffer'].data)
        self.assertNotEqual(sentinel_buf.data, mut_refs[0]['ag_buffer'].data)
        with tempfile.TemporaryDirectory() as tmp:
            b = _write_synthetic_bundle(
                Path(tmp) / 'neg_mis', batch, commit,
                override_outputs={
                    ('k18_p2p_put/negative_single_node', 0): {'ag_buffer': sentinel_buf},
                    ('k18_p2p_put/negative_single_node', 1): {'ag_buffer': sentinel_buf},
                },
            )
            rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['k18_p2p_put/negative_single_node']['status'], 'mismatch')


    def test_judge_positive_branch_rejects_no_relay_outputs(self):
        """If the positive branch passed every bundle, a run in which no put happened would pass."""
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'b' * 40
        for test_id in ('k18_p2p_put/exact', 'k18_p2p_put/normal'):
            test = next(t for t in batch['tests'] if t['id'] == test_id)
            no_relay = judge_mod['reference_outputs'](
                dict(test, launch=dict(test['launch'], local_world_size=2)), use_mutated=True)
            pos = judge_mod['reference_outputs'](test, use_mutated=False)
            self.assertNotEqual(no_relay[0]['ag_buffer'].data, pos[0]['ag_buffer'].data)
            with tempfile.TemporaryDirectory() as tmp:
                b = _write_synthetic_bundle(
                    Path(tmp) / 'no_relay', batch, commit,
                    override_outputs={(test_id, 0): no_relay[0], (test_id, 1): no_relay[1]},
                )
                rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests'][test_id]['status'], 'mismatch')
            others = [t for t in rep['tests'] if t != test_id]
            self.assertTrue(all(rep['tests'][t]['passed'] for t in others))


if __name__ == '__main__':
    unittest.main()
