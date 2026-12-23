"""CPU unit tests for `tilescale-t01-notify-wait-001` (Refs #2587)."""
from hashlib import sha256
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
        'driver': '565.57.01',
        'cuda': '12.6',
        'python': '3.11.0',
        'os': 'Linux',
        'kernel': '6.8',
        'nodes': 1,
        'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
    }
    (root_dir / 'env.json').write_text(json.dumps(env_doc))

    manifest = {
        'protocol': batch['protocol'],
        'mode': batch['mode'],
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'limits_exceeded': [],
        'env_mismatch': [],
        'tests': {t['id']: 'ok' for t in batch['tests']},
    }
    (root_dir / 'manifest.json').write_text(json.dumps(manifest))

    for test in batch['tests']:
        tdir = root_dir / test['id']
        tdir.mkdir(parents=True, exist_ok=True)
        use_mut = test['launch']['variant'] == 'shifted_input'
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
                    orig = per_rank_map['signal']
                    vals = list(struct.unpack(f'<{orig.shape[0]}i', orig.data))
                    vals[0] += 1
                    per_rank_map['signal'] = tensorfile.Tensor('int32', orig.shape, struct.pack(f'<{len(vals)}i', *vals))
                for name, tensor in per_rank_map.items():
                    key = f'rank{r}/{name}'
                    out_dir = tdir / 'out' / key
                    out_dir.mkdir(parents=True, exist_ok=True)
                    digest = tensor.sha256()
                    tensorfile.write(out_dir / (digest + '.tensor'), tensor)
                    outs[key] = digest
            runs.append({
                'status': 'ok',
                'exit_code': 0,
                'rank_status': ['ok'] * test['ranks'],
                'outputs': outs,
            })
        plat = json.loads(json.dumps(platform_record(test)))
        if corrupt_a8:
            plat['cudaDevP2PAttrNativeAtomicSupported']['0->1'] = False
        meta = {
            'status': 'ok',
            'launcher': test['launcher'],
            'ranks': test['ranks'],
            'repeats': test['repeats'],
            'inputs': {
                s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
                for s in test['inputs']
            },
            'runs': runs,
            'platform': plat,
        }
        (tdir / 'meta.json').write_text(json.dumps(meta))
    return root_dir


class TestTileScaleT01NotifyWait001(unittest.TestCase):
    def test_request_and_batch_schema(self):
        spec = harness_mod['request']()
        batch = json.loads((HERE / 'batch.json').read_text())
        self.assertEqual(batch, spec)
        gpurun_dist.check_request(batch)
        self.assertEqual([t['id'] for t in batch['tests']], [
            'notify_wait/exact_wrap',
            'notify_wait/normal_wrap',
            'notify_wait/negative_shifted_input',
        ])
        self.assertEqual(batch['requires']['free_memory_per_gpu_gib'], 1)

    def test_reference_positive_vs_negative_differs(self):
        spec = harness_mod['request']()
        neg = spec['tests'][2]
        pos_refs = judge_mod['reference_outputs'](neg, use_mutated=False)
        mut_refs = judge_mod['reference_outputs'](neg, use_mutated=True)
        self.assertNotEqual(pos_refs[0]['output'].data, mut_refs[0]['output'].data)
        self.assertEqual(pos_refs[0]['signal'].data, mut_refs[0]['signal'].data)

    def test_validate_launch_rejects_bad_pin_or_rank(self):
        spec = harness_mod['request']()
        launch = dict(spec['tests'][0]['launch'])
        launch['tilescale'] = '0' * 40
        with self.assertRaises(ValueError):
            harness_mod['validate_launch'](0, 2, launch)

    def test_judge_pass_fail_flaky_and_a8(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'a' * 40
        with tempfile.TemporaryDirectory() as tmp:
            b_ok = _write_synthetic_bundle(Path(tmp) / 'ok', batch, commit)
            rep = judge_mod['judge'](b_ok, commit)
            self.assertTrue(rep['passed'])
            self.assertEqual(rep['tests']['notify_wait/exact_wrap']['status'], 'pass')
            self.assertEqual(rep['tests']['notify_wait/negative_shifted_input']['status'], 'expected_mismatch')

            b_flaky = _write_synthetic_bundle(Path(tmp) / 'flaky', batch, commit, flaky_test='notify_wait/negative_shifted_input')
            rep_flaky = judge_mod['judge'](b_flaky, commit)
            self.assertFalse(rep_flaky['passed'])
            self.assertEqual(rep_flaky['tests']['notify_wait/negative_shifted_input']['status'], 'flaky_mismatch')

            # Negative control accidentally matching positive reference must FAIL!
            pos_of_neg = judge_mod['reference_outputs'](batch['tests'][2], use_mutated=False)
            b_bad_neg = _write_synthetic_bundle(
                Path(tmp) / 'bad_neg', batch, commit,
                override_outputs={
                    ('notify_wait/negative_shifted_input', 0): pos_of_neg[0],
                    ('notify_wait/negative_shifted_input', 1): pos_of_neg[1],
                },
            )
            rep_bad = judge_mod['judge'](b_bad_neg, commit)
            self.assertFalse(rep_bad['passed'])
            self.assertEqual(rep_bad['tests']['notify_wait/negative_shifted_input']['status'], 'unexpected_match')

            b_a8 = _write_synthetic_bundle(Path(tmp) / 'a8', batch, commit, corrupt_a8=True)
            rep_a8 = judge_mod['judge'](b_a8, commit)
            self.assertFalse(rep_a8['passed'])
            self.assertEqual(rep_a8['tests']['notify_wait/exact_wrap']['status'], 'a8_violation')

    def test_judge_rejects_positive_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'a' * 40
        pos_refs = judge_mod['reference_outputs'](batch['tests'][0], use_mutated=False)
        orig = pos_refs[0]['output']
        bad_out = tensorfile.Tensor(orig.dtype, orig.shape, bytes([0x5A] * len(orig.data)))
        self.assertNotEqual(bad_out.data, orig.data)
        with tempfile.TemporaryDirectory() as tmp:
            b = _write_synthetic_bundle(
                Path(tmp) / 'pos_mis', batch, commit,
                override_outputs={('notify_wait/exact_wrap', 0): {'output': bad_out}},
            )
            rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['notify_wait/exact_wrap']['status'], 'mismatch')

    def test_judge_rejects_negative_unmatched_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'a' * 40
        pos_refs = judge_mod['reference_outputs'](batch['tests'][2], use_mutated=False)
        mut_refs = judge_mod['reference_outputs'](batch['tests'][2], use_mutated=True)
        orig = mut_refs[0]['output']
        sentinel_out = tensorfile.Tensor(orig.dtype, orig.shape, bytes([0x5A] * len(orig.data)))
        self.assertNotEqual(sentinel_out.data, pos_refs[0]['output'].data)
        self.assertNotEqual(sentinel_out.data, mut_refs[0]['output'].data)
        with tempfile.TemporaryDirectory() as tmp:
            b = _write_synthetic_bundle(
                Path(tmp) / 'neg_mis', batch, commit,
                override_outputs={
                    ('notify_wait/negative_shifted_input', 0): {'output': sentinel_out},
                    ('notify_wait/negative_shifted_input', 1): {'output': sentinel_out},
                },
            )
            rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['notify_wait/negative_shifted_input']['status'], 'mismatch')


if __name__ == '__main__':
    unittest.main()
