"""CPU unit tests for `tilescale-t04-all2all-001` (Refs #2587)."""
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
        use_mut = test['launch']['variant'] == 'wrong_splits'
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
                    orig = per_rank_map['signals']
                    vals = list(struct.unpack(f'<{orig.shape[0]}i', orig.data))
                    vals[0] += 1
                    per_rank_map['signals'] = tensorfile.Tensor('int32', orig.shape, struct.pack(f'<{len(vals)}i', *vals))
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


class TestTileScaleT04All2All001(unittest.TestCase):
    def test_request_and_batch_schema(self):
        spec = harness_mod['request']()
        batch = json.loads((HERE / 'batch.json').read_text())
        self.assertEqual(batch, spec)
        gpurun_dist.check_request(batch)
        self.assertEqual([t['id'] for t in batch['tests']], [
            'deepseek_infer_all2all/exact_asym',
            'deepseek_infer_all2all/normal_bank1',
            'deepseek_infer_all2all/xfe_t04_fixed_normal',
            'deepseek_infer_all2all/negative_wrong_splits',
        ])
        self.assertEqual(batch['requires']['free_memory_per_gpu_gib'], 1)
        xfe_ins = {s['name']: s for s in batch['tests'][2]['inputs']}
        self.assertEqual(xfe_ins['tokens']['sha256'], '6066abca9868b201a19ef0ae60b1e7045da682c09265a80ba104a692f2b2ffc0')
        self.assertEqual(xfe_ins['exp_indices']['sha256'], '4018e10b86e37fbc08864fa00e99416d806cd7a9002089fc6b126759481d6c61')

    def test_reference_positive_vs_negative_differs(self):
        spec = harness_mod['request']()
        neg = spec['tests'][-1]
        pos_refs = judge_mod['reference_outputs'](neg, use_mutated=False)
        mut_refs = judge_mod['reference_outputs'](neg, use_mutated=True)
        self.assertNotEqual(pos_refs[0]['dispatched'].data, mut_refs[0]['dispatched'].data)
        self.assertNotEqual(pos_refs[0]['dispatched_count'].data, mut_refs[0]['dispatched_count'].data)

    def test_judge_pass_fail_flaky_and_a8(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'e' * 40
        with tempfile.TemporaryDirectory() as tmp:
            rep = judge_mod['judge'](_write_synthetic_bundle(Path(tmp) / 'ok', batch, commit), commit)
            self.assertTrue(rep['passed'])
            self.assertEqual(rep['tests']['deepseek_infer_all2all/exact_asym']['status'], 'pass')
            self.assertEqual(rep['tests']['deepseek_infer_all2all/normal_bank1']['status'], 'pass')
            self.assertEqual(rep['tests']['deepseek_infer_all2all/negative_wrong_splits']['status'], 'expected_mismatch')

            rep_flaky = judge_mod['judge'](
                _write_synthetic_bundle(Path(tmp) / 'flaky', batch, commit, flaky_test='deepseek_infer_all2all/negative_wrong_splits'),
                commit,
            )
            self.assertFalse(rep_flaky['passed'])
            self.assertEqual(rep_flaky['tests']['deepseek_infer_all2all/negative_wrong_splits']['status'], 'flaky_mismatch')

            pos_of_neg = judge_mod['reference_outputs'](batch['tests'][-1], use_mutated=False)
            rep_bad = judge_mod['judge'](
                _write_synthetic_bundle(
                    Path(tmp) / 'bad', batch, commit,
                    override_outputs={
                        ('deepseek_infer_all2all/negative_wrong_splits', 0): pos_of_neg[0],
                        ('deepseek_infer_all2all/negative_wrong_splits', 1): pos_of_neg[1],
                    },
                ),
                commit,
            )
            self.assertFalse(rep_bad['passed'])
            self.assertEqual(rep_bad['tests']['deepseek_infer_all2all/negative_wrong_splits']['status'], 'unexpected_match')

            rep_a8 = judge_mod['judge'](_write_synthetic_bundle(Path(tmp) / 'a8', batch, commit, corrupt_a8=True), commit)
            self.assertFalse(rep_a8['passed'])
            self.assertEqual(rep_a8['tests']['deepseek_infer_all2all/exact_asym']['status'], 'a8_violation')

    def test_judge_rejects_positive_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'e' * 40
        pos_refs = judge_mod['reference_outputs'](batch['tests'][0], use_mutated=False)
        orig = pos_refs[0]['dispatched']
        bad_buf = tensorfile.Tensor(orig.dtype, orig.shape, bytes([0x5A] * len(orig.data)))
        self.assertNotEqual(bad_buf.data, orig.data)
        with tempfile.TemporaryDirectory() as tmp:
            b = _write_synthetic_bundle(
                Path(tmp) / 'pos_mis', batch, commit,
                override_outputs={('deepseek_infer_all2all/exact_asym', 0): {'dispatched': bad_buf}},
            )
            rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['deepseek_infer_all2all/exact_asym']['status'], 'mismatch')

    def test_judge_rejects_negative_unmatched_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'e' * 40
        pos_refs = judge_mod['reference_outputs'](batch['tests'][-1], use_mutated=False)
        mut_refs = judge_mod['reference_outputs'](batch['tests'][-1], use_mutated=True)
        orig = mut_refs[0]['dispatched']
        sentinel_buf = tensorfile.Tensor(orig.dtype, orig.shape, bytes([0x5A] * len(orig.data)))
        self.assertNotEqual(sentinel_buf.data, pos_refs[0]['dispatched'].data)
        self.assertNotEqual(sentinel_buf.data, mut_refs[0]['dispatched'].data)
        with tempfile.TemporaryDirectory() as tmp:
            b = _write_synthetic_bundle(
                Path(tmp) / 'neg_mis', batch, commit,
                override_outputs={
                    ('deepseek_infer_all2all/negative_wrong_splits', 0): {'dispatched': sentinel_buf},
                    ('deepseek_infer_all2all/negative_wrong_splits', 1): {'dispatched': sentinel_buf},
                },
            )
            rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['deepseek_infer_all2all/negative_wrong_splits']['status'], 'mismatch')

    def test_judge_cross_frontend_triton_t04_match_and_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'e' * 40
        xfe_refs = judge_mod['reference_outputs'](batch['tests'][2], use_mutated=False)
        with tempfile.TemporaryDirectory() as tmp:
            ts_dir = _write_synthetic_bundle(Path(tmp) / 'ts', batch, commit)
            tr_dir = Path(tmp) / 'triton'
            tdir = tr_dir / 't04/fixed/normal'
            tdir.mkdir(parents=True, exist_ok=True)
            outs = {}
            for r in (0, 1):
                for name in ('dispatch_splits', 'dispatch_buf', 'combined'):
                    t = xfe_refs[r][name]
                    d = t.sha256()
                    p = tdir / 'out' / f'rank{r}/{name}'
                    p.mkdir(parents=True, exist_ok=True)
                    tensorfile.write(p / (d + '.tensor'), t)
                    outs[f'rank{r}/{name}'] = d
            (tdir / 'meta.json').write_text(json.dumps({'status': 'ok', 'runs': [{'outputs': outs}]}))
            rep_ok = judge_mod['judge'](ts_dir, commit, triton_bundle=tr_dir)
            self.assertTrue(rep_ok['passed'])
            self.assertTrue(rep_ok['cross_frontend']['t04_fixed_normal']['bit_identical'])

            orig_c = xfe_refs[0]['combined']
            bad_c = tensorfile.Tensor(orig_c.dtype, orig_c.shape, bytes([0x5A] * len(orig_c.data)))
            bad_d = bad_c.sha256()
            tensorfile.write(tdir / 'out' / 'rank0/combined' / (bad_d + '.tensor'), bad_c)
            outs['rank0/combined'] = bad_d
            (tdir / 'meta.json').write_text(json.dumps({'status': 'ok', 'runs': [{'outputs': outs}]}))
            rep_bad = judge_mod['judge'](ts_dir, commit, triton_bundle=tr_dir)
            self.assertFalse(rep_bad['passed'])
            self.assertFalse(rep_bad['cross_frontend']['t04_fixed_normal']['bit_identical'])


if __name__ == '__main__':
    unittest.main()
