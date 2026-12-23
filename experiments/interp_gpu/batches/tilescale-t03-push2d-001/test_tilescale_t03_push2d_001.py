"""CPU unit tests for `tilescale-t03-push2d-001` (Refs #2587)."""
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
        use_mut = test['launch']['variant'] == 'flipped_payload'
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
                    orig = per_rank_map['symm_flag']
                    vals = list(struct.unpack(f'<{orig.shape[0]}i', orig.data))
                    vals[0] += 1
                    per_rank_map['symm_flag'] = tensorfile.Tensor('int32', orig.shape, struct.pack(f'<{len(vals)}i', *vals))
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


class TestTileScaleT03Push2D001(unittest.TestCase):
    def test_request_and_batch_schema(self):
        spec = harness_mod['request']()
        batch = json.loads((HERE / 'batch.json').read_text())
        self.assertEqual(batch, spec)
        gpurun_dist.check_request(batch)
        self.assertEqual([t['id'] for t in batch['tests']], [
            'all_gather_push_2d/nnodes1_intra',
            'all_gather_push_2d/nnodes2_hop1',
            'all_gather_push_2d/xfe_t03_fixed_one_node',
            'all_gather_push_2d/xfe_t03_fixed_logical_nodes',
            'all_gather_push_2d/negative_flipped_payload',
        ])
        self.assertEqual(batch['requires']['free_memory_per_gpu_gib'], 1)
        self.assertEqual(batch['tests'][2]['inputs'][0]['sha256'], 'b56192bcb86ae59db2f0c2daf52238f77b1e0378d10f7bb1d199b871f04843fa')
        self.assertEqual(batch['tests'][3]['inputs'][0]['sha256'], 'b56192bcb86ae59db2f0c2daf52238f77b1e0378d10f7bb1d199b871f04843fa')

    def test_reference_positive_vs_negative_differs(self):
        spec = harness_mod['request']()
        neg = spec['tests'][-1]
        pos_refs = judge_mod['reference_outputs'](neg, use_mutated=False)
        mut_refs = judge_mod['reference_outputs'](neg, use_mutated=True)
        self.assertNotEqual(pos_refs[0]['symm_buf'].data, mut_refs[0]['symm_buf'].data)

    def test_judge_pass_fail_flaky_and_a8(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'd' * 40
        with tempfile.TemporaryDirectory() as tmp:
            rep = judge_mod['judge'](_write_synthetic_bundle(Path(tmp) / 'ok', batch, commit), commit)
            self.assertTrue(rep['passed'])
            self.assertEqual(rep['tests']['all_gather_push_2d/nnodes1_intra']['status'], 'pass')
            self.assertEqual(rep['tests']['all_gather_push_2d/nnodes2_hop1']['status'], 'pass')
            self.assertEqual(rep['tests']['all_gather_push_2d/negative_flipped_payload']['status'], 'expected_mismatch')

            rep_flaky = judge_mod['judge'](
                _write_synthetic_bundle(Path(tmp) / 'flaky', batch, commit, flaky_test='all_gather_push_2d/negative_flipped_payload'),
                commit,
            )
            self.assertFalse(rep_flaky['passed'])
            self.assertEqual(rep_flaky['tests']['all_gather_push_2d/negative_flipped_payload']['status'], 'flaky_mismatch')

            pos_of_neg = judge_mod['reference_outputs'](batch['tests'][-1], use_mutated=False)
            rep_bad = judge_mod['judge'](
                _write_synthetic_bundle(
                    Path(tmp) / 'bad', batch, commit,
                    override_outputs={
                        ('all_gather_push_2d/negative_flipped_payload', 0): pos_of_neg[0],
                        ('all_gather_push_2d/negative_flipped_payload', 1): pos_of_neg[1],
                    },
                ),
                commit,
            )
            self.assertFalse(rep_bad['passed'])
            self.assertEqual(rep_bad['tests']['all_gather_push_2d/negative_flipped_payload']['status'], 'unexpected_match')

            rep_a8 = judge_mod['judge'](_write_synthetic_bundle(Path(tmp) / 'a8', batch, commit, corrupt_a8=True), commit)
            self.assertFalse(rep_a8['passed'])
            self.assertEqual(rep_a8['tests']['all_gather_push_2d/nnodes1_intra']['status'], 'a8_violation')

    def test_judge_rejects_positive_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'd' * 40
        pos_refs = judge_mod['reference_outputs'](batch['tests'][0], use_mutated=False)
        orig = pos_refs[0]['symm_buf']
        bad_buf = tensorfile.Tensor(orig.dtype, orig.shape, bytes([0x7F] * len(orig.data)))
        self.assertNotEqual(bad_buf.data, orig.data)
        with tempfile.TemporaryDirectory() as tmp:
            b = _write_synthetic_bundle(
                Path(tmp) / 'pos_mis', batch, commit,
                override_outputs={('all_gather_push_2d/nnodes1_intra', 0): {'symm_buf': bad_buf}},
            )
            rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['all_gather_push_2d/nnodes1_intra']['status'], 'mismatch')

    def test_judge_rejects_negative_unmatched_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'd' * 40
        pos_refs = judge_mod['reference_outputs'](batch['tests'][-1], use_mutated=False)
        mut_refs = judge_mod['reference_outputs'](batch['tests'][-1], use_mutated=True)
        orig = mut_refs[0]['symm_buf']
        sentinel_buf = tensorfile.Tensor(orig.dtype, orig.shape, bytes([0x7F] * len(orig.data)))
        self.assertNotEqual(sentinel_buf.data, pos_refs[0]['symm_buf'].data)
        self.assertNotEqual(sentinel_buf.data, mut_refs[0]['symm_buf'].data)
        with tempfile.TemporaryDirectory() as tmp:
            b = _write_synthetic_bundle(
                Path(tmp) / 'neg_mis', batch, commit,
                override_outputs={
                    ('all_gather_push_2d/negative_flipped_payload', 0): {'symm_buf': sentinel_buf},
                    ('all_gather_push_2d/negative_flipped_payload', 1): {'symm_buf': sentinel_buf},
                },
            )
            rep = judge_mod['judge'](b, commit)
            self.assertFalse(rep['passed'])
            self.assertEqual(rep['tests']['all_gather_push_2d/negative_flipped_payload']['status'], 'mismatch')

    def test_judge_cross_frontend_triton_t03_2d_match_and_mismatch(self):
        batch = json.loads((HERE / 'batch.json').read_text())
        commit = 'd' * 40
        refs_one = judge_mod['reference_outputs'](batch['tests'][2], use_mutated=False)
        refs_log = judge_mod['reference_outputs'](batch['tests'][3], use_mutated=False)
        with tempfile.TemporaryDirectory() as tmp:
            ts_dir = _write_synthetic_bundle(Path(tmp) / 'ts', batch, commit)
            tr_dir = Path(tmp) / 'triton'
            for tid, refs in (
                ('t03/fixed/one_node/push_2d', refs_one),
                ('t03/fixed/logical_nodes/push_2d', refs_log),
            ):
                tdir = tr_dir / tid
                tdir.mkdir(parents=True, exist_ok=True)
                outs = {}
                for r in (0, 1):
                    g_t = tensorfile.Tensor('int8', (64,), refs[r]['symm_buf'].data)
                    d = g_t.sha256()
                    p = tdir / 'out' / f'rank{r}/gathered'
                    p.mkdir(parents=True, exist_ok=True)
                    tensorfile.write(p / (d + '.tensor'), g_t)
                    outs[f'rank{r}/gathered'] = d
                (tdir / 'meta.json').write_text(json.dumps({'status': 'ok', 'runs': [{'outputs': outs}]}))
            rep_ok = judge_mod['judge'](ts_dir, commit, triton_bundle=tr_dir)
            self.assertTrue(rep_ok['passed'])
            self.assertTrue(rep_ok['cross_frontend']['t03_fixed_one_node_push_2d']['bit_identical'])
            self.assertTrue(rep_ok['cross_frontend']['t03_fixed_logical_nodes_push_2d']['bit_identical'])

            tdir_bad = tr_dir / 't03/fixed/logical_nodes/push_2d'
            meta_bad = json.loads((tdir_bad / 'meta.json').read_text())
            bad_t = tensorfile.Tensor('int8', (64,), bytes([0x7F] * 64))
            bad_d = bad_t.sha256()
            tensorfile.write(tdir_bad / 'out' / 'rank1/gathered' / (bad_d + '.tensor'), bad_t)
            meta_bad['runs'][0]['outputs']['rank1/gathered'] = bad_d
            (tdir_bad / 'meta.json').write_text(json.dumps(meta_bad))
            rep_bad = judge_mod['judge'](ts_dir, commit, triton_bundle=tr_dir)
            self.assertFalse(rep_bad['passed'])
            self.assertFalse(rep_bad['cross_frontend']['t03_fixed_logical_nodes_push_2d']['bit_identical'])


if __name__ == '__main__':
    unittest.main()
