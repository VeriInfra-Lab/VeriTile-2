"""CPU self-tests for `deepep-k22-clear-barrier-001` (no GPU, torch or TileScale needed)."""
import contextlib
import io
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
FIXTURE = (HERE / 'fixtures/k22-e8-r2-k2-3c42cd52.cu').read_text()
RANK_BARRIER = '    expert_end = (rank_end_idx * 4);\n    __syncthreads();\n'
NO_BARRIER = '    expert_end = (rank_end_idx * 4);\n'


def analyze(source):
    return judge_mod['analyze'](source)


class RequestTests(unittest.TestCase):
    def test_batch_json_matches_request(self):
        self.assertEqual(json.loads((HERE / 'batch.json').read_text()), harness['request']())

    def test_requires_and_tests(self):
        batch = harness['request']()
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 1, 'nodes': 1, 'env': 'tilescale-deepep',
                                             'free_memory_per_gpu_gib': 1})
        self.assertEqual(batch['mode'], 'compare')
        self.assertEqual([t['id'] for t in batch['tests']], [g[0] for g in harness['GEOMETRIES']])
        run.load_batch(HERE)

    def test_module_pins_agree_with_k23_batch(self):
        mine = json.loads((HERE / 'modules.json').read_text())
        k23 = json.loads((HERE.parent / 'deepep-k23-barrier-exit-acquire-001/modules.json').read_text())
        self.assertEqual(mine['tilescale_commit'], k23['tilescale_commit'])
        for name, digest in mine['modules'].items():
            self.assertEqual(digest, k23['modules'][name], name)
        original = json.loads((ROOT / 'experiments/interp_gpu/deepep_v1/source-sha256.json').read_text())['original']
        self.assertEqual(mine['checkout_files'][harness['PORT_REL']], original['intranode/get_dispatch_layout.py'])

    def test_check_launch_refuses_unknown_geometry(self):
        launch = dict(harness['request']()['tests'][0]['launch'])
        harness['check_launch'](launch)
        with self.assertRaises(ValueError):
            harness['check_launch'](dict(launch, num_ranks=5))
        with self.assertRaises(ValueError):
            harness['check_launch'](dict(launch, source_sha256='0' * 64))

    def test_tampered_source_is_refused(self):
        with mock.patch.dict(harness, SOURCE_SHA256='0' * 64), self.assertRaises(ValueError):
            harness['load_k22']()

    def test_encode_source_pads_and_bounds(self):
        data = harness['encode_source']('abc')
        self.assertEqual(len(data), harness['SOURCE_CAPACITY'])
        self.assertEqual(data[:4], b'abc\0')
        with self.assertRaises(ValueError):
            harness['encode_source']('x' * (harness['SOURCE_CAPACITY'] + 1))


class AnalyzeTests(unittest.TestCase):
    def test_fixture_has_barrier_at_both_sites(self):
        report = analyze(FIXTURE)
        self.assertEqual(report['rank']['class'], 'barrier-present')
        self.assertEqual(report['expert']['class'], 'barrier-present')
        self.assertIn('make_int4(0, 0, 0, 0)', report['rank']['clear'])
        self.assertIn('+ 1)', report['rank']['increment'])

    def test_removed_barrier_is_absent(self):
        self.assertIn(RANK_BARRIER, FIXTURE)
        report = analyze(FIXTURE.replace(RANK_BARRIER, NO_BARRIER))
        self.assertEqual(report['rank']['class'], 'barrier-absent')
        self.assertEqual(report['expert']['class'], 'barrier-present')

    def test_conditional_barrier_does_not_count(self):
        source = FIXTURE.replace(RANK_BARRIER, NO_BARRIER + '    if (expert_end > 4) {\n      __syncthreads();\n    }\n')
        report = analyze(source)
        self.assertEqual(report['rank']['class'], 'barrier-absent')
        self.assertEqual(report['rank']['barriers_between'], 1)

    def test_barrier_inside_clear_loop_does_not_count(self):
        clear = '= make_int4(0, 0, 0, 0);\n    }\n    expert_begin'
        self.assertIn(clear, FIXTURE)
        source = FIXTURE.replace(RANK_BARRIER, NO_BARRIER).replace(
            clear, '= make_int4(0, 0, 0, 0);\n      __syncthreads();\n    }\n    expert_begin')
        self.assertEqual(analyze(source)['rank']['class'], 'barrier-absent')

    def test_inline_ptx_full_barrier_counts_and_named_barrier_does_not(self):
        full = FIXTURE.replace('    __syncthreads();\n    for (int _tmp_1', '    asm volatile("bar.sync 0;" ::: "memory");\n    for (int _tmp_1')
        self.assertNotEqual(full, FIXTURE)
        self.assertEqual(analyze(full)['rank']['class'], 'barrier-present')
        named = FIXTURE.replace('    __syncthreads();\n    for (int _tmp_1', '    asm volatile("bar.sync 1, 128;" ::: "memory");\n    for (int _tmp_1')
        report = analyze(named)
        self.assertEqual(report['rank']['class'], 'barrier-absent')
        self.assertEqual(len(report['rank']['other_sync_statements_between']), 1)

    def test_probe_a_unrelated_zero_store_with_clear_after_barrier(self):
        clear = '      *(int4*)(((int*)buf_dyn_shmem) + (((i_1 * 1024) + (((int)threadIdx.x) * 4)) + 1024)) = make_int4(0, 0, 0, 0);\n'
        self.assertIn(clear, FIXTURE)
        moved = RANK_BARRIER + clear.replace('make_int4(0, 0, 0, 0)', 'zero4').replace('i_1', '0')
        source = FIXTURE.replace(clear, '      ((int*)buf_dyn_shmem)[(3000 + ((int)threadIdx.x))] = 0;\n').replace(RANK_BARRIER, moved)
        report = analyze(source)
        self.assertEqual(report['rank']['class'], 'unrecognized')
        self.assertEqual(report['expert']['class'], 'barrier-present')

    def test_shared_store_between_clear_and_increment(self):
        source = FIXTURE.replace(RANK_BARRIER, RANK_BARRIER + '    ((int*)buf_dyn_shmem)[(1024 + ((int)threadIdx.x))] = 7;\n')
        report = analyze(source)
        self.assertEqual(report['rank']['class'], 'unrecognized')
        self.assertIn('between', report['rank']['reason'])

    def test_probe_b_preprocessor_disabled_barrier(self):
        source = FIXTURE.replace(RANK_BARRIER, NO_BARRIER + '#if 0\n    __syncthreads();\n#endif\n')
        report = analyze(source)
        self.assertEqual(report['rank']['class'], 'unrecognized')
        self.assertEqual(report['expert']['class'], 'unrecognized')
        self.assertEqual(analyze(FIXTURE.replace('#pragma unroll', '#ifdef X\n#endif'))['rank']['class'], 'unrecognized')

    def test_commented_out_barrier_does_not_count(self):
        for wrapped in ('/* __syncthreads(); */', '// __syncthreads();'):
            source = FIXTURE.replace(RANK_BARRIER, NO_BARRIER + '    ' + wrapped + '\n')
            self.assertEqual(analyze(source)['rank']['class'], 'barrier-absent', wrapped)

    def test_unrecognized_source(self):
        self.assertEqual(analyze('int main() { return 0; }')['rank']['class'], 'unrecognized')
        no_increment = FIXTURE.replace(' + 1);', ' + 2);')
        self.assertEqual(analyze(no_increment)['rank']['class'], 'unrecognized')

    def test_source_cli(self):
        with mock.patch('builtins.print') as out:
            self.assertEqual(judge_mod['main'](['--source', str(HERE / 'fixtures/k22-e8-r2-k2-3c42cd52.cu')]), 0)
        self.assertEqual(json.loads(out.call_args[0][0])['rank']['class'], 'barrier-present')
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            judge_mod['main']([])


COMMIT = 'a' * 40


def write_bundle(folder, statuses, source=FIXTURE):
    batch = harness['request']()
    folder.mkdir(parents=True, exist_ok=True)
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
            data = source.encode()
            tensors = {
                'cuda_source': tensorfile.Tensor('uint8', (harness['SOURCE_CAPACITY'],), harness['encode_source'](source)),
                'meta': tensorfile.Tensor('int32', (6,), struct.pack('<6i', len(data), launch['num_topk'],
                                                                      launch['num_experts'], launch['num_ranks'], 256, 1)),
            }
            for name, tensor in tensors.items():
                tensorfile.write(test_dir / 'out' / f'{name}.tensor', tensor)
                meta['outputs'][f'out/{name}.tensor'] = tensor.sha256()
        (test_dir / 'meta.json').write_text(json.dumps(meta))
    (folder / 'manifest.json').write_text(json.dumps(manifest))


class JudgeTests(unittest.TestCase):
    def setUp(self):
        patches = [mock.patch.object(judge_mod['platform_facts'], 'require_platform', return_value={})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_all_present_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {})
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertTrue(report['passed'])
        self.assertTrue(all(r['class'] == 'barrier-present' for r in report['tests']))
        self.assertTrue(report['tests'][0]['same_kernel_as_3c42cd52'])

    def test_compile_failure_and_absent_barrier_fail_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {'k22/e64_r8_k8': 'compile_error', 'k22/e24_r3_k6': 'timeout'},
                         FIXTURE.replace(RANK_BARRIER, NO_BARRIER))
            report = judge_mod['judge'](Path(tmp), COMMIT)
        classes = {r['id']: r['class'] for r in report['tests']}
        self.assertFalse(report['passed'])
        self.assertEqual(classes['k22/e64_r8_k8'], 'compile-failed')
        self.assertEqual(classes['k22/e24_r3_k6'], 'unavailable')
        self.assertEqual(classes['k22/e8_r2_k2'], 'barrier-absent')
        self.assertFalse(report['tests'][0]['same_kernel_as_3c42cd52'])

    def test_malformed_bundles_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {})
            with self.assertRaises(judge_mod['BundleError']):
                judge_mod['judge'](Path(tmp), 'b' * 40)
            meta_path = Path(tmp) / 'k22/e8_r2_k2/out/meta.tensor'
            tensorfile.write(meta_path, tensorfile.Tensor('int32', (6,), struct.pack('<6i', 10, 9, 9, 9, 256, 1)))
            with self.assertRaises(judge_mod['BundleError']):
                judge_mod['judge'](Path(tmp), COMMIT)


if __name__ == '__main__':
    unittest.main()
