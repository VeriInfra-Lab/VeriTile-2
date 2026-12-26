"""CPU self-tests for `deepep-namedbar-id-001` (no GPU, torch or TileScale needed).

The CUDA sources here are synthetic, written in the shape of TileScale `9ba8a605` output; no real
generated K25, K26 or K28 source exists yet.
"""
import ast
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
NAMES = judge_mod['KERNEL_NAMES']
EXTRA = '    // extra\n'


def synth(kernel, ranks=8, extra=''):
    """A kernel in the shape of the generated code: one rank-numbered barrier per source site."""
    per_rank = 768 // ranks
    if kernel == 28:
        body = (f'  if ((((int)blockIdx.x) % 2) == 0) {{\n'
                f'    tl::__sync_thread_partial((((((int)blockIdx.x) >> 1) + (((int)threadIdx.x) >> 5)) % {ranks}), {per_rank});\n'
                f'  }} else {{\n    __syncthreads();\n  }}\n')
    else:
        body = (f'  int responsible_rank = (((int)threadIdx.x) / {per_rank});\n'
                f'  if ((((int)blockIdx.x) % 2) == 0) {{\n'
                f'    tl::__sync_thread_partial(responsible_rank, {per_rank});\n'
                f'  }} else {{\n    __syncthreads();\n'
                f'    tl::__sync_thread_partial((((int)threadIdx.x) / {per_rank}), {per_rank});\n'
                f'    for (int i = 0; i < 4; ++i) {{\n      tl::__sync_thread_partial(responsible_rank, {per_rank});\n    }}\n  }}\n')
    return (f'#include <tl_templates/cuda/common.h>\n#include <tl_templates/cuda/reduce.h>\n\n'
            f'extern "C" __global__ void {NAMES[kernel]}(int rank, int* __restrict__ x);\n'
            f'extern "C" __global__ void __launch_bounds__(768, 1) {NAMES[kernel]}(int rank, int* __restrict__ x) {{\n'
            f'{body}{EXTRA}{extra}}}\n')


def analyze(source, kernel=25):
    return judge_mod['analyze'](source, kernel)


class RequestTests(unittest.TestCase):
    def test_batch_json_matches_request(self):
        self.assertEqual(json.loads((HERE / 'batch.json').read_text()), harness['request']())

    def test_requires_and_tests(self):
        batch = harness['request']()
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 1, 'nodes': 1, 'env': 'tilescale-deepep',
                                             'free_memory_per_gpu_gib': 1})
        self.assertEqual(len(batch['tests']), 12)
        self.assertEqual({t['launch']['num_ranks'] for t in batch['tests']}, {2, 4, 8})
        run.load_batch(HERE)

    def test_pins_agree_with_earlier_batches(self):
        mine = json.loads((HERE / 'modules.json').read_text())
        k22 = json.loads((HERE.parent / 'deepep-k22-clear-barrier-001/modules.json').read_text())
        self.assertEqual(mine['modules'], k22['modules'])
        original = json.loads((ROOT / 'experiments/interp_gpu/deepep_v1/source-sha256.json').read_text())['original']
        for name in ('deepep_utils.py', 'intranode/dispatch.py', 'intranode/combine.py'):
            self.assertEqual(mine['checkout_files'][f"{harness['PORT_REL']}/{name}"], original[name], name)

    def test_check_launch_refuses_drift(self):
        launch = dict(harness['request']()['tests'][0]['launch'])
        harness['check_launch'](launch)
        for change in ({'num_ranks': 3}, {'kernel': 27}, {'num_max_send_tokens': 7}, {'source_sha256': '0' * 64},
                       {'rank_sites': ['DD:410']}):
            with self.assertRaises(ValueError, msg=change):
                harness['check_launch'](dict(launch, **change))

    def test_factory_args_follow_the_host_calls(self):
        tests = {t['id']: t['launch'] for t in harness['request']()['tests']}
        self.assertEqual(harness['factory_args'](tests['k25/r8']), (8, 6, 256, 64, 8, 64, 20, 'bfloat16'))
        self.assertEqual(harness['factory_args'](tests['k26/r2']), (2, 40, 24, 256, 64, 20, 'bfloat16'))
        self.assertEqual(harness['factory_args'](tests['k28/r4']), (4, 9, 256, 64, 4, 20, 'bfloat16'))

    def test_tampered_source_is_refused(self):
        with mock.patch.dict(harness, SOURCES=dict(harness['SOURCES'], dispatch=(
                harness['SOURCES']['dispatch'][0], harness['SOURCES']['dispatch'][1], '0' * 64))):
            with self.assertRaises(ValueError):
                harness['request']()

    def test_encode_source_pads_and_bounds(self):
        data = harness['encode_source']('abc')
        self.assertEqual(len(data), harness['SOURCE_CAPACITY'])
        self.assertEqual(data[:4], b'abc\0')
        with self.assertRaises(ValueError):
            harness['encode_source']('x' * (harness['SOURCE_CAPACITY'] + 1))


class AnalyzeTests(unittest.TestCase):
    def test_rank_ids_and_sites(self):
        report = analyze(synth(25))
        self.assertEqual(report['class'], 'reported', report['reasons'])
        self.assertEqual(report['rank_numbered_ids'], list(range(8)))
        self.assertEqual([b['site'] for b in report['barriers'] if b['kind'] == 'rank-numbered'],
                         ['DD:410', 'DD:461', 'DD:509'])
        self.assertEqual(report['collisions'], [])
        self.assertEqual([(i['line'], i['shared_ctas']) for i in report['id0_with_ordinary']],
                         [(10, '1,3,5,7,9,11,13,15,17,19')])
        self.assertEqual({b['kind']: b['count'] for b in report['barriers']},
                         {'rank-numbered': '96', 'ordinary': 'all threads of the CTA'})
        self.assertEqual(report['barriers'][0]['ctas'], '0,2,4,6,8,10,12,14,16,18')
        self.assertEqual(analyze(synth(26, ranks=2), 26)['rank_numbered_ids'], [0, 1])

    def test_combine_shift_expression(self):
        report = analyze(synth(28, ranks=4), 28)
        self.assertEqual(report['class'], 'reported', report['reasons'])
        self.assertEqual(report['rank_numbered_ids'], [0, 1, 2, 3])
        self.assertEqual(report['barriers'][0]['site'], 'DC:216')
        self.assertEqual(report['barriers'][0]['count'], '192')
        # DC:216 runs in sender CTAs (even blockIdx.x), the plain barrier in receiver CTAs: not the same CTA.
        self.assertEqual(report['id0_with_ordinary'], [])
        self.assertEqual([(i['id'], i['kind'], i['shared_ctas']) for i in report['same_id_other_ctas']],
                         [(0, 'ordinary', '')])
        self.assertEqual(report['barriers'][0]['ids_by_cta']['0,2,4,6,8,10,12,14,16,18'], [0, 1, 2, 3])

    def test_hopper_reduce_collides_at_ids_1_and_2(self):
        report = analyze(synth(25, extra='  x[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, 768>::run_hopper(x[0], red_buf);\n'))
        self.assertEqual(report['class'], 'reported')
        self.assertEqual([c['id'] for c in report['collisions']], [1, 2])
        self.assertEqual(report['collisions'][0]['rank_sites'], ['DD:410', 'DD:461', 'DD:509'])
        narrow = analyze(synth(25, extra='  x[0] = tl::AllReduce<tl::SumOp, 32, 1, 0, 768>::run_hopper(x[0], red_buf);\n'))
        self.assertEqual(narrow['collisions'], [])
        plain = analyze(synth(25, extra='  x[0] = tl::AllReduce<tl::SumOp, 128, 1, 0>::run(x[0], red_buf);\n'))
        self.assertEqual([c['id'] for c in plain['collisions']], [0])

    def test_compiler_partial_and_inline_ids(self):
        partial = '  tl::__sync_thread_partial(3, 128);\n'
        self.assertEqual([c['id'] for c in analyze(synth(25, extra=partial))['collisions']], [3])
        self.assertEqual(analyze(synth(25, ranks=2, extra=partial))['collisions'], [])
        inline = analyze(synth(25, extra='  asm volatile("bar.sync 2, 128;" ::: "memory");\n'))
        self.assertEqual([(c['id'], c['kind'], c['count']) for c in inline['collisions']], [(2, 'inline', '128')])
        cutlass = analyze(synth(25, extra='  cutlass::arch::NamedBarrier::sync(256, 1);\n'))
        self.assertEqual([c['id'] for c in cutlass['collisions']], [1])

    def test_collision_needs_the_same_cta(self):
        receiver_only = synth(28).replace('    __syncthreads();\n', '    __syncthreads();\n    tl::__sync_thread_partial(3, 128);\n')
        report = analyze(receiver_only, 28)
        self.assertEqual(report['collisions'], [])
        self.assertEqual([(i['id'], i['kind']) for i in report['same_id_other_ctas']], [(0, 'ordinary'), (3, 'compiler-partial')])

    def test_guards_else_if_and_thread_conditions(self):
        extra = ('  if ((((int)blockIdx.x) < 4)) {\n    x[0] = 1;\n  } else if (((int)blockIdx.x) < 8) {\n'
                 '    tl::__sync_thread_partial(4, 96);\n  } else {\n    tl::__sync_thread_partial(5, 96);\n  }\n'
                 '  if (((int)threadIdx.x) < 32 && !(((int)blockIdx.x) == 9)) {\n    tl::__sync_thread_partial(6, 32);\n  }\n')
        ctas = {b['stmt']: b['ctas'] for b in analyze(synth(25, extra=extra))['barriers']}
        self.assertEqual(ctas['tl::__sync_thread_partial(4, 96)'], '4-7')
        self.assertEqual(ctas['tl::__sync_thread_partial(5, 96)'], '8-19')
        self.assertEqual(ctas['tl::__sync_thread_partial(6, 32)'], '0-19')  # a thread condition restricts no CTA

    def test_lines_point_into_the_source(self):
        source = synth(25, extra='  tl::__sync_thread_partial(3, 128);\n')
        report = analyze(source)
        lines = source.split('\n')
        for barrier in report['barriers']:
            self.assertIn(barrier['stmt'].split('(')[0].strip(), lines[barrier['line'] - 1], barrier)

    def test_unrecognized_cases(self):
        cases = {
            'id not evaluated': synth(25).replace('tl::__sync_thread_partial(responsible_rank, 96);\n  } else',
                                                  'tl::__sync_thread_partial(rank, 96);\n  } else'),
            'source sites': synth(25).replace('    tl::__sync_thread_partial((((int)threadIdx.x) / 96), 96);\n', ''),
            'not a literal': synth(25, extra='  asm volatile("bar.sync %0, %1;" : : "r"(1), "r"(128));\n'),
            'not matched': synth(25, extra='  tl::named_barrier_helper(x);  // NamedBarrier\n  NamedBarrier_sync(x);\n'),
            'outside the kernel': synth(25) + '__device__ void f() { __syncthreads(); }\n',
            'preprocessor': synth(25, extra='#if 0\n  tl::__sync_thread_partial(1, 128);\n#endif\n'),
            'not found': synth(26),
        }
        for reason, source in cases.items():
            report = analyze(source)
            self.assertEqual(report['class'], 'unrecognized', reason)
            self.assertIn(reason, report.get('reason', '') + ' '.join(report.get('reasons', [])), reason)

    def test_commented_out_barrier_does_not_count(self):
        for wrapped in ('/* tl::__sync_thread_partial(1, 128); */', '// tl::__sync_thread_partial(1, 128);'):
            report = analyze(synth(25, extra='  ' + wrapped + '\n'))
            self.assertEqual((report['class'], report['collisions']), ('reported', []), wrapped)

    def test_reassigned_local_is_not_resolved(self):
        source = synth(25).replace(EXTRA, EXTRA + '  responsible_rank = 5;\n')
        self.assertEqual(analyze(source)['class'], 'unrecognized')

    def test_updated_local_is_evaluated(self):
        # the #2920 review probes: true ids [1, 2] (not [0, 1] for += and ++, not [3, 4] for -=)
        for step, base in (('r += 1;', 0), ('r++;', 0), ('++r;', 0), ('r -= 1;', 2), ('r--;', 2), ('--r;', 2)):
            source = (f'extern "C" __global__ void __launch_bounds__(768) {NAMES[25]}(int* __restrict__ x) {{\n'
                      f'  int r = ((((int)threadIdx.x) / 384) + {base});\n  {step}\n'
                      + '  tl::__sync_thread_partial(r, 384);\n' * 3 + '}\n')
            report = analyze(source)
            self.assertEqual((report['class'], report['rank_numbered_ids']), ('reported', [1, 2]), step)
            unknown = analyze(source.replace(step, 'r *= 2;'))
            self.assertEqual(unknown['class'], 'unrecognized', step)
            self.assertIn('id not evaluated', ' '.join(unknown['reasons']))

    def test_c_division_truncates(self):
        def value(expr):
            return judge_mod['c_eval'](judge_mod['parse_c'](expr), lambda n: 0)
        self.assertEqual(value('(-7) / 2'), -3)
        self.assertEqual(value('(-7) % 2'), -1)
        self.assertEqual(value('((int)7) >> 1'), 3)
        self.assertEqual(value('max(3, 9LL)'), 9)
        with self.assertRaises(judge_mod['Unresolved']):
            value('1 ? 2 : 3')
        self.assertIsInstance(judge_mod['parse_c']('1 + 2'), ast.Expression)

    def test_source_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'k28.cu'
            path.write_text(synth(28))
            with mock.patch('builtins.print') as out:
                self.assertEqual(judge_mod['main'](['--source', str(path), '--kernel', '28']), 0)
        self.assertEqual(json.loads(out.call_args[0][0])['rank_numbered_ids'], list(range(8)))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            judge_mod['main']([])


COMMIT = 'a' * 40


def write_bundle(folder, statuses, extra=''):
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
            source = synth(launch['kernel'], launch['num_ranks'], extra)
            words = [len(source.encode())] + [launch[k] for k in ('kernel', 'num_ranks', 'hidden', 'num_topk',
                                                                  'num_experts', 'num_tokens')] + [1]
            tensors = {
                'cuda_source': tensorfile.Tensor('uint8', (harness['SOURCE_CAPACITY'],), harness['encode_source'](source)),
                'meta': tensorfile.Tensor('int32', (8,), struct.pack('<8i', *words)),
            }
            for name, tensor in tensors.items():
                tensorfile.write(test_dir / 'out' / f'{name}.tensor', tensor)
                meta['outputs'][f'out/{name}.tensor'] = tensor.sha256()
        (test_dir / 'meta.json').write_text(json.dumps(meta))
    (folder / 'manifest.json').write_text(json.dumps(manifest))


class JudgeTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(judge_mod['platform_facts'], 'require_platform', return_value={})
        patch.start()
        self.addCleanup(patch.stop)

    def test_all_reported_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {})
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertTrue(report['passed'])
        self.assertEqual((report['collisions'], report['ids_1_2_collision']), ([], False))
        ids = {r['id']: r['rank_numbered_ids'] for r in report['tests']}
        self.assertEqual(ids['k25/r2'], [0, 1])
        self.assertEqual(ids['k28/r4'], [0, 1, 2, 3])

    def test_collision_is_a_finding_not_a_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {}, '  x[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, 768>::run_hopper(x[0], red_buf);\n')
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertTrue(report['passed'])
        self.assertTrue(report['ids_1_2_collision'])
        self.assertEqual({(c['test'], c['id']) for c in report['collisions'] if c['test'] == 'k25/r2'}, {('k25/r2', 1)})

    def test_compile_failure_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {'k26/r4': 'compile_error', 'k28/r8': 'timeout'})
            report = judge_mod['judge'](Path(tmp), COMMIT)
        classes = {r['id']: r['class'] for r in report['tests']}
        self.assertFalse(report['passed'])
        self.assertEqual((classes['k26/r4'], classes['k28/r8']), ('compile-failed', 'unavailable'))

    def test_malformed_bundles_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {})
            with self.assertRaises(judge_mod['BundleError']):
                judge_mod['judge'](Path(tmp), 'b' * 40)
            meta_path = Path(tmp) / 'k25/r2/out/meta.tensor'
            tensorfile.write(meta_path, tensorfile.Tensor('int32', (8,), struct.pack('<8i', 10, 25, 9, 9, 9, 9, 9, 1)))
            with self.assertRaises(judge_mod['BundleError']):
                judge_mod['judge'](Path(tmp), COMMIT)


if __name__ == '__main__':
    unittest.main()
