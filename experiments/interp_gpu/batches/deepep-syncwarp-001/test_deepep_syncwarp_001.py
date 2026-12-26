"""CPU self-tests for `deepep-syncwarp-001` (no GPU, torch or TileScale needed).

The CUDA sources here are synthetic, written in the shape of TileScale `9ba8a605` output.
"""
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
SENDER = '((((int)blockIdx.x) % 2) == 0)'


def synth(kernel, body=None, bounds=768):
    """A kernel in the shape of the generated code: one operand-free __syncwarp() per source site."""
    if body is None:
        sync = '    __syncwarp();\n'
        body = (f'  int token_idx = 0;\n  if {SENDER} {{\n'
                f'    if ((((((int)threadIdx.x) % 96) >> 5) == 0) && tl::tl_shuffle_elect<32>()) {{\n      x[0] = 1;\n    }}\n'
                f'{sync}    token_idx = (((int)blockIdx.x) >> 1);\n'
                f'    while (1) {{\n      if (!(((((int)blockIdx.x) >> 1) < num_tokens))) {{ break; }}\n  {sync}'
                f'      token_idx = (token_idx + 1);\n    }}\n  }} else {{\n'
                + (f'    if (((int)threadIdx.x) < 32) {{\n      x[1] = 2;\n    }} else {{\n  {sync}    }}\n'
                   if kernel == 28 else '    x[2] = 3;\n') + '  }\n')
    return (f'#include <tl_templates/cuda/common.h>\n\n'
            f'extern "C" __global__ void {NAMES[kernel]}(int* __restrict__ x, int num_tokens, int rank);\n'
            f'extern "C" __global__ void __launch_bounds__({bounds}, 1) {NAMES[kernel]}(int* __restrict__ x, int num_tokens, int rank) {{\n'
            f'{body}}}\n')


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

    def test_pins_agree_with_namedbar_batch(self):
        mine = json.loads((HERE / 'modules.json').read_text())
        other = json.loads((HERE.parent / 'deepep-namedbar-id-001/modules.json').read_text())
        self.assertEqual(mine['modules'], other['modules'])
        for rel, digest in mine['checkout_files'].items():
            if rel in other['checkout_files']:
                self.assertEqual(digest, other['checkout_files'][rel], rel)
        self.assertIn('src/op/builtin.cc', mine['checkout_files'])

    def test_sites_follow_the_source(self):
        for kernel, (module, _, sites) in harness['KERNELS'].items():
            lines = (ROOT / harness['SOURCES'][module][0]).read_text().split('\n')
            for site in sites:
                self.assertEqual(lines[int(site.split(':')[1]) - 1].strip(), 'T.sync_warp()', (kernel, site))

    def test_check_launch_refuses_drift(self):
        launch = dict(harness['request']()['tests'][0]['launch'])
        harness['check_launch'](launch)
        for change in ({'num_ranks': 3}, {'kernel': 27}, {'num_max_send_tokens': 7}, {'source_sha256': '0' * 64},
                       {'sync_warp_sites': ['DD:317']}, {'threads': 512}):
            with self.assertRaises(ValueError, msg=change):
                harness['check_launch'](dict(launch, **change))


class AnalyzeTests(unittest.TestCase):
    def test_uniform_calls_are_reported(self):
        report = analyze(synth(25))
        self.assertEqual(report['class'], 'reported', report['reasons'])
        self.assertEqual([c['site'] for c in report['calls']], ['DD:317', 'DD:339'])
        self.assertEqual((report['launch_bounds'], report['whole_warps'], report['findings']), (768, True, []))
        loop = report['calls'][1]['conditions']
        self.assertEqual([(d['kind'], d['class']) for d in loop],
                         [('if', 'warp-uniform'), ('loop', 'warp-uniform'), ('break', 'warp-uniform')])
        self.assertEqual(report['calls'][0]['ctas'], '0,2,4,6,8,10,12,14,16,18')

    def test_warp_split_else_is_uniform(self):
        report = analyze(synth(28), 28)
        self.assertEqual(report['class'], 'reported', report['reasons'])
        self.assertEqual(report['findings'], [])
        last = report['calls'][2]
        self.assertEqual((last['site'], last['ctas']), ('DC:348', '1,3,5,7,9,11,13,15,17,19'))
        self.assertEqual([d['class'] for d in last['conditions']], ['warp-uniform', 'warp-uniform'])

    def test_mask_argument_is_a_finding(self):
        report = analyze(synth(25).replace('__syncwarp();', '__syncwarp(0xffff);', 1))
        self.assertEqual(report['class'], 'reported')
        self.assertEqual(report['findings'], [{'finding': 'masked', 'line': report['calls'][0]['line'], 'arg': '0xffff'}])

    def test_count_mismatch_and_partial_warp(self):
        report = analyze(synth(26, bounds=720), 26)
        self.assertEqual({f['finding'] for f in report['findings']}, {'partial_warp'})
        report = analyze(synth(26).replace('  }\n}\n', '    __syncwarp();\n  }\n}\n'), 26)
        self.assertEqual(report['findings'], [{'finding': 'count_mismatch', 'calls': 3, 'sites': 2}])
        self.assertNotIn('site', report['calls'][0])

    def test_lane_dependent_conditions(self):
        guarded = '  if ((((int)threadIdx.x) & 31) < 8) {\n    __syncwarp();\n  }\n'
        report = analyze(synth(25, guarded + '  __syncwarp();\n'))
        self.assertEqual([(f['finding'], f['site'], f['how']) for f in report['findings']],
                         [('lane-dependent', 'DD:317', 'pattern')])
        evaluated = analyze(synth(25, '  if (((int)threadIdx.x) < 8) {\n    __syncwarp();\n  }\n  __syncwarp();\n'))
        self.assertEqual(evaluated['findings'][0]['how'], 'evaluated: differs within warp 0 of CTA 0')
        local = analyze(synth(25, '  int lane = (((int)threadIdx.x) % 32);\n  int t = lane;\n'
                                  '  while (t < 4) {\n    __syncwarp();\n    t = (t + 1);\n  }\n  __syncwarp();\n'))
        self.assertEqual([(f['kind'], f['how']) for f in local['findings']], [('loop', 'pattern')])
        elect = analyze(synth(25, '  while (1) {\n    if (tl::tl_shuffle_elect<32>()) { break; }\n    __syncwarp();\n  }\n'
                                  '  __syncwarp();\n'))
        self.assertEqual([f['kind'] for f in elect['findings']], ['break'])

    def test_not_evaluated_is_a_finding(self):
        report = analyze(synth(25, '  if (x[((int)threadIdx.x) >> 5] == 0) {\n    __syncwarp();\n  }\n  __syncwarp();\n'))
        self.assertEqual((report['class'], report['not_evaluated']), ('reported', 1))
        self.assertEqual([f['finding'] for f in report['findings']], ['not-evaluated'])
        # pre-review m2: a loop bound that reads threadIdx.x >> 4 (not a warp index) is never silently passed
        bound = '  for (int i = 0; i < ((n - (((int)threadIdx.x) >> 4)) / 3); ++i) {\n    __syncwarp();\n  }\n'
        m2 = analyze(synth(25, '  int n = x[0];\n  n = (n + 1);\n' + bound + '  __syncwarp();\n'))
        self.assertEqual([f['finding'] for f in m2['findings']], ['not-evaluated'])

    def test_warp_index_and_const_loads_are_uniform(self):
        body = ('  int n = c[((((int64_t)((int)threadIdx.x)) >> (int64_t)5) + (((int)blockIdx.x) >> 1))];\n'
                '  if ((0 < ((n - (((int)threadIdx.x) >> 5)) / 3))) {\n    __syncwarp();\n  }\n  __syncwarp();\n')
        source = synth(25, body).replace('(int* __restrict__ x, int num_tokens', '(const int* __restrict__ c, int* __restrict__ x, int num_tokens')
        report = analyze(source)
        self.assertEqual((report['class'], report['findings'], report['not_evaluated']), ('reported', [], 0))
        written = analyze(synth(25, body.replace('c[', 'x[')))
        self.assertEqual([f['finding'] for f in written['findings']], ['not-evaluated'])
        # a loop counter has two writes, so a loop bound that names it is read by hand
        counted = analyze(source.replace('if ((0 < ', 'for (int i = 0; (i < ').replace('3))) {', '3)); ++i) {'))
        self.assertEqual([f['finding'] for f in counted['findings']], ['not-evaluated'])

    def _const_case(self, cond, prelude=''):
        source = synth(25, f'{prelude}  if ({cond}) {{\n    __syncwarp();\n  }}\n  __syncwarp();\n').replace(
            '(int* __restrict__ x, int num_tokens', '(const int* __restrict__ c, int* __restrict__ x, int num_tokens')
        return [d['class'] for d in analyze(source)['calls'][0]['conditions']]

    def test_warp_index_must_be_a_whole_operand(self):
        # delta review mC: `16 + T >> 5` is `(16 + T) >> 5`, lane-dependent; only `(T >> 5)` as a whole operand counts
        self.assertEqual(self._const_case('((c[0] + (((int)threadIdx.x) >> 5)) > 1)'), ['warp-uniform'])
        self.assertEqual(self._const_case('((c[0] + 16 + ((int)threadIdx.x) >> 5) > 1)'), ['not evaluated'])
        self.assertEqual(self._const_case('(c[0] < ((int)threadIdx.x) >> 5 - 4)'), ['not evaluated'])

    def test_non_const_pointer_or_array_is_not_evaluated(self):
        # delta review mF: a dereference through a non-const pointer argument
        self.assertEqual(self._const_case('((c[0] + *(x + (((int)threadIdx.x) >> 5))) > 0)'), ['not evaluated'])
        self.assertEqual(self._const_case('((c[0] + s[(((int)threadIdx.x) >> 5)]) > 0)',
                                          '  __shared__ int s[24];\n'), ['not evaluated'])

    def test_rewritten_or_guarded_local_is_not_evaluated(self):
        # delta review mI: a local written under a lane-dependent guard
        prelude = '  int vv = 0;\n  if ((((int)threadIdx.x) & 1)) {\n    vv = 1;\n  }\n'
        self.assertEqual(self._const_case('((c[0] + vv) == 0)', prelude), ['not evaluated'])
        self.assertEqual(self._const_case('((c[0] + vv) == 0)', '  int vv = (((int)blockIdx.x) >> 1);\n'), ['warp-uniform'])

    def test_call_output_or_aliased_local_is_not_evaluated(self):
        # delta review mJ: a local written only through the output operand of tl::ld
        ld = '  int zz = 0;\n  tl::ld<Semantic::WEAK, Scope::GPU, true, false>((&(x[((int)threadIdx.x)])), zz);\n'
        self.assertEqual(self._const_case('((c[0] + zz) > 0)', ld), ['not evaluated'])
        # delta review mL: a local written through a pointer alias under a lane-dependent guard
        alias = '  int cc = 0;\n  int* pc = &cc;\n  if ((((int)threadIdx.x) & 1)) {\n    *pc = 1;\n  }\n'
        self.assertEqual(self._const_case('((c[0] + cc) == 0)', alias), ['not evaluated'])
        # min / max do not write their operands
        self.assertEqual(self._const_case('((c[0] + min(vv, 4)) == 0)', '  int vv = (((int)blockIdx.x) >> 1);\n'),
                         ['warp-uniform'])

    def test_early_exit_is_unrecognized(self):
        # pre-review m3: a lane-dependent early return before the calls
        exit_ = analyze(synth(28).replace('  int token_idx = 0;\n', '  int token_idx = 0;\n  if (((((int)threadIdx.x) >> 4) & 1)) { return; }\n'), 28)
        self.assertEqual(exit_['class'], 'unrecognized')
        self.assertIn('return or goto', ' '.join(exit_['reasons']))
        self.assertEqual(analyze(synth(25).replace('x[2] = 3;', 'goto done;'))['class'], 'unrecognized')

    def test_unrecognized_sources(self):
        self.assertEqual(analyze(synth(25).replace(NAMES[25], 'other_kernel'))['class'], 'unrecognized')
        outside = analyze('__device__ void f() { __syncwarp(); }\n' + synth(25))
        self.assertIn('outside the kernel body', ' '.join(outside['reasons']))
        inline = analyze(synth(25).replace('x[2] = 3;', 'asm volatile("bar.warp.sync 0xffffffff;");'))
        self.assertEqual(inline['class'], 'unrecognized')
        nobounds = analyze(synth(25).replace('__launch_bounds__(768, 1) ', ''))
        self.assertEqual(nobounds['class'], 'unrecognized')
        pp = analyze(synth(25).replace('  int token_idx = 0;\n', '#if 1\n  int token_idx = 0;\n#endif\n'))
        self.assertEqual(pp['class'], 'unrecognized')

    def test_pinned_namedbar_judge(self):
        path = HERE / 'judge.py'
        text = path.read_text().replace(judge_mod['NAMEDBAR_JUDGE_SHA256'], '0' * 64)
        with self.assertRaises(ImportError):
            exec(compile(text, str(path), 'exec'), {'__file__': str(path), '__name__': 'syncwarp_judge_drift'})

    def test_source_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'k28.cu'
            path.write_text(synth(28))
            with mock.patch('builtins.print') as out:
                self.assertEqual(judge_mod['main'](['--source', str(path), '--kernel', '28']), 0)
        self.assertEqual(len(json.loads(out.call_args[0][0])['calls']), 3)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            judge_mod['main']([])


COMMIT = 'a' * 40


def write_bundle(folder, statuses, mask=False):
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
            source = synth(launch['kernel'])
            if mask:
                source = source.replace('__syncwarp();', '__syncwarp(1);', 1)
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
        patch = mock.patch.object(judge_mod['nb'].platform_facts, 'require_platform', return_value={})
        patch.start()
        self.addCleanup(patch.stop)

    def test_all_reported_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {})
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertTrue(report['passed'])
        self.assertEqual(report['findings'], [])
        self.assertEqual({r['id']: len(r['calls']) for r in report['tests']}['k28/r4'], 3)

    def test_mask_is_a_finding_not_a_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), {}, mask=True)
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertTrue(report['passed'])
        self.assertEqual({f['finding'] for f in report['findings']}, {'masked'})
        self.assertEqual(len(report['findings']), 12)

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
