"""CPU self-tests for `tilescale-ddp-allreduce-compile-001` (no GPU, torch, or TileScale needed)."""
import contextlib
import copy
from hashlib import sha256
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

COMMIT = 'a' * 40


def make_one_shot_cuda(grid_x, threads=256, *, use_tl_api=False, op='add', add_unexpected_st=False, drop_result=False):
    reduce_stmt = (
        f'  tl::multimem_ld_reduce(mcast_buf + bx * 512, acc, tl::MultimemReduceOp::{op.upper()});'
        if use_tl_api
        else f'  asm volatile("multimem.ld_reduce.relaxed.sys.global.{op}.v4.bf16x2 {{%0,%1,%2,%3}}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(mcast_buf + bx * 512));'
    )
    st_stmt = (
        '  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" :: "l"(mcast_buf + bx * 512), "r"(r0), "r"(r1), "r"(r2), "r"(r3));'
        if add_unexpected_st
        else ''
    )
    params = 'bfloat16_t* __restrict__ mcast_buf' if drop_result else 'bfloat16_t* __restrict__ mcast_buf, bfloat16_t* __restrict__ result'
    write_stmt = '  mcast_buf[bx * 512 + tx] = acc[0];' if drop_result else '  result[bx * 512 + tx] = acc[0];'
    return (
        f'extern "C" __global__ void __launch_bounds__({threads}, 1) main_kernel({params}) {{\n'
        f'  int bx = (int)blockIdx.x;\n'
        f'  int tx = (int)threadIdx.x;\n'
        f'{reduce_stmt}\n'
        f'{st_stmt}\n'
        f'{write_stmt}\n'
        f'}}\n'
        f'extern "C" int call(void* a, void* b) {{\n'
        f'  main_kernel<<<dim3({grid_x}, 1, 1), dim3({threads}, 1, 1)>>>((bfloat16_t*)a, (bfloat16_t*)b);\n'
        f'  return 0;\n'
        f'}}\n'
    )


def make_two_shot_cuda(W, N, grid_x, threads=256, *, use_tl_api=False, op='add', drop_st=False, drop_rank=False, wrong_stride=False):
    n_per_rank = N // W
    stride = N if wrong_stride else n_per_rank
    offset_stmt = (
        '  int offset = bx * 512;'
        if drop_rank
        else f'  int local_rank = tl::get_rank();\n  int offset = local_rank * {stride} + bx * 512;'
    )
    reduce_stmt = (
        f'  tl::multimem_ld_reduce(mcast_buf + offset, acc, tl::MultimemReduceOp::{op.upper()});'
        if use_tl_api
        else f'  asm volatile("multimem.ld_reduce.relaxed.sys.global.{op}.v4.bf16x2 {{%0,%1,%2,%3}}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(mcast_buf + offset));'
    )
    if drop_st:
        st_stmt = '  mcast_buf[offset + tx] = acc[0];'
    elif use_tl_api:
        st_stmt = '  tl::multimem_st(acc, mcast_buf + offset);'
    else:
        st_stmt = '  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" :: "l"(mcast_buf + offset), "r"(r0), "r"(r1), "r"(r2), "r"(r3));'
    return (
        f'extern "C" __global__ void __launch_bounds__({threads}, 1) main_kernel(bfloat16_t* __restrict__ mcast_buf) {{\n'
        f'  int bx = (int)blockIdx.x;\n'
        f'  int tx = (int)threadIdx.x;\n'
        f'{offset_stmt}\n'
        f'{reduce_stmt}\n'
        f'{st_stmt}\n'
        f'}}\n'
        f'extern "C" int call(void* a) {{\n'
        f'  main_kernel<<<dim3({grid_x}, 1, 1), dim3({threads}, 1, 1)>>>((bfloat16_t*)a);\n'
        f'  return 0;\n'
        f'}}\n'
    )


def valid_platform_record():
    return {
        'devices': [0],
        'cudaDevP2PAttrNativeAtomicSupported': {},
        'nvlink': {},
        'nvshmem_transport': None,
    }


def write_bundle(
    folder,
    *,
    statuses=None,
    sources=None,
    meta_overrides=None,
    source_bytes_overrides=None,
    include_platform=True,
    request_commit=COMMIT,
    use_tl_api=False,
):
    statuses = statuses or {}
    sources = sources or {}
    meta_overrides = meta_overrides or {}
    source_bytes_overrides = source_bytes_overrides or {}

    batch = harness['request']()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'DONE').write_text('', encoding='utf-8')
    (folder / 'env.json').write_text(
        json.dumps({'gpus': [{'name': 'H800', 'sm': 90}], 'nodes': 1, 'versions': {'tilelang': '0.0.2+git71e71457'}}),
        encoding='utf-8',
    )
    manifest = {
        'batch_id': batch['batch_id'],
        'protocol': 1,
        'mode': 'compare',
        'request_commit': request_commit,
        'env_mismatch': [],
        'limits_exceeded': [],
        'tests': {},
    }
    for test in batch['tests']:
        tid = test['id']
        launch = test['launch']
        status = statuses.get(tid, 'ok')
        manifest['tests'][tid] = status
        test_dir = folder / tid
        (test_dir / 'out').mkdir(parents=True, exist_ok=True)
        meta = {'status': status, 'outputs': {}}
        if include_platform:
            meta['platform'] = valid_platform_record()
        if status == 'ok':
            if tid in sources:
                src = sources[tid]
            elif launch['strategy'] == 'one_shot':
                src = make_one_shot_cuda(launch['expected_grid_x'], launch['threads'], use_tl_api=use_tl_api)
            else:
                src = make_two_shot_cuda(
                    launch['W'], launch['N'], launch['expected_grid_x'], launch['threads'], use_tl_api=use_tl_api
                )
            payload, src_len, trunc = harness['encode_source'](src)
            if tid in source_bytes_overrides:
                payload = source_bytes_overrides[tid](payload, src_len)
            words = [
                0,
                src_len,
                trunc,
                launch['W'],
                launch['N'],
                launch['block_N'],
                launch['threads'],
                launch['expected_grid_x'],
            ]
            if tid in meta_overrides:
                words = list(meta_overrides[tid](words))
            tensors = {
                'cuda_source': tensorfile.Tensor('uint8', (harness['SOURCE_CAPACITY'],), payload),
                'meta': tensorfile.Tensor('int32', (8,), struct.pack('<8i', *words)),
            }
            for name, tensor in tensors.items():
                tensorfile.write(test_dir / 'out' / f'{name}.tensor', tensor)
                meta['outputs'][f'out/{name}.tensor'] = tensor.sha256()
        (test_dir / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')


class RequestSchemaTests(unittest.TestCase):
    def test_batch_json_matches_request_and_loads_via_gpurun(self):
        disk = json.loads((HERE / 'batch.json').read_text(encoding='utf-8'))
        self.assertEqual(disk, harness['request']())
        loaded = run.load_batch(HERE)
        self.assertEqual(loaded['batch_id'], 'tilescale-ddp-allreduce-compile-001')
        self.assertEqual(loaded['protocol'], 1)
        self.assertEqual(loaded['mode'], 'compare')
        self.assertEqual(
            loaded['requires'],
            {'sm': 90, 'gpus': 1, 'nodes': 1, 'env': 'tilescale', 'free_memory_per_gpu_gib': 1},
        )
        self.assertEqual(
            [t['id'] for t in loaded['tests']],
            [
                'one_shot/w2_n4096_b512_bf16',
                'one_shot/w2_n4096_b512_fp32',
                'one_shot/w4_n8192_b512_bf16',
                'two_shot/w2_n4096_b512_bf16',
                'two_shot/w2_n4096_b512_fp32',
                'two_shot/w4_n8192_b512_bf16',
            ],
        )
        for test in loaded['tests']:
            self.assertEqual(test['reference'], {'kind': 'none'})
            self.assertEqual(test['inputs'], [])
            self.assertEqual(test['outputs'][0]['sentinel'], '0xad')
            self.assertEqual(test['outputs'][1]['sentinel'], '0x80000000')
            self.assertEqual(test['outputs'][1]['shape'], [8])

    def test_modules_json_and_source_pins(self):
        mod_sha = sha256((HERE / 'modules.json').read_bytes()).hexdigest()
        src_sha = sha256((ROOT / harness['SOURCE_REL']).read_bytes()).hexdigest()
        self.assertEqual(src_sha, harness['SOURCE_SHA256'])
        for test in harness['request']()['tests']:
            self.assertEqual(test['launch']['modules_sha256'], mod_sha)
            self.assertEqual(test['launch']['source_sha256'], harness['SOURCE_SHA256'])
            self.assertEqual(test['launch']['tilescale_commit'], harness['TILESCALE_COMMIT'])

    def test_check_launch_and_encode_source(self):
        launch = dict(harness['request']()['tests'][0]['launch'])
        harness['check_launch'](launch)
        with self.assertRaises(ValueError):
            harness['check_launch'](dict(launch, expected_grid_x=4))
        with self.assertRaises(ValueError):
            harness['check_launch'](dict(launch, source_sha256='0' * 64))
        with self.assertRaises(ValueError):
            harness['check_launch'](dict(launch, modules_sha256='0' * 64))
        with self.assertRaises(ValueError):
            harness['check_launch'](dict(launch, threads=128))
        with mock.patch.dict(harness, SOURCE_SHA256='0' * 64), self.assertRaises(ValueError):
            harness['verify_source_file']()

        padded, nbytes, trunc = harness['encode_source']('hello')
        self.assertEqual((len(padded), nbytes, trunc), (65536, 5, 0))
        self.assertEqual(padded[:6], b'hello\0')
        over, over_nbytes, over_trunc = harness['encode_source']('x' * 70000)
        self.assertEqual((len(over), over_nbytes, over_trunc), (65536, 70000, 1))


class JudgeTests(unittest.TestCase):
    def test_valid_ptx_bundle_passes_with_real_platform_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp))
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertTrue(report['passed'], report)
        self.assertEqual(len(report['tests']), 6)
        self.assertTrue(all(r['passed'] and r['class'] == 'compile-pass' for r in report['tests']))
        self.assertIn('OneShotPost', report['evidence_scope'])
        self.assertIn('TwoShotPost', report['evidence_scope'])
        self.assertIn('does not establish runtime execution', report['evidence_scope'])

    def test_valid_tl_api_bundle_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), use_tl_api=True)
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertTrue(report['passed'], report)

    def test_missing_platform_evidence_rejected_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), include_platform=False)
            with self.assertRaisesRegex(judge_mod['BundleError'], 'DL-03 platform'):
                judge_mod['judge'](Path(tmp), COMMIT)
            with contextlib.redirect_stderr(io.StringIO()):
                rc = judge_mod['main']([tmp, '--request-commit', COMMIT])
            self.assertEqual(rc, 2)

    def test_nonzero_compile_status_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                meta_overrides={'one_shot/w2_n4096_b512_bf16': lambda w: [1, *w[1:]]},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row = next(r for r in report['tests'] if r['id'] == 'one_shot/w2_n4096_b512_bf16')
        self.assertFalse(row['passed'])
        self.assertEqual(row['class'], 'compile-status-nonzero')
        self.assertIn('compile-status-nonzero:1', row['failures'])

    def test_truncated_flag_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                meta_overrides={'two_shot/w2_n4096_b512_bf16': lambda w: [w[0], w[1], 1, *w[3:]]},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row = next(r for r in report['tests'] if r['id'] == 'two_shot/w2_n4096_b512_bf16')
        self.assertFalse(row['passed'])
        self.assertEqual(row['class'], 'source-truncated')
        self.assertTrue(any(f.startswith('source-truncated:') for f in row['failures']))

    def test_cuda_source_sentinel_leakage_fails(self):
        def leak_sentinel(payload, src_len):
            buf = bytearray(payload)
            buf[src_len + 10] = 0xAD
            return bytes(buf)

        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp), source_bytes_overrides={'one_shot/w2_n4096_b512_fp32': leak_sentinel})
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row = next(r for r in report['tests'] if r['id'] == 'one_shot/w2_n4096_b512_fp32')
        self.assertFalse(row['passed'])
        self.assertEqual(row['class'], 'sentinel-residue')
        self.assertIn('sentinel-residue', row['failures'])

    def test_meta_sentinel_leakage_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                meta_overrides={'one_shot/w4_n8192_b512_bf16': lambda w: [*w[:7], -2147483648]},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row = next(r for r in report['tests'] if r['id'] == 'one_shot/w4_n8192_b512_bf16')
        self.assertFalse(row['passed'])
        self.assertIn('meta-sentinel-residue', row['failures'])

    def test_wrong_source_sha256_rejected(self):
        bad_batch = copy.deepcopy(harness['request']())
        bad_batch['tests'][0]['launch']['source_sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(Path(tmp))
            with self.assertRaisesRegex(judge_mod['BundleError'], 'source_sha256'):
                judge_mod['judge'](Path(tmp), COMMIT, batch=bad_batch)

    def test_missing_multimem_ld_reduce_add_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                sources={'one_shot/w2_n4096_b512_bf16': make_one_shot_cuda(8, op='min')},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row = next(r for r in report['tests'] if r['id'] == 'one_shot/w2_n4096_b512_bf16')
        self.assertIn('missing-multimem-ld-reduce-add', row['failures'])

    def test_unexpected_multimem_st_in_one_shot_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                sources={'one_shot/w2_n4096_b512_bf16': make_one_shot_cuda(8, add_unexpected_st=True)},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row = next(r for r in report['tests'] if r['id'] == 'one_shot/w2_n4096_b512_bf16')
        self.assertIn('unexpected-multimem-st', row['failures'])

    def test_missing_result_write_in_one_shot_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                sources={'one_shot/w2_n4096_b512_bf16': make_one_shot_cuda(8, drop_result=True)},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row = next(r for r in report['tests'] if r['id'] == 'one_shot/w2_n4096_b512_bf16')
        self.assertIn('missing-result-write', row['failures'])

    def test_missing_multimem_st_in_two_shot_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                sources={'two_shot/w2_n4096_b512_bf16': make_two_shot_cuda(2, 4096, 4, drop_st=True)},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row = next(r for r in report['tests'] if r['id'] == 'two_shot/w2_n4096_b512_bf16')
        self.assertIn('missing-multimem-st', row['failures'])

    def test_missing_rank_shard_and_wrong_stride_in_two_shot_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                sources={
                    'two_shot/w2_n4096_b512_bf16': make_two_shot_cuda(2, 4096, 4, drop_rank=True),
                    'two_shot/w4_n8192_b512_bf16': make_two_shot_cuda(4, 8192, 4, wrong_stride=True),
                },
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row_a = next(r for r in report['tests'] if r['id'] == 'two_shot/w2_n4096_b512_bf16')
        row_b = next(r for r in report['tests'] if r['id'] == 'two_shot/w4_n8192_b512_bf16')
        self.assertIn('missing-rank-shard', row_a['failures'])
        self.assertIn('missing-shard-stride', row_b['failures'])

    def test_wrong_grid_x_in_meta_and_source_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                meta_overrides={'one_shot/w2_n4096_b512_bf16': lambda w: [*w[:7], 4]},
                sources={'two_shot/w2_n4096_b512_fp32': make_two_shot_cuda(2, 4096, 8)},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row_meta = next(r for r in report['tests'] if r['id'] == 'one_shot/w2_n4096_b512_bf16')
        row_src = next(r for r in report['tests'] if r['id'] == 'two_shot/w2_n4096_b512_fp32')
        self.assertIn('grid-x-mismatch:expected=8,observed=4', row_meta['failures'])
        self.assertIn('wrong-source-grid-x:expected=4,observed=8', row_src['failures'])

    def test_wrong_thread_count_and_non_ok_status_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle(
                Path(tmp),
                statuses={'one_shot/w4_n8192_b512_bf16': 'compile_error'},
                sources={'two_shot/w4_n8192_b512_bf16': make_two_shot_cuda(4, 8192, 4, threads=128)},
            )
            report = judge_mod['judge'](Path(tmp), COMMIT)
        self.assertFalse(report['passed'])
        row_ce = next(r for r in report['tests'] if r['id'] == 'one_shot/w4_n8192_b512_bf16')
        row_th = next(r for r in report['tests'] if r['id'] == 'two_shot/w4_n8192_b512_bf16')
        self.assertEqual(row_ce['class'], 'compile-failed')
        self.assertTrue(any(f.startswith('threads-mismatch:') for f in row_th['failures']))


if __name__ == '__main__':
    unittest.main()
