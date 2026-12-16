"""Unit tests for batch `dist-tutorials-002` (Tutorials 05 and 07)."""
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

BATCH_DIR = Path(__file__).resolve().parent
ROOT = BATCH_DIR.parents[3]
SCRIPTS = ROOT / 'scripts'
for path in (str(ROOT), str(SCRIPTS), str(BATCH_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import run as gpu_run
from interp import gen_inputs, tensorfile
from interp.compare import decode
from interp.tensorfile import Tensor
import harness
import judge

COMMIT = 'a' * 40


def make_env(sm=90, gpus=2, triton_dist='0.1.0+git7908e4e'):
    return {
        'python': '3.11.9',
        'os': 'Ubuntu 22.04 LTS',
        'kernel': '6.8.0',
        'nodes': 1,
        'cuda': '12.6',
        'driver': '565.57.01',
        'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': sm} for _ in range(gpus)],
        'versions': {
            'torch': '2.9.1+cu126',
            'triton': '3.7.1',
            'triton_dist': triton_dist,
            'tilelang': None,
            'nvshmem_library': '3.6.5',
            'nvshmem_bindings': '0.1.0',
        },
    }


def perturb_element(tensor, index, delta):
    """Return a copy of `tensor` with element `index` shifted by `delta`."""
    values = list(decode(tensor)[0])
    values[index] = values[index] + delta
    if tensor.dtype == 'bf16':
        raw = b''.join(judge.encode_bf16(v) for v in values)
    elif tensor.dtype == 'fp16':
        raw = b''.join(judge.encode_fp16(v) for v in values)
    else:
        raise AssertionError(f'unsupported dtype {tensor.dtype}')
    return Tensor(tensor.dtype, tensor.shape, raw)


def write_sentinel_at(tensor, index, sentinel):
    """Return a copy of `tensor` with element `index` restored to its sentinel."""
    mark = tensorfile.sentinel_bytes(tensor.dtype, sentinel)
    w = tensorfile.width(tensor.dtype)
    buf = bytearray(tensor.data)
    buf[index * w:(index + 1) * w] = mark
    return Tensor(tensor.dtype, tensor.shape, bytes(buf))


def build_bundle(bundle_dir, batch, references, overrides=None, statuses=None,
                 env_data=None, request_commit=COMMIT, write_done=True,
                 env_mismatch=None, limits_exceeded=False):
    """Build a protocol-1 dist result bundle for `batch`.

    `overrides` maps `(test_id, repeat_idx, key)` -> `Tensor` to substitute
    specific repeat outputs without mutating `references`.
    """
    overrides = overrides or {}
    statuses = statuses or {}
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / 'env.json').write_text(json.dumps(env_data or make_env(), indent=2))
    manifest_tests = {}

    for test in batch['tests']:
        test_id = test['id']
        status = statuses.get(test_id, 'ok')
        manifest_tests[test_id] = status
        test_dir = bundle_dir / test_id
        test_dir.mkdir(parents=True, exist_ok=True)

        platform = platform_record(test)
        if status != 'ok':
            meta = {
                'platform': platform,
                'ranks': test['ranks'],
                'launcher': test['launcher'],
                'repeats': test['repeats'],
                'runs': [{'status': status, 'exit_code': 1, 'rank_status': [status] * test['ranks'], 'outputs': {}}],
                'distinct': {},
                'status': status,
                'wall_time_s': 0.5,
            }
            (test_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
            continue

        inputs_meta = {
            spec['name']: {'expected_sha256': spec['sha256'], 'sha256': spec['sha256'], 'match': True}
            for spec in test['inputs']
        }
        runs = []
        distinct = {}
        for rep in range(test['repeats']):
            rep_outputs = {}
            for rank in range(test['ranks']):
                for spec in test['outputs']:
                    key = f"rank{rank}/{spec['name']}"
                    tensor = overrides.get((test_id, rep, key), references[test_id][rank][spec['name']][0])
                    digest = tensor.sha256()
                    rep_outputs[key] = digest
                    counts = distinct.setdefault(key, {})
                    if digest not in counts:
                        out_path = test_dir / 'out' / key / f'{digest}.tensor'
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        tensorfile.write(out_path, tensor)
                    counts[digest] = counts.get(digest, 0) + 1
            runs.append({
                'status': 'ok',
                'exit_code': 0,
                'wall_time_s': 0.1,
                'rank_status': ['ok'] * test['ranks'],
                'outputs': rep_outputs,
            })

        meta = {
            'platform': platform,
            'ranks': test['ranks'],
            'launcher': test['launcher'],
            'repeats': test['repeats'],
            'inputs': inputs_meta,
            'runs': runs,
            'distinct': distinct,
            'status': 'ok',
            'wall_time_s': round(0.1 * test['repeats'], 3),
        }
        (test_dir / 'meta.json').write_text(json.dumps(meta, indent=2))

    manifest = {
        'batch_id': batch['batch_id'],
        'protocol': 1,
        'mode': 'dist',
        'request_commit': request_commit,
        'started': '2026-12-14T00:00:00Z',
        'finished': '2026-12-14T00:01:00Z',
        'env_mismatch': env_mismatch if env_mismatch is not None else [],
        'limits_exceeded': limits_exceeded,
        'tests': manifest_tests,
    }
    (bundle_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    if write_done:
        (bundle_dir / 'DONE').write_text('')


class DistTutorials002Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = gpu_run.load_batch(BATCH_DIR)
        cls.references = {}
        for test in cls.batch['tests']:
            inputs = {
                spec['name']: gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
                for spec in test['inputs']
            }
            cls.references[test['id']] = judge.model_allowed_outputs(test, inputs)

    def test_manifest_validates_with_gpurun(self):
        self.assertEqual(self.batch['protocol'], 1)
        self.assertEqual(self.batch['batch_id'], 'dist-tutorials-002')
        self.assertEqual(self.batch['mode'], 'dist')
        self.assertEqual(self.batch['requires'], {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'})

        tutorials = set()
        for test in self.batch['tests']:
            self.assertEqual(test['frontend'], 'triton-dist')
            self.assertEqual(test['launcher'], 'triton-dist')
            self.assertEqual(test['ranks'], 2)
            self.assertEqual(test['repeats'], 5)
            self.assertEqual(test['reference'], {'kind': 'none'})
            tutorials.add(test['launch']['tutorial'])

            entry_fn = gpu_run.load_entry(test['entry'], ROOT)
            self.assertTrue(callable(entry_fn))

            for spec in test['inputs']:
                generated = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
                self.assertEqual(generated.sha256(), spec['sha256'], msg=f"{test['id']}:{spec['name']}")

            for spec in test['outputs']:
                blank = tensorfile.filled(spec['dtype'], spec['shape'], spec.get('sentinel'))
                self.assertEqual(list(blank.shape), spec['shape'])

        self.assertEqual(tutorials, {'T05', 'T07'})

    def test_harness_pinned_tutorial_digests(self):
        self.assertEqual(
            harness.verify_pinned_file(harness.T05_PATH, harness.T05_SHA256, 'T05'),
            harness.T05_SHA256,
        )
        self.assertEqual(
            harness.verify_pinned_file(harness.T07_PATH, harness.T07_SHA256, 'T07'),
            harness.T07_SHA256,
        )
        with self.assertRaises(ValueError):
            harness.verify_pinned_file(harness.T05_PATH, '0' * 64, 'T05')
        with self.assertRaises(ValueError):
            harness.verify_pinned_file(harness.T07_PATH, '0' * 64, 'T07')

    def test_harness_validators_accept_batch_shapes_and_reject_invalid(self):
        import os
        import types
        from unittest.mock import patch

        class FakeTensor:
            def __init__(self, shape, dtype, device='cuda:0', contiguous=True):
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = device
                self._contiguous = contiguous

            def is_contiguous(self):
                return self._contiguous

        fake_torch = types.SimpleNamespace(int8='int8', bfloat16='bf16', float16='fp16')
        dtype_map = {'int8': fake_torch.int8, 'bf16': fake_torch.bfloat16, 'fp16': fake_torch.float16}

        with patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2', 'LOCAL_RANK': '0'}):
            for test in self.batch['tests']:
                ins = {s['name']: FakeTensor(s['shape'], dtype_map[s['dtype']]) for s in test['inputs']}
                outs = {s['name']: FakeTensor(s['shape'], dtype_map[s['dtype']]) for s in test['outputs']}
                if test['launch']['tutorial'] == 'T05':
                    harness._validate_t05(fake_torch, 0, 2, ins, outs, test['launch'])
                    bad_launch = dict(test['launch'], N=65)  # not 16-byte TMA aligned
                    with self.assertRaises(ValueError):
                        harness._validate_t05(fake_torch, 0, 2, ins, outs, bad_launch)
                else:
                    harness._validate_t07(fake_torch, 0, 2, ins, outs, test['launch'])
                    bad_launch = dict(test['launch'], grid=[4])  # grid != [NUM_SMS]
                    with self.assertRaises(ValueError):
                        harness._validate_t07(fake_torch, 0, 2, ins, outs, bad_launch)

    def test_reference_outputs_finite_and_sentinel_free(self):
        import math
        for test in self.batch['tests']:
            for rank in range(test['ranks']):
                for spec in test['outputs']:
                    ref = self.references[test['id']][rank][spec['name']][0]
                    vals = decode(ref)[0]
                    self.assertTrue(all(math.isfinite(v) for v in vals), msg=f"{test['id']} rank{rank}")
                    self.assertTrue(all(tensorfile.written_mask(ref, spec['sentinel'])), msg=f"{test['id']} rank{rank}")

    def test_pass_verdict_exact_and_within_gate(self):
        # Also exercise a tiny FP16 perturbation within 1e-2 + 1e-2*|ref| on t07/aligned.
        t07_ref = self.references['t07/aligned'][0]['C'][0]
        within_gate = perturb_element(t07_ref, 0, 1e-3)
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'bundle'
            build_bundle(
                bundle_dir,
                self.batch,
                self.references,
                overrides={('t07/aligned', 2, 'rank0/C'): within_gate},
            )
            report = judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)
            self.assertTrue(report['passed'])
            self.assertFalse(report['escalate'])
            self.assertEqual(report['tutorials'], {'T05': 'pass', 'T07': 'pass'})
            self.assertEqual(report['escalations'], [])

            out = io.StringIO()
            with redirect_stdout(out):
                code = judge.main([str(bundle_dir), '--request-commit', COMMIT])
            self.assertEqual(code, 0)
            self.assertIn('T05=pass, T07=pass', out.getvalue())

    def test_exact_case_rejects_nonzero_ulp_and_escalates(self):
        # t05/exact_aligned requires bitwise equality: a 1-ULP bf16 flip at index 0
        # (31.0 -> 31.125, max_rel ~ 0.004) passes the 1e-2 gate yet must still escalate.
        t05_ref = self.references['t05/exact_aligned'][1]['reduced'][0]
        raw = bytearray(t05_ref.data)
        raw[0:2] = (int.from_bytes(raw[0:2], 'little') ^ 1).to_bytes(2, 'little')
        bad = Tensor(t05_ref.dtype, t05_ref.shape, bytes(raw))
        self.assertTrue(judge.compare(bad, t05_ref, '0x7fcd')['passed'])
        self.assertNotEqual(bad, t05_ref)
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'bundle'
            build_bundle(
                bundle_dir,
                self.batch,
                self.references,
                overrides={('t05/exact_aligned', 0, 'rank1/reduced'): bad},
            )
            report = judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            self.assertTrue(report['escalate'])
            self.assertEqual(report['tutorials'], {'T05': 'escalate', 'T07': 'pass'})
            self.assertEqual(len(report['escalations']), 1)
            esc = report['escalations'][0]
            self.assertEqual(esc['reason'], 'observed_outside_model_set')
            self.assertEqual(esc['test'], 't05/exact_aligned')
            self.assertEqual(esc['key'], 'rank1/reduced')
            self.assertEqual(esc['repeats'], 1)

            out = io.StringIO()
            with redirect_stdout(out):
                code = judge.main([str(bundle_dir), '--request-commit', COMMIT])
            self.assertEqual(code, 1)
            self.assertIn('ESCALATION REQUIRED', out.getvalue())

    def test_t07_mismatch_and_footprint_violation_escalate(self):
        # Leave one sentinel unwritten in t07/straddle_boundary rank 0 repeat 4.
        t07_ref = self.references['t07/straddle_boundary'][0]['C'][0]
        unwritten = write_sentinel_at(t07_ref, 17, '0x7ead')
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'bundle'
            build_bundle(
                bundle_dir,
                self.batch,
                self.references,
                overrides={('t07/straddle_boundary', 4, 'rank0/C'): unwritten},
            )
            report = judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            self.assertTrue(report['escalate'])
            self.assertEqual(report['tutorials'], {'T05': 'pass', 'T07': 'escalate'})
            self.assertEqual(report['escalations'][0]['diagnostics']['footprint'], 1)

    def test_sampled_allowed_states_directory_accepts_alternate_state(self):
        alt = perturb_element(self.references['t05/bf16_boundary'][0]['reduced'][0], 3, 2.5)
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'bundle'
            states_dir = Path(tmp) / 'sampled_states'
            build_bundle(
                bundle_dir,
                self.batch,
                self.references,
                overrides={('t05/bf16_boundary', 1, 'rank0/reduced'): alt},
            )
            # Without --allowed-states, the alternate output is outside the model-allowed set.
            rejected = judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)
            self.assertTrue(rejected['escalate'])
            self.assertEqual(rejected['tutorials']['T05'], 'escalate')

            # Supplying the alternate state as a sampled explorer final state accepts it.
            state_file = states_dir / 't05/bf16_boundary' / 'rank0' / 'reduced' / 'sample01.tensor'
            state_file.parent.mkdir(parents=True, exist_ok=True)
            tensorfile.write(state_file, alt)
            accepted = judge.judge_bundle(
                BATCH_DIR, bundle_dir, request_commit=COMMIT, allowed_states_dir=states_dir
            )
            self.assertTrue(accepted['passed'])
            self.assertFalse(accepted['escalate'])
            t05_boundary = next(t for t in accepted['tests'] if t['id'] == 't05/bf16_boundary')
            self.assertEqual(t05_boundary['outputs']['rank0/reduced']['allowed_state_count'], 2)

    def test_non_ok_gpu_status_reports_not_ok_and_escalates(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'bundle'
            build_bundle(
                bundle_dir,
                self.batch,
                self.references,
                statuses={'t07/aligned': 'timeout'},
            )
            report = judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            self.assertTrue(report['escalate'])
            self.assertEqual(report['tutorials'], {'T05': 'pass', 'T07': 'not_ok'})
            self.assertEqual(report['escalations'][0]['reason'], 'gpu_status_not_ok')
            self.assertEqual(report['escalations'][0]['status'], 'timeout')

    def test_missing_platform_rejects_prospective_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'bundle'
            build_bundle(bundle, self.batch, self.references)
            path = bundle / 't05/exact_aligned/meta.json'
            meta = json.loads(path.read_text())
            meta.pop('platform')
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(judge.BundleError, 'platform'):
                judge.judge_bundle(BATCH_DIR, bundle, request_commit=COMMIT)

    def test_a8_decision_rule_attribute_1_0_and_missing(self):
        # Attribute 1 (True) passes both T05 (A8) and T07 (non-A8).
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'attr1'
            build_bundle(bundle, self.batch, self.references)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=COMMIT)
            self.assertTrue(report['passed'])
            self.assertEqual(report['tutorials'], {'T05': 'pass', 'T07': 'pass'})

        # Attribute 0 (False) on 0->1 fails T05 tests naming A8 and 0->1, while T07 stays pass.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'attr0'
            build_bundle(bundle, self.batch, self.references)
            for test in self.batch['tests']:
                path = bundle / test['id'] / 'meta.json'
                meta = json.loads(path.read_text())
                meta['platform']['cudaDevP2PAttrNativeAtomicSupported']['0->1'] = False
                path.write_text(json.dumps(meta))
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=COMMIT)
            self.assertFalse(report['passed'])
            self.assertEqual(report['tutorials'], {'T05': 'fail', 'T07': 'pass'})
            by_id = {entry['id']: entry for entry in report['tests']}
            for t05_id in ('t05/exact_aligned', 't05/bf16_boundary'):
                self.assertEqual(by_id[t05_id]['verdict'], 'fail')
                self.assertTrue(any('A8' in m and '0->1' in m and 'reports 0' in m for m in by_id[t05_id]['a8_failures']))
            for t07_id in ('t07/aligned', 't07/straddle_boundary'):
                self.assertEqual(by_id[t07_id]['verdict'], 'pass')
                self.assertNotIn('a8_failures', by_id[t07_id])
            out = io.StringIO()
            with redirect_stdout(out):
                code = judge.main([str(bundle), '--request-commit', COMMIT])
            self.assertEqual(code, 1)
            self.assertIn('A8', out.getvalue())
            self.assertIn('0->1', out.getvalue())

        # Missing attribute for 0->1 fails with exit 2 naming platform, A8, and 0->1.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'missing'
            build_bundle(bundle, self.batch, self.references)
            path = bundle / 't05/exact_aligned/meta.json'
            meta = json.loads(path.read_text())
            del meta['platform']['cudaDevP2PAttrNativeAtomicSupported']['0->1']
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(judge.BundleError, r'platform.*A8.*0->1'):
                judge.judge_bundle(BATCH_DIR, bundle, request_commit=COMMIT)
            err = io.StringIO()
            with redirect_stderr(err):
                code = judge.main([str(bundle), '--request-commit', COMMIT])
            self.assertEqual(code, 2)
            self.assertIn('A8', err.getvalue())
            self.assertIn('0->1', err.getvalue())

    def test_missing_and_corrupt_bundle_rejected_with_exit_2(self):
        # 1. Missing DONE
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'no_done'
            build_bundle(bundle_dir, self.batch, self.references, write_done=False)
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)
            err = io.StringIO()
            with redirect_stderr(err):
                code = judge.main([str(bundle_dir), '--request-commit', COMMIT])
            self.assertEqual(code, 2)
            self.assertIn('missing DONE', err.getvalue())

        # 2. Wrong sm / env pin
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'wrong_sm'
            build_bundle(bundle_dir, self.batch, self.references, env_data=make_env(sm=80))
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)

        # 3. Mismatched request_commit
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'wrong_commit'
            build_bundle(bundle_dir, self.batch, self.references, request_commit='b' * 40)
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)

        # 4. Corrupt on-disk tensor bytes (SHA-256 mismatch)
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'corrupt_tensor'
            build_bundle(bundle_dir, self.batch, self.references)
            digest = self.references['t05/exact_aligned'][0]['reduced'][0].sha256()
            path = bundle_dir / 't05/exact_aligned/out/rank0/reduced' / f'{digest}.tensor'
            data = bytearray(path.read_bytes())
            data[-1] ^= 0xFF
            path.write_bytes(bytes(data))
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)

        # 5. Missing tensor file
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'missing_tensor'
            build_bundle(bundle_dir, self.batch, self.references)
            digest = self.references['t07/aligned'][1]['C'][0].sha256()
            (bundle_dir / 't07/aligned/out/rank1/C' / f'{digest}.tensor').unlink()
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)

        # 6. Inconsistent distinct counts vs runs
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / 'bad_distinct'
            build_bundle(bundle_dir, self.batch, self.references)
            meta_path = bundle_dir / 't05/exact_aligned/meta.json'
            meta = json.loads(meta_path.read_text())
            key = 'rank0/reduced'
            only_hash = next(iter(meta['distinct'][key]))
            meta['distinct'][key][only_hash] = 4  # disagrees with 5 runs
            meta_path.write_text(json.dumps(meta))
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle_dir, request_commit=COMMIT)


if __name__ == '__main__':
    unittest.main()
