"""Judge mutation-coverage unit tests for `tilescale-d1-all2all-001` (Refs #2601, #2481, #197).

Covers two `judge.py` invariants:
1. Exact test-set equality between `manifest.json` and `batch.json` (rejecting both
   extra and missing test entries with `BundleError` / CLI exit code 2 in standalone
   and paired modes).
2. Rejection of `unexpected_match` when deterministic negative control
   `all_to_all_single_2d/negative_wrong_slot` produces the unmutated positive
   reference output (overall `passed is False`, per-test `passed is False`, paired
   row `passed is False`, and CLI exit code 1 in standalone and paired modes).
"""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
XFE_DIR = HERE.parent / 'tilescale-moe-xfe-001'
ROOT = HERE.parents[3]
for _p in (str(ROOT), str(ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record
from gpurun import dist, run
from interp import tensorfile

ts_request = run.load_entry('harness.py::request', HERE)
ts_variant_codes = run.load_entry('harness.py::VARIANT_CODES', HERE)
ts_judge = run.load_entry('judge.py::judge', HERE)
ts_bundle_error = ts_judge.__globals__['BundleError']
ts_ref = run.load_entry('judge.py::reference_outputs', HERE)
xfe_request = run.load_entry('harness.py::request', XFE_DIR)

COMMIT_TS = 'a' * 40
COMMIT_TD = 'b' * 40
NEG_WRONG_SLOT = 'all_to_all_single_2d/negative_wrong_slot'
NEG_PAIR_KEY = f'd1_all_to_all_single_2d/exact__vs__{NEG_WRONG_SLOT}'
EXTRA_TEST_ID = 'moe_reduce_rs/exact'


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def _dummy_tensors_for_non_d1_xfe_test(test):
    per_rank = {}
    for r in range(test['ranks']):
        rank_map = {}
        for spec in test['outputs']:
            if spec['name'] == 'topology':
                continue
            n = tensorfile.count(spec['shape'])
            if spec['dtype'] == 'bf16':
                data = struct.pack(f'<{n}H', *([0] * n))
            else:
                data = struct.pack(f'<{n}i', *([0] * n))
            rank_map[spec['name']] = tensorfile.Tensor(spec['dtype'], tuple(spec['shape']), data)
        per_rank[r] = rank_map
    return per_rank


def _make_bundle(root, batch, commit, *, is_tilescale, overrides=None, refs_cache=None):
    overrides = overrides or {}
    manifest = {k: batch[k] for k in ('protocol', 'batch_id', 'mode')}
    manifest.update(tests={}, request_commit=commit, limits_exceeded=[], env_mismatch=[])
    if is_tilescale:
        env_json = {
            'versions': {'tilelang': '0.0.2+cuda.git71e71457', 'torch': '2.9.1+cu126'},
            'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
            'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
        }
    else:
        env_json = {
            'versions': {
                'triton_dist': '3.7.1+git7908e4ea', 'torch': '2.8.0+cu126',
                'nvshmem_library': '3.6.5', 'nvshmem_bindings': '0.3.0',
            },
            'driver': '565.57.01', 'cuda': '12.6', 'python': '3.11.0', 'os': 'Linux', 'kernel': '6.8',
            'nodes': 1, 'gpus': [{'name': 'NVIDIA H800 PCIe', 'sm': 90}] * 2,
        }
    _dump(root / 'env.json', env_json)

    for test in batch['tests']:
        tid = test['id']
        tdir = root / tid
        variant = test['launch'].get('variant', 'control')
        is_det_neg = variant == 'wrong_slot'
        vcode = ts_variant_codes.get(variant, 1)

        if refs_cache is not None and tid in refs_cache:
            refs = refs_cache[tid]
        elif test['launch'].get('kernel') == 'all_to_all_single_2d':
            refs = ts_ref(test, use_mutated=is_det_neg)
        else:
            refs = _dummy_tensors_for_non_d1_xfe_test(test)

        inputs_meta = {
            s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
            for s in test['inputs']
        }
        meta = {
            'runs': [], 'distinct': {}, 'platform': platform_record(test),
            'inputs': inputs_meta, 'ranks': 2, 'launcher': test['launcher'], 'repeats': test['repeats'],
        }
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for rep in range(test['repeats']):
                for r in range(2):
                    (work / f'rank{r}.exit').write_text('0', encoding='utf-8')
                    tensors = dict(refs[r])
                    if tid in overrides:
                        tensors = overrides[tid](rep, r, tensors, test)
                    tensors['topology'] = tensorfile.Tensor('int32', (4,), struct.pack('<4i', r, 2, 1, vcode))
                    for name, tensor in tensors.items():
                        key = f'rank{r}/{name}'
                        digest = tensor.sha256()
                        counts = meta['distinct'].setdefault(key, {})
                        counts[digest] = counts.get(digest, 0) + 1
                        for dest in (work / (key + '.tensor'), tdir / 'out' / key / (digest + '.tensor')):
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            tensorfile.write(dest, tensor)
                rec = dist.one_run(test, work, 0)
                meta['runs'].append(rec)
        meta['status'] = manifest['tests'][tid] = 'ok'
        _dump(tdir / 'meta.json', meta)
    _dump(root / 'manifest.json', manifest)
    (root / 'DONE').touch()


def _run_judge_cli(ts_root, commit_ts=COMMIT_TS, td_root=None, commit_td=None):
    env_py = dict(os.environ, PYTHONPATH=str(ROOT / 'scripts'))
    cmd = [
        sys.executable, '-B', str(HERE / 'judge.py'), str(ts_root),
        '--request-commit', commit_ts,
    ]
    if td_root is not None:
        cmd.extend(['--triton-dist-bundle', str(td_root)])
    if commit_td is not None:
        cmd.extend(['--triton-dist-request-commit', commit_td])
    return subprocess.run(cmd, env=env_py, capture_output=True, text=True, check=False)


class TileScaleD1JudgeMutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts_batch = ts_request()
        cls.td_batch = xfe_request()
        cls.ts_refs = {
            t['id']: ts_ref(t, use_mutated=(t['launch'].get('variant') == 'wrong_slot'))
            for t in cls.ts_batch['tests']
        }
        cls.td_refs = {
            t['id']: (
                ts_ref(t, use_mutated=False)
                if t['launch'].get('kernel') == 'all_to_all_single_2d'
                else _dummy_tensors_for_non_d1_xfe_test(t)
            )
            for t in cls.td_batch['tests']
        }
        neg_test = next(t for t in cls.ts_batch['tests'] if t['id'] == NEG_WRONG_SLOT)
        cls.neg_pos_refs = ts_ref(neg_test, use_mutated=False)

    def test_manifest_rejects_extra_test_case_standalone_and_paired(self):
        """Extra manifest test entries must fail exact test-set equality (BundleError / exit 2)."""
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            ts_manifest_path = ts_root / 'manifest.json'
            orig_ts_manifest = json.loads(ts_manifest_path.read_text(encoding='utf-8'))

            # 1. Extra test case in TileScale bundle manifest (both string status and object payload).
            for extra_payload in ('ok', {'repeats': 5, 'distinct': 1, 'status': 'ok'}):
                mutated = json.loads(json.dumps(orig_ts_manifest))
                mutated['tests'][EXTRA_TEST_ID] = extra_payload
                _dump(ts_manifest_path, mutated)

                with self.assertRaisesRegex(ts_bundle_error, 'bundle manifest disagrees with request'):
                    ts_judge(ts_root, COMMIT_TS)

                proc_standalone = _run_judge_cli(ts_root, COMMIT_TS)
                self.assertEqual(proc_standalone.returncode, 2, proc_standalone.stderr)
                self.assertIn('bundle manifest disagrees with request', proc_standalone.stderr)

                with self.assertRaisesRegex(ts_bundle_error, 'bundle manifest disagrees with request'):
                    ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD)

                proc_paired = _run_judge_cli(ts_root, COMMIT_TS, td_root, COMMIT_TD)
                self.assertEqual(proc_paired.returncode, 2, proc_paired.stderr)
                self.assertIn('bundle manifest disagrees with request', proc_paired.stderr)

            # Restore clean TileScale manifest and check extra case in paired Triton-dist bundle.
            _dump(ts_manifest_path, orig_ts_manifest)
            td_manifest_path = td_root / 'manifest.json'
            td_mutated = json.loads(td_manifest_path.read_text(encoding='utf-8'))
            td_mutated['tests'][EXTRA_TEST_ID] = 'ok'
            _dump(td_manifest_path, td_mutated)

            with self.assertRaisesRegex(ts_bundle_error, 'bundle manifest disagrees with request'):
                ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD)

            proc_td_extra = _run_judge_cli(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertEqual(proc_td_extra.returncode, 2, proc_td_extra.stderr)
            self.assertIn('bundle manifest disagrees with request', proc_td_extra.stderr)

    def test_manifest_rejects_missing_test_case_standalone_and_paired(self):
        """Missing manifest test entries must fail exact test-set equality (BundleError / exit 2)."""
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'
            _make_bundle(ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True, refs_cache=self.ts_refs)
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            ts_manifest_path = ts_root / 'manifest.json'
            orig_ts_manifest = json.loads(ts_manifest_path.read_text(encoding='utf-8'))

            for missing_id in [t['id'] for t in self.ts_batch['tests']]:
                mutated = json.loads(json.dumps(orig_ts_manifest))
                del mutated['tests'][missing_id]
                _dump(ts_manifest_path, mutated)

                with self.assertRaisesRegex(ts_bundle_error, 'bundle manifest disagrees with request'):
                    ts_judge(ts_root, COMMIT_TS)

            # Verify CLI exit code 2 in standalone and paired modes on a missing TileScale test.
            mutated = json.loads(json.dumps(orig_ts_manifest))
            del mutated['tests']['all_to_all_single_2d/negative_drop_wait']
            _dump(ts_manifest_path, mutated)

            proc_standalone = _run_judge_cli(ts_root, COMMIT_TS)
            self.assertEqual(proc_standalone.returncode, 2, proc_standalone.stderr)
            self.assertIn('bundle manifest disagrees with request', proc_standalone.stderr)

            proc_paired = _run_judge_cli(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertEqual(proc_paired.returncode, 2, proc_paired.stderr)
            self.assertIn('bundle manifest disagrees with request', proc_paired.stderr)

            # Restore clean TileScale manifest and check missing case in paired Triton-dist bundle.
            _dump(ts_manifest_path, orig_ts_manifest)
            td_manifest_path = td_root / 'manifest.json'
            td_mutated = json.loads(td_manifest_path.read_text(encoding='utf-8'))
            del td_mutated['tests']['d1_all_to_all_single_2d/exact']
            _dump(td_manifest_path, td_mutated)

            with self.assertRaisesRegex(ts_bundle_error, 'bundle manifest disagrees with request'):
                ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD)

            proc_td_missing = _run_judge_cli(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertEqual(proc_td_missing.returncode, 2, proc_td_missing.stderr)
            self.assertIn('bundle manifest disagrees with request', proc_td_missing.stderr)

    def test_negative_wrong_slot_unexpected_match_fails_standalone_and_cli(self):
        """`negative_wrong_slot` producing unmutated reference output must fail standalone judge and CLI (exit 1)."""
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'

            def emit_unmutated(_rep, r, _tensors, _test):
                return dict(self.neg_pos_refs[r])

            _make_bundle(
                ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                overrides={NEG_WRONG_SLOT: emit_unmutated}, refs_cache=self.ts_refs,
            )

            rep = ts_judge(ts_root, COMMIT_TS)
            self.assertIs(rep['passed'], False)
            neg_row = rep['tests'][NEG_WRONG_SLOT]
            self.assertIs(neg_row['passed'], False)
            self.assertEqual(neg_row['status'], 'unexpected_match')
            self.assertEqual(neg_row['classification'], 'invalid_negative_control')
            self.assertEqual(neg_row['pos_mismatches'], 0)
            self.assertFalse(neg_row['flaky'])

            # All other tests remain passing, isolating the overall failure to `unexpected_match`.
            for tid, row in rep['tests'].items():
                if tid != NEG_WRONG_SLOT:
                    self.assertIs(row['passed'], True, tid)

            proc = _run_judge_cli(ts_root, COMMIT_TS)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            cli_rep = json.loads(proc.stdout)
            self.assertIs(cli_rep['passed'], False)
            self.assertIs(cli_rep['tests'][NEG_WRONG_SLOT]['passed'], False)
            self.assertEqual(cli_rep['tests'][NEG_WRONG_SLOT]['status'], 'unexpected_match')
            self.assertEqual(cli_rep['tests'][NEG_WRONG_SLOT]['classification'], 'invalid_negative_control')

    def test_negative_wrong_slot_unexpected_match_fails_paired_and_cli(self):
        """`negative_wrong_slot` producing unmutated reference output must fail paired judge, pair row, and CLI (exit 1)."""
        with tempfile.TemporaryDirectory() as tmp:
            ts_root = Path(tmp) / 'ts'
            td_root = Path(tmp) / 'td'

            def emit_unmutated(_rep, r, _tensors, _test):
                return dict(self.neg_pos_refs[r])

            _make_bundle(
                ts_root, self.ts_batch, COMMIT_TS, is_tilescale=True,
                overrides={NEG_WRONG_SLOT: emit_unmutated}, refs_cache=self.ts_refs,
            )
            _make_bundle(td_root, self.td_batch, COMMIT_TD, is_tilescale=False, refs_cache=self.td_refs)

            rep = ts_judge(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertIs(rep['passed'], False)

            ts_row = rep['tests'][NEG_WRONG_SLOT]
            self.assertIs(ts_row['passed'], False)
            self.assertEqual(ts_row['status'], 'unexpected_match')
            self.assertEqual(ts_row['classification'], 'invalid_negative_control')

            pair_row = rep['cross_frontend_pairs'][NEG_PAIR_KEY]
            self.assertIs(pair_row['passed'], False)
            self.assertEqual(pair_row['status'], 'unexpected_match')
            self.assertEqual(pair_row['classification'], 'invalid_negative_control')
            self.assertEqual(pair_row['tilescale_status'], 'unexpected_match')

            # Positive cross-front-end pairs remain passing.
            for pkey, prow in rep['cross_frontend_pairs'].items():
                if pkey != NEG_PAIR_KEY:
                    self.assertIs(prow['passed'], True, pkey)
                    self.assertEqual(prow['status'], 'agree', pkey)

            proc = _run_judge_cli(ts_root, COMMIT_TS, td_root, COMMIT_TD)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            cli_rep = json.loads(proc.stdout)
            self.assertIs(cli_rep['passed'], False)
            self.assertIs(cli_rep['tests'][NEG_WRONG_SLOT]['passed'], False)
            self.assertEqual(cli_rep['tests'][NEG_WRONG_SLOT]['status'], 'unexpected_match')
            self.assertIs(cli_rep['cross_frontend_pairs'][NEG_PAIR_KEY]['passed'], False)
            self.assertEqual(cli_rep['cross_frontend_pairs'][NEG_PAIR_KEY]['status'], 'unexpected_match')


if __name__ == '__main__':
    unittest.main()
