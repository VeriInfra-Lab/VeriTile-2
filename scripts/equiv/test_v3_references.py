"""Unit tests for scripts/equiv/v3_references.py (Lean VeriTile.Interp driver + Python cross-check, #2234)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
BATCHES_DIR = REPO_ROOT / 'experiments/interp_gpu/batches'

for _path in (str(SCRIPTS_DIR), str(BATCHES_DIR), str(SCRIPTS_DIR / 'equiv')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from interp import compare as interp_compare, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import test_v3_judge as tv3  # noqa: E402
import v3_batches as batches  # noqa: E402
import v3_judge as judge  # noqa: E402
import v3_references as v3r  # noqa: E402


def _lean_binary_smoke_skip_reason() -> str | None:
    """Return a skip reason for the compiled `v3-interp-refs` smoke test, or None to run it."""
    if os.environ.get('VERITILE_NO_LEAN') == '1':
        return '--no-lean mode: stub-binary tests only (ignores any seed v3-interp-refs binary)'
    if os.environ.get('VERITILE_REQUIRE_LEAN_BIN') == '1':
        return None
    if not v3r.DEFAULT_LEAN_BIN.is_file():
        return 'v3-interp-refs binary not built (--no-lean mode)'
    return None


def _fp32_tensor(shape: tuple[int, ...], values: list[float]) -> Tensor:
    return Tensor('fp32', shape, b''.join(v3r.encode_fp32(v) for v in values))


def _fp16_tensor(shape: tuple[int, ...], values: list[float]) -> Tensor:
    return Tensor('fp16', shape, b''.join(v3r.encode_fp16(v) for v in values))


def _bf16_tensor(shape: tuple[int, ...], values: list[float]) -> Tensor:
    return Tensor('bf16', shape, b''.join(v3r.encode_bf16(v) for v in values))


def _bundles_from_refs(root: Path, refs: dict[str, Tensor]) -> None:
    """Create valid synthetic agree/dist bundles whose GPU outputs match `refs`."""
    tv3.bundles(root)
    plan = json.loads(batches.MANIFEST.read_text(encoding='utf-8'))
    cases = {c['id']: c for p in plan['pairs'] for c in p['cases']}

    for test in tv3.batch('agree')['tests']:
        cid = test['id']
        spec = cases[cid]['outputs'][0]
        fname = spec['name'] + '.tensor'
        ref = refs[f'{cid}/{fname}']
        target = root / 'agree' / cid
        meta = json.loads((target / 'meta.json').read_text(encoding='utf-8'))
        for side in judge.SIDES:
            meta['outputs'][f'{side}/{fname}'] = tv3.write(target / side / fname, ref)
        tv3.write(target / 'meta.json', meta)

    for test in tv3.batch('dist')['tests']:
        cid = test['id']
        spec = cases[cid]['outputs'][0]
        fname = spec['name'] + '.tensor'
        target = root / 'dist' / cid
        meta = json.loads((target / 'meta.json').read_text(encoding='utf-8'))
        outputs = {}
        for rank in range(test['ranks']):
            ref = refs[f'{cid}/rank{rank}/{fname}']
            for side in judge.SIDES:
                key = f'rank{rank}/{side}'
                digest = tv3.write(target / 'out' / key / (ref.sha256() + '.tensor'), ref)
                outputs[key] = digest
        run_rec = dict(status='ok', exit_code=0, rank_status=['ok'] * test['ranks'], outputs=outputs)
        meta['runs'] = [run_rec] * test['repeats']
        meta['distinct'] = {k: {v: test['repeats']} for k, v in outputs.items()}
        tv3.write(target / 'meta.json', meta)


class EncodingHelperTests(unittest.TestCase):
    def test_signed_zeros_infinities_nans_and_overflow(self):
        self.assertEqual(v3r.encode_fp32(-0.0), struct.pack('<I', 0x80000000))
        self.assertEqual(v3r.encode_fp32(float('inf')), struct.pack('<I', 0x7F800000))
        self.assertEqual(v3r.encode_fp32(float('-inf')), struct.pack('<I', 0xFF800000))
        self.assertEqual(v3r.encode_fp32(float('nan')), struct.pack('<I', 0x7FC00000))
        self.assertEqual(v3r.encode_fp32(1e300), struct.pack('<I', 0x7F800000))

        self.assertEqual(v3r.encode_fp16(-0.0), (0x8000).to_bytes(2, 'little'))
        self.assertEqual(v3r.encode_fp16(float('inf')), (0x7C00).to_bytes(2, 'little'))
        self.assertEqual(v3r.encode_fp16(float('-inf')), (0xFC00).to_bytes(2, 'little'))
        self.assertEqual(v3r.encode_fp16(float('nan')), (0x7E00).to_bytes(2, 'little'))
        self.assertEqual(v3r.encode_fp16(100000.0), (0x7C00).to_bytes(2, 'little'))
        self.assertEqual(v3r.encode_fp16(-100000.0), (0xFC00).to_bytes(2, 'little'))

        self.assertEqual(v3r.encode_bf16(-0.0), (0x8000).to_bytes(2, 'little'))
        self.assertEqual(v3r.encode_bf16(float('inf')), (0x7F80).to_bytes(2, 'little'))
        self.assertEqual(v3r.encode_bf16(float('-inf')), (0xFF80).to_bytes(2, 'little'))
        self.assertEqual(v3r.encode_bf16(float('nan')), (0x7FC0).to_bytes(2, 'little'))
        self.assertEqual(v3r.round_bf16(1.0 + 2.0 ** -8), 1.0)
        self.assertEqual(v3r.round_bf16(1.0 + 2.0 ** -7 + 2.0 ** -8), 1.0 + 2.0 ** -6)


class PythonCrosscheckModelTests(unittest.TestCase):
    def test_v31_fp16_roundtrip_and_specials(self):
        x = _fp32_tensor(
            (3, 4),
            [
                2.0, 1.0, 0.0, -1.0,
                1.0, float('nan'), 0.0, -1.0,
                1.0, float('inf'), 0.0, -1.0,
            ],
        )
        y = v3r.crosscheck_v31_python(x)
        vals, _ = interp_compare.decode(y)
        self.assertEqual(y.dtype, 'fp32')
        self.assertEqual(y.shape, (3, 4))

        exp_h = [v3r.round_fp16(v3r.round_fp32(math.exp(d))) for d in (0.0, -1.0, -2.0, -3.0)]
        row_sum = 0.0
        for ev in exp_h:
            row_sum = v3r.round_fp32(row_sum + ev)
        expected_row0 = [v3r.round_fp32(ev / row_sum) for ev in exp_h]
        self.assertEqual(list(vals[:4]), expected_row0)

        no_rt_exp = [math.exp(d) for d in (0.0, -1.0, -2.0, -3.0)]
        no_rt_row0 = [ev / sum(no_rt_exp) for ev in no_rt_exp]
        self.assertNotAlmostEqual(vals[1], no_rt_row0[1], places=5)
        self.assertTrue(all(math.isnan(v) for v in vals[4:8]))
        self.assertTrue(all(math.isnan(v) for v in vals[8:12]))

    def test_v37_allgather_gemm_concrete_and_specials(self):
        a = _fp16_tensor((2, 1, 2), [1.0, 2.0, 3.0, -1.0])
        b = _fp16_tensor(
            (2, 2, 2),
            [
                1.0, 0.5, 2.0, 1.0,
                float('inf'), 0.0, -1.0, 2.0,
            ],
        )
        refs = v3r.crosscheck_v37_python(a, b)
        self.assertEqual(set(refs), {0, 1})
        v0, _ = interp_compare.decode(refs[0])
        self.assertEqual(refs[0].shape, (2, 2))
        self.assertEqual(list(v0), [2.0, 4.0, 2.5, 5.0])
        v1, _ = interp_compare.decode(refs[1])
        self.assertTrue(math.isinf(v1[0]) and v1[0] > 0)
        self.assertEqual(v1[1], 3.0)
        self.assertTrue(math.isinf(v1[2]) and v1[2] > 0)
        self.assertEqual(v1[3], -5.0)

    def test_v38_ring_order_bf16_storage_and_tile_replication(self):
        a_vals = [1.0] * (4 * 4 * 2)
        b_vals = []
        for r in range(4):
            b_vals.extend([2.0, float(r + 1), 2.0 ** -7, 0.0])
        refs = v3r.crosscheck_v38_python(
            _bf16_tensor((4, 4, 2), a_vals),
            _bf16_tensor((4, 2, 2), b_vals),
            block_m=128,
            block_n=256,
        )
        self.assertEqual(set(refs), {0, 1, 2, 3})
        for rank in range(4):
            t = refs[rank]
            self.assertEqual((t.dtype, t.shape), ('bf16', (128, 512)))
            self.assertTrue(judge.replicated(t))
            vals, _ = interp_compare.decode(t)
            self.assertEqual(vals[0], 8.0)
            self.assertEqual(vals[256], 10.0)

    def test_v38_ring_arrival_order_is_non_associative(self):
        per_rank_col0 = [0.5, 0.5, -256.0, 256.0]
        a_vals = [1.0] * (4 * 4 * 1)
        b_vals = []
        for r in range(4):
            b_vals.extend([per_rank_col0[r], 0.0])
        refs = v3r.crosscheck_v38_python(
            _bf16_tensor((4, 4, 1), a_vals),
            _bf16_tensor((4, 1, 2), b_vals),
            block_m=128,
            block_n=256,
        )
        r0_vals, _ = interp_compare.decode(refs[0])
        self.assertEqual(r0_vals[0], 1.0)
        r2_vals, _ = interp_compare.decode(refs[2])
        self.assertEqual(r2_vals[0], 0.0)


class LeanDriverAndJudgeTests(unittest.TestCase):
    py_refs: dict[str, Tensor]

    @classmethod
    def setUpClass(cls) -> None:
        cls.py_refs = v3r.build_python_crosscheck_references(REPO_ROOT, verify_batches=True)

    def test_prepare_lean_spec_covers_all_9_cases_and_21_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = v3r.prepare_lean_spec(root / 'in', root / 'out', repo_root=REPO_ROOT)
            cases = spec['cases']
            self.assertEqual(len(cases), 9)
            out_rels = [o['relpath'] for c in cases for o in c['outputs']]
            self.assertEqual(len(out_rels), 21)
            expected_paths = {
                'V3.1/normal/yReg.tensor',
                'V3.1/rows129/yReg.tensor',
                'V3.1/special/yReg.tensor',
                *(f'V3.7/{c}/rank{r}/C.tensor' for c in ('normal', 'boundary', 'special') for r in range(2)),
                *(f'V3.8/{c}/rank{r}/out.tensor' for c in ('normal', 'boundary', 'special') for r in range(4)),
            }
            self.assertEqual(set(out_rels), expected_paths)
            # Every generated input file matches its pinned SHA-256.
            for c in cases:
                for inp in c['inputs'].values():
                    t = tensorfile.read(Path(inp['path']), inp['sha256'])
                    self.assertEqual((t.dtype, list(t.shape)), (inp['dtype'], inp['shape']))

    def test_missing_lean_binary_fails_loudly_without_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / 'no-such-binary'
            with self.assertRaisesRegex(FileNotFoundError, 'lake build v3-interp-refs'):
                v3r.ensure_lean_binary(missing, build=False)

    def test_evaluate_and_v3_judge_agree_and_detect_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_dir = root / 'ref_out'
            v3r.write_tensor_map(ref_dir, self.py_refs)
            _bundles_from_refs(root, self.py_refs)

            table, passed = judge.build(
                {'agree': root / 'agree', 'dist': root / 'dist'},
                references=ref_dir,
                request_commit=tv3.COMMIT,
            )
            self.assertTrue(passed)
            self.assertEqual(table.count('| agree |'), 9)
            self.assertNotIn('×', table)

            report = v3r.evaluate_against_bundles(
                ref_dir,
                agree_dir=root / 'agree',
                dist_dir=root / 'dist',
                request_commit=tv3.COMMIT,
            )
            self.assertTrue(report['passed'])
            self.assertEqual(len(report['cases']), 9)
            self.assertIn('VeriTile.Interp', report['producer'])
            md = v3r.render_markdown_report(report)
            self.assertEqual(md.count('| `agree` |'), 9)
            self.assertIsNone(re.search(r'\d×', md))
            self.assertNotIn('speedup', md.lower())
            self.assertNotIn('ratio', md.lower())

            # RED check: mutate 1 element -> finding.
            bad_path = root / 'agree/V3.1/normal/candidate/yReg.tensor'
            orig_t = tensorfile.read(bad_path)
            bad_t = Tensor(orig_t.dtype, orig_t.shape, struct.pack('<f', 99.0) + orig_t.data[4:])
            meta_path = root / 'agree/V3.1/normal/meta.json'
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            meta['outputs']['candidate/yReg.tensor'] = tv3.write(bad_path, bad_t)
            tv3.write(meta_path, meta)

            bad_report = v3r.evaluate_against_bundles(
                ref_dir,
                agree_dir=root / 'agree',
                dist_dir=root / 'dist',
                request_commit=tv3.COMMIT,
            )
            self.assertFalse(bad_report['passed'])
            v31_normal = next(c for c in bad_report['cases'] if c['id'] == 'V3.1/normal')
            self.assertTrue(v31_normal['verdict'].startswith('finding —'))

            (root / 'agree/DONE').unlink()
            with self.assertRaisesRegex(ValueError, 'missing DONE'):
                v3r.evaluate_against_bundles(
                    ref_dir,
                    agree_dir=root / 'agree',
                    request_commit=tv3.COMMIT,
                )

    def test_cli_json_crosscheck_and_error_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / 'refs'
            digests_path = root / 'digests.json'

            def _fake_lean(target_dir, **_kwargs):
                digests = v3r.write_tensor_map(target_dir, self.py_refs)
                return digests, {'producer': v3r.LEAN_PRODUCER_LABEL, 'count': len(digests)}

            buf = io.StringIO()
            with patch.object(v3r, 'run_lean_interpreter', side_effect=_fake_lean), \
                    contextlib.redirect_stdout(buf):
                rc = v3r.main([
                    '--out', str(out_dir),
                    '--digests-out', str(digests_path),
                    '--crosscheck-python',
                    '--format', 'json',
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload['count'], 21)
            self.assertEqual(payload['python_crosscheck']['exact_sha256_matches'], 21)
            self.assertEqual(json.loads(digests_path.read_text(encoding='utf-8')), payload['digests'])

            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    v3r.main([])
            self.assertEqual(ctx.exception.code, 2)

    def test_real_lean_binary_smoke_all_three_pairs(self):
        """Exercise the compiled Lean `v3-interp-refs` binary on small inputs for V3.1, V3.7, and V3.8."""
        skip_reason = _lean_binary_smoke_skip_reason()
        if skip_reason is not None:
            self.skipTest(skip_reason)
        self.assertTrue(
            v3r.DEFAULT_LEAN_BIN.is_file(),
            f'VERITILE_REQUIRE_LEAN_BIN=1 requires {v3r.DEFAULT_LEAN_BIN} to exist',
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / 'in'
            out_dir = root / 'out'
            in_dir.mkdir()

            x31 = _fp32_tensor((2, 4), [0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, -1.0])
            x31_p = in_dir / 'x31.tensor'
            x31_sha = tensorfile.write(x31_p, x31)

            a37 = _fp16_tensor((2, 1, 2), [1.0, 2.0, 3.0, -1.0])
            b37 = _fp16_tensor((2, 2, 2), [1.0, 0.5, 2.0, 1.0, 0.5, 1.0, -1.0, 2.0])
            a37_p, b37_p = in_dir / 'a37.tensor', in_dir / 'b37.tensor'
            a37_sha, b37_sha = tensorfile.write(a37_p, a37), tensorfile.write(b37_p, b37)

            a38 = _bf16_tensor((4, 4, 1), [1.0] * 16)
            b38 = _bf16_tensor((4, 1, 2), [0.5, 1.0, 0.5, 2.0, -256.0, 3.0, 256.0, 4.0])
            a38_p, b38_p = in_dir / 'a38.tensor', in_dir / 'b38.tensor'
            a38_sha, b38_sha = tensorfile.write(a38_p, a38), tensorfile.write(b38_p, b38)

            spec = {
                'cases': [
                    {
                        'id': 'V3.1/smoke',
                        'pair': 'V3.1',
                        'launch': {'B': 4},
                        'inputs': {'xReg': {'path': str(x31_p), 'dtype': 'fp32', 'shape': [2, 4], 'sha256': x31_sha}},
                        'outputs': [{'relpath': 'v31.tensor', 'path': str(out_dir / 'v31.tensor'),
                                     'dtype': 'fp32', 'shape': [2, 4], 'sentinel': '0x7fc0dead'}],
                    },
                    {
                        'id': 'V3.7/smoke',
                        'pair': 'V3.7',
                        'launch': {'BLOCK_M': 2, 'BLOCK_N': 2, 'BLOCK_K': 2},
                        'inputs': {
                            'A': {'path': str(a37_p), 'dtype': 'fp16', 'shape': [2, 1, 2], 'sha256': a37_sha},
                            'B': {'path': str(b37_p), 'dtype': 'fp16', 'shape': [2, 2, 2], 'sha256': b37_sha},
                        },
                        'outputs': [
                            {'relpath': f'v37_r{r}.tensor', 'path': str(out_dir / f'v37_r{r}.tensor'),
                             'dtype': 'fp16', 'shape': [2, 2], 'sentinel': '0x7ead'}
                            for r in range(2)
                        ],
                    },
                    {
                        'id': 'V3.8/smoke',
                        'pair': 'V3.8',
                        'launch': {'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64},
                        'inputs': {
                            'A': {'path': str(a38_p), 'dtype': 'bf16', 'shape': [4, 4, 1], 'sha256': a38_sha},
                            'B': {'path': str(b38_p), 'dtype': 'bf16', 'shape': [4, 1, 2], 'sha256': b38_sha},
                        },
                        'outputs': [
                            {'relpath': f'v38_r{r}.tensor', 'path': str(out_dir / f'v38_r{r}.tensor'),
                             'dtype': 'bf16', 'shape': [128, 512], 'sentinel': '0x7fcd'}
                            for r in range(4)
                        ],
                    },
                ]
            }
            spec_p = root / 'spec.json'
            spec_p.write_text(json.dumps(spec), encoding='utf-8')
            proc = subprocess.run(
                [str(v3r.DEFAULT_LEAN_BIN), str(spec_p)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads(proc.stdout)
            self.assertEqual(res['count'], 7)

            # Verify Lean outputs match Python cross-check outputs on all 3 pairs.
            y31_lean = tensorfile.read(out_dir / 'v31.tensor', res['digests']['v31.tensor'])
            self.assertTrue(interp_compare.compare(y31_lean, v3r.crosscheck_v31_python(x31))['passed'])

            py37 = v3r.crosscheck_v37_python(a37, b37)
            for r in range(2):
                t = tensorfile.read(out_dir / f'v37_r{r}.tensor', res['digests'][f'v37_r{r}.tensor'])
                self.assertEqual(t.sha256(), py37[r].sha256())

            py38 = v3r.crosscheck_v38_python(a38, b38, block_m=128, block_n=256)
            for r in range(4):
                t = tensorfile.read(out_dir / f'v38_r{r}.tensor', res['digests'][f'v38_r{r}.tensor'])
                self.assertEqual(t.sha256(), py38[r].sha256())

    def test_no_lean_ignores_stale_seed_binary_and_require_lean_enforces_binary(self):
        """#2384: --no-lean (VERITILE_NO_LEAN=1) ignores a stale/broken binary; Lean path requires a working binary."""
        with tempfile.TemporaryDirectory() as tmp:
            stale_bin = Path(tmp) / 'v3-interp-refs'
            stale_bin.write_text('#!/usr/bin/env bash\necho "stale broken seed binary" >&2\nexit 99\n', encoding='utf-8')
            stale_bin.chmod(stale_bin.stat().st_mode | stat.S_IXUSR)
            missing_bin = Path(tmp) / 'missing-v3-interp-refs'

            with patch.object(v3r, 'DEFAULT_LEAN_BIN', stale_bin):
                with patch.dict(os.environ, {'VERITILE_NO_LEAN': '1'}, clear=False):
                    self.assertIsNotNone(_lean_binary_smoke_skip_reason())
                    with self.assertRaises(unittest.SkipTest):
                        self.test_real_lean_binary_smoke_all_three_pairs()

                with patch.dict(
                    os.environ,
                    {'VERITILE_NO_LEAN': '0', 'VERITILE_REQUIRE_LEAN_BIN': '1'},
                    clear=False,
                ):
                    self.assertIsNone(_lean_binary_smoke_skip_reason())
                    with self.assertRaises(AssertionError):
                        self.test_real_lean_binary_smoke_all_three_pairs()

            with patch.object(v3r, 'DEFAULT_LEAN_BIN', missing_bin):
                with patch.dict(
                    os.environ,
                    {'VERITILE_NO_LEAN': '0', 'VERITILE_REQUIRE_LEAN_BIN': '1'},
                    clear=False,
                ):
                    self.assertIsNone(_lean_binary_smoke_skip_reason())
                    with self.assertRaises(AssertionError):
                        self.test_real_lean_binary_smoke_all_three_pairs()

    def test_local_gate_orders_equiv_tests_after_v3_interp_refs_build(self):
        """#2384: local_gate.sh runs scripts/equiv tests after building v3-interp-refs (Lean) and includes them in --no-lean."""
        equiv_cmd = 'python3 -B -m unittest discover -s scripts/equiv -p test_*.py'
        build_cmd = 'lake build tests.lean.equiv.V3InterpReferences v3-interp-refs'

        no_lean_list = subprocess.run(
            ['bash', str(REPO_ROOT / 'scripts/local_gate.sh'), '--list', '--no-lean'],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=True,
        ).stdout.splitlines()
        self.assertIn(equiv_cmd, no_lean_list)

        lean_list = subprocess.run(
            ['bash', str(REPO_ROOT / 'scripts/local_gate.sh'), '--list'],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=True,
        ).stdout.splitlines()
        self.assertIn(build_cmd, lean_list)
        self.assertIn(equiv_cmd, lean_list)
        self.assertGreater(lean_list.index(equiv_cmd), lean_list.index(build_cmd))


if __name__ == '__main__':
    unittest.main()
