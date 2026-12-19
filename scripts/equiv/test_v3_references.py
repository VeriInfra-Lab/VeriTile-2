"""CPU-only unit tests for scripts/equiv/v3_references.py (#2234)."""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import re
import struct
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

    # Replace agree outputs with the reference tensors and update meta.json digests.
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

    # Replace dist outputs per rank with the reference tensors and update meta.json.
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
        # Ties-to-even on bfloat16 halfway point: 1.0 + 2^-8 rounds to even (1.0),
        # while 1.0 + 2^-7 + 2^-8 rounds up to 1.0 + 2^-6.
        self.assertEqual(v3r.round_bf16(1.0 + 2.0 ** -8), 1.0)
        self.assertEqual(v3r.round_bf16(1.0 + 2.0 ** -7 + 2.0 ** -8), 1.0 + 2.0 ** -6)


class KernelReferenceUnitTests(unittest.TestCase):
    def test_v31_fp16_roundtrip_and_specials(self):
        # Row 0: [2.0, 1.0, 0.0, -1.0] exercises FP16 round-trip on exp(-1), exp(-2), exp(-3).
        # Row 1: contains NaN -> all outputs NaN.
        # Row 2: contains +inf -> all outputs NaN (+inf - +inf = NaN).
        x = _fp32_tensor(
            (3, 4),
            [
                2.0, 1.0, 0.0, -1.0,
                1.0, float('nan'), 0.0, -1.0,
                1.0, float('inf'), 0.0, -1.0,
            ],
        )
        y = v3r.compute_v31_reference(x)
        vals, _ = interp_compare.decode(y)
        self.assertEqual(y.dtype, 'fp32')
        self.assertEqual(y.shape, (3, 4))

        # Verify exact FP16 round-trip on row 0 (distinct from unrounded FP32 softmax).
        exp_h = [v3r.round_fp16(v3r.round_fp32(math.exp(d))) for d in (0.0, -1.0, -2.0, -3.0)]
        row_sum = 0.0
        for ev in exp_h:
            row_sum = v3r.round_fp32(row_sum + ev)
        expected_row0 = [v3r.round_fp32(ev / row_sum) for ev in exp_h]
        self.assertEqual(list(vals[:4]), expected_row0)

        no_rt_exp = [math.exp(d) for d in (0.0, -1.0, -2.0, -3.0)]
        no_rt_row0 = [ev / sum(no_rt_exp) for ev in no_rt_exp]
        self.assertNotAlmostEqual(vals[1], no_rt_row0[1], places=5)

        # Rows 1 and 2 must be all-NaN.
        self.assertTrue(all(math.isnan(v) for v in vals[4:8]))
        self.assertTrue(all(math.isnan(v) for v in vals[8:12]))

    def test_v37_allgather_gemm_concrete_and_specials(self):
        # 2 ranks, rows=1 per rank -> AG has shape (2, 2); N_per_rank=2, K=2.
        a = _fp16_tensor((2, 1, 2), [1.0, 2.0, 3.0, -1.0])
        b = _fp16_tensor(
            (2, 2, 2),
            [
                1.0, 0.5, 2.0, 1.0,          # rank 0 B (2x2)
                float('inf'), 0.0, -1.0, 2.0,  # rank 1 B (2x2): col 0 has inf*1 + 0*2 = +inf
            ],
        )
        refs = v3r.compute_v37_references(a, b)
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
        # Construct a 4-rank, K=2 instance where intermediate BF16 storage matters:
        # Rank 0..3 each compute a logical [4, 2] dot product, serialized to bf16, then
        # summed in ring arrival order (s+3)%4 -> (s+2)%4 -> (s+1)%4 -> s.
        # Choose A[r, s, :] = [1.0, 1.0], B[r, :, 0] = [1.0, 2^-8] (exact in bf16? 2^-8 is exact!),
        # so K19 dot = 1.0 + 2^-8 which rounds to 1.0 in bf16 (ties-to-even), whereas unrounded
        # 4*(1 + 2^-8) = 4 + 2^-6 = 4.015625 (distinct from 4.0 in bf16? Wait: 4.0 + 2^-5 = 4.03125;
        # use 1.0 + 2^-8 on 4 ranks vs 1.0 + 2^-7: let's use 1.0 and 0.00390625 = 2^-8 across K=2,
        # and make rank 0..3 each have 2^-8 -> bf16(1.0 + 2^-8) = 1.0, sum = 4.0;
        # with K=2 and 2.0 + 2^-7 = 2.0078125 (rounds to 2.0 in bf16), 4 ranks give 8.0 vs 8.03125!).
        a_vals = []
        for _r in range(4):
            for _s in range(4):
                a_vals.extend([1.0, 1.0])
        b_vals = []
        for r in range(4):
            # K=2, logical_cols=2: k=0 -> [2.0, float(r+1)], k=1 -> [2^-7, 0.0]
            b_vals.extend([2.0, float(r + 1), 2.0 ** -7, 0.0])
        a = _bf16_tensor((4, 4, 2), a_vals)
        b = _bf16_tensor((4, 2, 2), b_vals)
        refs = v3r.compute_v38_references(a, b, block_m=128, block_n=256)
        self.assertEqual(set(refs), {0, 1, 2, 3})
        for rank in range(4):
            t = refs[rank]
            self.assertEqual((t.dtype, t.shape), ('bf16', (128, 512)))
            self.assertTrue(judge.replicated(t))
            vals, _ = interp_compare.decode(t)
            # Column 0: bf16(2.0 + 2^-7) = 2.0 per rank -> ring sum = 8.0 (unrounded would be 8.03125 -> 8.0625/8.0).
            self.assertEqual(vals[0], 8.0)
            # Column 1: 1 + 2 + 3 + 4 = 10.0.
            self.assertEqual(vals[256], 10.0)

    def test_v38_ring_arrival_order_is_non_associative(self):
        # For rank 0 (owner=0), ring arrival order is rank 3 -> rank 2 -> rank 1 -> rank 0:
        #   step 0: p0 = g[3] = 256.0
        #   step 1: p1 = bf16(g[2] + p0) = bf16(-256.0 + 256.0) = 0.0
        #   step 2: p2 = bf16(g[1] + p1) = bf16(0.5 + 0.0) = 0.5
        #   step 3: out = bf16(g[0] + p2) = bf16(0.5 + 0.5) = 1.0
        # Whereas starting from rank 0 -> 1 -> 2 -> 3 would give bf16(256.0 + 0.5) = 256.0,
        # losing the 0.5 terms!
        per_rank_col0 = [0.5, 0.5, -256.0, 256.0]
        a_vals = [1.0] * (4 * 4 * 1)
        b_vals = []
        for r in range(4):
            b_vals.extend([per_rank_col0[r], 0.0])
        refs = v3r.compute_v38_references(
            _bf16_tensor((4, 4, 1), a_vals),
            _bf16_tensor((4, 1, 2), b_vals),
            block_m=128,
            block_n=256,
        )
        r0_vals, _ = interp_compare.decode(refs[0])
        self.assertEqual(r0_vals[0], 1.0)
        # For rank 2 (owner=2), ring order is rank 1 (0.5) -> rank 0 (0.5) -> rank 3 (256.0) -> rank 2 (-256.0):
        #   0.5 + 0.5 = 1.0; bf16(256.0 + 1.0) = 256.0 (since ULP at 256 in bf16 is 2.0, tie-to-even!);
        #   256.0 + (-256.0) = 0.0 != 1.0!
        r2_vals, _ = interp_compare.decode(refs[2])
        self.assertEqual(r2_vals[0], 0.0)


class FullManifestAndCliTests(unittest.TestCase):
    refs: dict[str, Tensor]

    @classmethod
    def setUpClass(cls) -> None:
        cls.refs = v3r.build_all_references(REPO_ROOT, verify_batches=True)

    def test_all_21_references_valid_deterministic_and_layout_checked(self):
        self.assertEqual(len(self.refs), 21)
        expected_paths = {
            'V3.1/normal/yReg.tensor',
            'V3.1/rows129/yReg.tensor',
            'V3.1/special/yReg.tensor',
            *(f'V3.7/{c}/rank{r}/C.tensor' for c in ('normal', 'boundary', 'special') for r in range(2)),
            *(f'V3.8/{c}/rank{r}/out.tensor' for c in ('normal', 'boundary', 'special') for r in range(4)),
        }
        self.assertEqual(set(self.refs), expected_paths)

        # V3.8 normal and boundary match the exact H800 bf16 outputs bit-for-bit across all 4 ranks.
        expected_v38_prefixes = {
            'V3.8/normal/rank0/out.tensor': 'e1f5f80d4bb9',
            'V3.8/normal/rank1/out.tensor': '11620101aa78',
            'V3.8/normal/rank2/out.tensor': 'fa9b8780605e',
            'V3.8/normal/rank3/out.tensor': '0642d5dec556',
            'V3.8/boundary/rank0/out.tensor': '71511f5edc0f',
            'V3.8/boundary/rank1/out.tensor': 'dd22d4e21746',
            'V3.8/boundary/rank2/out.tensor': 'b925a60ad886',
            'V3.8/boundary/rank3/out.tensor': '25365d181672',
        }
        for rel, prefix in expected_v38_prefixes.items():
            self.assertTrue(
                self.refs[rel].sha256().startswith(prefix),
                f'{rel}: got {self.refs[rel].sha256()[:12]}, expected prefix {prefix}',
            )

        # Writing twice produces byte-identical digests.
        with tempfile.TemporaryDirectory() as tmp:
            d1 = v3r.write_references(Path(tmp) / 'r1', self.refs)
            d2 = v3r.write_references(Path(tmp) / 'r2', self.refs)
            self.assertEqual(d1, d2)

    def test_evaluate_and_v3_judge_agree_and_detect_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_dir = root / 'ref_out'
            v3r.write_references(ref_dir, self.refs)
            _bundles_from_refs(root, self.refs)

            # Unmodified v3_judge.py --references reports agree on all 9 cases.
            table, passed = judge.build(
                {'agree': root / 'agree', 'dist': root / 'dist'},
                references=ref_dir,
                request_commit=tv3.COMMIT,
            )
            self.assertTrue(passed)
            self.assertEqual(table.count('| agree |'), 9)
            self.assertNotIn('×', table)

            # evaluate_against_bundles reports agree on all 9 cases and never emits speedup ratios.
            report = v3r.evaluate_against_bundles(
                ref_dir,
                agree_dir=root / 'agree',
                dist_dir=root / 'dist',
                request_commit=tv3.COMMIT,
            )
            self.assertTrue(report['passed'])
            self.assertEqual(len(report['cases']), 9)
            md = v3r.render_markdown_report(report)
            self.assertEqual(md.count('| `agree` |'), 9)
            self.assertIsNone(re.search(r'\d×', md))
            self.assertNotIn('speedup', md.lower())
            self.assertNotIn('ratio', md.lower())

            # Corrupt one candidate cell in V3.1/normal -> evaluate_against_bundles reports finding.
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

            # Missing DONE fails with ValueError (CLI exit 2).
            (root / 'agree/DONE').unlink()
            with self.assertRaisesRegex(ValueError, 'missing DONE'):
                v3r.evaluate_against_bundles(
                    ref_dir,
                    agree_dir=root / 'agree',
                    request_commit=tv3.COMMIT,
                )

    def test_cli_json_and_error_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / 'refs'
            digests_path = root / 'digests.json'
            buf = io.StringIO()
            with patch.object(v3r, 'build_all_references', return_value=self.refs), \
                    contextlib.redirect_stdout(buf):
                rc = v3r.main(['--out', str(out_dir), '--digests-out', str(digests_path), '--format', 'json'])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload['count'], 21)
            self.assertEqual(json.loads(digests_path.read_text(encoding='utf-8')), payload['digests'])

            # Missing required CLI args exits with argparse error code 2.
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    v3r.main([])
            self.assertEqual(ctx.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
