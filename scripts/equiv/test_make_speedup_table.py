"""CPU-only unit tests for scripts/equiv/make_speedup_table.py (#259)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
BATCHES_DIR = REPO_ROOT / 'experiments/interp_gpu/batches'

for _p in (str(SCRIPTS_DIR), str(BATCHES_DIR), str(SCRIPTS_DIR / 'equiv')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_speedup_table as mst  # noqa: E402
import test_v3_judge as tv3  # noqa: E402
import v3_batches as batches  # noqa: E402

REQ_COMMIT = 'a' * 40
RES_COMMIT = 'b' * 40


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def _make_rank_timing_bundle(
    root: Path,
    opt: str,
    request: dict,
    *,
    orig_base_s: float,
    cand_base_s: float,
    request_commit: str = REQ_COMMIT,
) -> Path:
    """Create a valid synthetic protocol-2 distributed timing bundle."""
    test, = request['tests']
    n = test['ranks']
    dist_dir = root / 'dist'
    dist_env = json.loads((dist_dir / 'env.json').read_text(encoding='utf-8'))
    dist_meta = json.loads((dist_dir / test['id'] / 'meta.json').read_text(encoding='utf-8'))

    machine = dict(dist_env, gpus=dist_env['gpus'][:n])
    facts = dict(dist_meta['platform'])
    transport_rep0 = facts['nvshmem_transport'][0][:n]
    sliced_platform = {
        'devices': facts['devices'][:n],
        'nvshmem_transport': [transport_rep0],
    }
    for key, val in facts.items():
        if key in ('devices', 'nvshmem_transport'):
            continue
        if isinstance(val, dict):
            sliced_platform[key] = {
                pair: v for pair, v in val.items() if max(map(int, pair.split('->'))) < n
            }
        else:
            sliced_platform[key] = val

    rank_timing = []
    for rank in range(n):
        orig_samples = [orig_base_s + (i * 1e-7) + (rank * 1e-6) for i in range(51)]
        cand_samples = [cand_base_s + (i * 1e-7) + (rank * 1e-6) for i in range(51)]
        rank_timing.append({
            'rank': rank,
            'ranks': n,
            'device_model': machine['gpus'][rank]['name'],
            'launch': test['launch'],
            'order': ['original', 'candidate'],
            'warmup': 10,
            'repeats': 51,
            'active': None,
            'timing': {
                'original': {
                    'warmup_wall_times_s': [orig_base_s * 2.0] * 10,
                    'wall_times_s': orig_samples,
                    'median_s': median(orig_samples),
                },
                'candidate': {
                    'warmup_wall_times_s': [cand_base_s * 2.0] * 10,
                    'wall_times_s': cand_samples,
                    'median_s': median(cand_samples),
                },
            },
        })

    bundle_dir = root / opt
    _write_json(bundle_dir / 'env.json', machine)
    _write_json(bundle_dir / 'manifest.json', {
        'protocol': request['protocol'],
        'batch_id': request['batch_id'],
        'mode': request['mode'],
        'request_commit': request_commit,
        'env_mismatch': [],
        'limits_exceeded': [],
        'tests': {test['id']: 'ok'},
    })
    _write_json(bundle_dir / test['id'] / 'meta.json', {
        'id': test['id'],
        'status': 'ok',
        'ranks': n,
        'launcher': test['launcher'],
        'repeats': 1,
        'inputs': {
            p['name']: {'expected_sha256': p['sha256'], 'sha256': p['sha256'], 'match': True}
            for p in test['inputs']
        },
        'platform': sliced_platform,
        'runs': [{
            'status': 'ok',
            'exit_code': 0,
            'rank_status': ['ok'] * n,
            'rank_timing': rank_timing,
        }],
    })
    (bundle_dir / 'DONE').write_text('ok\n', encoding='utf-8')
    return bundle_dir


def _build_all_synthetic_bundles(root: Path) -> dict[str, Path]:
    tv3.bundles(root)
    paths = {
        'agree': root / 'agree',
        'timing': root / 'timing',
        'dist': root / 'dist',
        'references': root / 'refs',
    }
    plan = json.loads(batches.MANIFEST.read_text(encoding='utf-8'))
    rank_reqs = dict(batches.rank_requests(plan))
    paths['t07'] = _make_rank_timing_bundle(
        root, 't07', rank_reqs['t07'],
        orig_base_s=0.000200, cand_base_s=0.000100, request_commit=tv3.COMMIT,
    )
    paths['t08'] = _make_rank_timing_bundle(
        root, 't08', rank_reqs['t08'],
        orig_base_s=0.000400, cand_base_s=0.000300, request_commit=tv3.COMMIT,
    )
    return paths


class MakeSpeedupTableTests(unittest.TestCase):
    def test_extracts_theorem_assumptions_from_real_lean_sources(self):
        plan = json.loads((REPO_ROOT / 'bench/equiv/speedup/manifest.json').read_text(encoding='utf-8'))
        by_pair = {
            p['id']: mst.theorem_assumptions(REPO_ROOT, p['proof'], p['theorem'])
            for p in plan['pairs']
        }
        self.assertEqual(by_pair['V3.1'], [])
        self.assertEqual(by_pair['V3.7'], [])
        self.assertEqual(by_pair['V3.8'], ['A24 (`t08_ring_wait_acquire`)'])

    def test_regenerates_deterministically_from_raw_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = _build_all_synthetic_bundles(root)
            argv = [
                '--agree', str(paths['agree']),
                '--timing', str(paths['timing']),
                '--dist', str(paths['dist']),
                '--t07', str(paths['t07']),
                '--t08', str(paths['t08']),
                '--request-commit', tv3.COMMIT,
                '--timing-results-commit', RES_COMMIT,
            ]
            out1 = root / 'results1.md'
            out2 = root / 'results2.md'
            self.assertEqual(mst.main([*argv, '--output', str(out1)]), 0)
            self.assertEqual(mst.main([*argv, '--output', str(out2)]), 0)
            text1 = out1.read_text(encoding='utf-8')
            self.assertEqual(text1, out2.read_text(encoding='utf-8'))

            # Check mode accepts exact match and rejects stale content.
            self.assertEqual(mst.main([*argv, '--check', str(out1)]), 0)
            out2.write_text(text1.replace('0.20350', '0.99999', 1), encoding='utf-8')
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc = mst.main([*argv, '--check', str(out2)])
            self.assertEqual(rc, 1)

            # Verify required columns, theorem names, assumptions, and withheld speedup.
            self.assertIn('| Pair | Equivalence theorem | Assumptions | Original / candidate median (ms) | Speedup |', text1)
            self.assertIn('VeriTile.Bench.Equiv.SoftmaxFusion.four_pass_equiv_fused', text1)
            self.assertIn('VeriTile.Bench.Equiv.AgGemmOverlap.ag_gemm_overlap_equiv_seq', text1)
            self.assertIn('VeriTile.Bench.Equiv.GemmRsOverlap.gemm_rs_overlap_equiv', text1)
            self.assertIn('A24 (`t08_ring_wait_acquire`)', text1)
            self.assertEqual(text1.count(f'| {mst.WITHHELD_SPEEDUP} |'), 3)
            self.assertNotIn('× (measured configuration only)', text1)
            self.assertIn('makes no claim beyond that configuration', text1)

    def test_withholds_speedup_until_references_and_signoff_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = _build_all_synthetic_bundles(root)
            base_argv = [
                '--agree', str(paths['agree']),
                '--timing', str(paths['timing']),
                '--dist', str(paths['dist']),
                '--t07', str(paths['t07']),
                '--t08', str(paths['t08']),
                '--request-commit', tv3.COMMIT,
            ]
            # --allow-speedup without --references must fail.
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc = mst.main([*base_argv, '--allow-speedup'])
            self.assertEqual(rc, 2)
            self.assertIn('--allow-speedup requires --references', buf.getvalue())

            # --references without --allow-speedup still keeps every speedup cell withheld.
            out_withheld = root / 'withheld.md'
            self.assertEqual(
                mst.main([*base_argv, '--references', str(paths['references']), '--output', str(out_withheld)]),
                0,
            )
            text_w = out_withheld.read_text(encoding='utf-8')
            self.assertEqual(text_w.count(f'| {mst.WITHHELD_SPEEDUP} |'), 3)

            # Both --references and --allow-speedup unlock measured-only ratios.
            out_unlocked = root / 'unlocked.md'
            self.assertEqual(
                mst.main([
                    *base_argv,
                    '--references', str(paths['references']),
                    '--allow-speedup',
                    '--output', str(out_unlocked),
                ]),
                0,
            )
            text_u = out_unlocked.read_text(encoding='utf-8')
            self.assertEqual(text_u.count('× (measured configuration only)'), 3)

    def test_rejects_missing_done_or_bad_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = _build_all_synthetic_bundles(root)
            (paths['timing'] / 'DONE').unlink()
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc = mst.main([
                    '--agree', str(paths['agree']),
                    '--timing', str(paths['timing']),
                    '--request-commit', tv3.COMMIT,
                ])
            self.assertEqual(rc, 2)
            self.assertIn('missing DONE', buf.getvalue())

    def test_committed_results_md_matches_manifest_and_policy(self):
        results_path = REPO_ROOT / 'bench/equiv/speedup/results.md'
        self.assertTrue(results_path.is_file(), 'bench/equiv/speedup/results.md must exist')
        text = results_path.read_text(encoding='utf-8')

        # All three pairs, exact Lean theorems, exact assumptions, exact judged medians.
        for expected in (
            '| Pair | Equivalence theorem | Assumptions | Original / candidate median (ms) | Speedup |',
            'VeriTile.Bench.Equiv.SoftmaxFusion.four_pass_equiv_fused',
            'VeriTile.Bench.Equiv.AgGemmOverlap.ag_gemm_overlap_equiv_seq',
            'VeriTile.Bench.Equiv.GemmRsOverlap.gemm_rs_overlap_equiv',
            'A24 (`t08_ring_wait_acquire`)',
            '`0.06314` / `0.03022`',
            '`0.15305` / `0.12114`',
            '`0.30702` / `0.30809`',
            '9cf1c9501f8f43f3bfec1df85ae19857aae70a2f',
            'a41336dc54b7ea176761d50adf0f4cc186f7ae83',
            '7872ac3f4076f21be3517626432493498cecf61b',
            '7d3daababd49cd256ef67bc1cf0682db6dada144',
            '83199d602e7affd0076ca0ff89db386d44f92e4e',
            'makes no claim beyond that configuration',
        ):
            self.assertIn(expected, text)

        # Every pair's Speedup cell is strictly withheld; zero released ratios.
        self.assertEqual(text.count(f'| {mst.WITHHELD_SPEEDUP} |'), 3)
        self.assertNotIn('× (measured configuration only)', text)


if __name__ == '__main__':
    unittest.main()
