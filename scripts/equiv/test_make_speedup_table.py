"""CPU-only unit tests for scripts/equiv/make_speedup_table.py (#259)."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
from statistics import median
import stat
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
import v3_references as v3r  # noqa: E402

REQ_COMMIT = 'a' * 40
RES_COMMIT = 'b' * 40
TOTAL_SUMMARY_ROWS = 3 + len(mst.BATCH_I_SPECS)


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


def _make_batch_i_bundle(
    dest: Path,
    batch_id: str,
    *,
    request_commit: str = REQ_COMMIT,
    failed_test_id: str | None = None,
) -> Path:
    """Create a valid synthetic protocol-1 raw result bundle for a Batch I batch."""
    req = json.loads((BATCHES_DIR / batch_id / 'batch.json').read_text(encoding='utf-8'))
    gpus_n = req['requires']['gpus']
    env_name = req['requires']['env']
    versions: dict[str, str] = {'torch': '2.9.1+cu126'}
    if env_name == 'triton':
        versions['triton'] = '3.5.1'
    elif env_name in ('tilelang', 'tilescale'):
        versions['tilelang'] = '0.1.7+git71e7145'
    elif env_name == 'triton-dist':
        versions['triton'] = '3.7.1'
        versions['triton_dist'] = '3.7.1+git7908e4ea'
        versions['nvshmem_library'] = '3.6.5'
        versions['nvshmem_bindings'] = '0.3.0'

    machine = {
        'gpus': [{'index': i, 'name': 'NVIDIA H800 PCIe', 'sm': 90} for i in range(gpus_n)],
        'driver': '565.57.01',
        'cuda': '12.6',
        'python': '3.11.17',
        'versions': versions,
    }
    test_statuses: dict[str, str] = {}
    for t in req['tests']:
        tid = t['id']
        st = 'runtime_error' if tid == failed_test_id else 'ok'
        test_statuses[tid] = st
        _write_json(dest / tid / 'meta.json', {'id': tid, 'status': st})

    _write_json(dest / 'env.json', machine)
    _write_json(dest / 'manifest.json', {
        'protocol': req['protocol'],
        'batch_id': batch_id,
        'mode': req['mode'],
        'request_commit': request_commit,
        'env_mismatch': [],
        'limits_exceeded': [],
        'tests': test_statuses,
    })
    (dest / 'DONE').write_text('ok\n', encoding='utf-8')
    return dest


def _make_stub_lean_bin(dest_dir: Path, precomputed_refs_dir: Path, marker_path: Path) -> Path:
    """Create an executable stub for `v3-interp-refs` that copies precomputed reference tensors."""
    stub_path = dest_dir / 'stub-v3-interp-refs'
    script = (
        f'#!{sys.executable}\n'
        'import json, shutil, sys\n'
        'from pathlib import Path\n'
        'spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))\n'
        'digests_path = Path(sys.argv[2])\n'
        f'src_root = Path({str(precomputed_refs_dir)!r})\n'
        f'Path({str(marker_path)!r}).write_text("invoked\\n", encoding="utf-8")\n'
        f'sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n'
        'from interp import tensorfile\n'
        'digests = {}\n'
        'for case in spec["cases"]:\n'
        '    for out in case["outputs"]:\n'
        '        rel = out["relpath"]\n'
        '        dst = Path(out["path"])\n'
        '        dst.parent.mkdir(parents=True, exist_ok=True)\n'
        '        shutil.copyfile(src_root / rel, dst)\n'
        '        digests[rel] = tensorfile.read(dst).sha256()\n'
        'digests_path.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\\n", encoding="utf-8")\n'
        'print(json.dumps({"producer": "stub", "count": len(digests), "digests": digests}))\n'
    )
    stub_path.write_text(script, encoding='utf-8')
    stub_path.chmod(stub_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return stub_path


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

        # Batch I proofs: both explicit Assumption.* binders and #print_trust_assumptions guards.
        self.assertEqual(
            mst.theorem_assumptions(
                REPO_ROOT,
                'bench/equiv/overlap/AllGatherGemm.lean',
                'VeriTile.Bench.Equiv.Overlap.AllGatherGemm.t07_tileScale_agGemm_distCrossFrontendEquiv',
            ),
            ['`same_rank_current_stream_order`'],
        )
        self.assertEqual(
            mst.theorem_assumptions(
                REPO_ROOT,
                'bench/equiv/overlap/GemmReduceScatter.lean',
                'VeriTile.Bench.Equiv.Overlap.GemmReduceScatter.t08_ringN_tileScale_distCrossFrontendEquiv',
            ),
            ['A24 (`t08_ring_wait_acquire`)'],
        )
        self.assertEqual(
            mst.theorem_assumptions(
                REPO_ROOT,
                'bench/equiv/moe_allgather_group_gemm/Equiv.lean',
                'VeriTile.Bench.TileScale.GroupGemm.rank_equiv',
            ),
            ['A20 (`d6_fixed_allgather_gathered`)'],
        )
        self.assertEqual(
            mst.theorem_assumptions(
                REPO_ROOT,
                'bench/equiv/moe_all_to_all/Equiv.lean',
                'VeriTile.Bench.Equiv.MoeAllToAll.triton_tilescale_all_to_all_crossFrontendEquiv',
            ),
            ['`same_rank_current_stream_order`', '`same_rank_stream_join_order`'],
        )
        self.assertEqual(
            mst.theorem_assumptions(
                REPO_ROOT,
                'bench/dist/p2p/Kernels.lean',
                'VeriTile.Bench.P2P.checked_copy',
            ),
            [],
        )

    def test_every_batch_i_manifest_judge_report_and_theorem_exists(self):
        families = [str(s['family']) for s in mst.BATCH_I_SPECS]
        self.assertEqual(families.count('K-L'), 3)
        self.assertEqual(families.count('K-S'), 6)
        self.assertEqual(families.count('MoE'), 2)
        self.assertEqual(len(mst.BATCH_I_SPECS), 11)

        labels = mst.load_assumption_labels()
        for spec in mst.BATCH_I_SPECS:
            bid = str(spec['batch_id'])
            batch_path = BATCHES_DIR / bid / 'batch.json'
            judge_path = BATCHES_DIR / bid / 'judge.py'
            report_path = REPO_ROOT / str(spec['report'])
            self.assertTrue(batch_path.is_file(), f'missing {batch_path}')
            self.assertTrue(judge_path.is_file(), f'missing {judge_path}')
            self.assertTrue(report_path.is_file(), f'missing {report_path}')
            req = json.loads(batch_path.read_text(encoding='utf-8'))
            self.assertEqual(req['batch_id'], bid)
            self.assertGreater(len(req['tests']), 0)
            for thm_full, proof_rel in spec['theorems']:
                self.assertTrue((REPO_ROOT / proof_rel).is_file(), f'missing {proof_rel}')
                # Raises ValueError if theorem symbol does not exist in proof_rel.
                mst.theorem_assumptions(REPO_ROOT, proof_rel, thm_full, labels)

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

            # Verify required columns, theorem names, assumptions, Batch I pending rows, and withheld speedup.
            self.assertIn('| Pair | Equivalence theorem | Assumptions | Original / candidate median (ms) | Speedup |', text1)
            self.assertIn('VeriTile.Bench.Equiv.SoftmaxFusion.four_pass_equiv_fused', text1)
            self.assertIn('VeriTile.Bench.Equiv.AgGemmOverlap.ag_gemm_overlap_equiv_seq', text1)
            self.assertIn('VeriTile.Bench.Equiv.GemmRsOverlap.gemm_rs_overlap_equiv', text1)
            self.assertIn('A24 (`t08_ring_wait_acquire`)', text1)
            self.assertEqual(text1.count(f'| {mst.WITHHELD_SPEEDUP} |'), TOTAL_SUMMARY_ROWS)
            self.assertEqual(text1.count(f'| {mst.PENDING_GPU_RUN} | {mst.WITHHELD_SPEEDUP} |'), len(mst.BATCH_I_SPECS))
            self.assertIn('GPU agreement is `pair match only`', text1)
            self.assertIn('makes no claim beyond that configuration', text1)

    def test_always_withholds_speedup_with_or_without_references(self):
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
            # Without --references: every Speedup cell is strictly withheld.
            out_no_ref = root / 'no_ref.md'
            self.assertEqual(mst.main([*base_argv, '--output', str(out_no_ref)]), 0)
            text_no_ref = out_no_ref.read_text(encoding='utf-8')
            self.assertEqual(text_no_ref.count(f'| {mst.WITHHELD_SPEEDUP} |'), TOTAL_SUMMARY_ROWS)
            self.assertIn('GPU agreement is `pair match only`', text_no_ref)

            # With --references (all cases `agree`): GPU agreement STAYS `pair match only`,
            # `agree` appears only in the Interpreter reference column, and Speedup stays withheld.
            out_with_ref = root / 'with_ref.md'
            self.assertEqual(
                mst.main([*base_argv, '--references', str(paths['references']), '--output', str(out_with_ref)]),
                0,
            )
            text_with_ref = out_with_ref.read_text(encoding='utf-8')
            self.assertEqual(text_with_ref.count(f'| {mst.WITHHELD_SPEEDUP} |'), TOTAL_SUMMARY_ROWS)
            self.assertIn('| V3.1 | pair match only (3/3 cases) | agree (3/3 cases) |', text_with_ref)
            self.assertIn('| V3.7 | pair match only (3/3 cases) | agree (3/3 cases) |', text_with_ref)
            self.assertIn('| V3.8 | pair match only (3/3 cases) | agree (3/3 cases) |', text_with_ref)
            self.assertIn('GPU agreement remains `pair match only`', text_with_ref)
            self.assertIn('against supplied reference directory', text_with_ref)
            self.assertIn('Interpreter reference producer: supplied reference directory (`--references`).', text_with_ref)
            self.assertNotIn('against `VeriTile.Interp` (`#2234`)', text_with_ref)
            self.assertIn('lake build v3-interp-refs', text_with_ref)
            self.assertIn('scripts/equiv/v3_references.py --out <refs-dir>', text_with_ref)
            self.assertIn('--references <refs-dir>', text_with_ref)

            # With explicit --reference-producer lean_interp, renders VeriTile.Interp provenance.
            out_lean_ref = root / 'with_lean_ref.md'
            self.assertEqual(
                mst.main([
                    *base_argv,
                    '--references', str(paths['references']),
                    '--reference-producer', 'lean_interp',
                    '--output', str(out_lean_ref),
                ]),
                0,
            )
            text_lean_ref = out_lean_ref.read_text(encoding='utf-8')
            self.assertIn('against `VeriTile.Interp` (`#2234`)', text_lean_ref)
            self.assertIn('Interpreter reference producer: `VeriTile.Interp` (`v3-interp-refs`', text_lean_ref)
            self.assertIn('--reference-producer lean_interp', text_lean_ref)

            # --reference-producer without --references must fail loudly (cannot spoof fallback).
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc_spoof = mst.main([*base_argv, '--reference-producer', 'lean_interp'])
            self.assertEqual(rc_spoof, 2)
            self.assertIn('--reference-producer requires --references', buf.getvalue())

            # No --allow-speedup flag exists.
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    mst.main([*base_argv, '--allow-speedup'])
            self.assertEqual(cm.exception.code, 2)

    def test_no_number_without_bundle_invariant(self):
        # With --no-git-bundles and zero supplied bundles, EVERY row (V3 + Batch I) is
        # marked `pending GPU run` with zero measured numbers anywhere in the Summary table.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'empty.md'
            self.assertEqual(mst.main(['--no-git-bundles', '--output', str(out)]), 0)
            text = out.read_text(encoding='utf-8')
            self.assertEqual(text.count(f'| {mst.PENDING_GPU_RUN} | {mst.WITHHELD_SPEEDUP} |'), TOTAL_SUMMARY_ROWS)
            self.assertIn(f'| {mst.PENDING_GPU_RUN} | — | — | — |', text)

        # Programmatic guard must reject fabricated numbers when no bundle exists.
        data = mst.evaluate_bundles({opt: None for opt in mst.BUNDLE_OPTIONS})
        mst.assert_no_unbacked_numbers(data)

        bad_v3_median = copy.deepcopy(data)
        bad_v3_median['pair_rows'][0]['median_cell'] = '`0.05000` / `0.02500`'
        with self.assertRaisesRegex(ValueError, 'timing numbers present without a validated raw timing bundle'):
            mst.render_markdown(bad_v3_median)

        bad_v3_agree = copy.deepcopy(data)
        bad_v3_agree['pair_rows'][0]['agree_summary'] = 'pair match only (3/3 cases)'
        with self.assertRaisesRegex(ValueError, 'GPU agreement status present without a validated raw agreement bundle'):
            mst.render_markdown(bad_v3_agree)

        bad_batch_i = copy.deepcopy(data)
        bad_batch_i['batch_i_rows'][0]['median_cell'] = '`0.10000` / `0.05000`'
        with self.assertRaisesRegex(ValueError, 'Batch I row without raw bundle'):
            mst.render_markdown(bad_batch_i)

        bad_speedup = copy.deepcopy(data)
        bad_speedup['batch_i_rows'][0]['speedup_cell'] = '2.00x'
        with self.assertRaisesRegex(ValueError, 'Speedup cell must remain withheld'):
            mst.render_markdown(bad_speedup)

    def test_batch_i_raw_bundle_auto_populates_and_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundles_root = root / 'bundles' / 'results'
            _make_batch_i_bundle(bundles_root / 'ks-p2p-001', 'ks-p2p-001')
            _make_batch_i_bundle(bundles_root / 'tilelang-examples-agree-001', 'tilelang-examples-agree-001')
            _make_batch_i_bundle(bundles_root / 'tilescale-moe-xfe-001', 'tilescale-moe-xfe-001')

            out = root / 'with_bi.md'
            rc = mst.main([
                '--bundles-dir', str(root / 'bundles'),
                '--request-commit', REQ_COMMIT,
                '--batch-results-commit', f'ks-p2p-001={RES_COMMIT}',
                '--output', str(out),
            ])
            self.assertEqual(rc, 0)
            text = out.read_text(encoding='utf-8')

            # The 3 supplied Batch I bundles populate; the remaining 8 Batch I + 3 V3 stay pending.
            self.assertIn('untimed (protocol-1 `dist`; 4/4 ok)', text)
            self.assertIn('bundle validated (4/4 tests ok)', text)
            self.assertIn('untimed (protocol-1 `agree`; 7/7 ok)', text)
            self.assertIn('bundle validated (7/7 tests ok)', text)
            self.assertIn('untimed (protocol-1 `dist`; 6/6 ok)', text)
            self.assertIn('bundle validated (6/6 tests ok)', text)
            self.assertIn(f'`{RES_COMMIT}`', text)
            self.assertEqual(
                text.count(f'| {mst.PENDING_GPU_RUN} | {mst.WITHHELD_SPEEDUP} |'),
                TOTAL_SUMMARY_ROWS - 3,
            )
            self.assertEqual(text.count(f'| {mst.WITHHELD_SPEEDUP} |'), TOTAL_SUMMARY_ROWS)

            # Missing DONE marker must fail loudly (rc == 2).
            (bundles_root / 'ks-p2p-001' / 'DONE').unlink()
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc_missing = mst.main([
                    '--batch-bundle', f'ks-p2p-001={bundles_root / "ks-p2p-001"}',
                    '--request-commit', REQ_COMMIT,
                ])
            self.assertEqual(rc_missing, 2)
            self.assertIn('missing DONE', buf.getvalue())

            # Failed test in a raw Batch I bundle must return non-zero (rc == 1).
            bad_bundle = _make_batch_i_bundle(
                root / 'bad_p2p',
                'ks-p2p-001',
                failed_test_id='p2p/root55/normal',
            )
            bad_out = root / 'bad.md'
            rc_fail = mst.main([
                '--batch-bundle', f'ks-p2p-001={bad_bundle}',
                '--request-commit', REQ_COMMIT,
                '--output', str(bad_out),
            ])
            self.assertEqual(rc_fail, 1)
            self.assertIn('bundle failed (3/4 ok; p2p/root55/normal: runtime_error)', bad_out.read_text(encoding='utf-8'))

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

    def test_auto_references_invokes_stub_lean_bin_and_enforces_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            precomputed_dir = root / 'precomputed_refs'
            py_refs = v3r.build_python_crosscheck_references(REPO_ROOT, verify_batches=True)
            v3r.write_tensor_map(precomputed_dir, py_refs)
            marker = root / 'stub_invoked.txt'
            stub_bin = _make_stub_lean_bin(root, precomputed_dir, marker)

            # 1. Existing lean_bin invokes v3r.run_lean_interpreter and sets producer to lean_interp.
            refs_dir, producer = mst._build_auto_references(
                root / 'run_lean',
                repo_root=REPO_ROOT,
                lean_bin=stub_bin,
            )
            self.assertTrue(marker.is_file(), 'stub lean_bin was not executed by run_lean_interpreter')
            self.assertEqual(producer, mst.PRODUCER_LEAN_INTERP)
            self.assertEqual(len(list(refs_dir.rglob('*.tensor'))), 21)

            # 2. Absent lean_bin refuses silent Python fallback by default.
            missing_bin = root / 'missing-v3-interp-refs'
            with self.assertRaisesRegex(FileNotFoundError, 'lake build v3-interp-refs'):
                mst._build_auto_references(
                    root / 'run_missing',
                    repo_root=REPO_ROOT,
                    lean_bin=missing_bin,
                )

            # 3. Explicit allow_python_fallback=True produces python_crosscheck provenance (NOT VeriTile.Interp).
            py_dir, py_producer = mst._build_auto_references(
                root / 'run_py',
                repo_root=REPO_ROOT,
                lean_bin=missing_bin,
                allow_python_fallback=True,
            )
            self.assertEqual(py_producer, mst.PRODUCER_PYTHON_CROSSCHECK)
            self.assertEqual(len(list(py_dir.rglob('*.tensor'))), 21)

            # 4. Rendering python_crosscheck vs lean_interp produces distinct, honest provenance text.
            syn_paths = _build_all_synthetic_bundles(root / 'syn')
            lean_data = mst.evaluate_bundles(
                {k: syn_paths[k] for k in mst.BUNDLE_OPTIONS},
                references=syn_paths['references'],
                reference_producer=mst.PRODUCER_LEAN_INTERP,
                request_commit=tv3.COMMIT,
            )
            py_data = mst.evaluate_bundles(
                {k: syn_paths[k] for k in mst.BUNDLE_OPTIONS},
                references=syn_paths['references'],
                reference_producer=mst.PRODUCER_PYTHON_CROSSCHECK,
                request_commit=tv3.COMMIT,
            )
            lean_md = mst.render_markdown(lean_data)
            py_md = mst.render_markdown(py_data)
            self.assertNotEqual(lean_md, py_md)
            self.assertIn('against `VeriTile.Interp` (`#2234`)', lean_md)
            self.assertIn('Interpreter reference producer: `VeriTile.Interp` (`v3-interp-refs`', lean_md)
            self.assertIn(
                'against Python cross-check model (NOT `VeriTile.Interp`; build `v3-interp-refs` for Lean `VeriTile.Interp` `#2234`)',
                py_md,
            )
            self.assertNotIn('against `VeriTile.Interp` (`#2234`)', py_md)

            # 5. CLI checks against pinned git bundles (if present):
            if mst.has_pinned_git_bundles(REPO_ROOT):
                # Missing lean_bin fails loudly (exit 2) without fallback.
                err_missing = io.StringIO()
                with contextlib.redirect_stderr(err_missing):
                    rc_missing = mst.main(['--lean-bin', str(missing_bin), '--check'])
                self.assertEqual(rc_missing, 2)
                self.assertIn('lake build v3-interp-refs', err_missing.getvalue())

                # Explicit --allow-python-fallback fails --check (exit 1) against VeriTile.Interp results.md.
                err_py = io.StringIO()
                with contextlib.redirect_stderr(err_py):
                    rc_py = mst.main([
                        '--lean-bin', str(missing_bin),
                        '--allow-python-fallback',
                        '--check',
                    ])
                self.assertEqual(rc_py, 1)
                self.assertIn('Python cross-check model', err_py.getvalue())

                # Stub lean_bin passes --check (exit 0) and executes the stub binary.
                marker.unlink()
                self.assertEqual(mst.main(['--lean-bin', str(stub_bin), '--check']), 0)
                self.assertTrue(marker.is_file())

    def test_committed_results_md_matches_manifest_and_policy(self):
        results_path = REPO_ROOT / 'bench/equiv/speedup/results.md'
        self.assertTrue(results_path.is_file(), 'bench/equiv/speedup/results.md must exist')
        text = results_path.read_text(encoding='utf-8')

        # All 3 V3 pairs, all 11 Batch I K-L/K-S/MoE batches marked pending GPU run,
        # exact Lean theorems, exact assumptions, and exact judged V3 medians.
        for expected in (
            '| Pair | Equivalence theorem | Assumptions | Original / candidate median (ms) | Speedup |',
            'VeriTile.Bench.Equiv.SoftmaxFusion.four_pass_equiv_fused',
            'VeriTile.Bench.Equiv.AgGemmOverlap.ag_gemm_overlap_equiv_seq',
            'VeriTile.Bench.Equiv.GemmRsOverlap.gemm_rs_overlap_equiv',
            'A24 (`t08_ring_wait_acquire`)',
            'A20 (`d6_fixed_allgather_gathered`)',
            '`0.06314` / `0.03022`',
            '`0.15305` / `0.12114`',
            '`0.30702` / `0.30809`',
            '9cf1c9501f8f43f3bfec1df85ae19857aae70a2f',
            'a41336dc54b7ea176761d50adf0f4cc186f7ae83',
            '7872ac3f4076f21be3517626432493498cecf61b',
            '7d3daababd49cd256ef67bc1cf0682db6dada144',
            '83199d602e7affd0076ca0ff89db386d44f92e4e',
            '| Pair | GPU agreement (3 cases) | Interpreter reference (3 cases) | Timing batch | Measured configuration |',
            '| V3.1 | pair match only (3/3 cases) | agree (3/3 cases) |',
            '| V3.7 | pair match only (3/3 cases) | agree (3/3 cases) |',
            '| V3.8 | pair match only (3/3 cases) | agree (3/3 cases) |',
            'Interpreter reference producer: `VeriTile.Interp` (`v3-interp-refs`',
            'against `VeriTile.Interp` (`#2234`)',
            '## Batch I GPU batches (K-L, K-S, and MoE)',
            'lake build v3-interp-refs',
            'scripts/equiv/v3_references.py',
            'makes no claim beyond that configuration',
            'python3 -B scripts/equiv/make_speedup_table.py --check',
        ):
            self.assertIn(expected, text)

        for spec in mst.BATCH_I_SPECS:
            bid = str(spec['batch_id'])
            self.assertIn(f'[`{bid}`](../../../experiments/interp_gpu/batches/{bid}/batch.json)', text)
            self.assertIn(f'`results/{bid}`', text)

        # Every row's Speedup cell is strictly withheld; every Batch I row is pending GPU run.
        self.assertEqual(text.count(f'| {mst.WITHHELD_SPEEDUP} |'), TOTAL_SUMMARY_ROWS)
        self.assertEqual(text.count(f'| {mst.PENDING_GPU_RUN} | {mst.WITHHELD_SPEEDUP} |'), len(mst.BATCH_I_SPECS))

        # Full end-to-end --check against the pinned raw gpu-results commits in Git.
        if mst.has_pinned_git_bundles(REPO_ROOT):
            lean_bin = REPO_ROOT / '.lake/build/bin/v3-interp-refs'
            if lean_bin.is_file():
                self.assertEqual(mst.main(['--check']), 0)
                with tempfile.TemporaryDirectory() as tmp:
                    corrupted = Path(tmp) / 'results.md'
                    corrupted.write_text(text.replace('0.06314', '0.99999', 1), encoding='utf-8')
                    buf = io.StringIO()
                    with contextlib.redirect_stderr(buf):
                        rc_bad = mst.main(['--check', str(corrupted)])
                    self.assertEqual(rc_bad, 1)
                    self.assertIn('-| [V3.1]', buf.getvalue())
            else:
                # Cold --no-lean lane: default --check must refuse silent Python fallback.
                buf = io.StringIO()
                with contextlib.redirect_stderr(buf):
                    rc_no_bin = mst.main(['--check'])
                self.assertEqual(rc_no_bin, 2)
                self.assertIn('lake build v3-interp-refs', buf.getvalue())
                # Explicit --allow-python-fallback must fail producer comparison against VeriTile.Interp results.md.
                buf_py = io.StringIO()
                with contextlib.redirect_stderr(buf_py):
                    rc_py = mst.main(['--allow-python-fallback', '--check'])
                self.assertEqual(rc_py, 1)
                self.assertIn('Python cross-check model', buf_py.getvalue())


if __name__ == '__main__':
    unittest.main()
