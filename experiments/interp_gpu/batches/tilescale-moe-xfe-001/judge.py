"""Offline cross-front-end judge for `tilescale-moe-001` vs `tilescale-moe-xfe-001` (Refs #197, K-M.18).

Compares the TileScale MoE bundle (`tilescale-moe-001`) and its paired Triton-distributed
counterpart bundle (`tilescale-moe-xfe-001`) on byte-identical inputs:
- Enforces DL-03 platform evidence and A8 (`p2p_native_atomic_supported`) checks on both bundles.
- Compares every positive paired kernel's per-rank outputs under `exact` (bit-identical, 0 ULP)
  or `bf16-ulp` (protocol gate + configurable BF16 ULP bound) semantics.
- Evaluates deterministic negative controls (`wrong_slot`, `wrong_expert`, `wrong_splits`) against
  both the pure-Python reference and the paired Triton-distributed positive outputs to verify that
  expected mismatches are cleanly detected and classified.
- Emits both a structured JSON verdict table and a human-readable Markdown report.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import run

TS_DIR = HERE.parent / 'tilescale-moe-001'

xfe_request = run.load_entry('harness.py::request', HERE)
ts_request = run.load_entry('harness.py::request', TS_DIR)
ts_judge_mod_check = run.load_entry('judge.py::check_bundle_envelope', TS_DIR)
ts_classify_test = run.load_entry('judge.py::classify_test', TS_DIR)
ts_evaluate_pair = run.load_entry('judge.py::evaluate_tensor_pair', TS_DIR)
ts_require = run.load_entry('judge.py::require', TS_DIR)

DEFAULT_BF16_ULP_BOUND = 2

# (triton_dist_test_id, tilescale_test_id, comparison_mode, expected_relation)
# expected_relation: 'agree' for positive pairs, 'expected_mismatch' for deterministic negative controls.
CROSS_FRONTEND_PAIRS = (
    ('d1_all_to_all_single_2d/exact', 'all_to_all_single_2d/exact', 'exact', 'agree'),
    ('d1_all_to_all_single_2d/normal_zero_split', 'all_to_all_single_2d/normal_zero_split', 'exact', 'agree'),
    ('d4_moe_reduce_rs/exact', 'moe_reduce_rs/exact', 'exact', 'agree'),
    ('d4_moe_reduce_rs/normal', 'moe_reduce_rs/normal', 'bf16-ulp', 'agree'),
    ('d2_all_to_all_vdev_2d_offset/exact_flat', 'all_to_all_vdev_2d_offset/exact_flat', 'exact', 'agree'),
    ('d2_all_to_all_vdev_2d_offset/aligned4_normal', 'all_to_all_vdev_2d_offset/aligned4_normal', 'exact', 'agree'),
    ('d1_all_to_all_single_2d/exact', 'all_to_all_single_2d/negative_wrong_slot', 'exact', 'expected_mismatch'),
    ('d4_moe_reduce_rs/exact', 'moe_reduce_rs/negative_wrong_expert', 'exact', 'expected_mismatch'),
    ('d2_all_to_all_vdev_2d_offset/exact_flat', 'all_to_all_vdev_2d_offset/negative_wrong_splits', 'exact', 'expected_mismatch'),
)


def _compare_pair_row(td_test, ts_test, td_row, ts_row, td_tensors, ts_tensors, mode, expected_rel, max_bf16_ulp):
    # Verify byte-identical input specifications before comparing outputs.
    ts_require(
        td_test['inputs'] == ts_test['inputs'],
        f"input specification mismatch between {td_test['id']} and {ts_test['id']}",
    )
    td_out_specs = {s['name']: s for s in td_test['outputs'] if s['name'] != 'topology'}
    ts_out_specs = {s['name']: s for s in ts_test['outputs'] if s['name'] != 'topology'}
    ts_require(
        td_out_specs == ts_out_specs,
        f"output specification mismatch between {td_test['id']} and {ts_test['id']}",
    )

    if td_row['status'] in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch', 'a8_violation'):
        return {
            'triton_dist_test': td_test['id'],
            'tilescale_test': ts_test['id'],
            'mode': mode,
            'expected': expected_rel,
            'status': 'error',
            'classification': td_row['classification'],
            'passed': False,
            'triton_dist_status': td_row['status'],
            'tilescale_status': ts_row['status'],
        }
    if ts_row['status'] in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch', 'a8_violation'):
        return {
            'triton_dist_test': td_test['id'],
            'tilescale_test': ts_test['id'],
            'mode': mode,
            'expected': expected_rel,
            'status': 'error',
            'classification': ts_row['classification'],
            'passed': False,
            'triton_dist_status': td_row['status'],
            'tilescale_status': ts_row['status'],
        }

    per_rank = {}
    all_ok = True
    any_mismatch = False
    all_bit_identical = True
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    classifications = set()

    for r in range(td_test['ranks']):
        rank_map = {}
        for name, spec in td_out_specs.items():
            res = ts_evaluate_pair(
                ts_tensors[r][name],
                td_tensors[r][name],
                spec.get('sentinel'),
                mode,
                max_bf16_ulp=max_bf16_ulp,
            )
            rank_map[name] = res
            max_abs = max(max_abs, float(res['max_abs']))
            max_rel = max(max_rel, float(res['max_rel']))
            max_ulp = max(max_ulp, int(res['max_ulp']))
            all_bit_identical = all_bit_identical and bool(res['bit_identical'])
            if not res['ok']:
                all_ok = False
                any_mismatch = True
                classifications.add(res['classification'])
        per_rank[f'rank{r}'] = rank_map

    if expected_rel == 'expected_mismatch':
        if any_mismatch and ts_row['passed'] and td_row['passed']:
            status = 'expected_mismatch'
            classification = 'expected_negative_mismatch'
            passed = True
        elif not any_mismatch:
            status = 'unexpected_match'
            classification = 'invalid_negative_control'
            passed = False
        else:
            status = 'mismatch'
            classification = 'semantics'
            passed = False
    else:
        if all_ok and td_row['passed'] and ts_row['passed']:
            status = 'agree'
            classification = 'pass'
            passed = True
        elif td_row.get('flaky') or ts_row.get('flaky'):
            status = 'flaky_mismatch'
            classification = 'flaky'
            passed = False
        elif not all_ok and classifications == {'tolerance'}:
            status = 'tolerance_mismatch'
            classification = 'tolerance'
            passed = False
        else:
            status = 'mismatch'
            classification = 'semantics'
            passed = False

    return {
        'triton_dist_test': td_test['id'],
        'tilescale_test': ts_test['id'],
        'mode': mode,
        'ulp_bound': 0 if mode == 'exact' else int(max_bf16_ulp),
        'expected': expected_rel,
        'status': status,
        'classification': classification,
        'passed': passed,
        'bit_identical': all_bit_identical,
        'max_abs': max_abs,
        'max_rel': max_rel,
        'max_ulp': max_ulp,
        'triton_dist_status': td_row['status'],
        'tilescale_status': ts_row['status'],
        'ranks': per_rank,
    }


def judge(
    triton_bundle,
    triton_commit,
    tilescale_bundle=None,
    tilescale_commit=None,
    *,
    max_bf16_ulp=DEFAULT_BF16_ULP_BOUND,
):
    td_batch = run.load_batch(HERE)
    ts_require(td_batch == xfe_request(), 'tilescale-moe-xfe-001 batch.json drifted from harness.py::request()')
    td_folder = Path(triton_bundle)
    td_manifest = ts_judge_mod_check(td_batch, td_folder, triton_commit)

    td_rows = {}
    td_first = {}
    td_tests = {t['id']: t for t in td_batch['tests']}
    for test in td_batch['tests']:
        row = ts_classify_test(
            td_batch, test, td_folder / test['id'], td_manifest['tests'][test['id']],
            max_bf16_ulp=max_bf16_ulp,
        )
        td_first[test['id']] = row.pop('_first_tensors', {})
        td_rows[test['id']] = row

    report = {
        'batch_id': td_batch['batch_id'],
        'request_commit': triton_commit,
        'max_bf16_ulp': int(max_bf16_ulp),
        'triton_dist_tests': td_rows,
        'passed': all(r['passed'] for r in td_rows.values()),
    }

    if tilescale_bundle is not None:
        ts_require(tilescale_commit is not None, '--tilescale-request-commit is required with --tilescale-bundle')
        ts_batch = run.load_batch(TS_DIR)
        ts_require(ts_batch == ts_request(), 'tilescale-moe-001 batch.json drifted from harness.py::request()')
        ts_folder = Path(tilescale_bundle)
        ts_manifest = ts_judge_mod_check(ts_batch, ts_folder, tilescale_commit)

        ts_rows = {}
        ts_first = {}
        ts_tests = {t['id']: t for t in ts_batch['tests']}
        for test in ts_batch['tests']:
            row = ts_classify_test(
                ts_batch, test, ts_folder / test['id'], ts_manifest['tests'][test['id']],
                max_bf16_ulp=max_bf16_ulp,
            )
            ts_first[test['id']] = row.pop('_first_tensors', {})
            ts_rows[test['id']] = row

        pairs = {}
        for td_id, ts_id, mode, expected_rel in CROSS_FRONTEND_PAIRS:
            key = f'{td_id}__vs__{ts_id}'
            pairs[key] = _compare_pair_row(
                td_tests[td_id],
                ts_tests[ts_id],
                td_rows[td_id],
                ts_rows[ts_id],
                td_first[td_id],
                ts_first[ts_id],
                mode,
                expected_rel,
                max_bf16_ulp,
            )

        report['tilescale_batch_id'] = ts_batch['batch_id']
        report['tilescale_request_commit'] = tilescale_commit
        report['tilescale_tests'] = ts_rows
        report['cross_frontend_pairs'] = pairs
        report['passed'] = (
            all(r['passed'] for r in td_rows.values())
            and all(r['passed'] for r in ts_rows.values())
            and all(p['passed'] for p in pairs.values())
        )

    return report


def format_markdown(report):
    """Render a structured Markdown verdict report from `judge(...)` output."""
    lines = [
        f"# Cross-Front-End MoE GPU Verdict: `{report['batch_id']}`",
        '',
        f"- **Overall verdict:** `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- **Triton-distributed request commit:** `{report['request_commit']}`",
        f"- **BF16 ULP tolerance bound (`bf16-ulp` mode):** `{report['max_bf16_ulp']}`",
    ]
    if 'tilescale_batch_id' in report:
        lines.append(
            f"- **TileScale batch / request commit:** `{report['tilescale_batch_id']}` / `{report['tilescale_request_commit']}`"
        )
    lines.extend([
        '',
        '## Triton-distributed standalone results',
        '',
        '| Test ID | Mode | Status | Classification | Max Abs | Max ULP | Verdict |',
        '| --- | --- | --- | --- | ---: | ---: | --- |',
    ])
    for tid, row in report['triton_dist_tests'].items():
        lines.append(
            f"| `{tid}` | `{row.get('mode', '-')}` | `{row['status']}` | `{row['classification']}` | "
            f"{row.get('max_abs', 0.0):.6g} | {row.get('max_ulp', 0)} | `{'PASS' if row['passed'] else 'FAIL'}` |"
        )

    if 'tilescale_tests' in report:
        lines.extend([
            '',
            '## TileScale standalone results',
            '',
            '| Test ID | Mode | Status | Classification | Max Abs | Max ULP | Verdict |',
            '| --- | --- | --- | --- | ---: | ---: | --- |',
        ])
        for tid, row in report['tilescale_tests'].items():
            lines.append(
                f"| `{tid}` | `{row.get('mode', '-')}` | `{row['status']}` | `{row['classification']}` | "
                f"{row.get('max_abs', 0.0):.6g} | {row.get('max_ulp', 0)} | `{'PASS' if row['passed'] else 'FAIL'}` |"
            )

    if 'cross_frontend_pairs' in report:
        lines.extend([
            '',
            '## Cross-front-end comparison (`tilescale-moe-001` vs `tilescale-moe-xfe-001`)',
            '',
            '| Triton-dist Test | TileScale Test | Mode | Expected | Status | Classification | Max Abs | Max ULP | Verdict |',
            '| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |',
        ])
        for pair in report['cross_frontend_pairs'].values():
            lines.append(
                f"| `{pair['triton_dist_test']}` | `{pair['tilescale_test']}` | `{pair['mode']}` | "
                f"`{pair['expected']}` | `{pair['status']}` | `{pair['classification']}` | "
                f"{pair.get('max_abs', 0.0):.6g} | {pair.get('max_ulp', 0)} | `{'PASS' if pair['passed'] else 'FAIL'}` |"
            )

    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='Path to results/tilescale-moe-xfe-001')
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--tilescale-bundle', type=Path, help='Path to results/tilescale-moe-001')
    parser.add_argument('--tilescale-request-commit')
    parser.add_argument('--max-bf16-ulp', type=int, default=DEFAULT_BF16_ULP_BOUND)
    parser.add_argument('--format', choices=('json', 'markdown'), default='json')
    parser.add_argument('--markdown-out', type=Path)
    args = parser.parse_args()

    report = judge(
        args.bundle,
        args.request_commit,
        args.tilescale_bundle,
        args.tilescale_request_commit,
        max_bf16_ulp=args.max_bf16_ulp,
    )
    if args.markdown_out is not None:
        args.markdown_out.write_text(format_markdown(report))
    if args.format == 'markdown':
        print(format_markdown(report))
    else:
        print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
