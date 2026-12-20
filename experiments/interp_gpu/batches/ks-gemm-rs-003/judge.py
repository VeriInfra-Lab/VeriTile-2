"""Offline dev-side judge for protocol-1 GPU batch `ks-gemm-rs-003` (Refs #297, #2391, #2395)."""
import argparse
from collections import Counter
import json
from operator import mul
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import env, platform_facts, run
from interp import compare as interp_compare, gen_inputs, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)

UPSTREAM_IDS = (
    'gemm_rs/overlapped/normal',
    'gemm_rs/overlapped/boundary',
)
RESTORED_IDS = (
    'gemm_rs/overlapped_barrier_restored/normal',
    'gemm_rs/overlapped_barrier_restored/boundary',
)
CONTROL_ID = 'gemm_rs/two_phase_control/exact'
MIN_OVERLAPPED_REPEATS = 20
ERROR_STATUSES = frozenset({
    'compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch', 'short_repeats',
})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _fp16_round(value):
    return struct.unpack('<e', struct.pack('<e', float(value)))[0]


_REF_CACHE = {}


def reference_outputs(test):
    """Compute per-rank expected FP16 reduce-scatter outputs in pure Python."""
    launch = test['launch']
    M, N, K = launch['M'], launch['N'], launch['K']
    ranks = test['ranks']
    cast_int8 = launch['input_cast'] == 'fp16'
    cache_key = (M, N, K, ranks, cast_int8, tuple((s['name'], s['sha256']) for s in test['inputs']))
    if cache_key in _REF_CACHE:
        return _REF_CACHE[cache_key]
    M_per_rank = M // ranks
    K_per_rank = K // ranks

    by_name = {spec['name']: gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen']) for spec in test['inputs']}
    a_t, b_t = by_name['A'], by_name['B']
    fmt = 'b' if cast_int8 else 'e'
    a_vals = struct.unpack(f'<{ranks * M * K_per_rank}{fmt}', a_t.data)
    b_vals = struct.unpack(f'<{ranks * K_per_rank * N}{fmt}', b_t.data)

    # Pre-transpose B per rank into column lists for fast C-level dot products.
    b_cols = []
    for r in range(ranks):
        base = r * K_per_rank * N
        cols = [
            [b_vals[base + k * N + j] for k in range(K_per_rank)]
            for j in range(N)
        ]
        b_cols.append(cols)

    expected = {}
    for dst_rank in range(ranks):
        row_start = dst_rank * M_per_rank
        order = [(dst_rank + 1 + step) % ranks for step in range(ranks)]
        out_vals = []
        for local_i in range(M_per_rank):
            global_i = row_start + local_i
            partials_by_src = {}
            for src_r in order:
                a_off = (src_r * M + global_i) * K_per_rank
                a_row = a_vals[a_off:a_off + K_per_rank]
                cols = b_cols[src_r]
                if cast_int8:
                    partials_by_src[src_r] = [sum(map(mul, a_row, col)) for col in cols]
                else:
                    partials_by_src[src_r] = [_fp16_round(sum(map(mul, a_row, col))) for col in cols]
            for j in range(N):
                acc = 0.0
                for src_r in order:
                    acc += partials_by_src[src_r][j]
                out_vals.append(_fp16_round(acc))
        expected[dst_rank] = tensorfile.Tensor('fp16', (M_per_rank, N), struct.pack(f'<{M_per_rank * N}e', *out_vals))
    _REF_CACHE[cache_key] = expected
    return expected


def _load_tensor(test_dir, key, digest, expected_dtype, expected_shape):
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest for {key}')
    tensor = tensorfile.read(test_dir / 'out' / key / (digest + '.tensor'), digest)
    require(tensor.dtype == expected_dtype and list(tensor.shape) == expected_shape,
            f'{key} dtype/shape mismatch: got {tensor.dtype}{list(tensor.shape)}')
    return tensor


def _check_bundle_envelope(batch, folder, commit):
    manifest = _read_json(folder / 'manifest.json')
    require((folder / 'DONE').is_file() and not (folder / 'TIMEOUT').exists()
            and not manifest['limits_exceeded'] and manifest['env_mismatch'] == [],
            'incomplete or unavailable bundle')
    require(isinstance(commit, str) and re.fullmatch('[0-9a-f]{40}', commit)
            and manifest['request_commit'] == commit
            and all(batch[k] == manifest[k] for k in ('protocol', 'mode', 'batch_id'))
            and set(manifest['tests']) == {t['id'] for t in batch['tests']},
            'bundle manifest disagrees with request or commit')
    machine = _read_json(folder / 'env.json')
    require(not env.mismatches(batch['requires'], machine) and len(machine.get('gpus', [])) >= batch['requires']['gpus']
            and all(machine.get(k) for k in ('driver', 'cuda', 'python', 'os', 'kernel'))
            and machine.get('versions', {}).get('torch'),
            'invalid environment record')
    platform_facts.require_platform(batch, folder)
    return manifest


def _expected_mode_code(launch):
    if launch['mode'] == 'two_phase':
        return 2
    return 3 if launch['barrier_mode'] == 'restored' else 1


def _incomplete_row(test, status, classification, repeats_ok=0):
    return {
        'status': status,
        'classification': classification,
        'repeats_expected': test['repeats'],
        'repeats_ok': repeats_ok,
        'total_rank_repeats': test['repeats'] * test['ranks'],
        'failed_repeats': 0,
        'failed_rank_repeats': 0,
        'repeat_failure_rate': None,
        'rank_repeat_failure_rate': None,
        'exact_mode': test['launch']['input_cast'] == 'fp16',
        'bit_identical': False,
        'flaky': False,
        'max_abs': None,
        'max_abs_per_run': [],
        'max_rel': None,
        'max_ulp': None,
        'mismatch_count': 0,
    }


def classify_test(test, test_dir, status):
    meta = _read_json(test_dir / 'meta.json')
    require(meta['status'] == status, f"{test['id']}: manifest and meta status disagree")
    if status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        return _incomplete_row(test, status, status, repeats_ok=0)
    require(status == 'ok', f"{test['id']}: unexpected status {status!r}")
    require(all(meta[k] == test[k] for k in ('launcher', 'ranks')),
            f"{test['id']}: wrong execution geometry")
    expected_inputs = {
        spec['name']: {'expected_sha256': spec['sha256'], 'sha256': spec['sha256'], 'match': True}
        for spec in test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta['runs']
    require(len(runs) <= test['repeats'],
            f"{test['id']}: more runs ({len(runs)}) than requested repeats ({test['repeats']})")
    if meta.get('repeats') != test['repeats'] or len(runs) < test['repeats']:
        return _incomplete_row(test, 'short_repeats', 'incomplete', repeats_ok=len(runs))

    refs = reference_outputs(test)
    out_spec = next(s for s in test['outputs'] if s['name'] == 'output')
    topo_spec = next(s for s in test['outputs'] if s['name'] == 'topology')
    exact_mode = test['launch']['input_cast'] == 'fp16'
    expected_mode_code = _expected_mode_code(test['launch'])

    counts = {f'rank{r}/{name}': Counter() for r in range(test['ranks']) for name in ('output', 'topology')}
    topo_cache = {}
    cmp_cache = {}
    mismatches = []
    max_abs = 0.0
    max_abs_per_run = []
    max_rel = 0.0
    max_ulp = 0
    bit_identical_all = True
    failed_repeats = 0
    failed_rank_repeats = 0

    for i, record in enumerate(runs):
        require(record['status'] == 'ok' and record['exit_code'] == 0
                and record['rank_status'] == ['ok'] * test['ranks']
                and set(record['outputs']) == set(counts),
                f"{test['id']}: incomplete repeat {i}")
        run_max_abs = 0.0
        run_failed = False
        for r in range(test['ranks']):
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            topo_cache_key = (r, topo_digest)
            if topo_cache_key not in topo_cache:
                topo_t = _load_tensor(test_dir, topo_key, topo_digest, topo_spec['dtype'], topo_spec['shape'])
                topo_vals = struct.unpack('<4i', topo_t.data)
                require(topo_vals[0] == r and topo_vals[1] == test['ranks'] and topo_vals[3] == expected_mode_code,
                        f"{test['id']}: unexpected topology record on rank {r}: {topo_vals}")
                topo_cache[topo_cache_key] = topo_vals

            out_key = f'rank{r}/output'
            out_digest = record['outputs'][out_key]
            counts[out_key][out_digest] += 1
            cmp_cache_key = (r, out_digest)
            if cmp_cache_key not in cmp_cache:
                gpu_t = _load_tensor(test_dir, out_key, out_digest, out_spec['dtype'], out_spec['shape'])
                cmp_cache[cmp_cache_key] = interp_compare.compare(gpu_t, refs[r], out_spec.get('sentinel'))
            cmp_res = cmp_cache[cmp_cache_key]
            err_abs = float(cmp_res['max_abs'])
            run_max_abs = max(run_max_abs, err_abs)
            max_abs = max(max_abs, err_abs)
            max_rel = max(max_rel, float(cmp_res['max_rel']))
            max_ulp = max(max_ulp, int(cmp_res['max_ulp']))
            bit_identical_all = bit_identical_all and bool(cmp_res['bit_identical'])
            passed = bool(cmp_res['bit_identical']) if exact_mode else bool(cmp_res['passed'])
            if not passed:
                failed_rank_repeats += 1
                run_failed = True
                mismatches.append({'repeat': i, 'rank': r, 'compare': cmp_res})
        max_abs_per_run.append(run_max_abs)
        if run_failed:
            failed_repeats += 1

    require(meta['distinct'] == {k: dict(v) for k, v in counts.items()},
            f"{test['id']}: distinct output counts disagree with runs")
    flaky = any(len(v) > 1 for v in counts.values())

    if failed_rank_repeats and flaky:
        verdict = 'flaky_mismatch'
    elif failed_rank_repeats:
        verdict = 'value_mismatch'
    elif flaky:
        verdict = 'flaky'
    else:
        verdict = 'pass'

    total_repeats = len(runs)
    total_rank_repeats = total_repeats * test['ranks']
    return {
        'status': verdict,
        'classification': 'pass' if verdict == 'pass' else ('flaky' if 'flaky' in verdict else 'semantics'),
        'repeats_expected': test['repeats'],
        'repeats_ok': total_repeats,
        'total_rank_repeats': total_rank_repeats,
        'failed_repeats': failed_repeats,
        'failed_rank_repeats': failed_rank_repeats,
        'repeat_failure_rate': failed_repeats / total_repeats,
        'rank_repeat_failure_rate': failed_rank_repeats / total_rank_repeats,
        'exact_mode': exact_mode,
        'bit_identical': bit_identical_all,
        'flaky': flaky,
        'max_abs': max_abs,
        'max_abs_per_run': max_abs_per_run,
        'max_rel': max_rel,
        'max_ulp': max_ulp,
        'mismatch_count': len(mismatches),
    }


def _overlapped_summary(row):
    return {
        'status': row['status'],
        'repeats_expected': row['repeats_expected'],
        'repeats_ok': row['repeats_ok'],
        'total_rank_repeats': row['total_rank_repeats'],
        'failed_repeats': row['failed_repeats'],
        'failed_rank_repeats': row['failed_rank_repeats'],
        'repeat_failure_rate': row['repeat_failure_rate'],
        'rank_repeat_failure_rate': row['rank_repeat_failure_rate'],
        'max_abs': row['max_abs'],
        'max_abs_per_run': row['max_abs_per_run'],
        'flaky': row['flaky'],
    }


def classify_candidate(results):
    """Classify the #2391/#2395 overlapped race candidate as confirmed, withdrawn, or inconclusive."""
    required_ids = (*UPSTREAM_IDS, *RESTORED_IDS, CONTROL_ID)
    reasons = []

    missing = [tid for tid in required_ids if tid not in results]
    if missing:
        reasons.append(f'missing required test entries: {missing}')

    for tid in required_ids:
        if tid not in results:
            continue
        row = results[tid]
        if row['status'] in ERROR_STATUSES:
            reasons.append(f"{tid} did not complete cleanly ({row['status']})")
        elif tid != CONTROL_ID and row['repeats_ok'] < MIN_OVERLAPPED_REPEATS:
            reasons.append(
                f"{tid} ran {row['repeats_ok']} repeats (< required {MIN_OVERLAPPED_REPEATS})"
            )

    if CONTROL_ID in results:
        ctrl = results[CONTROL_ID]
        if ctrl['status'] != 'pass' or not ctrl['bit_identical'] or ctrl['flaky']:
            reasons.append(
                f"{CONTROL_ID} control failed (status={ctrl['status']}, bit_identical={ctrl['bit_identical']})"
            )

    for tid in RESTORED_IDS:
        if tid not in results:
            continue
        row = results[tid]
        if row['status'] not in ERROR_STATUSES and (
            row['status'] != 'pass' or row['failed_rank_repeats'] > 0 or row['flaky']
        ):
            reasons.append(
                f"{tid} failed with inter-rank barrier restored "
                f"(status={row['status']}, failed_rank_repeats={row['failed_rank_repeats']}, max_abs={row['max_abs']})"
            )

    if reasons:
        verdict = 'inconclusive'
    else:
        upstream_failed = [tid for tid in UPSTREAM_IDS if results[tid]['failed_rank_repeats'] > 0]
        upstream_flaky_only = [
            tid for tid in UPSTREAM_IDS
            if results[tid]['failed_rank_repeats'] == 0 and results[tid]['flaky']
        ]
        if upstream_failed:
            verdict = 'confirmed'
            reasons.append(
                'upstream overlapped failures reproduced on '
                + ', '.join(upstream_failed)
                + ' with zero failures after restoring the inter-rank barrier and passing two-phase control'
            )
        elif upstream_flaky_only:
            verdict = 'inconclusive'
            reasons.append(
                'upstream overlapped entries showed run-to-run variance without exceeding gate tolerance on '
                + ', '.join(upstream_flaky_only)
            )
        else:
            verdict = 'withdrawn'
            reasons.append(
                'zero failures and zero flakiness in both upstream and barrier-restored overlapped entries '
                f'(N >= {MIN_OVERLAPPED_REPEATS} repeats each) with passing two-phase control'
            )

    summary = {
        'verdict': verdict,
        'reasons': reasons,
        'min_overlapped_repeats': MIN_OVERLAPPED_REPEATS,
        'upstream': {tid: _overlapped_summary(results[tid]) for tid in UPSTREAM_IDS if tid in results},
        'barrier_restored': {tid: _overlapped_summary(results[tid]) for tid in RESTORED_IDS if tid in results},
    }
    if CONTROL_ID in results:
        ctrl = results[CONTROL_ID]
        summary['control'] = {
            'id': CONTROL_ID,
            'status': ctrl['status'],
            'repeats_expected': ctrl['repeats_expected'],
            'repeats_ok': ctrl['repeats_ok'],
            'bit_identical': ctrl['bit_identical'],
            'flaky': ctrl['flaky'],
            'max_abs': ctrl['max_abs'],
        }
    return summary


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), 'ks-gemm-rs-003 batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = _check_bundle_envelope(batch, folder, commit)

    results = {}
    for test in batch['tests']:
        results[test['id']] = classify_test(test, folder / test['id'], manifest['tests'][test['id']])

    return {
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'candidate': classify_candidate(results),
        'tests': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    args = parser.parse_args()
    print(json.dumps(judge(args.bundle, args.request_commit), indent=2))


if __name__ == '__main__':
    main()
