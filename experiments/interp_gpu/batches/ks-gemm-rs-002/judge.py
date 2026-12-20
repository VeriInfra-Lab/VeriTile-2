"""Offline dev-side judge for protocol-1 GPU batch `ks-gemm-rs-002` (Refs #297, #2362)."""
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


def classify_test(test, test_dir, status):
    meta = _read_json(test_dir / 'meta.json')
    require(meta['status'] == status, f"{test['id']}: manifest and meta status disagree")
    if status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        return {'status': status, 'classification': status, 'repeats_ok': 0}
    require(status == 'ok', f"{test['id']}: unexpected status {status!r}")
    require(all(meta[k] == test[k] for k in ('launcher', 'ranks', 'repeats')),
            f"{test['id']}: wrong execution geometry")
    expected_inputs = {
        spec['name']: {'expected_sha256': spec['sha256'], 'sha256': spec['sha256'], 'match': True}
        for spec in test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta['runs']
    require(len(runs) == test['repeats'], f"{test['id']}: expected {test['repeats']} repeats, got {len(runs)}")
    refs = reference_outputs(test)
    out_spec = next(s for s in test['outputs'] if s['name'] == 'output')
    topo_spec = next(s for s in test['outputs'] if s['name'] == 'topology')
    exact_mode = test['launch']['input_cast'] == 'fp16'
    expected_mode_code = 1 if test['launch']['mode'] == 'overlapped' else 2

    counts = {f'rank{r}/{name}': Counter() for r in range(test['ranks']) for name in ('output', 'topology')}
    mismatches = []
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    bit_identical_all = True
    first_tensors = {}

    for i, record in enumerate(runs):
        require(record['status'] == 'ok' and record['exit_code'] == 0
                and record['rank_status'] == ['ok'] * test['ranks']
                and set(record['outputs']) == set(counts),
                f"{test['id']}: incomplete repeat {i}")
        for r in range(test['ranks']):
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            topo_t = _load_tensor(test_dir, topo_key, topo_digest, topo_spec['dtype'], topo_spec['shape'])
            topo_vals = struct.unpack('<4i', topo_t.data)
            require(topo_vals[0] == r and topo_vals[1] == test['ranks'] and topo_vals[3] == expected_mode_code,
                    f"{test['id']}: unexpected topology record on rank {r}: {topo_vals}")

            out_key = f'rank{r}/output'
            out_digest = record['outputs'][out_key]
            counts[out_key][out_digest] += 1
            gpu_t = _load_tensor(test_dir, out_key, out_digest, out_spec['dtype'], out_spec['shape'])
            if i == 0:
                first_tensors[r] = gpu_t
            cmp_res = interp_compare.compare(gpu_t, refs[r], out_spec.get('sentinel'))
            max_abs = max(max_abs, float(cmp_res['max_abs']))
            max_rel = max(max_rel, float(cmp_res['max_rel']))
            max_ulp = max(max_ulp, int(cmp_res['max_ulp']))
            bit_identical_all = bit_identical_all and bool(cmp_res['bit_identical'])
            passed = bool(cmp_res['bit_identical']) if exact_mode else bool(cmp_res['passed'])
            if not passed:
                mismatches.append({'repeat': i, 'rank': r, 'compare': cmp_res})

    require(meta['distinct'] == {k: dict(v) for k, v in counts.items()},
            f"{test['id']}: distinct output counts disagree with runs")
    flaky = any(len(v) > 1 for v in counts.values())

    if mismatches and flaky:
        verdict = 'flaky_mismatch'
    elif mismatches:
        verdict = 'value_mismatch'
    elif flaky:
        verdict = 'flaky'
    else:
        verdict = 'pass'

    return {
        'status': verdict,
        'classification': 'pass' if verdict == 'pass' else ('flaky' if 'flaky' in verdict else 'semantics'),
        'repeats_ok': len(runs),
        'exact_mode': exact_mode,
        'bit_identical': bit_identical_all,
        'flaky': flaky,
        'max_abs': max_abs,
        'max_rel': max_rel,
        'max_ulp': max_ulp,
        'mismatch_count': len(mismatches),
        '_first_tensors': first_tensors,
    }


def judge(folder, commit, t08_bundle=None, t08_commit=None):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), 'ks-gemm-rs-002 batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = _check_bundle_envelope(batch, folder, commit)

    results = {}
    first_by_test = {}
    for test in batch['tests']:
        row = classify_test(test, folder / test['id'], manifest['tests'][test['id']])
        first_by_test[test['id']] = row.pop('_first_tensors', {})
        results[test['id']] = row

    report = {'batch_id': batch['batch_id'], 'request_commit': commit, 'tests': results}

    if t08_bundle is not None:
        require(t08_commit is not None, '--t08-request-commit is required when --t08-bundle is supplied')
        t08_dir = HERE.parent / 'ks-xfe-gemm-rs-t08-001'
        t08_batch = run.load_batch(t08_dir)
        t08_manifest = _check_bundle_envelope(t08_batch, Path(t08_bundle), t08_commit)
        pair_map = (
            ('gemm_rs/overlapped/exact', 'xfe_t08/exact', True),
            ('gemm_rs/overlapped/normal', 'xfe_t08/normal', False),
            ('gemm_rs/two_phase_control/exact', 'xfe_t08/exact', True),
        )
        pairs = {}
        t08_tests = {t['id']: t for t in t08_batch['tests']}
        for ts_id, td_id, exact_mode in pair_map:
            key = f'{ts_id}__vs__{td_id}'
            td_status = t08_manifest['tests'][td_id]
            ts_row = results[ts_id]
            if ts_row['status'] != 'pass' or td_status != 'ok':
                pairs[key] = {
                    'status': 'mismatch',
                    'tilescale_status': ts_row['status'],
                    'triton_dist_status': td_status,
                }
                continue
            td_meta = _read_json(Path(t08_bundle) / td_id / 'meta.json')
            td_test = t08_tests[td_id]
            out_spec = next(s for s in td_test['outputs'] if s['name'] == 'output')
            per_rank = {}
            all_pass = True
            for r in range(2):
                td_digest = td_meta['runs'][0]['outputs'][f'rank{r}/output']
                td_t = _load_tensor(Path(t08_bundle) / td_id, f'rank{r}/output', td_digest,
                                    out_spec['dtype'], out_spec['shape'])
                cmp_res = interp_compare.compare(first_by_test[ts_id][r], td_t, out_spec.get('sentinel'))
                ok = bool(cmp_res['bit_identical']) if exact_mode else bool(cmp_res['passed'])
                all_pass = all_pass and ok
                per_rank[f'rank{r}'] = cmp_res
            pairs[key] = {'status': 'agree' if all_pass else 'mismatch', 'ranks': per_rank}
        report['cross_frontend_pairs'] = pairs

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--t08-bundle', type=Path)
    parser.add_argument('--t08-request-commit')
    args = parser.parse_args()
    print(json.dumps(judge(args.bundle, args.request_commit, args.t08_bundle, args.t08_request_commit), indent=2))


if __name__ == '__main__':
    main()
