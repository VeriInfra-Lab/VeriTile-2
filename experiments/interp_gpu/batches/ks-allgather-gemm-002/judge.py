"""Offline dev-side judge for protocol-1 GPU batch `ks-allgather-gemm-002` (Refs #297, #2362)."""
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


def _bf16_pack_floats(vals):
    """Round each Python float via IEEE-754 binary32 -> nearest-even BF16 bytes."""
    packed_f32 = struct.pack(f'<{len(vals)}f', *(float(v) for v in vals))
    words = struct.unpack(f'<{len(vals)}I', packed_f32)
    bf16_words = []
    for bits in words:
        upper, lower = bits >> 16, bits & 0xFFFF
        if (bits & 0x7F800000) == 0x7F800000:
            if bits & 0x007FFFFF:
                upper |= 0x0040
        elif lower > 0x8000 or (lower == 0x8000 and (upper & 1)):
            upper += 1
        bf16_words.append(upper & 0xFFFF)
    return struct.pack(f'<{len(bf16_words)}H', *bf16_words)


_REF_CACHE = {}


def reference_outputs(test):
    """Compute per-rank expected BF16 allgather-GEMM outputs `allgather(A) @ B_r` in pure Python."""
    launch = test['launch']
    M, N, K = launch['M'], launch['N'], launch['K']
    ranks = test['ranks']
    cast_int8 = launch['input_cast'] == 'bf16'
    cache_key = (M, N, K, ranks, cast_int8, tuple((s['name'], s['sha256']) for s in test['inputs']))
    if cache_key in _REF_CACHE:
        return _REF_CACHE[cache_key]
    M_per_rank = M // ranks
    N_per_rank = N // ranks

    by_name = {spec['name']: gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen']) for spec in test['inputs']}
    a_t, b_t = by_name['A'], by_name['B']
    if cast_int8:
        a_vals = struct.unpack(f'<{ranks * M_per_rank * K}b', a_t.data)
        b_vals = struct.unpack(f'<{ranks * K * N_per_rank}b', b_t.data)
    else:
        a_vals, _ = interp_compare.decode(a_t)
        b_vals, _ = interp_compare.decode(b_t)

    # Allgather concatenates A[0], A[1], ..., A[ranks-1] along axis 0 into [M, K].
    a_rows = [a_vals[i * K:(i + 1) * K] for i in range(M)]

    expected = {}
    for r in range(ranks):
        base = r * K * N_per_rank
        b_cols = [
            [b_vals[base + k * N_per_rank + j] for k in range(K)]
            for j in range(N_per_rank)
        ]
        out_vals = [sum(map(mul, row, col)) for row in a_rows for col in b_cols]
        expected[r] = tensorfile.Tensor('bf16', (M, N_per_rank), _bf16_pack_floats(out_vals))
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


def _expected_variant_code(launch):
    if launch['variant'] == 'fixed':
        return 2 if launch['persistent'] else 1
    return 3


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
    exact_mode = test['launch']['input_cast'] == 'bf16'
    expected_code = _expected_variant_code(test['launch'])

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
            require(topo_vals[0] == r and topo_vals[1] == test['ranks'] and topo_vals[3] == expected_code,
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


def judge(folder, commit, t07_bundle=None, t07_commit=None):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), 'ks-allgather-gemm-002 batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = _check_bundle_envelope(batch, folder, commit)

    results = {}
    first_by_test = {}
    for test in batch['tests']:
        row = classify_test(test, folder / test['id'], manifest['tests'][test['id']])
        first_by_test[test['id']] = row.pop('_first_tensors', {})
        results[test['id']] = row

    report = {'batch_id': batch['batch_id'], 'request_commit': commit, 'tests': results}

    if t07_bundle is not None:
        require(t07_commit is not None, '--t07-request-commit is required when --t07-bundle is supplied')
        t07_dir = HERE.parent / 'ks-xfe-ag-gemm-t07-001'
        t07_batch = run.load_batch(t07_dir)
        t07_manifest = _check_bundle_envelope(t07_batch, Path(t07_bundle), t07_commit)
        pair_map = (
            ('ag_gemm/fixed/exact', 'xfe_t07/exact', True),
            ('ag_gemm/fixed/normal', 'xfe_t07/normal', False),
            ('ag_gemm/original/exact', 'xfe_t07/exact', True),
        )
        pairs = {}
        t07_tests = {t['id']: t for t in t07_batch['tests']}
        for ts_id, td_id, exact_mode in pair_map:
            key = f'{ts_id}__vs__{td_id}'
            td_status = t07_manifest['tests'][td_id]
            ts_row = results[ts_id]
            if ts_row['status'] != 'pass' or td_status != 'ok':
                pairs[key] = {
                    'status': 'mismatch',
                    'tilescale_status': ts_row['status'],
                    'triton_dist_status': td_status,
                }
                continue
            td_meta = _read_json(Path(t07_bundle) / td_id / 'meta.json')
            td_test = t07_tests[td_id]
            out_spec = next(s for s in td_test['outputs'] if s['name'] == 'output')
            per_rank = {}
            all_pass = True
            for r in range(2):
                td_digest = td_meta['runs'][0]['outputs'][f'rank{r}/output']
                td_t = _load_tensor(Path(t07_bundle) / td_id, f'rank{r}/output', td_digest,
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
    parser.add_argument('--t07-bundle', type=Path)
    parser.add_argument('--t07-request-commit')
    args = parser.parse_args()
    print(json.dumps(judge(args.bundle, args.request_commit, args.t07_bundle, args.t07_request_commit), indent=2))


if __name__ == '__main__':
    main()
