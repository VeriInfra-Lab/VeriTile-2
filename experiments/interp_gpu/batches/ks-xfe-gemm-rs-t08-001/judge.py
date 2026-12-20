"""Offline dev-side judge for `ks-xfe-gemm-rs-t08-001` and cross-front-end pairing (Refs #297)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import env, platform_facts, run
from interp import compare as interp_compare, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
ts_reference_outputs = run.load_entry('experiments/interp_gpu/batches/ks-gemm-rs-001/judge.py::reference_outputs', ROOT)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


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
    require(meta['status'] == status, f"{test['id']}: manifest and meta disagree")
    if status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        return {'status': status, 'classification': status, 'repeats_ok': 0}
    require(status == 'ok', f"{test['id']}: unexpected status {status!r}")
    require(all(meta[k] == test[k] for k in ('launcher', 'ranks', 'repeats')),
            f"{test['id']}: wrong execution geometry")
    expected_inputs = {
        s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
        for s in test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta['runs']
    require(len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")
    refs = ts_reference_outputs(test)
    out_spec = next(s for s in test['outputs'] if s['name'] == 'output')
    topo_spec = next(s for s in test['outputs'] if s['name'] == 'topology')
    exact_mode = test['launch']['input_cast'] == 'fp16'

    counts = {f'rank{r}/{name}': Counter() for r in range(2) for name in ('output', 'topology')}
    mismatches = 0
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    bit_identical_all = True
    first_tensors = {}

    for i, record in enumerate(runs):
        require(record['status'] == 'ok' and record['exit_code'] == 0
                and record['rank_status'] == ['ok', 'ok'] and set(record['outputs']) == set(counts),
                f"{test['id']}: incomplete repeat {i}")
        for r in range(2):
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            topo_t = _load_tensor(test_dir, topo_key, topo_digest, topo_spec['dtype'], topo_spec['shape'])
            topo_vals = struct.unpack('<4i', topo_t.data)
            require(topo_vals[0] == r and topo_vals[1] == 2 and topo_vals[3] == 1,
                    f"{test['id']}: unexpected topology on rank {r}: {topo_vals}")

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
            ok = bool(cmp_res['bit_identical']) if exact_mode else bool(cmp_res['passed'])
            if not ok:
                mismatches += 1

    require(meta['distinct'] == {k: dict(v) for k, v in counts.items()},
            f"{test['id']}: distinct counts disagree with runs")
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
        'mismatches': mismatches,
        '_first_tensors': first_tensors,
    }


def judge(folder, commit, tilescale_bundle=None, tilescale_commit=None):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), 'ks-xfe-gemm-rs-t08-001 batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = _check_bundle_envelope(batch, folder, commit)

    results = {}
    first_by_test = {}
    for test in batch['tests']:
        row = classify_test(test, folder / test['id'], manifest['tests'][test['id']])
        first_by_test[test['id']] = row.pop('_first_tensors', {})
        results[test['id']] = row

    report = {'batch_id': batch['batch_id'], 'request_commit': commit, 'tests': results}

    if tilescale_bundle is not None:
        require(tilescale_commit is not None, '--tilescale-request-commit is required with --tilescale-bundle')
        ts_dir = HERE.parent / 'ks-gemm-rs-001'
        ts_batch = run.load_batch(ts_dir)
        ts_manifest = _check_bundle_envelope(ts_batch, Path(tilescale_bundle), tilescale_commit)
        ts_tests = {t['id']: t for t in ts_batch['tests']}
        pair_map = (
            ('xfe_t08/exact', 'gemm_rs/overlapped/exact', True),
            ('xfe_t08/normal', 'gemm_rs/overlapped/normal', False),
            ('xfe_t08/exact', 'gemm_rs/two_phase_control/exact', True),
        )
        pairs = {}
        for td_id, ts_id, exact_mode in pair_map:
            key = f'{td_id}__vs__{ts_id}'
            td_row = results[td_id]
            ts_status = ts_manifest['tests'][ts_id]
            if td_row['status'] != 'pass' or ts_status != 'ok':
                pairs[key] = {
                    'status': 'mismatch',
                    'triton_dist_status': td_row['status'],
                    'tilescale_status': ts_status,
                }
                continue
            ts_meta = _read_json(Path(tilescale_bundle) / ts_id / 'meta.json')
            ts_test = ts_tests[ts_id]
            out_spec = next(s for s in ts_test['outputs'] if s['name'] == 'output')
            per_rank = {}
            all_ok = True
            for r in range(2):
                ts_digest = ts_meta['runs'][0]['outputs'][f'rank{r}/output']
                ts_t = _load_tensor(Path(tilescale_bundle) / ts_id, f'rank{r}/output', ts_digest,
                                    out_spec['dtype'], out_spec['shape'])
                cmp_res = interp_compare.compare(ts_t, first_by_test[td_id][r], out_spec.get('sentinel'))
                ok = bool(cmp_res['bit_identical']) if exact_mode else bool(cmp_res['passed'])
                all_ok = all_ok and ok
                per_rank[f'rank{r}'] = cmp_res
            pairs[key] = {'status': 'agree' if all_ok else 'mismatch', 'ranks': per_rank}
        report['cross_frontend_pairs'] = pairs

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--tilescale-bundle', type=Path)
    parser.add_argument('--tilescale-request-commit')
    args = parser.parse_args()
    print(json.dumps(judge(args.bundle, args.request_commit, args.tilescale_bundle, args.tilescale_request_commit), indent=2))


if __name__ == '__main__':
    main()
