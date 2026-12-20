"""Offline dev-side judge for protocol-1 GPU batch `ks-ag-group-gemm-002` (Refs #297, #2362)."""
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
from interp import gen_inputs, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
FIXTURE_X = ((1, 2), (3, 4))
FIXTURE_W = (((2, 1), (3, 2)), ((1, 4), (2, 5)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _i32_tuple(folder, key, digest, expected_shape):
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest for {key}')
    tensor = tensorfile.read(folder / 'out' / key / (digest + '.tensor'), digest)
    require(tensor.dtype == 'int32' and list(tensor.shape) == expected_shape,
            f'{key} dtype/shape mismatch')
    n = tensorfile.count(tensor.shape)
    return struct.unpack(f'<{n}i', tensor.data)


def expected_values(test):
    """Return exact expected (G, Ready, Y) per rank for a test."""
    if test['launch']['input_mode'] == 'fixture':
        xs = FIXTURE_X
        ws = FIXTURE_W
    else:
        by_name = {s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen']) for s in test['inputs']}
        x_flat = struct.unpack('<4i', by_name['X'].data)
        w_flat = struct.unpack('<8i', by_name['W'].data)
        xs = (x_flat[0:2], x_flat[2:4])
        ws = ((w_flat[0:2], w_flat[2:4]), (w_flat[4:6], w_flat[6:8]))

    g_flat = (xs[0][0], xs[0][1], xs[1][0], xs[1][1])
    swap = test['launch']['variant'] == 'swap_experts'
    out = {}
    for r in range(2):
        y = [0, 0]
        for expert in range(2):
            token = expert if swap else (1 - expert)
            y[token] = xs[token][0] * ws[r][expert][0] + xs[token][1] * ws[r][expert][1]
        # Ready[1 - r] is set by peer (1 - r) via dst_pe = 1 - (1 - r) = r; Ready[r] remains 0.
        ready = (0, 1) if r == 0 else (1, 0)
        out[r] = {'G': g_flat, 'Ready': ready, 'Y': tuple(y)}
    return out


def classify(test, folder, verdict):
    meta = _read_json(folder / 'meta.json')
    require(meta['status'] == verdict, f"{test['id']}: manifest and meta disagree")
    if verdict in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        return {'status': verdict, 'classification': verdict, 'repeats_ok': 0}
    require(verdict == 'ok', f"{test['id']}: unexpected status {verdict!r}")
    require(all(meta[k] == test[k] for k in ('launcher', 'ranks', 'repeats')),
            f"{test['id']}: wrong execution geometry")
    expected_inputs = {
        s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
        for s in test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta['runs']
    require(len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")
    expected = expected_values(test)
    shapes = {s['name']: s['shape'] for s in test['outputs']}
    keys = [f'rank{r}/{name}' for r in range(2) for name in ('G', 'Ready', 'Y')]
    counts = {k: Counter() for k in keys}
    variant = test['launch']['variant']

    mismatches = 0
    stale_reads = 0
    for i, record in enumerate(runs):
        require(record['status'] == 'ok' and record['exit_code'] == 0
                and record['rank_status'] == ['ok', 'ok'] and set(record['outputs']) == set(keys),
                f"{test['id']}: incomplete repeat {i}")
        for r in range(2):
            vals = {}
            for name in ('G', 'Ready', 'Y'):
                key = f'rank{r}/{name}'
                digest = record['outputs'][key]
                counts[key][digest] += 1
                vals[name] = _i32_tuple(folder, key, digest, shapes[name])
            if variant == 'drop_wait':
                # G and Ready must eventually match after host barrier; Y may observe stale G[1-r] == (0, 0).
                peer_token = 1 - r
                own_token = r
                own_ok = vals['Y'][own_token] == expected[r]['Y'][own_token]
                peer_ok = vals['Y'][peer_token] == expected[r]['Y'][peer_token]
                if not (vals['G'] == expected[r]['G'] and vals['Ready'] == expected[r]['Ready'] and own_ok):
                    mismatches += 1
                elif not peer_ok:
                    stale_reads += 1
            else:
                if vals != expected[r]:
                    mismatches += 1

    require(meta['distinct'] == {k: dict(v) for k, v in counts.items()},
            f"{test['id']}: distinct history mismatch")
    flaky = any(len(v) > 1 for v in counts.values())

    if variant == 'drop_wait':
        if mismatches:
            return {'status': 'unexpected_mismatch', 'classification': 'semantics', 'mismatches': mismatches,
                    'stale_reads': stale_reads, 'repeats_ok': len(runs)}
        return {'status': 'numerical_trigger' if stale_reads else 'no_trigger',
                'classification': 'expected_negative_trigger' if stale_reads else 'observational_no_trigger',
                'stale_reads': stale_reads, 'repeats_ok': len(runs), 'flaky': flaky}

    if mismatches and flaky:
        status = 'flaky_mismatch'
    elif mismatches:
        status = 'value_mismatch'
    elif flaky:
        status = 'flaky'
    else:
        status = 'pass'
    return {
        'status': status,
        'classification': 'pass' if status == 'pass' else ('flaky' if 'flaky' in status else 'semantics'),
        'mismatches': mismatches,
        'repeats_ok': len(runs),
        'flaky': flaky,
    }


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), 'ks-ag-group-gemm-002 batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = _read_json(folder / 'manifest.json')
    require((folder / 'DONE').is_file() and not (folder / 'TIMEOUT').exists()
            and not manifest['limits_exceeded'] and manifest['env_mismatch'] == [],
            'incomplete or unavailable bundle')
    require(isinstance(commit, str) and re.fullmatch('[0-9a-f]{40}', commit)
            and manifest['request_commit'] == commit
            and all(batch[k] == manifest[k] for k in ('protocol', 'mode', 'batch_id'))
            and set(manifest['tests']) == {t['id'] for t in batch['tests']},
            'wrong request or commit')
    machine = _read_json(folder / 'env.json')
    require(not env.mismatches(batch['requires'], machine) and len(machine.get('gpus', [])) >= 2
            and all(machine.get(k) for k in ('driver', 'cuda', 'python', 'os', 'kernel'))
            and machine.get('versions', {}).get('torch'),
            'invalid environment')
    platform_facts.require_platform(batch, folder)

    rows = {t['id']: classify(t, folder / t['id'], manifest['tests'][t['id']]) for t in batch['tests']}
    if rows['ag_group_gemm/fixture']['status'] != 'pass':
        drop = rows['ag_group_gemm/negative_drop_wait']
        if drop['status'] in ('numerical_trigger', 'no_trigger'):
            drop['status'] = 'invalid_control'
            drop['classification'] = 'invalid_control'
    return {'batch_id': batch['batch_id'], 'request_commit': commit, 'tests': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    args = parser.parse_args()
    print(json.dumps(judge(args.bundle, args.request_commit), indent=2))


if __name__ == '__main__':
    main()
