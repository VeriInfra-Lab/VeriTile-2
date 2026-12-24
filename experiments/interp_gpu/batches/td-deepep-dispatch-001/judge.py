"""Offline judge for Protocol-1 GPU batch `td-deepep-dispatch-001` (#2597, owner list 79 item 3c).

`reference_outputs(test)` computes every per-rank output in pure Python from the request's
generated inputs, following the DeepEP v1 intranode definitions (see README.md). Payloads are
copied bytes, so every comparison is bit for bit.
"""
import argparse
from collections import Counter
import functools
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import env, platform_facts, run  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402

runner = run.load_entry('runner.py::request', HERE).__globals__
# Outputs a control may change; everything else must still agree. The first name must disagree.
AFFECTED = {
    'layout_clamp': ('layout', 'notify', 'recv_x', 'recv_topk_idx', 'recv_topk_weights', 'dispatch_meta',
                     'recv_x_round2', 'dispatch_meta_round2'),
    'zero_expert_counts': ('notify', ),
    'zero_x': ('recv_x', ),
    'skip_cached_notify': ('cached_cells', 'recv_x_round2', 'dispatch_meta_round2'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _i32(values):
    return struct.pack(f'<{len(values)}i', *values)


def channel_ranges(T, C):
    per = -(-T // C)
    starts = [min(per * c, T) for c in range(C)]
    return [(s, min(s + per, T)) for s in starts]


def layout(idx, E, R):
    """K22 for one rank: per-rank counts, per-expert counts and the token-in-rank flags."""
    L = E // R
    per_expert = [sum(row.count(e) for row in idx) for e in range(E)]
    in_rank = [[any(0 <= v < R * L and v // L == r for v in row) for r in range(R)] for row in idx]
    per_rank = [sum(flags[r] for flags in in_rank) for r in range(R)]
    return per_rank, per_expert, in_rank


def reference_outputs(test):
    """Expected bytes of every output, keyed by rank and output name."""
    return _reference(json.dumps({k: test[k] for k in ('launch', 'ranks', 'inputs')}, sort_keys=True))


@functools.lru_cache(maxsize=None)
def _reference(key):
    test = json.loads(key)
    p, R = test['launch'], test['ranks']
    T, H, K, E, C, align = p['T'], p['H'], p['K'], p['E'], p['C'], p['align']
    L, M = E // R, R * T
    by_name = {s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen']).data for s in test['inputs']}
    flat_idx = struct.unpack(f'<{R * T * K}q', by_name['topk_idx'])
    idx = [[list(flat_idx[(s * T + t) * K:(s * T + t + 1) * K]) for t in range(T)] for s in range(R)]

    def row(name, s, t, width, size):
        start = ((s * T + t) * width) * size
        return by_name[name][start:start + width * size]

    lay = [layout(idx[s], E, R) for s in range(R)]
    ranges = channel_ranges(T, C)
    # count[s][d][c]: tokens of rank s in channel c that go to rank d.
    count = [[[sum(lay[s][2][t][d] for t in range(a, b)) for a, b in ranges] for d in range(R)] for s in range(R)]
    out = {}
    for r in range(R):
        per_rank, per_expert, in_rank = lay[r]
        prefix = [[sum(lay[i][0][j] for i in range(k + 1)) for j in range(R)] for k in range(R)]
        n_recv = sum(lay[i][0][r] for i in range(R))
        experts = [sum(lay[i][1][r * L + l] for i in range(R)) for l in range(L)]
        experts = [-(-v // align) * align for v in experts]
        chan_prefix = [[sum(count[r][d][:c + 1]) for c in range(C)] for d in range(R)]

        rows = [(s, t) for s in range(R) for t in range(T) if lay[s][2][t][r]]
        assert len(rows) == n_recv
        recv_x = b''.join(row('x', s, t, H, 2) for s, t in rows) + bytes(2 * H * (M - n_recv))
        recv_x2 = b''.join(row('x_round2', s, t, H, 2) for s, t in rows) + bytes(2 * H * (M - n_recv))
        topk, weights = bytearray(), bytearray()
        for s, t in rows:
            for j, v in enumerate(idx[s][t]):
                local = v - r * L if r * L <= v < r * L + L else -1
                topk += struct.pack('<q', local)
                weights += row('topk_weights', s, t, K, 4)[4 * j:4 * j + 4] if local >= 0 else bytes(4)
        topk += struct.pack('<q', -1) * (K * (M - n_recv))
        weights += bytes(4 * K * (M - n_recv))
        src = [t for _, t in rows] + [-1] * (M - n_recv)
        recv_offset = [sum(count[s][r][:c]) for s in range(R) for c in range(C)]
        send_head = []
        for t in range(T):
            c = next(i for i, (a, b) in enumerate(ranges) if a <= t < b)
            a = ranges[c][0]
            send_head += [sum(in_rank[u][d] for u in range(a, t)) if in_rank[t][d] else -1 for d in range(R)]
        meta = _i32(src + recv_offset + send_head)
        zeros = bytes(4 * 4 * C * R)
        out[r] = {
            'layout': _i32(per_rank + per_expert + [int(f) for flags in in_rank for f in flags]),
            'notify': _i32([n_recv] + experts + [v for line in prefix for v in line] +
                           [v for line in chan_prefix for v in line]),
            'notify_cells': zeros,
            'recv_x': recv_x,
            'recv_topk_idx': bytes(topk),
            'recv_topk_weights': bytes(weights),
            'dispatch_meta': meta,
            'cached_cells': zeros,
            'recv_x_round2': recv_x2,
            'dispatch_meta_round2': meta,
        }
    return out


def _load_tensor(test_dir, key, digest, spec):
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest for {key}')
    tensor = tensorfile.read(test_dir / 'out' / key / (digest + '.tensor'), digest)
    require(tensor.dtype == spec['dtype'] and list(tensor.shape) == spec['shape'], f'{key} dtype/shape mismatch')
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
    require(not env.mismatches(batch['requires'], machine)
            and len(machine.get('gpus', [])) >= batch['requires']['gpus']
            and all(machine.get(k) for k in ('driver', 'cuda', 'python', 'os', 'kernel'))
            and machine.get('versions', {}).get('torch'),
            'invalid environment record')
    platform_facts.require_platform(batch, folder)
    return manifest


def classify_test(test, test_dir, status):
    control = test['launch']['control']
    expected_outcome = 'fail' if control else 'pass'
    meta = _read_json(test_dir / 'meta.json')
    require(meta['status'] == status, f"{test['id']}: manifest and meta disagree")
    if status != 'ok':
        require(status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'),
                f"{test['id']}: unexpected status {status!r}")
        return {'status': status, 'expected_outcome': expected_outcome, 'overall_ok': False}
    require(all(meta[k] == test[k] for k in ('launcher', 'ranks', 'repeats')), f"{test['id']}: wrong geometry")
    expected_inputs = {s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
                       for s in test['inputs']}
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")
    runs = meta['runs']
    require(len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")
    ref = reference_outputs(test)
    specs = {s['name']: s for s in test['outputs']}
    keys = {f'rank{r}/{n}' for r in range(test['ranks']) for n in specs}
    distinct = {k: Counter() for k in keys}
    disagree = Counter()  # output name -> number of (repeat, rank) pairs that disagree
    for i, record in enumerate(runs):
        require(record['status'] == 'ok' and record['exit_code'] == 0
                and record['rank_status'] == ['ok'] * test['ranks'] and set(record['outputs']) == keys,
                f"{test['id']}: incomplete repeat {i}")
        for key, digest in record['outputs'].items():
            distinct[key][digest] += 1
            rank, name = key.split('/')
            tensor = _load_tensor(test_dir, key, digest, specs[name])
            if tensor.data != ref[int(rank[4:])][name]:
                disagree[name] += 1
    require(meta['distinct'] == {k: dict(v) for k, v in distinct.items()}, f"{test['id']}: distinct counts disagree")
    flaky = any(len(v) > 1 for v in distinct.values())
    affected = AFFECTED.get(control, ())
    unexpected = sorted(n for n in disagree if n not in affected)
    if control:
        # The named output must disagree on some rank in every repeat; unaffected outputs must agree.
        overall_ok = not unexpected and all(
            any(_load_tensor(test_dir, f'rank{r}/{affected[0]}', record['outputs'][f'rank{r}/{affected[0]}'],
                             specs[affected[0]]).data != ref[r][affected[0]] for r in range(test['ranks']))
            for record in runs)
        classification = 'expected_fail_observed' if overall_ok else 'unexpected_control_result'
    else:
        overall_ok = not disagree and not flaky
        classification = 'pass' if overall_ok else ('flaky' if flaky else 'value_mismatch')
    return {'status': status, 'expected_outcome': expected_outcome, 'classification': classification,
            'overall_ok': overall_ok, 'flaky': flaky, 'disagreeing_outputs': dict(disagree),
            'unexpected_disagreements': unexpected, 'repeats_ok': len(runs)}


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == runner['request'](), f"{runner['BATCH_ID']} batch.json drifted from runner.py::request()")
    folder = Path(folder)
    manifest = _check_bundle_envelope(batch, folder, commit)
    results = {t['id']: classify_test(t, folder / t['id'], manifest['tests'][t['id']]) for t in batch['tests']}
    return {'batch_id': batch['batch_id'], 'request_commit': commit,
            'overall': 'pass' if all(r['overall_ok'] for r in results.values()) else 'fail', 'tests': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='path to the GPU result bundle directory')
    parser.add_argument('--request-commit', required=True, help='40-hex commit of the request')
    args = parser.parse_args(argv)
    report = judge(args.bundle, args.request_commit)
    print(json.dumps(report, indent=2))
    return 0 if report['overall'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
