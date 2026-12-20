"""Offline dev-side judge for protocol-1 GPU batch `ks-p2p-001` (Refs #297, #296)."""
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


def expected_dst_tensors(test):
    """Build exact expected raw BF16 destination tensors for rank 0 and rank 1."""
    launch = test['launch']
    tokens, token_dim, guard_rows = launch['tokens'], launch['token_dim'], launch['guard_rows']
    src_spec, = test['inputs']
    dst_spec = next(s for s in test['outputs'] if s['name'] == 'dst')
    src = gen_inputs.generate(src_spec['dtype'], src_spec['shape'], src_spec['gen'])
    sentinel_word = tensorfile.sentinel_bytes('bf16', dst_spec.get('sentinel'))
    guard_bytes = sentinel_word * (guard_rows * token_dim)
    full_sentinel = sentinel_word * ((tokens + guard_rows) * token_dim)
    return {
        0: tensorfile.Tensor('bf16', (tokens + guard_rows, token_dim), src.data + guard_bytes),
        1: tensorfile.Tensor('bf16', (tokens + guard_rows, token_dim), full_sentinel),
    }


def classify(test, test_dir, status):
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
    exp_dst = expected_dst_tensors(test)
    dst_spec = next(s for s in test['outputs'] if s['name'] == 'dst')
    status_spec = next(s for s in test['outputs'] if s['name'] == 'status')
    tokens = test['launch']['tokens']
    token_dim = test['launch']['token_dim']
    sm = test['launch']['sm']
    nbytes = tokens * token_dim * 2
    payload_bytes = nbytes

    keys = [f'rank{r}/{name}' for r in range(2) for name in ('dst', 'status')]
    counts = {k: Counter() for k in keys}
    payload_mismatches = 0
    guard_overwritten = 0
    rank1_touched = 0

    for i, record in enumerate(runs):
        require(record['status'] == 'ok' and record['exit_code'] == 0
                and record['rank_status'] == ['ok', 'ok'] and set(record['outputs']) == set(keys),
                f"{test['id']}: incomplete repeat {i}")
        for r in range(2):
            st_key = f'rank{r}/status'
            st_digest = record['outputs'][st_key]
            counts[st_key][st_digest] += 1
            st_t = _load_tensor(test_dir, st_key, st_digest, status_spec['dtype'], status_spec['shape'])
            st_vals = struct.unpack('<4i', st_t.data)
            require(st_vals == (r, 2, sm, nbytes), f"{test['id']}: unexpected status on rank {r}: {st_vals}")

            dst_key = f'rank{r}/dst'
            dst_digest = record['outputs'][dst_key]
            counts[dst_key][dst_digest] += 1
            dst_t = _load_tensor(test_dir, dst_key, dst_digest, dst_spec['dtype'], dst_spec['shape'])
            if r == 0:
                if dst_t.data[:payload_bytes] != exp_dst[0].data[:payload_bytes]:
                    payload_mismatches += 1
                if dst_t.data[payload_bytes:] != exp_dst[0].data[payload_bytes:]:
                    guard_overwritten += 1
            else:
                if dst_t.data != exp_dst[1].data:
                    rank1_touched += 1

    require(meta['distinct'] == {k: dict(v) for k, v in counts.items()},
            f"{test['id']}: distinct counts disagree with runs")
    flaky = any(len(v) > 1 for v in counts.values())

    if guard_overwritten:
        verdict = 'guard_overwritten'
    elif rank1_touched:
        verdict = 'rank1_footprint_violation'
    elif payload_mismatches and flaky:
        verdict = 'flaky_mismatch'
    elif payload_mismatches:
        verdict = 'value_mismatch'
    elif flaky:
        verdict = 'flaky'
    else:
        verdict = 'pass'

    return {
        'status': verdict,
        'classification': 'pass' if verdict == 'pass' else ('flaky' if 'flaky' in verdict else 'semantics'),
        'repeats_ok': len(runs),
        'bit_identical': verdict == 'pass',
        'flaky': flaky,
        'payload_mismatches': payload_mismatches,
        'guard_overwritten': guard_overwritten,
        'rank1_touched': rank1_touched,
    }


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), 'ks-p2p-001 batch.json drifted from harness.py::request()')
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
    return {'batch_id': batch['batch_id'], 'request_commit': commit, 'tests': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    args = parser.parse_args()
    print(json.dumps(judge(args.bundle, args.request_commit), indent=2))


if __name__ == '__main__':
    main()
