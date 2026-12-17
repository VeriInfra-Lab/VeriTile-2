"""Check a complete protocol-1 A07 result bundle offline, without GPU imports."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'scripts'))
from gpurun import env, platform_facts, run
from interp import tensorfile

harness = run.load_entry('harness.py::request', HERE)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def words(folder, key, digest):
    require(re.fullmatch('[0-9a-f]{64}', digest), 'invalid output hash')
    tensor = tensorfile.read(folder / 'out' / key / (digest + '.tensor'))
    require(tensor.dtype == 'int32' and tensor.shape == (3,) and tensor.sha256() == digest,
            f'{key} tensor differs from its metadata')
    return struct.unpack('<iii', tensor.data)


def classify(test, folder, verdict):
    meta = read(folder / 'meta.json')
    require(meta['status'] == verdict, 'manifest and test disagree')
    if verdict in ('runtime_error', 'timeout', 'skipped_env'):
        return dict(status=verdict)
    require(verdict in ('ok', 'compile_error'), 'unexpected status')
    require(all(meta[k] == test[k] for k in ('launcher', 'ranks', 'repeats')) and meta['inputs'] == {},
            'wrong execution geometry')
    runs = meta['runs']
    require(0 < len(runs) <= test['repeats'], 'missing or extra repeats')
    keys = ['rank0/words', 'rank1/words']
    counts = {k: Counter() for k in keys}
    stale = 0
    for i, record in enumerate(runs):
        if verdict == 'compile_error' and i == len(runs) - 1:
            require(record['status'] == 'compile_error' and len(record['rank_status']) == 2
                    and 'compile_error' in record['rank_status'] and record['exit_code'] not in (0, None)
                    and record['outputs'] == {}, 'missing compile evidence')
            return dict(status='compile_rejection', failed_repeat=i)
        require(record['status'] == 'ok' and record['exit_code'] == 0 and record['rank_status'] == ['ok', 'ok']
                and set(record['outputs']) == set(keys), 'incomplete rank evidence')
        pair = []
        for k in keys:
            digest = record['outputs'][k]
            counts[k][digest] += 1
            pair.append(words(folder, k, digest))
        sender, receiver = pair
        require(sender == (0, 0, -1) and receiver[:2] == (42, 1) and receiver[2] in (0, 42),
                'unexpected peer data, tail or local sentinel')
        stale += (receiver[2] == 0)
    require(verdict == 'ok' and len(runs) == test['repeats'] and meta['distinct'] == counts,
            'incomplete output history')
    return dict(status='numerical_trigger' if stale else 'no_trigger',
                stale_reads=stale, repeats=len(runs))


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == harness(), 'A07 request drift')
    manifest = read(folder / 'manifest.json')
    require((folder / 'DONE').is_file() and not (folder / 'TIMEOUT').exists()
            and manifest['limits_exceeded'] is False and manifest['env_mismatch'] == [],
            'incomplete or unavailable bundle')
    require(re.fullmatch('[0-9a-f]{40}', commit) and manifest['request_commit'] == commit
            and all(batch[k] == manifest[k] for k in ('protocol', 'mode', 'batch_id'))
            and set(manifest['tests']) == {t['id'] for t in batch['tests']}, 'wrong request')
    machine = read(folder / 'env.json')
    require(not env.mismatches(batch['requires'], machine) and len(machine['gpus']) == 2
            and all(machine.get(k) for k in ('driver', 'cuda', 'python', 'os', 'kernel'))
            and machine['versions'].get('torch'), 'invalid environment')
    platform_facts.require_platform(batch, folder)
    rows = {t['id']: classify(t, folder / t['id'], manifest['tests'][t['id']]) for t in batch['tests']}
    if rows['control']['status'] != 'no_trigger':
        if rows['control']['status'] == 'numerical_trigger':
            rows['control']['status'] = 'control_anomaly'
        for k, row in rows.items():
            if k != 'control' and row['status'] in ('numerical_trigger', 'no_trigger'):
                row['status'] = 'invalid_control'
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    args = parser.parse_args()
    print(json.dumps(judge(args.bundle, args.request_commit), indent=2))
