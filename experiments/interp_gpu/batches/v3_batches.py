"""Render or verify the v1 and distributed timing requests from the shared V3 plan."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from gpurun import run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = ROOT / 'bench/equiv/speedup/manifest.json'
IDS = {'agree': 'v3-agree-001', 'timing': 'v3-timing-001', 'dist': 'v3-dist-001'}
RANK_REQUESTS = {'t07': 'v3-t07-timing-001', 't08': 'v3-t08-timing-001'}
SOFTMAX = str(HERE.relative_to(ROOT) / IDS['agree'] / 'softmax.py')
DISTRIBUTED = str(HERE.relative_to(ROOT) / IDS['dist'])


def check_rs_layout(test):
    """Validate the physical expansion independently of the manifest's dimensions."""
    name = test['id']
    k = {'V3.8/normal': 64, 'V3.8/boundary': 72, 'V3.8/special': 64}.get(name)
    launch = test['launch']
    if (not k or test['ranks'] != 4 or launch['K'] != k
            or (launch['logical_rows_per_rank'], launch['logical_columns']) != (1, 2)
            or (launch['BLOCK_M'], launch['BLOCK_N'], launch['BLOCK_K']) != (128, 256, 64)
            or (launch['physical_M'], launch['physical_N']) != (4 * 128, 2 * 256)
            or launch['grid'] != [8] or launch['NUM_SMS'] != 8):
        raise ValueError(f'{name} invalid V3.8 launch geometry')
    # Per rank, A is expanded from 4 rows, B from 2 columns after transpose.
    # Both sides return one 128-row shard, spanning both 256-column tiles.
    for field, expected in (
            ('inputs', {'A': [4, 4, k], 'B': [4, k, 2]}),
            ('outputs', {'original': [128, 512], 'candidate': [128, 512]})):
        ports = test[field]
        if (len(ports) != len(expected)
                or any(p['dtype'] != 'bf16' for p in ports)
                or {p['name']: p['shape'] for p in ports} != expected):
            raise ValueError(f'{name} invalid V3.8 {field} for tile expansion')


def requests(plan):
    if plan["requests"] != IDS:
        raise ValueError("request ids differ from the V3 manifest")
    soft, ag, rs = plan['pairs']
    if [soft['id'], ag['id'], rs['id']] != ['V3.1', 'V3.7', 'V3.8']:
        raise ValueError('expected V3.1, V3.7 and V3.8')
    for pair in plan['pairs']:
        for key in ('source', 'proof'):
            if sha256((ROOT / pair[key]).read_bytes()).hexdigest() != pair[key + '_sha256']:
                raise ValueError(f"{pair['id']} {key} hash mismatch")
    req = plan['requirements']
    for mode, batch in IDS.items():
        pairs = [ag, rs] if mode == 'dist' else [soft]
        tests = []
        for pair in pairs:
            for case in pair['cases']:
                if mode == 'timing' and not case['timed']:
                    continue
                launch = {**pair['launch'], **case['params']}
                if pair is soft:
                    launch['grid'] = [launch['M']]
                elif pair is ag:
                    tiles = (2 * launch['rows'] + launch['BLOCK_M'] - 1) // launch['BLOCK_M']
                    launch['grid'] = [min(launch['NUM_SMS'], tiles)]
                t = dict(id=case['id'], frontend=pair['environment'], launch=launch,
                         inputs=case['inputs'], outputs=case['outputs'], repeats=pair['agreement_repeats'])
                if mode == 'dist':
                    filename = 't07' if pair is ag else 't08'
                    t.update(entry=f'{DISTRIBUTED}/{filename}.py::run', ranks=pair['ranks'],
                             launcher=req['distributed_launcher'],
                             outputs=[dict(case['outputs'][0], name=side) for side in ('original', 'candidate')])
                else:
                    t['pair'] = {side: f'{SOFTMAX}::{side}' for side in ('original', 'candidate')}
                    if mode == 'timing':
                        t.update(warmup=plan['timing']['warmup'], repeats=plan['timing']['repeats'])
                if pair is rs:
                    check_rs_layout(t)
                tests.append(t)
        yield dict(protocol=1, batch_id=batch, mode=mode, supersedes=None,
                   requires=dict(sm=req['sm'], gpus=max(p['ranks'] for p in pairs),
                                 nodes=req['nodes'], env=pairs[0]['environment']),
                   timeout_s=req['timeout_s'], tests=tests)


def rank_requests(plan):
    """Each normal case can be timed independently of the other allocation."""
    distributed = next(r for r in requests(plan) if r['mode'] == 'dist')
    for option, name in RANK_REQUESTS.items():
        case = {'t07': 'V3.7/normal', 't08': 'V3.8/normal'}[option]
        test, = [t for t in distributed['tests'] if t['id'] == case]
        schedule = plan['timing']
        if schedule['order'] != ['original', 'candidate']:
            raise ValueError('invalid timing order')
        # One launch, so one transport record for the entire paired schedule.
        request = dict(distributed, protocol=2, batch_id=name,
                       requires=dict(distributed['requires'], gpus=test['ranks']),
                       tests=[dict(test, repeats=1, rank_timing=dict(
                           warmup=schedule['warmup'], repeats=schedule['repeats']))])
        yield option, request


def check(directory, expected):
    actual = run.load_batch(directory)
    if actual != expected:
        raise ValueError(f"{expected['batch_id']} differs from the shared V3 plan")
    for test in actual['tests']:
        if test['id'].startswith('V3.8/'):
            check_rs_layout(test)
        with tempfile.TemporaryDirectory() as tmp:
            hashes = run.write_inputs(test, Path(tmp))
            if not hashes or not all(v['match'] for v in hashes.values()):
                raise ValueError(f"{test['id']} input hash mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    plan = json.loads(MANIFEST.read_text())
    for batch in [*requests(plan), *dict(rank_requests(plan)).values()]:
        directory = HERE / batch['batch_id']
        if args.write:
            directory.mkdir(exist_ok=True)
            (directory / 'batch.json').write_text(json.dumps(batch, indent=2) + '\n')
        check(directory, batch)
        print(batch['batch_id'], len(batch['tests']), 'requests and input hashes verified')


if __name__ == '__main__':
    main()
