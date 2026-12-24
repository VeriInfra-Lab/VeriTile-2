"""Offline judge for `deepep-elect-lane-litmus-001` (owner list 80 item 5, DL-152).

The prediction is `record`: the judge reports which lane was elected, per member mask, and does
not expect lane 0. It checks well-formedness only:

- `shuffle_elect/*`: per launch, block and warp, the warps of the DL-152 groups
  (`warp % (n / 32) == 0`, or warp 0 for `n = 0`) elect exactly one lane and no other warp elects
  any; every value is 0 or 1; the generated CUDA calls `tl_shuffle_elect<n>`.
- `elect_sync/*`: lanes outside the warp's mask hold -1 in both outputs; inside the mask exactly
  one lane has predicate 1, and every member lane's leader equals that lane; the generated CUDA
  contains `elect.sync`.

A test is `recorded` when well-formed, `malformed` otherwise, `unavailable` when its status is
not `ok`. Exit 0 when every test is `recorded`, 1 otherwise, 2 on a malformed bundle.
"""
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
from gpurun import env, platform_facts, run  # noqa: E402
from interp import tensorfile  # noqa: E402

harness = run.load_entry('harness.py::request', HERE).__globals__
FULL_MASK = 0xFFFFFFFF  # T.shuffle_elect lowers to a full-mask elect.sync


class BundleError(ValueError):
    """Malformed bundle (CLI exit code 2)."""


def require(ok, message):
    if not ok:
        raise BundleError(message)


def ints(tensor):
    return struct.unpack(f'<{len(tensor.data) // 4}i', tensor.data)


def participating(n, warp):
    """DL-152: the warps of `T.shuffle_elect(n)` that elect one lane."""
    return warp == 0 if n == 0 else warp % (n // 32) == 0


def summarize(per_mask):
    """Histogram and the two questions the K25/K26 reading depends on, per member mask."""
    out = {}
    for mask, lanes in sorted(per_mask.items()):
        lowest = (mask & -mask).bit_length() - 1
        out[f'0x{mask:08x}'] = {
            'elections': sum(lanes.values()),
            'elected_lane_histogram': {str(k): v for k, v in sorted(lanes.items())},
            'always_lowest_member_lane': set(lanes) == {lowest},
            'always_lane_0': set(lanes) == {0},
        }
    return out


def check_shuffle_elect(launch, elected):
    blocks, threads, n = launch['blocks'], launch['threads'], launch['n']
    problems, lanes = [], Counter()
    for trial in range(launch['trials']):
        for block in range(blocks):
            for warp in range(threads // 32):
                base = (trial * blocks + block) * threads + warp * 32
                row = elected[base:base + 32]
                if any(v not in (0, 1) for v in row):
                    problems.append(f'trial {trial} block {block} warp {warp}: values outside 0/1')
                    continue
                chosen = [lane for lane, v in enumerate(row) if v == 1]
                if len(chosen) != (1 if participating(n, warp) else 0):
                    problems.append(f'trial {trial} block {block} warp {warp}: elected lanes {chosen}')
                lanes.update(chosen)
    return problems, {FULL_MASK: lanes}


def check_elect_sync(launch, elected, leader):
    blocks, threads, masks = launch['blocks'], launch['threads'], launch['masks']
    problems, per_mask = [], {}
    for trial in range(launch['trials']):
        for block in range(blocks):
            for warp in range(threads // 32):
                mask = harness['mask_of'](masks, block, warp)
                base = (trial * blocks + block) * threads + warp * 32
                pred, lead = elected[base:base + 32], leader[base:base + 32]
                where = f'trial {trial} block {block} warp {warp} mask 0x{mask:08x}'
                members = [lane for lane in range(32) if mask >> lane & 1]
                if any(pred[l] != -1 or lead[l] != -1 for l in range(32) if l not in members):
                    problems.append(f'{where}: write outside the mask')
                chosen = [l for l in members if pred[l] == 1]
                if len(chosen) != 1 or any(pred[l] not in (0, 1) for l in members):
                    problems.append(f'{where}: elected lanes {chosen}')
                    continue
                if any(lead[l] != chosen[0] for l in members):
                    problems.append(f'{where}: leader lanes {sorted({lead[l] for l in members})} vs elected {chosen[0]}')
                per_mask.setdefault(mask, Counter())[chosen[0]] += 1
    return problems, per_mask



def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as err:
        raise BundleError(f'corrupt or missing {Path(path).name}: {err}') from err


def read_output(test_dir, meta, spec):
    digest = meta.get('outputs', {}).get(f"out/{spec['name']}.tensor")
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f"missing digest for {spec['name']}")
    try:
        tensor = tensorfile.read(test_dir / 'out' / f"{spec['name']}.tensor", digest)
    except (OSError, ValueError) as err:
        raise BundleError(f"corrupt or missing {spec['name']}: {err}") from err
    require(tensor.dtype == spec['dtype'] and list(tensor.shape) == spec['shape'], f"{spec['name']} dtype/shape mismatch")
    return tensor


def check_envelope(batch, folder, commit):
    manifest = _read_json(folder / 'manifest.json')
    require((folder / 'DONE').is_file() and not (folder / 'TIMEOUT').exists(), 'incomplete bundle')
    require(not manifest.get('limits_exceeded') and manifest.get('env_mismatch') == [], 'unavailable bundle')
    require(isinstance(commit, str) and re.fullmatch('[0-9a-f]{40}', commit)
            and manifest.get('request_commit') == commit, 'bundle request_commit disagrees with expected commit')
    require(all(batch[k] == manifest.get(k) for k in ('protocol', 'mode', 'batch_id'))
            and set(manifest.get('tests', {})) == {t['id'] for t in batch['tests']}, 'manifest disagrees with request')
    require(not env.mismatches(batch['requires'], _read_json(folder / 'env.json')),
            'environment record does not meet requires')
    try:
        platform_facts.require_platform(batch, folder)
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise BundleError(f'invalid DL-03 platform metadata: {err}') from err
    return manifest


def classify(test, test_dir):
    meta = _read_json(test_dir / 'meta.json')
    tensors = {spec['name']: read_output(test_dir, meta, spec) for spec in test['outputs']}
    length = ints(tensors['meta'])[0]
    capacity = harness['SOURCE_CAPACITY']
    require(0 < length <= capacity and tensors['cuda_source'].data[length:] == bytes(capacity - length),
            f"{test['id']}: bad source length or padding")
    source = tensors['cuda_source'].data[:length].decode('utf-8', errors='replace')
    launch = test['launch']
    if launch['kind'] == 'shuffle_elect':
        problems, per_mask = check_shuffle_elect(launch, ints(tensors['elected']))
        lowered = bool(re.search(rf"tl_shuffle_elect\s*<\s*{launch['n']}\s*>", source))
    else:
        problems, per_mask = check_elect_sync(launch, ints(tensors['elected']), ints(tensors['leader']))
        lowered = 'elect.sync' in source
    if not lowered:
        problems.append('generated CUDA does not contain the elect instruction or template')
    return {'class': 'malformed' if problems else 'recorded', 'problems': problems[:20],
            'problem_count': len(problems), 'masks': summarize(per_mask)}


def judge(folder, commit):
    folder = Path(folder)
    batch = json.loads((HERE / 'batch.json').read_text(encoding='utf-8'))
    manifest = check_envelope(batch, folder, commit)
    rows = []
    for test in batch['tests']:
        status = manifest['tests'][test['id']]
        row = {'id': test['id'], 'status': status}
        row.update(classify(test, folder / test['id']) if status == 'ok' else {'class': 'unavailable'})
        rows.append(row)
    return {'batch_id': batch['batch_id'], 'request_commit': commit, 'prediction': 'record',
            'passed': all(r['class'] == 'recorded' for r in rows), 'tests': rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bundle', type=Path, help=f'Path to results/{HERE.name}')
    parser.add_argument('--request-commit', required=True)
    args = parser.parse_args(argv)
    try:
        report = judge(args.bundle, args.request_commit)
    except BundleError as err:
        print(f'BundleError: {err}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
