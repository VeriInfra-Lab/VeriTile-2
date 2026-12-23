"""Judge the repaired-pipeline request `deepep-v1-variant-intranode-005` and its original control."""
import argparse
import json
from pathlib import Path

import judge
from judge_variant import source_error

NAME = 'deepep-v1-variant-intranode-005'
# dispatch-release, combine-cta, notify-barrier-acquire and notify-combine-barrier-acquire, applied in this order
# by `git apply` to the pinned files; GNU patch gives the same bytes.
REPAIRED = {
    'intranode/combine.py': '3dcbf6f4f7d701b2efe4448a55d388e16f9d603e4935de1a9bfe1bfda8f62f38',
    'intranode/dispatch.py': 'dc17a22b2797be77ebe850620165301d4e4ace3836d7a1f2f12df9f85297251f',
}
ENTRIES = {'experiments/interp_gpu/deepep_v1/dispatch_variant.py::run_repaired': REPAIRED,
           'experiments/interp_gpu/deepep_v1/dispatch_variant.py::run_original': {}}
LIMIT = (
    '`equal` shows that the source completes with reference outputs, including the cached dispatch; '
    'it does not observe the races the repairs remove, and an `equal` control is expected.'
)


def judge_repaired(bundle, batch_dir=judge.BATCHES / NAME):
    bundle = Path(bundle)
    batch = json.loads((batch_dir / 'batch.json').read_text())
    tests = batch.get('tests')
    if not isinstance(tests, list) or not tests:
        raise ValueError('no test results to judge: the batch has no tests')
    original = json.loads(Path(__file__).with_name('source-sha256.json').read_text())['original']
    results = judge.judge(batch_dir, bundle)  # value oracle for every output, platform and A8 checks
    if len(results) != len(tests) or all(r['status'] == 'not_run' for r in results):
        raise ValueError('missing test results: one judgment per batch test is required')
    for test, result in zip(tests, results):
        if result['status'] != 'ok':
            continue
        folder = bundle / test['id']
        meta = json.loads((folder / 'meta.json').read_text())
        if test['entry'] not in ENTRIES:
            raise ValueError(f"unknown entry {test['entry']!r}")
        error = source_error(folder, test, original, ENTRIES[test['entry']])
        if error is not None:
            result['differences'].append({'output': 'source hashes', 'error': error})
        inputs = {i['name']: i['sha256'] for i in test['inputs']}
        if (meta['status'] != 'ok' or meta['ranks'] != test['ranks'] or meta['repeats'] != test['repeats'] or
                {k: v['sha256'] for k, v in meta['inputs'].items()} != inputs):
            result['differences'].append({'output': 'metadata', 'error': 'ranks, repeats or inputs differ'})
        for key, seen in meta['distinct'].items():
            if sum(seen.values()) != test['repeats']:
                result['differences'].append({'output': key, 'error': 'not one tensor per repeat', 'found': seen})
        result['verdict'] = 'different' if result['differences'] else 'equal'
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('bundle', type=Path)
    args = cli.parse_args()
    try:
        results = judge_repaired(args.bundle)
    except KeyError as exc:
        cli.exit(1, f'Missing result data: {exc}\n')
    except (OSError, ValueError) as exc:
        cli.exit(1, f'Cannot judge result bundle: {exc}\n')
    print(LIMIT)
    print(judge.render(results))
    raise SystemExit(0 if all(r['verdict'] == 'equal' for r in results) else 1)
