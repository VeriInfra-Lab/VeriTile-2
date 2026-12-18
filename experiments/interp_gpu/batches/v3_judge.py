"""Read protocol-v1 and distributed timing bundles and print the V3 table. Use --request-commit or per-bundle pins for any results.

Pass the coordinator's 40-digit merged request commit via --request-commit, or
override individual bundles with --agree-request-commit, --timing-request-commit,
--dist-request-commit, --t07-request-commit, or --t08-request-commit when
agreement and timing requests were announced at different merged revisions.
Without --references, verdicts compare only the two GPU sides and no ratio is
emitted. Reference files are CASE/NAME.tensor or CASE/rankR/NAME.tensor, using
the shared plan's output name and full physical shape. A contradictory run
withholds speedup.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from gpurun import env
from gpurun.platform_facts import a8_link_failures, require_platform
from interp import tensorfile
from interp.compare_pair import compare_pair
import v3_batches as batches

SIDES = ('original', 'candidate')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_bundle(path, request, expected_commit):
    batch = request['batch_id']
    require((path / 'DONE').is_file(), f'{batch} missing DONE')
    manifest = json.loads((path / 'manifest.json').read_text())
    machine = json.loads((path / 'env.json').read_text())
    require(all(manifest[field] == request[field] for field in ('protocol', 'batch_id', 'mode'))
            and not manifest['limits_exceeded'] and manifest['request_commit'] == expected_commit
            and expected_commit and re.fullmatch('[0-9a-f]{40}', expected_commit),
            f'{batch} invalid result manifest or missing/mismatched --request-commit')
    require_platform(request, path)
    successful = 'ok' in manifest['tests'].values()
    if successful:
        require(not manifest['env_mismatch'] and not env.mismatches(request['requires'], machine),
                f'{batch} environment mismatch')
        versions = machine['versions']
        modules = ['torch', 'triton']
        if request['mode'] == 'dist':
            modules.extend(['triton_dist', 'nvshmem_library', 'nvshmem_bindings'])
        require(all(versions.get(name) for name in modules)
                and all(machine.get(k) for k in ('python', 'cuda', 'driver'))
                and all('H800' in gpu['name'] and gpu['sm'] == 90
                        for gpu in machine['gpus'][:request['requires']['gpus']]),
                f'{batch} missing H800 or software evidence')
    return manifest, machine


def test_meta(path, manifest, test):
    case = test['id']
    status = manifest['tests'].get(case)
    if status is None:
        return {'status': 'not run'}
    meta = json.loads((path / case / 'meta.json').read_text())
    require(status == meta['status'], f'{case} inconsistent status')
    if status == 'ok':
        inputs = {port['name']: dict(expected_sha256=port['sha256'], sha256=port['sha256'], match=True)
                  for port in test['inputs']}
        require(meta['inputs'] == inputs and meta['repeats'] == test['repeats'],
                f'{case} input hashes or repeat count differ')
    return meta


def pairs(path, test, meta):
    if 'ranks' not in test:
        file = test['outputs'][0]['name'] + '.tensor'
        result = []
        for side in SIDES:
            digest = meta['outputs'][side + '/' + file]
            require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid {side} hash')
            result.append(tensorfile.read(path / side / file, digest))
        yield 0, None, result
        return
    n = test['ranks']
    require(meta['ranks'] == n and meta['launcher'] == test['launcher']
            and len(meta['runs']) == test['repeats'], 'incomplete dist launch')
    seen = defaultdict(Counter)
    for i, run in enumerate(meta['runs']):
        require(run['status'] == 'ok' and run['exit_code'] == 0 and run['rank_status'] == ['ok'] * n,
                f'dist repeat {i} failed')
        for rank in range(n):
            result = []
            for side in SIDES:
                key = f'rank{rank}/{side}'
                digest = run['outputs'][key]
                require(re.fullmatch('[0-9a-f]{64}', digest), f'invalid output hash for {key}')
                seen[key][digest] += 1
                result.append(tensorfile.read(path / 'out' / key / (digest + '.tensor'), digest))
            yield i, rank, result
    require(seen == meta['distinct'], 'dist hash counts differ')


def replicated(tensor):
    # V3.8 has one logical output per 128 x 256 rectangle.
    return all(tensor.element(index) == tensor.element((index % 512) // 256 * 256)
               for index in range(128 * 512))


def judge(path, test, meta, case, references, request=None):
    spec = case['outputs'][0]
    first = None
    checked = set()
    for i, rank, outputs in pairs(path / test['id'], test, meta):
        ref = None
        if references:
            parent = references / test['id']
            ref = tensorfile.read((parent if rank is None else parent / f'rank{rank}') / (spec['name'] + '.tensor'))
        # Every occurrence was read and hash-checked above. A repeated byte
        # triple needs the same numerical comparison only once per case.
        signature = tuple(t.sha256() for t in outputs) + (ref.sha256() if ref else None,)
        if signature in checked:
            continue
        checked.add(signature)
        location = f'repeat {i}' + ('' if rank is None else f' rank {rank}')
        for side, tensor in zip(SIDES, outputs):
            require(tensor.dtype == spec['dtype'] and list(tensor.shape) == spec['shape'], 'wrong output type/shape')
            if not all(tensorfile.written_mask(tensor, spec['sentinel'])):
                first = first or f'footprint ({location} {side})'
            if test['id'].startswith('V3.8/') and not replicated(tensor):
                first = first or f'tile replication ({location} {side})'
        for comparison, checks in compare_pair(*outputs, ref, spec['sentinel']).items():
            if not checks['passed']:
                bad = ', '.join(f'{k}={checks[k]}' for k in ('footprint', 'exact', 'nan_inf', 'gate') if checks[k])
                first = first or f'{comparison} {bad} ({location})'
    if any(len(values) != 1 for values in meta.get('distinct', {}).values()):
        first = 'flaky' + (f', {first}' if first else '')
    a8_errors = a8_link_failures(request or {}, test, meta)
    if a8_errors:
        a8_text = '; '.join(a8_errors)
        first = f'{first}; {a8_text}' if first else a8_text
    if first:
        return 'finding — ' + first
    return 'agree' if references else 'pair match only'


def medians(test, meta):
    require(meta['order'] == list(SIDES) and meta['launch'] == test['launch']
            and meta['warmup'] == test['warmup'] and meta['active'] is None,
            'incorrect timing order, launch, warm-up or active sample')
    values = []
    for side in SIDES:
        record = meta['timing'][side]
        for key, n in [('warmup_wall_times_s', test['warmup']), ('wall_times_s', test['repeats'])]:
            require(len(record[key]) == n and all(type(x) in (int, float) and math.isfinite(x) and x > 0
                                                 for x in record[key]), f'{side} invalid {key}')
        value = median(record['wall_times_s'])
        require(value == record['median_s'], f'{side} incorrect median')
        values.append(value)
    return values


def rank_samples(test, meta, machine):
    n = test['ranks']
    require(meta['ranks'] == n and meta['launcher'] == test['launcher'] and len(meta['runs']) == 1,
            'invalid distributed timing launch')
    run = meta['runs'][0]
    records = run['rank_timing']
    require(run['status'] == 'ok' and run['exit_code'] == 0 and run['rank_status'] == ['ok'] * n
            and isinstance(records, list) and len(records) == n, 'missing rank timing')
    for rank, record in enumerate(records):
        require(type(record['rank']) is int and record['rank'] == rank and record['ranks'] == n
                and record['device_model'] == machine['gpus'][rank]['name']
                and record['launch'] == test['launch'] and record['order'] == list(SIDES)
                and record['active'] is None and set(record['timing']) == set(SIDES),
                'invalid timing rank, model, launch or order')
        for field, key in [('warmup', 'warmup_wall_times_s'), ('repeats', 'wall_times_s')]:
            count = test['rank_timing'][field]
            require(record[field] == count, 'wrong timing count')
            for side in SIDES:
                samples = record['timing'][side][key]
                require(isinstance(samples, list) and len(samples) == count and all(
                    type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples),
                    f'{side} invalid rank {key}')
    return records


def rank_summary(records):
    """Take the slowest rank per side and iteration before computing quantiles."""
    summaries = []
    for side in SIDES:
        samples = sorted(map(max, zip(*(r['timing'][side]['wall_times_s'] for r in records))))
        summaries.append((samples[25], samples[12], samples[38]))
    return summaries


def build(paths, references=None, request_commit=None, request_commits=None):
    plan = json.loads(batches.MANIFEST.read_text())
    cases = {c['id']: c for p in plan['pairs'] for c in p['cases']}
    commits = request_commits or {}
    results, environments, notes = {}, {}, []
    times = None
    passed = True
    for request in batches.requests(plan):
        mode, batch = request['mode'], request['batch_id']
        batches.check(batches.HERE / batch, request)
        if not (path := paths.get(mode)):
            notes.append(f'- `{batch}` — not run')
            continue
        expected = commits.get(mode) or request_commit
        manifest, machine = load_bundle(path, request, expected)
        commit = manifest['request_commit']
        environments[mode] = (commit, machine)
        notes.append(f'- `{batch}` at `{commit}` — ' + json.dumps(
            {k: machine.get(k) for k in ('gpus', 'driver', 'cuda', 'python', 'versions')}, sort_keys=True))
        for test in request['tests']:
            key = test['id']
            meta = test_meta(path, manifest, test)
            if meta['status'] != 'ok':
                passed = False
                results[mode, key] = 'not run (' + meta['status'] + ')'
            elif mode == 'timing':
                times = medians(test, meta)
            else:
                verdict = judge(path, test, meta, cases[key], references, request=request)
                results[mode, key] = verdict
                passed &= verdict in ('agree', 'pair match only')
    ranked = {}
    for option, request in batches.rank_requests(plan):
        if not (path := paths.get(option)):
            continue
        test, = request['tests']
        key, batch = test['id'], request['batch_id']
        batches.check(batches.HERE / batch, request)
        expected = commits.get(option) or request_commit
        manifest, machine = load_bundle(path, request, expected)
        commit = manifest['request_commit']
        meta = test_meta(path, manifest, test)
        notes.append(f'- `{batch}` at `{commit}`, {test["ranks"]} ranks — ' +
                     json.dumps({k: machine.get(k) for k in ('gpus', 'driver', 'cuda', 'python', 'versions', 'os')},
                                sort_keys=True))
        if meta['status'] != 'ok':
            passed = False
            notes.append(f'- {key} timing: {meta["status"]}')
            continue
        records = rank_samples(test, meta, machine)
        if 'dist' in environments:
            # V3.7 uses only the first two devices of the four-rank agreement batch.
            _, previous = environments['dist']
            require(dict(previous, gpus=previous['gpus'][:test['ranks']])
                    == dict(machine, gpus=machine['gpus'][:test['ranks']]),
                    'distributed agreement and timing environments differ')
        ranked[key] = (batch, records)
    table = ['| Case | Request ID | Lean theorem | GPU agreement | Original / candidate median (s) | Ratio |',
             '| --- | --- | --- | --- | --- | --- |']
    for pair in plan['pairs']:
        mode = 'dist' if pair['ranks'] > 1 else 'agree'
        empty = 'waiting for hardware' if pair['ranks'] == 4 else 'not run'
        complete = all(results.get((mode, c['id'])) == 'agree' for c in pair['cases'])
        for case in pair['cases']:
            key = case['id']
            state = results.get((mode, key), empty)
            ids = [batches.IDS[mode]]
            if mode == 'dist':
                measured = ratio = 'not timed (protocol v1, #1640)'
                if key in ranked:
                    batch, records = ranked[key]
                    ids.append(batch)
                    measured = ratio = 'withheld'
                    if all(results.get((mode, c['id'])) in ('agree', 'pair match only') for c in pair['cases']):
                        summaries = rank_summary(records)
                        measured = ' / '.join(f'{x:.9g}' for x, _, _ in summaries)
                        quartiles = ' / '.join(f'[{lo:.9g}, {hi:.9g}]' for _, lo, hi in summaries)
                        notes.append(f'- {key} original / candidate p25–p75 (s): {quartiles}')
                        if complete:
                            ratio = f'{summaries[0][0] / summaries[1][0]:.5g}×'
                            notes.append(f'- {key} measured ratio only, pending #258 owner sign-off.')
            elif case['timed']:
                ids.append(batches.IDS['timing'])
                measured = results.get(('timing', key), 'not run')
                ratio = 'not run'
            else:
                measured = ratio = '—'
            request_ids = ', '.join(f'`{name}`' for name in ids)
            if mode == 'agree' and case['timed'] and times:
                measured = ' / '.join(f'{x:.9g}' for x in times)
                ratio = 'withheld'
                if complete:
                    require(environments['agree'][1] == environments['timing'][1],
                            'agreement and timing environments differ')
                    ratio = f'{times[0] / times[1]:.5g}×'
            table.append(f"| {key} | {request_ids} | `{pair['theorem']}` | {state} | {measured} | {ratio} |")
    scope = 'GPU pairs and supplied references' if references else 'GPU pairs only. No interpreter comparison.'
    return '\n'.join([scope, '', *table, '', *notes]), passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_options = (*batches.IDS, *batches.RANK_REQUESTS)
    for option in (*bundle_options, 'references'):
        parser.add_argument('--' + option, type=Path)
    parser.add_argument('--request-commit', help='40-digit merged request commit from the coordinator (default for all bundles)')
    for option in bundle_options:
        parser.add_argument(
            f'--{option}-request-commit',
            help=f'40-digit merged request commit override for the --{option} bundle',
        )
    options = vars(parser.parse_args(argv))
    request_commits = {opt: options[f'{opt}_request_commit'] for opt in bundle_options}
    try:
        table, passed = build(options, options['references'], options['request_commit'], request_commits)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        parser.error(str(error))
    print(table)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
