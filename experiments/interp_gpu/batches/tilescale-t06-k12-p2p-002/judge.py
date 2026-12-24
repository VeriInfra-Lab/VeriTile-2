"""Offline dev-side judge for `tilescale-t06-k12-p2p-002` (Refs #2587, K12).

The reference is `reference_inter_node_p2p` of the project-written source
`bench/tilelang/tutorials/T06/k12_inter_node_p2p.py` on the generated `int8` inputs, an
output initialized to 992.0 and the predicted offset `spec_offset`. Positive tests must
match bit for bit on every rank and repeat. The control must disagree with the prediction
on every repeat and match the reference for the offset it ran (`expected_mismatch`); a
control that matches the prediction is `unexpected_match` and fails. The judge also
enforces the protocol-1 envelope (`DONE`, `manifest.json`, `env.json`, DL-03 platform
record, A8 `p2p_native_atomic_supported`, fill sentinels, `distinct`, non-flakiness).

Triton-distributed K12 has no standalone output (it is a stage of the T06 pipeline), so
there is no `--triton-bundle` comparison for this batch.

A test with `expected_refusal` (the wide case, superseding `-001`) passes only as
`expected_refusal`: status `compile_error` on its single attempt, every rank `compile_error`,
no outputs, and the exact message as a line of `stderr.log` at least once per rank. A refusal
with fewer such lines is `other_compile_error`; a wide case that compiles is `unexpected_compile`.
A compile-only sweep case (`prediction: record`) is recorded as `compiled` (every rank wrote its
topology with code 3) or `expected_refusal`; both keep the batch passing and neither is a verdict.
Any other outcome of a sweep case fails the batch, because the record would be unusable.
"""
import argparse
from array import array
from collections import Counter
from functools import lru_cache
import importlib.util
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
SOURCE_PATH = ROOT / 'bench/tilelang/tutorials/T06/k12_inter_node_p2p.py'
NEGATIVE_VARIANTS = {'offset_self'}


class BundleError(ValueError):
    """Protocol-1 bundle integrity or envelope error (CLI exit code 2)."""


def require(ok, message):
    if not ok:
        raise BundleError(message)


def _source():
    spec = importlib.util.spec_from_file_location('k12_source_reference', SOURCE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bf16_exact(values, shape):
    """Pack exactly representable values as BF16 (refuses any value that would round)."""
    f32 = struct.pack(f'<{len(values)}f', *values)
    require(f32[0::4].count(0) == len(values) and f32[1::4].count(0) == len(values), 'reference value not exact in BF16')
    out = bytearray(2 * len(values))
    out[0::2], out[1::2] = f32[2::4], f32[3::4]
    return tensorfile.Tensor('bf16', tuple(shape), bytes(out))


@lru_cache(maxsize=8)
def _references(test_json, use_mutated):
    test = json.loads(test_json)
    launch, ranks = test['launch'], test['ranks']
    spec = test['inputs'][0]
    x = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
    flat = struct.unpack(f'<{len(x.data)}b', x.data)
    rows, n = spec['shape'][1], spec['shape'][2]
    inputs = [[list(flat[(r * rows + i) * n:(r * rows + i + 1) * n]) for i in range(rows)] for r in range(ranks)]
    init = [[[launch['output_init']] * n for _ in range(rows)] for _ in range(ranks)]
    offset = launch['offset'] if use_mutated else launch['spec_offset']
    outs = _source().reference_inter_node_p2p(inputs, init, launch['local_world_size'], offset)
    return {r: {'output': bf16_exact([v for row in outs[r] for v in row], (rows, n))} for r in range(ranks)}


def reference_outputs(test, *, use_mutated=False):
    """Return `{rank: {'output': Tensor}}`: prediction or the control's actual launch."""
    return _references(json.dumps(test, sort_keys=True), use_mutated)


def _read_json(path, label=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as err:
        raise BundleError(f'corrupt or missing {label or Path(path).name}: {err}') from err


def _load_tensor(test_dir, key, digest, expected_dtype, expected_shape):
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest for {key}')
    try:
        tensor = tensorfile.read(test_dir / 'out' / key / (digest + '.tensor'), digest)
    except (OSError, ValueError) as err:
        raise BundleError(f'corrupt or missing tensor for {key}: {err}') from err
    require(tensor.dtype == expected_dtype and list(tensor.shape) == expected_shape,
            f'{key} dtype/shape mismatch: got {tensor.dtype}{list(tensor.shape)}')
    return tensor


def check_bundle_envelope(batch, folder, commit):
    folder = Path(folder)
    manifest = _read_json(folder / 'manifest.json')
    require(isinstance(manifest, dict), 'manifest.json must be a JSON object')
    require((folder / 'DONE').is_file(), 'missing DONE marker in bundle')
    require(not (folder / 'TIMEOUT').exists(), 'TIMEOUT marker present in bundle')
    require(not manifest.get('limits_exceeded') and manifest.get('env_mismatch') == [], 'incomplete or unavailable bundle')
    require(isinstance(commit, str) and re.fullmatch('[0-9a-f]{40}', commit) and manifest.get('request_commit') == commit,
            'bundle request_commit disagrees with expected commit')
    require(all(batch[k] == manifest.get(k) for k in ('protocol', 'mode', 'batch_id'))
            and isinstance(manifest.get('tests'), dict)
            and set(manifest['tests']) == {t['id'] for t in batch['tests']},
            'bundle manifest disagrees with request')
    machine = _read_json(folder / 'env.json')
    require(isinstance(machine, dict)
            and not env.mismatches(batch['requires'], machine)
            and len(machine.get('gpus', [])) >= batch['requires']['gpus']
            and all(machine.get(k) for k in ('driver', 'cuda', 'python', 'os', 'kernel'))
            and machine.get('versions', {}).get('torch'),
            'invalid environment record')
    try:
        platform_facts.require_platform(batch, folder)
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise BundleError(f'invalid DL-03 platform metadata: {err}') from err
    return manifest


def _unwritten(tensor, sentinel):
    """Count elements still holding the fill sentinel (C-level scan; tensors here reach 600k elements)."""
    require(sys.byteorder == 'little', 'array scan assumes a little-endian host')
    codes = {1: 'B', 2: 'H', 4: 'I', 8: 'Q'}
    width = tensorfile.width(tensor.dtype)
    return array(codes[width], tensor.data).count(int.from_bytes(tensorfile.sentinel_bytes(tensor.dtype, sentinel), 'little'))


def evaluate_tensor_pair(actual, expected, sentinel):
    """Exact comparison; references never hold the sentinel (bf16_exact values are finite)."""
    unwritten = _unwritten(actual, sentinel) + _unwritten(expected, sentinel)
    return {'unwritten': unwritten, 'ok': unwritten == 0 and actual.data == expected.data}


def classify_test(batch, test, test_dir, status):
    """Classify one test; also returns the first repeat's data tensors under `_first`."""
    meta = _read_json(test_dir / 'meta.json', f"{test['id']}/meta.json")
    require(isinstance(meta, dict) and meta.get('status') == status, f"{test['id']}: manifest and meta disagree")
    if test.get('expected_refusal'):
        return classify_refusal(test, test_dir, meta, status)
    if status != 'ok':
        return {'status': status, 'passed': False}
    a8_failures = platform_facts.a8_link_failures(batch, test, meta)
    if a8_failures:
        return {'status': 'a8_violation', 'passed': False, 'a8_failures': a8_failures}
    require(all(meta.get(k) == test[k] for k in ('launcher', 'ranks', 'repeats')), f"{test['id']}: wrong execution geometry")
    require(meta.get('inputs') == {s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
                                   for s in test['inputs']}, f"{test['id']}: input digest mismatch")
    runs = meta.get('runs')
    require(isinstance(runs, list) and len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")

    negative = test['launch']['variant'] in NEGATIVE_VARIANTS
    pos_refs = reference_outputs(test)
    mut_refs = reference_outputs(test, use_mutated=True) if negative else None
    specs = {s['name']: s for s in test['outputs']}
    keys = [f'rank{r}/{name}' for r in range(test['ranks']) for name in specs]
    counts = {k: Counter() for k in keys}
    pos_mismatches = mut_mismatches = unwritten = 0
    cache, first = {}, {}
    for i, record in enumerate(runs):
        require(isinstance(record, dict) and record.get('status') == 'ok' and record.get('exit_code') == 0
                and record.get('rank_status') == ['ok'] * test['ranks']
                and isinstance(record.get('outputs'), dict) and set(record['outputs']) == set(keys),
                f"{test['id']}: incomplete repeat {i}")
        for r in range(test['ranks']):
            for name, spec in specs.items():
                key = f'rank{r}/{name}'
                digest = record['outputs'][key]
                counts[key][digest] += 1
                if (key, digest) not in cache:
                    tensor = _load_tensor(test_dir, key, digest, spec['dtype'], spec['shape'])
                    if name == 'topology':
                        require(all(tensorfile.written_mask(tensor, spec['sentinel'])), f"{test['id']}: sentinel untouched in {key}")
                        topo = struct.unpack('<4i', tensor.data)
                        require(topo[0] == r and topo[1] == test['ranks'], f"{test['id']}: unexpected topology on rank {r}: {topo}")
                        cache[(key, digest)] = None
                    else:
                        cache[(key, digest)] = (
                            evaluate_tensor_pair(tensor, pos_refs[r][name], spec['sentinel']),
                            evaluate_tensor_pair(tensor, mut_refs[r][name], spec['sentinel']) if negative else None,
                        )
                    if name != 'topology' and i == 0:
                        first[key] = tensor
                if name == 'topology':
                    continue
                res, mres = cache[(key, digest)]
                unwritten += res['unwritten'] > 0
                pos_mismatches += not res['ok']
                mut_mismatches += mres is not None and not mres['ok']
    require(meta.get('distinct') == {k: dict(v) for k, v in counts.items()}, f"{test['id']}: distinct counts disagree with runs")
    flaky = any(len(v) > 1 for v in counts.values())
    row = {'repeats_ok': len(runs), 'flaky': flaky, 'pos_mismatches': pos_mismatches, '_first': first}
    if unwritten:
        return {**row, 'status': 'sentinel_untouched', 'passed': False}
    if flaky:
        return {**row, 'status': 'flaky_mismatch' if pos_mismatches else 'flaky', 'passed': False}
    if negative:
        if pos_mismatches == 0:
            return {**row, 'status': 'unexpected_match', 'passed': False}
        if mut_mismatches == 0:
            return {**row, 'status': 'expected_mismatch', 'passed': True}
        return {**row, 'status': 'mismatch', 'passed': False}
    if pos_mismatches:
        return {**row, 'status': 'mismatch', 'passed': False}
    return {**row, 'status': 'pass', 'passed': True}


def classify_compiled(test, test_dir, meta):
    """A compile-only sweep case that compiled: every attempt ok, each rank wrote only its topology."""
    runs = meta.get('runs')
    spec = test['outputs'][0]
    keys = {f'rank{r}/topology' for r in range(test['ranks'])}
    require(isinstance(runs, list) and len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")
    counts = {k: Counter() for k in keys}
    for i, record in enumerate(runs):
        require(isinstance(record, dict) and record.get('status') == 'ok' and record.get('exit_code') == 0
                and record.get('rank_status') == ['ok'] * test['ranks']
                and isinstance(record.get('outputs'), dict) and set(record['outputs']) == keys,
                f"{test['id']}: incomplete repeat {i}")
        for r in range(test['ranks']):
            key = f'rank{r}/topology'
            digest = record['outputs'][key]
            counts[key][digest] += 1
            topo = struct.unpack('<4i', _load_tensor(test_dir, key, digest, spec['dtype'], spec['shape']).data)
            require(topo[0] == r and topo[1] == test['ranks'] and topo[3] == harness_request.__globals__['COMPILE_ONLY_CODE'],
                    f"{test['id']}: unexpected topology on rank {r}: {topo}")
    require(meta.get('distinct') == {k: dict(v) for k, v in counts.items()}, f"{test['id']}: distinct counts disagree with runs")
    return {'status': 'compiled', 'passed': True, 'record': True}


def classify_refusal(test, test_dir, meta, status):
    """The wide case and the sweep: refused by the pinned compiler with `expected_refusal`, or recorded."""
    record = test.get('prediction') == 'record'
    if status == 'ok':
        return classify_compiled(test, test_dir, meta) if record else {'status': 'unexpected_compile', 'passed': False}
    if status != 'compile_error':
        return {'status': status, 'passed': False, 'record': record}
    runs = meta.get('runs')
    require(isinstance(runs, list) and len(runs) == 1 and runs[0].get('status') == 'compile_error'
            and runs[0].get('exit_code') not in (None, 0) and not runs[0].get('outputs')
            and not meta.get('distinct'), f"{test['id']}: compile_error record is not a single refused attempt")
    ranks = runs[0].get('rank_status')
    try:
        stderr = (test_dir / 'stderr.log').read_text(encoding='utf-8', errors='replace')
    except OSError as err:
        raise BundleError(f"{test['id']}: missing stderr.log: {err}") from err
    # stderr.log interleaves the ranks, so the message must appear at least once per rank.
    found = stderr.splitlines().count(test['expected_refusal'])
    row = {'rank_status': ranks, 'message_lines': found, 'record': record}
    if ranks == ['compile_error'] * test['ranks'] and found >= test['ranks']:
        return {**row, 'status': 'expected_refusal', 'passed': True}
    return {**row, 'status': 'other_compile_error', 'passed': False}


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), f'{HERE.name} batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = check_bundle_envelope(batch, folder, commit)
    rows = {t['id']: classify_test(batch, t, folder / t['id'], manifest['tests'][t['id']]) for t in batch['tests']}
    report = {'batch_id': batch['batch_id'], 'request_commit': commit}
    for row in rows.values():
        row.pop('_first', None)
    report['tests'] = rows
    report['passed'] = (all(r['passed'] for r in rows.values())
                        and all(p['passed'] for p in report.get('cross_frontend_pairs', {}).values()))
    return report


def format_markdown(report):
    lines = [f"# GPU verdict: `{report['batch_id']}`", '',
             f"- **Overall verdict:** `{'PASS' if report['passed'] else 'FAIL'}`",
             f"- **Request commit:** `{report['request_commit']}`", '',
             '| Test ID | Status | Verdict |', '| --- | --- | --- |']
    lines += [f"| `{tid}` | `{row['status']}` | `{('RECORD' if row.get('record') else 'PASS') if row['passed'] else 'FAIL'}` |"
              for tid, row in report['tests'].items()]
    lines += [f"| `{pid}` | `{p['status']}` | `{'PASS' if p['passed'] else 'FAIL'}` |"
              for pid, p in report.get('cross_frontend_pairs', {}).items()]
    return '\n'.join(lines + [''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help=f'Path to results/{HERE.name}')
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--format', choices=('json', 'markdown'), default='json')
    args = parser.parse_args()
    try:
        report = judge(args.bundle, args.request_commit)
    except BundleError as err:
        print(f'BundleError: {err}', file=sys.stderr)
        raise SystemExit(2)
    print(format_markdown(report) if args.format == 'markdown' else json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
