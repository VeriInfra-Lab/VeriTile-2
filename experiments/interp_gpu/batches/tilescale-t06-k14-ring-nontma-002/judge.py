"""Offline dev-side judge for `tilescale-t06-k14-ring-nontma-002` (Refs #2587, K14).

The reference expands each rank's `int8` band with the `t06-ring-nontma-002` rule,
scatters it as the T06 intra-node scatter does and applies `reference_reduce_scatter` of
the project-written source `bench/tilelang/tutorials/T06/k14_ring_reduce_non_tma.py`
with `NUM_SPLITS = ranks` (the prediction). The guard must keep its 992.0 canary.
Positive tests must match bit for bit on every rank and repeat. The control must disagree
with the prediction on every repeat and match the reference for the `num_splits` it ran
(`expected_mismatch`); a control that matches the prediction is `unexpected_match` and
fails. The judge also enforces the protocol-1 envelope (`DONE`, `manifest.json`,
`env.json`, DL-03 platform record, A8 `p2p_native_atomic_supported`, fill sentinels,
`distinct`, non-flakiness).

With `--triton-bundle`, it validates the `t06-ring-nontma-002` bundle with that batch's
own judge and compares `output` of `normal` and `boundary` bit for bit on each rank (rule 10.6).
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
SOURCE_PATH = ROOT / 'bench/tilelang/tutorials/T06/k14_ring_reduce_non_tma.py'
TRITON_DIR = HERE.parent / 't06-ring-nontma-002'
# (TileScale test, TileScale output, Triton-distributed test, Triton-distributed output)
CROSS_FRONTEND_PAIRS = [
    ('k14_ring_nontma/normal', 'output', 't06_ring_nontma/normal', 'output'),
    ('k14_ring_nontma/boundary', 'output', 't06_ring_nontma/boundary', 'output'),
]
GUARD_CANARY_BF16 = 992.0
NEGATIVE_VARIANTS = {'single_split'}


class BundleError(ValueError):
    """Protocol-1 bundle integrity or envelope error (CLI exit code 2)."""


def require(ok, message):
    if not ok:
        raise BundleError(message)


def _source():
    spec = importlib.util.spec_from_file_location('k14_source_reference', SOURCE_PATH)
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


def rank_inputs(launch, x_band, ranks):
    """Per-rank flat `[M * N]` integer inputs: band row `row % band_rows` plus the per-band shift."""
    m, n, band_rows = launch['M'], launch['N'], launch['band_rows']
    band = struct.unpack(f'<{len(x_band.data)}b', x_band.data)
    inputs = []
    for rank in range(ranks):
        flat = []
        for row in range(m):
            base = (rank * band_rows + row % band_rows) * n
            shift = ((row // band_rows) * 3 + rank * 5) % 15 - 7
            flat.extend(v + shift for v in band[base:base + n])
        inputs.append(flat)
    return inputs


@lru_cache(maxsize=8)
def _references(test_json, use_mutated):
    test = json.loads(test_json)
    launch, ranks = test['launch'], test['ranks']
    spec = test['inputs'][0]
    inputs = rank_inputs(launch, gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen']), ranks)
    source = _source()
    if use_mutated and launch['num_splits'] == 1:
        elems = len(inputs[0]) // ranks
        outs = [source.reference_ring_reduce_non_tma(inputs[0][dst * elems:(dst + 1) * elems], 1, 0) for dst in range(ranks)]
    else:
        outs = source.reference_reduce_scatter(inputs, begin_offset=launch['begin_offset'])
    shape = next(s['shape'] for s in test['outputs'] if s['name'] == 'output')
    guard = bf16_exact([GUARD_CANARY_BF16] * launch['guard_elems'], (launch['guard_elems'],))
    return {r: {'output': bf16_exact(outs[r], shape), 'guard': guard} for r in range(ranks)}


def reference_outputs(test, *, use_mutated=False):
    """Return `{rank: {'output': Tensor, 'guard': Tensor}}`: prediction or the control's actual launch."""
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


def _triton_first_tensor(td_batch, td_folder, td_id, key):
    td_test = next(t for t in td_batch['tests'] if t['id'] == td_id)
    spec = next(s for s in td_test['outputs'] if s['name'] == key.split('/', 1)[1])
    meta = _read_json(td_folder / td_id / 'meta.json', f'{td_id}/meta.json')
    runs = meta.get('runs')
    require(isinstance(runs, list) and runs and isinstance(runs[0].get('outputs'), dict), f'{td_id}: no runs')
    return _load_tensor(td_folder / td_id, key, runs[0]['outputs'].get(key), spec['dtype'], spec['shape'])


def cross_frontend(rows, triton_bundle, triton_commit):
    """Compare each pair bit for bit after the Triton-distributed bundle passes its own judge."""
    td_judge = run.load_entry('judge.py::judge_bundle', TRITON_DIR)
    try:
        td_report = td_judge(TRITON_DIR, triton_bundle, triton_commit)
    except Exception as err:  # the Triton-distributed judge raises its own error types
        raise BundleError(f'{TRITON_DIR.name} bundle rejected by its judge: {err}') from err
    td_batch = run.load_batch(TRITON_DIR)
    pairs = {}
    for ts_id, ts_name, td_id, td_name in CROSS_FRONTEND_PAIRS:
        td_entry = next((t for t in td_report['tests'] if t['id'] == td_id), None)
        td_ok = bool(td_entry) and td_entry.get('ok', td_entry.get('verdict') == 'pass') is True
        agree = td_ok and rows[ts_id]['passed']
        for r in range(2):
            if not agree:
                break
            ts_t = rows[ts_id]['_first'][f'rank{r}/{ts_name}']
            td_t = _triton_first_tensor(td_batch, Path(triton_bundle), td_id, f'rank{r}/{td_name}')
            agree = (ts_t.dtype, ts_t.shape, ts_t.data) == (td_t.dtype, td_t.shape, td_t.data)
        pairs[f'{td_id}__vs__{ts_id}'] = {'triton_dist_ok': td_ok, 'status': 'agree' if agree else 'disagree', 'passed': agree}
    return pairs


def judge(folder, commit, triton_bundle=None, triton_commit=None):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), f'{HERE.name} batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = check_bundle_envelope(batch, folder, commit)
    rows = {t['id']: classify_test(batch, t, folder / t['id'], manifest['tests'][t['id']]) for t in batch['tests']}
    report = {'batch_id': batch['batch_id'], 'request_commit': commit}
    if triton_bundle is not None:
        require(triton_commit is not None, '--triton-request-commit is required with --triton-bundle')
        report['cross_frontend_pairs'] = cross_frontend(rows, triton_bundle, triton_commit)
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
    lines += [f"| `{tid}` | `{row['status']}` | `{'PASS' if row['passed'] else 'FAIL'}` |" for tid, row in report['tests'].items()]
    lines += [f"| `{pid}` | `{p['status']}` | `{'PASS' if p['passed'] else 'FAIL'}` |"
              for pid, p in report.get('cross_frontend_pairs', {}).items()]
    return '\n'.join(lines + [''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help=f'Path to results/{HERE.name}')
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--triton-bundle', type=Path, help=f'Path to results/{TRITON_DIR.name}')
    parser.add_argument('--triton-request-commit')
    parser.add_argument('--format', choices=('json', 'markdown'), default='json')
    args = parser.parse_args()
    try:
        report = judge(args.bundle, args.request_commit, args.triton_bundle, args.triton_request_commit)
    except BundleError as err:
        print(f'BundleError: {err}', file=sys.stderr)
        raise SystemExit(2)
    print(format_markdown(report) if args.format == 'markdown' else json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
