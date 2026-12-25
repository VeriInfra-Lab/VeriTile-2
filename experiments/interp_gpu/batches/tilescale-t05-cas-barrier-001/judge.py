"""Offline dev-side judge for `tilescale-t05-cas-barrier-001` (Refs #2587, K11).

Judges `tilescale-t05-cas-barrier-001` against a pure-Python reference tied by
unit tests to `bench/tilelang/tutorials/T05/k11_atomic_cas_barrier.py::reference_barrier_all_intra_node`
and the proved postcondition in `bench/tilelang/tutorials/T05/K11Correct.lean`.
Enforces Protocol-1 bundle integrity (`DONE`, `manifest.json`, `env.json`, DL-03
`platform`, A8 `p2p_native_atomic_supported`, fill sentinels, `distinct`,
non-flakiness), exact `int32` post-barrier flag checks (`[0, 0]` for positive
single-round and 4-round reuse tests), and deterministic `expected_mismatch`
(`[2, 2]` vs `[0, 0]`) for `k11_barrier/negative_nonzero_reset`.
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
from gpurun import env, platform_facts, run
from interp import compare as interp_compare, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)


class BundleError(ValueError):
    """Protocol-1 bundle integrity or envelope error (CLI exit code 2)."""


def require(ok, message):
    if not ok:
        raise BundleError(message)


def _read_json(path, label=None):
    target = Path(path)
    name = label or target.name
    try:
        return json.loads(target.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as err:
        raise BundleError(f'corrupt or missing {name}: {err}') from err


def _pack_int32_tensor(shape, vals):
    return tensorfile.Tensor('int32', tuple(shape), struct.pack(f'<{len(vals)}i', *vals))


def reference_outputs(test, *, use_mutated=False):
    """Return `{rank: {'flags': Tensor}}` pure-Python reference for K11 barrier."""
    launch = test['launch']
    ranks = int(test['ranks'])
    reset_val = int(launch['reset_value']) if use_mutated else 0
    return {r: {'flags': _pack_int32_tensor((ranks,), [reset_val] * ranks)} for r in range(ranks)}


def _load_tensor(test_dir, key, digest, expected_dtype, expected_shape):
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest for {key}')
    tensor_path = test_dir / 'out' / key / (digest + '.tensor')
    try:
        tensor = tensorfile.read(tensor_path, digest)
    except (OSError, ValueError) as err:
        raise BundleError(f'corrupt or missing tensor for {key}: {err}') from err
    require(
        tensor.dtype == expected_dtype and list(tensor.shape) == expected_shape,
        f'{key} dtype/shape mismatch: got {tensor.dtype}{list(tensor.shape)}',
    )
    return tensor


def check_bundle_envelope(batch, folder, commit):
    folder = Path(folder)
    manifest = _read_json(folder / 'manifest.json', 'manifest.json')
    require(isinstance(manifest, dict), 'manifest.json must be a JSON object')
    require((folder / 'DONE').is_file(), 'missing DONE marker in bundle')
    require(not (folder / 'TIMEOUT').exists(), 'TIMEOUT marker present in bundle')
    require(
        not manifest.get('limits_exceeded') and manifest.get('env_mismatch') == [],
        'incomplete or unavailable bundle',
    )
    require(
        isinstance(commit, str)
        and re.fullmatch('[0-9a-f]{40}', commit)
        and manifest.get('request_commit') == commit,
        'bundle request_commit disagrees with expected commit',
    )
    require(
        all(batch[k] == manifest.get(k) for k in ('protocol', 'mode', 'batch_id'))
        and isinstance(manifest.get('tests'), dict)
        and set(manifest['tests']) == {t['id'] for t in batch['tests']},
        'bundle manifest disagrees with request',
    )
    machine = _read_json(folder / 'env.json', 'env.json')
    require(isinstance(machine, dict), 'env.json must be a JSON object')
    require(
        not env.mismatches(batch['requires'], machine)
        and len(machine.get('gpus', [])) >= batch['requires']['gpus']
        and all(machine.get(k) for k in ('driver', 'cuda', 'python', 'os', 'kernel'))
        and machine.get('versions', {}).get('torch'),
        'invalid environment record',
    )
    try:
        platform_facts.require_platform(batch, folder)
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise BundleError(f'invalid DL-03 platform metadata: {err}') from err
    return manifest


def evaluate_tensor_pair(actual, expected, sentinel):
    unwritten_actual = 0
    unwritten_expected = 0
    if sentinel is not None and actual.dtype != 'bool':
        unwritten_actual = tensorfile.written_mask(actual, sentinel).count(False)
        unwritten_expected = tensorfile.written_mask(expected, sentinel).count(False)
    unwritten = unwritten_actual + unwritten_expected
    res = interp_compare.compare(actual, expected, sentinel)
    if unwritten > 0:
        ok = False
        reason = 'sentinel_untouched'
    else:
        ok = bool(res['bit_identical'])
        reason = 'pass' if ok else 'semantics'
    return {
        **res,
        'mode': 'exact',
        'unwritten': unwritten,
        'ok': ok,
        'classification': reason,
    }


def classify_test(batch, test, test_dir, status):
    meta = _read_json(test_dir / 'meta.json', f"{test['id']}/meta.json")
    require(isinstance(meta, dict), f"{test['id']}: meta.json must be a JSON object")
    require(meta.get('status') == status, f"{test['id']}: manifest and meta disagree")
    if status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        return {'status': status, 'classification': status, 'passed': False, 'repeats_ok': 0}
    require(status == 'ok', f"{test['id']}: unexpected status {status!r}")

    a8_failures = platform_facts.a8_link_failures(batch, test, meta)
    if a8_failures:
        return {
            'status': 'a8_violation',
            'classification': 'a8_violation',
            'passed': False,
            'a8_failures': a8_failures,
            'repeats_ok': 0,
        }

    require(
        all(meta.get(k) == test[k] for k in ('launcher', 'ranks', 'repeats')),
        f"{test['id']}: wrong execution geometry",
    )
    expected_inputs = {
        s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
        for s in test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta.get('runs')
    require(isinstance(runs, list) and len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")

    variant = test['launch'].get('variant', 'control')
    is_det_negative = variant == 'nonzero_reset'

    pos_refs = reference_outputs(test, use_mutated=False)
    mut_refs = reference_outputs(test, use_mutated=True) if is_det_negative else None
    out_specs = {s['name']: s for s in test['outputs']}
    data_names = [name for name in out_specs if name != 'topology']
    all_keys = [f'rank{r}/{name}' for r in range(test['ranks']) for name in out_specs]
    counts = {k: Counter() for k in all_keys}

    pos_mismatches = 0
    mut_mismatches = 0
    sentinel_failures = 0
    max_abs = 0.0
    bit_identical_all = True
    eval_cache = {}

    for i, record in enumerate(runs):
        require(
            isinstance(record, dict)
            and record.get('status') == 'ok'
            and record.get('exit_code') == 0
            and record.get('rank_status') == ['ok'] * test['ranks']
            and isinstance(record.get('outputs'), dict)
            and set(record['outputs']) == set(all_keys),
            f"{test['id']}: incomplete repeat {i}",
        )
        for r in range(test['ranks']):
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            if (topo_key, topo_digest) not in eval_cache:
                topo_t = _load_tensor(test_dir, topo_key, topo_digest, 'int32', [4])
                topo_sentinel = out_specs['topology'].get('sentinel')
                if topo_sentinel is not None:
                    require(
                        all(tensorfile.written_mask(topo_t, topo_sentinel)),
                        f"{test['id']}: sentinel untouched in {topo_key}",
                    )
                topo_vals = struct.unpack('<4i', topo_t.data)
                require(
                    topo_vals[0] == r and topo_vals[1] == test['ranks'],
                    f"{test['id']}: unexpected topology on rank {r}: {topo_vals}",
                )
                eval_cache[(topo_key, topo_digest)] = True
            for name in data_names:
                spec = out_specs[name]
                key = f'rank{r}/{name}'
                digest = record['outputs'][key]
                counts[key][digest] += 1
                cache_key = (key, digest)
                if cache_key not in eval_cache:
                    gpu_t = _load_tensor(test_dir, key, digest, spec['dtype'], spec['shape'])
                    res = evaluate_tensor_pair(gpu_t, pos_refs[r][name], spec.get('sentinel'))
                    mres = (
                        evaluate_tensor_pair(gpu_t, mut_refs[r][name], spec.get('sentinel'))
                        if mut_refs is not None else None
                    )
                    eval_cache[cache_key] = (res, mres)
                res, mres = eval_cache[cache_key]
                max_abs = max(max_abs, float(res['max_abs']))
                bit_identical_all = bit_identical_all and bool(res['bit_identical'])
                if res['unwritten'] > 0:
                    sentinel_failures += 1
                if not res['ok']:
                    pos_mismatches += 1
                if mres is not None and not mres['ok']:
                    mut_mismatches += 1

    require(
        meta.get('distinct') == {k: dict(v) for k, v in counts.items()},
        f"{test['id']}: distinct counts disagree with runs",
    )
    flaky = any(len(v) > 1 for v in counts.values())

    if sentinel_failures > 0:
        return {
            'status': 'sentinel_untouched',
            'classification': 'semantics',
            'passed': False,
            'mode': 'exact',
            'repeats_ok': len(runs),
            'flaky': flaky,
            'sentinel_failures': sentinel_failures,
            'max_abs': max_abs,
        }

    if is_det_negative:
        if flaky:
            return {
                'status': 'flaky_mismatch',
                'classification': 'flaky',
                'passed': False,
                'repeats_ok': len(runs),
                'flaky': flaky,
                'max_abs': max_abs,
                'pos_mismatches': pos_mismatches,
                'mut_mismatches': mut_mismatches,
            }
        if pos_mismatches == 0:
            return {
                'status': 'unexpected_match',
                'classification': 'invalid_negative_control',
                'passed': False,
                'repeats_ok': len(runs),
                'flaky': flaky,
                'max_abs': max_abs,
                'pos_mismatches': pos_mismatches,
                'mut_mismatches': mut_mismatches,
            }
        if mut_mismatches == 0:
            return {
                'status': 'expected_mismatch',
                'classification': 'expected_negative_mismatch',
                'passed': True,
                'repeats_ok': len(runs),
                'flaky': flaky,
                'max_abs': max_abs,
                'pos_mismatches': pos_mismatches,
                'mut_mismatches': mut_mismatches,
            }
        return {
            'status': 'mismatch',
            'classification': 'semantics',
            'passed': False,
            'repeats_ok': len(runs),
            'flaky': flaky,
            'max_abs': max_abs,
            'pos_mismatches': pos_mismatches,
            'mut_mismatches': mut_mismatches,
        }

    if pos_mismatches and flaky:
        verdict, classification, passed = 'flaky_mismatch', 'flaky', False
    elif pos_mismatches:
        verdict, classification, passed = 'mismatch', 'semantics', False
    elif flaky:
        verdict, classification, passed = 'flaky', 'flaky', False
    else:
        verdict, classification, passed = 'pass', 'pass', True

    return {
        'status': verdict,
        'classification': classification,
        'passed': passed,
        'mode': 'exact',
        'repeats_ok': len(runs),
        'bit_identical': bit_identical_all,
        'flaky': flaky,
        'max_abs': max_abs,
        'mismatches': pos_mismatches,
    }


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), f'{HERE.name} batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = check_bundle_envelope(batch, folder, commit)
    rows = {}
    for test in batch['tests']:
        rows[test['id']] = classify_test(batch, test, folder / test['id'], manifest['tests'][test['id']])
    return {
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'passed': all(row['passed'] for row in rows.values()),
        'tests': rows,
    }


def format_markdown(report):
    lines = [
        f"# TileScale T05 K11 Atomic Barrier GPU Verdict: `{report['batch_id']}`",
        '',
        f"- **Overall verdict:** `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- **TileScale request commit:** `{report['request_commit']}`",
        '',
        '| Test ID | Mode | Status | Classification | Max Abs | Verdict |',
        '| --- | --- | --- | --- | ---: | --- |',
    ]
    for tid, row in report['tests'].items():
        lines.append(
            f"| `{tid}` | `{row.get('mode', 'exact')}` | `{row['status']}` | `{row['classification']}` | "
            f"{row.get('max_abs', 0.0):.6g} | `{'PASS' if row['passed'] else 'FAIL'}` |"
        )
    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='Path to results/tilescale-t05-cas-barrier-001')
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--format', choices=('json', 'markdown'), default='json')
    parser.add_argument('--markdown-out', type=Path)
    args = parser.parse_args()

    try:
        report = judge(args.bundle, args.request_commit)
    except BundleError as err:
        print(f'BundleError: {err}', file=sys.stderr)
        raise SystemExit(2)

    if args.markdown_out is not None:
        args.markdown_out.write_text(format_markdown(report), encoding='utf-8')
    if args.format == 'markdown':
        print(format_markdown(report))
    else:
        print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
