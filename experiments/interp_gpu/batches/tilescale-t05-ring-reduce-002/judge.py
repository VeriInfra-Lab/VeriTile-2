"""Offline dev-side judge and Rule 10.6 cross-front-end comparison for `tilescale-t05-ring-reduce-002` (Refs #2587, K10).

Supports:
- Standalone judgement of `tilescale-t05-ring-reduce-002` against a pure-Python
  reference tied by unit tests to `bench/tilelang/tutorials/T05/k10_ring_reduce.py::reference_reduce_scatter`
  and the proved cyclic-ring semantics in `bench/tilelang/tutorials/T05/K10Correct.lean`.
- Optional Rule 10.6 paired cross-front-end judgement against the Triton-distributed
  `dist-tutorials-002` bundle (`t05/exact_aligned`, #1863) via `--triton-bundle`
  and `--triton-request-commit`, enforcing Protocol-1 bundle integrity (`DONE`,
  `manifest.json`, `env.json`, DL-03 `platform`, A8 `p2p_native_atomic_supported`,
  fill sentinels, `distinct`, non-flakiness), byte-identical inputs, bit-identical
  `0 ULP` agreement on `k10_ring_reduce/exact_aligned`, and deterministic
  `expected_mismatch` on `k10_ring_reduce/negative_single_split`.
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
TRITON_DIR = HERE.parent / 'dist-tutorials-002'
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import env, platform_facts, run
from interp import compare as interp_compare, gen_inputs, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)

DEFAULT_BF16_ULP_BOUND = 2

# (triton_dist_test_id, tilescale_test_id, comparison_mode, expected_relation)
CROSS_FRONTEND_PAIRS = (
    ('t05/exact_aligned', 'k10_ring_reduce/exact_aligned', 'exact', 'agree'),
    ('t05/exact_aligned', 'k10_ring_reduce/negative_single_split', 'exact', 'expected_mismatch'),
)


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


def _bf16_bits_from_float(x):
    return int.from_bytes(gen_inputs.encode_float('bf16', float(x)), 'little')


def _float_from_bf16_bits(bits):
    return struct.unpack('<f', struct.pack('<I', (bits & 0xFFFF) << 16))[0]


def _decode_input_to_bf16_bits(tensor, input_cast, scale=1.0):
    n = tensorfile.count(tensor.shape)
    if tensor.dtype == 'int8':
        vals = struct.unpack(f'<{n}b', tensor.data)
        if input_cast == 'bf16':
            return [_bf16_bits_from_float(float(v)) for v in vals]
        return [_bf16_bits_from_float(float(v) * scale) for v in vals]
    if tensor.dtype == 'bf16':
        bits = struct.unpack(f'<{n}H', tensor.data)
        if scale == 1.0:
            return list(bits)
        return [_bf16_bits_from_float(_float_from_bf16_bits(b) * scale) for b in bits]
    raise ValueError(f'unsupported input dtype {tensor.dtype!r}')


def _pack_bf16_tensor(shape, bits_flat):
    return tensorfile.Tensor('bf16', tuple(shape), struct.pack(f'<{len(bits_flat)}H', *bits_flat))


def reference_outputs(test, *, use_mutated=False):
    """Return `{rank: {'reduced': Tensor}}` pure-Python reference for K10 ring reduce."""
    launch = test['launch']
    ranks = int(test['ranks'])
    m_per_rank = int(launch['M_per_rank'])
    n_dim = int(launch['N'])
    begin_offset = int(launch.get('begin_offset', 0))
    scale = float(launch.get('input_scale', 1.0))
    num_splits = int(launch['num_splits']) if use_mutated else ranks

    x_spec = next(s for s in test['inputs'] if s['name'] == 'x')
    x_tensor = gen_inputs.generate(x_spec['dtype'], x_spec['shape'], x_spec['gen'])
    x_bits = _decode_input_to_bf16_bits(x_tensor, launch['input_cast'], scale=scale)
    x_vals = [_float_from_bf16_bits(b) for b in x_bits]
    total_m = ranks * m_per_rank

    def x_at(src_rank, row_idx, col_idx):
        return x_vals[(src_rank * total_m + row_idx) * n_dim + col_idx]

    result = {}
    for dst in range(ranks):
        begin_idx = (dst + begin_offset) % num_splits
        order = [(begin_idx + 1 + step) % num_splits for step in range(num_splits)]
        flat_bits = []
        for row in range(m_per_rank):
            src_row = dst * m_per_rank + row
            for col in range(n_dim):
                acc_bits = _bf16_bits_from_float(x_at(order[0], src_row, col))
                acc = _float_from_bf16_bits(acc_bits)
                for src in order[1:]:
                    acc_bits = _bf16_bits_from_float(acc + x_at(src, src_row, col))
                    acc = _float_from_bf16_bits(acc_bits)
                flat_bits.append(acc_bits)
        result[dst] = {'reduced': _pack_bf16_tensor((m_per_rank, n_dim), flat_bits)}
    return result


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


def compare_mode_for_test(test):
    """Return comparison mode (`exact` or `bf16-ulp`) for a positive test."""
    if test['launch'].get('input_cast') != 'bf16':
        return 'bf16-ulp'
    return 'exact'


def evaluate_tensor_pair(actual, expected, sentinel, mode, max_bf16_ulp=DEFAULT_BF16_ULP_BOUND):
    """Compare two tensors under `exact` or `bf16-ulp` semantics and enforce written sentinels."""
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
    elif actual.dtype != 'bf16' or mode == 'exact':
        ok = bool(res['bit_identical'])
        reason = 'pass' if ok else 'semantics'
    else:
        footprint_ok = (res['footprint'] or 0) == 0
        nan_inf_ok = (res['nan_inf'] or 0) == 0
        ulp_ok = int(res['max_ulp']) <= int(max_bf16_ulp)
        gate_ok = bool(res['passed'])
        ok = footprint_ok and nan_inf_ok and gate_ok and ulp_ok
        if ok:
            reason = 'pass'
        elif not footprint_ok or not nan_inf_ok:
            reason = 'semantics'
        elif not ulp_ok and gate_ok:
            reason = 'tolerance'
        elif not ulp_ok and int(res['max_ulp']) <= max(8, 2 * int(max_bf16_ulp)):
            reason = 'tolerance'
        else:
            reason = 'semantics'
    return {
        **res,
        'mode': mode,
        'ulp_bound': 0 if mode == 'exact' else int(max_bf16_ulp),
        'unwritten': unwritten,
        'ok': ok,
        'classification': reason,
    }


def classify_test(batch, test, test_dir, status, *, max_bf16_ulp=DEFAULT_BF16_ULP_BOUND):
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
    is_det_negative = variant == 'single_split'
    cmp_mode = compare_mode_for_test(test)

    pos_refs = reference_outputs(test, use_mutated=False)
    mut_refs = reference_outputs(test, use_mutated=True) if is_det_negative else None
    out_specs = {s['name']: s for s in test['outputs']}
    data_names = [name for name in out_specs if name != 'topology']
    has_topology = 'topology' in out_specs
    all_keys = [f'rank{r}/{name}' for r in range(test['ranks']) for name in out_specs]
    counts = {k: Counter() for k in all_keys}

    pos_mismatches = 0
    mut_mismatches = 0
    tolerance_failures = 0
    sentinel_failures = 0
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    bit_identical_all = True
    first_tensors = {r: {} for r in range(test['ranks'])}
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
            if has_topology:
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
                    res = evaluate_tensor_pair(gpu_t, pos_refs[r][name], spec.get('sentinel'), cmp_mode, max_bf16_ulp)
                    mres = (
                        evaluate_tensor_pair(gpu_t, mut_refs[r][name], spec.get('sentinel'), 'exact', 0)
                        if mut_refs is not None else None
                    )
                    eval_cache[cache_key] = (gpu_t, res, mres)
                gpu_t, res, mres = eval_cache[cache_key]
                if i == 0:
                    first_tensors[r][name] = gpu_t
                max_abs = max(max_abs, float(res['max_abs']))
                max_rel = max(max_rel, float(res['max_rel']))
                max_ulp = max(max_ulp, int(res['max_ulp']))
                bit_identical_all = bit_identical_all and bool(res['bit_identical'])
                if res['unwritten'] > 0:
                    sentinel_failures += 1
                if not res['ok']:
                    pos_mismatches += 1
                    if res['classification'] == 'tolerance':
                        tolerance_failures += 1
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
            'mode': cmp_mode,
            'repeats_ok': len(runs),
            'flaky': flaky,
            'sentinel_failures': sentinel_failures,
            'max_abs': max_abs,
            'max_ulp': max_ulp,
            '_first_tensors': first_tensors,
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
                'max_ulp': max_ulp,
                'pos_mismatches': pos_mismatches,
                'mut_mismatches': mut_mismatches,
                '_first_tensors': first_tensors,
            }
        if pos_mismatches == 0:
            return {
                'status': 'unexpected_match',
                'classification': 'invalid_negative_control',
                'passed': False,
                'repeats_ok': len(runs),
                'flaky': flaky,
                'max_abs': max_abs,
                'max_ulp': max_ulp,
                'pos_mismatches': pos_mismatches,
                'mut_mismatches': mut_mismatches,
                '_first_tensors': first_tensors,
            }
        if mut_mismatches == 0:
            return {
                'status': 'expected_mismatch',
                'classification': 'expected_negative_mismatch',
                'passed': True,
                'repeats_ok': len(runs),
                'flaky': flaky,
                'max_abs': max_abs,
                'max_ulp': max_ulp,
                'pos_mismatches': pos_mismatches,
                'mut_mismatches': mut_mismatches,
                '_first_tensors': first_tensors,
            }
        return {
            'status': 'mismatch',
            'classification': 'semantics',
            'passed': False,
            'repeats_ok': len(runs),
            'flaky': flaky,
            'max_abs': max_abs,
            'max_ulp': max_ulp,
            'pos_mismatches': pos_mismatches,
            'mut_mismatches': mut_mismatches,
            '_first_tensors': first_tensors,
        }

    if pos_mismatches and flaky:
        verdict, classification, passed = 'flaky_mismatch', 'flaky', False
    elif pos_mismatches:
        if tolerance_failures == pos_mismatches:
            verdict, classification, passed = 'tolerance_mismatch', 'tolerance', False
        else:
            verdict, classification, passed = 'mismatch', 'semantics', False
    elif flaky:
        verdict, classification, passed = 'flaky', 'flaky', False
    else:
        verdict, classification, passed = 'pass', 'pass', True

    return {
        'status': verdict,
        'classification': classification,
        'passed': passed,
        'mode': cmp_mode,
        'repeats_ok': len(runs),
        'bit_identical': bit_identical_all,
        'flaky': flaky,
        'max_abs': max_abs,
        'max_rel': max_rel,
        'max_ulp': max_ulp,
        'mismatches': pos_mismatches,
        '_first_tensors': first_tensors,
    }


def _load_triton_t05_test(td_batch, td_test, test_dir, status):
    """Validate and load first-repeat tensors for `dist-tutorials-002` `t05/exact_aligned`."""
    meta = _read_json(test_dir / 'meta.json', f"{td_test['id']}/meta.json")
    require(isinstance(meta, dict), f"{td_test['id']}: meta.json must be a JSON object")
    require(meta.get('status') == status, f"{td_test['id']}: manifest and meta disagree")
    if status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        return {'status': status, 'classification': status, 'passed': False, 'flaky': False, '_first_tensors': {}}
    require(status == 'ok', f"{td_test['id']}: unexpected status {status!r}")
    require(
        all(meta.get(k) == td_test[k] for k in ('launcher', 'ranks', 'repeats')),
        f"{td_test['id']}: wrong execution geometry",
    )
    expected_inputs = {
        s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
        for s in td_test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{td_test['id']}: input digest mismatch")
    runs = meta.get('runs')
    require(isinstance(runs, list) and len(runs) == td_test['repeats'], f"{td_test['id']}: wrong repeat count")

    out_specs = {s['name']: s for s in td_test['outputs']}
    all_keys = [f'rank{r}/{name}' for r in range(td_test['ranks']) for name in out_specs]
    counts = {k: Counter() for k in all_keys}
    first_tensors = {r: {} for r in range(td_test['ranks'])}
    sentinel_failures = 0

    for i, record in enumerate(runs):
        require(
            isinstance(record, dict)
            and record.get('status') == 'ok'
            and record.get('exit_code') == 0
            and record.get('rank_status') == ['ok'] * td_test['ranks']
            and isinstance(record.get('outputs'), dict)
            and set(record['outputs']) == set(all_keys),
            f"{td_test['id']}: incomplete repeat {i}",
        )
        for r in range(td_test['ranks']):
            for name, spec in out_specs.items():
                key = f'rank{r}/{name}'
                digest = record['outputs'][key]
                counts[key][digest] += 1
                if i == 0:
                    gpu_t = _load_tensor(test_dir, key, digest, spec['dtype'], spec['shape'])
                    if spec.get('sentinel') is not None and not all(tensorfile.written_mask(gpu_t, spec['sentinel'])):
                        sentinel_failures += 1
                    first_tensors[r][name] = gpu_t

    require(
        meta.get('distinct') == {k: dict(v) for k, v in counts.items()},
        f"{td_test['id']}: distinct counts disagree with runs",
    )
    flaky = any(len(v) > 1 for v in counts.values())
    if sentinel_failures > 0:
        return {
            'status': 'sentinel_untouched',
            'classification': 'semantics',
            'passed': False,
            'flaky': flaky,
            '_first_tensors': first_tensors,
        }
    return {
        'status': 'flaky' if flaky else 'pass',
        'classification': 'flaky' if flaky else 'pass',
        'passed': not flaky,
        'flaky': flaky,
        'repeats_ok': len(runs),
        '_first_tensors': first_tensors,
    }


def _compare_pair_row(td_test, ts_test, td_row, ts_row, td_tensors, ts_tensors, mode, expected_rel, max_bf16_ulp):
    require(
        td_test['inputs'] == ts_test['inputs'],
        f"input specification mismatch between {td_test['id']} and {ts_test['id']}",
    )
    td_out_specs = {s['name']: s for s in td_test['outputs'] if s['name'] != 'topology'}
    ts_out_specs = {s['name']: s for s in ts_test['outputs'] if s['name'] != 'topology'}
    require(
        td_out_specs == ts_out_specs,
        f"output specification mismatch between {td_test['id']} and {ts_test['id']}",
    )

    error_statuses = (
        'compile_error', 'runtime_error', 'timeout', 'skipped_env',
        'input_mismatch', 'a8_violation', 'sentinel_untouched',
    )
    if td_row['status'] in error_statuses or ts_row['status'] in error_statuses:
        bad = td_row if td_row['status'] in error_statuses else ts_row
        return {
            'triton_dist_test': td_test['id'],
            'tilescale_test': ts_test['id'],
            'mode': mode,
            'expected': expected_rel,
            'status': 'sentinel_untouched' if bad['status'] == 'sentinel_untouched' else 'error',
            'classification': bad['classification'],
            'passed': False,
            'triton_dist_status': td_row['status'],
            'tilescale_status': ts_row['status'],
        }

    per_rank = {}
    all_ok = True
    any_mismatch = False
    all_bit_identical = True
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    classifications = set()

    for r in range(td_test['ranks']):
        rank_map = {}
        for name, spec in td_out_specs.items():
            res = evaluate_tensor_pair(
                ts_tensors[r][name],
                td_tensors[r][name],
                spec.get('sentinel'),
                mode,
                max_bf16_ulp=max_bf16_ulp,
            )
            rank_map[name] = res
            max_abs = max(max_abs, float(res['max_abs']))
            max_rel = max(max_rel, float(res['max_rel']))
            max_ulp = max(max_ulp, int(res['max_ulp']))
            all_bit_identical = all_bit_identical and bool(res['bit_identical'])
            if not res['ok']:
                all_ok = False
                any_mismatch = True
                classifications.add(res['classification'])
        per_rank[f'rank{r}'] = rank_map

    if 'sentinel_untouched' in classifications:
        status, classification, passed = 'sentinel_untouched', 'semantics', False
    elif expected_rel == 'expected_mismatch':
        if td_row.get('flaky') or ts_row.get('flaky'):
            status, classification, passed = 'flaky_mismatch', 'flaky', False
        elif any_mismatch and ts_row['passed'] and td_row['passed']:
            status, classification, passed = 'expected_mismatch', 'expected_negative_mismatch', True
        elif not any_mismatch:
            status, classification, passed = 'unexpected_match', 'invalid_negative_control', False
        else:
            status, classification, passed = 'mismatch', 'semantics', False
    else:
        if td_row.get('flaky') or ts_row.get('flaky'):
            status, classification, passed = 'flaky_mismatch', 'flaky', False
        elif all_ok and td_row['passed'] and ts_row['passed']:
            status, classification, passed = 'agree', 'pass', True
        elif not all_ok and classifications == {'tolerance'}:
            status, classification, passed = 'tolerance_mismatch', 'tolerance', False
        else:
            status, classification, passed = 'mismatch', 'semantics', False

    return {
        'triton_dist_test': td_test['id'],
        'tilescale_test': ts_test['id'],
        'mode': mode,
        'ulp_bound': 0 if mode == 'exact' else int(max_bf16_ulp),
        'expected': expected_rel,
        'status': status,
        'classification': classification,
        'passed': passed,
        'bit_identical': all_bit_identical,
        'max_abs': max_abs,
        'max_rel': max_rel,
        'max_ulp': max_ulp,
        'triton_dist_status': td_row['status'],
        'tilescale_status': ts_row['status'],
        'ranks': per_rank,
    }


def judge(
    folder,
    commit,
    triton_bundle=None,
    triton_commit=None,
    *,
    max_bf16_ulp=DEFAULT_BF16_ULP_BOUND,
):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), f'{HERE.name} batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = check_bundle_envelope(batch, folder, commit)

    ts_rows = {}
    ts_first = {}
    ts_tests = {t['id']: t for t in batch['tests']}
    for test in batch['tests']:
        row = classify_test(batch, test, folder / test['id'], manifest['tests'][test['id']], max_bf16_ulp=max_bf16_ulp)
        ts_first[test['id']] = row.pop('_first_tensors', {})
        ts_rows[test['id']] = row

    report = {
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'max_bf16_ulp': int(max_bf16_ulp),
        'passed': all(row['passed'] for row in ts_rows.values()),
        'tests': ts_rows,
    }

    if triton_bundle is not None:
        require(triton_commit is not None, '--triton-request-commit is required with --triton-bundle')
        td_batch = run.load_batch(TRITON_DIR)
        td_folder = Path(triton_bundle)
        td_manifest = check_bundle_envelope(td_batch, td_folder, triton_commit)
        td_tests = {t['id']: t for t in td_batch['tests']}

        td_rows = {}
        td_first = {}
        needed_td = sorted({td_id for td_id, _, _, _ in CROSS_FRONTEND_PAIRS})
        for td_id in needed_td:
            require(td_id in td_tests, f'dist-tutorials-002 missing paired test {td_id!r}')
            row = _load_triton_t05_test(td_batch, td_tests[td_id], td_folder / td_id, td_manifest['tests'][td_id])
            td_first[td_id] = row.pop('_first_tensors', {})
            td_rows[td_id] = row

        pairs = {}
        for td_id, ts_id, mode, expected_rel in CROSS_FRONTEND_PAIRS:
            key = f'{td_id}__vs__{ts_id}'
            pairs[key] = _compare_pair_row(
                td_tests[td_id],
                ts_tests[ts_id],
                td_rows[td_id],
                ts_rows[ts_id],
                td_first[td_id],
                ts_first[ts_id],
                mode,
                expected_rel,
                max_bf16_ulp,
            )

        report['triton_dist_batch_id'] = td_batch['batch_id']
        report['triton_dist_request_commit'] = triton_commit
        report['triton_dist_tests'] = td_rows
        report['cross_frontend_pairs'] = pairs
        report['passed'] = (
            all(r['passed'] for r in ts_rows.values())
            and all(r['passed'] for r in td_rows.values())
            and all(p['passed'] for p in pairs.values())
        )

    return report


def format_markdown(report):
    lines = [
        f"# TileScale T05 K10 Ring-Reduce GPU Verdict: `{report['batch_id']}`",
        '',
        f"- **Overall verdict:** `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- **TileScale request commit:** `{report['request_commit']}`",
        f"- **BF16 ULP tolerance bound (`bf16-ulp` mode):** `{report['max_bf16_ulp']}`",
    ]
    if 'triton_dist_batch_id' in report:
        lines.append(
            f"- **Triton-distributed batch / request commit:** `{report['triton_dist_batch_id']}` / `{report['triton_dist_request_commit']}`"
        )
    lines.extend([
        '',
        '## TileScale standalone results',
        '',
        '| Test ID | Mode | Status | Classification | Max Abs | Max ULP | Verdict |',
        '| --- | --- | --- | --- | ---: | ---: | --- |',
    ])
    for tid, row in report['tests'].items():
        lines.append(
            f"| `{tid}` | `{row.get('mode', '-')}` | `{row['status']}` | `{row['classification']}` | "
            f"{row.get('max_abs', 0.0):.6g} | {row.get('max_ulp', 0)} | `{'PASS' if row['passed'] else 'FAIL'}` |"
        )
    if 'cross_frontend_pairs' in report:
        lines.extend([
            '',
            '## Cross-front-end comparison (`tilescale-t05-ring-reduce-002` vs `dist-tutorials-002`)',
            '',
            '| Triton-dist Test | TileScale Test | Mode | Expected | Status | Classification | Max Abs | Max ULP | Verdict |',
            '| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |',
        ])
        for pair in report['cross_frontend_pairs'].values():
            lines.append(
                f"| `{pair['triton_dist_test']}` | `{pair['tilescale_test']}` | `{pair['mode']}` | "
                f"`{pair['expected']}` | `{pair['status']}` | `{pair['classification']}` | "
                f"{pair.get('max_abs', 0.0):.6g} | {pair.get('max_ulp', 0)} | `{'PASS' if pair['passed'] else 'FAIL'}` |"
            )
    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='Path to results/tilescale-t05-ring-reduce-002')
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--triton-bundle', type=Path, help='Path to results/dist-tutorials-002')
    parser.add_argument('--triton-request-commit')
    parser.add_argument('--max-bf16-ulp', type=int, default=DEFAULT_BF16_ULP_BOUND)
    parser.add_argument('--format', choices=('json', 'markdown'), default='json')
    parser.add_argument('--markdown-out', type=Path)
    args = parser.parse_args()

    try:
        report = judge(
            args.bundle,
            args.request_commit,
            args.triton_bundle,
            args.triton_request_commit,
            max_bf16_ulp=args.max_bf16_ulp,
        )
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
