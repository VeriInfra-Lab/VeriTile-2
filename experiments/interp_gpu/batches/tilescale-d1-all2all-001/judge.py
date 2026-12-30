"""Offline dev-side judge and cross-front-end pairing for `tilescale-d1-all2all-001` (Refs #2601, #2481, #197, K-M.14/K-M.15).

Supports both:
- Standalone judgement of the 4 D1 (`all_to_all_single_2d_tilescale.py`) entries against
  pure-Python reference outputs independently recomputed from regenerated `gen` inputs
  and tied by unit tests to Lean witnesses (`Proofs.lean`, `TileScaleAllToAllSingle2D.lean`,
  `bench/equiv/moe_all_to_all/Check.lean`).
- Optional paired cross-front-end judgement against the completed Triton-distributed D1
  entries in `tilescale-moe-xfe-001` (#2355) via `--triton-dist-bundle` and
  `--triton-dist-request-commit`.

Enforces:
- Pinned repository source SHA-256 (`all_to_all_single_2d_tilescale.py` + negative mutants)
  and `batch.json == harness.py::request()`
- Protocol-1 bundle integrity (`DONE`, `manifest.json`, `env.json`, `request_commit`,
  `distinct` counts, input SHA-256s)
- DL-03 platform evidence (`gpurun.platform_facts.require_platform`, CLI exit code 2 on
  missing/invalid platform records) and A8 (`p2p_native_atomic_supported`) link checks
- Zero sentinel residue (`0x7fcd` for `output`, `0x80000000` for `topology`)
- Exact bit-identical (`0 ULP`) agreement on all positive tests and cross-front-end pairs
- Strict rejection of repeat-varying (`flaky`) positive runs and deterministic negative controls
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
XFE_DIR = HERE.parent / 'tilescale-moe-xfe-001'
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import env, platform_facts, run
from interp import compare as interp_compare, gen_inputs, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
harness_a2a_sources = run.load_entry('harness.py::a2a_sources', HERE)
harness_variant_codes = run.load_entry('harness.py::VARIANT_CODES', HERE)
xfe_request = run.load_entry('harness.py::request', XFE_DIR)

# (triton_dist_test_id, tilescale_test_id, comparison_mode, expected_relation)
CROSS_FRONTEND_PAIRS = (
    ('d1_all_to_all_single_2d/exact', 'all_to_all_single_2d/exact', 'exact', 'agree'),
    ('d1_all_to_all_single_2d/normal_zero_split', 'all_to_all_single_2d/normal_zero_split', 'exact', 'agree'),
    ('d1_all_to_all_single_2d/exact', 'all_to_all_single_2d/negative_wrong_slot', 'exact', 'expected_mismatch'),
)


class BundleError(ValueError):
    """Protocol-1 bundle integrity, pin, or DL-03 platform error (CLI exit code 2)."""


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


def _decode_input_to_bf16_bits(tensor, input_cast):
    n = tensorfile.count(tensor.shape)
    if tensor.dtype == 'int8':
        vals = struct.unpack(f'<{n}b', tensor.data)
        if input_cast == 'bf16':
            return [_bf16_bits_from_float(float(v)) for v in vals]
        raise ValueError(f'unexpected input_cast {input_cast!r} for int8 tensor')
    if tensor.dtype == 'bf16':
        bits = struct.unpack(f'<{n}H', tensor.data)
        return list(bits)
    raise ValueError(f'unsupported input dtype {tensor.dtype!r}')


def _pack_bf16_tensor(shape, bits_flat):
    return tensorfile.Tensor('bf16', tuple(shape), struct.pack(f'<{len(bits_flat)}H', *bits_flat))


def reference_outputs(test, *, use_mutated=False):
    """Return `{rank: {'output': Tensor}}` pure-Python D1 reference from regenerated `gen` inputs."""
    launch = test['launch']
    if launch.get('kernel') != 'all_to_all_single_2d':
        raise ValueError(f"unsupported kernel {launch.get('kernel')!r}")
    ranks = int(test['ranks'])
    max_m = int(launch['max_m'])
    hidden = int(launch['hidden_dim'])
    splits = launch['splits']
    wrong_slot = use_mutated and launch.get('variant') == 'wrong_slot'

    tok_spec = test['inputs'][0]
    tok_tensor = gen_inputs.generate(tok_spec['dtype'], tok_spec['shape'], tok_spec['gen'])
    flat_bits = _decode_input_to_bf16_bits(tok_tensor, launch['input_cast'])

    send_rows_by_rank = []
    pos = 0
    for _r in range(ranks):
        rows = []
        for _m in range(max_m):
            rows.append(flat_bits[pos:pos + hidden])
            pos += hidden
        send_rows_by_rank.append(rows)

    recv_buf = [[[0] * hidden for _ in range(ranks * max_m)] for _ in range(ranks)]
    for src in range(ranks):
        row_start = 0
        for tgt in range(ranks):
            n_rows = int(splits[src][tgt])
            for r in range(n_rows):
                recv_buf[tgt][src * max_m + r] = list(send_rows_by_rank[src][row_start + r])
            row_start += n_rows

    per_rank = {}
    for dst in range(ranks):
        out_splits = [int(splits[src][dst]) for src in range(ranks)]
        out_rows = [[0] * hidden for _ in range(ranks * max_m)]
        row_off = 0
        for pid in range(ranks):
            n_rows = out_splits[pid]
            src_slot = (1 - pid) if wrong_slot else pid
            for r in range(n_rows):
                out_rows[row_off + r] = list(recv_buf[dst][src_slot * max_m + r])
            row_off += n_rows
        flat_out = [b for row in out_rows for b in row]
        per_rank[dst] = {'output': _pack_bf16_tensor((ranks * max_m, hidden), flat_out)}
    return per_rank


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


def verify_pinned_batch_sources(batch):
    """Verify the pinned repository kernel source SHA-256 and every test's launch source pin."""
    try:
        variants = harness_a2a_sources()
        expected_batch = harness_request()
    except (OSError, ValueError, KeyError) as err:
        raise BundleError(f'pinned D1 source or manifest verification failed: {err}') from err
    require(batch == expected_batch, f'{HERE.name} batch.json drifted from harness.py::request()')
    for test in batch['tests']:
        launch = test['launch']
        variant = launch.get('variant')
        require(variant in variants, f"{test['id']}: unknown variant {variant!r}")
        expected_sha = sha256(variants[variant]).hexdigest()
        require(
            launch.get('source_sha256') == expected_sha,
            f"{test['id']}: source_sha256 mismatch (expected {expected_sha})",
        )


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
    """Compare two tensors under strict exact (`0 ULP`) semantics and enforce zero sentinel residue."""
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
    elif bool(res['bit_identical']):
        ok = True
        reason = 'pass'
    else:
        ok = False
        reason = 'semantics'
    return {
        **res,
        'mode': 'exact',
        'ulp_bound': 0,
        'unwritten': unwritten,
        'ok': ok,
        'classification': reason,
    }


def _expected_variant_code(test):
    variant = test['launch'].get('variant', 'control')
    if variant in harness_variant_codes:
        return harness_variant_codes[variant]
    if variant == 'fixed':
        return 1
    raise BundleError(f"{test['id']}: unrecognized variant {variant!r}")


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
    is_det_negative = variant == 'wrong_slot'
    is_obs_negative = variant == 'drop_wait'
    expected_vcode = _expected_variant_code(test)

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
            topo_spec = out_specs['topology']
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            if (topo_key, topo_digest) not in eval_cache:
                topo_t = _load_tensor(test_dir, topo_key, topo_digest, 'int32', [4])
                topo_unwritten = tensorfile.written_mask(topo_t, topo_spec.get('sentinel')).count(False)
                topo_vals = struct.unpack('<4i', topo_t.data)
                if topo_unwritten == 0:
                    require(
                        topo_vals[0] == r
                        and topo_vals[1] == test['ranks']
                        and topo_vals[2] in (0, 1)
                        and topo_vals[3] == expected_vcode,
                        f"{test['id']}: unexpected topology on rank {r}: {topo_vals}",
                    )
                eval_cache[(topo_key, topo_digest)] = topo_unwritten
            if eval_cache[(topo_key, topo_digest)] > 0:
                sentinel_failures += 1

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
            'max_rel': max_rel,
            'max_ulp': max_ulp,
            '_first_tensors': first_tensors,
        }

    if is_det_negative:
        # Unstable (repeat-varying) mutants must never count as killed (`expected_mismatch`).
        if flaky:
            return {
                'status': 'flaky_mismatch',
                'classification': 'flaky',
                'passed': False,
                'mode': 'exact',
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
                'mode': 'exact',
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
                'mode': 'exact',
                'repeats_ok': len(runs),
                'flaky': flaky,
                'max_abs': max_abs,
                'max_ulp': max_ulp,
                'pos_mismatches': pos_mismatches,
                'mut_mismatches': mut_mismatches,
                '_first_tensors': first_tensors,
            }
        return {
            'status': 'unexpected_mismatch',
            'classification': 'semantics',
            'passed': False,
            'mode': 'exact',
            'repeats_ok': len(runs),
            'flaky': flaky,
            'max_abs': max_abs,
            'max_ulp': max_ulp,
            'pos_mismatches': pos_mismatches,
            'mut_mismatches': mut_mismatches,
            '_first_tensors': first_tensors,
        }

    if is_obs_negative:
        triggered = pos_mismatches > 0
        return {
            'status': 'expected_mismatch' if triggered else 'no_trigger',
            'classification': 'expected_negative_trigger' if triggered else 'observational_no_trigger',
            'passed': True,
            'mode': 'exact',
            'repeats_ok': len(runs),
            'flaky': flaky,
            'max_abs': max_abs,
            'max_ulp': max_ulp,
            'pos_mismatches': pos_mismatches,
            '_first_tensors': first_tensors,
        }

    if pos_mismatches and flaky:
        verdict, classification, passed = 'flaky_mismatch', 'flaky', False
    elif pos_mismatches:
        verdict, classification, passed = 'value_mismatch', 'semantics', False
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
        'max_rel': max_rel,
        'max_ulp': max_ulp,
        'mismatches': pos_mismatches,
        '_first_tensors': first_tensors,
    }


def _compare_pair_row(td_test, ts_test, td_row, ts_row, td_tensors, ts_tensors, mode, expected_rel):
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

    err_statuses = ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch', 'a8_violation')
    if td_row['status'] in err_statuses:
        return {
            'triton_dist_test': td_test['id'],
            'tilescale_test': ts_test['id'],
            'mode': mode,
            'expected': expected_rel,
            'status': 'error',
            'classification': td_row['classification'],
            'passed': False,
            'triton_dist_status': td_row['status'],
            'tilescale_status': ts_row['status'],
        }
    if ts_row['status'] in err_statuses:
        return {
            'triton_dist_test': td_test['id'],
            'tilescale_test': ts_test['id'],
            'mode': mode,
            'expected': expected_rel,
            'status': 'error',
            'classification': ts_row['classification'],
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

    if 'sentinel_untouched' in classifications or td_row['status'] == 'sentinel_untouched' or ts_row['status'] == 'sentinel_untouched':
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
        else:
            status, classification, passed = 'mismatch', 'semantics', False

    return {
        'triton_dist_test': td_test['id'],
        'tilescale_test': ts_test['id'],
        'mode': mode,
        'ulp_bound': 0,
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


def judge(folder, commit, triton_bundle=None, triton_commit=None):
    try:
        batch = run.load_batch(HERE)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as err:
        raise BundleError(f'failed to load {HERE.name}/batch.json: {err}') from err
    verify_pinned_batch_sources(batch)

    folder = Path(folder)
    manifest = check_bundle_envelope(batch, folder, commit)

    ts_rows = {}
    ts_first = {}
    ts_tests = {t['id']: t for t in batch['tests']}
    for test in batch['tests']:
        row = classify_test(batch, test, folder / test['id'], manifest['tests'][test['id']])
        ts_first[test['id']] = row.pop('_first_tensors', {})
        ts_rows[test['id']] = row

    report = {
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'ulp_bound': 0,
        'passed': all(row['passed'] for row in ts_rows.values()),
        'tests': ts_rows,
    }

    if triton_bundle is not None:
        require(triton_commit is not None, '--triton-dist-request-commit is required with --triton-dist-bundle')
        try:
            td_batch = run.load_batch(XFE_DIR)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as err:
            raise BundleError(f'failed to load tilescale-moe-xfe-001/batch.json: {err}') from err
        require(td_batch == xfe_request(), 'tilescale-moe-xfe-001 batch.json drifted from harness.py::request()')
        td_folder = Path(triton_bundle)
        td_manifest = check_bundle_envelope(td_batch, td_folder, triton_commit)

        td_rows = {}
        td_first = {}
        td_tests = {t['id']: t for t in td_batch['tests']}
        needed_td = sorted({td_id for td_id, _, _, _ in CROSS_FRONTEND_PAIRS})
        for td_id in needed_td:
            require(td_id in td_tests, f'tilescale-moe-xfe-001 missing paired D1 test {td_id!r}')
            row = classify_test(td_batch, td_tests[td_id], td_folder / td_id, td_manifest['tests'][td_id])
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
    """Render a structured Markdown verdict report from `judge(...)` output."""
    lines = [
        f"# TileScale D1 GPU Verdict: `{report['batch_id']}`",
        '',
        f"- **Overall verdict:** `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- **TileScale request commit:** `{report['request_commit']}`",
        f"- **Comparison bound:** `exact (0 ULP, bit-identical)`",
    ]
    if 'triton_dist_batch_id' in report:
        lines.append(
            f"- **Triton-distributed batch / request commit:** `{report['triton_dist_batch_id']}` / `{report['triton_dist_request_commit']}`"
        )
    lines.extend([
        '',
        '## TileScale D1 standalone results',
        '',
        '| Test ID | Mode | Status | Classification | Max Abs | Max ULP | Verdict |',
        '| --- | --- | --- | --- | ---: | ---: | --- |',
    ])
    for tid, row in report['tests'].items():
        lines.append(
            f"| `{tid}` | `{row.get('mode', '-')}` | `{row['status']}` | `{row['classification']}` | "
            f"{row.get('max_abs', 0.0):.6g} | {row.get('max_ulp', 0)} | `{'PASS' if row['passed'] else 'FAIL'}` |"
        )

    if 'triton_dist_tests' in report:
        lines.extend([
            '',
            '## Triton-distributed D1 standalone results',
            '',
            '| Test ID | Mode | Status | Classification | Max Abs | Max ULP | Verdict |',
            '| --- | --- | --- | --- | ---: | ---: | --- |',
        ])
        for tid, row in report['triton_dist_tests'].items():
            lines.append(
                f"| `{tid}` | `{row.get('mode', '-')}` | `{row['status']}` | `{row['classification']}` | "
                f"{row.get('max_abs', 0.0):.6g} | {row.get('max_ulp', 0)} | `{'PASS' if row['passed'] else 'FAIL'}` |"
            )

    if 'cross_frontend_pairs' in report:
        lines.extend([
            '',
            f"## Cross-front-end comparison (`{report['batch_id']}` vs `{report['triton_dist_batch_id']}`)",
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
    parser.add_argument('bundle', type=Path, help='Path to results/tilescale-d1-all2all-001')
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--triton-dist-bundle', type=Path, help='Path to results/tilescale-moe-xfe-001 (#2355)')
    parser.add_argument('--triton-dist-request-commit')
    parser.add_argument('--format', choices=('json', 'markdown'), default='json')
    parser.add_argument('--markdown-out', type=Path)
    args = parser.parse_args()

    try:
        report = judge(
            args.bundle,
            args.request_commit,
            args.triton_dist_bundle,
            args.triton_dist_request_commit,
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
