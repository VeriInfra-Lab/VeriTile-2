"""Offline dev-side judge for protocol-1 GPU batch `ks-gemm-rs-004` (Refs #2483, #2395, #297, #2391)."""
import argparse
from collections import Counter
import json
from operator import mul
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import env, platform_facts, run
from interp import compare as interp_compare, gen_inputs, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
GPU_PROCS_TAG = 'KS_GEMM_RS_004_GPU_PROCS'

UPSTREAM_IDS = (
    'gemm_rs/overlapped/normal',
    'gemm_rs/overlapped/boundary',
)
RESTORED_IDS = (
    'gemm_rs/overlapped_barrier_restored/normal',
    'gemm_rs/overlapped_barrier_restored/boundary',
)
BOUNDARY_IDS = (
    'gemm_rs/overlapped/boundary',
    'gemm_rs/overlapped_barrier_restored/boundary',
)
CONTROL_ID = 'gemm_rs/two_phase_control/exact'
EXACT_BIT_IDS = frozenset((*BOUNDARY_IDS, CONTROL_ID))
MIN_OVERLAPPED_REPEATS = 20
ERROR_STATUSES = frozenset({
    'compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch', 'short_repeats',
})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _fp16_round(value):
    return struct.unpack('<e', struct.pack('<e', float(value)))[0]


def requires_bit_exact(test):
    """Return True for boundary and exact-control entries whose exact integer outputs must be bit-identical."""
    return test['id'] in EXACT_BIT_IDS or test['launch']['input_cast'] == 'fp16'


_REF_CACHE = {}


def reference_outputs(test):
    """Compute per-rank expected FP16 reduce-scatter outputs in pure Python."""
    launch = test['launch']
    M, N, K = launch['M'], launch['N'], launch['K']
    ranks = test['ranks']
    cast_int8 = launch['input_cast'] == 'fp16'
    cache_key = (M, N, K, ranks, cast_int8, tuple((s['name'], s['sha256']) for s in test['inputs']))
    if cache_key in _REF_CACHE:
        return _REF_CACHE[cache_key]
    M_per_rank = M // ranks
    K_per_rank = K // ranks

    by_name = {spec['name']: gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen']) for spec in test['inputs']}
    a_t, b_t = by_name['A'], by_name['B']
    fmt = 'b' if cast_int8 else 'e'
    a_vals = struct.unpack(f'<{ranks * M * K_per_rank}{fmt}', a_t.data)
    b_vals = struct.unpack(f'<{ranks * K_per_rank * N}{fmt}', b_t.data)

    # Pre-transpose B per rank into column lists for fast C-level dot products.
    b_cols = []
    for r in range(ranks):
        base = r * K_per_rank * N
        cols = [
            [b_vals[base + k * N + j] for k in range(K_per_rank)]
            for j in range(N)
        ]
        b_cols.append(cols)

    expected = {}
    for dst_rank in range(ranks):
        row_start = dst_rank * M_per_rank
        order = [(dst_rank + 1 + step) % ranks for step in range(ranks)]
        out_vals = []
        for local_i in range(M_per_rank):
            global_i = row_start + local_i
            partials_by_src = {}
            for src_r in order:
                a_off = (src_r * M + global_i) * K_per_rank
                a_row = a_vals[a_off:a_off + K_per_rank]
                cols = b_cols[src_r]
                if cast_int8:
                    partials_by_src[src_r] = [sum(map(mul, a_row, col)) for col in cols]
                else:
                    partials_by_src[src_r] = [_fp16_round(sum(map(mul, a_row, col))) for col in cols]
            for j in range(N):
                acc = 0.0
                for src_r in order:
                    acc += partials_by_src[src_r][j]
                out_vals.append(_fp16_round(acc))
        expected[dst_rank] = tensorfile.Tensor('fp16', (M_per_rank, N), struct.pack(f'<{M_per_rank * N}e', *out_vals))
    _REF_CACHE[cache_key] = expected
    return expected


def _load_tensor(test_dir, key, digest, expected_dtype, expected_shape):
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest for {key}')
    tensor = tensorfile.read(test_dir / 'out' / key / (digest + '.tensor'), digest)
    require(tensor.dtype == expected_dtype and list(tensor.shape) == expected_shape,
            f'{key} dtype/shape mismatch: got {tensor.dtype}{list(tensor.shape)}')
    return tensor


def parse_gpu_procs_log(log_path):
    """Parse sanitized `KS_GEMM_RS_004_GPU_PROCS` telemetry lines from `stdout.log` if present."""
    summary = {
        'log_records': 0,
        'unparseable_lines': 0,
        'foreign_detected': False,
        'probe_failed': False,
        'max_foreign_count': 0,
        'max_foreign_mem_mib': 0,
    }
    path = Path(log_path)
    if not path.is_file():
        return summary
    prefix = GPU_PROCS_TAG + ' '
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.startswith(prefix):
            continue
        try:
            payload = json.loads(line[len(prefix):])
            if not isinstance(payload, dict):
                raise ValueError('expected JSON object')
        except (ValueError, TypeError):
            summary['unparseable_lines'] += 1
            continue
        summary['log_records'] += 1
        fc = int(payload.get('foreign_count', 0))
        fmem = int(payload.get('foreign_mem_mib', 0))
        own_count = int(payload.get('own_count', 0))
        qok = bool(payload.get('query_ok', False)) and own_count > 0
        if fc > 0:
            summary['foreign_detected'] = True
            summary['max_foreign_count'] = max(summary['max_foreign_count'], fc)
            summary['max_foreign_mem_mib'] = max(summary['max_foreign_mem_mib'], fmem)
        if not qok:
            summary['probe_failed'] = True
    return summary


def _check_bundle_envelope(batch, folder, commit):
    manifest = _read_json(folder / 'manifest.json')
    require((folder / 'DONE').is_file() and not (folder / 'TIMEOUT').exists()
            and not manifest['limits_exceeded'] and manifest['env_mismatch'] == [],
            'incomplete or unavailable bundle')
    require(isinstance(commit, str) and re.fullmatch('[0-9a-f]{40}', commit)
            and manifest['request_commit'] == commit
            and all(batch[k] == manifest[k] for k in ('protocol', 'mode', 'batch_id'))
            and set(manifest['tests']) == {t['id'] for t in batch['tests']},
            'bundle manifest disagrees with request or commit')
    machine = _read_json(folder / 'env.json')
    require(not env.mismatches(batch['requires'], machine) and len(machine.get('gpus', [])) >= batch['requires']['gpus']
            and all(machine.get(k) for k in ('driver', 'cuda', 'python', 'os', 'kernel'))
            and machine.get('versions', {}).get('torch'),
            'invalid environment record')
    platform_facts.require_platform(batch, folder)
    return manifest


def _expected_mode_code(launch):
    if launch['mode'] == 'two_phase':
        return 2
    return 3 if launch['barrier_mode'] == 'restored' else 1


def _evaluate_completed_runs(test, test_dir, ok_runs, *, strict_complete):
    """Evaluate all completed `ok` repeats (full run or partial prefix before an error)."""
    refs = reference_outputs(test)
    out_spec = next(s for s in test['outputs'] if s['name'] == 'output')
    topo_spec = next(s for s in test['outputs'] if s['name'] == 'topology')
    proc_spec = next(s for s in test['outputs'] if s['name'] == 'gpu_processes')
    exact_mode = requires_bit_exact(test)
    expected_mode_code = _expected_mode_code(test['launch'])

    counts = {
        f'rank{r}/{name}': Counter()
        for r in range(test['ranks'])
        for name in ('output', 'topology', 'gpu_processes')
    }
    topo_cache = {}
    proc_cache = {}
    cmp_cache = {}
    mismatches = []
    max_abs = 0.0
    max_abs_per_run = []
    max_rel = 0.0
    max_ulp = 0
    bit_identical_all = bool(ok_runs)
    failed_repeats = 0
    failed_rank_repeats = 0
    non_bit_exact_repeats = 0
    non_bit_exact_rank_repeats = 0
    tensor_foreign_detected = False
    tensor_probe_failed = False
    tensor_max_foreign_count = 0
    tensor_max_foreign_mem_mib = 0

    for i, record in enumerate(ok_runs):
        require(record['status'] == 'ok' and record['exit_code'] == 0
                and record['rank_status'] == ['ok'] * test['ranks']
                and set(record['outputs']) == set(counts),
                f"{test['id']}: incomplete repeat {i}")
        run_max_abs = 0.0
        run_failed = False
        run_non_bit_exact = False
        for r in range(test['ranks']):
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            topo_cache_key = (r, topo_digest)
            if topo_cache_key not in topo_cache:
                topo_t = _load_tensor(test_dir, topo_key, topo_digest, topo_spec['dtype'], topo_spec['shape'])
                topo_vals = struct.unpack('<4i', topo_t.data)
                require(topo_vals[0] == r and topo_vals[1] == test['ranks'] and topo_vals[3] == expected_mode_code,
                        f"{test['id']}: unexpected topology record on rank {r}: {topo_vals}")
                topo_cache[topo_cache_key] = topo_vals

            proc_key = f'rank{r}/gpu_processes'
            proc_digest = record['outputs'][proc_key]
            counts[proc_key][proc_digest] += 1
            proc_cache_key = (r, proc_digest)
            if proc_cache_key not in proc_cache:
                proc_t = _load_tensor(test_dir, proc_key, proc_digest, proc_spec['dtype'], proc_spec['shape'])
                proc_vals = struct.unpack('<6i', proc_t.data)
                proc_cache[proc_cache_key] = proc_vals
            start_ok, start_fc, start_fmem, end_ok, end_fc, end_fmem = proc_cache[proc_cache_key]
            if start_ok != 1 or end_ok != 1:
                tensor_probe_failed = True
            if start_fc > 0 or end_fc > 0:
                tensor_foreign_detected = True
                tensor_max_foreign_count = max(tensor_max_foreign_count, start_fc, end_fc)
                tensor_max_foreign_mem_mib = max(tensor_max_foreign_mem_mib, start_fmem, end_fmem)

            out_key = f'rank{r}/output'
            out_digest = record['outputs'][out_key]
            counts[out_key][out_digest] += 1
            cmp_cache_key = (r, out_digest)
            if cmp_cache_key not in cmp_cache:
                gpu_t = _load_tensor(test_dir, out_key, out_digest, out_spec['dtype'], out_spec['shape'])
                cmp_cache[cmp_cache_key] = interp_compare.compare(gpu_t, refs[r], out_spec.get('sentinel'))
            cmp_res = cmp_cache[cmp_cache_key]
            err_abs = float(cmp_res['max_abs'])
            run_max_abs = max(run_max_abs, err_abs)
            max_abs = max(max_abs, err_abs)
            max_rel = max(max_rel, float(cmp_res['max_rel']))
            max_ulp = max(max_ulp, int(cmp_res['max_ulp']))
            is_bit_exact = bool(cmp_res['bit_identical'])
            bit_identical_all = bit_identical_all and is_bit_exact
            if not is_bit_exact:
                non_bit_exact_rank_repeats += 1
                run_non_bit_exact = True
            passed = is_bit_exact if exact_mode else bool(cmp_res['passed'])
            if not passed:
                failed_rank_repeats += 1
                run_failed = True
                mismatches.append({'repeat': i, 'rank': r, 'compare': cmp_res})
        max_abs_per_run.append(run_max_abs)
        if run_non_bit_exact:
            non_bit_exact_repeats += 1
        if run_failed:
            failed_repeats += 1

    # Kernel flakiness is measured on output and topology tensors, separate from gpu_processes telemetry.
    flaky = any(
        len(counts[f'rank{r}/{name}']) > 1
        for r in range(test['ranks'])
        for name in ('output', 'topology')
    )
    return {
        'counts': counts,
        'exact_mode': exact_mode,
        'bit_identical': bit_identical_all,
        'flaky': flaky,
        'failed_repeats': failed_repeats,
        'failed_rank_repeats': failed_rank_repeats,
        'non_bit_exact_repeats': non_bit_exact_repeats,
        'non_bit_exact_rank_repeats': non_bit_exact_rank_repeats,
        'max_abs': max_abs if ok_runs else None,
        'max_abs_per_run': max_abs_per_run,
        'max_rel': max_rel if ok_runs else None,
        'max_ulp': max_ulp if ok_runs else None,
        'mismatch_count': len(mismatches),
        'tensor_foreign_detected': tensor_foreign_detected,
        'tensor_probe_failed': tensor_probe_failed,
        'tensor_max_foreign_count': tensor_max_foreign_count,
        'tensor_max_foreign_mem_mib': tensor_max_foreign_mem_mib,
        'strict_complete': strict_complete,
    }


def classify_test(test, test_dir, status):
    meta = _read_json(test_dir / 'meta.json')
    require(meta['status'] == status, f"{test['id']}: manifest and meta status disagree")
    log_procs = parse_gpu_procs_log(test_dir / 'stdout.log')
    exact_mode = requires_bit_exact(test)

    if status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        runs = meta.get('runs') or []
        ok_runs = [rec for rec in runs if rec.get('status') == 'ok' and rec.get('outputs')]
        if ok_runs and 'inputs' in meta:
            expected_inputs = {
                spec['name']: {'expected_sha256': spec['sha256'], 'sha256': spec['sha256'], 'match': True}
                for spec in test['inputs']
            }
            require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")
        partial = _evaluate_completed_runs(test, test_dir, ok_runs, strict_complete=False) if ok_runs else None
        gpu_procs = {
            'foreign_detected': bool(log_procs['foreign_detected'] or (partial and partial['tensor_foreign_detected'])),
            'probe_failed': bool(log_procs['probe_failed'] or (partial and partial['tensor_probe_failed'])),
            'max_foreign_count': max(
                log_procs['max_foreign_count'],
                partial['tensor_max_foreign_count'] if partial else 0,
            ),
            'max_foreign_mem_mib': max(
                log_procs['max_foreign_mem_mib'],
                partial['tensor_max_foreign_mem_mib'] if partial else 0,
            ),
            'log_records': log_procs['log_records'],
            'unparseable_lines': log_procs['unparseable_lines'],
        }
        repeats_ok = len(ok_runs)
        total_rank_repeats = repeats_ok * test['ranks']
        return {
            'status': status,
            'classification': status,
            'repeats_expected': test['repeats'],
            'repeats_ok': repeats_ok,
            'total_rank_repeats': test['repeats'] * test['ranks'],
            'failed_repeats': partial['failed_repeats'] if partial else 0,
            'failed_rank_repeats': partial['failed_rank_repeats'] if partial else 0,
            'non_bit_exact_repeats': partial['non_bit_exact_repeats'] if partial else 0,
            'non_bit_exact_rank_repeats': partial['non_bit_exact_rank_repeats'] if partial else 0,
            'repeat_failure_rate': (partial['failed_repeats'] / repeats_ok) if repeats_ok else None,
            'rank_repeat_failure_rate': (partial['failed_rank_repeats'] / total_rank_repeats) if total_rank_repeats else None,
            'exact_mode': exact_mode,
            'bit_identical': partial['bit_identical'] if partial else False,
            'flaky': partial['flaky'] if partial else False,
            'max_abs': partial['max_abs'] if partial else None,
            'max_abs_per_run': partial['max_abs_per_run'] if partial else [],
            'max_rel': partial['max_rel'] if partial else None,
            'max_ulp': partial['max_ulp'] if partial else None,
            'mismatch_count': partial['mismatch_count'] if partial else 0,
            'gpu_processes': gpu_procs,
        }

    require(status == 'ok', f"{test['id']}: unexpected status {status!r}")
    require(all(meta[k] == test[k] for k in ('launcher', 'ranks')),
            f"{test['id']}: wrong execution geometry")
    expected_inputs = {
        spec['name']: {'expected_sha256': spec['sha256'], 'sha256': spec['sha256'], 'match': True}
        for spec in test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta['runs']
    require(len(runs) <= test['repeats'],
            f"{test['id']}: more runs ({len(runs)}) than requested repeats ({test['repeats']})")
    short = meta.get('repeats') != test['repeats'] or len(runs) < test['repeats']

    ev = _evaluate_completed_runs(test, test_dir, runs, strict_complete=not short)
    require(meta['distinct'] == {k: dict(v) for k, v in ev['counts'].items()},
            f"{test['id']}: distinct output counts disagree with runs")

    gpu_procs = {
        'foreign_detected': bool(log_procs['foreign_detected'] or ev['tensor_foreign_detected']),
        'probe_failed': bool(log_procs['probe_failed'] or ev['tensor_probe_failed']),
        'max_foreign_count': max(log_procs['max_foreign_count'], ev['tensor_max_foreign_count']),
        'max_foreign_mem_mib': max(log_procs['max_foreign_mem_mib'], ev['tensor_max_foreign_mem_mib']),
        'log_records': log_procs['log_records'],
        'unparseable_lines': log_procs['unparseable_lines'],
    }
    total_repeats = len(runs)
    total_rank_repeats = total_repeats * test['ranks']

    if short:
        return {
            'status': 'short_repeats',
            'classification': 'incomplete',
            'repeats_expected': test['repeats'],
            'repeats_ok': total_repeats,
            'total_rank_repeats': test['repeats'] * test['ranks'],
            'failed_repeats': ev['failed_repeats'],
            'failed_rank_repeats': ev['failed_rank_repeats'],
            'non_bit_exact_repeats': ev['non_bit_exact_repeats'],
            'non_bit_exact_rank_repeats': ev['non_bit_exact_rank_repeats'],
            'repeat_failure_rate': (ev['failed_repeats'] / total_repeats) if total_repeats else None,
            'rank_repeat_failure_rate': (ev['failed_rank_repeats'] / total_rank_repeats) if total_rank_repeats else None,
            'exact_mode': exact_mode,
            'bit_identical': ev['bit_identical'],
            'flaky': ev['flaky'],
            'max_abs': ev['max_abs'],
            'max_abs_per_run': ev['max_abs_per_run'],
            'max_rel': ev['max_rel'],
            'max_ulp': ev['max_ulp'],
            'mismatch_count': ev['mismatch_count'],
            'gpu_processes': gpu_procs,
        }

    if ev['failed_rank_repeats'] and ev['flaky']:
        verdict = 'flaky_mismatch'
    elif ev['failed_rank_repeats']:
        verdict = 'value_mismatch'
    elif ev['flaky']:
        verdict = 'flaky'
    else:
        verdict = 'pass'

    return {
        'status': verdict,
        'classification': 'pass' if verdict == 'pass' else ('flaky' if 'flaky' in verdict else 'semantics'),
        'repeats_expected': test['repeats'],
        'repeats_ok': total_repeats,
        'total_rank_repeats': total_rank_repeats,
        'failed_repeats': ev['failed_repeats'],
        'failed_rank_repeats': ev['failed_rank_repeats'],
        'non_bit_exact_repeats': ev['non_bit_exact_repeats'],
        'non_bit_exact_rank_repeats': ev['non_bit_exact_rank_repeats'],
        'repeat_failure_rate': ev['failed_repeats'] / total_repeats,
        'rank_repeat_failure_rate': ev['failed_rank_repeats'] / total_rank_repeats,
        'exact_mode': exact_mode,
        'bit_identical': ev['bit_identical'],
        'flaky': ev['flaky'],
        'max_abs': ev['max_abs'],
        'max_abs_per_run': ev['max_abs_per_run'],
        'max_rel': ev['max_rel'],
        'max_ulp': ev['max_ulp'],
        'mismatch_count': ev['mismatch_count'],
        'gpu_processes': gpu_procs,
    }


def _overlapped_summary(row):
    return {
        'status': row['status'],
        'repeats_expected': row['repeats_expected'],
        'repeats_ok': row['repeats_ok'],
        'total_rank_repeats': row['total_rank_repeats'],
        'failed_repeats': row['failed_repeats'],
        'failed_rank_repeats': row['failed_rank_repeats'],
        'non_bit_exact_repeats': row.get('non_bit_exact_repeats', 0),
        'non_bit_exact_rank_repeats': row.get('non_bit_exact_rank_repeats', 0),
        'repeat_failure_rate': row['repeat_failure_rate'],
        'rank_repeat_failure_rate': row['rank_repeat_failure_rate'],
        'exact_mode': row.get('exact_mode', False),
        'bit_identical': row.get('bit_identical', False),
        'max_abs': row['max_abs'],
        'max_abs_per_run': row['max_abs_per_run'],
        'flaky': row['flaky'],
        'gpu_processes': row.get('gpu_processes'),
    }


def _boundary_failed(row):
    return (
        row['failed_rank_repeats'] > 0
        or row.get('non_bit_exact_rank_repeats', 0) > 0
        or not row.get('bit_identical', False)
    )


def classify_candidate(results, *, pinned_policy=False):
    """Classify the #2391/#2395 overlapped race candidate as confirmed, withdrawn, inconclusive, or inconclusive (environment).

    Default (owner list 67 items 4 and 8): a foreign compute process alone is disclosed, not decisive;
    it stays decisive when any probe failed or any required entry is missing, errored or short.
    `pinned_policy=True` reproduces the judge at request commit 9304c8a64 (any foreign process decides).
    """
    required_ids = (*UPSTREAM_IDS, *RESTORED_IDS, CONTROL_ID)
    reasons = []
    env_reasons = []

    foreign_entries = [
        tid for tid, row in results.items()
        if row.get('gpu_processes', {}).get('foreign_detected')
    ]
    probe_failed_entries = [
        tid for tid, row in results.items()
        if row.get('gpu_processes', {}).get('probe_failed')
    ]
    complete_run = not probe_failed_entries and all(
        tid in results and results[tid]['status'] not in ERROR_STATUSES
        and results[tid]['repeats_ok'] == results[tid]['repeats_expected']
        for tid in required_ids
    )
    foreign_note = None
    if foreign_entries:
        max_fc = max(results[tid]['gpu_processes']['max_foreign_count'] for tid in foreign_entries)
        max_mem = max(results[tid]['gpu_processes']['max_foreign_mem_mib'] for tid in foreign_entries)
        foreign_note = (
            f'foreign GPU compute processes detected on {foreign_entries} '
            f'(max_foreign_count={max_fc}, max_foreign_mem_mib={max_mem} MiB); '
            'GPU pair was not exclusive for the full run'
        )
        if pinned_policy or not complete_run:
            env_reasons.append(foreign_note)
            foreign_note = None
    if probe_failed_entries:
        env_reasons.append(
            f'GPU process exclusivity probe failed on {probe_failed_entries} '
            '(cannot verify absence of foreign compute processes)'
        )

    missing = [tid for tid in required_ids if tid not in results]
    if missing:
        reasons.append(f'missing required test entries: {missing}')

    for tid in required_ids:
        if tid not in results:
            continue
        row = results[tid]
        if row['status'] in ERROR_STATUSES:
            reasons.append(f"{tid} did not complete cleanly ({row['status']})")
            if tid in BOUNDARY_IDS and row.get('repeats_ok', 0) > 0 and row.get('non_bit_exact_repeats', 0) > 0:
                reasons.append(
                    f"{tid} completed {row['repeats_ok']}/{row['repeats_expected']} repeats before {row['status']}: "
                    f"{row['non_bit_exact_repeats']}/{row['repeats_ok']} repeats non-bit-exact "
                    f"(max_abs={row['max_abs']})"
                )
        elif tid != CONTROL_ID and row['repeats_ok'] < MIN_OVERLAPPED_REPEATS:
            reasons.append(
                f"{tid} ran {row['repeats_ok']} repeats (< required {MIN_OVERLAPPED_REPEATS})"
            )

    if CONTROL_ID in results:
        ctrl = results[CONTROL_ID]
        if ctrl['status'] not in ERROR_STATUSES and (
            ctrl['status'] != 'pass' or not ctrl['bit_identical'] or ctrl['flaky']
        ):
            reasons.append(
                f"{CONTROL_ID} control failed (status={ctrl['status']}, bit_identical={ctrl['bit_identical']})"
            )

    for tid in RESTORED_IDS:
        if tid not in results:
            continue
        row = results[tid]
        if row['status'] in ERROR_STATUSES:
            continue
        if tid in BOUNDARY_IDS and _boundary_failed(row):
            reasons.append(
                f"{tid} failed bit-exactness with inter-rank barrier restored "
                f"(status={row['status']}, non_bit_exact_repeats={row.get('non_bit_exact_repeats', 0)}, "
                f"bit_identical={row.get('bit_identical')}, max_abs={row['max_abs']})"
            )
        elif row['status'] != 'pass' or row['failed_rank_repeats'] > 0 or row['flaky']:
            reasons.append(
                f"{tid} failed with inter-rank barrier restored "
                f"(status={row['status']}, failed_rank_repeats={row['failed_rank_repeats']}, max_abs={row['max_abs']})"
            )

    environment_compromised = bool(env_reasons)
    if environment_compromised:
        verdict = 'inconclusive (environment)'
        reasons = env_reasons + reasons
    elif reasons:
        verdict = 'inconclusive'
    else:
        upstream_failed = [
            tid for tid in UPSTREAM_IDS
            if results[tid]['failed_rank_repeats'] > 0
            or (tid in BOUNDARY_IDS and _boundary_failed(results[tid]))
        ]
        upstream_flaky_only = [
            tid for tid in UPSTREAM_IDS
            if tid not in upstream_failed and results[tid]['flaky']
        ]
        if upstream_failed:
            verdict = 'confirmed'
            reasons.append(
                '#1709 observed-failure class supported for the #2391 candidate: '
                'upstream overlapped failures reproduced on '
                + ', '.join(upstream_failed)
                + ' with zero failures (and bit-exact boundary outputs) after restoring the inter-rank barrier '
                'and passing two-phase control'
            )
        elif upstream_flaky_only:
            verdict = 'inconclusive'
            reasons.append(
                'upstream overlapped entries showed run-to-run variance without exceeding gate tolerance on '
                + ', '.join(upstream_flaky_only)
            )
        else:
            verdict = 'withdrawn'
            reasons.append(
                'zero failures, bit-exact boundary outputs, and zero flakiness in both upstream and '
                f'barrier-restored overlapped entries (N >= {MIN_OVERLAPPED_REPEATS} repeats each) '
                'with passing two-phase control'
            )

    if foreign_note:
        reasons.append('disclosed, not decisive (owner list 67 items 4 and 8): ' + foreign_note)

    summary = {
        'verdict': verdict,
        'environment_compromised': environment_compromised,
        'foreign_gpu_process_entries': foreign_entries,
        'gpu_probe_failed_entries': probe_failed_entries,
        'reasons': reasons,
        'min_overlapped_repeats': MIN_OVERLAPPED_REPEATS,
        'upstream': {tid: _overlapped_summary(results[tid]) for tid in UPSTREAM_IDS if tid in results},
        'barrier_restored': {tid: _overlapped_summary(results[tid]) for tid in RESTORED_IDS if tid in results},
    }
    if CONTROL_ID in results:
        ctrl = results[CONTROL_ID]
        summary['control'] = {
            'id': CONTROL_ID,
            'status': ctrl['status'],
            'repeats_expected': ctrl['repeats_expected'],
            'repeats_ok': ctrl['repeats_ok'],
            'bit_identical': ctrl['bit_identical'],
            'flaky': ctrl['flaky'],
            'max_abs': ctrl['max_abs'],
            'gpu_processes': ctrl.get('gpu_processes'),
        }
    return summary


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), 'ks-gemm-rs-004 batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = _check_bundle_envelope(batch, folder, commit)

    results = {}
    for test in batch['tests']:
        results[test['id']] = classify_test(test, folder / test['id'], manifest['tests'][test['id']])

    return {
        'batch_id': batch['batch_id'],
        'supersedes': batch['supersedes'],
        'request_commit': commit,
        'candidate': classify_candidate(results),
        'candidate_pinned': classify_candidate(results, pinned_policy=True),
        'foreign_gpu_process_disclosure': {
            tid: {k: row['gpu_processes'][k] for k in ('foreign_detected', 'max_foreign_count', 'max_foreign_mem_mib')}
            for tid, row in results.items()
        },
        'tests': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    args = parser.parse_args()
    print(json.dumps(judge(args.bundle, args.request_commit), indent=2))


if __name__ == '__main__':
    main()
