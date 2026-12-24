"""Offline dev-side judge for Protocol-1 GPU batch `t08-k20-put-scatter-002` (Issues #2621, #2708).

-002 differs from -001 only in the normal-mode reference: it follows the kernel's BF16
rounding order instead of rounding a double sum once (#2708).
"""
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
from gpurun import env, platform_facts, run  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402

runner_request = run.load_entry('runner.py::request', HERE)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _bf16_to_float(bits):
    return struct.unpack('<f', struct.pack('<I', bits << 16))[0]


def _float_to_bf16_bytes(value):
    return gen_inputs.encode_float('bf16', float(value))


def _bf16(value):
    """Nearest BF16 value to `value`, as a float."""
    return _bf16_to_float(struct.unpack('<H', _float_to_bf16_bytes(value))[0])


def staged_bf16_sum(partials):
    """Kernel-order BF16 sum of the four per-rank partials of one output element.

    T08 put-fixed stores each fp32 GEMM partial as BF16 (:259); the intra-node ring_reduce adds
    the two local ranks of a logical node (node = rank // 2) in BF16 (RS :641, :683-691); the
    inter-node ring_reduce adds the two node results in BF16 (RS :847). Two-term adds commute,
    so only this grouping matters.
    """
    p = [_bf16(v) for v in partials]
    return _bf16(_bf16(p[0] + p[1]) + _bf16(p[2] + p[3]))


_REF_CACHE = {}


def reference_outputs(test):
    """Pure-Python BF16 reduce-scatter reference for `sum_r (A_r @ B_r)` split across `ranks`.

    Exact mode (int8 cast) rounds the double sum once, which is exact. Normal mode follows the
    kernel's rounding order (`staged_bf16_sum`, #2708).
    """
    launch = test['launch']
    M, N, K = launch['M'], launch['N'], launch['K']
    ranks = test['ranks']
    cast_int8 = launch['input_cast'] == 'bf16'
    require(cast_int8 or ranks == 4, 'staged BF16 reference assumes 2 logical nodes x 2 local ranks')
    cache_key = (M, N, K, ranks, cast_int8, tuple((s['name'], s['sha256']) for s in test['inputs']))
    if cache_key in _REF_CACHE:
        return _REF_CACHE[cache_key]

    M_per_rank = M // ranks
    K_per_rank = K // ranks
    by_name = {
        spec['name']: gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
        for spec in test['inputs']
    }
    a_t, b_t = by_name['A'], by_name['B']
    if cast_int8:
        a_vals = [float(v) for v in struct.unpack(f'<{ranks * M * K_per_rank}b', a_t.data)]
        b_vals = [float(v) for v in struct.unpack(f'<{ranks * K_per_rank * N}b', b_t.data)]
    else:
        a_raw = struct.unpack(f'<{ranks * M * K_per_rank}H', a_t.data)
        b_raw = struct.unpack(f'<{ranks * K_per_rank * N}H', b_t.data)
        a_vals = [_bf16_to_float(v) for v in a_raw]
        b_vals = [_bf16_to_float(v) for v in b_raw]

    b_cols = []
    for r in range(ranks):
        base = r * K_per_rank * N
        cols = [
            [b_vals[base + k * N + j] for k in range(K_per_rank)]
            for j in range(N)
        ]
        b_cols.append(cols)

    out = {}
    for dst in range(ranks):
        row_start = dst * M_per_rank
        buf = bytearray()
        for local_m in range(M_per_rank):
            m = row_start + local_m
            a_rows = [
                a_vals[(r * M + m) * K_per_rank:(r * M + m + 1) * K_per_rank]
                for r in range(ranks)
            ]
            for j in range(N):
                partials = [sum(map(mul, a_rows[r], b_cols[r][j])) for r in range(ranks)]
                acc = sum(partials) if cast_int8 else staged_bf16_sum(partials)
                buf.extend(_float_to_bf16_bytes(acc))
        out[dst] = tensorfile.Tensor('bf16', (M_per_rank, N), bytes(buf))

    _REF_CACHE[cache_key] = out
    return out


def _load_tensor(test_dir, key, digest, expected_dtype, expected_shape):
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest for {key}')
    tensor = tensorfile.read(test_dir / 'out' / key / (digest + '.tensor'), digest)
    require(
        tensor.dtype == expected_dtype and list(tensor.shape) == expected_shape,
        f'{key} dtype/shape mismatch: got {tensor.dtype}{list(tensor.shape)}',
    )
    return tensor


def _check_bundle_envelope(batch, folder, commit):
    manifest = _read_json(folder / 'manifest.json')
    require(
        (folder / 'DONE').is_file()
        and not (folder / 'TIMEOUT').exists()
        and not manifest['limits_exceeded']
        and manifest['env_mismatch'] == [],
        'incomplete or unavailable bundle',
    )
    require(
        isinstance(commit, str)
        and re.fullmatch('[0-9a-f]{40}', commit)
        and manifest['request_commit'] == commit
        and all(batch[k] == manifest[k] for k in ('protocol', 'mode', 'batch_id'))
        and set(manifest['tests']) == {t['id'] for t in batch['tests']},
        'bundle manifest disagrees with request or commit',
    )
    machine = _read_json(folder / 'env.json')
    require(
        not env.mismatches(batch['requires'], machine)
        and len(machine.get('gpus', [])) >= batch['requires']['gpus']
        and all(machine.get(k) for k in ('driver', 'cuda', 'python', 'os', 'kernel'))
        and machine.get('versions', {}).get('torch'),
        'invalid environment record',
    )
    platform_facts.require_platform(batch, folder)
    return manifest


def classify_test(test, test_dir, status):
    meta = _read_json(test_dir / 'meta.json')
    require(meta['status'] == status, f"{test['id']}: manifest and meta disagree")
    if status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        return {
            'status': status,
            'expected_outcome': test['launch']['expect_outcome'],
            'overall_ok': False,
            'repeats_ok': 0,
        }
    require(status == 'ok', f"{test['id']}: unexpected status {status!r}")
    require(
        all(meta[k] == test[k] for k in ('launcher', 'ranks', 'repeats'))
        and meta.get('logical_nodes') == test['logical_nodes'],
        f"{test['id']}: wrong execution geometry",
    )
    expected_inputs = {
        s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
        for s in test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta['runs']
    ranks = test['ranks']
    require(len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")
    refs = reference_outputs(test)
    out_spec = next(s for s in test['outputs'] if s['name'] == 'output')
    topo_spec = next(s for s in test['outputs'] if s['name'] == 'topology')
    exact_mode = test['launch']['input_cast'] == 'bf16'
    expect_outcome = test['launch']['expect_outcome']
    expected_put_count = 0 if test['launch']['mode'] == 'neg_skip_intra_put' else 2

    counts = {f'rank{r}/{name}': Counter() for r in range(ranks) for name in ('output', 'topology')}
    mismatched_tensors = 0  # failing (repeat, rank) output tensors, not elements
    gate_failing_elements = 0
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    bit_identical_all = True

    for i, record in enumerate(runs):
        require(
            record['status'] == 'ok'
            and record['exit_code'] == 0
            and record['rank_status'] == ['ok'] * ranks
            and set(record['outputs']) == set(counts),
            f"{test['id']}: incomplete repeat {i}",
        )
        for r in range(ranks):
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            topo_t = _load_tensor(test_dir, topo_key, topo_digest, topo_spec['dtype'], topo_spec['shape'])
            topo_vals = struct.unpack('<6i', topo_t.data)
            require(
                topo_vals == (r, ranks, r % 2, 2, 1, expected_put_count),
                f"{test['id']}: unexpected topology on rank {r}: got {topo_vals}, "
                f"expected {(r, ranks, r % 2, 2, 1, expected_put_count)}",
            )

            out_key = f'rank{r}/output'
            out_digest = record['outputs'][out_key]
            counts[out_key][out_digest] += 1
            gpu_t = _load_tensor(test_dir, out_key, out_digest, out_spec['dtype'], out_spec['shape'])
            cmp_res = interp_compare.compare(gpu_t, refs[r], out_spec.get('sentinel'))
            max_abs = max(max_abs, float(cmp_res['max_abs']))
            max_rel = max(max_rel, float(cmp_res['max_rel']))
            max_ulp = max(max_ulp, int(cmp_res['max_ulp']))
            bit_identical_all = bit_identical_all and bool(cmp_res['bit_identical'])
            gate_failing_elements += int(cmp_res['gate'] or 0)
            ok = bool(cmp_res['bit_identical']) if exact_mode else bool(cmp_res['passed'])
            if not ok:
                mismatched_tensors += 1

    require(
        meta['distinct'] == {k: dict(v) for k, v in counts.items()},
        f"{test['id']}: distinct counts disagree with runs",
    )
    flaky = any(len(v) > 1 for v in counts.values())

    if mismatched_tensors and flaky:
        verdict = 'flaky_mismatch'
    elif mismatched_tensors:
        verdict = 'value_mismatch'
    elif flaky:
        verdict = 'flaky'
    else:
        verdict = 'pass'

    if expect_outcome == 'fail':
        overall_ok = verdict == 'value_mismatch'
        classification = 'expected_fail_observed' if overall_ok else 'unexpected_negative_pass'
    else:
        overall_ok = verdict == 'pass'
        classification = 'pass' if overall_ok else ('flaky' if 'flaky' in verdict else 'semantics')

    return {
        'status': verdict,
        'expected_outcome': expect_outcome,
        'classification': classification,
        'overall_ok': overall_ok,
        'repeats_ok': len(runs),
        'exact_mode': exact_mode,
        'bit_identical': bit_identical_all,
        'flaky': flaky,
        'max_abs': max_abs,
        'max_rel': max_rel,
        'max_ulp': max_ulp,
        'mismatched_tensors': mismatched_tensors,
        'gate_failing_elements': gate_failing_elements,
    }


def judge(folder, commit):
    batch = run.load_batch(HERE)
    require(batch == runner_request(), 't08-k20-put-scatter-002 batch.json drifted from runner.py::request()')
    folder = Path(folder)
    manifest = _check_bundle_envelope(batch, folder, commit)

    results = {}
    for test in batch['tests']:
        results[test['id']] = classify_test(test, folder / test['id'], manifest['tests'][test['id']])

    all_ok = all(row['overall_ok'] for row in results.values())
    return {
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'overall': 'pass' if all_ok else 'fail',
        'tests': results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='path to GPU result bundle directory')
    parser.add_argument('--request-commit', required=True, help='40-hex commit SHA pinned by request')
    args = parser.parse_args(argv)
    report = judge(args.bundle, args.request_commit)
    print(json.dumps(report, indent=2))
    return 0 if report['overall'] == 'pass' else 1


if __name__ == '__main__':
    raise SystemExit(main())
