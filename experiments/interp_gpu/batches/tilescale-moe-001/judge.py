"""Offline dev-side judge and pure-Python references for `tilescale-moe-001` (Refs #197, K-M.18)."""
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
from interp import compare as interp_compare, gen_inputs, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)
logical_chosen_experts = run.load_entry('harness.py::logical_chosen_experts', HERE)

DEFAULT_BF16_ULP_BOUND = 2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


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


def _pack_i32_tensor(shape, vals_flat):
    return tensorfile.Tensor('int32', tuple(shape), struct.pack(f'<{len(vals_flat)}i', *vals_flat))


def _reference_a2a(test, *, use_mutated=False):
    launch = test['launch']
    ranks = test['ranks']
    max_m = int(launch['max_m'])
    hidden = int(launch['hidden_dim'])
    splits = launch['splits']
    wrong_slot = use_mutated and launch.get('variant') == 'wrong_slot'

    tok_spec = test['inputs'][0]
    tok_tensor = gen_inputs.generate(tok_spec['dtype'], tok_spec['shape'], tok_spec['gen'])
    flat_bits = _decode_input_to_bf16_bits(tok_tensor, launch['input_cast'])

    # Reshape to [rank][row][col]
    send_rows_by_rank = []
    pos = 0
    for _r in range(ranks):
        rows = []
        for _m in range(max_m):
            rows.append(flat_bits[pos:pos + hidden])
            pos += hidden
        send_rows_by_rank.append(rows)

    # Phase 1: slotted recv_buf[tgt][src * max_m + r]
    recv_buf = [[[0] * hidden for _ in range(ranks * max_m)] for _ in range(ranks)]
    for src in range(ranks):
        row_start = 0
        for tgt in range(ranks):
            n_rows = int(splits[src][tgt])
            for r in range(n_rows):
                recv_buf[tgt][src * max_m + r] = list(send_rows_by_rank[src][row_start + r])
            row_start += n_rows

    # Phase 2: compact unpack into output[dst]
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


def _reference_rs(test, *, use_mutated=False):
    launch = test['launch']
    ranks = test['ranks']
    ntok_log = int(launch['ntokens_logical'])
    tok_rep = int(launch['tok_repeat'])
    topk = int(launch['topk'])
    num_experts = int(launch['num_experts'])
    k_dim = int(launch['K'])
    n_log = int(launch['N_logical'])
    col_rep = int(launch['col_repeat'])
    scale = float(launch['input_scale'])
    wrong_expert = use_mutated and launch.get('variant') == 'wrong_expert'

    by_name = {
        s['name']: gen_inputs.generate(s['dtype'], s['shape'], s['gen'])
        for s in test['inputs']
    }
    x_bits = _decode_input_to_bf16_bits(by_name['x_logical'], launch['input_cast'], scale=scale)
    w_bits = _decode_input_to_bf16_bits(by_name['w_logical'], launch['input_cast'], scale=scale)
    x_vals = [_float_from_bf16_bits(b) for b in x_bits]
    w_vals = [_float_from_bf16_bits(b) for b in w_bits]

    def x_at(r, t, s, k):
        return x_vals[(((r * ntok_log + t) * topk + s) * k_dim) + k]

    def w_at(r, e, k, c):
        return w_vals[(((r * num_experts + e) * k_dim + k) * n_log) + c]

    ce = logical_chosen_experts()
    topk_subtotals = [[[0.0] * n_log for _ in range(ntok_log)] for _ in range(ranks)]
    for r in range(ranks):
        for t in range(ntok_log):
            for c in range(n_log):
                slot_sum = 0.0
                for s in range(topk):
                    e = ce[t][s]
                    if wrong_expert:
                        e = (e + 1) % num_experts
                    acc = 0.0
                    for k in range(k_dim):
                        acc += x_at(r, t, s, k) * w_at(r, e, k, c)
                    gemm_bf16 = _float_from_bf16_bits(_bf16_bits_from_float(acc))
                    slot_sum += gemm_bf16
                topk_subtotals[r][t][c] = _float_from_bf16_bits(_bf16_bits_from_float(slot_sum))

    per_rank = {}
    ntok_log_per_rank = ntok_log // ranks
    out_rows = ntok_log_per_rank * tok_rep
    out_cols = n_log * col_rep
    for owner in range(ranks):
        flat_bits = []
        for lt in range(ntok_log_per_rank):
            gt = owner * ntok_log_per_rank + lt
            row_bits = []
            for c in range(n_log):
                reduced = sum(topk_subtotals[r][gt][c] for r in range(ranks))
                b = _bf16_bits_from_float(reduced)
                row_bits.extend([b] * col_rep)
            for _ in range(tok_rep):
                flat_bits.extend(row_bits)
        per_rank[owner] = {'output': _pack_bf16_tensor((out_rows, out_cols), flat_bits)}
    return per_rank


def _exclusive_prefix_scan(splits, major, minor, major_align):
    out = [0] * (major * minor)
    acc = 0
    if major_align <= 1:
        for k in range(major * minor):
            out[k] = acc
            acc += splits[k]
    else:
        for r in range(major):
            for c in range(minor):
                k = r * minor + c
                out[k] = acc
                acc += splits[k]
            aligned = ((acc + major_align - 1) // major_align) * major_align
            acc = max(aligned, major_align)
    return out


def _reference_vdev(test, *, use_mutated=False):
    launch = test['launch']
    ranks = test['ranks']
    ne = int(launch['num_experts_per_rank'])
    nsplits = ranks * ne
    stride = int(launch['token_stride'])
    max_tokens = int(launch['max_tokens'])
    major_align = int(launch['major_align'])
    # For `wrong_splits`, positive reference uses canonical positive splits; mutated uses launch['in_splits'].
    if not use_mutated and launch.get('variant') == 'wrong_splits':
        in_splits = [[1, 2, 0, 1], [2, 0, 1, 1]]
    else:
        in_splits = [[int(v) for v in row] for row in launch['in_splits']]

    send_spec = test['inputs'][0]
    send_tensor = gen_inputs.generate(send_spec['dtype'], send_spec['shape'], send_spec['gen'])
    flat_bits = _decode_input_to_bf16_bits(send_tensor, launch['input_cast'])
    rows_per_rank = send_spec['shape'][1]
    send_rows = []
    pos = 0
    for _r in range(ranks):
        r_rows = []
        for _row in range(rows_per_rank):
            r_rows.append(flat_bits[pos:pos + stride])
            pos += stride
        send_rows.append(r_rows)

    in_offsets = [_exclusive_prefix_scan(in_splits[r], ranks, ne, 1) for r in range(ranks)]
    out_splits = [[0] * nsplits for _ in range(ranks)]
    source_offset = [[0] * nsplits for _ in range(ranks)]
    for rank in range(ranks):
        for idx in range(nsplits):
            peer_off = idx // ne
            peer = (rank + peer_off) % ranks
            e = idx % ne
            dst_offset = e * ranks + rank
            ld_idx = peer * ne + e
            out_splits[peer][dst_offset] = in_splits[rank][ld_idx]
            source_offset[peer][dst_offset] = in_offsets[rank][ld_idx]

    local_split_offset = [
        _exclusive_prefix_scan(out_splits[r], ne, ranks, major_align)
        for r in range(ranks)
    ]

    per_rank = {}
    for rank in range(ranks):
        dst_buf = [[0] * stride for _ in range(max_tokens)]
        for task_id in range(nsplits):
            cnt = out_splits[rank][task_id]
            src_row = source_offset[rank][task_id]
            dst_row = local_split_offset[rank][task_id]
            peer = task_id % ranks
            for j in range(cnt):
                dst_buf[dst_row + j] = list(send_rows[peer][src_row + j])
        flat_dst = [b for row in dst_buf for b in row]
        per_rank[rank] = {
            'recv_data': _pack_bf16_tensor((max_tokens, stride), flat_dst),
            'local_split_offset': _pack_i32_tensor((nsplits,), local_split_offset[rank]),
            'out_splits': _pack_i32_tensor((nsplits,), out_splits[rank]),
        }
    return per_rank


def reference_outputs(test, *, use_mutated=False):
    """Return `{rank: {output_name: Tensor}}` reference for any test in either MoE batch."""
    kernel = test['launch']['kernel']
    if kernel == 'all_to_all_single_2d':
        return _reference_a2a(test, use_mutated=use_mutated)
    if kernel == 'moe_reduce_rs':
        return _reference_rs(test, use_mutated=use_mutated)
    if kernel == 'all_to_all_vdev_2d_offset':
        return _reference_vdev(test, use_mutated=use_mutated)
    raise ValueError(f'unsupported kernel {kernel!r}')


def _load_tensor(test_dir, key, digest, expected_dtype, expected_shape):
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest for {key}')
    tensor = tensorfile.read(test_dir / 'out' / key / (digest + '.tensor'), digest)
    require(
        tensor.dtype == expected_dtype and list(tensor.shape) == expected_shape,
        f'{key} dtype/shape mismatch: got {tensor.dtype}{list(tensor.shape)}',
    )
    return tensor


def check_bundle_envelope(batch, folder, commit):
    folder = Path(folder)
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


def compare_mode_for_test(test):
    """Return comparison mode (`exact` or `bf16-ulp`) for a positive test."""
    kernel = test['launch']['kernel']
    if kernel == 'moe_reduce_rs' and test['launch'].get('input_cast') != 'bf16':
        return 'bf16-ulp'
    return 'exact'


def evaluate_tensor_pair(actual, expected, sentinel, mode, max_bf16_ulp=DEFAULT_BF16_ULP_BOUND):
    """Compare two tensors under `exact` or `bf16-ulp` semantics and return structured metrics."""
    res = interp_compare.compare(actual, expected, sentinel)
    if actual.dtype != 'bf16' or mode == 'exact':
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
    return {**res, 'mode': mode, 'ulp_bound': 0 if mode == 'exact' else int(max_bf16_ulp),
            'ok': ok, 'classification': reason}


def classify_test(batch, test, test_dir, status, *, max_bf16_ulp=DEFAULT_BF16_ULP_BOUND):
    meta = _read_json(test_dir / 'meta.json')
    require(meta['status'] == status, f"{test['id']}: manifest and meta disagree")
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
        all(meta[k] == test[k] for k in ('launcher', 'ranks', 'repeats')),
        f"{test['id']}: wrong execution geometry",
    )
    expected_inputs = {
        s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True}
        for s in test['inputs']
    }
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta['runs']
    require(len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")

    variant = test['launch'].get('variant', 'control')
    is_det_negative = variant in ('wrong_slot', 'wrong_expert', 'wrong_splits')
    is_obs_negative = variant in ('drop_wait', 'drop_peer_wait')
    cmp_mode = compare_mode_for_test(test)

    pos_refs = reference_outputs(test, use_mutated=False)
    mut_refs = reference_outputs(test, use_mutated=True) if is_det_negative else None
    out_specs = {s['name']: s for s in test['outputs']}
    data_names = [name for name in out_specs if name != 'topology']
    all_keys = [f'rank{r}/{name}' for r in range(test['ranks']) for name in out_specs]
    counts = {k: Counter() for k in all_keys}

    pos_mismatches = 0
    mut_mismatches = 0
    tolerance_failures = 0
    max_abs = 0.0
    max_rel = 0.0
    max_ulp = 0
    bit_identical_all = True
    first_tensors = {r: {} for r in range(test['ranks'])}
    eval_cache = {}

    for i, record in enumerate(runs):
        require(
            record['status'] == 'ok'
            and record['exit_code'] == 0
            and record['rank_status'] == ['ok'] * test['ranks']
            and set(record['outputs']) == set(all_keys),
            f"{test['id']}: incomplete repeat {i}",
        )
        for r in range(test['ranks']):
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            if (topo_key, topo_digest) not in eval_cache:
                topo_t = _load_tensor(test_dir, topo_key, topo_digest, 'int32', [4])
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
                if not res['ok']:
                    pos_mismatches += 1
                    if res['classification'] == 'tolerance':
                        tolerance_failures += 1
                if mres is not None and not mres['ok']:
                    mut_mismatches += 1

    require(
        meta['distinct'] == {k: dict(v) for k, v in counts.items()},
        f"{test['id']}: distinct counts disagree with runs",
    )
    flaky = any(len(v) > 1 for v in counts.values())

    if is_det_negative:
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
        if mut_mismatches == 0 and not flaky:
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
            'status': 'unexpected_mismatch',
            'classification': 'flaky' if flaky else 'semantics',
            'passed': False,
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
        if tolerance_failures == pos_mismatches:
            verdict, classification, passed = 'tolerance_mismatch', 'tolerance', False
        else:
            verdict, classification, passed = 'value_mismatch', 'semantics', False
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


def judge(folder, commit, *, max_bf16_ulp=DEFAULT_BF16_ULP_BOUND):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), 'tilescale-moe-001 batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = check_bundle_envelope(batch, folder, commit)
    rows = {}
    for test in batch['tests']:
        row = classify_test(batch, test, folder / test['id'], manifest['tests'][test['id']], max_bf16_ulp=max_bf16_ulp)
        row.pop('_first_tensors', None)
        rows[test['id']] = row
    all_passed = all(row['passed'] for row in rows.values())
    return {
        'batch_id': batch['batch_id'],
        'request_commit': commit,
        'max_bf16_ulp': int(max_bf16_ulp),
        'passed': all_passed,
        'tests': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--request-commit', required=True)
    parser.add_argument('--max-bf16-ulp', type=int, default=DEFAULT_BF16_ULP_BOUND)
    args = parser.parse_args()
    report = judge(args.bundle, args.request_commit, max_bf16_ulp=args.max_bf16_ulp)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
