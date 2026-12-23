"""Offline dev-side judge for `tilescale-t04-all2all-001` (Refs #2587, K6)."""
import argparse
from collections import Counter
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
from interp import compare as interp_compare, gen_inputs, tensorfile

harness_request = run.load_entry('harness.py::request', HERE)


def _load_t04_reference():
    path = ROOT / 'bench/tilelang/tutorials/T04/deepseek_infer_all2all.py'
    spec = importlib.util.spec_from_file_location('ts_t04_ref', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.reference_dispatch_combine


reference_dispatch_combine = _load_t04_reference()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _bf16_bits_from_float(x):
    return int.from_bytes(gen_inputs.encode_float('bf16', float(x)), 'little')


def _decode_bf16_bits(tensor, input_cast):
    n = tensorfile.count(tensor.shape)
    if tensor.dtype == 'int8' and input_cast == 'bf16':
        vals = struct.unpack(f'<{n}b', tensor.data)
        return [_bf16_bits_from_float(float(v)) for v in vals]
    if tensor.dtype == 'bf16':
        return list(struct.unpack(f'<{n}H', tensor.data))
    raise ValueError(f'unsupported input dtype {tensor.dtype!r} with cast {input_cast!r}')


def _pack_bf16(shape, bits_flat):
    return tensorfile.Tensor('bf16', tuple(shape), struct.pack(f'<{len(bits_flat)}H', *bits_flat))


def _pack_i32(shape, vals_flat):
    return tensorfile.Tensor('int32', tuple(shape), struct.pack(f'<{len(vals_flat)}i', *vals_flat))


def _dispatch_raw_buffers(scattered_inputs_by_rank, expert_splits_by_rank, max_m, hidden):
    world_size = len(scattered_inputs_by_rank)
    num_tot_experts = len(expert_splits_by_rank[0])
    epr = num_tot_experts // world_size
    splits_stride = num_tot_experts + world_size
    data_bank_rows = world_size * max_m
    dispatch_buf = [[[0] * hidden for _ in range(data_bank_rows)] for _ in range(world_size)]
    dispatch_splits = [[0] * splits_stride for _ in range(world_size)]
    for rank in range(world_size):
        acc = 0
        cs = [0]
        for x in expert_splits_by_rank[rank]:
            acc += int(x)
            cs.append(acc)
        for pid in range(world_size):
            exp_st = pid * epr
            exp_ed = exp_st + epr
            m_st, m_ed = cs[exp_st], cs[exp_ed]
            nrows = m_ed - m_st
            d_base = rank * (epr + 1)
            for e in range(epr):
                dispatch_splits[pid][d_base + e] = cs[exp_st + e + 1] - cs[exp_st + e]
            dispatch_splits[pid][d_base + epr] = m_st
            for row in range(nrows):
                dispatch_buf[pid][rank * max_m + row] = list(scattered_inputs_by_rank[rank][m_st + row])
    return dispatch_splits, dispatch_buf


def reference_outputs(test, *, use_mutated=False):
    launch = test['launch']
    ranks = test['ranks']
    hidden = int(launch['hidden'])
    max_m = int(launch['max_m'])
    num_tot_experts = int(launch['num_tot_experts'])
    act_pos = int(launch['act_pos'])
    data_bank_rows = ranks * max_m
    in_by_name = {s['name']: s for s in test['inputs']}
    tok_spec = in_by_name['tokens']
    tok_tensor = gen_inputs.generate(tok_spec['dtype'], tok_spec['shape'], tok_spec['gen'])
    flat_bits = _decode_bf16_bits(tok_tensor, launch['input_cast'])

    if 'exp_indices' in in_by_name:
        m_rows = int(launch['m'])
        topk = int(launch['topk'])
        n_local = m_rows * topk
        exp_spec = in_by_name['exp_indices']
        exp_tensor = gen_inputs.generate(exp_spec['dtype'], exp_spec['shape'], exp_spec['gen'])
        exp_all = list(struct.unpack(f'<{ranks * n_local}i', exp_tensor.data))
        scattered = []
        splits = []
        pos = 0
        for r in range(ranks):
            tok_rows = []
            for _m in range(m_rows):
                tok_rows.append(flat_bits[pos:pos + hidden])
                pos += hidden
            exp_r = exp_all[r * n_local : (r + 1) * n_local]
            order = sorted(range(n_local), key=lambda idx: exp_r[idx])
            scattered.append([tok_rows[idx // topk] for idx in order])
            cnts = [0] * num_tot_experts
            for e in exp_r:
                cnts[e] += 1
            splits.append(cnts)
    else:
        splits = launch['splits'] if (use_mutated or launch.get('variant') != 'wrong_splits') else launch['reference_splits']
        n_local = tok_spec['shape'][1]
        scattered = []
        pos = 0
        for _r in range(ranks):
            rows = []
            for _m in range(n_local):
                rows.append(flat_bits[pos:pos + hidden])
                pos += hidden
            scattered.append(rows)

    ref = reference_dispatch_combine(scattered, splits, max_m=max_m, hidden=hidden, act_pos=act_pos)
    raw_splits, raw_buf = _dispatch_raw_buffers(scattered, splits, max_m=max_m, hidden=hidden)
    out_names = {s['name'] for s in test['outputs']}
    per_rank = {}
    for r in range(ranks):
        disp_rows = ref['dispatched'][r]
        n_disp = len(disp_rows)
        padded = [list(row) for row in disp_rows] + [[0] * hidden for _ in range(data_bank_rows - n_disp)]
        disp_flat = [b for row in padded for b in row]
        comb_flat = [b for row in ref['combined'][r] for b in row]
        entry = {
            'dispatched': _pack_bf16((data_bank_rows, hidden), disp_flat),
            'dispatched_count': _pack_i32((1,), [n_disp]),
            'combined': _pack_bf16((n_local, hidden), comb_flat),
            'signals': _pack_i32((2 * ranks,), ref['signals'][r]),
        }
        if 'dispatch_splits' in out_names:
            entry['dispatch_splits'] = _pack_i32((num_tot_experts + ranks,), raw_splits[r])
        if 'dispatch_buf' in out_names:
            raw_flat = [b for row in raw_buf[r] for b in row]
            entry['dispatch_buf'] = _pack_bf16((data_bank_rows, hidden), raw_flat)
        per_rank[r] = entry
    return per_rank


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


def classify_test(batch, test, test_dir, status):
    meta = _read_json(test_dir / 'meta.json')
    require(meta['status'] == status, f"{test['id']}: manifest and meta disagree")
    if status in ('compile_error', 'runtime_error', 'timeout', 'skipped_env', 'input_mismatch'):
        return {'status': status, 'classification': status, 'passed': False, 'repeats_ok': 0}
    require(status == 'ok', f"{test['id']}: unexpected status {status!r}")

    a8_failures = platform_facts.a8_link_failures(batch, test, meta)
    if a8_failures:
        return {'status': 'a8_violation', 'classification': 'a8_violation', 'passed': False, 'a8_failures': a8_failures, 'repeats_ok': 0}

    require(all(meta[k] == test[k] for k in ('launcher', 'ranks', 'repeats')), f"{test['id']}: wrong execution geometry")
    expected_inputs = {s['name']: {'expected_sha256': s['sha256'], 'sha256': s['sha256'], 'match': True} for s in test['inputs']}
    require(meta.get('inputs') == expected_inputs, f"{test['id']}: input digest mismatch")

    runs = meta['runs']
    require(len(runs) == test['repeats'], f"{test['id']}: wrong repeat count")

    variant = test['launch'].get('variant', 'control')
    is_det_negative = variant == 'wrong_splits'
    pos_refs = reference_outputs(test, use_mutated=False)
    mut_refs = reference_outputs(test, use_mutated=True) if is_det_negative else None
    out_specs = {s['name']: s for s in test['outputs']}
    data_names = [name for name in out_specs if name != 'topology']
    all_keys = [f'rank{r}/{name}' for r in range(test['ranks']) for name in out_specs]
    counts = {k: Counter() for k in all_keys}

    pos_mismatches = 0
    mut_mismatches = 0
    bit_identical_all = True
    eval_cache = {}

    for i, record in enumerate(runs):
        require(
            record['status'] == 'ok' and record['exit_code'] == 0
            and record['rank_status'] == ['ok'] * test['ranks']
            and set(record['outputs']) == set(all_keys),
            f"{test['id']}: incomplete repeat {i}",
        )
        run_pos_ok = True
        run_mut_ok = True
        for r in range(test['ranks']):
            topo_key = f'rank{r}/topology'
            topo_digest = record['outputs'][topo_key]
            counts[topo_key][topo_digest] += 1
            if (topo_key, topo_digest) not in eval_cache:
                topo_t = _load_tensor(test_dir, topo_key, topo_digest, 'int32', [4])
                topo_vals = struct.unpack('<4i', topo_t.data)
                require(topo_vals[0] == r and topo_vals[1] == test['ranks'], f"{test['id']}: unexpected topology on rank {r}: {topo_vals}")
                eval_cache[(topo_key, topo_digest)] = True
            for name in data_names:
                spec = out_specs[name]
                key = f'rank{r}/{name}'
                digest = record['outputs'][key]
                counts[key][digest] += 1
                ck = (key, digest)
                if ck not in eval_cache:
                    gpu_t = _load_tensor(test_dir, key, digest, spec['dtype'], spec['shape'])
                    res = interp_compare.compare(gpu_t, pos_refs[r][name], spec.get('sentinel'))
                    mres = interp_compare.compare(gpu_t, mut_refs[r][name], spec.get('sentinel')) if mut_refs is not None else None
                    eval_cache[ck] = (res, mres)
                res, mres = eval_cache[ck]
                if not res['bit_identical']:
                    run_pos_ok = False
                    bit_identical_all = False
                if mres is not None and not mres['bit_identical']:
                    run_mut_ok = False
        if not run_pos_ok:
            pos_mismatches += 1
        if mut_refs is not None and not run_mut_ok:
            mut_mismatches += 1

    flaky = any(len(counts[k]) > 1 for k in all_keys)
    repeats = test['repeats']
    if is_det_negative:
        if flaky:
            verdict, cls, passed = 'flaky_mismatch', 'flaky', False
        elif pos_mismatches == repeats and mut_mismatches == 0:
            verdict, cls, passed = 'expected_mismatch', 'expected_negative_mismatch', True
        elif pos_mismatches == 0:
            verdict, cls, passed = 'unexpected_match', 'invalid_negative_control', False
        else:
            verdict, cls, passed = 'mismatch', 'semantics', False
    else:
        if flaky:
            verdict, cls, passed = 'flaky', 'flaky', False
        elif pos_mismatches == 0:
            verdict, cls, passed = 'pass', 'pass', True
        else:
            verdict, cls, passed = 'mismatch', 'semantics', False

    return {
        'status': verdict, 'classification': cls, 'passed': passed, 'flaky': flaky,
        'bit_identical': bit_identical_all, 'repeats': repeats,
        'repeats_ok': repeats - pos_mismatches, 'pos_mismatches': pos_mismatches,
        'mut_mismatches': mut_mismatches, 'distinct_digests': {k: len(counts[k]) for k in all_keys},
    }


def _compare_triton_t04_normal(ts_folder, triton_folder):
    ts_id = 'deepseek_infer_all2all/xfe_t04_fixed_normal'
    tr_id = 't04/fixed/normal'
    ts_meta = _read_json(Path(ts_folder) / ts_id / 'meta.json')
    tr_meta = _read_json(Path(triton_folder) / tr_id / 'meta.json')
    require(ts_meta['status'] == 'ok' and tr_meta['status'] == 'ok', f'xfe pair not ok: {ts_id} vs {tr_id}')
    require(len(ts_meta['runs']) >= 1 and len(tr_meta['runs']) >= 1, 'xfe pair has empty runs')
    ts_run = ts_meta['runs'][0]['outputs']
    tr_run = tr_meta['runs'][0]['outputs']
    specs = (
        ('dispatch_splits', 'int32', [10]),
        ('dispatch_buf', 'bf16', [32, 128]),
        ('combined', 'bf16', [16, 128]),
    )
    per_rank = {}
    all_match = True
    for r in (0, 1):
        rank_res = {}
        for name, dtype, shape in specs:
            ts_t = _load_tensor(Path(ts_folder) / ts_id, f'rank{r}/{name}', ts_run[f'rank{r}/{name}'], dtype, shape)
            tr_t = _load_tensor(Path(triton_folder) / tr_id, f'rank{r}/{name}', tr_run[f'rank{r}/{name}'], dtype, shape)
            eq = ts_t.data == tr_t.data
            rank_res[name] = {'bit_identical': eq}
            if not eq:
                all_match = False
        per_rank[f'rank{r}'] = rank_res
    return {
        'tilescale_test': ts_id,
        'triton_test': tr_id,
        'bit_identical': all_match,
        'passed': all_match,
        'ranks': per_rank,
    }


def judge(folder, commit, *, triton_bundle=None):
    batch = run.load_batch(HERE)
    require(batch == harness_request(), f'{HERE.name} batch.json drifted from harness.py::request()')
    folder = Path(folder)
    manifest = check_bundle_envelope(batch, folder, commit)
    rows = {test['id']: classify_test(batch, test, folder / test['id'], manifest['tests'][test['id']]) for test in batch['tests']}
    passed = all(r['passed'] for r in rows.values())
    out = {'batch_id': batch['batch_id'], 'request_commit': commit, 'passed': passed, 'tests': rows}
    if triton_bundle is not None:
        xfe = _compare_triton_t04_normal(folder, triton_bundle)
        out['cross_frontend'] = {'t04_fixed_normal': xfe}
        out['passed'] = bool(passed and xfe['passed'])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Judge a tilescale-t04-all2all-001 GPU result bundle.')
    ap.add_argument('bundle', help='Path to the result bundle directory.')
    ap.add_argument('--request-commit', required=True, help='40-hex commit SHA requested.')
    ap.add_argument('--triton-bundle', default=None, help='Optional tutorials-repaired-001 bundle for Rule 10.6 cross-front-end comparison.')
    args = ap.parse_args(argv)
    report = judge(args.bundle, args.request_commit, triton_bundle=args.triton_bundle)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
