"""Offline dev-side judge for `tilescale-t02-allgather-001` (Refs #2587, K2).

Verifies DL-03 platform facts, A8 (`p2p_native_atomic_supported`), repeat stability,
bit-exact equality against `bench/tilelang/tutorials/T02/intra_node_allgather.py::reference_intra_node_allgather`
for positive tests, and deterministic mismatch (5/5 repeats matching zero-dispatch reference)
for `intra_node_allgather/negative_zero_dispatch`.
"""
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


def _load_t02_reference():
    path = ROOT / 'bench/tilelang/tutorials/T02/intra_node_allgather.py'
    spec = importlib.util.spec_from_file_location('ts_t02_ref', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.reference_intra_node_allgather


reference_intra_node_allgather = _load_t02_reference()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _decode_fp16_bits(tensor, input_cast):
    n = tensorfile.count(tensor.shape)
    if tensor.dtype == 'int8' and input_cast == 'fp16':
        vals = struct.unpack(f'<{n}b', tensor.data)
        return [struct.unpack('<H', struct.pack('<e', float(v)))[0] for v in vals]
    if tensor.dtype == 'fp16':
        return list(struct.unpack(f'<{n}H', tensor.data))
    raise ValueError(f'unsupported input dtype {tensor.dtype!r} with cast {input_cast!r}')


def _pack_fp16_bits(shape, bits_flat):
    return tensorfile.Tensor('fp16', tuple(shape), struct.pack(f'<{len(bits_flat)}H', *bits_flat))


def _pack_i32(shape, vals_flat):
    return tensorfile.Tensor('int32', tuple(shape), struct.pack(f'<{len(vals_flat)}i', *vals_flat))


def reference_outputs(test, *, use_mutated=False):
    launch = test['launch']
    ranks = test['ranks']
    m_per_rank = int(launch['m_per_rank'])
    n_cols = int(launch['n'])
    signal_target = int(launch['signal_target'])
    is_zero_disp = use_mutated and launch.get('variant') == 'zero_dispatch'

    in_spec = test['inputs'][0]
    in_tensor = gen_inputs.generate(in_spec['dtype'], in_spec['shape'], in_spec['gen'])
    flat_bits = _decode_fp16_bits(in_tensor, launch['input_cast'])

    local_slices = []
    pos = 0
    for _r in range(ranks):
        rows = []
        for _m in range(m_per_rank):
            rows.append(flat_bits[pos:pos + n_cols])
            pos += n_cols
        local_slices.append(rows)

    dispatch_blocks = 0 if is_zero_disp else (ranks - 1)
    ref = reference_intra_node_allgather(local_slices, dispatch_block_num=dispatch_blocks, signal_target=signal_target)
    per_rank = {}
    for r in range(ranks):
        # GPU harness zero-initializes ag_buffer before staging local slice, so unpushed rows are 0x0000.
        ag_flat = [0 if b == -1 else b for row in ref['ag_buffers'][r] for b in row]
        per_rank[r] = {
            'ag_buffer': _pack_fp16_bits((ranks * m_per_rank, n_cols), ag_flat),
            'signal_buffer': _pack_i32((ranks,), ref['signals'][r]),
        }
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
    is_det_negative = variant == 'zero_dispatch'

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
            record['status'] == 'ok'
            and record['exit_code'] == 0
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
                ck = (key, digest)
                if ck not in eval_cache:
                    gpu_t = _load_tensor(test_dir, key, digest, spec['dtype'], spec['shape'])
                    res = interp_compare.compare(gpu_t, pos_refs[r][name], spec.get('sentinel'))
                    mres = (
                        interp_compare.compare(gpu_t, mut_refs[r][name], spec.get('sentinel'))
                        if mut_refs is not None else None
                    )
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
        'status': verdict,
        'classification': cls,
        'passed': passed,
        'flaky': flaky,
        'bit_identical': bit_identical_all,
        'repeats': repeats,
        'repeats_ok': repeats - pos_mismatches,
        'pos_mismatches': pos_mismatches,
        'mut_mismatches': mut_mismatches,
        'distinct_digests': {k: len(counts[k]) for k in all_keys},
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


def main(argv=None):
    ap = argparse.ArgumentParser(description='Judge a tilescale-t02-allgather-001 GPU result bundle.')
    ap.add_argument('bundle', help='Path to the result bundle directory.')
    ap.add_argument('--request-commit', required=True, help='40-hex commit SHA requested.')
    args = ap.parse_args(argv)
    report = judge(args.bundle, args.request_commit)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
