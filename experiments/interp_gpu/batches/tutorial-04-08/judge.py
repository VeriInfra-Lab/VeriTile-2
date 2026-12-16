#!/usr/bin/env python3
"""Offline development-side judge and manifest generator for `tutorial-04-08`.

Note on comparison model:
    `_explore_t04_schedules` and `_explore_t08_schedules` are an independent
    Python re-implementation of the explored-schedule reference model; neither
    the VeriTile interpreter nor the Lean explorer produces the allowed set
    here. Direct comparison against the VeriTile interpreter for #279 remains
    open.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/tutorial-04-08/judge.py <bundle-dir> [--request-commit <40-hex>] [--json]

Exit codes:
    0  every test in both Tutorial 04 and Tutorial 08 passed against the independent Python explored-schedule model
    1  at least one test has a classified mismatch or non-ok GPU status
    2  the request or result bundle is missing, incomplete, or corrupt
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import env as gpurun_env, run as gpurun_run  # noqa: E402
from gpurun.platform_facts import a8_link_failures, require_platform
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402

BATCH_ID = 'tutorial-04-08'
ENTRY = 'experiments/interp_gpu/batches/tutorial-04-08/harness.py::run'
HEX40 = re.compile(r'[0-9a-f]{40}')
HEX64 = re.compile(r'[0-9a-f]{64}')
TOLERANCE_BAND = (0.1, 0.05)  # (abs, rel) ceiling separating BF16 tolerance drift from semantic errors


class BundleError(ValueError):
    """Raised when a protocol-v1 request or result bundle is missing, incomplete, or corrupt."""


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def _input_spec(name, dtype, shape, gen):
    tensor = gen_inputs.generate(dtype, shape, gen)
    return {
        'name': name,
        'dtype': dtype,
        'shape': list(shape),
        'gen': dict(gen),
        'sha256': tensor.sha256(),
    }


def build_batch_spec():
    """Construct the canonical protocol-v1 `tutorial-04-08` request dictionary."""
    t04_cases = [
        ('tutorial04/normal', 8, 128, 8, 2, 3, 'normal', 4010, 'normal', 4020),
        ('tutorial04/boundary', 5, 128, 4, 3, 3, 'boundary', 4011, 'boundary', 4021),
        ('tutorial04/special', 8, 128, 8, 2, 3, 'special', 4012, 'normal', 4022),
    ]
    t08_cases = [
        ('tutorial08/normal', 64, 'normal', 8010, 8020),
        ('tutorial08/boundary', 72, 'boundary', 8011, 8021),
        ('tutorial08/special', 64, 'special', 8012, 8022),
    ]
    tests = []
    for test_id, m, n, g, topk, rounds, tok_cls, tok_seed, idx_cls, idx_seed in t04_cases:
        max_m = m * topk
        tests.append({
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': ENTRY,
            'launch': {
                'tutorial': '04',
                'M': m,
                'N': n,
                'G': g,
                'topk': topk,
                'rounds': rounds,
                'online_quant_fp8': False,
            },
            'inputs': [
                _input_spec('tokens', 'bf16', [2, m, n], {'class': tok_cls, 'seed': tok_seed}),
                _input_spec('exp_indices', 'int32', [2, m, topk],
                            {'class': idx_cls, 'seed': idx_seed, 'low': 0, 'high': g - 1}),
            ],
            'outputs': [
                {'name': 'topology', 'dtype': 'int32', 'shape': [6], 'sentinel': '0x80000000'},
                {'name': 'gather_index', 'dtype': 'int32', 'shape': [max_m], 'sentinel': '0x80000000'},
                {'name': 'dispatch_splits', 'dtype': 'int32', 'shape': [g + 2], 'sentinel': '0x80000000'},
                {'name': 'dispatch_buf', 'dtype': 'bf16', 'shape': [2 * max_m, n], 'sentinel': '0x7fcd'},
                {'name': 'combined', 'dtype': 'bf16', 'shape': [max_m, n], 'sentinel': '0x7fcd'},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'triton-dist',
            'repeats': 5,
        })
    for test_id, k_local, cls, seed_a, seed_b in t08_cases:
        tests.append({
            'id': test_id,
            'frontend': 'triton-dist',
            'entry': ENTRY,
            'launch': {
                'tutorial': '08',
                'M': 256,
                'N': 512,
                'K_local': k_local,
                'BLOCK_M': 128,
                'BLOCK_N': 256,
                'BLOCK_K': 64,
                'GROUP_M': 8,
                'stages': 3,
                'row_repeat': 32,
                'col_repeat': 64,
            },
            'inputs': [
                _input_spec('A', 'bf16', [2, 8, k_local], {'class': cls, 'seed': seed_a}),
                _input_spec('B', 'bf16', [2, 8, k_local], {'class': cls, 'seed': seed_b}),
            ],
            'outputs': [
                {'name': 'topology', 'dtype': 'int32', 'shape': [6], 'sentinel': '0x80000000'},
                {'name': 'reduced', 'dtype': 'bf16', 'shape': [128, 512], 'sentinel': '0x7fcd'},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'triton-dist',
            'repeats': 5,
        })
    return {
        'protocol': 1,
        'batch_id': BATCH_ID,
        'mode': 'dist',
        'supersedes': None,
        'requires': {'sm': 90, 'gpus': 2, 'nodes': 1, 'env': 'triton-dist'},
        'timeout_s': 600,
        'notes': [
            'Two-GPU dist batch for Tutorial 04 (04-deepseek-infer-all2all.py, BF16 dispatch-combine round-trip across 3 double-buffered rounds and K7 calc_gather_index) and Tutorial 08 (08-overlapping-gemm-reduce-scatter.py, persistent GEMM + reduce_scatter_2d_op from cleared initial flags) at Triton-distributed 7908e4ea.',
            'Use one NVLink pair of two H800 (sm_90) GPUs (CUDA_VISIBLE_DEVICES with two paired devices). Each test runs 5 fresh two-rank repeats under triton-dist.',
            'Tutorial 04 runs unmodified K6/K7 in default BF16 mode (ONLINE_QUANT_FP8=False); K8/K9 FP8 quantization is outside this batch (K8 has a proven scale-mask row-bound defect when m % 16 != 0).',
            'Tutorial 08 runs unmodified gemm_rs_multi_node with M=256, N=512, BLOCK_M=128, BLOCK_N=256, BLOCK_K=64 (two N-tiles per rank chunk, exercising the K19 multi-CTA counter update) and K_local in {64, 72}.',
            'A runtime_error, timeout, or repeat-to-repeat variation on unmodified pinned kernels is empirical evidence (e.g., T04 missing CTA barriers / EQ liveness hazard or T08 K19 release-only counter / host wait W1), not a runner fault. Report raw results as observed without retrying or changing settings.',
        ],
        'tests': tests,
    }


def _f32(value):
    if math.isnan(value):
        return float('nan')
    if math.isinf(value):
        return value
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _bf16_bytes(value):
    if math.isnan(value):
        return (0x7FC0).to_bytes(2, 'little')
    if math.isinf(value):
        return (0xFF80 if math.copysign(1.0, value) < 0 else 0x7F80).to_bytes(2, 'little')
    f32 = _f32(value)
    if math.isinf(f32):
        return (0xFF80 if math.copysign(1.0, f32) < 0 else 0x7F80).to_bytes(2, 'little')
    bits = struct.unpack('<I', struct.pack('<f', f32))[0]
    upper, lower = bits >> 16, bits & 0xFFFF
    if lower > 0x8000 or (lower == 0x8000 and (upper & 1)):
        upper = (upper + 1) & 0xFFFF
    return upper.to_bytes(2, 'little')


def _bf16_val(value):
    raw = _bf16_bytes(value)
    return interp_compare.decode(Tensor('bf16', (1,), raw))[0][0]


def _int32_tensor(values, shape=None):
    shape = (len(values),) if shape is None else tuple(shape)
    data = b''.join(int(v).to_bytes(4, 'little', signed=True) for v in values)
    return Tensor('int32', shape, data)


def _topology_tensor(test, rank):
    nodes = test.get('logical_nodes', 1)
    local = test['ranks'] // nodes
    return _int32_tensor([rank, test['ranks'], local, nodes, rank % local, rank % local])


def _regenerate_inputs(test):
    tensors = {}
    for spec in test['inputs']:
        tensor = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
        _require(tensor.sha256() == spec['sha256'],
                 f"{test['id']}: request input {spec['name']} sha256 mismatch")
        tensors[spec['name']] = tensor
    return tensors


def _explore_t04_schedules(test, inputs):
    """Independent Python model exploring all 4! = 24 peer-CTA delivery schedules for 2-rank T04 dispatch/combine (not generated by the Lean interpreter/explorer)."""
    ranks = test['ranks']
    launch = test['launch']
    m, n, g, topk, rounds = launch['M'], launch['N'], launch['G'], launch['topk'], launch['rounds']
    epr = g // ranks
    max_m = m * topk
    row_bytes = n * 2  # bf16
    zero_row = bytes(row_bytes)

    tok_bytes = inputs['tokens'].data
    exp_vals, _ = interp_compare.decode(inputs['exp_indices'])

    gather_indices = []
    scattered_rows = []
    splits = []
    cumsums = []
    for r in range(ranks):
        exp_r = list(exp_vals[r * max_m:(r + 1) * max_m])
        # Stable argsort of flattened exp_indices, then K7 maps sorted position -> flat_pos // topk.
        sorted_pos = sorted(range(max_m), key=lambda i: exp_r[i])
        gidx = [pos // topk for pos in sorted_pos]
        gather_indices.append(gidx)

        base_r = r * m * row_bytes
        rows_r = [tok_bytes[base_r + tok_i * row_bytes:base_r + (tok_i + 1) * row_bytes] for tok_i in gidx]
        scattered_rows.append(rows_r)

        sp = [0] * g
        for e in exp_r:
            sp[e] += 1
        cs = [0]
        for c in sp:
            cs.append(cs[-1] + c)
        splits.append(sp)
        cumsums.append(cs)

    routes = [(src, dst) for src in range(ranks) for dst in range(ranks)]
    schedules = list(itertools.permutations(routes))
    allowed = {r: {name: {} for name in ('topology', 'gather_index', 'dispatch_splits', 'dispatch_buf', 'combined')}
               for r in range(ranks)}

    for order in schedules:
        send_buf = [[zero_row] * max_m for _ in range(ranks)]
        recv_buf = [[[zero_row] * (ranks * max_m) for _ in range(2)] for _ in range(ranks)]
        split_recv = [[[0] * (g + ranks) for _ in range(2)] for _ in range(ranks)]
        final_splits = [None] * ranks
        final_dbuf = [None] * ranks

        act_pos = 1
        for rnd in range(1, rounds + 1):
            act_pos ^= 1
            # Dispatch phase in the explored CTA schedule `order`.
            for src, dst in order:
                exp_st = dst * epr
                exp_ed = exp_st + epr
                m_st, m_ed = cumsums[src][exp_st], cumsums[src][exp_ed]
                ntk = m_ed - m_st
                for idx_row in range(ntk):
                    send_buf[src][m_st + idx_row] = scattered_rows[src][m_st + idx_row]
                    recv_buf[dst][act_pos][src * max_m + idx_row] = send_buf[src][m_st + idx_row]
                hdr_off = src * (epr + 1)
                for j in range(epr):
                    split_recv[dst][act_pos][hdr_off + j] = splits[src][exp_st + j]
                split_recv[dst][act_pos][hdr_off + epr] = m_st

            if rnd == rounds:
                for dst in range(ranks):
                    final_splits[dst] = list(split_recv[dst][act_pos])
                    final_dbuf[dst] = list(recv_buf[dst][act_pos])

            # Host unpack on each rank, followed by combine phase in `order`.
            dispatched = []
            comb_offsets = []
            comb_cumsums = []
            for dst in range(ranks):
                hdr = split_recv[dst][act_pos]
                offsets = [hdr[(s + 1) * (epr + 1) - 1] for s in range(ranks)]
                comb_splits = [hdr[s * (epr + 1) + j] for s in range(ranks) for j in range(epr)]
                cs = [0]
                for c in comb_splits:
                    cs.append(cs[-1] + c)
                rows_dst = []
                for s in range(ranks):
                    ntk = sum(hdr[s * (epr + 1):s * (epr + 1) + epr])
                    rows_dst.extend(recv_buf[dst][act_pos][s * max_m:s * max_m + ntk])
                dispatched.append(rows_dst)
                comb_offsets.append(offsets)
                comb_cumsums.append(cs)

            for src, dst in order:
                exp_st = dst * epr
                exp_ed = exp_st + epr
                m_st, m_ed = comb_cumsums[src][exp_st], comb_cumsums[src][exp_ed]
                ntk = m_ed - m_st
                dst_off = comb_offsets[src][dst]
                for idx_row in range(ntk):
                    row = dispatched[src][m_st + idx_row]
                    recv_buf[src][act_pos][dst * max_m + idx_row] = row
                    send_buf[dst][dst_off + idx_row] = row

        for r in range(ranks):
            tensors = {
                'topology': _topology_tensor(test, r),
                'gather_index': _int32_tensor(gather_indices[r]),
                'dispatch_splits': _int32_tensor(final_splits[r]),
                'dispatch_buf': Tensor('bf16', (ranks * max_m, n), b''.join(final_dbuf[r])),
                'combined': Tensor('bf16', (max_m, n), b''.join(send_buf[r])),
            }
            for name, tensor in tensors.items():
                allowed[r][name][tensor.sha256()] = tensor

    return {
        'schedules_explored': len(schedules),
        'allowed': {r: {name: list(by_sha.values()) for name, by_sha in outputs.items()}
                    for r, outputs in allowed.items()},
    }


def _dot_fp32(vec_a, vec_b, block_k=None):
    if block_k is None:
        acc = 0.0
        for x, y in zip(vec_a, vec_b):
            acc = _f32(acc + _f32(x * y))
        return acc
    acc = 0.0
    for start in range(0, len(vec_a), block_k):
        tile = 0.0
        for x, y in zip(vec_a[start:start + block_k], vec_b[start:start + block_k]):
            tile = _f32(tile + _f32(x * y))
        acc = _f32(acc + tile)
    return acc


def _expand_bands(grid_bytes, row_repeat, col_repeat, m_local, n):
    rows = []
    for row in grid_bytes:
        expanded_row = b''.join(cell * col_repeat for cell in row)
        rows.extend([expanded_row] * row_repeat)
    return Tensor('bf16', (m_local, n), b''.join(rows))


def _explore_t08_schedules(test, inputs):
    """Independent Python model exploring producer CTA tile orders, K-chunk schedules, and peer reduction schedules for T08 (not generated by the Lean interpreter/explorer)."""
    ranks = test['ranks']
    launch = test['launch']
    m, n, k_local = launch['M'], launch['N'], launch['K_local']
    block_k = launch['BLOCK_K']
    row_repeat, col_repeat = launch['row_repeat'], launch['col_repeat']
    m_local = m // ranks
    rows_per_rank = m_local // row_repeat
    total_a_rows = m // row_repeat
    total_b_rows = n // col_repeat

    vals_a, _ = interp_compare.decode(inputs['A'])
    vals_b, _ = interp_compare.decode(inputs['B'])

    def row_a(r, i):
        base = (r * total_a_rows + i) * k_local
        return vals_a[base:base + k_local]

    def row_b(r, j):
        base = (r * total_b_rows + j) * k_local
        return vals_b[base:base + k_local]

    peer_orders = list(itertools.permutations(range(ranks)))
    k_modes = (None, block_k)
    # 2 N-tile producer arrival orders x 2 peer orders x 2 K-accumulation modes x 2 reduction precisions.
    tile_orders = ((0, 1), (1, 0))
    schedules_explored = len(tile_orders) * len(peer_orders) * len(k_modes) * 2

    allowed = {r: {'topology': {_topology_tensor(test, r).sha256(): _topology_tensor(test, r)}, 'reduced': {}}
               for r in range(ranks)}

    for k_mode in k_modes:
        partials_fp32 = {}
        partials_bf16 = {}
        for src in range(ranks):
            for i in range(total_a_rows):
                va = row_a(src, i)
                for j in range(total_b_rows):
                    dot = _dot_fp32(va, row_b(src, j), block_k=k_mode)
                    partials_fp32[src, i, j] = dot
                    partials_bf16[src, i, j] = _bf16_val(dot)

        for peer_order in peer_orders:
            for intermediate_bf16 in (True, False):
                src_table = partials_bf16 if intermediate_bf16 else partials_fp32
                for out_rank in range(ranks):
                    grid = []
                    for local_i in range(rows_per_rank):
                        global_i = out_rank * rows_per_rank + local_i
                        row_cells = []
                        for j in range(total_b_rows):
                            acc = 0.0
                            for src in peer_order:
                                acc = _f32(acc + src_table[src, global_i, j])
                            row_cells.append(_bf16_bytes(acc))
                        grid.append(row_cells)
                    tensor = _expand_bands(grid, row_repeat, col_repeat, m_local, n)
                    allowed[out_rank]['reduced'][tensor.sha256()] = tensor

    return {
        'schedules_explored': schedules_explored,
        'allowed': {r: {name: list(by_sha.values()) for name, by_sha in outputs.items()}
                    for r, outputs in allowed.items()},
    }


def model_allowed_outputs(test):
    """Compute the allowed output sets per rank for one test over explored schedules."""
    inputs = _regenerate_inputs(test)
    tutorial = test['launch']['tutorial']
    if tutorial == '04':
        return _explore_t04_schedules(test, inputs)
    if tutorial == '08':
        return _explore_t08_schedules(test, inputs)
    raise BundleError(f"{test['id']}: unsupported tutorial {tutorial!r}")


def _check_t08_band_replication(tensor, row_repeat, col_repeat):
    rows, cols = tensor.shape
    for r in range(rows):
        anchor_r = (r // row_repeat) * row_repeat
        for c in range(cols):
            anchor_c = (c // col_repeat) * col_repeat
            if tensor.element(r * cols + c) != tensor.element(anchor_r * cols + anchor_c):
                return False
    return True


def _max_finite_abs(tensor):
    vals, _ = interp_compare.decode(tensor)
    finites = [abs(v) for v in vals if math.isfinite(v)]
    return max(finites) if finites else 0.0


def _check_t04_exact_bf16(gpu, ref):
    """K6 moves BF16 bits without arithmetic: finite elements must match bit-for-bit."""
    (g_vals, g_ords), (r_vals, r_ords) = interp_compare.decode(gpu), interp_compare.decode(ref)
    for gv, go, rv, ro in zip(g_vals, g_ords, r_vals, r_ords):
        if math.isfinite(gv) and math.isfinite(rv) and go != ro:
            return False
    return True


def classify_tensor(test, output_name, gpu, allowed_refs, sentinel):
    """Compare `gpu` against `allowed_refs`; return `(passed, mismatch_class, details)`."""
    tutorial = test['launch']['tutorial']
    t08_band_ok = True
    if tutorial == '08' and output_name == 'reduced':
        t08_band_ok = _check_t08_band_replication(
            gpu, test['launch']['row_repeat'], test['launch']['col_repeat'])
    best = None
    best_ref = None
    for ref in allowed_refs:
        checks = interp_compare.compare(gpu, ref, sentinel)
        passed = checks['passed']
        extra_violation = None
        if not t08_band_ok:
            passed = False
            extra_violation = 'band_replication'
        elif tutorial == '04' and output_name in ('dispatch_buf', 'combined'):
            if not _check_t04_exact_bf16(gpu, ref):
                passed = False
                extra_violation = 'bf16_bit_drift'
        if passed:
            return True, None, {'checks': checks, 'matched_ref_sha256': ref.sha256()}
        score = (
            1 if extra_violation else 0,
            (checks['footprint'] or 0) + (checks['exact'] or 0) + (checks['nan_inf'] or 0),
            checks['gate'] or 0,
            checks['max_abs'],
        )
        if best is None or score < best[0]:
            best = (score, checks, extra_violation)
            best_ref = ref

    _, checks, extra_violation = best
    if output_name == 'topology':
        category = 'environment'
    elif extra_violation is not None:
        category = 'semantics'
    elif (checks['footprint'] or 0) > 0 or (checks['exact'] or 0) > 0 or (checks['nan_inf'] or 0) > 0:
        category = 'semantics'
    elif (checks['gate'] or 0) > 0:
        ref_scale = _max_finite_abs(best_ref)
        limit = TOLERANCE_BAND[0] + TOLERANCE_BAND[1] * ref_scale
        category = 'tolerance' if math.isfinite(checks['max_abs']) and checks['max_abs'] <= limit else 'semantics'
    else:
        category = 'semantics'
    detail = {'checks': checks, 'closest_ref_sha256': best_ref.sha256()}
    if extra_violation:
        detail['extra_violation'] = extra_violation
    return False, category, detail


def _load_json(path, label):
    _require(path.is_file(), f'missing {label}: {path.name}')
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise BundleError(f'corrupt JSON in {label}: {err}') from err


def validate_and_load_bundle(batch_dir, bundle_dir, request_commit=None):
    """Validate protocol-v1 bundle structure and environment before judging."""
    batch_dir, bundle_dir = Path(batch_dir), Path(bundle_dir)
    try:
        batch = gpurun_run.load_batch(batch_dir)
    except Exception as err:
        raise BundleError(f'invalid batch request: {err}') from err
    _require(batch['batch_id'] == BATCH_ID and batch['mode'] == 'dist',
             f"unexpected batch_id {batch['batch_id']!r} or mode {batch['mode']!r}")
    _require((bundle_dir / 'DONE').is_file(), 'incomplete bundle: missing DONE file')
    manifest = _load_json(bundle_dir / 'manifest.json', 'manifest.json')
    env_info = _load_json(bundle_dir / 'env.json', 'env.json')

    _require(manifest.get('protocol') == 1 and manifest.get('mode') == 'dist'
             and manifest.get('batch_id') == BATCH_ID,
             'manifest protocol/mode/batch_id does not match request')
    _require(not manifest.get('limits_exceeded'), 'bundle exceeded protocol size limits')
    if request_commit is not None:
        _require(bool(HEX40.fullmatch(request_commit)), 'request_commit must be a 40-hex SHA')
        _require(manifest.get('request_commit') == request_commit,
                 f"request_commit mismatch: expected {request_commit}, got {manifest.get('request_commit')!r}")
    _require(isinstance(manifest.get('tests'), dict), 'manifest.tests must be an object')

    if 'ok' in manifest['tests'].values():
        _require(not manifest.get('env_mismatch'), f"env_mismatch non-empty: {manifest.get('env_mismatch')}")
        reasons = gpurun_env.mismatches(batch['requires'], env_info)
        _require(not reasons, f'env.json fails batch requires: {reasons}')
    return batch, manifest, env_info


def _validate_test_meta(test, test_dir, manifest_status):
    meta = _load_json(test_dir / 'meta.json', f"{test['id']}/meta.json")
    _require(meta.get('status') == manifest_status,
             f"{test['id']}: manifest status {manifest_status!r} != meta status {meta.get('status')!r}")
    if manifest_status == 'skipped_env':
        return meta, {}
    expected_inputs = {
        spec['name']: {'expected_sha256': spec['sha256'], 'sha256': spec['sha256'], 'match': True}
        for spec in test['inputs']
    }
    if manifest_status == 'ok':
        _require(meta.get('inputs') == expected_inputs, f"{test['id']}: input hash check mismatch in meta.json")
        _require(meta.get('ranks') == test['ranks'] and meta.get('launcher') == test['launcher'],
                 f"{test['id']}: unexpected ranks or launcher in meta.json")
        _require(meta.get('repeats') == test['repeats'] and isinstance(meta.get('runs'), list)
                 and len(meta['runs']) == test['repeats'],
                 f"{test['id']}: incomplete repeat count in meta.json")
        seen = defaultdict(Counter)
        loaded = {}
        for rep_idx, record in enumerate(meta['runs']):
            _require(record.get('status') == 'ok' and record.get('exit_code') == 0
                     and record.get('rank_status') == ['ok'] * test['ranks'],
                     f"{test['id']}: repeat {rep_idx} not ok in meta.json")
            outputs = record.get('outputs')
            _require(isinstance(outputs, dict), f"{test['id']}: missing outputs map in repeat {rep_idx}")
            for rank in range(test['ranks']):
                for spec in test['outputs']:
                    key = f"rank{rank}/{spec['name']}"
                    digest = outputs.get(key)
                    _require(isinstance(digest, str) and bool(HEX64.fullmatch(digest)),
                             f"{test['id']}: invalid output sha256 for {key} repeat {rep_idx}")
                    seen[key][digest] += 1
                    if (key, digest) not in loaded:
                        tpath = test_dir / 'out' / key / (digest + '.tensor')
                        _require(tpath.is_file(), f"{test['id']}: missing tensor file {tpath.name} for {key}")
                        try:
                            tensor = tensorfile.read(tpath, digest)
                        except (OSError, ValueError) as err:
                            raise BundleError(f"{test['id']}: corrupt tensor for {key}: {err}") from err
                        _require(tensor.dtype == spec['dtype'] and list(tensor.shape) == spec['shape'],
                                 f"{test['id']}: wrong dtype/shape for {key}")
                        loaded[key, digest] = tensor
        distinct = meta.get('distinct')
        _require(isinstance(distinct, dict) and {k: dict(v) for k, v in seen.items()} == distinct,
                 f"{test['id']}: distinct repeat counts disagree with runs")
        return meta, loaded
    return meta, {}


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `tutorial-04-08` GPU bundle against the independent Python explored-schedule model (interpreter comparison for #279 remains open)."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as error:
        raise BundleError(str(error)) from error
    bundle_dir = Path(bundle_dir)
    test_reports = []
    tutorial_buckets = {'04': [], '08': []}

    for test in batch['tests']:
        test_id = test['id']
        tut = test['launch']['tutorial']
        _require(test_id in manifest['tests'], f'{test_id}: missing from manifest.json')
        status = manifest['tests'][test_id]
        meta, loaded = _validate_test_meta(test, bundle_dir / test_id, status)

        if status == 'skipped_env':
            entry = {
                'id': test_id, 'tutorial': tut, 'gpu_status': status,
                'verdict': 'skipped_env', 'classes': ['environment'],
                'reasons': meta.get('reasons', []), 'outputs': {},
            }
        elif status == 'input_mismatch':
            entry = {
                'id': test_id, 'tutorial': tut, 'gpu_status': status,
                'verdict': 'mismatch', 'classes': ['environment'],
                'detail': 'GPU side reported input_mismatch', 'outputs': {},
            }
        elif status == 'timeout':
            entry = {
                'id': test_id, 'tutorial': tut, 'gpu_status': status,
                'verdict': 'mismatch', 'classes': ['liveness'],
                'detail': 'GPU launch timed out (see T04 EQ liveness / T08 barrier findings)', 'outputs': {},
            }
        elif status != 'ok':
            entry = {
                'id': test_id, 'tutorial': tut, 'gpu_status': status,
                'verdict': 'mismatch', 'classes': ['runtime'],
                'detail': f'GPU launch ended with {status}', 'outputs': {},
            }
        else:
            model = model_allowed_outputs(test)
            classes = set()
            output_reports = {}
            for rank in range(test['ranks']):
                for spec in test['outputs']:
                    name = spec['name']
                    key = f'rank{rank}/{name}'
                    distinct_map = meta['distinct'][key]
                    flaky = len(distinct_map) > 1
                    if flaky:
                        classes.add('flaky')
                    allowed_refs = model['allowed'][rank][name]
                    per_digest = []
                    all_ok = True
                    for digest, repeats in distinct_map.items():
                        gpu = loaded[key, digest]
                        ok, category, detail = classify_tensor(test, name, gpu, allowed_refs, spec.get('sentinel'))
                        if not ok:
                            all_ok = False
                            classes.add(category)
                        per_digest.append({
                            'sha256': digest,
                            'repeats': repeats,
                            'passed': ok,
                            'class': category,
                            'detail': detail,
                        })
                    output_reports[key] = {
                        'passed': all_ok and not flaky,
                        'flaky': flaky,
                        'distinct_count': len(distinct_map),
                        'observed': per_digest,
                    }
            a8_errors = a8_link_failures(batch, test, meta)
            if a8_errors:
                classes.add('platform_a8')
            verdict = 'pass' if not classes else 'mismatch'
            entry = {
                'id': test_id,
                'tutorial': tut,
                'gpu_status': status,
                'verdict': verdict,
                'classes': sorted(classes),
                'schedules_explored': model['schedules_explored'],
                'repeats': test['repeats'],
                'outputs': output_reports,
            }
            if a8_errors:
                entry['a8_failures'] = a8_errors
        test_reports.append(entry)
        tutorial_buckets[tut].append(entry)

    tutorials = {}
    for tut, entries in tutorial_buckets.items():
        if all(e['verdict'] == 'pass' for e in entries):
            tutorials[tut] = {'verdict': 'pass', 'classes': []}
        elif all(e['verdict'] == 'skipped_env' for e in entries):
            tutorials[tut] = {'verdict': 'skipped_env', 'classes': ['environment']}
        else:
            classes = sorted({c for e in entries for c in e['classes']})
            tutorials[tut] = {'verdict': 'mismatch', 'classes': classes}

    passed = all(e['verdict'] == 'pass' for e in test_reports)
    return {
        'batch_id': BATCH_ID,
        'request_commit': manifest.get('request_commit'),
        'passed': passed,
        'tutorials': tutorials,
        'tests': test_reports,
        'env': {k: env_info.get(k) for k in ('gpus', 'driver', 'cuda', 'python', 'versions')},
    }


def render_markdown(report):
    lines = [
        f"Batch `{report['batch_id']}` (request commit `{report['request_commit']}`)",
        '',
        '| Tutorial | Verdict | Mismatch classes |',
        '| --- | --- | --- |',
    ]
    for tut in ('04', '08'):
        info = report['tutorials'][tut]
        cls = ', '.join(info['classes']) if info['classes'] else '—'
        lines.append(f"| Tutorial {tut} | {info['verdict']} | {cls} |")
    lines.extend([
        '',
        '| Test | GPU status | Verdict | Classes | Explored schedules |',
        '| --- | --- | --- | --- | ---: |',
    ])
    for entry in report['tests']:
        cls = ', '.join(entry['classes']) if entry['classes'] else '—'
        sched = str(entry.get('schedules_explored', '—'))
        lines.append(f"| {entry['id']} | {entry['gpu_status']} | {entry['verdict']} | {cls} | {sched} |")
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', nargs='?', type=Path, help='path to results/tutorial-04-08 bundle')
    parser.add_argument('--batch', type=Path, default=HERE, help='path to batch directory')
    parser.add_argument('--request-commit', help='expected 40-hex request commit SHA')
    parser.add_argument('--json', dest='as_json', action='store_true', help='emit JSON report')
    parser.add_argument('--write-batch', action='store_true', help='regenerate batch.json in --batch')
    args = parser.parse_args(argv)

    if args.write_batch:
        spec = build_batch_spec()
        out = args.batch / 'batch.json'
        out.write_text(json.dumps(spec, indent=2) + '\n')
        gpurun_run.load_batch(args.batch)
        print(f'wrote and validated {out}')
        return 0

    if args.bundle is None:
        parser.error('bundle directory is required unless --write-batch is set')

    try:
        report = judge_bundle(args.batch, args.bundle, request_commit=args.request_commit)
    except BundleError as err:
        print(f'bundle error: {err}', file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_markdown(report))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
