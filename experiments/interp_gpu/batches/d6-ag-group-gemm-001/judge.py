#!/usr/bin/env python3
"""Offline development-side judge and request builder for `d6-ag-group-gemm-001` (Issue #1943).

Judges protocol-1 GPU result bundles for D6 (`allgather_group_gemm.py` original
and `allgather_group_gemm_fixed.py` repaired, plus the repaired `BLOCK_K ∤ K`
expected-refusal case) on one NVLink pair (`sm_90`, `gpus=2`, `nodes=1`,
`env="triton-dist"` at `7908e4ea`, `repeats=3`).

Checks enforced:
  - Protocol-1 bundle completeness (`DONE`, `manifest.json`, `env.json`,
    optional `--request-commit`, H800 `sm_90` and software version pins).
  - DL-03 platform evidence via `gpurun.platform_facts.require_platform`.
  - A8 native P2P atomic rule via `gpurun.platform_facts.a8_link_failures`
    whenever a test's ledger row or assumptions cite A8.
  - At least 3 fresh 2-rank repeats per test, with strict repeat bit-identity
    (`len(distinct) == 1`) on grouped-GEMM output `c`, `ntiles`, `expert_ids`,
    `launch_mode`, and expected-refusal status `refusal`.
  - Grouped-GEMM output `c` compared byte-for-byte against a deterministic exact
    host grouped-GEMM reference. Because inputs `A` and `B` are integers in
    `[-2, 2]` with `K <= 192` (every product, partial sum, and output has
    magnitude at most `768 < 2048`), the computation is exact in FP16 with zero
    rounding; any byte difference is a value mismatch (`value_mismatch`, exit 1,
    reported with `max_abs`), and tolerance classes are not used (FP rounding
    claims belong to `#1677-#1691`).
  - Captured routing tables (`sorted_token_ids`, `expert_ids`, `tiled_m`,
    `ntiles`) verified on every distinct observed repeat against a deterministic
    host routing reference respecting relaxed-atomic intra-bucket permutations
    (`(expert, rank)` slots in `calc_sorted_gather_index_kernel` and
    `(expert, stage)` tiles in `threadblock_swizzle_ag_moe_kernel`), exact `-1`
    (`0xffffffff`) expert-tail padding, exact sentinel outside active prefixes,
    and full `RoutingTables` slot-uniqueness / expert-match invariants.
  - Clean `BLOCK_K ∤ K` refusal (`ValueError` before routing or consumer launch)
    on `d6/repaired/refusal_k_not_div_bk`.

Note: a pass on GPU shows nothing about race freedom.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d6-ag-group-gemm-001/judge.py \\
        <bundle-dir> [--batch <batch-dir>] [--request-commit <40-hex>] [--json]

Exit codes:
    0  every test passed all checks
    1  at least one test failed functional, routing, repeat-identity, refusal,
       A8, or runtime checks
    2  the request or result bundle is missing, incomplete, corrupt, or fails
       DL-03 platform / environment checks
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import operator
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
from gpurun.platform_facts import a8_link_failures, require_platform  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402

BATCH_ID = 'd6-ag-group-gemm-001'
ENTRY = 'experiments/interp_gpu/batches/d6-ag-group-gemm-001/harness.py::run'
HEX40 = re.compile(r'^[0-9a-f]{40}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
REQUIRED_VERSIONS = ('torch', 'triton', 'triton_dist', 'nvshmem_library', 'nvshmem_bindings')
REQUIRED_MACHINE_FIELDS = ('python', 'cuda', 'driver')
INT32_SENTINEL = -2147483648  # 0x80000000
MIN_REPEATS = 3


class BundleError(ValueError):
    """Raised when a protocol-1 request or result bundle is missing, incomplete, or corrupt."""


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def _cdiv(a, b):
    return (a + b - 1) // b


_INPUT_CACHE = {}


def _generate_cached(dtype, shape, gen):
    key = (dtype, tuple(shape), tuple(sorted(gen.items())))
    cached = _INPUT_CACHE.get(key)
    if cached is None:
        cached = gen_inputs.generate(dtype, shape, gen)
        _INPUT_CACHE[key] = cached
    return cached


def _input_spec(name, dtype, shape, gen):
    tensor = _generate_cached(dtype, shape, gen)
    return {
        'name': name,
        'dtype': dtype,
        'shape': list(shape),
        'gen': dict(gen),
        'sha256': tensor.sha256(),
    }


def build_batch_spec():
    """Construct the canonical protocol-1 `d6-ag-group-gemm-001` request dictionary."""
    tests = []

    exec_cases = [
        # (id, variant, ntokens_per_rank, N_per_rank, K, num_experts, topk, cls, seed_a, seed_b, seed_topk)
        ('d6/original/normal', 'original', 128, 128, 128, 4, 2, 'normal', 6101, 6102, 6103),
        ('d6/original/boundary', 'original', 65, 144, 192, 4, 2, 'boundary', 6201, 6202, 6203),
        ('d6/repaired/normal', 'repaired', 128, 128, 128, 4, 2, 'normal', 6101, 6102, 6103),
        ('d6/repaired/boundary', 'repaired', 65, 144, 192, 4, 2, 'boundary', 6201, 6202, 6203),
    ]
    for tid, variant, ntok_pr, n_pr, k_dim, num_exp, topk, cls, sa, sb, st in exec_cases:
        ntokens = ntok_pr * 2
        m_total = ntokens * topk
        block_m, block_n, block_k = 128, 128, 64
        ntiles_pad_approx = _cdiv(m_total, block_m) + num_exp
        tests.append({
            'id': tid,
            'frontend': 'triton-dist',
            'entry': ENTRY,
            'launch': {
                'row': 'D6',
                'variant': variant,
                'ntokens_per_rank': ntok_pr,
                'N_per_rank': n_pr,
                'K': k_dim,
                'num_experts': num_exp,
                'topk': topk,
                'BLOCK_M': block_m,
                'BLOCK_N': block_n,
                'BLOCK_K': block_k,
                'GROUP_SIZE_M': 8,
                'stages': 3,
                'num_warps': 8,
                'input_cast': 'fp16',
            },
            'inputs': [
                _input_spec('A', 'int8', [2, ntok_pr, k_dim], {'class': cls, 'seed': sa, 'low': -2, 'high': 2}),
                _input_spec('B', 'int8', [2, num_exp, k_dim, n_pr], {'class': cls, 'seed': sb, 'low': -2, 'high': 2}),
                _input_spec('topk_ids', 'int32', [ntokens, topk], {'class': cls, 'seed': st, 'low': 0, 'high': num_exp - 1}),
            ],
            'outputs': [
                {'name': 'c', 'dtype': 'fp16', 'shape': [m_total, n_pr], 'sentinel': '0x7e01'},
                {'name': 'sorted_token_ids', 'dtype': 'int32', 'shape': [ntiles_pad_approx * block_m], 'sentinel': '0x80000000'},
                {'name': 'expert_ids', 'dtype': 'int32', 'shape': [ntiles_pad_approx], 'sentinel': '0x80000000'},
                {'name': 'tiled_m', 'dtype': 'int32', 'shape': [ntiles_pad_approx], 'sentinel': '0x80000000'},
                {'name': 'ntiles', 'dtype': 'int32', 'shape': [1], 'sentinel': '0x80000000'},
                {'name': 'launch_mode', 'dtype': 'int32', 'shape': [8], 'sentinel': '0x80000000'},
            ],
            'reference': {'kind': 'none'},
            'ranks': 2,
            'launcher': 'triton-dist',
            'repeats': 3,
        })

    # Expected refusal on repaired host when BLOCK_K does not divide K (#190 Q2 (b1), line 441).
    ntok_pr, n_pr, k_dim, num_exp, topk = 64, 128, 96, 4, 2
    ntokens = ntok_pr * 2
    tests.append({
        'id': 'd6/repaired/refusal_k_not_div_bk',
        'frontend': 'triton-dist',
        'entry': ENTRY,
        'launch': {
            'row': 'D6',
            'variant': 'repaired_refusal',
            'ntokens_per_rank': ntok_pr,
            'N_per_rank': n_pr,
            'K': k_dim,
            'num_experts': num_exp,
            'topk': topk,
            'BLOCK_M': 128,
            'BLOCK_N': 128,
            'BLOCK_K': 64,
            'GROUP_SIZE_M': 8,
            'stages': 3,
            'num_warps': 8,
            'input_cast': 'fp16',
        },
        'inputs': [
            _input_spec('A', 'int8', [2, ntok_pr, k_dim], {'class': 'boundary', 'seed': 6301, 'low': -2, 'high': 2}),
            _input_spec('B', 'int8', [2, num_exp, k_dim, n_pr], {'class': 'boundary', 'seed': 6302, 'low': -2, 'high': 2}),
            _input_spec('topk_ids', 'int32', [ntokens, topk], {'class': 'boundary', 'seed': 6303, 'low': 0, 'high': num_exp - 1}),
        ],
        'outputs': [
            {'name': 'refusal', 'dtype': 'int32', 'shape': [9], 'sentinel': '0x80000000'},
        ],
        'reference': {'kind': 'none'},
        'ranks': 2,
        'launcher': 'triton-dist',
        'repeats': 3,
    })

    return {
        'protocol': 1,
        'batch_id': BATCH_ID,
        'mode': 'dist',
        'supersedes': None,
        'requires': {
            'sm': 90,
            'gpus': 2,
            'nodes': 1,
            'env': 'triton-dist',
        },
        'timeout_s': 600,
        'notes': [
            'Issue #1943 (owner list 40 item 16; owner list 39 decision 6; DL-52 #1929; Refs #1446, #1922): protocol-1 distributed batch running the full forward host entry (routing kernels calc_sorted_gather_index_kernel + threadblock_swizzle_ag_moe_kernel, gather, and grouped-GEMM consumer) of D6 original (bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py) and repaired (bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py) on one H800 NVLink pair (sm_90, gpus=2, nodes=1, env=triton-dist at 7908e4ea, 3 fresh repeats per test).',
            'Inputs A and B are generated as int8 values in [-2, 2] and cast to FP16 so every input, product, partial sum, and final dot product (magnitude <= 768 < 2048 for K <= 192) is exactly representable in FP16. Because the computation is exact with zero rounding, judge.py compares grouped-GEMM output c byte-for-byte against the host reference (any difference is a value_mismatch failure reported with max_abs; tolerance classes are not used; FP rounding claims belong to #1677-#1691).',
            'Predicted verdict -- d6/original/normal (M=512, N=128, K=128=2*BLOCK_K, elems_per_rank=16384=2*8192) and d6/original/boundary (M=260, N=144, K=192=3*BLOCK_K, elems_per_rank=12480>8192): observational pass or stale-payload mismatch on H800. Under D6 ledger row finding (I) (allgather_group_gemm.py:65-70, 81-82; allgather.py:121-123), intra-node full-mesh pull can read a remote shard before nonzero CTA 1 finishes copying its block because only CTA 0 enters the all-PE barrier before the peer pull; original also relies on undocumented host-driver signal writes polled by device-scope acquire (I6/W2). A pass shows nothing about race freedom.',
            'Predicted verdict -- d6/repaired/normal (M=512, N=128, K=128=2*BLOCK_K) and d6/repaired/boundary (M=260, N=144, K=192=3*BLOCK_K): expected pass (exact byte-for-byte match on c against the host reference, bit-identical c/ntiles/expert_ids/launch_mode across 3 repeats, and valid routing tables). Repaired host (allgather_group_gemm_fixed.py:427-435, 440-441, 578-585) gathers synchronously on the compute stream before routing and indexed GEMM (consumer proved under A20 d6_fixed_allgather_gathered; Part 1 routing proved on functional model; Part 2 external swizzle open under #1446). A pass shows nothing about race freedom.',
            'Predicted verdict -- d6/repaired/refusal_k_not_div_bk (M=256, N=128, K=96, BLOCK_K=64): expected clean refusal (ValueError "BLOCK_K must divide K: ..." raised at allgather_group_gemm_fixed.py:441 before routing or consumer launch, recorded deterministically in output tensor refusal). Exercises the #190 Q2 (b1) guard addressing D6 ledger model counterexample tail_undef_changes_output.',
            'All judging happens on the development side via experiments/interp_gpu/batches/d6-ag-group-gemm-001/judge.py.',
        ],
        'tests': tests,
    }


def _unpack_int8(tensor):
    if tensor.dtype != 'int8':
        raise ValueError(f'expected int8 tensor, got {tensor.dtype}')
    return struct.unpack(f'<{len(tensor.data)}b', tensor.data)


def _unpack_int32(tensor):
    if tensor.dtype != 'int32':
        raise ValueError(f'expected int32 tensor, got {tensor.dtype}')
    return list(struct.unpack(f'<{len(tensor.data) // 4}i', tensor.data))


def _bisect_right(sorted_vals, target):
    for i, x in enumerate(sorted_vals):
        if x > target:
            return i
    return len(sorted_vals)


def _get_tile_stage(tiled_m_in_expert, rank, tp_size, local_tp_size, block_size_m, acc):
    """Exact Python mirror of `get_tile_stage` in `threadblock_swizzle_ag_moe_triton.py`."""
    ntokens_this_expert = acc[tp_size - 1]
    global_m_start = 0 if rank == 0 else acc[rank - 1]
    global_tiled_m_start = _cdiv(global_m_start, block_size_m)
    m_start = tiled_m_in_expert * block_size_m
    m_end = min(m_start + block_size_m, ntokens_this_expert) - 1
    segment_start = _bisect_right(acc, m_start)
    segment_end = _bisect_right(acc, m_end)
    nnodes = tp_size // local_tp_size
    snode = segment_end // local_tp_size
    node = rank // local_tp_size
    off_node = (snode - node + nnodes) % nnodes
    local_stage = (segment_end - rank + local_tp_size) % local_tp_size
    stage = off_node * local_tp_size + local_stage
    if tiled_m_in_expert == global_tiled_m_start - 1 and (global_tiled_m_start % block_size_m != 0):
        stage = tp_size - 1
    return stage, segment_start, segment_end


@dataclass
class HostRoutingRef:
    m_total: int
    ntiles: int
    m_pad: int
    num_block_m: int
    topk_flat: list
    expected_expert_ids: list
    token_buckets: list       # list of (start, end, frozenset_of_slots)
    pad_ranges: list          # list of (start, end) expected to equal -1
    tile_stage_buckets: list  # list of (start, end, frozenset_of_tile_indices)


def host_routing_reference(topk_ids_tensor, rank, ranks, num_experts, block_m):
    """Deterministic host routing reference for D6 routing kernels."""
    ntokens, topk = topk_ids_tensor.shape
    if ntokens % ranks != 0:
        raise ValueError(f'ntokens={ntokens} not divisible by ranks={ranks}')
    m_total = ntokens * topk
    m_per_rank = (ntokens // ranks) * topk
    topk_flat = _unpack_int32(topk_ids_tensor)

    slots_by_exp_rank = [[[] for _ in range(ranks)] for _ in range(num_experts)]
    for slot, exp in enumerate(topk_flat):
        if not (0 <= exp < num_experts):
            raise ValueError(f'topk_ids slot {slot} has out-of-range expert {exp}')
        src_rank = slot // m_per_rank
        slots_by_exp_rank[exp][src_rank].append(slot)

    ntokens_by_exp = [sum(len(slots_by_exp_rank[e][r]) for r in range(ranks)) for e in range(num_experts)]
    ntiles_by_exp = [_cdiv(c, block_m) for c in ntokens_by_exp]
    ntiles = sum(ntiles_by_exp)
    m_pad = ntiles * block_m
    num_block_m = _cdiv(m_total, block_m) + num_experts - 1

    expected_expert_ids = []
    token_buckets = []
    pad_ranges = []
    tile_stage_buckets = []

    tile_base = 0
    for e in range(num_experts):
        n_tiles_e = ntiles_by_exp[e]
        expected_expert_ids.extend([e] * n_tiles_e)
        exp_token_base = tile_base * block_m

        acc = []
        running = 0
        for r in range(ranks):
            slots = slots_by_exp_rank[e][r]
            start = exp_token_base + running
            running += len(slots)
            end = exp_token_base + running
            token_buckets.append((start, end, frozenset(slots)))
            acc.append(running)
        if n_tiles_e * block_m > running:
            pad_ranges.append((exp_token_base + running, exp_token_base + n_tiles_e * block_m))

        by_stage = defaultdict(list)
        for off_in_exp in range(n_tiles_e):
            tile_idx = tile_base + off_in_exp
            stage, _seg_s, _seg_e = _get_tile_stage(off_in_exp, rank, ranks, ranks, block_m, acc)
            by_stage[stage].append(tile_idx)
        pos = tile_base
        for stage in range(ranks):
            tiles_in_stage = by_stage.get(stage, [])
            if tiles_in_stage:
                tile_stage_buckets.append((pos, pos + len(tiles_in_stage), frozenset(tiles_in_stage)))
                pos += len(tiles_in_stage)
        tile_base += n_tiles_e

    return HostRoutingRef(
        m_total=m_total,
        ntiles=ntiles,
        m_pad=m_pad,
        num_block_m=num_block_m,
        topk_flat=topk_flat,
        expected_expert_ids=expected_expert_ids,
        token_buckets=token_buckets,
        pad_ranges=pad_ranges,
        tile_stage_buckets=tile_stage_buckets,
    )


def verify_routing_tables(
    sorted_token_ids_tensor,
    expert_ids_tensor,
    tiled_m_tensor,
    ntiles_tensor,
    routing_ref,
    block_m,
    ntiles_pad_approx,
):
    """Verify captured routing tables against `HostRoutingRef` and `RoutingTables` invariants."""
    errors = []
    got_ntiles = _unpack_int32(ntiles_tensor)
    if got_ntiles != [routing_ref.ntiles]:
        errors.append(f'ntiles {got_ntiles} != expected [{routing_ref.ntiles}]')
        return errors
    if routing_ref.ntiles > routing_ref.num_block_m:
        errors.append(f'ntiles {routing_ref.ntiles} exceeds dispatcher num_block_m {routing_ref.num_block_m}')

    got_exp = _unpack_int32(expert_ids_tensor)
    got_tm = _unpack_int32(tiled_m_tensor)
    got_sorted = _unpack_int32(sorted_token_ids_tensor)

    nt = routing_ref.ntiles
    m_pad = routing_ref.m_pad

    if len(got_exp) != ntiles_pad_approx or len(got_tm) != ntiles_pad_approx:
        errors.append('expert_ids/tiled_m length mismatch with ntiles_pad_approx')
        return errors
    if len(got_sorted) != ntiles_pad_approx * block_m:
        errors.append('sorted_token_ids length mismatch with ntiles_pad_approx * BLOCK_M')
        return errors

    # 1. Exact expert_ids active prefix and sentinel tail.
    if got_exp[:nt] != routing_ref.expected_expert_ids:
        errors.append(f'expert_ids[:{nt}] {got_exp[:nt]} != expected {routing_ref.expected_expert_ids}')
    if any(v != INT32_SENTINEL for v in got_exp[nt:]):
        errors.append(f'expert_ids[{nt}:] contains non-sentinel tail values')

    # 2. SwizzlePerm bijection on tiled_m[:ntiles] respecting (expert, stage) buckets + sentinel tail.
    active_tm = got_tm[:nt]
    if sorted(active_tm) != list(range(nt)):
        errors.append(f'tiled_m[:{nt}]={active_tm} is not a bijection onto 0..{nt - 1}')
    else:
        for start, end, expected_tiles in routing_ref.tile_stage_buckets:
            got_slice = active_tm[start:end]
            if len(set(got_slice)) != len(got_slice) or frozenset(got_slice) != expected_tiles:
                errors.append(
                    f'tiled_m[{start}:{end}]={got_slice} does not match expected stage tile set {sorted(expected_tiles)}'
                )
    if any(v != INT32_SENTINEL for v in got_tm[nt:]):
        errors.append(f'tiled_m[{nt}:] contains non-sentinel tail values')

    # 3. SortedGatherTables buckets, -1 (0xffffffff) expert tail padding, and sentinel tail.
    for start, end, expected_slots in routing_ref.token_buckets:
        got_slice = got_sorted[start:end]
        if len(set(got_slice)) != len(got_slice) or frozenset(got_slice) != expected_slots:
            errors.append(
                f'sorted_token_ids[{start}:{end}] bucket mismatch '
                f'(len={len(got_slice)}, unique={len(set(got_slice))}, expected_len={len(expected_slots)})'
            )
    for pad_start, pad_end in routing_ref.pad_ranges:
        bad_pad = [v for v in got_sorted[pad_start:pad_end] if v != -1]
        if bad_pad:
            errors.append(f'sorted_token_ids[{pad_start}:{pad_end}] has {len(bad_pad)} non-(-1) padding lane(s)')
    if any(v != INT32_SENTINEL for v in got_sorted[m_pad:]):
        errors.append(f'sorted_token_ids[{m_pad}:] contains non-sentinel tail values')

    # 4. End-to-end RoutingTables cross-check via consumer tile traversal.
    if not errors:
        seen_slots = {}
        for pid_m in range(nt):
            tm = active_tm[pid_m]
            be = got_exp[pid_m]
            base = tm * block_m
            for lane in range(block_m):
                slot = got_sorted[base + lane]
                if slot == -1:
                    continue
                if not (0 <= slot < routing_ref.m_total):
                    errors.append(f'tile {pid_m} (tiled_m={tm}) lane {lane} has invalid slot {slot}')
                    break
                if slot in seen_slots:
                    errors.append(f'slot {slot} duplicated across tiles {seen_slots[slot]} and {pid_m}')
                    break
                if routing_ref.topk_flat[slot] != be:
                    errors.append(
                        f'tile {pid_m} expert {be} disagrees with topk_ids[{slot}]={routing_ref.topk_flat[slot]}'
                    )
                    break
                seen_slots[slot] = pid_m
        if not errors and len(seen_slots) != routing_ref.m_total:
            errors.append(f'routing tiles covered {len(seen_slots)} slots != expected {routing_ref.m_total}')

    return errors


_GEMM_REF_CACHE = {}


def host_grouped_gemm_reference(a_tensor, b_tensor, topk_ids_tensor, rank):
    """Deterministic host grouped-GEMM reference (FP16 output tensor) for `rank`.

    Inputs `A` (`[ranks, ntokens_per_rank, K]`, int8) and `B`
    (`[ranks, num_experts, K, N_per_rank]`, int8) hold small integers cast
    exactly to FP16 on device. This reference computes the exact dot product
    per `(slot, col)` and packs it as little-endian FP16 for the exact
    byte-for-byte comparison of `c` (FP rounding claims belong to `#1677-#1691`).
    """
    cache_key = (a_tensor.sha256(), b_tensor.sha256(), topk_ids_tensor.sha256(), rank)
    cached = _GEMM_REF_CACHE.get(cache_key)
    if cached is not None:
        return cached
    ranks, ntok_pr, k_dim = a_tensor.shape
    b_ranks, num_experts, b_k, n_pr = b_tensor.shape
    ntokens, topk = topk_ids_tensor.shape
    if b_ranks != ranks or b_k != k_dim or ntokens != ranks * ntok_pr:
        raise ValueError('inconsistent input shapes for host grouped-GEMM reference')

    a_flat = _unpack_int8(a_tensor)
    b_flat = _unpack_int8(b_tensor)
    topk_flat = _unpack_int32(topk_ids_tensor)

    # Gathered A rows [ntokens][K]
    a_rows = [a_flat[tok * k_dim:(tok + 1) * k_dim] for tok in range(ntokens)]

    # Rank's weight columns: b_cols[e][n] = tuple of K ints for expert e, column n.
    rank_b_off = rank * num_experts * k_dim * n_pr
    b_cols = []
    for e in range(num_experts):
        exp_off = rank_b_off + e * k_dim * n_pr
        cols = [
            tuple(b_flat[exp_off + k * n_pr + n] for k in range(k_dim))
            for n in range(n_pr)
        ]
        b_cols.append(cols)

    mul = operator.mul
    m_total = ntokens * topk
    out = bytearray(m_total * n_pr * 2)
    cache = {}
    row_bytes_len = n_pr * 2
    for slot in range(m_total):
        tok = slot // topk
        exp = topk_flat[slot]
        key = (tok, exp)
        row_bytes = cache.get(key)
        if row_bytes is None:
            a_row = a_rows[tok]
            cols = b_cols[exp]
            vals = [float(sum(map(mul, a_row, col))) for col in cols]
            row_bytes = struct.pack(f'<{n_pr}e', *vals)
            cache[key] = row_bytes
        out[slot * row_bytes_len:(slot + 1) * row_bytes_len] = row_bytes
    result = Tensor('fp16', (m_total, n_pr), bytes(out))
    _GEMM_REF_CACHE[cache_key] = result
    return result


def _check_launch_mode(values, *, test_id, rank, ranks, variant):
    errors = []
    if len(values) != 8:
        return [f'{test_id} rank {rank}: expected 8 launch_mode ints, got {len(values)}']
    r, w, ag_method, vcode, major, minor, sup_coop, opt_coop = values
    if r != rank or w != ranks:
        errors.append(f'{test_id} rank {rank}: launch_mode rank/world ({r}, {w}) != ({rank}, {ranks})')
    expected_vcode = 0 if variant == 'original' else 1
    if vcode != expected_vcode:
        errors.append(f'{test_id} rank {rank}: launch_mode variant_code {vcode} != {expected_vcode}')
    if ag_method <= 0:
        errors.append(f'{test_id} rank {rank}: invalid all_gather_method code {ag_method}')
    if (major, minor) < (3, 3):
        errors.append(f'{test_id} rank {rank}: triton version {major}.{minor} < 3.3')
    if variant == 'original' and (sup_coop != 1 or opt_coop != 1):
        errors.append(
            f'{test_id} rank {rank}: original bootstrap requires cooperative launch support '
            f'(support={sup_coop}, options_coop={opt_coop})'
        )
    return errors


def _check_refusal(values, *, test_id, rank, ranks, k_dim, block_k):
    expected = [rank, ranks, 1, 1, 1, 0, 0, k_dim, block_k]
    if values != expected:
        return [
            f'{test_id} rank {rank}: refusal record {values} != expected {expected} '
            '(expected ValueError "BLOCK_K must divide K" before routing or consumer launch)'
        ]
    return []


def _compare_exact_fp16(gpu_c, ref_c, sentinel_hex):
    """Compare an FP16 grouped-GEMM output tensor byte-for-byte against the exact host reference."""
    if gpu_c.dtype != 'fp16' or ref_c.dtype != 'fp16' or gpu_c.shape != ref_c.shape:
        return {
            'passed': False,
            'byte_exact': False,
            'mismatched_elements': None,
            'sentinel_elements': None,
            'nan_inf': None,
            'max_abs': math.inf,
            'reason': f'dtype/shape mismatch: got ({gpu_c.dtype}, {gpu_c.shape}) vs ({ref_c.dtype}, {ref_c.shape})',
        }
    if gpu_c.data == ref_c.data:
        return {
            'passed': True,
            'byte_exact': True,
            'mismatched_elements': 0,
            'sentinel_elements': 0,
            'nan_inf': 0,
            'max_abs': 0.0,
        }
    count = len(ref_c.data) // 2
    sentinel_bits = int(sentinel_hex, 16)
    gpu_bits = struct.unpack(f'<{count}H', gpu_c.data)
    ref_bits = struct.unpack(f'<{count}H', ref_c.data)
    gpu_vals = struct.unpack(f'<{count}e', gpu_c.data)
    ref_vals = struct.unpack(f'<{count}e', ref_c.data)
    mismatched = 0
    sentinel_count = 0
    nan_inf = 0
    max_abs = 0.0
    for gb, rb, gv, rv in zip(gpu_bits, ref_bits, gpu_vals, ref_vals):
        if gb == sentinel_bits:
            sentinel_count += 1
        if not math.isfinite(gv):
            nan_inf += 1
        if gb != rb:
            mismatched += 1
            if math.isfinite(gv) and math.isfinite(rv):
                diff = abs(gv - rv)
                if diff > max_abs:
                    max_abs = diff
            else:
                max_abs = math.inf
    return {
        'passed': False,
        'byte_exact': False,
        'mismatched_elements': mismatched,
        'sentinel_elements': sentinel_count,
        'nan_inf': nan_inf,
        'max_abs': max_abs,
    }


def _load_json(path, label):
    _require(path.is_file(), f'missing {label}: {path.name}')
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise BundleError(f'corrupt JSON in {label}: {err}') from err


def validate_and_load_bundle(batch_dir, bundle_dir, request_commit=None):
    """Validate protocol-1 bundle structure, environment pins, and H800 machine evidence."""
    batch_dir, bundle_dir = Path(batch_dir), Path(bundle_dir)
    try:
        batch = gpurun_run.load_batch(batch_dir)
    except Exception as err:
        raise BundleError(f'invalid batch request: {err}') from err
    _require(
        batch['batch_id'] == BATCH_ID and batch['mode'] == 'dist',
        f"unexpected batch_id {batch['batch_id']!r} or mode {batch['mode']!r}",
    )
    _require((bundle_dir / 'DONE').is_file(), 'incomplete bundle: missing DONE file')
    manifest = _load_json(bundle_dir / 'manifest.json', 'manifest.json')
    env_info = _load_json(bundle_dir / 'env.json', 'env.json')

    _require(
        manifest.get('protocol') == 1
        and manifest.get('mode') == 'dist'
        and manifest.get('batch_id') == BATCH_ID,
        'manifest protocol/mode/batch_id does not match request',
    )
    _require(not manifest.get('limits_exceeded'), 'bundle exceeded protocol size limits')
    if request_commit is not None:
        _require(bool(HEX40.fullmatch(request_commit)), 'request_commit must be a 40-hex SHA')
        _require(
            manifest.get('request_commit') == request_commit,
            f"request_commit mismatch: expected {request_commit}, got {manifest.get('request_commit')!r}",
        )
    _require(isinstance(manifest.get('tests'), dict), 'manifest.tests must be an object')

    expected_ids = {t['id'] for t in batch['tests']}
    recorded_ids = set(manifest['tests'].keys())
    _require(
        recorded_ids == expected_ids,
        f'manifest test set {sorted(recorded_ids)} != request {sorted(expected_ids)}',
    )

    if 'ok' in manifest['tests'].values():
        _require(not manifest.get('env_mismatch'), f"env_mismatch non-empty: {manifest.get('env_mismatch')}")
        reasons = gpurun_env.mismatches(batch['requires'], env_info)
        _require(not reasons, f'env.json fails batch requires: {reasons}')
        _require(env_info.get('nodes') == 1, f"single-host batch requires env.nodes == 1, got {env_info.get('nodes')!r}")
        versions = env_info.get('versions', {})
        missing_versions = [name for name in REQUIRED_VERSIONS if not versions.get(name)]
        _require(not missing_versions, f'env.json missing software versions: {missing_versions}')
        missing_fields = [name for name in REQUIRED_MACHINE_FIELDS if not env_info.get(name)]
        _require(not missing_fields, f'env.json missing machine fields: {missing_fields}')
        gpus = env_info.get('gpus', [])
        req_gpus = batch['requires']['gpus']
        _require(
            len(gpus) >= req_gpus
            and all('H800' in g.get('name', '') and g.get('sm') == 90 for g in gpus[:req_gpus]),
            'env.json missing H800 sm_90 GPU evidence',
        )
    return batch, manifest, env_info


def _validate_test_meta(test, test_dir, manifest_status):
    meta = _load_json(test_dir / 'meta.json', f"{test['id']}/meta.json")
    _require(
        meta.get('status') == manifest_status,
        f"{test['id']}: manifest status {manifest_status!r} != meta status {meta.get('status')!r}",
    )
    if manifest_status == 'skipped_env':
        return meta, {}

    _require(
        meta.get('topology') is None and 'logical_nodes' not in meta and 'local_ranks' not in meta,
        f"{test['id']}: single-node test must not carry logical-nodes topology fields",
    )
    expected_inputs = {
        spec['name']: {'expected_sha256': spec['sha256'], 'sha256': spec['sha256'], 'match': True}
        for spec in test['inputs']
    }
    if manifest_status != 'ok':
        return meta, {}

    _require(meta.get('inputs') == expected_inputs, f"{test['id']}: input hash check mismatch in meta.json")
    _require(
        meta.get('ranks') == test['ranks'] and meta.get('launcher') == test['launcher'],
        f"{test['id']}: unexpected ranks or launcher in meta.json",
    )
    _require(
        test['repeats'] >= MIN_REPEATS
        and meta.get('repeats') == test['repeats']
        and isinstance(meta.get('runs'), list)
        and len(meta['runs']) == test['repeats'],
        f"{test['id']}: repeat count must be >= {MIN_REPEATS} and match request",
    )

    seen = defaultdict(Counter)
    loaded = {}
    for rep_idx, record in enumerate(meta['runs']):
        _require(
            record.get('status') == 'ok'
            and record.get('exit_code') == 0
            and record.get('rank_status') == ['ok'] * test['ranks'],
            f"{test['id']}: repeat {rep_idx} not ok in meta.json",
        )
        outputs = record.get('outputs')
        _require(isinstance(outputs, dict), f"{test['id']}: missing outputs map in repeat {rep_idx}")
        for rank in range(test['ranks']):
            for spec in test['outputs']:
                key = f"rank{rank}/{spec['name']}"
                digest = outputs.get(key)
                _require(
                    isinstance(digest, str) and bool(HEX64.fullmatch(digest)),
                    f"{test['id']}: invalid output sha256 for {key} repeat {rep_idx}",
                )
                seen[key][digest] += 1
                if (key, digest) not in loaded:
                    tpath = test_dir / 'out' / key / (digest + '.tensor')
                    _require(tpath.is_file(), f"{test['id']}: missing tensor file {tpath.name} for {key}")
                    try:
                        tensor = tensorfile.read(tpath, digest)
                    except (OSError, ValueError) as err:
                        raise BundleError(f"{test['id']}: corrupt tensor for {key}: {err}") from err
                    _require(
                        tensor.dtype == spec['dtype'] and list(tensor.shape) == spec['shape'],
                        f"{test['id']}: wrong dtype/shape for {key}",
                    )
                    loaded[key, digest] = tensor

    distinct = meta.get('distinct')
    _require(
        isinstance(distinct, dict) and {k: dict(v) for k, v in seen.items()} == distinct,
        f"{test['id']}: distinct repeat counts disagree with runs",
    )
    return meta, loaded


def _regenerate_inputs(test):
    regen = {}
    for spec in test['inputs']:
        tensor = _generate_cached(spec['dtype'], spec['shape'], spec['gen'])
        _require(
            tensor.sha256() == spec['sha256'],
            f"{test['id']}: regenerated input {spec['name']} sha256 mismatch",
        )
        regen[spec['name']] = tensor
    return regen


def _judge_execution_test(test, meta, loaded, regen_inputs):
    launch = test['launch']
    ranks = test['ranks']
    variant = launch['variant']
    block_m = launch['BLOCK_M']
    num_experts = launch['num_experts']
    ntokens = launch['ntokens_per_rank'] * ranks
    m_total = ntokens * launch['topk']
    ntiles_pad_approx = _cdiv(m_total, block_m) + num_experts

    errors = []
    classes = set()
    rank_reports = {}

    strict_repeat_keys = ('c', 'ntiles', 'expert_ids', 'launch_mode')
    for rank in range(ranks):
        r_errors = []
        r_report = {'outputs': {}}

        for name in strict_repeat_keys:
            key = f'rank{rank}/{name}'
            digests = list(meta['distinct'][key].keys())
            r_report['outputs'][name] = {
                'distinct_count': len(digests),
                'repeat_bit_identical': len(digests) == 1,
            }
            if len(digests) != 1:
                r_errors.append(
                    f"{test['id']} rank {rank}: {name} not bit-identical across {test['repeats']} repeats "
                    f'({len(digests)} distinct hashes)'
                )
                classes.add('nondeterminism')

        for name in ('sorted_token_ids', 'tiled_m'):
            key = f'rank{rank}/{name}'
            digests = list(meta['distinct'][key].keys())
            r_report['outputs'][name] = {
                'distinct_count': len(digests),
                'repeat_bit_identical': len(digests) == 1,
            }

        # Check launch_mode on every distinct observation (already gated to 1 above).
        lm_digests = list(meta['distinct'][f'rank{rank}/launch_mode'].keys())
        lm_vals = _unpack_int32(loaded[f'rank{rank}/launch_mode', lm_digests[0]])
        r_report['launch_mode'] = lm_vals
        lm_errs = _check_launch_mode(lm_vals, test_id=test['id'], rank=rank, ranks=ranks, variant=variant)
        if lm_errs:
            r_errors.extend(lm_errs)
            classes.add('environment')

        # Check routing tables on EVERY repeat so per-repeat (sorted_token_ids, tiled_m, expert_ids, ntiles) align.
        routing_ref = host_routing_reference(regen_inputs['topk_ids'], rank, ranks, num_experts, block_m)
        checked_routing_tuples = set()
        for rep_idx, rec in enumerate(meta['runs']):
            outs = rec['outputs']
            tup = (
                outs[f'rank{rank}/sorted_token_ids'],
                outs[f'rank{rank}/expert_ids'],
                outs[f'rank{rank}/tiled_m'],
                outs[f'rank{rank}/ntiles'],
            )
            if tup in checked_routing_tuples:
                continue
            checked_routing_tuples.add(tup)
            rt_errs = verify_routing_tables(
                loaded[f'rank{rank}/sorted_token_ids', tup[0]],
                loaded[f'rank{rank}/expert_ids', tup[1]],
                loaded[f'rank{rank}/tiled_m', tup[2]],
                loaded[f'rank{rank}/ntiles', tup[3]],
                routing_ref,
                block_m,
                ntiles_pad_approx,
            )
            if rt_errs:
                for msg in rt_errs:
                    r_errors.append(f"{test['id']} rank {rank} repeat {rep_idx}: {msg}")
                classes.add('routing')
        r_report['routing'] = {
            'expected_ntiles': routing_ref.ntiles,
            'expected_m_pad': routing_ref.m_pad,
            'distinct_routing_tuples': len(checked_routing_tuples),
            'passed': not any('routing' in c for c in classes) and not any(
                any(tok in e for tok in ('ntiles', 'expert_ids', 'tiled_m', 'sorted_token_ids', 'tile ', 'slot '))
                for e in r_errors
                if 'not bit-identical' not in e
            ),
        }

        # Compare grouped-GEMM output c byte-for-byte against the exact host grouped-GEMM reference.
        ref_c = host_grouped_gemm_reference(regen_inputs['A'], regen_inputs['B'], regen_inputs['topk_ids'], rank)
        c_sentinel = next(s['sentinel'] for s in test['outputs'] if s['name'] == 'c')
        c_digests = list(meta['distinct'][f'rank{rank}/c'].keys())
        c_checks_all = []
        for digest in c_digests:
            gpu_c = loaded[f'rank{rank}/c', digest]
            checks = _compare_exact_fp16(gpu_c, ref_c, c_sentinel)
            c_checks_all.append({'sha256': digest, 'checks': checks})
            if not checks['passed']:
                classes.add('value_mismatch')
                r_errors.append(
                    f"{test['id']} rank {rank}: c byte-for-byte mismatch against exact host reference "
                    f"(mismatched_elements={checks['mismatched_elements']}, "
                    f"sentinel_elements={checks['sentinel_elements']}, "
                    f"nan_inf={checks['nan_inf']}, max_abs={checks['max_abs']})"
                )
        r_report['gemm'] = {
            'ref_sha256': ref_c.sha256(),
            'exact_byte_comparison': True,
            'comparisons': c_checks_all,
        }

        rank_reports[f'rank{rank}'] = r_report
        errors.extend(r_errors)

    return errors, sorted(classes), rank_reports


def _judge_refusal_test(test, meta, loaded):
    launch = test['launch']
    ranks = test['ranks']
    errors = []
    classes = set()
    rank_reports = {}

    for rank in range(ranks):
        key = f'rank{rank}/refusal'
        digests = list(meta['distinct'][key].keys())
        r_errors = []
        if len(digests) != 1:
            r_errors.append(
                f"{test['id']} rank {rank}: refusal output not bit-identical across {test['repeats']} repeats "
                f'({len(digests)} distinct hashes)'
            )
            classes.add('nondeterminism')
        values_list = []
        for digest in digests:
            vals = _unpack_int32(loaded[key, digest])
            values_list.append(vals)
            ref_errs = _check_refusal(
                vals, test_id=test['id'], rank=rank, ranks=ranks,
                k_dim=launch['K'], block_k=launch['BLOCK_K'],
            )
            if ref_errs:
                r_errors.extend(ref_errs)
                classes.add('refusal')
        rank_reports[f'rank{rank}'] = {
            'distinct_count': len(digests),
            'repeat_bit_identical': len(digests) == 1,
            'observed': values_list,
        }
        errors.extend(r_errors)

    return errors, sorted(classes), rank_reports


def judge_bundle(batch_dir, bundle_dir, request_commit=None):
    """Judge a complete `d6-ag-group-gemm-001` GPU result bundle."""
    batch, manifest, env_info = validate_and_load_bundle(batch_dir, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as error:
        raise BundleError(str(error)) from error

    bundle_dir = Path(bundle_dir)
    test_reports = []
    all_ok = True

    for test in batch['tests']:
        tid = test['id']
        variant = test['launch']['variant']
        status = manifest['tests'][tid]
        meta, loaded = _validate_test_meta(test, bundle_dir / tid, status)

        if status == 'skipped_env':
            entry = {
                'id': tid,
                'variant': variant,
                'gpu_status': status,
                'verdict': 'skipped_env',
                'classes': ['environment'],
                'errors': [f'{tid}: skipped_env ({meta.get("reasons", [])})'],
                'ranks': {},
            }
            all_ok = False
        elif status == 'input_mismatch':
            entry = {
                'id': tid,
                'variant': variant,
                'gpu_status': status,
                'verdict': 'mismatch',
                'classes': ['environment'],
                'errors': [f'{tid}: GPU side reported input_mismatch'],
                'ranks': {},
            }
            all_ok = False
        elif status == 'timeout':
            entry = {
                'id': tid,
                'variant': variant,
                'gpu_status': status,
                'verdict': 'mismatch',
                'classes': ['liveness'],
                'errors': [f'{tid}: GPU launch timed out'],
                'ranks': {},
            }
            all_ok = False
        elif status != 'ok':
            entry = {
                'id': tid,
                'variant': variant,
                'gpu_status': status,
                'verdict': 'mismatch',
                'classes': ['runtime'],
                'errors': [f'{tid}: GPU launch ended with {status}'],
                'ranks': {},
            }
            all_ok = False
        else:
            errors = []
            classes = []
            a8_errs = a8_link_failures(batch, test, meta)
            if a8_errs:
                errors.extend(f'{tid}: {msg}' for msg in a8_errs)
                classes.append('a8')

            if variant == 'repaired_refusal':
                t_errs, t_classes, rank_reports = _judge_refusal_test(test, meta, loaded)
            else:
                regen = _regenerate_inputs(test)
                t_errs, t_classes, rank_reports = _judge_execution_test(test, meta, loaded, regen)

            errors.extend(t_errs)
            classes = sorted(set(classes) | set(t_classes))
            passed = not errors
            if not passed:
                all_ok = False
            entry = {
                'id': tid,
                'variant': variant,
                'gpu_status': status,
                'verdict': 'pass' if passed else 'mismatch',
                'classes': classes,
                'errors': errors,
                'ranks': rank_reports,
            }

        test_reports.append(entry)

    return all_ok, {
        'batch_id': BATCH_ID,
        'ok': all_ok,
        'request_commit': manifest.get('request_commit'),
        'caveat': 'A GPU pass shows nothing about race freedom; exact integer inputs make FP16 grouped-GEMM exact so c is checked byte-for-byte (FP rounding claims belong to #1677-#1691).',
        'tests': test_reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', nargs='?', help='Path to results/d6-ag-group-gemm-001 directory')
    parser.add_argument('--batch', default=str(HERE), help='Path to request batch directory')
    parser.add_argument('--request-commit', help='Expected 40-hex request_commit in manifest.json')
    parser.add_argument('--json', action='store_true', help='Print JSON report')
    parser.add_argument('--write-batch', action='store_true', help='Write canonical batch.json to --batch and exit')
    args = parser.parse_args(argv)

    if args.write_batch:
        spec = build_batch_spec()
        out_path = Path(args.batch) / 'batch.json'
        out_path.write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
        print(f'wrote {out_path}')
        return 0

    if not args.bundle:
        parser.error('bundle path is required unless --write-batch is set')

    try:
        ok, report = judge_bundle(args.batch, args.bundle, request_commit=args.request_commit)
    except BundleError as err:
        if args.json:
            print(json.dumps({'batch_id': BATCH_ID, 'ok': False, 'bundle_error': str(err)}, indent=2))
        else:
            print(f'bundle error: {err}', file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for entry in report['tests']:
            print(f"{entry['id']}: {entry['verdict'].upper()} (gpu_status={entry['gpu_status']})")
            for err in entry['errors']:
                print(f'  - {err}')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
