#!/usr/bin/env python3
"""Generate bench/equiv/speedup/results.md from raw GPU result bundles (#259).

Reads the shared V3 plan (`bench/equiv/speedup/manifest.json`) and the Batch I
K-L, K-S, and MoE GPU batch manifests (`experiments/interp_gpu/batches/*/batch.json`),
extracts trust assumptions directly from each Lean proof, validates every supplied
protocol-1 (`v3-agree-001`, `v3-timing-001`, `v3-dist-001`, and Batch I K-L / K-S /
MoE) and protocol-2 (`v3-t07-timing-001`, `v3-t08-timing-001`) raw result bundle,
and renders a deterministic Markdown results table.

Enforces two non-negotiable invariants:
1. No number without a bundle: any V3 pair or Batch I batch lacking a validated
   raw result bundle on disk is rendered as `pending GPU run` with zero measured
   numbers.
2. Speedup ratios are always withheld: every row's Speedup cell is strictly
   `withheld (owner sign-off on #258 pending)`, even when `--references` is
   supplied. No claim is made beyond the measured configuration.
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
EQUIV_SCRIPTS_DIR = SCRIPTS_DIR / 'equiv'
BATCHES_DIR = REPO_ROOT / 'experiments/interp_gpu/batches'
ASSUMPTIONS_LEAN = REPO_ROOT / 'VeriTile/Dist/Assumptions.lean'
DEFAULT_OUTPUT = REPO_ROOT / 'bench/equiv/speedup/results.md'

for _p in (str(SCRIPTS_DIR), str(EQUIV_SCRIPTS_DIR), str(BATCHES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v3_batches as batches  # noqa: E402
import v3_judge as judge  # noqa: E402

WITHHELD_SPEEDUP = 'withheld (owner sign-off on #258 pending)'
PENDING_GPU_RUN = 'pending GPU run'
PRODUCER_LEAN_INTERP = 'lean_interp'
PRODUCER_PYTHON_CROSSCHECK = 'python_crosscheck'
PRODUCER_EXPLICIT_DIR = 'explicit_dir'
VALID_REFERENCE_PRODUCERS = (
    PRODUCER_LEAN_INTERP,
    PRODUCER_PYTHON_CROSSCHECK,
    PRODUCER_EXPLICIT_DIR,
)
BUNDLE_OPTIONS = (*batches.IDS, *batches.RANK_REQUESTS)
PAIR_TIMING_OPTION = {'V3.1': 'timing', 'V3.7': 't07', 'V3.8': 't08'}
PAIR_TIMED_CASE = {'V3.1': 'V3.1/normal', 'V3.7': 'V3.7/normal', 'V3.8': 'V3.8/normal'}
PAIR_REPORT_REL = {
    'V3.1': '../softmax_fusion/REPORT.md',
    'V3.7': '../ag_gemm_overlap/REPORT.md',
    'V3.8': '../gemm_rs_overlap/REPORT.md',
}

# Provenance pins (commits only — zero measured numbers!) for the five already-judged
# V3 raw bundles on the orphan `gpu-results` branch. When `--check` or `--output` is
# invoked without explicit bundle directories (and without `--no-git-bundles`), these
# raw bundles are extracted from Git and validated fresh through `v3_judge.py`.
PINNED_V3_BUNDLES: dict[str, dict[str, str]] = {
    'agree': {
        'batch_id': 'v3-agree-001',
        'request_commit': '923c13ba945be16bcc1a0c530fdefc73c4581c27',
        'results_commit': '9cf1c9501f8f43f3bfec1df85ae19857aae70a2f',
    },
    'timing': {
        'batch_id': 'v3-timing-001',
        'request_commit': '923c13ba945be16bcc1a0c530fdefc73c4581c27',
        'results_commit': 'a41336dc54b7ea176761d50adf0f4cc186f7ae83',
    },
    'dist': {
        'batch_id': 'v3-dist-001',
        'request_commit': '44cd149d0aacf2b1053fabd9c46d0a9d755ae8f0',
        'results_commit': '7872ac3f4076f21be3517626432493498cecf61b',
    },
    't07': {
        'batch_id': 'v3-t07-timing-001',
        'request_commit': '923c13ba945be16bcc1a0c530fdefc73c4581c27',
        'results_commit': '7d3daababd49cd256ef67bc1cf0682db6dada144',
    },
    't08': {
        'batch_id': 'v3-t08-timing-001',
        'request_commit': '923c13ba945be16bcc1a0c530fdefc73c4581c27',
        'results_commit': '83199d602e7affd0076ca0ff89db386d44f92e4e',
    },
}

# Batch I K-L (#2319), K-S (#2315 + #2318), and MoE (#2331) GPU batches.
# No raw `gpu-results` bundles exist yet, so each row renders as `pending GPU run`
# with zero fabricated numbers until a validated raw bundle is supplied via
# `--bundles-dir <dir>` or `--batch-bundle <batch-id>=<dir>`.
BATCH_I_SPECS: tuple[dict[str, object], ...] = (
    # K-L (#2319 / #235)
    {
        'family': 'K-L',
        'batch_id': 'tilelang-examples-001',
        'report': 'bench/equiv/examples/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.Equiv.Examples.Elementwise.vectorAdd_crossFrontend_equiv',
             'bench/equiv/examples/Elementwise.lean'),
            ('VeriTile.Bench.Equiv.Examples.Reduce.rowWiseSum_crossFrontend_equiv',
             'bench/equiv/examples/Reduce.lean'),
            ('VeriTile.Bench.Equiv.Examples.Softmax.onlineSoftmax_crossFrontend_equiv',
             'bench/equiv/examples/Softmax.lean'),
        ),
    },
    {
        'family': 'K-L',
        'batch_id': 'tilelang-examples-triton-001',
        'report': 'bench/equiv/examples/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.Equiv.Examples.Elementwise.vectorAdd_crossFrontend_equiv',
             'bench/equiv/examples/Elementwise.lean'),
            ('VeriTile.Bench.Equiv.Examples.Reduce.rowWiseSum_crossFrontend_equiv',
             'bench/equiv/examples/Reduce.lean'),
            ('VeriTile.Bench.Equiv.Examples.Softmax.onlineSoftmax_crossFrontend_equiv',
             'bench/equiv/examples/Softmax.lean'),
        ),
    },
    {
        'family': 'K-L',
        'batch_id': 'tilelang-examples-agree-001',
        'report': 'bench/equiv/examples/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.Equiv.Examples.Elementwise.vectorAddCommuted_crossFrontend_equiv',
             'bench/equiv/examples/Elementwise.lean'),
            ('VeriTile.Bench.Equiv.Examples.Elementwise.fusedSiLU_crossFrontend_equiv',
             'bench/equiv/examples/Elementwise.lean'),
            ('VeriTile.Bench.Equiv.Examples.Elementwise.fusedSwiglu_crossFrontend_equiv',
             'bench/equiv/examples/Elementwise.lean'),
        ),
    },
    # K-S (#2315 + #2318 / #297)
    {
        'family': 'K-S',
        'batch_id': 'ks-allgather-gemm-001',
        'report': 'bench/tilelang/overlap/allgather_gemm/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.TileScale.AllGatherGemm.Proof.fixed_correct',
             'bench/tilelang/overlap/allgather_gemm_proof/RealCorrect.lean'),
        ),
    },
    {
        'family': 'K-S',
        'batch_id': 'ks-xfe-ag-gemm-t07-001',
        'report': 'bench/equiv/overlap/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.Equiv.Overlap.AllGatherGemm.t07_tileScale_agGemm_distCrossFrontendEquiv',
             'bench/equiv/overlap/AllGatherGemm.lean'),
        ),
    },
    {
        'family': 'K-S',
        'batch_id': 'ks-gemm-rs-001',
        'report': 'bench/tilelang/overlap/gemm_reducescatter/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.TileScale.GemmReduceScatter.two_phase',
             'bench/tilelang/overlap/gemm_reducescatter_proof/Correct.lean'),
        ),
    },
    {
        'family': 'K-S',
        'batch_id': 'ks-xfe-gemm-rs-t08-001',
        'report': 'bench/equiv/overlap/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.Equiv.Overlap.GemmReduceScatter.t08_ringN_tileScale_distCrossFrontendEquiv',
             'bench/equiv/overlap/GemmReduceScatter.lean'),
        ),
    },
    {
        'family': 'K-S',
        'batch_id': 'ks-ag-group-gemm-001',
        'report': 'bench/equiv/moe_allgather_group_gemm/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.TileScale.GroupGemm.rank_equiv',
             'bench/equiv/moe_allgather_group_gemm/Equiv.lean'),
        ),
    },
    {
        'family': 'K-S',
        'batch_id': 'ks-p2p-001',
        'report': 'bench/dist/p2p/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.P2P.checked_copy',
             'bench/dist/p2p/Kernels.lean'),
        ),
    },
    # MoE (#2331 / #197)
    {
        'family': 'MoE',
        'batch_id': 'tilescale-moe-001',
        'report': 'bench/equiv/moe_all_to_all/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.Equiv.MoeAllToAll.triton_tilescale_all_to_all_crossFrontendEquiv',
             'bench/equiv/moe_all_to_all/Equiv.lean'),
            ('VeriTile.Bench.Equiv.MoeReduceRS.tritonDist_equiv_tileScale_crossFrontend',
             'bench/equiv/moe_reduce_rs/Equiv.lean'),
            ('VeriTile.Bench.Equiv.MoeVdev2DOffset.tritonDist_tileScale_distCrossFrontendEquiv',
             'bench/equiv/moe_vdev_2d_offset/Equiv.lean'),
        ),
    },
    {
        'family': 'MoE',
        'batch_id': 'tilescale-moe-xfe-001',
        'report': 'bench/equiv/moe_reduce_rs/REPORT.md',
        'theorems': (
            ('VeriTile.Bench.Equiv.MoeAllToAll.triton_tilescale_all_to_all_crossFrontendEquiv',
             'bench/equiv/moe_all_to_all/Equiv.lean'),
            ('VeriTile.Bench.Equiv.MoeReduceRS.tritonDist_equiv_tileScale_crossFrontend',
             'bench/equiv/moe_reduce_rs/Equiv.lean'),
            ('VeriTile.Bench.Equiv.MoeVdev2DOffset.tritonDist_tileScale_distCrossFrontendEquiv',
             'bench/equiv/moe_vdev_2d_offset/Equiv.lean'),
        ),
    },
)

BATCH_I_BY_ID: dict[str, dict[str, object]] = {
    str(spec['batch_id']): spec for spec in BATCH_I_SPECS
}


def _rel_from_results(repo_root: Path, target_relpath: str) -> str:
    """Return a POSIX Markdown link path relative to bench/equiv/speedup/."""
    base_dir = repo_root / 'bench/equiv/speedup'
    target = repo_root / target_relpath
    if not target.is_file():
        raise FileNotFoundError(f'referenced repository file not found: {target_relpath}')
    return Path(os.path.relpath(target, base_dir)).as_posix()


def load_assumption_labels(assumptions_path: Path = ASSUMPTIONS_LEAN) -> dict[str, str]:
    """Map Assumption.<ident> names to their registered PrimitiveSources A-IDs."""
    text = assumptions_path.read_text(encoding='utf-8')
    labels: dict[str, str] = {}
    pattern = re.compile(
        r'Assumption\.([A-Za-z0-9_]+)\s*\(\s*"[^"]*?PrimitiveSources\.md §7 (A\d+)',
        re.DOTALL,
    )
    for ident, aid in pattern.findall(text):
        labels[ident] = aid
    return labels


def theorem_assumptions(
    repo_root: Path,
    proof_relpath: str,
    theorem_full_name: str,
    labels: dict[str, str] | None = None,
) -> list[str]:
    """Extract explicit `Assumption.<ident>` premises and pinned `#print_trust_assumptions`."""
    proof_path = repo_root / proof_relpath
    text = proof_path.read_text(encoding='utf-8')
    short_name = theorem_full_name.rsplit('.', 1)[-1]
    match = re.search(rf'(?m)^(?:private\s+|protected\s+)?theorem\s+{re.escape(short_name)}\b', text)
    if not match:
        raise ValueError(f'theorem {short_name!r} not found in {proof_relpath}')
    rest = text[match.start():]
    assign = rest.find(':=')
    header = rest if assign == -1 else rest[:assign]
    if labels is None:
        labels = load_assumption_labels(repo_root / 'VeriTile/Dist/Assumptions.lean')
    found: list[str] = []

    def _add_ident(ident: str) -> None:
        aid = labels.get(ident)
        formatted = f'{aid} (`{ident}`)' if aid else f'`{ident}`'
        if formatted not in found:
            found.append(formatted)

    for ident in re.findall(r'\bAssumption\.([A-Za-z0-9_]+)\b', header):
        _add_ident(ident)

    # Also read pinned `#guard_msgs in #print_trust_assumptions <short_name>` blocks
    # so transitive trust assumptions are surfaced accurately without hardcoding.
    guard_pat = re.compile(
        r'/--\s*\ninfo:\s*Trust assumptions used by '
        + re.escape(short_name)
        + r':\s*\n(.*?)-/\s*\n#guard_msgs\s+in\s*\n?#print_trust_assumptions\s+'
        + re.escape(short_name)
        + r'\b',
        re.DOTALL,
    )
    guard_match = guard_pat.search(text)
    if guard_match:
        for raw_line in guard_match.group(1).splitlines():
            line = raw_line.strip()
            if not line or line == 'none':
                continue
            ident = line.split()[0]
            if re.fullmatch(r'[A-Za-z0-9_]+', ident):
                _add_ident(ident)
    return found


def _validate_sha40(value: str | None, flag: str) -> str | None:
    if value is None:
        return None
    if not re.fullmatch(r'[0-9a-f]{40}', value):
        raise ValueError(f'{flag} must be a 40-character lowercase hex SHA, got {value!r}')
    return value


def _ms(seconds: float) -> str:
    return f'{seconds * 1000.0:.5f}'


def _v1_timing_stats(test: dict, meta: dict) -> dict[str, dict[str, float]]:
    judge.medians(test, meta)
    out: dict[str, dict[str, float]] = {}
    for side in judge.SIDES:
        samples = sorted(meta['timing'][side]['wall_times_s'])
        out[side] = {
            'median_s': samples[25],
            'p25_s': samples[12],
            'p75_s': samples[38],
            'min_s': samples[0],
            'max_s': samples[-1],
        }
    return out


def _v2_timing_stats(test: dict, meta: dict, machine: dict) -> dict[str, object]:
    records = judge.rank_samples(test, meta, machine)
    summaries = judge.rank_summary(records)
    by_side: dict[str, dict[str, float]] = {}
    per_rank: list[tuple[int, float, float]] = []
    for side, (med, p25, p75) in zip(judge.SIDES, summaries):
        samples = sorted(map(max, zip(*(r['timing'][side]['wall_times_s'] for r in records))))
        by_side[side] = {
            'median_s': med,
            'p25_s': p25,
            'p75_s': p75,
            'min_s': samples[0],
            'max_s': samples[-1],
        }
    for r in records:
        per_rank.append((
            r['rank'],
            median(r['timing']['original']['wall_times_s']),
            median(r['timing']['candidate']['wall_times_s']),
        ))
    return {'sides': by_side, 'per_rank': per_rank, 'ranks': test['ranks']}


def _format_env_summary(machine: dict, gpu_count: int) -> str:
    gpu_name = machine['gpus'][0]['name']
    sm = machine['gpus'][0]['sm']
    versions = machine['versions']
    parts = [
        f'{gpu_count}× {gpu_name} (`sm_{sm}`)',
        f'driver `{machine["driver"]}`',
        f'CUDA `{machine["cuda"]}`',
        f'Python `{machine["python"]}`',
        f'torch `{versions["torch"]}`',
    ]
    if versions.get('triton'):
        parts.append(f'Triton `{versions["triton"]}`')
    if versions.get('tilelang'):
        parts.append(f'TileLang `{versions["tilelang"]}`')
    if versions.get('triton_dist'):
        parts.append(f'triton-dist `{versions["triton_dist"]}`')
    if versions.get('nvshmem_library') and versions.get('triton_dist'):
        parts.append(f'NVSHMEM `{versions["nvshmem_library"]}` (bindings `{versions.get("nvshmem_bindings")}`)')
    return ', '.join(parts)


def _pair_config_summary(pair: dict) -> str:
    pid = pair['id']
    launch = pair['launch']
    if pid == 'V3.1':
        return (
            f'1 GPU (`triton`), normal case 256×256 fp32 (`B={launch["B"]}`, '
            f'`num_warps={launch["num_warps"]}`, `exp_roundtrip={launch["exp_roundtrip"]}`), '
            '10 warm-ups / 51 repeats (original then candidate)'
        )
    if pid == 'V3.7':
        return (
            f'2 GPUs (`triton-dist`, 1 node), normal case `rows=128`, `N_per_rank={launch["N_per_rank"]}`, '
            f'`K={launch["K"]}` fp16 (`NUM_SMS={launch["NUM_SMS"]}`, `BLOCK=128×128×64`), '
            'protocol 2, 10 warm-ups / 51 pairs (slowest rank per iteration)'
        )
    if pid == 'V3.8':
        return (
            f'4 GPUs (`triton-dist`, 1 node ring), normal case logical 4×2 → physical '
            f'{launch["physical_M"]}×{launch["physical_N"]} `K=64` bf16 (`NUM_SMS={launch["NUM_SMS"]}`, '
            '`BLOCK=128×256×64`), protocol 2, 10 warm-ups / 51 pairs (slowest rank per iteration)'
        )
    return f'{pair["ranks"]} rank(s) (`{pair["environment"]}`)'


def _batch_i_config_summary(request: dict) -> str:
    req = request['requires']
    gpus = req['gpus']
    gpu_label = 'GPU' if gpus == 1 else 'GPUs'
    env = req['env']
    sm = req['sm']
    nodes = req.get('nodes', 1)
    mode = request['mode']
    protocol = request['protocol']
    test_count = len(request['tests'])
    return (
        f'{gpus} {gpu_label} (`{env}`, `sm_{sm}`, {nodes} node), '
        f'protocol {protocol} `{mode}`, {test_count} tests'
    )


def _load_and_validate_generic_bundle(
    bundle_dir: Path,
    request: dict,
    *,
    expected_request_commit: str | None = None,
    results_commit: str | None = None,
) -> dict[str, object]:
    """Validate a protocol-1/2 raw GPU result bundle against its batch.json manifest."""
    batch_id = request['batch_id']
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f'{batch_id}: bundle directory not found: {bundle_dir}')
    if not (bundle_dir / 'DONE').is_file():
        raise ValueError(f'{batch_id}: missing DONE marker in raw bundle')
    manifest_path = bundle_dir / 'manifest.json'
    env_path = bundle_dir / 'env.json'
    if not manifest_path.is_file():
        raise ValueError(f'{batch_id}: missing manifest.json in raw bundle')
    if not env_path.is_file():
        raise ValueError(f'{batch_id}: missing env.json in raw bundle')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    machine = json.loads(env_path.read_text(encoding='utf-8'))

    if manifest.get('batch_id') != batch_id:
        raise ValueError(f'{batch_id}: manifest batch_id mismatch ({manifest.get("batch_id")!r})')
    if manifest.get('mode') != request['mode']:
        raise ValueError(f'{batch_id}: manifest mode mismatch ({manifest.get("mode")!r} != {request["mode"]!r})')
    if manifest.get('protocol') != request['protocol']:
        raise ValueError(
            f'{batch_id}: manifest protocol mismatch ({manifest.get("protocol")!r} != {request["protocol"]!r})'
        )
    if manifest.get('env_mismatch'):
        raise ValueError(f'{batch_id}: raw bundle reported env_mismatch: {manifest["env_mismatch"]}')
    if manifest.get('limits_exceeded'):
        raise ValueError(f'{batch_id}: raw bundle reported limits_exceeded: {manifest["limits_exceeded"]}')

    req_commit = _validate_sha40(manifest.get('request_commit'), f'{batch_id} manifest.request_commit')
    if req_commit is None:
        raise ValueError(f'{batch_id}: manifest.request_commit missing')
    if expected_request_commit is not None:
        _validate_sha40(expected_request_commit, f'--batch-request-commit {batch_id}')
        if req_commit != expected_request_commit:
            raise ValueError(
                f'{batch_id}: request_commit {req_commit} != expected {expected_request_commit}'
            )
    _validate_sha40(results_commit, f'--batch-results-commit {batch_id}')

    if not isinstance(machine.get('gpus'), list) or len(machine['gpus']) < request['requires']['gpus']:
        raise ValueError(f'{batch_id}: env.json lists fewer GPUs than required')
    for key in ('driver', 'cuda', 'python', 'versions'):
        if key not in machine:
            raise ValueError(f'{batch_id}: env.json missing {key!r}')

    manifest_tests = manifest.get('tests')
    if not isinstance(manifest_tests, dict):
        raise ValueError(f'{batch_id}: manifest.tests must be a mapping')

    ok_count = 0
    failed_tests: list[tuple[str, str]] = []
    timing_sides: dict[str, dict[str, float]] | None = None
    for test in request['tests']:
        tid = test['id']
        if tid not in manifest_tests:
            raise ValueError(f'{batch_id}: test {tid!r} missing from manifest.tests')
        meta_path = bundle_dir / tid / 'meta.json'
        if not meta_path.is_file():
            raise ValueError(f'{batch_id}: missing {tid}/meta.json in raw bundle')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('id') != tid:
            raise ValueError(f'{batch_id}: meta.json id {meta.get("id")!r} != {tid!r}')
        status = meta.get('status')
        if status != manifest_tests[tid]:
            raise ValueError(f'{batch_id}: {tid} meta status {status!r} != manifest {manifest_tests[tid]!r}')
        if status == 'ok':
            ok_count += 1
            if request['mode'] == 'timing' and timing_sides is None:
                timing_sides = _v1_timing_stats(test, meta)
        else:
            failed_tests.append((tid, str(status)))

    return {
        'batch_id': batch_id,
        'mode': request['mode'],
        'protocol': request['protocol'],
        'request_commit': req_commit,
        'results_commit': results_commit,
        'machine': machine,
        'gpus_required': request['requires']['gpus'],
        'total_tests': len(request['tests']),
        'ok_count': ok_count,
        'failed_tests': failed_tests,
        'all_ok': ok_count == len(request['tests']) and not failed_tests,
        'timing_sides': timing_sides,
    }


def assert_no_unbacked_numbers(data: dict[str, object]) -> None:
    """Enforce that no measured number appears without a validated raw bundle and Speedup stays withheld."""
    pair_rows: list[dict[str, object]] = data['pair_rows']  # type: ignore[assignment]
    batch_i_rows: list[dict[str, object]] = data.get('batch_i_rows', [])  # type: ignore[assignment]
    bundle_meta: dict[str, dict[str, object]] = data['bundle_meta']  # type: ignore[assignment]

    for row in pair_rows:
        pid = str(row['id'])
        if row['speedup_cell'] != WITHHELD_SPEEDUP:
            raise ValueError(f'{pid}: Speedup cell must remain withheld ({WITHHELD_SPEEDUP!r})')
        t_opt = str(row['timing_opt'])
        a_opt = str(row['agree_mode'])
        if t_opt not in bundle_meta:
            if row['timing_sides'] is not None or row['median_cell'] != PENDING_GPU_RUN:
                raise ValueError(f'{pid}: timing numbers present without a validated raw timing bundle')
            if re.search(r'\d', str(row['median_cell'])):
                raise ValueError(f'{pid}: numeric digit in unbacked median_cell {row["median_cell"]!r}')
        if a_opt not in bundle_meta:
            if row['agree_summary'] != PENDING_GPU_RUN:
                raise ValueError(f'{pid}: GPU agreement status present without a validated raw agreement bundle')
            if re.search(r'\d', str(row['agree_summary'])):
                raise ValueError(f'{pid}: numeric digit in unbacked agree_summary {row["agree_summary"]!r}')

    for row in batch_i_rows:
        bid = str(row['batch_id'])
        if row['speedup_cell'] != WITHHELD_SPEEDUP:
            raise ValueError(f'{bid}: Speedup cell must remain withheld ({WITHHELD_SPEEDUP!r})')
        if not row['bundle_present']:
            if row['median_cell'] != PENDING_GPU_RUN or row['status_cell'] != PENDING_GPU_RUN:
                raise ValueError(f'{bid}: Batch I row without raw bundle must be {PENDING_GPU_RUN!r}')
            if row.get('provenance') is not None:
                raise ValueError(f'{bid}: Batch I row without raw bundle cannot have provenance')
            if re.search(r'\d', str(row['median_cell'])) or re.search(r'\d', str(row['status_cell'])):
                raise ValueError(f'{bid}: numeric digit in unbacked Batch I cells')


def evaluate_bundles(
    paths: dict[str, Path | None],
    *,
    references: Path | None = None,
    reference_producer: str | None = None,
    request_commit: str | None = None,
    request_commits: dict[str, str | None] | None = None,
    results_commits: dict[str, str | None] | None = None,
    batch_i_paths: dict[str, Path | None] | None = None,
    batch_i_request_commits: dict[str, str | None] | None = None,
    batch_i_results_commits: dict[str, str | None] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, object]:
    """Validate raw V3 and Batch I bundles and return structured per-row results."""
    if references is None:
        resolved_reference_producer: str | None = None
    else:
        resolved_reference_producer = reference_producer or PRODUCER_EXPLICIT_DIR
        if resolved_reference_producer not in VALID_REFERENCE_PRODUCERS:
            raise ValueError(
                f'invalid reference_producer {resolved_reference_producer!r}; '
                f'expected one of {VALID_REFERENCE_PRODUCERS}'
            )
    plan = json.loads((repo_root / 'bench/equiv/speedup/manifest.json').read_text(encoding='utf-8'))
    cases = {c['id']: c for p in plan['pairs'] for c in p['cases']}
    req_commits = request_commits or {}
    res_commits = results_commits or {}
    for opt, sha in res_commits.items():
        _validate_sha40(sha, f'--{opt}-results-commit')

    gpu_verdicts: dict[tuple[str, str], str] = {}
    ref_verdicts: dict[tuple[str, str], str] = {}
    bundle_meta: dict[str, dict[str, object]] = {}
    v1_timing: dict[str, dict[str, dict[str, float]]] = {}
    v2_timing: dict[str, dict[str, object]] = {}
    passed = True

    for request in batches.requests(plan):
        mode, batch_id = request['mode'], request['batch_id']
        batches.check(repo_root / 'experiments/interp_gpu/batches' / batch_id, request)
        path = paths.get(mode)
        if path is None:
            continue
        expected = req_commits.get(mode) or request_commit
        manifest, machine = judge.load_bundle(path, request, expected)
        bundle_meta[mode] = {
            'batch_id': batch_id,
            'request_commit': manifest['request_commit'],
            'results_commit': res_commits.get(mode),
            'machine': machine,
            'gpus_required': request['requires']['gpus'],
        }
        for test in request['tests']:
            case_id = test['id']
            meta = judge.test_meta(path, manifest, test)
            if meta['status'] != 'ok':
                passed = False
                gpu_verdicts[mode, case_id] = f'not run ({meta["status"]})'
                if references is not None:
                    ref_verdicts[mode, case_id] = f'not run ({meta["status"]})'
            elif mode == 'timing':
                v1_timing[case_id] = _v1_timing_stats(test, meta)
            else:
                # GPU agreement always records the GPU-only pair verdict (`pair match only`
                # when original == candidate, as judged in #2168 and #2199).
                gpu_verdict = judge.judge(path, test, meta, cases[case_id], None, request=request)
                gpu_verdicts[mode, case_id] = gpu_verdict
                passed &= gpu_verdict == 'pair match only'
                if references is not None:
                    ref_verdict = judge.judge(path, test, meta, cases[case_id], references, request=request)
                    ref_verdicts[mode, case_id] = ref_verdict
                    passed &= ref_verdict == 'agree'

    for opt, request in batches.rank_requests(plan):
        path = paths.get(opt)
        if path is None:
            continue
        test, = request['tests']
        case_id, batch_id = test['id'], request['batch_id']
        batches.check(repo_root / 'experiments/interp_gpu/batches' / batch_id, request)
        expected = req_commits.get(opt) or request_commit
        manifest, machine = judge.load_bundle(path, request, expected)
        meta = judge.test_meta(path, manifest, test)
        bundle_meta[opt] = {
            'batch_id': batch_id,
            'request_commit': manifest['request_commit'],
            'results_commit': res_commits.get(opt),
            'machine': machine,
            'gpus_required': request['requires']['gpus'],
        }
        if meta['status'] != 'ok':
            passed = False
            continue
        stats = _v2_timing_stats(test, meta, machine)
        if 'dist' in bundle_meta:
            prev_machine = bundle_meta['dist']['machine']
            judge.require(
                dict(prev_machine, gpus=prev_machine['gpus'][:test['ranks']])
                == dict(machine, gpus=machine['gpus'][:test['ranks']]),
                f'{batch_id} distributed agreement and timing environments differ',
            )
        v2_timing[case_id] = stats

    if 'agree' in bundle_meta and 'timing' in bundle_meta:
        judge.require(
            bundle_meta['agree']['machine'] == bundle_meta['timing']['machine'],
            'V3.1 agreement and timing environments differ',
        )

    labels = load_assumption_labels(repo_root / 'VeriTile/Dist/Assumptions.lean')
    pair_rows: list[dict[str, object]] = []
    for pair in plan['pairs']:
        pid = pair['id']
        agree_mode = 'dist' if pair['ranks'] > 1 else 'agree'
        timing_opt = PAIR_TIMING_OPTION[pid]
        timed_case = PAIR_TIMED_CASE[pid]
        has_agree_bundle = agree_mode in bundle_meta
        has_timing_bundle = timing_opt in bundle_meta

        gpu_case_verdicts = [
            (c['id'], gpu_verdicts.get((agree_mode, c['id']), PENDING_GPU_RUN))
            for c in pair['cases']
        ]
        ref_case_verdicts = [
            (c['id'], ref_verdicts.get((agree_mode, c['id']), 'not supplied'))
            for c in pair['cases']
        ]
        all_pair_match = has_agree_bundle and all(v == 'pair match only' for _, v in gpu_case_verdicts)
        all_agree_ref = has_agree_bundle and references is not None and all(v == 'agree' for _, v in ref_case_verdicts)

        if pid == 'V3.1':
            timing_sides = v1_timing.get(timed_case) if has_timing_bundle else None
            per_rank = None
        else:
            v2_entry = v2_timing.get(timed_case) if has_timing_bundle else None
            timing_sides = v2_entry['sides'] if v2_entry else None
            per_rank = v2_entry['per_rank'] if v2_entry else None

        assumptions = theorem_assumptions(repo_root, pair['proof'], pair['theorem'], labels)

        if not has_timing_bundle:
            median_cell = PENDING_GPU_RUN
        elif timing_sides is None:
            median_cell = 'not run (bundle status error)'
        else:
            o = timing_sides['original']
            c = timing_sides['candidate']
            median_cell = (
                f'`{_ms(o["median_s"])}` / `{_ms(c["median_s"])}` '
                f'(p25–p75 `{_ms(o["p25_s"])}–{_ms(o["p75_s"])}` / '
                f'`{_ms(c["p25_s"])}–{_ms(c["p75_s"])}`)'
            )
        speedup_cell = WITHHELD_SPEEDUP

        if not has_agree_bundle:
            gpu_agree_summary = PENDING_GPU_RUN
        elif all_pair_match:
            gpu_agree_summary = f'pair match only ({len(gpu_case_verdicts)}/{len(gpu_case_verdicts)} cases)'
        else:
            gpu_agree_summary = '; '.join(f'{cid}: {v}' for cid, v in gpu_case_verdicts)

        if not has_agree_bundle:
            interp_ref_summary = PENDING_GPU_RUN
        elif references is None:
            interp_ref_summary = 'not supplied (no interpreter reference)'
        elif all_agree_ref:
            interp_ref_summary = f'agree ({len(ref_case_verdicts)}/{len(ref_case_verdicts)} cases)'
        else:
            interp_ref_summary = '; '.join(f'{cid}: {v}' for cid, v in ref_case_verdicts)

        pair_rows.append({
            'id': pid,
            'report_rel': PAIR_REPORT_REL[pid],
            'theorem': pair['theorem'],
            'proof': pair['proof'],
            'proof_rel': '../' + pair['proof'].removeprefix('bench/equiv/'),
            'assumptions': assumptions,
            'assumptions_cell': ', '.join(assumptions) if assumptions else 'none',
            'agree_mode': agree_mode,
            'timing_opt': timing_opt,
            'timed_case': timed_case,
            'has_agree_bundle': has_agree_bundle,
            'has_timing_bundle': has_timing_bundle,
            'case_verdicts': ref_case_verdicts if references is not None else gpu_case_verdicts,
            'gpu_case_verdicts': gpu_case_verdicts,
            'ref_case_verdicts': ref_case_verdicts,
            'all_agree_ref': all_agree_ref,
            'all_pair_match': all_pair_match,
            'agree_summary': gpu_agree_summary,
            'interp_ref_summary': interp_ref_summary,
            'timing_sides': timing_sides,
            'per_rank': per_rank,
            'median_cell': median_cell,
            'speedup_cell': speedup_cell,
            'config_summary': _pair_config_summary(pair),
        })

    # Evaluate Batch I K-L, K-S, and MoE GPU batches.
    bi_paths = batch_i_paths or {}
    bi_req_commits = batch_i_request_commits or {}
    bi_res_commits = batch_i_results_commits or {}
    for bid in (*bi_paths.keys(), *bi_req_commits.keys(), *bi_res_commits.keys()):
        if bid not in BATCH_I_BY_ID:
            raise ValueError(f'unknown Batch I batch id: {bid!r}')

    batch_i_rows: list[dict[str, object]] = []
    batch_i_bundle_meta: list[dict[str, object]] = []
    for spec in BATCH_I_SPECS:
        family = str(spec['family'])
        bid = str(spec['batch_id'])
        batch_rel = f'experiments/interp_gpu/batches/{bid}/batch.json'
        judge_rel = f'experiments/interp_gpu/batches/{bid}/judge.py'
        batch_path = repo_root / batch_rel
        if not batch_path.is_file():
            raise FileNotFoundError(f'missing Batch I manifest: {batch_rel}')
        request = json.loads(batch_path.read_text(encoding='utf-8'))
        if request.get('batch_id') != bid:
            raise ValueError(f'{batch_rel}: batch_id {request.get("batch_id")!r} != {bid!r}')

        theorems_rendered: list[str] = []
        merged_assumptions: list[str] = []
        theorem_specs: tuple[tuple[str, str], ...] = spec['theorems']  # type: ignore[assignment]
        for thm_full, proof_rel in theorem_specs:
            proof_link = _rel_from_results(repo_root, proof_rel)
            theorems_rendered.append(f'[`{thm_full}`]({proof_link})')
            for a in theorem_assumptions(repo_root, proof_rel, thm_full, labels):
                if a not in merged_assumptions:
                    merged_assumptions.append(a)

        bundle_path = bi_paths.get(bid)
        if bundle_path is None:
            bundle_present = False
            provenance = None
            status_cell = PENDING_GPU_RUN
            median_cell = PENDING_GPU_RUN
        else:
            bundle_present = True
            expected_req = bi_req_commits.get(bid) or request_commit
            provenance = _load_and_validate_generic_bundle(
                bundle_path,
                request,
                expected_request_commit=expected_req,
                results_commit=bi_res_commits.get(bid),
            )
            batch_i_bundle_meta.append(provenance)
            ok_count = provenance['ok_count']
            total_tests = provenance['total_tests']
            if provenance['all_ok']:
                status_cell = f'bundle validated ({ok_count}/{total_tests} tests ok)'
            else:
                passed = False
                fail_str = ', '.join(f'{tid}: {st}' for tid, st in provenance['failed_tests'])  # type: ignore[union-attr]
                status_cell = f'bundle failed ({ok_count}/{total_tests} ok; {fail_str})'

            t_sides = provenance['timing_sides']
            if t_sides is not None:
                o = t_sides['original']  # type: ignore[index]
                c = t_sides['candidate']  # type: ignore[index]
                median_cell = (
                    f'`{_ms(o["median_s"])}` / `{_ms(c["median_s"])}` '
                    f'(p25–p75 `{_ms(o["p25_s"])}–{_ms(o["p75_s"])}` / '
                    f'`{_ms(c["p25_s"])}–{_ms(c["p75_s"])}`)'
                )
            else:
                median_cell = f'untimed (protocol-{request["protocol"]} `{request["mode"]}`; {ok_count}/{total_tests} ok)'

        batch_i_rows.append({
            'family': family,
            'batch_id': bid,
            'pair_label': f'{family} / `{bid}`',
            'batch_rel': _rel_from_results(repo_root, batch_rel),
            'judge_rel': _rel_from_results(repo_root, judge_rel),
            'report_rel': _rel_from_results(repo_root, str(spec['report'])),
            'theorems_cell': '; '.join(theorems_rendered),
            'theorems': theorem_specs,
            'assumptions': merged_assumptions,
            'assumptions_cell': ', '.join(merged_assumptions) if merged_assumptions else 'none',
            'mode': request['mode'],
            'protocol': request['protocol'],
            'test_count': len(request['tests']),
            'config_summary': _batch_i_config_summary(request),
            'bundle_lookup': f'`results/{bid}`',
            'bundle_present': bundle_present,
            'provenance': provenance,
            'status_cell': status_cell,
            'median_cell': median_cell,
            'speedup_cell': WITHHELD_SPEEDUP,
        })

    data: dict[str, object] = {
        'passed': passed,
        'pair_rows': pair_rows,
        'batch_i_rows': batch_i_rows,
        'bundle_meta': bundle_meta,
        'batch_i_bundle_meta': batch_i_bundle_meta,
        'has_references': references is not None,
        'reference_producer': resolved_reference_producer,
    }
    assert_no_unbacked_numbers(data)
    return data


def render_markdown(data: dict[str, object]) -> str:
    """Render deterministic Markdown for bench/equiv/speedup/results.md."""
    assert_no_unbacked_numbers(data)
    pair_rows: list[dict[str, object]] = data['pair_rows']  # type: ignore[assignment]
    batch_i_rows: list[dict[str, object]] = data.get('batch_i_rows', [])  # type: ignore[assignment]
    bundle_meta: dict[str, dict[str, object]] = data['bundle_meta']  # type: ignore[assignment]
    batch_i_bundle_meta: list[dict[str, object]] = data.get('batch_i_bundle_meta', [])  # type: ignore[assignment]
    has_references = bool(data.get('has_references'))
    ref_producer = data.get('reference_producer')
    if has_references:
        if ref_producer is None:
            ref_producer = PRODUCER_EXPLICIT_DIR
        if ref_producer not in VALID_REFERENCE_PRODUCERS:
            raise ValueError(f'invalid reference_producer {ref_producer!r}')

    lines: list[str] = [
        '# V3 Equivalence and Paired Timing Results Table',
        '',
        'Generated by [`scripts/equiv/make_speedup_table.py`](../../../scripts/equiv/make_speedup_table.py) '
        'from the shared [V3 manifest](manifest.json), the Batch I K-L / K-S / MoE GPU batch manifests, '
        'the Lean equivalence proofs, and the validated raw GPU result bundles '
        '([#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258), '
        '[#259](https://github.com/VeriInfra-Lab/VeriTile-2/issues/259), '
        '[GpuTimingProtocol.md](../../../documents/GpuTimingProtocol.md), '
        '[GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).',
        '',
        'GPU results are empirical evidence only and never define semantics. '
        'Every timing figure below applies **strictly to its measured single-node H800 PCIe (`sm_90`) configuration** '
        '(problem shape, launch parameters, software stack, and host-timed measurement protocol) and makes no claim beyond that configuration. '
        'No measured number may appear in any row without a validated raw result bundle; unrun batches are marked `pending GPU run`.',
        '',
        '## Summary table',
        '',
        '| Pair | Equivalence theorem | Assumptions | Original / candidate median (ms) | Speedup |',
        '| --- | --- | --- | --- | --- |',
    ]

    for row in pair_rows:
        pid = row['id']
        report_rel = row['report_rel']
        theorem = row['theorem']
        proof_rel = row['proof_rel']
        assumptions = row['assumptions_cell']
        median_cell = row['median_cell']
        speedup_cell = row['speedup_cell']
        lines.append(
            f'| [{pid}]({report_rel}) | [`{theorem}`]({proof_rel}) | {assumptions} | {median_cell} | {speedup_cell} |'
        )

    for row in batch_i_rows:
        family = row['family']
        bid = row['batch_id']
        batch_rel = row['batch_rel']
        theorems_cell = row['theorems_cell']
        assumptions = row['assumptions_cell']
        median_cell = row['median_cell']
        speedup_cell = row['speedup_cell']
        lines.append(
            f'| {family}: [`{bid}`]({batch_rel}) | {theorems_cell} | {assumptions} | {median_cell} | {speedup_cell} |'
        )

    lines.extend([
        '',
        '## Agreement, measured configuration, and raw bundle provenance',
        '',
        '| Pair | GPU agreement (3 cases) | Interpreter reference (3 cases) | Timing batch | Measured configuration |',
        '| --- | --- | --- | --- | --- |',
    ])

    for row in pair_rows:
        pid = row['id']
        t_opt = row['timing_opt']
        if t_opt in bundle_meta:
            t_batch = bundle_meta[t_opt]['batch_id']
            t_batch_link = f'[`{t_batch}`](../../../experiments/interp_gpu/batches/{t_batch}/batch.json)'
        else:
            t_batch_link = PENDING_GPU_RUN
        lines.append(
            f'| {pid} | {row["agree_summary"]} | {row["interp_ref_summary"]} | {t_batch_link} | {row["config_summary"]} |'
        )

    if has_references:
        if ref_producer == PRODUCER_LEAN_INTERP:
            producer_note = (
                'Interpreter reference producer: `VeriTile.Interp` (`v3-interp-refs`, '
                '[`V3InterpReferences.lean`](../../../tests/lean/equiv/V3InterpReferences.lean), '
                '[#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)).'
            )
        elif ref_producer == PRODUCER_PYTHON_CROSSCHECK:
            producer_note = (
                'Interpreter reference producer: Python cross-check model '
                '(NOT `VeriTile.Interp`; build `v3-interp-refs` for Lean `VeriTile.Interp` `#2234`).'
            )
        else:
            producer_note = (
                'Interpreter reference producer: supplied reference directory (`--references`).'
            )
        lines.extend(['', producer_note])

    if batch_i_rows:
        lines.extend([
            '',
            '## Batch I GPU batches (K-L, K-S, and MoE)',
            '',
            '| Family | Batch manifest | Report | Judge | GPU bundle status | Bundle lookup path | Requested configuration |',
            '| --- | --- | --- | --- | --- | --- | --- |',
        ])
        for row in batch_i_rows:
            bid = row['batch_id']
            lines.append(
                f'| {row["family"]} | [`{bid}`]({row["batch_rel"]}) | [REPORT.md]({row["report_rel"]}) '
                f'| [`judge.py`]({row["judge_rel"]}) | {row["status_cell"]} | {row["bundle_lookup"]} | {row["config_summary"]} |'
            )

    lines.extend([
        '',
        '### Validated raw bundles',
        '',
        '| Bundle | Request commit | `gpu-results` commit | Environment (`env.json`) |',
        '| --- | --- | --- | --- |',
    ])

    any_validated = False
    for opt in BUNDLE_OPTIONS:
        if opt not in bundle_meta:
            continue
        any_validated = True
        meta = bundle_meta[opt]
        batch_id = meta['batch_id']
        req_sha = meta['request_commit']
        res_sha = meta['results_commit']
        res_cell = f'`{res_sha}`' if res_sha else 'not pinned on CLI'
        env_text = _format_env_summary(meta['machine'], meta['gpus_required'])
        lines.append(
            f'| [`{batch_id}`](../../../experiments/interp_gpu/batches/{batch_id}/batch.json) '
            f'| `{req_sha}` | {res_cell} | {env_text} |'
        )

    for meta in batch_i_bundle_meta:
        any_validated = True
        batch_id = meta['batch_id']
        req_sha = meta['request_commit']
        res_sha = meta['results_commit']
        res_cell = f'`{res_sha}`' if res_sha else 'not pinned on CLI'
        env_text = _format_env_summary(meta['machine'], meta['gpus_required'])
        lines.append(
            f'| [`{batch_id}`](../../../experiments/interp_gpu/batches/{batch_id}/batch.json) '
            f'| `{req_sha}` | {res_cell} | {env_text} |'
        )

    if not any_validated:
        lines.append(f'| {PENDING_GPU_RUN} | — | — | — |')

    per_rank_lines: list[str] = []
    for row in pair_rows:
        per_rank = row['per_rank']
        if per_rank:
            ranks_str = ', '.join(
                f'rank {r} `{_ms(o_med)}` / `{_ms(c_med)}`'
                for r, o_med, c_med in per_rank
            )
            per_rank_lines.append(f'- **{row["id"]}/normal** per-rank medians (original / candidate, ms): {ranks_str}.')
    if per_rank_lines:
        lines.extend(['', '### Protocol-2 per-rank medians', '', *per_rank_lines])

    v38_row = next((r for r in pair_rows if r['id'] == 'V3.8'), None)
    v38_overlap_note = ''
    if v38_row and v38_row['timing_sides'] is not None:
        v38_o = v38_row['timing_sides']['original']  # type: ignore[index]
        v38_c = v38_row['timing_sides']['candidate']  # type: ignore[index]
        if v38_o['p25_s'] <= v38_c['p75_s'] and v38_c['p25_s'] <= v38_o['p75_s']:
            v38_overlap_note = (
                f', and for V3.8 the original and candidate interquartile ranges overlap '
                f'(`{_ms(v38_o["p25_s"])}–{_ms(v38_o["p75_s"])}` vs '
                f'`{_ms(v38_c["p25_s"])}–{_ms(v38_c["p75_s"])} ms`)'
            )

    if all(r['all_agree_ref'] for r in pair_rows):
        if ref_producer == PRODUCER_LEAN_INTERP:
            agreement_status_text = (
                'GPU agreement remains `pair match only` (original vs candidate on GPU, as judged in #2168 and #2199); '
                'all pairs reached `agree` in the Interpreter reference column against `VeriTile.Interp` '
                '(`v3-interp-refs`, [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234), '
                '[`V3InterpReferences.lean`](../../../tests/lean/equiv/V3InterpReferences.lean), '
                '[`scripts/equiv/v3_references.py`](../../../scripts/equiv/v3_references.py)); '
                'speedup ratios remain withheld pending owner sign-off on #258.'
            )
        elif ref_producer == PRODUCER_PYTHON_CROSSCHECK:
            agreement_status_text = (
                'GPU agreement remains `pair match only` (original vs candidate on GPU, as judged in #2168 and #2199); '
                'all pairs reached `agree` in the Interpreter reference column against Python cross-check model '
                '(NOT `VeriTile.Interp`; build `v3-interp-refs` for Lean `VeriTile.Interp` `#2234`); '
                'speedup ratios remain withheld pending owner sign-off on #258.'
            )
        else:
            agreement_status_text = (
                'GPU agreement remains `pair match only` (original vs candidate on GPU, as judged in #2168 and #2199); '
                'all pairs reached `agree` in the Interpreter reference column against supplied reference directory; '
                'speedup ratios remain withheld pending owner sign-off on #258.'
            )
    elif all(r['all_pair_match'] and not r['all_agree_ref'] for r in pair_rows):
        agreement_status_text = (
            'GPU agreement is `pair match only` (original vs candidate on GPU; '
            'no interpreter reference supplied).'
        )
    else:
        per_pair_agree = '; '.join(
            f'{r["id"]}: GPU={r["agree_summary"]}, ref={r["interp_ref_summary"]}' for r in pair_rows
        )
        agreement_status_text = f'Per-pair agreement verdicts: {per_pair_agree}.'

    with_assumptions = [r for r in pair_rows if r['assumptions']]
    without_assumptions = [r for r in pair_rows if not r['assumptions']]
    assumption_parts: list[str] = []
    for r in with_assumptions:
        short_thm = str(r['theorem']).rsplit('.', 1)[-1]
        assumption_parts.append(
            f'For {r["id"]}, `{short_thm}` explicitly requires trust assumption(s) {r["assumptions_cell"]}'
        )
    if without_assumptions:
        ids_none = ' and '.join(str(r['id']) for r in without_assumptions)
        verb = 'lists' if len(without_assumptions) == 1 else 'list'
        assumption_parts.append(f'{ids_none} {verb} no trust assumptions (`none`)')
    assumptions_summary = '; '.join(assumption_parts) + '.'

    if all(r['all_agree_ref'] for r in pair_rows):
        if ref_producer == PRODUCER_LEAN_INTERP:
            no_speedup_line = (
                '- **No speedup claim released:** Every Speedup cell remains `withheld (owner sign-off on #258 pending)` '
                'even though all 9 V3 cases reached `agree` in the Interpreter reference column against `VeriTile.Interp` (`#2234`); '
                'ratio release awaits review of the references and owner sign-off on '
                '[#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258) (see [README.md](README.md) and '
                '[GpuTimingProtocol.md](../../../documents/GpuTimingProtocol.md)).'
            )
        elif ref_producer == PRODUCER_PYTHON_CROSSCHECK:
            no_speedup_line = (
                '- **No speedup claim released:** Every Speedup cell remains `withheld (owner sign-off on #258 pending)`; '
                'all 9 V3 cases reached `agree` in the Interpreter reference column against Python cross-check model '
                '(NOT `VeriTile.Interp`; build `v3-interp-refs` for Lean `VeriTile.Interp` `#2234`); '
                'ratio release requires Lean `VeriTile.Interp` references, review, and owner sign-off on '
                '[#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258) (see [README.md](README.md) and '
                '[GpuTimingProtocol.md](../../../documents/GpuTimingProtocol.md)).'
            )
        else:
            no_speedup_line = (
                '- **No speedup claim released:** Every Speedup cell remains `withheld (owner sign-off on #258 pending)`; '
                'all 9 V3 cases reached `agree` in the Interpreter reference column against supplied reference directory; '
                'ratio release awaits review of the references and owner sign-off on '
                '[#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258) (see [README.md](README.md) and '
                '[GpuTimingProtocol.md](../../../documents/GpuTimingProtocol.md)).'
            )
    else:
        no_speedup_line = (
            '- **No speedup claim released:** Every Speedup cell remains `withheld (owner sign-off on #258 pending)` '
            'until approved interpreter references produce `agree` verdicts on all agreement cases and the owner signs off on '
            '[#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258) (see [README.md](README.md) and '
            '[GpuTimingProtocol.md](../../../documents/GpuTimingProtocol.md)).'
        )

    pending_bi = [r for r in batch_i_rows if not r['bundle_present']]
    validated_bi = [r for r in batch_i_rows if r['bundle_present']]
    if pending_bi and not validated_bi:
        batch_i_scope_line = (
            f'- **No number without a bundle (Batch I K-L, K-S, and MoE):** All {len(pending_bi)} Batch I GPU batches '
            '(3 K-L, 6 K-S, 2 MoE) are listed as `pending GPU run` with zero measured timings or GPU verdicts until '
            'raw result bundles arrive under `results/<batch-id>` on `gpu-results` and are validated by this generator.'
        )
    else:
        batch_i_scope_line = (
            f'- **No number without a bundle (Batch I K-L, K-S, and MoE):** {len(validated_bi)}/{len(batch_i_rows)} '
            f'Batch I bundles validated from raw disk artifacts; {len(pending_bi)} remain `pending GPU run` with zero measured figures.'
        )

    lines.extend([
        '',
        '## Scope and measurement limits',
        '',
        no_speedup_line,
        '- **Measured configuration only:** Medians and interquartile ranges (p25–p75) are computed strictly from the 51 '
        'measured host wall-clock repetitions (after 10 warm-ups, original then candidate) on single-node NVIDIA H800 PCIe '
        '(`sm_90`) hardware. At these small problem sizes, host wall clock from dispatch through device synchronization is '
        f'likely dominated by launch, signaling, and synchronization overhead (protocol §4){v38_overlap_note}. No scaling, '
        'cross-GPU, or production performance claim is made.',
        f'- **Agreement boundary:** {agreement_status_text} {assumptions_summary}',
        batch_i_scope_line,
        '',
        '## Regeneration',
        '',
        'With the pinned `gpu-results` commits present in Git and `v3-interp-refs` built, verify byte-for-byte regeneration directly:',
        '',
        '```sh',
        'lake build v3-interp-refs',
        'python3 -B scripts/equiv/make_speedup_table.py --check',
        '```',
        '',
        'Or extract raw bundles from `gpu-results` (the five judged V3 bundles plus any completed Batch I K-L / K-S / MoE '
        '`results/<batch-id>` bundles) into `<bundles-dir>`, then run:',
        '',
        '```sh',
    ])
    if has_references:
        lines.append('lake build v3-interp-refs')
        lines.append('PYTHONPATH=scripts python3 -B scripts/equiv/v3_references.py --out <refs-dir>')
    lines.append('PYTHONPATH=scripts python3 -B scripts/equiv/make_speedup_table.py \\')
    for opt in BUNDLE_OPTIONS:
        if opt not in bundle_meta:
            continue
        meta = bundle_meta[opt]
        batch_id = meta['batch_id']
        lines.append(f'  --{opt} <bundles-dir>/results/{batch_id} \\')
        lines.append(f'  --{opt}-request-commit {meta["request_commit"]} \\')
        if meta['results_commit']:
            lines.append(f'  --{opt}-results-commit {meta["results_commit"]} \\')
    for meta in batch_i_bundle_meta:
        batch_id = meta['batch_id']
        lines.append(f'  --batch-bundle {batch_id}=<bundles-dir>/results/{batch_id} \\')
        lines.append(f'  --batch-request-commit {batch_id}={meta["request_commit"]} \\')
        if meta['results_commit']:
            lines.append(f'  --batch-results-commit {batch_id}={meta["results_commit"]} \\')
    if has_references:
        lines.append('  --references <refs-dir> \\')
        if ref_producer == PRODUCER_LEAN_INTERP:
            lines.append('  --reference-producer lean_interp \\')
    lines.extend([
        '  --check bench/equiv/speedup/results.md',
        '```',
        '',
    ])
    return '\n'.join(lines)


def _git_has_commit(repo_root: Path, sha: str) -> bool:
    proc = subprocess.run(
        ['git', 'cat-file', '-e', f'{sha}^{{commit}}'],
        cwd=repo_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def has_pinned_git_bundles(repo_root: Path = REPO_ROOT) -> bool:
    """Return True iff every pinned V3 `gpu-results` commit is present in Git."""
    return all(_git_has_commit(repo_root, pin['results_commit']) for pin in PINNED_V3_BUNDLES.values())


def _safe_extract_tar(archive_bytes: bytes, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode='r:') as tf:
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise ValueError(f'unsafe tar archive entry: {member.name!r}')
        tf.extractall(dest)


def extract_pinned_git_bundles(
    dest: Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> tuple[dict[str, Path], dict[str, str], dict[str, str]]:
    """Extract the pinned V3 raw result bundles from Git `gpu-results` commits."""
    paths: dict[str, Path] = {}
    req_commits: dict[str, str] = {}
    res_commits: dict[str, str] = {}
    for opt, pin in PINNED_V3_BUNDLES.items():
        bid = pin['batch_id']
        res_sha = pin['results_commit']
        if not _git_has_commit(repo_root, res_sha):
            raise ValueError(
                f'pinned gpu-results commit {res_sha} for {bid} not found in Git '
                '(fetch `gpu-results` or pass explicit `--bundles-dir` / bundle flags)'
            )
        proc = subprocess.run(
            ['git', 'archive', '--format=tar', res_sha, f'results/{bid}'],
            cwd=repo_root,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise ValueError(f'git archive failed for {bid}@{res_sha}: {proc.stderr.decode("utf-8", "replace").strip()}')
        out = dest / opt
        out.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar(proc.stdout, out)
        bundle_dir = out / 'results' / bid
        if not bundle_dir.is_dir():
            raise ValueError(f'extracted archive for {bid}@{res_sha} missing results/{bid}')
        paths[opt] = bundle_dir
        req_commits[opt] = pin['request_commit']
        res_commits[opt] = res_sha
    return paths, req_commits, res_commits


def _build_auto_references(
    dest: Path,
    *,
    repo_root: Path = REPO_ROOT,
    lean_bin: Path | None = None,
    allow_python_fallback: bool = False,
) -> tuple[Path, str]:
    """Build V3 interpreter references via `v3-interp-refs` (refusing silent Python fallback)."""
    import v3_references as v3r  # noqa: PLC0415

    refs_dir = dest / 'refs'
    bin_path = Path(lean_bin) if lean_bin is not None else repo_root / '.lake/build/bin/v3-interp-refs'
    if bin_path.is_file():
        v3r.run_lean_interpreter(refs_dir, lean_bin=bin_path, build=False, repo_root=repo_root)
        return refs_dir, PRODUCER_LEAN_INTERP
    if allow_python_fallback:
        py_refs = v3r.build_python_crosscheck_references(repo_root, verify_batches=True)
        v3r.write_tensor_map(refs_dir, py_refs)
        return refs_dir, PRODUCER_PYTHON_CROSSCHECK
    raise FileNotFoundError(
        f'VeriTile Lean interpreter binary not found at {bin_path}; '
        'build it first with `lake build v3-interp-refs` (or pass `--references <refs-dir>` '
        'or `--allow-python-fallback` explicitly; silent Python fallback is refused).'
    )


def _discover_bundles_dir(bundles_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Discover V3 and Batch I raw bundle directories under `--bundles-dir`."""
    if not bundles_dir.is_dir():
        raise FileNotFoundError(f'--bundles-dir not found: {bundles_dir}')

    def _find(bid: str) -> Path | None:
        for candidate in (bundles_dir / 'results' / bid, bundles_dir / bid):
            if candidate.is_dir():
                return candidate
        return None

    v3_found: dict[str, Path] = {}
    for opt, pin in PINNED_V3_BUNDLES.items():
        found = _find(pin['batch_id'])
        if found is not None:
            v3_found[opt] = found

    bi_found: dict[str, Path] = {}
    for spec in BATCH_I_SPECS:
        bid = str(spec['batch_id'])
        found = _find(bid)
        if found is not None:
            bi_found[bid] = found
    return v3_found, bi_found


def _parse_kv_pairs(entries: list[str] | None, flag: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in entries or []:
        if '=' not in raw:
            raise ValueError(f'{flag} expects <batch-id>=<value>, got {raw!r}')
        key, val = raw.split('=', 1)
        if not key or not val:
            raise ValueError(f'{flag} expects non-empty <batch-id>=<value>, got {raw!r}')
        parsed[key] = val
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in (*BUNDLE_OPTIONS, 'references'):
        parser.add_argument(f'--{option}', type=Path, help=f'Path to raw {option} bundle directory')
    parser.add_argument(
        '--bundles-dir',
        type=Path,
        help='Directory containing raw results/<batch-id> (or <batch-id>) bundles for V3 and Batch I',
    )
    parser.add_argument(
        '--batch-bundle',
        action='append',
        default=[],
        metavar='BATCH_ID=PATH',
        help='Explicit raw bundle directory for a Batch I K-L, K-S, or MoE batch (repeatable)',
    )
    parser.add_argument(
        '--batch-request-commit',
        action='append',
        default=[],
        metavar='BATCH_ID=SHA40',
        help='40-hex merged request commit override for a Batch I batch (repeatable)',
    )
    parser.add_argument(
        '--batch-results-commit',
        action='append',
        default=[],
        metavar='BATCH_ID=SHA40',
        help='Optional 40-hex gpu-results commit provenance for a Batch I batch (repeatable)',
    )
    parser.add_argument(
        '--no-git-bundles',
        action='store_true',
        help='Do not auto-extract pinned V3 bundles from Git when no explicit bundle paths are supplied',
    )
    parser.add_argument(
        '--lean-bin',
        type=Path,
        default=None,
        help='Path to compiled Lean v3-interp-refs binary (default: .lake/build/bin/v3-interp-refs)',
    )
    parser.add_argument(
        '--allow-python-fallback',
        action='store_true',
        help=(
            'Allow falling back to the independent Python cross-check model (NOT VeriTile.Interp) '
            'when v3-interp-refs is absent; output is explicitly labeled as Python cross-check'
        ),
    )
    parser.add_argument(
        '--reference-producer',
        choices=VALID_REFERENCE_PRODUCERS,
        default=None,
        help='Explicit provenance label when --references is supplied (default: explicit_dir)',
    )
    parser.add_argument(
        '--request-commit',
        help='Default 40-hex merged request commit for all supplied bundles',
    )
    for option in BUNDLE_OPTIONS:
        parser.add_argument(
            f'--{option}-request-commit',
            help=f'40-hex merged request commit override for --{option}',
        )
        parser.add_argument(
            f'--{option}-results-commit',
            help=f'Optional 40-hex gpu-results commit for provenance of --{option}',
        )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--output', type=Path, help='Write generated Markdown table to this path')
    mode.add_argument(
        '--check',
        nargs='?',
        const=DEFAULT_OUTPUT,
        type=Path,
        help='Verify generated Markdown matches this file byte-for-byte (default: bench/equiv/speedup/results.md)',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    paths: dict[str, Path | None] = {opt: args[opt] for opt in BUNDLE_OPTIONS}
    req_commits: dict[str, str | None] = {opt: args[f'{opt}_request_commit'] for opt in BUNDLE_OPTIONS}
    res_commits: dict[str, str | None] = {opt: args[f'{opt}_results_commit'] for opt in BUNDLE_OPTIONS}

    try:
        bi_paths_raw = _parse_kv_pairs(args['batch_bundle'], '--batch-bundle')
        bi_paths: dict[str, Path | None] = {k: Path(v) for k, v in bi_paths_raw.items()}
        bi_req_commits: dict[str, str | None] = dict(_parse_kv_pairs(args['batch_request_commit'], '--batch-request-commit'))
        bi_res_commits: dict[str, str | None] = dict(_parse_kv_pairs(args['batch_results_commit'], '--batch-results-commit'))

        if args['bundles_dir'] is not None:
            disc_v3, disc_bi = _discover_bundles_dir(args['bundles_dir'])
            for opt, p in disc_v3.items():
                if paths[opt] is None:
                    paths[opt] = p
            for bid, p in disc_bi.items():
                if bid not in bi_paths:
                    bi_paths[bid] = p

        explicit_any = (
            any(p is not None for p in paths.values())
            or bool(bi_paths)
            or args['bundles_dir'] is not None
        )
        references: Path | None = args['references']
        reference_producer: str | None = args['reference_producer']
        if reference_producer is not None and references is None:
            raise ValueError('--reference-producer requires --references')
        if references is not None and reference_producer is None:
            reference_producer = PRODUCER_EXPLICIT_DIR

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            if not explicit_any and not args['no_git_bundles']:
                git_paths, git_reqs, git_res = extract_pinned_git_bundles(tmp_root, repo_root=REPO_ROOT)
                for opt, p in git_paths.items():
                    paths[opt] = p
                    req_commits[opt] = req_commits[opt] or git_reqs[opt]
                    res_commits[opt] = res_commits[opt] or git_res[opt]
                if references is None:
                    references, reference_producer = _build_auto_references(
                        tmp_root,
                        repo_root=REPO_ROOT,
                        lean_bin=args['lean_bin'],
                        allow_python_fallback=args['allow_python_fallback'],
                    )

            data = evaluate_bundles(
                paths,
                references=references,
                reference_producer=reference_producer,
                request_commit=args['request_commit'],
                request_commits=req_commits,
                results_commits=res_commits,
                batch_i_paths=bi_paths,
                batch_i_request_commits=bi_req_commits,
                batch_i_results_commits=bi_res_commits,
            )
            rendered = render_markdown(data)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError, tarfile.TarError) as err:
        print(f'error: {err}', file=sys.stderr)
        return 2

    if args['check'] is not None:
        target: Path = args['check']
        existing = target.read_text(encoding='utf-8') if target.is_file() else ''
        if existing != rendered:
            diff = ''.join(difflib.unified_diff(
                existing.splitlines(keepends=True),
                rendered.splitlines(keepends=True),
                fromfile=str(target),
                tofile='generated',
            ))
            sys.stderr.write(diff)
            return 1
        return 0 if data['passed'] else 1

    if args['output'] is not None:
        args['output'].write_text(rendered, encoding='utf-8')
    else:
        sys.stdout.write(rendered)
    return 0 if data['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
