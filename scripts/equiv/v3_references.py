#!/usr/bin/env python3
"""Deterministic VeriTile reference producer and verdict reporter for V3.1, V3.7, and V3.8 (#2234).

Generates the 21 physical-layout `.tensor` reference files expected by
`experiments/interp_gpu/batches/v3_judge.py --references <dir>` and
`scripts/interp/compare_pair.py --references <dir>` from the shared V3 plan
(`bench/equiv/speedup/manifest.json`) and pinned request manifests
(`experiments/interp_gpu/batches/v3-agree-001/batch.json`,
`experiments/interp_gpu/batches/v3-dist-001/batch.json`):

- V3.1 (`softmax_fusion`, 3 cases x 1 rank -> `V3.1/<case>/yReg.tensor`):
  Mirrors `bench/equiv/softmax_fusion/Kernels.lean` (`fourPassStagedAlg` / `fusedAlg`)
  with the declared FP16 exponential round trip (`exp_roundtrip = "fp16"`):
  per-row FP32 NaN-propagating maximum `m`, FP32 shifted exponential
  `round_fp32(exp(round_fp32(x - m)))`, exact IEEE-754 round-to-nearest-even FP16 cast
  and exact widening back to FP32, ascending lane-order FP32 sum `s`, and FP32 division
  `e32 / s`.
- V3.7 (`ag_gemm_overlap`, 3 cases x 2 ranks -> `V3.7/<case>/rank<r>/C.tensor`):
  Mirrors `bench/equiv/ag_gemm_overlap/Equiv.lean` (`allGatherGemm`) and the repaired
  T07 consumer (`bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py`):
  concatenates `A[0]` and `A[1]` along rows into `AG` (`[2*rows, 64]`), computes
  `C[r] = AG @ B[r].T` (`[2*rows, 128]`) with ascending `k = 0..63` IEEE binary64
  accumulation (matching `VeriTile.Interp.Binary64.algebra.dot` and
  `experiments/interp_gpu/batches/dist-tutorials-002/judge.py`), and rounds once to
  IEEE-754 FP16 (round-to-nearest-even) at output store.
- V3.8 (`gemm_rs_overlap`, 3 cases x 4 ranks -> `V3.8/<case>/rank<r>/out.tensor`):
  Mirrors `bench/equiv/gemm_rs_overlap/Equiv.lean` (`gemm_rs_overlap_equiv`), the
  repaired T08 K19 producer (`08-overlapping-gemm-reduce-scatter-fixed.py`), and the
  4-rank ring consumer (`experiments/interp_gpu/batches/v3-dist-001/t08.py` `_ring` +
  `reduce_scatter_mesh_fixed.py` `add_continuous_kernel`): computes each rank's
  logical `[4, 2]` GEMM in ascending `k = 0..K-1` binary64 order and serializes the
  K19 output at the `bf16` storage boundary (`bf16_storage`), reduces each rank `s`'s
  segment in exact ring order `(s+3)%4 -> (s+2)%4 -> (s+1)%4 -> s` with `bf16`
  storage rounding at each `add_continuous` hop, and replicates each logical `(1, 2)`
  cell across its physical `128 x 256` tile into `[128, 512]`.

Honesty boundary: this is a pure-Python standard-library reference producer mirroring
VeriTile's kernel and carrier semantics; it does not invoke a compiled Lean `lake`
executable. It never modifies any GPU request batch or result bundle and never computes
or emits any speedup ratio.
"""
from __future__ import annotations

import argparse
from functools import reduce
import json
import math
import operator
from pathlib import Path
import struct
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
BATCHES_DIR = REPO_ROOT / 'experiments/interp_gpu/batches'

for _path in (str(SCRIPTS_DIR), str(BATCHES_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402
from interp.compare_pair import compare_pair  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import v3_batches as batches  # noqa: E402
import v3_judge as judge  # noqa: E402


def round_fp32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32 (round-to-nearest-even)."""
    if math.isnan(value):
        return float('nan')
    if math.isinf(value):
        return value
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def encode_fp32(value: float) -> bytes:
    """Encode a Python float as little-endian IEEE-754 binary32."""
    if math.isnan(value):
        return struct.pack('<I', 0x7FC00000)
    if math.isinf(value):
        return struct.pack('<I', 0xFF800000 if math.copysign(1.0, value) < 0 else 0x7F800000)
    try:
        return struct.pack('<f', value)
    except OverflowError:
        return struct.pack('<I', 0xFF800000 if math.copysign(1.0, value) < 0 else 0x7F800000)


def encode_fp16(value: float) -> bytes:
    """Encode a Python float as little-endian IEEE-754 binary16 (round-to-nearest-even)."""
    if math.isnan(value):
        return (0x7E00).to_bytes(2, 'little')
    if math.isinf(value):
        return (0xFC00 if math.copysign(1.0, value) < 0 else 0x7C00).to_bytes(2, 'little')
    try:
        return struct.pack('<e', value)
    except OverflowError:
        return (0xFC00 if math.copysign(1.0, value) < 0 else 0x7C00).to_bytes(2, 'little')


def round_fp16(value: float) -> float:
    """Round a Python float to IEEE-754 binary16 and widen back exactly."""
    return struct.unpack('<e', encode_fp16(value))[0]


def encode_bf16(value: float) -> bytes:
    """Encode a Python float as little-endian IEEE-754 bfloat16 (round-to-nearest-even)."""
    if math.isnan(value):
        return (0x7FC0).to_bytes(2, 'little')
    if math.isinf(value):
        return (0xFF80 if math.copysign(1.0, value) < 0 else 0x7F80).to_bytes(2, 'little')
    v32 = round_fp32(value)
    if math.isinf(v32):
        return (0xFF80 if math.copysign(1.0, v32) < 0 else 0x7F80).to_bytes(2, 'little')
    bits = struct.unpack('<I', struct.pack('<f', v32))[0]
    upper, lower = bits >> 16, bits & 0xFFFF
    if lower > 0x8000 or (lower == 0x8000 and (upper & 1)):
        upper = (upper + 1) & 0xFFFF
    return upper.to_bytes(2, 'little')


def round_bf16(value: float) -> float:
    """Round a Python float to IEEE-754 bfloat16 and widen back exactly."""
    upper = int.from_bytes(encode_bf16(value), 'little')
    return struct.unpack('<f', struct.pack('<I', upper << 16))[0]


def _exp_safe(value: float) -> float:
    if math.isnan(value):
        return float('nan')
    if value == float('-inf'):
        return 0.0
    if value == float('inf'):
        return float('inf')
    try:
        return math.exp(value)
    except OverflowError:
        return float('inf')


def _max_nan_propagating(row: tuple[float, ...] | list[float]) -> float:
    acc = float('-inf')
    for v in row:
        if math.isnan(v) or math.isnan(acc):
            acc = float('nan')
        elif v > acc:
            acc = v
    return acc


def _ieee_div_fp32(num: float, den: float) -> float:
    if math.isnan(num) or math.isnan(den):
        return float('nan')
    if den == 0.0:
        if num == 0.0:
            return float('nan')
        sign = math.copysign(1.0, num) * math.copysign(1.0, den)
        return math.copysign(math.inf, sign)
    if math.isinf(num) and math.isinf(den):
        return float('nan')
    return round_fp32(num / den)


def compute_v31_reference(x_tensor: Tensor) -> Tensor:
    """Compute V3.1 reference `yReg` (`fp32[M, B]`) with exact FP16 exp round trip."""
    if x_tensor.dtype != 'fp32' or len(x_tensor.shape) != 2:
        raise ValueError(f'V3.1 expects 2D fp32 xReg, got {x_tensor.dtype}{list(x_tensor.shape)}')
    rows, width = x_tensor.shape
    vals, _ = interp_compare.decode(x_tensor)
    out = bytearray()
    for r in range(rows):
        row = vals[r * width:(r + 1) * width]
        row_max = _max_nan_propagating(row)
        exp_fp16 = [
            round_fp16(round_fp32(_exp_safe(round_fp32(v - row_max))))
            for v in row
        ]
        row_sum = 0.0
        for ev in exp_fp16:
            row_sum = round_fp32(row_sum + ev)
        for ev in exp_fp16:
            out += encode_fp32(_ieee_div_fp32(ev, row_sum))
    return Tensor('fp32', (rows, width), bytes(out))


def compute_v37_references(a_tensor: Tensor, b_tensor: Tensor) -> dict[int, Tensor]:
    """Compute V3.7 per-rank `C` (`fp16[2*rows, N_per_rank]`) references."""
    if a_tensor.dtype != 'fp16' or b_tensor.dtype != 'fp16':
        raise ValueError(f'V3.7 expects fp16 inputs, got A={a_tensor.dtype}, B={b_tensor.dtype}')
    if len(a_tensor.shape) != 3 or len(b_tensor.shape) != 3:
        raise ValueError(f'V3.7 expects 3D inputs, got A={list(a_tensor.shape)}, B={list(b_tensor.shape)}')
    ranks, rows, k = a_tensor.shape
    b_ranks, n_per_rank, b_k = b_tensor.shape
    if ranks != b_ranks or k != b_k:
        raise ValueError(f'V3.7 input shape mismatch: A={list(a_tensor.shape)}, B={list(b_tensor.shape)}')
    total_rows = ranks * rows

    flat_a, _ = interp_compare.decode(a_tensor)
    flat_b, _ = interp_compare.decode(b_tensor)
    ag_rows = [flat_a[i * k:(i + 1) * k] for i in range(total_rows)]

    refs: dict[int, Tensor] = {}
    for rank in range(ranks):
        b_base = rank * n_per_rank * k
        b_rows = [flat_b[b_base + col * k:b_base + (col + 1) * k] for col in range(n_per_rank)]
        out = bytearray()
        for a_row in ag_rows:
            for b_row in b_rows:
                acc = reduce(operator.add, map(operator.mul, a_row, b_row), 0.0)
                out += encode_fp16(acc)
        refs[rank] = Tensor('fp16', (total_rows, n_per_rank), bytes(out))
    return refs


def compute_v38_references(
    a_tensor: Tensor,
    b_tensor: Tensor,
    *,
    block_m: int = 128,
    block_n: int = 256,
) -> dict[int, Tensor]:
    """Compute V3.8 per-rank `out` (`bf16[block_m, 2*block_n]`) references with physical replication."""
    if a_tensor.dtype != 'bf16' or b_tensor.dtype != 'bf16':
        raise ValueError(f'V3.8 expects bf16 inputs, got A={a_tensor.dtype}, B={b_tensor.dtype}')
    if len(a_tensor.shape) != 3 or len(b_tensor.shape) != 3:
        raise ValueError(f'V3.8 expects 3D inputs, got A={list(a_tensor.shape)}, B={list(b_tensor.shape)}')
    ranks, segs, k = a_tensor.shape
    b_ranks, b_k, logical_cols = b_tensor.shape
    if ranks != 4 or segs != 4 or b_ranks != 4 or b_k != k or logical_cols != 2:
        raise ValueError(f'V3.8 expects A=[4,4,K], B=[4,K,2], got A={list(a_tensor.shape)}, B={list(b_tensor.shape)}')

    flat_a, _ = interp_compare.decode(a_tensor)
    flat_b, _ = interp_compare.decode(b_tensor)

    # K19 per-rank logical [4, 2] GEMM serialized at the bf16 storage boundary (`bf16_storage`).
    gemm_bf16: dict[tuple[int, int, int], float] = {}
    for rank in range(ranks):
        for seg in range(segs):
            a_row = flat_a[(rank * segs + seg) * k:(rank * segs + seg + 1) * k]
            for col in range(logical_cols):
                b_col = [flat_b[(rank * k + idx) * logical_cols + col] for idx in range(k)]
                acc = reduce(operator.add, map(operator.mul, a_row, b_col), 0.0)
                gemm_bf16[rank, seg, col] = round_bf16(acc)

    # 4-rank ring reduction in exact arrival order: (s+3)%4 -> (s+2)%4 -> (s+1)%4 -> s,
    # with BF16 storage rounding at each `add_continuous_kernel` hop, then 128x256 tile replication.
    refs: dict[int, Tensor] = {}
    phys_cols = logical_cols * block_n
    for owner in range(ranks):
        order = [(owner + 3) % ranks, (owner + 2) % ranks, (owner + 1) % ranks, owner]
        col_bytes = []
        for col in range(logical_cols):
            acc = gemm_bf16[order[0], owner, col]
            for src_rank in order[1:]:
                acc = round_bf16(round_fp32(gemm_bf16[src_rank, owner, col] + acc))
            col_bytes.append(encode_bf16(acc))
        row_bytes = b''.join(cell * block_n for cell in col_bytes)
        tensor = Tensor('bf16', (block_m, phys_cols), row_bytes * block_m)
        if not judge.replicated(tensor):
            raise ValueError(f'V3.8 rank {owner} reference failed physical tile replication check')
        refs[owner] = tensor
    return refs


def _regenerate_case_inputs(case: dict) -> dict[str, Tensor]:
    inputs: dict[str, Tensor] = {}
    for spec in case['inputs']:
        tensor = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
        digest = tensor.sha256()
        if digest != spec['sha256']:
            raise ValueError(
                f"{case['id']}: regenerated input {spec['name']!r} sha256 {digest} != pinned {spec['sha256']}"
            )
        inputs[spec['name']] = tensor
    return inputs


def build_all_references(
    repo_root: Path = REPO_ROOT,
    *,
    verify_batches: bool = True,
) -> dict[str, Tensor]:
    """Generate and validate all 21 V3 reference tensors mapped by relative output path."""
    manifest_path = repo_root / 'bench/equiv/speedup/manifest.json'
    plan = json.loads(manifest_path.read_text(encoding='utf-8'))
    if verify_batches:
        for request in batches.requests(plan):
            batches.check(repo_root / 'experiments/interp_gpu/batches' / request['batch_id'], request)

    outputs: dict[str, Tensor] = {}
    for pair in plan['pairs']:
        pid = pair['id']
        for case in pair['cases']:
            cid = case['id']
            spec = case['outputs'][0]
            out_name = spec['name']
            sentinel = spec['sentinel']
            inputs = _regenerate_case_inputs(case)
            if pid == 'V3.1':
                ref = compute_v31_reference(inputs['xReg'])
                by_rank: dict[int | None, Tensor] = {None: ref}
            elif pid == 'V3.7':
                by_rank = dict(compute_v37_references(inputs['A'], inputs['B']))
            elif pid == 'V3.8':
                launch = pair['launch']
                by_rank = dict(compute_v38_references(
                    inputs['A'],
                    inputs['B'],
                    block_m=launch['BLOCK_M'],
                    block_n=launch['BLOCK_N'],
                ))
            else:
                raise ValueError(f'unsupported V3 pair {pid!r}')

            for rank, tensor in by_rank.items():
                if tensor.dtype != spec['dtype'] or list(tensor.shape) != spec['shape']:
                    raise ValueError(
                        f'{cid} rank={rank}: produced {tensor.dtype}{list(tensor.shape)}, '
                        f'expected {spec["dtype"]}{spec["shape"]}'
                    )
                if not all(tensorfile.written_mask(tensor, sentinel)):
                    raise ValueError(f'{cid} rank={rank}: reference contains sentinel pattern {sentinel}')
                rel = f'{cid}/{out_name}.tensor' if rank is None else f'{cid}/rank{rank}/{out_name}.tensor'
                outputs[rel] = tensor
    return outputs


def write_references(
    out_dir: Path,
    references: dict[str, Tensor] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, str]:
    """Write all reference `.tensor` files to `out_dir` and return `{relpath: sha256}`."""
    refs = build_all_references(repo_root) if references is None else references
    out_dir = Path(out_dir)
    digests: dict[str, str] = {}
    for rel, tensor in sorted(refs.items()):
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        digests[rel] = tensorfile.write(dest, tensor)
    return digests


def _value_classes(tensor: Tensor) -> dict[str, int]:
    vals, _ = interp_compare.decode(tensor)
    nans = sum(math.isnan(v) for v in vals)
    pos_inf = sum(math.isinf(v) and v > 0 for v in vals)
    neg_inf = sum(math.isinf(v) and v < 0 for v in vals)
    finite = len(vals) - nans - pos_inf - neg_inf
    return {'total': len(vals), 'finite': finite, 'nan': nans, 'pos_inf': pos_inf, 'neg_inf': neg_inf}


def _aggregate_checks(per_rank_checks: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate `interp.compare.compare` outputs across ranks for a case."""
    first = per_rank_checks[0]
    strict_vals = [c['strict'] for c in per_rank_checks if c['strict'] is not None]
    return {
        'passed': all(bool(c['passed']) for c in per_rank_checks),
        'bit_identical': all(bool(c['bit_identical']) for c in per_rank_checks),
        'footprint': sum(int(c['footprint'] or 0) for c in per_rank_checks),
        'nan_inf': sum(int(c['nan_inf'] or 0) for c in per_rank_checks),
        'gate': sum(int(c['gate'] or 0) for c in per_rank_checks),
        'strict': sum(int(v) for v in strict_vals) if strict_vals else None,
        'max_abs': max(float(c['max_abs']) for c in per_rank_checks),
        'max_rel': max(float(c['max_rel']) for c in per_rank_checks),
        'max_ulp': max(int(c['max_ulp']) for c in per_rank_checks),
        'dtype_has_strict': first['strict'] is not None,
    }


def evaluate_against_bundles(
    ref_dir: Path,
    *,
    agree_dir: Path | None = None,
    dist_dir: Path | None = None,
    request_commit: str | None = None,
    agree_request_commit: str | None = None,
    dist_request_commit: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, object]:
    """Judge unmodified `v3-agree-001` and/or `v3-dist-001` bundles against `ref_dir`."""
    plan = json.loads((repo_root / 'bench/equiv/speedup/manifest.json').read_text(encoding='utf-8'))
    cases_by_id = {c['id']: c for p in plan['pairs'] for c in p['cases']}
    bundle_paths = {'agree': agree_dir, 'dist': dist_dir}
    req_commits = {'agree': agree_request_commit, 'dist': dist_request_commit}

    case_reports: list[dict[str, object]] = []
    bundle_info: dict[str, dict[str, object]] = {}
    all_passed = True

    for request in batches.requests(plan):
        mode = request['mode']
        if mode not in ('agree', 'dist'):
            continue
        bpath = bundle_paths.get(mode)
        if bpath is None:
            continue
        batches.check(repo_root / 'experiments/interp_gpu/batches' / request['batch_id'], request)
        expected_commit = req_commits.get(mode) or request_commit
        manifest, machine = judge.load_bundle(bpath, request, expected_commit)
        bundle_info[mode] = {
            'batch_id': request['batch_id'],
            'request_commit': manifest['request_commit'],
            'gpus': len(machine['gpus']),
        }

        for test in request['tests']:
            cid = test['id']
            case = cases_by_id[cid]
            spec = case['outputs'][0]
            meta = judge.test_meta(bpath, manifest, test)
            if meta['status'] != 'ok':
                all_passed = False
                case_reports.append({
                    'id': cid,
                    'mode': mode,
                    'status': meta['status'],
                    'verdict': f'not run ({meta["status"]})',
                    'passed': False,
                })
                continue

            verdict = judge.judge(bpath, test, meta, case, ref_dir, request=request)
            case_passed = verdict == 'agree'
            all_passed &= case_passed

            # Collect detailed per-rank comparisons across all verified pairs.
            per_rank: dict[int | None, dict[str, object]] = {}
            for _rep, rank, outputs in judge.pairs(bpath / cid, test, meta):
                if rank in per_rank:
                    continue
                parent = ref_dir / cid if rank is None else ref_dir / cid / f'rank{rank}'
                ref = tensorfile.read(parent / (spec['name'] + '.tensor'))
                orig, cand = outputs
                cmp_map = compare_pair(orig, cand, ref, spec['sentinel'])
                distinct_orig = (
                    len(meta['distinct'][f'rank{rank}/original'])
                    if rank is not None else 1
                )
                distinct_cand = (
                    len(meta['distinct'][f'rank{rank}/candidate'])
                    if rank is not None else 1
                )
                per_rank[rank] = {
                    'rank': rank,
                    'ref_sha256': ref.sha256(),
                    'original_sha256': orig.sha256(),
                    'candidate_sha256': cand.sha256(),
                    'repeats': test['repeats'],
                    'distinct_original': distinct_orig,
                    'distinct_candidate': distinct_cand,
                    'ref_classes': _value_classes(ref),
                    'gpu_classes': _value_classes(orig),
                    'comparisons': cmp_map,
                }

            rank_entries = [per_rank[k] for k in sorted(per_rank, key=lambda x: -1 if x is None else x)]
            summary = {
                comp_name: _aggregate_checks([entry['comparisons'][comp_name] for entry in rank_entries])
                for comp_name in ('original/candidate', 'original/reference', 'candidate/reference')
            }
            case_reports.append({
                'id': cid,
                'mode': mode,
                'dtype': spec['dtype'],
                'shape': spec['shape'],
                'ranks': test.get('ranks', 1),
                'repeats': test['repeats'],
                'status': meta['status'],
                'verdict': verdict,
                'passed': case_passed,
                'repeat_consistent': all(
                    e['distinct_original'] == 1 and e['distinct_candidate'] == 1 for e in rank_entries
                ),
                'summary': summary,
                'per_rank': rank_entries,
            })

    return {
        'passed': bool(case_reports) and all_passed,
        'producer': 'scripts/equiv/v3_references.py (stdlib Python VeriTile semantics mirror)',
        'bundles': bundle_info,
        'cases': case_reports,
    }


def _fmt_err(value: float) -> str:
    return '0' if value == 0.0 else f'{value:.3e}'


def render_markdown_report(report: dict[str, object]) -> str:
    """Render a deterministic Markdown summary of the per-case reference verdicts."""
    lines = [
        f"Producer: `{report['producer']}` | All agree: `{report['passed']}`",
        '',
        '| Case | Ranks × Repeats | Verdict | `orig/cand` | `orig/ref` & `cand/ref` max_abs / max_rel / max_ulp | Gate / Strict / NaN-Inf | Repeat consistency |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    for case in report['cases']:  # type: ignore[union-attr]
        cid = case['id']
        if case['status'] != 'ok':
            lines.append(f'| `{cid}` | — | `{case["verdict"]}` | — | — | — | — |')
            continue
        oc = case['summary']['original/candidate']
        oref = case['summary']['original/reference']
        cref = case['summary']['candidate/reference']
        oc_str = 'bit-identical' if oc['bit_identical'] else f'pass (max_abs={_fmt_err(oc["max_abs"])})'
        max_abs = max(oref['max_abs'], cref['max_abs'])
        max_rel = max(oref['max_rel'], cref['max_rel'])
        max_ulp = max(oref['max_ulp'], cref['max_ulp'])
        bit_id = oref['bit_identical'] and cref['bit_identical']
        err_str = (
            '0 / 0 / 0 (bit-identical)' if bit_id
            else f'{_fmt_err(max_abs)} / {_fmt_err(max_rel)} / {max_ulp}'
        )
        gate_bad = max(oref['gate'], cref['gate'])
        nan_bad = max(oref['nan_inf'], cref['nan_inf'])
        strict_str = (
            'n/a' if oref['strict'] is None
            else str(max(oref['strict'], cref['strict']))
        )
        rep_str = f'consistent ({case["repeats"]}/{case["repeats"]}, distinct=1)' if case['repeat_consistent'] else 'flaky'
        lines.append(
            f'| `{cid}` | {case["ranks"]} × {case["repeats"]} | `{case["verdict"]}` | {oc_str} '
            f'| {err_str} | {gate_bad} / {strict_str} / {nan_bad} | {rep_str} |'
        )
    return '\n'.join(lines) + '\n'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Directory in which to write the 21 reference .tensor files')
    parser.add_argument('--digests-out', type=Path, help='Optional JSON file to write {relpath: sha256} digests')
    parser.add_argument('--agree', type=Path, help='Optional path to unmodified results/v3-agree-001 bundle')
    parser.add_argument('--dist', type=Path, help='Optional path to unmodified results/v3-dist-001 bundle')
    parser.add_argument('--request-commit', help='Default 40-hex merged request commit for supplied bundles')
    parser.add_argument('--agree-request-commit', help='40-hex merged request commit override for --agree')
    parser.add_argument('--dist-request-commit', help='40-hex merged request commit override for --dist')
    parser.add_argument('--format', choices=('markdown', 'json'), default='markdown')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.out is None and args.agree is None and args.dist is None and args.digests_out is None:
        parser.error('supply --out <dir>, --digests-out <file>, and/or --agree / --dist bundle paths')
    try:
        refs = build_all_references(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            target_dir = args.out if args.out is not None else Path(tmp) / 'refs'
            digests = write_references(target_dir, refs)
            if args.digests_out is not None:
                args.digests_out.parent.mkdir(parents=True, exist_ok=True)
                args.digests_out.write_text(json.dumps(digests, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            if args.agree is not None or args.dist is not None:
                report = evaluate_against_bundles(
                    target_dir,
                    agree_dir=args.agree,
                    dist_dir=args.dist,
                    request_commit=args.request_commit,
                    agree_request_commit=args.agree_request_commit,
                    dist_request_commit=args.dist_request_commit,
                    repo_root=REPO_ROOT,
                )
                if args.format == 'json':
                    print(json.dumps({'digests': digests, 'report': report}, indent=2, sort_keys=True))
                else:
                    print(render_markdown_report(report), end='')
                return 0 if report['passed'] else 1
            if args.format == 'json':
                print(json.dumps({'count': len(digests), 'digests': digests}, indent=2, sort_keys=True))
            else:
                print(f'Wrote {len(digests)} V3 reference tensors to {target_dir}')
            return 0
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as err:
        print(f'error: {err}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
