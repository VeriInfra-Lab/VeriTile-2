#!/usr/bin/env python3
"""Generate bench/equiv/speedup/results.md from raw V3 GPU result bundles (#259).

Reads the shared V3 plan (`bench/equiv/speedup/manifest.json`), extracts explicit
trust-assumption premises directly from each pair's Lean equivalence proof, validates
every supplied protocol-v1 (`v3-agree-001`, `v3-timing-001`, `v3-dist-001`) and
protocol-2 (`v3-t07-timing-001`, `v3-t08-timing-001`) raw result bundle through
`v3_judge.py`, and renders a deterministic Markdown results table.

This script never computes or emits a speedup ratio: every pair's Speedup cell is
always `withheld (owner sign-off on #258 pending)`, even when `--references` is
supplied. Ratio release belongs in a separate PR after the owner signs #258. No
claim is made beyond the measured configuration.
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
import re
from statistics import median
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
BATCHES_DIR = REPO_ROOT / 'experiments/interp_gpu/batches'
ASSUMPTIONS_LEAN = REPO_ROOT / 'VeriTile/Dist/Assumptions.lean'
DEFAULT_OUTPUT = REPO_ROOT / 'bench/equiv/speedup/results.md'

for _p in (str(SCRIPTS_DIR), str(BATCHES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v3_batches as batches  # noqa: E402
import v3_judge as judge  # noqa: E402

WITHHELD_SPEEDUP = 'withheld (owner sign-off on #258 pending)'
BUNDLE_OPTIONS = (*batches.IDS, *batches.RANK_REQUESTS)
PAIR_TIMING_OPTION = {'V3.1': 'timing', 'V3.7': 't07', 'V3.8': 't08'}
PAIR_TIMED_CASE = {'V3.1': 'V3.1/normal', 'V3.7': 'V3.7/normal', 'V3.8': 'V3.8/normal'}
PAIR_REPORT_REL = {
    'V3.1': '../softmax_fusion/REPORT.md',
    'V3.7': '../ag_gemm_overlap/REPORT.md',
    'V3.8': '../gemm_rs_overlap/REPORT.md',
}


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
    """Extract explicit `Assumption.<ident>` premises from a Lean theorem signature."""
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
    for ident in re.findall(r'\bAssumption\.([A-Za-z0-9_]+)\b', header):
        aid = labels.get(ident)
        formatted = f'{aid} (`{ident}`)' if aid else f'`{ident}`'
        if formatted not in found:
            found.append(formatted)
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
        f'Triton `{versions["triton"]}`',
    ]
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


def evaluate_bundles(
    paths: dict[str, Path | None],
    *,
    references: Path | None = None,
    request_commit: str | None = None,
    request_commits: dict[str, str | None] | None = None,
    results_commits: dict[str, str | None] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, object]:
    """Validate raw V3 bundles and return structured per-pair results."""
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
        batches.check(batches.HERE / batch_id, request)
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
        batches.check(batches.HERE / batch_id, request)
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
        gpu_case_verdicts = [
            (c['id'], gpu_verdicts.get((agree_mode, c['id']), 'not run'))
            for c in pair['cases']
        ]
        ref_case_verdicts = [
            (c['id'], ref_verdicts.get((agree_mode, c['id']), 'not supplied'))
            for c in pair['cases']
        ]
        all_pair_match = all(v == 'pair match only' for _, v in gpu_case_verdicts)
        all_agree_ref = references is not None and all(v == 'agree' for _, v in ref_case_verdicts)

        if pid == 'V3.1':
            timing_sides = v1_timing.get(timed_case)
            per_rank = None
        else:
            v2_entry = v2_timing.get(timed_case)
            timing_sides = v2_entry['sides'] if v2_entry else None
            per_rank = v2_entry['per_rank'] if v2_entry else None

        assumptions = theorem_assumptions(repo_root, pair['proof'], pair['theorem'], labels)

        if timing_sides is None:
            median_cell = 'not run'
        else:
            o = timing_sides['original']
            c = timing_sides['candidate']
            median_cell = (
                f'`{_ms(o["median_s"])}` / `{_ms(c["median_s"])}` '
                f'(p25–p75 `{_ms(o["p25_s"])}–{_ms(o["p75_s"])}` / '
                f'`{_ms(c["p25_s"])}–{_ms(c["p75_s"])}`)'
            )
        speedup_cell = WITHHELD_SPEEDUP

        if all_pair_match:
            gpu_agree_summary = f'pair match only ({len(gpu_case_verdicts)}/{len(gpu_case_verdicts)} cases)'
        else:
            gpu_agree_summary = '; '.join(f'{cid}: {v}' for cid, v in gpu_case_verdicts)

        if references is None:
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

    return {
        'passed': passed,
        'pair_rows': pair_rows,
        'bundle_meta': bundle_meta,
        'has_references': references is not None,
    }


def render_markdown(data: dict[str, object]) -> str:
    """Render deterministic Markdown for bench/equiv/speedup/results.md."""
    pair_rows: list[dict[str, object]] = data['pair_rows']  # type: ignore[assignment]
    bundle_meta: dict[str, dict[str, object]] = data['bundle_meta']  # type: ignore[assignment]

    lines: list[str] = [
        '# V3 Equivalence and Paired Timing Results Table',
        '',
        'Generated by [`scripts/equiv/make_speedup_table.py`](../../../scripts/equiv/make_speedup_table.py) '
        'from the shared [V3 manifest](manifest.json), the Lean equivalence proofs, and the validated raw GPU result bundles '
        '([#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258), '
        '[#259](https://github.com/VeriInfra-Lab/VeriTile-2/issues/259), '
        '[GpuTimingProtocol.md](../../../documents/GpuTimingProtocol.md), '
        '[GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).',
        '',
        'GPU results are empirical evidence only and never define semantics. '
        'Every timing figure below applies **strictly to its measured single-node H800 PCIe (`sm_90`) configuration** '
        '(problem shape, launch parameters, software stack, and host-timed measurement protocol) and makes no claim beyond that configuration.',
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
        t_batch = bundle_meta[t_opt]['batch_id'] if t_opt in bundle_meta else 'not supplied'
        if t_opt in bundle_meta:
            t_batch_link = f'[`{t_batch}`](../../../experiments/interp_gpu/batches/{t_batch}/batch.json)'
        else:
            t_batch_link = 'not supplied'
        lines.append(
            f'| {pid} | {row["agree_summary"]} | {row["interp_ref_summary"]} | {t_batch_link} | {row["config_summary"]} |'
        )

    lines.extend([
        '',
        '### Validated raw bundles',
        '',
        '| Bundle | Request commit | `gpu-results` commit | Environment (`env.json`) |',
        '| --- | --- | --- | --- |',
    ])

    for opt in BUNDLE_OPTIONS:
        if opt not in bundle_meta:
            continue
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
        agreement_status_text = (
            'GPU agreement remains `pair match only` (original vs candidate on GPU, as judged in #2168 and #2199); '
            'all pairs reached `agree` in the Interpreter reference column against the supplied VeriTile Lean '
            'interpreter references ([#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234), '
            '[`V3InterpReferences.lean`](../../../tests/lean/equiv/V3InterpReferences.lean), '
            '[`scripts/equiv/v3_references.py`](../../../scripts/equiv/v3_references.py)); '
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
        no_speedup_line = (
            '- **No speedup claim released:** Every Speedup cell remains `withheld (owner sign-off on #258 pending)` '
            'even though all 9 cases reached `agree` in the Interpreter reference column against `VeriTile.Interp` (`#2234`); '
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
        '',
        '## Regeneration',
        '',
        'Extract the five judged bundles from `gpu-results` (`results/v3-agree-001`, `results/v3-timing-001`, '
        '`results/v3-dist-001`, `results/v3-t07-timing-001`, `results/v3-t08-timing-001`) into `<bundles-dir>`, then run:',
        '',
        '```sh',
    ])
    if data.get('has_references'):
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
    if data.get('has_references'):
        lines.append('  --references <refs-dir> \\')
    lines.extend([
        '  --check bench/equiv/speedup/results.md',
        '```',
        '',
    ])
    return '\n'.join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in (*BUNDLE_OPTIONS, 'references'):
        parser.add_argument(f'--{option}', type=Path, help=f'Path to raw {option} bundle directory')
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
    mode.add_argument('--check', type=Path, help='Verify generated Markdown matches this file byte-for-byte')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    paths = {opt: args[opt] for opt in BUNDLE_OPTIONS}
    req_commits = {opt: args[f'{opt}_request_commit'] for opt in BUNDLE_OPTIONS}
    res_commits = {opt: args[f'{opt}_results_commit'] for opt in BUNDLE_OPTIONS}

    try:
        data = evaluate_bundles(
            paths,
            references=args['references'],
            request_commit=args['request_commit'],
            request_commits=req_commits,
            results_commits=res_commits,
        )
        rendered = render_markdown(data)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as err:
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
