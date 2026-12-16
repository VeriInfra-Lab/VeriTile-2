#!/usr/bin/env python3
"""Compare VeriTile interpreter / S4 explorer outputs against `tutorial-04-08/judge.py`.

Reads the immutable `experiments/interp_gpu/batches/tutorial-04-08/batch.json` inputs
and independent Python model (`judge.py`), invokes the real Lean VeriTile interpreter
(`VeriTile.Interp`) and S4 schedule explorer (`VeriTile.Dist.Explore`) via
`tests.lean.dist.Tutorial0408InterpCompare`, and compares every allowed output set
(with optional cross-check against a published GPU result bundle).

Usage:
    PYTHONPATH=scripts python3 -B experiments/interp_gpu/tutorial_04_08_interp/compare.py [--json] [--gpu-bundle <dir>]

Exit codes:
    0  every explored case agrees with `judge.py` within the recorded scope and no unexpected mismatch occurred
    1  at least one unexpected semantic/tolerance mismatch or comparison failure was detected
    2  usage, I/O, or Lean invocation error
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BATCH_DIR = ROOT / 'experiments' / 'interp_gpu' / 'batches' / 'tutorial-04-08'
SCRIPTS = ROOT / 'scripts'
RUNNER_LEAN = HERE / 'runner.lean'

for p in (str(SCRIPTS), str(BATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gpurun import run as gpurun_run  # noqa: E402
from interp import compare as interp_compare, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import judge as batch_judge  # noqa: E402


def _bf16_tensor_to_u16_list(tensor):
    if tensor.dtype != 'bf16':
        raise ValueError(f'expected bf16 tensor, got {tensor.dtype}')
    count = len(tensor.data) // 2
    return list(struct.unpack(f'<{count}H', tensor.data))


def _u16_list_to_bf16_tensor(bits_list, shape):
    raw = struct.pack(f'<{len(bits_list)}H', *(int(b) & 0xFFFF for b in bits_list))
    return Tensor('bf16', tuple(shape), raw)


def _int_list_to_i32_tensor(vals, shape=None):
    shape = (len(vals),) if shape is None else tuple(shape)
    raw = b''.join(int(v).to_bytes(4, 'little', signed=True) for v in vals)
    return Tensor('int32', shape, raw)


def build_lean_payload(batch, sample_count=16):
    """Build exact JSON input payload for `Tutorial0408InterpCompare` from `batch.json`."""
    t04_items = []
    t08_items = []
    for test in batch['tests']:
        inputs = batch_judge._regenerate_inputs(test)
        launch = test['launch']
        if launch['tutorial'] == '04':
            m, n, g, topk, rounds = (
                launch['M'], launch['N'], launch['G'], launch['topk'], launch['rounds'],
            )
            max_m = m * topk
            tok_bits = _bf16_tensor_to_u16_list(inputs['tokens'])
            exp_vals, _ = interp_compare.decode(inputs['exp_indices'])
            scatter_indices = []
            tokens_by_rank = []
            counts_by_rank = []
            for r in range(2):
                exp_r = [int(v) for v in exp_vals[r * max_m:(r + 1) * max_m]]
                # Match `exp_indices.flatten().argsort(stable=True).argsort().int()` in T04:315-316.
                order = sorted(range(max_m), key=lambda i: exp_r[i])
                scatter = [0] * max_m
                for sorted_pos, orig_pos in enumerate(order):
                    scatter[orig_pos] = sorted_pos
                scatter_indices.append(scatter)
                tokens_by_rank.append(tok_bits[r * m * n:(r + 1) * m * n])
                cnt = [0] * g
                for e in exp_r:
                    cnt[e] += 1
                counts_by_rank.append(cnt)
            t04_items.append({
                'id': test['id'],
                'M': m,
                'N': n,
                'G': g,
                'topk': topk,
                'rounds': rounds,
                'sample_count': sample_count,
                'scatter_indices': scatter_indices,
                'tokens_bits': tokens_by_rank,
                'expert_counts': counts_by_rank,
            })
        elif launch['tutorial'] == '08':
            k_local = launch['K_local']
            block_k = launch['BLOCK_K']
            rows_logical = launch['M'] // launch['row_repeat']
            cols_logical = launch['N'] // launch['col_repeat']
            a_bits = _bf16_tensor_to_u16_list(inputs['A'])
            b_bits = _bf16_tensor_to_u16_list(inputs['B'])
            a_stride = rows_logical * k_local
            b_stride = cols_logical * k_local
            t08_items.append({
                'id': test['id'],
                'K_local': k_local,
                'BLOCK_K': block_k,
                'rows_logical': rows_logical,
                'cols_logical': cols_logical,
                'A_bits': [a_bits[0:a_stride], a_bits[a_stride:2 * a_stride]],
                'B_bits': [b_bits[0:b_stride], b_bits[b_stride:2 * b_stride]],
            })
        else:
            raise ValueError(f"unsupported tutorial {launch['tutorial']!r}")
    return {'t04': t04_items, 't08': t08_items}


def run_lean_interpreter(payload, runner_path=RUNNER_LEAN, cwd=ROOT):
    """Execute the Lean VeriTile interpreter & S4 explorer and return parsed JSON."""
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / 'input.json'
        out_path = Path(tmp) / 'output.json'
        in_path.write_text(json.dumps(payload))
        proc = subprocess.run(
            ['lake', 'env', 'lean', '--run', str(runner_path), str(in_path), str(out_path)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f'Lean runner failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
            )
        return json.loads(out_path.read_text())


def _expand_t08_logical(bits_flat, rows_local_logical, cols_logical, row_repeat, col_repeat, m_local, n):
    grid = []
    for li in range(rows_local_logical):
        row = []
        for j in range(cols_logical):
            b = int(bits_flat[li * cols_logical + j]) & 0xFFFF
            row.append(struct.pack('<H', b))
        grid.append(row)
    return batch_judge._expand_bands(grid, row_repeat, col_repeat, m_local, n)


def _load_gpu_outputs(bundle_dir, test):
    """Read distinct observed tensors per `(rank, output_name)` from a GPU result bundle."""
    tdir = Path(bundle_dir) / test['id']
    meta = json.loads((tdir / 'meta.json').read_text())
    if meta.get('status') != 'ok':
        return None
    out = {}
    for rank in range(test['ranks']):
        for spec in test['outputs']:
            key = f"rank{rank}/{spec['name']}"
            digests = list(meta['distinct'][key].keys())
            tensors = [
                tensorfile.read(tdir / 'out' / key / (d + '.tensor'), d)
                for d in digests
            ]
            out[rank, spec['name']] = tensors
    return out


def _compare_t04_case(test, lean_entry, gpu_outputs=None):
    model = batch_judge.model_allowed_outputs(test)
    launch = test['launch']
    m, n, g, topk = launch['M'], launch['N'], launch['G'], launch['topk']
    max_m = m * topk
    sentinel_by_name = {s['name']: s.get('sentinel') for s in test['outputs']}

    outputs_cmp = {}
    mismatches = []

    for mode_key in ('s4_unquiet', 's4_quiet'):
        mode_data = lean_entry[mode_key]
        if mode_data['total_cutoff'] > 0 or mode_data['total_stuck'] > 0:
            mismatches.append({
                'mode': mode_key,
                'class': 'liveness',
                'detail': f"S4 sampler observed stuck={mode_data['total_stuck']}, cutoff={mode_data['total_cutoff']}",
            })
        if mode_data['max_distinct_per_phase'] != 1:
            mismatches.append({
                'mode': mode_key,
                'class': 'flaky',
                'detail': f"expected 1 distinct final state per phase, got {mode_data['max_distinct_per_phase']}",
            })
        if not mode_data.get('unpacked_h4_matches_row_packed', False):
            mismatches.append({
                'mode': mode_key,
                'class': 'semantics',
                'detail': 'unpacked H=4 multi-cell S4 check disagreed with row-packed H=1 projection',
            })
        for r in range(2):
            interp_tensors = {
                'gather_index': _int_list_to_i32_tensor(lean_entry['gather_index'][r], (max_m,)),
                'dispatch_splits': _int_list_to_i32_tensor(mode_data['dispatch_splits'][r], (g + 2,)),
                'dispatch_buf': _u16_list_to_bf16_tensor(mode_data['dispatch_buf_bits'][r], (2 * max_m, n)),
                'combined': _u16_list_to_bf16_tensor(mode_data['combined_bits'][r], (max_m, n)),
            }
            for name, ten in interp_tensors.items():
                refs = model['allowed'][r][name]
                ok, category, detail = batch_judge.classify_tensor(
                    test, name, ten, refs, sentinel_by_name.get(name),
                )
                exact_sha = ten.sha256() in {ref.sha256() for ref in refs}
                rec = {
                    'interp_sha256': ten.sha256(),
                    'python_allowed_sha256': [ref.sha256() for ref in refs],
                    'exact_sha256_match': exact_sha,
                    'passed': ok and exact_sha,
                    'class': None if (ok and exact_sha) else (category or 'semantics'),
                    'max_abs': detail['checks']['max_abs'],
                    'max_ulp': detail['checks']['max_ulp'],
                }
                if gpu_outputs is not None:
                    g_tens = gpu_outputs[r, name]
                    rec['gpu_exact_sha256_match'] = all(g.sha256() == ten.sha256() for g in g_tens)
                outputs_cmp[f'{mode_key}/rank{r}/{name}'] = rec
                if not rec['passed']:
                    mismatches.append({
                        'mode': mode_key,
                        'rank': r,
                        'output': name,
                        'class': rec['class'],
                        'detail': detail,
                    })

    # Verify the exhaustive probes: delivery-only explores all 8! / 2^4 = 2,520 S4
    # initiation+delivery interleavings with 1 distinct final state, and the CTA-first
    # probe separates unmodified (`withQuiet = false`) from repaired (`withQuiet = true`).
    deliv = lean_entry['exhaustive_delivery_only_combine']
    if (deliv['truncated'] or deliv['deadlocks'] != 0
            or deliv['complete_schedules'] != 2520 or deliv['distinct_finals'] != 1):
        mismatches.append({
            'mode': 'exhaustive_delivery_only_combine',
            'class': 'liveness',
            'detail': deliv,
        })
    cta_probe = lean_entry['cta_first_unquiet_vs_quiet']
    if not (cta_probe['unquiet_all_ctas_done'] and cta_probe['unquiet_pending_transfers'] == 8
            and not cta_probe['quiet_all_ctas_done'] and cta_probe['quiet_pending_transfers'] == 8):
        mismatches.append({
            'mode': 'cta_first_unquiet_vs_quiet',
            'class': 'semantics',
            'detail': cta_probe,
        })

    return {
        'id': test['id'],
        'tutorial': '04',
        'agreement': len(mismatches) == 0,
        'mismatches': mismatches,
        'k7_admits': lean_entry['k7_admits'],
        'python_schedules_explored': model['schedules_explored'],
        'exhaustive_full_cta_probe': lean_entry['exhaustive_full_cta_probe'],
        'exhaustive_delivery_only_combine': deliv,
        'cta_first_unquiet_vs_quiet': cta_probe,
        's4_unquiet_summary': {
            k: lean_entry['s4_unquiet'][k]
            for k in (
                'with_quiet', 'phases', 'samples_per_phase', 'total_complete',
                'total_stuck', 'total_cutoff', 'max_distinct_per_phase',
                'unpacked_h4_samples', 'unpacked_h4_matches_row_packed',
            )
        },
        's4_quiet_summary': {
            k: lean_entry['s4_quiet'][k]
            for k in (
                'with_quiet', 'phases', 'samples_per_phase', 'total_complete',
                'total_stuck', 'total_cutoff', 'max_distinct_per_phase',
                'unpacked_h4_samples', 'unpacked_h4_matches_row_packed',
            )
        },
        'outputs': outputs_cmp,
    }


def _compare_t08_case(test, lean_entry, gpu_outputs=None):
    model = batch_judge.model_allowed_outputs(test)
    launch = test['launch']
    m, n = launch['M'], launch['N']
    row_rep, col_rep = launch['row_repeat'], launch['col_repeat']
    m_local = m // 2
    rows_local_logical = m_local // row_rep
    cols_logical = n // col_rep
    sentinel = next(s.get('sentinel') for s in test['outputs'] if s['name'] == 'reduced')

    mismatches = []
    outputs_cmp = {}

    for mode_key in ('reduced_bf16_storage', 'reduced_binary64_unrounded'):
        for r in range(2):
            refs = model['allowed'][r]['reduced']
            ref_shas = [ref.sha256() for ref in refs]
            interp_variants = [
                _expand_t08_logical(bits, rows_local_logical, cols_logical, row_rep, col_rep, m_local, n)
                for bits in lean_entry[mode_key][r]
            ]
            interp_shas = [t.sha256() for t in interp_variants]
            per_variant = []
            for ten in interp_variants:
                ok, category, detail = batch_judge.classify_tensor(test, 'reduced', ten, refs, sentinel)
                exact_sha = ten.sha256() in set(ref_shas)
                vrec = {
                    'interp_sha256': ten.sha256(),
                    'exact_sha256_match': exact_sha,
                    'passed': ok,
                    'class': None if ok else category,
                    'max_abs': detail['checks']['max_abs'],
                    'max_ulp': detail['checks']['max_ulp'],
                    'nan_inf': detail['checks']['nan_inf'],
                    'gate': detail['checks']['gate'],
                }
                if gpu_outputs is not None:
                    g_tens = gpu_outputs[r, 'reduced']
                    vrec['gpu_exact_sha256_match'] = all(g.sha256() == ten.sha256() for g in g_tens)
                    vrec['gpu_compare_passed'] = all(
                        interp_compare.compare(g, ten, sentinel)['passed'] for g in g_tens
                    )
                per_variant.append(vrec)
                if not ok:
                    mismatches.append({
                        'mode': mode_key,
                        'rank': r,
                        'output': 'reduced',
                        'class': category,
                        'detail': detail,
                    })
            outputs_cmp[f'{mode_key}/rank{r}/reduced'] = {
                'interp_allowed_sha256': interp_shas,
                'python_allowed_sha256': ref_shas,
                'subset_of_python_exact': set(interp_shas).issubset(set(ref_shas)),
                'variants': per_variant,
            }

    # Measure the direct difference between the two Binary64 carrier boundary modes
    # (`bf16_storage` vs `binary64_unrounded`), illustrating Page I intermediate rounding.
    mode_diffs = {}
    for r in range(2):
        t_bf16 = _expand_t08_logical(
            lean_entry['reduced_bf16_storage'][r][0],
            rows_local_logical, cols_logical, row_rep, col_rep, m_local, n,
        )
        t_unr = _expand_t08_logical(
            lean_entry['reduced_binary64_unrounded'][r][0],
            rows_local_logical, cols_logical, row_rep, col_rep, m_local, n,
        )
        chk = interp_compare.compare(t_unr, t_bf16, sentinel)
        mode_diffs[f'rank{r}'] = {
            'passed_gate': chk['passed'],
            'gate_failing_cells': chk['gate'],
            'max_abs': chk['max_abs'],
            'max_ulp': chk['max_ulp'],
            'nan_inf': chk['nan_inf'],
        }

    # Check whether the union of the two Binary64 carrier boundary modes equals Python's allowed set.
    union_matches_python = True
    bf16_strict_subset = False
    for r in range(2):
        s_bf16 = set(outputs_cmp[f'reduced_bf16_storage/rank{r}/reduced']['interp_allowed_sha256'])
        s_unr = set(outputs_cmp[f'reduced_binary64_unrounded/rank{r}/reduced']['interp_allowed_sha256'])
        s_py = set(outputs_cmp[f'reduced_bf16_storage/rank{r}/reduced']['python_allowed_sha256'])
        if (s_bf16 | s_unr) != s_py:
            union_matches_python = False
        if s_bf16 < s_py:
            bf16_strict_subset = True

    # Check S4 handoff exhaustive exploration.
    cleared = lean_entry['s4_handoff_cleared']
    stale = lean_entry['s4_handoff_stale_ready']
    if cleared['truncated'] or cleared['deadlocks'] != 0 or cleared['distinct_finals'] != 1:
        mismatches.append({'mode': 's4_handoff_cleared', 'class': 'liveness', 'detail': cleared})
    if stale['truncated'] or stale['deadlocks'] != 0 or not stale['observed_stale_sentinel']:
        mismatches.append({'mode': 's4_handoff_stale_ready', 'class': 'semantics', 'detail': stale})

    return {
        'id': test['id'],
        'tutorial': '08',
        'agreement': len(mismatches) == 0,
        'mismatches': mismatches,
        'k19_admits': lean_entry['k19_admits'],
        'k21_admits': lean_entry['k21_admits'],
        'python_schedules_explored': model['schedules_explored'],
        'bf16_storage_strict_subset_of_python': bf16_strict_subset,
        'union_modes_equal_python_allowed_set': union_matches_python,
        'bf16_vs_unrounded_diff': mode_diffs,
        's4_handoff_cleared': cleared,
        's4_handoff_stale_ready': stale,
        'outputs': outputs_cmp,
    }


def compare_results(batch, lean_data, gpu_bundle=None):
    """Compare Lean VeriTile interpreter outputs against `judge.py` for every test in `batch`."""
    t04_by_id = {entry['id']: entry for entry in lean_data['t04']}
    t08_by_id = {entry['id']: entry for entry in lean_data['t08']}
    reports = []
    for test in batch['tests']:
        tid = test['id']
        gpu_out = _load_gpu_outputs(gpu_bundle, test) if gpu_bundle is not None else None
        if test['launch']['tutorial'] == '04':
            if tid not in t04_by_id:
                raise ValueError(f'missing T04 Lean result for {tid}')
            reports.append(_compare_t04_case(test, t04_by_id[tid], gpu_outputs=gpu_out))
        else:
            if tid not in t08_by_id:
                raise ValueError(f'missing T08 Lean result for {tid}')
            reports.append(_compare_t08_case(test, t08_by_id[tid], gpu_outputs=gpu_out))
    passed = all(r['agreement'] for r in reports)
    return {
        'batch_id': batch['batch_id'],
        'passed': passed,
        'tests': reports,
    }


def render_markdown(report):
    lines = [
        f"VeriTile interpreter comparison for `{report['batch_id']}` (passed={report['passed']})",
        '',
        '| Test ID | Tutorial | Agreement | Details |',
        '| --- | --- | --- | --- |',
    ]
    for t in report['tests']:
        if t['tutorial'] == '04':
            unq = t['s4_unquiet_summary']
            q = t['s4_quiet_summary']
            probe = t['exhaustive_full_cta_probe']
            deliv = t['exhaustive_delivery_only_combine']
            cta = t['cta_first_unquiet_vs_quiet']
            detail = (
                f"K7 exact; S4 delivery-only exhaustive={deliv['complete_schedules']} "
                f"(finals={deliv['distinct_finals']}, truncated={deliv['truncated']}); "
                f"full 4-CTA fuel-8 truncated={probe['truncated']}; "
                f"CTA-first unquiet done={cta['unquiet_all_ctas_done']} (pending={cta['unquiet_pending_transfers']}), "
                f"quiet done={cta['quiet_all_ctas_done']} (pending={cta['quiet_pending_transfers']}); "
                f"sampled unquiet={unq['total_complete']}, quiet={q['total_complete']} (H=4 ok={unq['unpacked_h4_matches_row_packed']})"
            )
        else:
            cl = t['s4_handoff_cleared']
            st = t['s4_handoff_stale_ready']
            detail = (
                f"K19+K21 Binary64 exact match; source_rounded admits={t['k19_admits']['source_rounded']}; "
                f"bf16_storage⊂python={t['bf16_storage_strict_subset_of_python']}; "
                f"union==python={t['union_modes_equal_python_allowed_set']}; "
                f"S4 handoff cleared={cl['complete_schedules']} (truncated={cl['truncated']}), "
                f"stale_sentinel={st['observed_stale_sentinel']}"
            )
        status = 'agree' if t['agreement'] else 'MISMATCH'
        lines.append(f"| `{t['id']}` | T{t['tutorial']} | {status} | {detail} |")
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=BATCH_DIR, help='path to tutorial-04-08 batch directory')
    parser.add_argument('--sample-count', type=int, default=16, help='S4 sampled schedules per T04 phase')
    parser.add_argument('--lean-output', type=Path, help='use precomputed Lean JSON output instead of invoking Lean')
    parser.add_argument('--save-lean-output', type=Path, help='save raw Lean JSON output to this path')
    parser.add_argument('--gpu-bundle', type=Path, help='optional path to results/tutorial-04-08 bundle')
    parser.add_argument('--json', dest='as_json', action='store_true', help='emit JSON report')
    args = parser.parse_args(argv)

    try:
        batch = gpurun_run.load_batch(args.batch)
        if args.lean_output is not None:
            lean_data = json.loads(args.lean_output.read_text())
        else:
            payload = build_lean_payload(batch, sample_count=args.sample_count)
            lean_data = run_lean_interpreter(payload)
            if args.save_lean_output is not None:
                args.save_lean_output.write_text(json.dumps(lean_data, indent=2) + '\n')
        report = compare_results(batch, lean_data, gpu_bundle=args.gpu_bundle)
    except Exception as err:
        print(f'error: {err}', file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_markdown(report))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
