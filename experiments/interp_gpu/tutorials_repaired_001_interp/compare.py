#!/usr/bin/env python3
"""Compare VeriTile interpreter / S4 explorer outputs against `tutorials-repaired-001/judge.py` and GPU results.

Covers the 6 repaired T04/T08 cases of `experiments/interp_gpu/batches/tutorials-repaired-001/batch.json`
(Issue #1921 / #279):
- `t04/fixed/normal`, `t04/fixed/boundary`: repaired K6 (`04-deepseek-infer-all2all-fixed.py`,
  `withQuiet = true`) + verbatim K7 (`calc_gather_index._kernel`).
- `t08/mesh_fixed/normal`, `t08/mesh_fixed/boundary`: repaired K19 `acq_rel` producer
  (`08-overlapping-gemm-reduce-scatter-fixed.py`) + repaired full-mesh handoff
  (`reduce_scatter_mesh_fixed.py`) + verbatim K21 (`add_continuous_kernel`).
- `t08/ring_repaired/normal`, `t08/ring_repaired/boundary`: repaired K19 `acq_rel` producer
  paired with `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py`, which is our own
  newly written single-CTA fused ring, not the upstream form.

Usage:
    python3 -B experiments/interp_gpu/tutorials_repaired_001_interp/compare.py [--json] [--gpu-bundle <dir>]

Exit codes:
    0  every explored case agrees with `judge.py` (and with `--gpu-bundle` when supplied)
    1  at least one unexpected mismatch or comparison failure was detected
    2  usage, I/O, or Lean invocation error
"""
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BATCH_DIR = ROOT / 'experiments' / 'interp_gpu' / 'batches' / 'tutorials-repaired-001'
SCRIPTS = ROOT / 'scripts'
RUNNER_LEAN = HERE / 'runner.lean'
TARGET_TUTORIALS = ('04', '08')
TARGET_TEST_IDS = (
    't04/fixed/normal',
    't04/fixed/boundary',
    't08/mesh_fixed/normal',
    't08/mesh_fixed/boundary',
    't08/ring_repaired/normal',
    't08/ring_repaired/boundary',
)

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run as gpurun_run  # noqa: E402
from interp import compare as interp_compare, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402


def _load_batch_judge():
    spec = importlib.util.spec_from_file_location(
        'tutorials_repaired_001_judge', BATCH_DIR / 'judge.py',
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


batch_judge = _load_batch_judge()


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


def target_tests(batch):
    """Return the 6 repaired T04/T08 tests from `tutorials-repaired-001`."""
    selected = [t for t in batch['tests'] if t['launch']['tutorial'] in TARGET_TUTORIALS]
    got_ids = tuple(t['id'] for t in selected)
    if got_ids != TARGET_TEST_IDS:
        raise ValueError(f'unexpected T04/T08 test list {got_ids!r}; expected {TARGET_TEST_IDS!r}')
    return selected


def build_lean_payload(batch, sample_count=16, ring_sample_count=32):
    """Build exact JSON input payload for `TutorialsRepaired001InterpCompare` from `batch.json`."""
    t04_items = []
    t08_items = []
    for test in target_tests(batch):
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
                'variant': launch['variant'],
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
                'variant': launch['variant'],
                'K_local': k_local,
                'BLOCK_K': block_k,
                'rows_logical': rows_logical,
                'cols_logical': cols_logical,
                'ring_sample_count': ring_sample_count,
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
    """Read distinct observed tensors and repeat counts per `(rank, output_name)` from a GPU bundle."""
    tdir = Path(bundle_dir) / test['id']
    meta = json.loads((tdir / 'meta.json').read_text())
    if meta.get('status') != 'ok':
        raise ValueError(f"{test['id']}: GPU bundle status is {meta.get('status')!r}, expected 'ok'")
    out = {}
    for rank in range(test['ranks']):
        for spec in test['outputs']:
            key = f"rank{rank}/{spec['name']}"
            distinct_map = meta['distinct'][key]
            entries = []
            for digest, repeats in distinct_map.items():
                ten = tensorfile.read(tdir / 'out' / key / (digest + '.tensor'), digest)
                entries.append({'sha256': digest, 'repeats': repeats, 'tensor': ten})
            out[rank, spec['name']] = entries
    return out


def _compare_t04_case(test, lean_entry, gpu_outputs=None):
    model = batch_judge.model_allowed_outputs(test)
    launch = test['launch']
    m, n, g, topk = launch['M'], launch['N'], launch['G'], launch['topk']
    max_m = m * topk
    sentinel_by_name = {s['name']: s.get('sentinel') for s in test['outputs']}

    outputs_cmp = {}
    mismatches = []

    # Repaired T04 (`04-deepseek-infer-all2all-fixed.py`) corresponds to `s4_quiet` (`withQuiet = true`);
    # `s4_unquiet` (`withQuiet = false`) is also checked as the unmodified contrast.
    for mode_key in ('s4_quiet', 's4_unquiet'):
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

    quiet_data = lean_entry['s4_quiet']
    unquiet_data = lean_entry['s4_unquiet']
    all_equal = True
    for r in range(2):
        interp_tensors = {
            'gather_index': _int_list_to_i32_tensor(lean_entry['gather_index'][r], (max_m,)),
            'dispatch_splits': _int_list_to_i32_tensor(quiet_data['dispatch_splits'][r], (g + 2,)),
            'dispatch_buf': _u16_list_to_bf16_tensor(quiet_data['dispatch_buf_bits'][r], (2 * max_m, n)),
            'combined': _u16_list_to_bf16_tensor(quiet_data['combined_bits'][r], (max_m, n)),
        }
        unquiet_tensors = {
            'gather_index': _int_list_to_i32_tensor(lean_entry['gather_index'][r], (max_m,)),
            'dispatch_splits': _int_list_to_i32_tensor(unquiet_data['dispatch_splits'][r], (g + 2,)),
            'dispatch_buf': _u16_list_to_bf16_tensor(unquiet_data['dispatch_buf_bits'][r], (2 * max_m, n)),
            'combined': _u16_list_to_bf16_tensor(unquiet_data['combined_bits'][r], (max_m, n)),
        }
        for name, ten in interp_tensors.items():
            refs = model['allowed'][r][name]
            ref_shas = [ref.sha256() for ref in refs]
            interp_shas = [ten.sha256()]
            ok, category, detail = batch_judge.classify_tensor(
                test, name, ten, refs, sentinel_by_name.get(name),
            )
            exact_equal = set(interp_shas) == set(ref_shas)
            unquiet_matches = unquiet_tensors[name].sha256() == ten.sha256()
            if not unquiet_matches:
                mismatches.append({
                    'mode': 's4_unquiet',
                    'rank': r,
                    'output': name,
                    'class': 'semantics',
                    'detail': 's4_unquiet complete output diverged from s4_quiet',
                })
            rec = {
                'interp_set_sha256': interp_shas,
                'judge_set_sha256': ref_shas,
                'set_relation': 'equal' if exact_equal else ('subset' if set(interp_shas) < set(ref_shas) else 'mismatch'),
                'passed': ok and exact_equal,
                'class': None if (ok and exact_equal) else (category or 'semantics'),
                'max_abs': detail['checks']['max_abs'],
                'max_ulp': detail['checks']['max_ulp'],
            }
            if not exact_equal:
                all_equal = False
            if not rec['passed']:
                mismatches.append({
                    'mode': 's4_quiet',
                    'rank': r,
                    'output': name,
                    'class': rec['class'],
                    'detail': detail,
                })
            if gpu_outputs is not None:
                g_entries = gpu_outputs[r, name]
                g_shas = [e['sha256'] for e in g_entries]
                gpu_flaky = len(g_entries) > 1
                gpu_in_interp = all(e['sha256'] in set(interp_shas) for e in g_entries)
                gpu_in_judge = all(e['sha256'] in set(ref_shas) for e in g_entries)
                gpu_checks = []
                for e in g_entries:
                    g_ok, g_cat, g_det = batch_judge.classify_tensor(
                        test, name, e['tensor'], [ten], sentinel_by_name.get(name),
                    )
                    gpu_checks.append({
                        'sha256': e['sha256'],
                        'repeats': e['repeats'],
                        'passed_vs_interp': g_ok and e['sha256'] == ten.sha256(),
                        'class_vs_interp': None if (g_ok and e['sha256'] == ten.sha256()) else (g_cat or 'semantics'),
                        'max_abs': g_det['checks']['max_abs'],
                        'max_ulp': g_det['checks']['max_ulp'],
                    })
                    if not (g_ok and e['sha256'] == ten.sha256()):
                        mismatches.append({
                            'mode': 'gpu_vs_interp',
                            'rank': r,
                            'output': name,
                            'class': g_cat or 'semantics',
                            'detail': g_det,
                        })
                if gpu_flaky:
                    mismatches.append({
                        'mode': 'gpu_vs_interp',
                        'rank': r,
                        'output': name,
                        'class': 'flaky',
                        'detail': f'GPU observed {len(g_entries)} distinct outputs across repeats',
                    })
                rec['gpu_observed_sha256'] = g_shas
                rec['gpu_in_interp_set'] = gpu_in_interp
                rec['gpu_in_judge_set'] = gpu_in_judge
                rec['gpu_checks'] = gpu_checks
            outputs_cmp[f'rank{r}/{name}'] = rec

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

    if mismatches:
        verdict = 'mismatch:' + ','.join(sorted({m['class'] for m in mismatches}))
    else:
        verdict = 'equal' if all_equal else 'subset'

    return {
        'id': test['id'],
        'tutorial': '04',
        'variant': launch['variant'],
        'agreement': len(mismatches) == 0,
        'verdict': verdict,
        'mismatches': mismatches,
        'k7_admits': lean_entry['k7_admits'],
        'python_schedules_explored': model['schedules_explored'],
        'exhaustive_full_cta_probe': lean_entry['exhaustive_full_cta_probe'],
        'exhaustive_delivery_only_combine': deliv,
        'cta_first_unquiet_vs_quiet': cta_probe,
        's4_quiet_summary': {
            k: quiet_data[k]
            for k in (
                'with_quiet', 'phases', 'samples_per_phase', 'total_complete',
                'total_stuck', 'total_cutoff', 'max_distinct_per_phase',
                'unpacked_h4_samples', 'unpacked_h4_matches_row_packed',
            )
        },
        's4_unquiet_summary': {
            k: unquiet_data[k]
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
    variant = launch['variant']
    m, n = launch['M'], launch['N']
    row_rep, col_rep = launch['row_repeat'], launch['col_repeat']
    m_local = m // 2
    rows_local_logical = m_local // row_rep
    cols_logical = n // col_rep
    sentinel = next(s.get('sentinel') for s in test['outputs'] if s['name'] == 'reduced')

    mismatches = []
    outputs_cmp = {}
    bf16_strict_subset = False
    union_matches_judge = True

    for r in range(2):
        refs = model['allowed'][r]['reduced']
        ref_shas = [ref.sha256() for ref in refs]
        bf16_variants = [
            _expand_t08_logical(bits, rows_local_logical, cols_logical, row_rep, col_rep, m_local, n)
            for bits in lean_entry['reduced_bf16_storage'][r]
        ]
        unr_variants = [
            _expand_t08_logical(bits, rows_local_logical, cols_logical, row_rep, col_rep, m_local, n)
            for bits in lean_entry['reduced_binary64_unrounded'][r]
        ]
        bf16_shas = [t.sha256() for t in bf16_variants]
        unr_shas = [t.sha256() for t in unr_variants]
        union_shas = list(dict.fromkeys(bf16_shas + unr_shas))

        for mode_name, variants in (('bf16_storage', bf16_variants), ('binary64_unrounded', unr_variants)):
            for ten in variants:
                ok, category, detail = batch_judge.classify_tensor(test, 'reduced', ten, refs, sentinel)
                if not ok:
                    mismatches.append({
                        'mode': mode_name,
                        'rank': r,
                        'output': 'reduced',
                        'class': category,
                        'detail': detail,
                    })

        s_bf16, s_unr, s_judge = set(bf16_shas), set(unr_shas), set(ref_shas)
        if not s_bf16.issubset(s_judge):
            mismatches.append({
                'mode': 'bf16_storage',
                'rank': r,
                'output': 'reduced',
                'class': 'semantics',
                'detail': f'bf16_storage set {sorted(s_bf16)} not subset of judge set {sorted(s_judge)}',
            })
        if (s_bf16 | s_unr) != s_judge:
            union_matches_judge = False
            mismatches.append({
                'mode': 'union_vs_judge',
                'rank': r,
                'output': 'reduced',
                'class': 'semantics',
                'detail': f'union {sorted(s_bf16 | s_unr)} != judge set {sorted(s_judge)}',
            })
        if s_bf16 < s_judge:
            bf16_strict_subset = True

        chk_modes = interp_compare.compare(unr_variants[0], bf16_variants[0], sentinel)
        rec = {
            'interp_bf16_storage_sha256': bf16_shas,
            'interp_binary64_unrounded_sha256': unr_shas,
            'interp_union_sha256': union_shas,
            'judge_set_sha256': ref_shas,
            'bf16_storage_relation_vs_judge': (
                'equal' if s_bf16 == s_judge else ('subset' if s_bf16 < s_judge else 'mismatch')
            ),
            'union_relation_vs_judge': 'equal' if (s_bf16 | s_unr) == s_judge else 'mismatch',
            'bf16_vs_unrounded_diff': {
                'passed_gate': chk_modes['passed'],
                'gate_failing_cells': chk_modes['gate'],
                'max_abs': chk_modes['max_abs'],
                'max_ulp': chk_modes['max_ulp'],
                'nan_inf': chk_modes['nan_inf'],
            },
        }
        if gpu_outputs is not None:
            g_entries = gpu_outputs[r, 'reduced']
            g_shas = [e['sha256'] for e in g_entries]
            gpu_flaky = len(g_entries) > 1
            gpu_in_bf16 = all(e['sha256'] in s_bf16 for e in g_entries)
            gpu_in_judge = all(e['sha256'] in s_judge for e in g_entries)
            gpu_checks = []
            for e in g_entries:
                g_ok, g_cat, g_det = batch_judge.classify_tensor(
                    test, 'reduced', e['tensor'], bf16_variants, sentinel,
                )
                g_unr_chk = interp_compare.compare(e['tensor'], unr_variants[0], sentinel)
                gpu_checks.append({
                    'sha256': e['sha256'],
                    'repeats': e['repeats'],
                    'exact_sha256_vs_bf16_storage': e['sha256'] in s_bf16,
                    'passed_vs_bf16_storage': g_ok,
                    'class_vs_bf16_storage': None if g_ok else g_cat,
                    'max_abs_vs_bf16_storage': g_det['checks']['max_abs'],
                    'max_ulp_vs_bf16_storage': g_det['checks']['max_ulp'],
                    'passed_vs_binary64_unrounded': g_unr_chk['passed'],
                    'gate_failing_vs_binary64_unrounded': g_unr_chk['gate'],
                    'max_abs_vs_binary64_unrounded': g_unr_chk['max_abs'],
                    'max_ulp_vs_binary64_unrounded': g_unr_chk['max_ulp'],
                })
                if not g_ok:
                    mismatches.append({
                        'mode': 'gpu_vs_interp_bf16_storage',
                        'rank': r,
                        'output': 'reduced',
                        'class': g_cat,
                        'detail': g_det,
                    })
            if gpu_flaky:
                mismatches.append({
                    'mode': 'gpu_vs_interp_bf16_storage',
                    'rank': r,
                    'output': 'reduced',
                    'class': 'flaky',
                    'detail': f'GPU observed {len(g_entries)} distinct outputs across repeats',
                })
            rec['gpu_observed_sha256'] = g_shas
            rec['gpu_in_interp_bf16_storage'] = gpu_in_bf16
            rec['gpu_in_judge_set'] = gpu_in_judge
            rec['gpu_checks'] = gpu_checks

        outputs_cmp[f'rank{r}/reduced'] = rec

    # Check S4 K19 acq_rel handoff exhaustive exploration.
    cleared = lean_entry['s4_handoff_cleared']
    stale = lean_entry['s4_handoff_stale_ready']
    if cleared['truncated'] or cleared['deadlocks'] != 0 or cleared['distinct_finals'] != 1:
        mismatches.append({'mode': 's4_handoff_cleared', 'class': 'liveness', 'detail': cleared})
    if stale['truncated'] or stale['deadlocks'] != 0 or not stale['observed_stale_sentinel']:
        mismatches.append({'mode': 's4_handoff_stale_ready', 'class': 'semantics', 'detail': stale})

    # For `ring_repaired` (our own newly written single-CTA fused ring, not the upstream form),
    # also verify the 2-rank fused ring S4 launch results and cross-check its outputs against K21.
    s4_ring2 = lean_entry.get('s4_ring2')
    if variant == 'ring_repaired':
        if s4_ring2 is None:
            mismatches.append({
                'mode': 's4_ring2',
                'class': 'semantics',
                'detail': 'missing s4_ring2 exploration record for ring_repaired case',
            })
        else:
            if s4_ring2['sampled_stuck'] > 0 or s4_ring2['sampled_cutoff'] > 0 or s4_ring2['sampled_complete'] <= 0:
                mismatches.append({'mode': 's4_ring2', 'class': 'liveness', 'detail': s4_ring2})
            if s4_ring2['distinct_finals'] != 1 or not s4_ring2['all_finals_match_bf16_k21']:
                mismatches.append({'mode': 's4_ring2', 'class': 'semantics', 'detail': s4_ring2})
            if not s4_ring2['stale_red_flag_observed_sentinel']:
                mismatches.append({'mode': 's4_ring2', 'class': 'semantics', 'detail': s4_ring2})
            # Cross-check representative cell (row 0, col 0) of rank 0 and rank 1 against K21 BF16 output.
            k21_r0_c0 = lean_entry['reduced_bf16_storage'][0][0][0]
            k21_r1_c0 = lean_entry['reduced_bf16_storage'][1][0][0]
            if (s4_ring2['expected_out0_bits'] != k21_r0_c0
                    or s4_ring2['expected_out1_bits'] != k21_r1_c0):
                mismatches.append({
                    'mode': 's4_ring2',
                    'class': 'semantics',
                    'detail': (
                        f"s4_ring2 representative cells ({s4_ring2['expected_out0_bits']}, "
                        f"{s4_ring2['expected_out1_bits']}) != K21 ({k21_r0_c0}, {k21_r1_c0})"
                    ),
                })

    if mismatches:
        verdict = 'mismatch:' + ','.join(sorted({m['class'] for m in mismatches}))
    else:
        verdict = 'subset' if bf16_strict_subset else 'equal'

    result = {
        'id': test['id'],
        'tutorial': '08',
        'variant': variant,
        'agreement': len(mismatches) == 0,
        'verdict': verdict,
        'mismatches': mismatches,
        'k19_admits': lean_entry['k19_admits'],
        'k21_admits': lean_entry['k21_admits'],
        'python_schedules_explored': model['schedules_explored'],
        'bf16_storage_strict_subset_of_judge': bf16_strict_subset,
        'union_modes_equal_judge_allowed_set': union_matches_judge,
        's4_handoff_cleared': cleared,
        's4_handoff_stale_ready': stale,
        'outputs': outputs_cmp,
    }
    if s4_ring2 is not None:
        result['s4_ring2'] = s4_ring2
    return result


def compare_results(batch, lean_data, gpu_bundle=None):
    """Compare Lean VeriTile interpreter outputs against `tutorials-repaired-001/judge.py` and optional GPU bundle."""
    t04_by_id = {entry['id']: entry for entry in lean_data['t04']}
    t08_by_id = {entry['id']: entry for entry in lean_data['t08']}
    reports = []
    for test in target_tests(batch):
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
        'gpu_bundle_checked': gpu_bundle is not None,
        'tests': reports,
    }


def render_markdown(report):
    lines = [
        f"VeriTile interpreter comparison for `{report['batch_id']}` T04/T08 repaired cases "
        f"(passed={report['passed']}, gpu_checked={report['gpu_bundle_checked']})",
        '',
        '| Test ID | Variant | Verdict | Details |',
        '| --- | --- | --- | --- |',
    ]
    for t in report['tests']:
        if t['tutorial'] == '04':
            q = t['s4_quiet_summary']
            deliv = t['exhaustive_delivery_only_combine']
            cta = t['cta_first_unquiet_vs_quiet']
            gpu_note = ''
            if report['gpu_bundle_checked']:
                ok_gpu = all(o.get('gpu_in_interp_set') for o in t['outputs'].values())
                gpu_note = f'; GPU exact match={ok_gpu}'
            detail = (
                f"K7 + repaired K6 (`withQuiet=true`): exact SHA-256 on all 4 outputs x 2 ranks; "
                f"delivery-only={deliv['complete_schedules']} (finals={deliv['distinct_finals']}); "
                f"CTA-first quiet done={cta['quiet_all_ctas_done']} (pending={cta['quiet_pending_transfers']}); "
                f"sampled quiet={q['total_complete']} (H=4 ok={q['unpacked_h4_matches_row_packed']}){gpu_note}"
            )
        else:
            cl = t['s4_handoff_cleared']
            st = t['s4_handoff_stale_ready']
            r0 = t['outputs']['rank0/reduced']
            r1 = t['outputs']['rank1/reduced']
            ring_note = ''
            if 's4_ring2' in t:
                sr = t['s4_ring2']
                ring_note = (
                    f"; 2-rank fused ring S4 sampled={sr['sampled_complete']}/{sr['sampled_count']} "
                    f"(finals={sr['distinct_finals']}, stale_sentinel={sr['stale_red_flag_observed_sentinel']})"
                )
            gpu_note = ''
            if report['gpu_bundle_checked']:
                ok_gpu = r0.get('gpu_in_interp_bf16_storage') and r1.get('gpu_in_interp_bf16_storage')
                gpu_note = f'; GPU exact match bf16_storage={ok_gpu}'
            detail = (
                f"bf16_storage<judge={t['bf16_storage_strict_subset_of_judge']}, "
                f"union==judge={t['union_modes_equal_judge_allowed_set']}; "
                f"S4 handoff cleared={cl['complete_schedules']} (stale={st['observed_stale_sentinel']})"
                f"{ring_note}{gpu_note}"
            )
        lines.append(f"| `{t['id']}` | `{t['variant']}` | `{t['verdict']}` | {detail} |")
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=BATCH_DIR, help='path to tutorials-repaired-001 batch dir')
    parser.add_argument('--sample-count', type=int, default=16, help='S4 sampled schedules per T04 phase')
    parser.add_argument('--ring-sample-count', type=int, default=32, help='S4 sampled schedules for 2-rank fused ring')
    parser.add_argument('--lean-output', type=Path, help='use precomputed Lean JSON output instead of invoking Lean')
    parser.add_argument('--save-lean-output', type=Path, help='save raw Lean JSON output to this path')
    parser.add_argument('--gpu-bundle', type=Path, help='optional path to results/tutorials-repaired-001 bundle')
    parser.add_argument('--json', dest='as_json', action='store_true', help='emit JSON report')
    args = parser.parse_args(argv)

    try:
        batch = gpurun_run.load_batch(args.batch)
        if args.lean_output is not None:
            lean_data = json.loads(args.lean_output.read_text())
        else:
            payload = build_lean_payload(
                batch,
                sample_count=args.sample_count,
                ring_sample_count=args.ring_sample_count,
            )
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
