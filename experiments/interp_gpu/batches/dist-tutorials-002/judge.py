#!/usr/bin/env python3
"""Development-side offline judge for batch `dist-tutorials-002` (Tutorials 05 and 07).

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/dist-tutorials-002/judge.py \\
        <bundle-dir> [--batch-dir <batch-dir>] [--request-commit <40-hex>] \\
        [--allowed-states <dir>] [--json]

Compares every distinct observed GPU output tensor across all repeats and ranks
against the model-allowed output set for Tutorial 05 (intra-node reduce-scatter)
and Tutorial 07 (overlapping all-gather + GEMM). Optional sampled-schedule final
states produced by the Lean explorer (`VeriTile.Dist.Explore.Sample.sampledFinals`)
may be supplied via `--allowed-states` and merged into each output's allowed set.

Verdicts:
- Each test and each tutorial (`T05`, `T07`) receives an explicit verdict:
  `pass`, `escalate` (observed output outside the model-allowed set), or
  `not_ok` (unsuccessful or missing GPU execution).
- Any observed output outside the model-allowed set sets `escalate: true` and
  exits 1 so it is escalated to the user.
- Invalid, incomplete, or corrupt bundles exit 2.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import operator
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import env as gpu_env, run as gpu_run
from gpurun.platform_facts import a8_link_failures, require_platform
from interp import gen_inputs, tensorfile
from interp.compare import compare, decode
from interp.tensorfile import Tensor

DEFAULT_BATCH_DIR = Path(__file__).resolve().parent
HEX40 = re.compile(r'^[0-9a-f]{40}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
DIAG_FIELDS = ('footprint', 'exact', 'nan_inf', 'gate', 'max_abs', 'max_rel', 'max_ulp')


class BundleError(ValueError):
    """The result bundle or request manifest is invalid, incomplete, or corrupt."""


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def encode_bf16(value):
    """Encode a Python float as IEEE-754 bfloat16 (round-to-nearest-even)."""
    if math.isnan(value):
        return (0x7FC0).to_bytes(2, 'little')
    if math.isinf(value):
        return (0xFF80 if value < 0 else 0x7F80).to_bytes(2, 'little')
    try:
        raw_f32 = struct.pack('<f', value)
    except OverflowError:
        return (0xFF80 if value < 0 else 0x7F80).to_bytes(2, 'little')
    bits = struct.unpack('<I', raw_f32)[0]
    upper, lower = bits >> 16, bits & 0xFFFF
    if lower > 0x8000 or (lower == 0x8000 and (upper & 1)):
        upper += 1
    return (upper & 0xFFFF).to_bytes(2, 'little')


def round_bf16(value):
    """Round a Python float to the nearest representable bfloat16 value."""
    raw = encode_bf16(value)
    upper = int.from_bytes(raw, 'little')
    return struct.unpack('<f', struct.pack('<I', upper << 16))[0]


def encode_fp16(value):
    """Encode a Python float as IEEE-754 float16 (round-to-nearest-even)."""
    if math.isnan(value):
        return (0x7E00).to_bytes(2, 'little')
    if math.isinf(value):
        return (0xFC00 if value < 0 else 0x7C00).to_bytes(2, 'little')
    try:
        return struct.pack('<e', value)
    except OverflowError:
        return (0xFC00 if value < 0 else 0x7C00).to_bytes(2, 'little')


def _compute_t05_reference(test, inputs):
    """Compute per-rank rotated-order BF16 reduce-scatter reference tensors."""
    ranks = test['ranks']
    rows = test['launch']['rows']
    n = test['launch']['N']
    m = ranks * rows
    flat_x = decode(inputs['x'])[0]
    if test['launch'].get('input_cast') == 'bf16':
        vals = [round_bf16(float(v)) for v in flat_x]
    else:
        vals = [float(v) for v in flat_x]

    rank_stride = m * n
    result = {}
    for rank in range(ranks):
        order = [(rank + 1 + step) % ranks for step in range(ranks)]
        row_offset = rank * rows * n
        out_bytes = bytearray()
        for idx in range(rows * n):
            acc = vals[order[0] * rank_stride + row_offset + idx]
            for sender in order[1:]:
                acc = round_bf16(acc + vals[sender * rank_stride + row_offset + idx])
            out_bytes += encode_bf16(acc)
        result[rank] = {'reduced': [Tensor('bf16', (rows, n), bytes(out_bytes))]}
    return result


def _compute_t07_reference(test, inputs):
    """Compute per-rank allGatherGemm reference tensors: concat(A) @ B[rank].T."""
    ranks = test['ranks']
    rows = test['launch']['rows']
    n = test['launch']['N_per_rank']
    k = test['launch']['K']
    m = ranks * rows

    flat_a = decode(inputs['A'])[0]
    flat_b = decode(inputs['B'])[0]
    ag_rows = [flat_a[r * k:(r + 1) * k] for r in range(m)]

    result = {}
    for rank in range(ranks):
        b_base = rank * n * k
        b_rows = [flat_b[b_base + col * k:b_base + (col + 1) * k] for col in range(n)]
        out_bytes = bytearray()
        for a_row in ag_rows:
            for b_row in b_rows:
                acc = sum(map(operator.mul, a_row, b_row))
                out_bytes += encode_fp16(acc)
        result[rank] = {'C': [Tensor('fp16', (m, n), bytes(out_bytes))]}
    return result


def _load_extra_allowed_states(allowed_states_dir, test):
    """Load optional sampled-schedule final states from `<dir>/<test-id>/rank<r>/<name>`."""
    extra = defaultdict(lambda: defaultdict(list))
    if allowed_states_dir is None:
        return extra
    base = Path(allowed_states_dir) / test['id']
    if not base.exists():
        return extra
    for rank in range(test['ranks']):
        rank_dir = base / f'rank{rank}'
        if not rank_dir.is_dir():
            continue
        for spec in test['outputs']:
            name = spec['name']
            single = rank_dir / f'{name}.tensor'
            state_dir = rank_dir / name
            paths = []
            if single.is_file():
                paths.append(single)
            if state_dir.is_dir():
                paths.extend(sorted(state_dir.glob('*.tensor')))
            for path in paths:
                tensor = tensorfile.read(path)
                _require(
                    tensor.dtype == spec['dtype'] and list(tensor.shape) == spec['shape'],
                    f"{test['id']} allowed state {path} has {tensor.dtype}{list(tensor.shape)}, "
                    f"expected {spec['dtype']}{spec['shape']}",
                )
                extra[rank][name].append(tensor)
    return extra


def model_allowed_outputs(test, inputs, allowed_states_dir=None):
    """Return `{rank: {output_name: [Tensor, ...]}}` of model-allowed final states."""
    tutorial = test['launch'].get('tutorial')
    if tutorial == 'T05':
        allowed = _compute_t05_reference(test, inputs)
    elif tutorial == 'T07':
        allowed = _compute_t07_reference(test, inputs)
    else:
        raise BundleError(f"test {test['id']!r}: unknown tutorial {tutorial!r}")

    extra = _load_extra_allowed_states(allowed_states_dir, test)
    for rank, outputs in extra.items():
        for name, tensors in outputs.items():
            seen = {t.sha256() for t in allowed[rank][name]}
            for tensor in tensors:
                digest = tensor.sha256()
                if digest not in seen:
                    allowed[rank][name].append(tensor)
                    seen.add(digest)
    return allowed


def _is_exact_case(test):
    """Whether a test requires bitwise equality against an allowed model state."""
    return test['launch'].get('tutorial') == 'T05' and test['launch'].get('input_cast') == 'bf16'


def _match_allowed(found, allowed_list, sentinel, require_exact):
    """Check whether `found` matches at least one state in `allowed_list`."""
    best = None
    for idx, ref in enumerate(allowed_list):
        checks = compare(found, ref, sentinel)
        exact_bits = found == ref
        matched = exact_bits if require_exact else checks['passed']
        record = {
            'state_index': idx,
            'ref_sha256': ref.sha256(),
            'exact_bytes': exact_bits,
            'passed': matched,
            **{field: checks[field] for field in DIAG_FIELDS},
        }
        if matched:
            return True, record
        score = (
            (checks['footprint'] or 0)
            + (checks['exact'] or 0)
            + (checks['nan_inf'] or 0)
            + (checks['gate'] or 0),
            checks['max_abs'],
            checks['max_ulp'],
        )
        if best is None or score < best[0]:
            best = (score, record)
    return False, best[1]


def _validate_bundle_header(batch, bundle, request_commit):
    _require((bundle / 'DONE').is_file(), 'result bundle is incomplete: missing DONE')
    manifest_path = bundle / 'manifest.json'
    env_path = bundle / 'env.json'
    _require(manifest_path.is_file(), 'result bundle missing manifest.json')
    _require(env_path.is_file(), 'result bundle missing env.json')
    try:
        manifest = json.loads(manifest_path.read_text())
        machine = json.loads(env_path.read_text())
    except json.JSONDecodeError as error:
        raise BundleError(f'corrupt JSON in bundle header: {error}') from error

    _require(manifest.get('protocol') == 1, f"unexpected protocol {manifest.get('protocol')!r}")
    _require(manifest.get('mode') == 'dist', f"unexpected mode {manifest.get('mode')!r}")
    _require(
        manifest.get('batch_id') == batch['batch_id'],
        f"bundle batch_id {manifest.get('batch_id')!r} != {batch['batch_id']!r}",
    )
    _require(not manifest.get('limits_exceeded'), 'result bundle exceeded protocol size limits')
    if request_commit is not None:
        _require(bool(HEX40.fullmatch(request_commit)), f'invalid --request-commit {request_commit!r}')
        _require(
            manifest.get('request_commit') == request_commit,
            f"request_commit {manifest.get('request_commit')!r} != {request_commit!r}",
        )
    _require(not manifest.get('env_mismatch'), f"bundle recorded env_mismatch: {manifest.get('env_mismatch')}")
    reasons = gpu_env.mismatches(batch.get('requires', {}), machine)
    _require(not reasons, f'bundle env.json violates batch requires: {reasons}')
    _require(isinstance(manifest.get('tests'), dict), 'manifest.json missing tests mapping')
    return manifest, machine


def _regenerate_and_check_inputs(test, meta):
    inputs = {}
    recorded = meta.get('inputs', {})
    _require(isinstance(recorded, dict), f"{test['id']}: meta.json missing inputs dict")
    for spec in test['inputs']:
        tensor = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
        digest = tensor.sha256()
        _require(
            spec['sha256'] == digest,
            f"{test['id']}: batch.json sha256 for input {spec['name']!r} does not match generator",
        )
        expected_entry = {'expected_sha256': digest, 'sha256': digest, 'match': True}
        _require(
            recorded.get(spec['name']) == expected_entry,
            f"{test['id']}: input {spec['name']!r} mismatch in meta.json",
        )
        inputs[spec['name']] = tensor
    return inputs


def _validate_dist_meta(test, meta):
    ranks = test['ranks']
    repeats = test['repeats']
    test_id = test['id']
    _require(meta.get('status') == 'ok', f'{test_id}: inconsistent meta.json status')
    _require(meta.get('ranks') == ranks, f'{test_id}: ranks mismatch in meta.json')
    _require(meta.get('launcher') == test['launcher'], f'{test_id}: launcher mismatch in meta.json')
    _require(meta.get('repeats') == repeats, f'{test_id}: repeats mismatch in meta.json')
    runs = meta.get('runs')
    _require(isinstance(runs, list) and len(runs) == repeats, f'{test_id}: incomplete runs list')

    expected_keys = {f"rank{r}/{spec['name']}" for r in range(ranks) for spec in test['outputs']}
    counted = defaultdict(Counter)
    for idx, rec in enumerate(runs):
        _require(
            isinstance(rec, dict)
            and rec.get('status') == 'ok'
            and rec.get('exit_code') == 0
            and rec.get('rank_status') == ['ok'] * ranks
            and isinstance(rec.get('outputs'), dict)
            and set(rec['outputs'].keys()) == expected_keys,
            f'{test_id}: repeat {idx} failed or has incomplete outputs',
        )
        for key, digest in rec['outputs'].items():
            _require(isinstance(digest, str) and bool(HEX64.fullmatch(digest)), f'{test_id}: invalid sha256 for {key}')
            counted[key][digest] += 1

    distinct = meta.get('distinct')
    _require(isinstance(distinct, dict) and set(distinct.keys()) == expected_keys, f'{test_id}: invalid distinct map')
    for key in expected_keys:
        _require(dict(counted[key]) == distinct[key], f'{test_id}: distinct counts disagree with runs for {key}')
    return distinct


def judge_bundle(batch_dir, bundle_dir, request_commit=None, allowed_states_dir=None):
    """Judge a `dist-tutorials-002` GPU result bundle against model-allowed sets."""
    batch_dir = Path(batch_dir)
    bundle_dir = Path(bundle_dir)
    try:
        batch = gpu_run.load_batch(batch_dir)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        raise BundleError(f'invalid batch manifest in {batch_dir}: {error}') from error

    manifest, machine = _validate_bundle_header(batch, bundle_dir, request_commit)
    try:
        require_platform(batch, bundle_dir)
    except (OSError, ValueError) as error:
        raise BundleError(str(error)) from error

    test_reports = []
    escalations = []
    tutorial_tests = defaultdict(list)

    for test in batch['tests']:
        test_id = test['id']
        tutorial = test['launch']['tutorial']
        status = manifest['tests'].get(test_id, 'not_run')
        test_entry = {
            'id': test_id,
            'tutorial': tutorial,
            'status': status,
            'ranks': test['ranks'],
            'repeats': test['repeats'],
            'verdict': 'not_ok',
            'exact_required': _is_exact_case(test),
            'nondeterministic_keys': [],
            'outputs': {},
            'outside_model_set': [],
        }
        test_reports.append(test_entry)
        tutorial_tests[tutorial].append(test_entry)

        meta_path = bundle_dir / test_id / 'meta.json'
        if status != 'ok':
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text())
                except json.JSONDecodeError as error:
                    raise BundleError(f'{test_id}: corrupt meta.json: {error}') from error
                _require(meta.get('status') == status, f'{test_id}: manifest/meta status mismatch')
            escalations.append({
                'test': test_id,
                'tutorial': tutorial,
                'reason': 'gpu_status_not_ok',
                'status': status,
            })
            continue

        _require(meta_path.is_file(), f'{test_id}: missing meta.json')
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError as error:
            raise BundleError(f'{test_id}: corrupt meta.json: {error}') from error

        distinct = _validate_dist_meta(test, meta)
        inputs = _regenerate_and_check_inputs(test, meta)
        allowed = model_allowed_outputs(test, inputs, allowed_states_dir=allowed_states_dir)

        for rank in range(test['ranks']):
            for spec in test['outputs']:
                name = spec['name']
                key = f'rank{rank}/{name}'
                sentinel = spec.get('sentinel')
                observed_counts = distinct[key]
                if len(observed_counts) > 1:
                    test_entry['nondeterministic_keys'].append(key)

                key_records = []
                for digest, rep_count in sorted(observed_counts.items()):
                    tensor_path = bundle_dir / test_id / 'out' / key / f'{digest}.tensor'
                    _require(tensor_path.is_file(), f'{test_id}: missing output tensor {tensor_path.name}')
                    try:
                        found = tensorfile.read(tensor_path, digest)
                    except (OSError, ValueError) as error:
                        raise BundleError(f'{test_id}: corrupt output tensor for {key}: {error}') from error
                    _require(
                        found.dtype == spec['dtype'] and list(found.shape) == spec['shape'],
                        f"{test_id}: {key} has {found.dtype}{list(found.shape)}, "
                        f"expected {spec['dtype']}{spec['shape']}",
                    )
                    matched, diag = _match_allowed(
                        found, allowed[rank][name], sentinel, test_entry['exact_required']
                    )
                    rec = {'sha256': digest, 'repeats': rep_count, 'in_model_set': matched, **diag}
                    key_records.append(rec)
                    if not matched:
                        outside = {
                            'test': test_id,
                            'tutorial': tutorial,
                            'key': key,
                            'rank': rank,
                            'output': name,
                            'sha256': digest,
                            'repeats': rep_count,
                            'reason': 'observed_outside_model_set',
                            'diagnostics': diag,
                        }
                        test_entry['outside_model_set'].append(outside)
                        escalations.append(outside)

                test_entry['outputs'][key] = {
                    'allowed_state_count': len(allowed[rank][name]),
                    'distinct_observed': len(observed_counts),
                    'observations': key_records,
                }

        a8_errors = a8_link_failures(batch, test, meta)
        if a8_errors:
            test_entry['a8_failures'] = a8_errors
            for msg in a8_errors:
                escalations.append({
                    'test': test_id,
                    'tutorial': tutorial,
                    'reason': 'a8_native_atomic_unsupported',
                    'message': msg,
                })

        if test_entry['outside_model_set']:
            test_entry['verdict'] = 'escalate'
        elif a8_errors:
            test_entry['verdict'] = 'fail'
        else:
            test_entry['verdict'] = 'pass'

    tutorials = {}
    for tutorial_id in sorted(tutorial_tests):
        entries = tutorial_tests[tutorial_id]
        verdicts = [e['verdict'] for e in entries]
        if all(v == 'pass' for v in verdicts):
            tutorials[tutorial_id] = 'pass'
        elif any(v == 'escalate' for v in verdicts):
            tutorials[tutorial_id] = 'escalate'
        elif any(v == 'fail' for v in verdicts):
            tutorials[tutorial_id] = 'fail'
        else:
            tutorials[tutorial_id] = 'not_ok'

    passed = bool(tutorials) and all(v == 'pass' for v in tutorials.values()) and not escalations
    return {
        'batch_id': batch['batch_id'],
        'request_commit': manifest.get('request_commit'),
        'passed': passed,
        'escalate': bool(escalations),
        'tutorials': tutorials,
        'tests': test_reports,
        'escalations': escalations,
        'environment': {
            'gpus': machine.get('gpus'),
            'cuda': machine.get('cuda'),
            'driver': machine.get('driver'),
            'versions': machine.get('versions'),
        },
    }


def render_report(report):
    """Render a human-readable verdict summary for the development side."""
    lines = [
        f"Batch: {report['batch_id']} (request_commit={report['request_commit']})",
        'Tutorial verdicts: ' + ', '.join(f'{k}={v}' for k, v in sorted(report['tutorials'].items())),
        f"Overall passed: {report['passed']} | Escalate to user: {report['escalate']}",
        '',
    ]
    for entry in report['tests']:
        lines.append(
            f"- {entry['id']} [{entry['tutorial']}]: {entry['verdict']} "
            f"(GPU status={entry['status']}, ranks={entry['ranks']}, repeats={entry['repeats']}, "
            f"exact_required={entry['exact_required']})"
        )
        for msg in entry.get('a8_failures', ()):
            lines.append(f'    {msg}')
        for key, info in sorted(entry['outputs'].items()):
            statuses = []
            for obs in info['observations']:
                tag = 'IN_MODEL_SET' if obs['in_model_set'] else 'OUTSIDE_MODEL_SET'
                statuses.append(
                    f"{tag} x{obs['repeats']} sha256={obs['sha256'][:12]} "
                    f"fp={obs['footprint']} nan_inf={obs['nan_inf']} gate={obs['gate']} "
                    f"max_abs={obs['max_abs']:.6g} max_ulp={obs['max_ulp']}"
                )
            lines.append(f"    {key} (allowed={info['allowed_state_count']}): " + '; '.join(statuses))
    if report['escalations']:
        lines.append('')
        lines.append('ESCALATION REQUIRED (observed output outside model-allowed set or non-ok GPU status):')
        for item in report['escalations']:
            lines.append('  - ' + json.dumps(item, sort_keys=True))
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='path to results/dist-tutorials-002 bundle directory')
    parser.add_argument('--batch-dir', type=Path, default=DEFAULT_BATCH_DIR, help='directory containing batch.json')
    parser.add_argument('--request-commit', default=None, help='expected 40-hex request commit SHA')
    parser.add_argument('--allowed-states', type=Path, default=None, help='optional explorer sampled-state directory')
    parser.add_argument('--json', action='store_true', dest='as_json', help='emit machine-readable JSON')
    args = parser.parse_args(argv)
    try:
        report = judge_bundle(
            args.batch_dir,
            args.bundle,
            request_commit=args.request_commit,
            allowed_states_dir=args.allowed_states,
        )
    except BundleError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_report(report), end='')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
