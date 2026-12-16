#!/usr/bin/env python3
"""Manifest generator/validator and development-side judge for `dist-tutorials-001` (#143).

Usage (from repository root, with `PYTHONPATH=scripts`):
    python3 experiments/interp_gpu/dist_tutorials/judge.py --check
    python3 experiments/interp_gpu/dist_tutorials/judge.py --write
    python3 experiments/interp_gpu/dist_tutorials/judge.py --bundle <dir> --request-commit <40-hex>
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpurun import env as gpurun_env, run as gpurun_run
from gpurun.platform_facts import a8_link_failures, require_platform
from interp import gen_inputs, tensorfile
from interp.compare import compare, decode
from interp.tensorfile import Tensor

from experiments.interp_gpu.dist_tutorials import harness

BATCH_ID = 'dist-tutorials-001'
BATCH_DIR = ROOT / 'experiments/interp_gpu/batches' / BATCH_ID
HARNESS_REL = 'experiments/interp_gpu/dist_tutorials/harness.py'

DEFAULT_RANKS = 2
DEFAULT_REPEATS = 10
DEFAULT_TIMEOUT_S = 900

T01_GEOMETRY = dict(harness.T01_DEFAULTS)
T02_GEOMETRY = {'M': 512, 'N': 512, 'signal_target': 1}

SENTINEL_FP32 = '0x7fc0dead'
SENTINEL_FP16 = '0x7ead'
SENTINEL_I64 = '0x8000000000000000'

COMPARE_FIELDS = ('footprint', 'exact', 'nan_inf', 'gate', 'max_abs', 'max_ulp')

# Formal model classification per test id:
# - `model_drf`: True = proved DRF + unique final state in Lean;
#                False = proved non-DRF in Lean (original ran unchanged and reported only);
#                None = outside device-phase proof (host copy-engine pull).
MODEL_STATUS = {
    'tutorial01/original': {
        'model_drf': False,
        'summary': 'non-DRF in formal model (gpu-scoped waits; OriginalRace.lean / Negative.lean); '
                   'interleaving explorer (DistExploreTutorial01.lean) has the single final state',
    },
    'tutorial01/fixed': {
        'model_drf': True,
        'summary': 'proved DRF and unique final output + terminal signal table '
                   '(T01/Proofs/WholeBridge.lean, WholeJudgment.lean)',
    },
    'tutorial02/original': {
        'model_drf': False,
        'summary': 'non-DRF in formal model (self-transfer CTA p = ranks - 1; T02/OriginalRace.lean); '
                   'all-gather payload and all-1 signals are the expected completed state',
    },
    'tutorial02/fixed': {
        'model_drf': True,
        'summary': 'proved DRF and unique all-gather final state (T02/Correct.lean)',
    },
    'tutorial02/cp_engine': {
        'model_drf': None,
        'summary': 'host copy-engine pull phase outside the device-phase proof (T02/REPORT.md); '
                   'expected all-gather payload and peer-only signals (0 on self, 1 on peers)',
    },
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_repo_sources():
    """Verify the pinned Tutorial 01 and Tutorial 02 files present in this repository."""
    t01_orig = ROOT / 'bench/dist/tutorials/T01/01-distributed-notify-wait.py'
    t01_fixed = ROOT / harness.T01_FIXED_REL
    t02_orig = ROOT / 'bench/dist/tutorials/T02/02-intra-node-allgather.py'
    t02_fixed = ROOT / harness.T02_FIXED_REL

    require(sha256(t01_orig.read_bytes()).hexdigest() == harness.T01_ORIGINAL_SHA256,
            'bench T01 original SHA-256 mismatch')
    require(sha256(t01_fixed.read_bytes()).hexdigest() == harness.T01_FIXED_SHA256,
            'bench T01 fixed SHA-256 mismatch')
    t02_body = t02_orig.read_bytes().split(b'\n', 3)[3]
    require(sha256(t02_body).hexdigest() == harness.T02_ORIGINAL_SHA256,
            'bench T02 original body SHA-256 mismatch')
    require(sha256(t02_fixed.read_bytes()).hexdigest() == harness.T02_FIXED_SHA256,
            'bench T02 fixed SHA-256 mismatch')


def _input_spec(name, dtype, shape, cls, seed):
    gen = {'class': cls, 'seed': seed}
    tensor = gen_inputs.generate(dtype, shape, gen)
    return {'name': name, 'dtype': dtype, 'shape': list(shape), 'gen': gen, 'sha256': tensor.sha256()}


def build_batch(ranks=DEFAULT_RANKS, repeats=DEFAULT_REPEATS, timeout_s=DEFAULT_TIMEOUT_S):
    """Construct the canonical protocol-v1 `dist-tutorials-001` request."""
    require(type(ranks) is int and 2 <= ranks <= 8, f'ranks must be in 2..8, got {ranks!r}')
    require(type(repeats) is int and repeats >= 1, f'repeats must be >= 1, got {repeats!r}')
    require(T02_GEOMETRY['M'] % ranks == 0, f"T02 M={T02_GEOMETRY['M']} must divide by ranks={ranks}")

    t01_len = T01_GEOMETRY['num_inputs'] * T01_GEOMETRY['block_size']
    t01_inputs = [_input_spec(f'send{r}', 'fp32', [t01_len], 'normal', 14300 + r) for r in range(ranks)]
    t01_outputs = [
        {'name': 'received', 'dtype': 'fp32', 'shape': [t01_len], 'sentinel': SENTINEL_FP32},
        {'name': 'signal', 'dtype': 'int64', 'shape': [T01_GEOMETRY['queue_size']], 'sentinel': SENTINEL_I64},
    ]

    m_per_rank = T02_GEOMETRY['M'] // ranks
    t02_inputs = [_input_spec('x', 'fp16', [ranks, m_per_rank, T02_GEOMETRY['N']], 'normal', 14320)]
    t02_outputs = [
        {'name': 'gathered', 'dtype': 'fp16', 'shape': [T02_GEOMETRY['M'], T02_GEOMETRY['N']],
         'sentinel': SENTINEL_FP16},
        {'name': 'signal', 'dtype': 'int64', 'shape': [ranks], 'sentinel': SENTINEL_I64},
    ]

    tests = []
    for variant in ('original', 'fixed'):
        tests.append({
            'id': f'tutorial01/{variant}',
            'frontend': 'triton-dist',
            'entry': f'{HARNESS_REL}::run_tutorial01',
            'launch': {'variant': variant, **T01_GEOMETRY},
            'inputs': t01_inputs,
            'outputs': t01_outputs,
            'reference': {'kind': 'none'},
            'ranks': ranks,
            'launcher': 'triton-dist',
            'repeats': repeats,
        })
    for variant in ('original', 'fixed', 'cp_engine'):
        tests.append({
            'id': f'tutorial02/{variant}',
            'frontend': 'triton-dist',
            'entry': f'{HARNESS_REL}::run_tutorial02',
            'launch': {'variant': variant, **T02_GEOMETRY},
            'inputs': t02_inputs,
            'outputs': t02_outputs,
            'reference': {'kind': 'none'},
            'ranks': ranks,
            'launcher': 'triton-dist',
            'repeats': repeats,
        })

    return {
        'protocol': 1,
        'batch_id': BATCH_ID,
        'mode': 'dist',
        'supersedes': None,
        'requires': {'sm': 90, 'gpus': ranks, 'nodes': 1, 'env': 'triton-dist'},
        'timeout_s': timeout_s,
        'notes': [
            f'Use one idle NVLink pair ({ranks} H800 GPUs, sm_90). Each test launches {repeats} fresh {ranks}-rank runs.',
            'tutorial01/original runs the pinned upstream 01-distributed-notify-wait.py unchanged (reported only; known non-DRF gpu-scoped waits in formal model).',
            'tutorial01/fixed runs the Appendix A scope-consistent variant bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py.',
            'tutorial02/original runs the pinned upstream 02-intra-node-allgather.py NVSHMEM push kernel unchanged (reported only; known self-transfer race at CTA ranks - 1).',
            'tutorial02/fixed runs the repaired host dispatch (self signal pre-initialized, DISPATCH_BLOCK_NUM = ranks - 1) on bench/dist/tutorials/T02/02-intra-node-allgather-fixed.py.',
            'tutorial02/cp_engine runs the pinned upstream copy-engine full-mesh pull phase on the same 512x512 FP16 buffer (scaled below the 50 MB per-file / 100 MB per-batch protocol limits).',
        ],
        'tests': tests,
    }


def verify_batch(batch_dir=BATCH_DIR, expected=None):
    """Validate `batch_dir/batch.json` against `gpurun`, pinned sources, and regenerated inputs."""
    verify_repo_sources()
    actual = gpurun_run.load_batch(batch_dir)
    if expected is not None:
        require(actual == expected, f"{actual.get('batch_id')} differs from canonical dist-tutorials-001 request")
    for test in actual['tests']:
        with tempfile.TemporaryDirectory() as tmp:
            checks = gpurun_run.write_inputs(test, Path(tmp))
            require(checks and all(entry['match'] for entry in checks.values()),
                    f"{test['id']}: regenerated input hash mismatch")
    return actual


def _pack_i64(values):
    return Tensor('int64', (len(values),), struct.pack(f'<{len(values)}q', *values))


def t01_terminal_signals(num_inputs, queue_size):
    """Exact terminal physical signal table proved in `T01/Proofs/WholeBridge.lean` (`complete_terminal_words`)."""
    words = []
    for slot in range(queue_size):
        if slot >= num_inputs:
            words.append(0)
        else:
            last_repeat = (num_inputs - 1 - slot) // queue_size
            words.append(2 * last_repeat + 2)
    return _pack_i64(words)


def expected_allowed_states(test):
    """Return `{f'rank{r}/{output_name}': [allowed Tensor, ...]}` from the model/explorer semantics.

    Every allowed tensor is computed from regenerated inputs using only the standard library
    and `scripts/interp`.
    """
    test_id = test['id']
    ranks = test['ranks']
    launch = test.get('launch', {})
    refs = {spec['name']: gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen'])
            for spec in test['inputs']}
    output_names = {spec['name'] for spec in test['outputs']}
    allowed = {}

    if test_id.startswith('tutorial01/'):
        num_inputs = launch.get('num_inputs', T01_GEOMETRY['num_inputs'])
        queue_size = launch.get('queue_size', T01_GEOMETRY['queue_size'])
        sig_tensor = t01_terminal_signals(num_inputs, queue_size)
        for rank in range(ranks):
            allowed[f'rank{rank}/received'] = [refs[f'send{(rank - 1) % ranks}']]
            if 'signal' in output_names:
                allowed[f'rank{rank}/signal'] = [sig_tensor]
        return allowed

    if test_id.startswith('tutorial02/'):
        variant = launch.get('variant', test_id.split('/', 1)[1])
        x = refs['x']
        rows = launch['M']
        cols = launch['N']
        signal_target = launch.get('signal_target', 1)
        # x has shape (ranks, M // ranks, N) in row-major order, so its bytes are exact concatenation
        # of rank 0..ranks-1 slices in shape (M, N).
        gathered = Tensor(x.dtype, (rows, cols), x.data)
        for rank in range(ranks):
            allowed[f'rank{rank}/gathered'] = [gathered]
            if 'signal' in output_names:
                if variant == 'cp_engine':
                    sig = [0 if src == rank else 1 for src in range(ranks)]
                else:
                    sig = [signal_target] * ranks
                allowed[f'rank{rank}/signal'] = [_pack_i64(sig)]
        return allowed

    raise ValueError(f'unsupported tutorial test id {test_id!r}')


def _first_difference(observed, reference):
    obs_vals = decode(observed)[0]
    ref_vals = decode(reference)[0]
    for idx, (a, b) in enumerate(zip(obs_vals, ref_vals)):
        if observed.element(idx) != reference.element(idx):
            return {'index': idx, 'observed': a, 'expected': b,
                    'observed_hex': observed.element(idx).hex(),
                    'expected_hex': reference.element(idx).hex()}
    return None


def _check_bundle_envelope(request, bundle_dir, request_commit=None, allow_mock=False):
    bundle = Path(bundle_dir)
    require((bundle / 'DONE').is_file(), 'incomplete result bundle: missing DONE file')
    manifest = json.loads((bundle / 'manifest.json').read_text())
    env_data = json.loads((bundle / 'env.json').read_text())

    require(manifest.get('protocol') == 1 and manifest.get('mode') == 'dist',
            f"unexpected protocol/mode in manifest: {manifest.get('protocol')}/{manifest.get('mode')}")
    require(manifest.get('batch_id') == request['batch_id'],
            f"bundle batch_id {manifest.get('batch_id')!r} != request {request['batch_id']!r}")
    require(not manifest.get('limits_exceeded'), f"bundle exceeded size limits: {manifest.get('limits_exceeded')}")

    if request_commit is not None:
        require(isinstance(request_commit, str) and bool(re.fullmatch(r'[0-9a-f]{40}', request_commit)),
                f'request_commit must be a 40-hex SHA, got {request_commit!r}')
        require(manifest.get('request_commit') == request_commit,
                f"manifest request_commit {manifest.get('request_commit')!r} != expected {request_commit!r}")

    if not allow_mock:
        require(not manifest.get('env_mismatch'), f"manifest reports env_mismatch: {manifest.get('env_mismatch')}")
        env_issues = gpurun_env.mismatches(request.get('requires', {}), env_data)
        require(not env_issues, f'environment does not satisfy request requires: {env_issues}')
        versions = env_data.get('versions', {})
        for key in ('torch', 'triton', 'triton_dist', 'nvshmem_library', 'nvshmem_bindings'):
            require(versions.get(key), f'env.json missing required software version {key!r}')
        for key in ('python', 'cuda', 'driver'):
            require(env_data.get(key), f'env.json missing required platform field {key!r}')
    return manifest, env_data


def judge_bundle(batch_dir, bundle_dir, request_commit=None, allow_mock=False):
    """Judge every test in `batch_dir/batch.json` against `bundle_dir`.

    Returns a structured report dict with per-test verdicts, observed vs model-allowed state
    comparisons, and explicit `escalate` flags for any output outside the model-allowed set
    or any execution failure.
    """
    batch_path, bundle_path = Path(batch_dir), Path(bundle_dir)
    request = gpurun_run.load_batch(batch_path)
    manifest, env_data = _check_bundle_envelope(request, bundle_path, request_commit, allow_mock=allow_mock)
    require_platform(request, bundle_path)

    test_reports = []
    any_escalation = False
    all_passed = True

    for test in request['tests']:
        test_id = test['id']
        model_info = MODEL_STATUS.get(test_id, {'model_drf': None, 'summary': 'custom tutorial test'})
        status = manifest.get('tests', {}).get(test_id, 'not_run')
        entry = {
            'test': test_id,
            'status': status,
            'ranks': test['ranks'],
            'repeats': test['repeats'],
            'model_drf': model_info['model_drf'],
            'model_summary': model_info['summary'],
            'verdict': 'not_judged',
            'escalate': False,
            'escalation_reasons': [],
            'flaky': False,
            'outputs': {},
        }
        test_reports.append(entry)

        if status == 'skipped_env':
            entry['verdict'] = 'skipped_env'
            entry['escalate'] = True
            entry['escalation_reasons'].append('test skipped by GPU environment check')
            any_escalation = True
            all_passed = False
            continue

        if status != 'ok':
            entry['verdict'] = f'escalate: execution failure ({status})'
            entry['escalate'] = True
            entry['escalation_reasons'].append(f'GPU run ended with status {status!r}')
            any_escalation = True
            all_passed = False
            continue

        test_dir = bundle_path / test_id
        meta = json.loads((test_dir / 'meta.json').read_text())
        require(meta.get('status') == 'ok', f'{test_id}: meta.json status disagrees with manifest')
        require(meta.get('ranks') == test['ranks'], f'{test_id}: ranks mismatch')
        require(meta.get('repeats') == test['repeats'], f'{test_id}: repeats mismatch')
        if not allow_mock:
            require(meta.get('launcher') == test['launcher'], f'{test_id}: launcher mismatch')

        # Verify regenerated inputs against both request and meta.json.
        expected_inputs = {}
        for spec in test['inputs']:
            digest = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen']).sha256()
            require(spec['sha256'] == digest, f"{test_id}: request input {spec['name']} hash mismatch")
            expected_inputs[spec['name']] = {'expected_sha256': digest, 'sha256': digest, 'match': True}
        require(meta.get('inputs') == expected_inputs, f'{test_id}: meta.json input hashes mismatch')

        # Verify run records and distinct counts.
        runs = meta.get('runs', [])
        require(len(runs) == test['repeats'], f'{test_id}: expected {test["repeats"]} runs, got {len(runs)}')
        observed_counts = defaultdict(Counter)
        for idx, rec in enumerate(runs):
            require(rec.get('status') == 'ok' and rec.get('exit_code') == 0
                    and rec.get('rank_status') == ['ok'] * test['ranks'],
                    f'{test_id}: repeat {idx} did not complete cleanly across all ranks')
            for rank in range(test['ranks']):
                for spec in test['outputs']:
                    key = f"rank{rank}/{spec['name']}"
                    digest = rec['outputs'].get(key)
                    require(isinstance(digest, str) and bool(re.fullmatch(r'[0-9a-f]{64}', digest)),
                            f'{test_id}: invalid digest for {key} in repeat {idx}')
                    observed_counts[key][digest] += 1

        distinct = meta.get('distinct', {})
        require(set(distinct.keys()) == set(observed_counts.keys()),
                f'{test_id}: distinct keys disagree with runs')
        for key, counts in observed_counts.items():
            require(distinct.get(key) == dict(counts),
                    f'{test_id}: distinct counts for {key} disagree with runs')

        allowed_map = expected_allowed_states(test)
        out_specs = {spec['name']: spec for spec in test['outputs']}

        outside_any = False
        for key, allowed_tensors in allowed_map.items():
            out_name = key.split('/', 1)[1]
            spec = out_specs[out_name]
            allowed_by_hash = {t.sha256(): t for t in allowed_tensors}
            key_counts = distinct[key]
            stored_files = {p.name for p in (test_dir / 'out' / key).iterdir()}
            expected_files = {f'{h}.tensor' for h in key_counts}
            require(stored_files == expected_files,
                    f'{test_id}: stored files for {key} disagree with meta.json distinct hashes')

            if len(key_counts) > 1:
                entry['flaky'] = True

            observations = []
            for digest, count in sorted(key_counts.items()):
                tensor = tensorfile.read(test_dir / 'out' / key / f'{digest}.tensor', digest)
                require(tensor.dtype == spec['dtype'] and list(tensor.shape) == spec['shape'],
                        f'{test_id}: {key} tensor dtype/shape mismatch')
                in_allowed = digest in allowed_by_hash and tensor == allowed_by_hash[digest]
                obs = {'sha256': digest, 'repeats': count, 'in_model_allowed': in_allowed}
                if not in_allowed:
                    outside_any = True
                    ref = allowed_tensors[0]
                    checks = compare(tensor, ref, spec.get('sentinel'))
                    obs['compare'] = {field: checks[field] for field in COMPARE_FIELDS}
                    obs['first_diff'] = _first_difference(tensor, ref)
                observations.append(obs)

            entry['outputs'][key] = {
                'allowed_sha256': sorted(allowed_by_hash.keys()),
                'observed': observations,
            }

        a8_errors = a8_link_failures(request, test, meta)
        if a8_errors:
            entry['a8_failures'] = a8_errors
            entry['escalate'] = True
            entry['escalation_reasons'].extend(a8_errors)
            any_escalation = True
            all_passed = False

        if outside_any:
            entry['verdict'] = 'escalate: outside model-allowed set'
            if a8_errors:
                entry['verdict'] += '; ' + '; '.join(a8_errors)
            entry['escalate'] = True
            reason = 'observed GPU output outside model-allowed final-state set'
            if model_info['model_drf'] is False:
                reason += ' (note: variant is also proved non-DRF in the formal model)'
            entry['escalation_reasons'].append(reason)
            if entry['flaky']:
                entry['escalation_reasons'].append('non-deterministic outputs observed across repeats')
            any_escalation = True
            all_passed = False
        elif entry['flaky']:
            entry['verdict'] = 'escalate: flaky across repeats'
            if a8_errors:
                entry['verdict'] += '; ' + '; '.join(a8_errors)
            entry['escalate'] = True
            entry['escalation_reasons'].append('multiple distinct outputs observed across repeats')
            any_escalation = True
            all_passed = False
        elif a8_errors:
            entry['verdict'] = 'fail: ' + '; '.join(a8_errors)
        elif model_info['model_drf'] is False:
            entry['verdict'] = 'explorer-match (non-DRF original; reported only)'
        else:
            entry['verdict'] = 'pass'

    return {
        'batch_id': request['batch_id'],
        'request_commit': manifest.get('request_commit'),
        'started': manifest.get('started'),
        'finished': manifest.get('finished'),
        'env': env_data,
        'passed': all_passed and not any_escalation,
        'escalate': any_escalation,
        'tests': test_reports,
    }


def render_report(report):
    """Render a concise text/Markdown summary of a judged bundle."""
    lines = [
        f"Batch: {report['batch_id']} (request commit: {report['request_commit']})",
        f"Overall: {'PASS (no escalations)' if report['passed'] else 'ESCALATION REQUIRED'}",
        '',
        '| Test | GPU status | Ranks | Repeats | Distinct max | Verdict | Escalate |',
        '| --- | --- | ---: | ---: | ---: | --- | --- |',
    ]
    for t in report['tests']:
        max_dist = max((len(info['observed']) for info in t['outputs'].values()), default=0)
        lines.append(
            f"| {t['test']} | {t['status']} | {t['ranks']} | {t['repeats']} | {max_dist} "
            f"| {t['verdict']} | {'YES' if t['escalate'] else 'no'} |"
        )
    escalated = [t for t in report['tests'] if t['escalate']]
    if escalated:
        lines.extend(['', 'Escalations:'])
        for t in escalated:
            lines.append(f"- {t['test']}: {'; '.join(t['escalation_reasons'])}")
            for key, info in t['outputs'].items():
                for obs in info['observed']:
                    if not obs['in_model_allowed']:
                        diff = obs.get('first_diff')
                        cmp_ = obs.get('compare', {})
                        lines.append(
                            f"  - {key}: observed {obs['sha256'][:16]} ({obs['repeats']}x), "
                            f"allowed {info['allowed_sha256'][0][:16]}, "
                            f"footprint={cmp_.get('footprint')}, exact={cmp_.get('exact')}, "
                            f"gate={cmp_.get('gate')}, first_diff={diff}"
                        )
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify committed batch.json, sources, and input hashes')
    parser.add_argument('--write', action='store_true', help='Write canonical batch.json and verify it')
    parser.add_argument('--batch', type=Path, default=BATCH_DIR, help='Batch directory (default: dist-tutorials-001)')
    parser.add_argument('--bundle', type=Path, help='Result bundle directory to judge')
    parser.add_argument('--request-commit', help='Expected 40-hex request commit SHA')
    parser.add_argument('--allow-mock', action='store_true', help='Allow CPU mock environment (self-tests only)')
    parser.add_argument('--json', action='store_true', help='Emit machine-readable JSON instead of table text')
    args = parser.parse_args(argv)

    try:
        if args.write:
            expected = build_batch()
            args.batch.mkdir(parents=True, exist_ok=True)
            (args.batch / 'batch.json').write_text(json.dumps(expected, indent=2) + '\n')
            verify_batch(args.batch, expected=expected)
            print(f"{expected['batch_id']}: wrote and verified {len(expected['tests'])} tests")
            return 0
        if args.check:
            expected = build_batch() if args.batch.resolve() == BATCH_DIR.resolve() else None
            actual = verify_batch(args.batch, expected=expected)
            print(f"{actual['batch_id']}: verified {len(actual['tests'])} tests, sources, and input hashes")
            return 0
        if args.bundle is not None:
            report = judge_bundle(args.batch, args.bundle, request_commit=args.request_commit,
                                  allow_mock=args.allow_mock)
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                print(render_report(report), end='')
            return 0 if report['passed'] else 1
        parser.error('specify one of --check, --write, or --bundle')
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
