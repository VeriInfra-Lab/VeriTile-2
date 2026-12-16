#!/usr/bin/env python3
"""Development-side judge for Ticket #280 ([C-I4.4] Inter-node tutorials 03 and 06).

Verifies protocol-v1 provenance, environment pins, topology labels, input/output
digests, and exact numerical agreement for either:

1. A single result bundle:
       PYTHONPATH=scripts python3 experiments/interp_gpu/batches/tutorial-03-06/judge.py \\
           --bundle <result-dir> [--batch experiments/interp_gpu/batches/tutorial-03-06] \\
           [--request-commit <40-hex>]

2. The four already-recorded T03/T06 GPU result bundles on a results directory
   or git ref (for example `fork/gpu-results`):
       PYTHONPATH=scripts python3 experiments/interp_gpu/batches/tutorial-03-06/judge.py \\
           --suite-ref fork/gpu-results

Coverage classification enforces coordinator rule 6790800538 and
documents/GpuInterNodeRuns.md:
- `triton-dist` (`NNODES=1`) -> `single_node_control` (never reported as inter-node)
- `triton-dist-logical-nodes` (`topology == "logical-nodes"`) -> `logical_nodes_single_host`
  (single-host logical-node coverage of `nnodes > 1` branches; not physical multi-node)
- `requires.nodes > 1` -> `hardware_unavailable_skipped_env` (no second physical node)
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / 'scripts'
INTERNODE_LOGICAL = ROOT / 'experiments/interp_gpu/internode_logical'
BATCHES = ROOT / 'experiments/interp_gpu/batches'

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import env as gpurun_env, run as gpurun_run  # noqa: E402
from gpurun.platform_facts import require_platform
from interp import gen_inputs  # noqa: E402


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


logical_judge = _load_module('internode_logical_judge', INTERNODE_LOGICAL / 'judge.py')

HEX40 = re.compile(r'[0-9a-f]{40}')
HEX64 = re.compile(r'[0-9a-f]{64}')
REQUIRED_VERSIONS = ('torch', 'triton', 'triton_dist', 'nvshmem_library', 'nvshmem_bindings')
REQUIRED_MACHINE_FIELDS = ('python', 'cuda', 'driver')

RECORDED_SUITE = (
    {
        'batch_id': 'internode-logical-ag03-001',
        'tutorial': 'T03',
        'issue': 434,
        'request_commit': '4e9a91a52577f00649442e2454b8bb51cbab42a7',
        'result_commit': 'c8bc3631b45c9b2071ddf52e0b9de0394d4c6425',
        'manifest_sha256': 'fab1302cec2d3d50a35efd8b6d3a640e91ad71f483c174d09e6b35f4923c6d53',
    },
    {
        'batch_id': 'internode-logical-ag03-2x2-001',
        'tutorial': 'T03',
        'issue': 466,
        'request_commit': '7ba67107219a2f0b9b9ce57d19a2c58e5fb4cdc1',
        'result_commit': '5ec495c7ca599c22fbe546a2351bb0d47524ca14',
        'manifest_sha256': 'f7dca6e6bae8807d2c958195f4ae1fa7f629a2f5ecf7b6d0121a6506397f7641',
    },
    {
        'batch_id': 'internode-logical-rs06-001',
        'tutorial': 'T06',
        'issue': 435,
        'request_commit': '4e9a91a52577f00649442e2454b8bb51cbab42a7',
        'result_commit': '326fa57e4a063af67062a4b3cf48865824b3609c',
        'manifest_sha256': 'c7d6f5d84cafdcf1055d23da3de84c2bc964d5a627ae2017917223afa5339e24',
    },
    {
        'batch_id': 'internode-logical-rs06-2x2-002',
        'tutorial': 'T06',
        'issue': 511,
        'request_commit': 'dc341e6d83ad054d647224b6752466e6dee8ba97',
        'result_commit': '73a5723130934b1e59d93c5750b4d9d0e9cccd7d',
        'manifest_sha256': '9cb3eb09a4e02c36148ddccf403afb5402b2f87db5c2680ba36b277c08ea9792',
    },
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coverage_class(batch, test):
    """Classify test coverage without ever conflating single-host runs with physical multi-node."""
    if batch.get('requires', {}).get('nodes', 1) > 1:
        return 'hardware_unavailable_skipped_env'
    if test['launcher'] == logical_judge.LOGICAL:
        return 'logical_nodes_single_host'
    if test['launcher'] == 'triton-dist':
        return 'single_node_control'
    raise ValueError(f"unsupported launcher {test['launcher']!r} for tutorial-03-06 classification")


def expected_inputs(test):
    """Regenerate every input and verify its digest matches the request pin."""
    checks = {}
    for spec in test.get('inputs', []):
        digest = gen_inputs.generate(spec['dtype'], spec['shape'], spec['gen']).sha256()
        require(digest == spec['sha256'],
                f"test {test['id']!r} input {spec['name']!r}: request sha256 {spec['sha256']} != regenerated {digest}")
        checks[spec['name']] = {'expected_sha256': spec['sha256'], 'sha256': digest, 'match': True}
    return checks


def validate_bundle_header(batch, bundle_dir, expected_commit=None, expected_manifest_sha256=None):
    """Verify DONE, manifest.json, env.json, pins, and request provenance."""
    bundle = Path(bundle_dir)
    require((bundle / 'DONE').is_file(), f"{batch['batch_id']}: incomplete bundle (missing DONE)")
    manifest_path = bundle / 'manifest.json'
    env_path = bundle / 'env.json'
    require(manifest_path.is_file() and env_path.is_file(),
            f"{batch['batch_id']}: missing manifest.json or env.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_manifest_sha256 is not None:
        require(manifest_sha256 == expected_manifest_sha256,
                f"{batch['batch_id']}: manifest sha256 {manifest_sha256} != expected {expected_manifest_sha256}")
    manifest = json.loads(manifest_bytes.decode())
    machine = json.loads(env_path.read_text())

    require(manifest.get('protocol') == 1, f"{batch['batch_id']}: protocol != 1")
    require(manifest.get('batch_id') == batch['batch_id'],
            f"bundle batch_id {manifest.get('batch_id')!r} != request {batch['batch_id']!r}")
    require(manifest.get('mode') == 'dist', f"{batch['batch_id']}: mode != 'dist'")
    require(manifest.get('limits_exceeded') == [],
            f"{batch['batch_id']}: bundle exceeded limits: {manifest.get('limits_exceeded')}")

    commit = manifest.get('request_commit')
    if expected_commit is not None:
        require(bool(HEX40.fullmatch(expected_commit)), f'expected_commit must be 40-hex, got {expected_commit!r}')
        require(commit == expected_commit,
                f"{batch['batch_id']}: request_commit {commit!r} != expected {expected_commit!r}")

    expected_test_ids = {test['id'] for test in batch['tests']}
    recorded_test_ids = set(manifest.get('tests', {}))
    require(recorded_test_ids == expected_test_ids,
            f"{batch['batch_id']}: manifest test set {sorted(recorded_test_ids)} != request {sorted(expected_test_ids)}")

    requires = batch.get('requires', {})
    all_skipped = bool(batch['tests']) and all(s == 'skipped_env' for s in manifest['tests'].values())
    if all_skipped and requires.get('nodes', 1) > 1:
        reasons = gpurun_env.mismatches(requires, machine)
        require(bool(reasons) and manifest.get('env_mismatch') == reasons,
                f"{batch['batch_id']}: physical multi-node batch must record env_mismatch matching gpurun.env")
        return manifest, machine, manifest_sha256

    require(manifest.get('env_mismatch') == [],
            f"{batch['batch_id']}: non-empty manifest env_mismatch: {manifest.get('env_mismatch')}")
    mismatches = gpurun_env.mismatches(requires, machine)
    require(mismatches == [], f"{batch['batch_id']}: env.json fails request pins: {mismatches}")
    require(machine.get('nodes') == 1,
            f"{batch['batch_id']}: single-host result must record env.nodes == 1, got {machine.get('nodes')!r}")

    versions = machine.get('versions', {})
    missing_versions = [name for name in REQUIRED_VERSIONS if not versions.get(name)]
    require(not missing_versions, f"{batch['batch_id']}: env.json missing software versions {missing_versions}")
    missing_fields = [name for name in REQUIRED_MACHINE_FIELDS if not machine.get(name)]
    require(not missing_fields, f"{batch['batch_id']}: env.json missing machine fields {missing_fields}")
    gpus = machine.get('gpus', [])
    require(len(gpus) >= requires.get('gpus', 0)
            and all('H800' in g.get('name', '') and g.get('sm') == 90 for g in gpus[:requires.get('gpus', 0)]),
            f"{batch['batch_id']}: env.json missing H800 sm_90 GPU evidence")
    return manifest, machine, manifest_sha256


def validate_test_meta(batch, test, manifest, bundle_dir):
    """Verify per-test meta.json status, topology label, inputs, repeats, and distinct counts."""
    test_id = test['id']
    meta_path = Path(bundle_dir) / test_id / 'meta.json'
    require(meta_path.is_file(), f"{batch['batch_id']} {test_id}: missing meta.json")
    meta = json.loads(meta_path.read_text())
    status = manifest['tests'][test_id]
    require(meta.get('status') == status,
            f"{batch['batch_id']} {test_id}: meta status {meta.get('status')!r} != manifest {status!r}")

    if status == 'skipped_env':
        require(bool(meta.get('reasons')), f"{batch['batch_id']} {test_id}: skipped_env missing reasons")
        return meta

    require(meta.get('ranks') == test['ranks'],
            f"{batch['batch_id']} {test_id}: meta ranks {meta.get('ranks')!r} != {test['ranks']!r}")
    require(meta.get('launcher') == test['launcher'],
            f"{batch['batch_id']} {test_id}: meta launcher {meta.get('launcher')!r} != {test['launcher']!r}")

    if test['launcher'] == logical_judge.LOGICAL:
        expected_local = test['ranks'] // test['logical_nodes']
        require(meta.get('topology') == 'logical-nodes'
                and meta.get('logical_nodes') == test['logical_nodes']
                and meta.get('local_ranks') == expected_local,
                f"{batch['batch_id']} {test_id}: logical-nodes test missing required topology label/dimensions")
    else:
        require(meta.get('topology') is None
                and 'logical_nodes' not in meta and 'local_ranks' not in meta,
                f"{batch['batch_id']} {test_id}: one-node control must not carry logical-nodes topology fields")

    require(meta.get('inputs') == expected_inputs(test),
            f"{batch['batch_id']} {test_id}: meta inputs do not match regenerated pinned inputs")

    runs = meta.get('runs')
    require(isinstance(runs, list) and len(runs) >= 1, f"{batch['batch_id']} {test_id}: missing runs list")
    if status == 'ok':
        require(meta.get('repeats') == test['repeats'] and len(runs) == test['repeats'],
                f"{batch['batch_id']} {test_id}: repeat count mismatch (expected {test['repeats']})")
        seen = defaultdict(Counter)
        for index, rec in enumerate(runs):
            require(rec.get('status') == 'ok' and rec.get('exit_code') == 0
                    and rec.get('rank_status') == ['ok'] * test['ranks'],
                    f"{batch['batch_id']} {test_id}: repeat {index} did not succeed cleanly")
            outputs = rec.get('outputs', {})
            expected_keys = {f"rank{r}/{out['name']}" for r in range(test['ranks']) for out in test['outputs']}
            require(set(outputs) == expected_keys,
                    f"{batch['batch_id']} {test_id}: repeat {index} output keys mismatch")
            for key, digest in outputs.items():
                require(isinstance(digest, str) and bool(HEX64.fullmatch(digest)),
                        f"{batch['batch_id']} {test_id}: invalid output sha256 for {key}")
                seen[key][digest] += 1
        require({k: dict(v) for k, v in seen.items()} == meta.get('distinct'),
                f"{batch['batch_id']} {test_id}: distinct counts do not match per-repeat runs")
    return meta


def judge_bundle(batch_dir, bundle_dir, expected_commit=None, expected_manifest_sha256=None):
    """Strictly validate and judge one T03/T06 dist result bundle."""
    batch = gpurun_run.load_batch(batch_dir)
    manifest, machine, manifest_sha256 = validate_bundle_header(
        batch, bundle_dir, expected_commit=expected_commit, expected_manifest_sha256=expected_manifest_sha256
    )

    # Only the explicit pre-DL-03 suite has both a pinned request commit
    # and a pinned manifest digest checked above. It has no platform evidence.
    archived = any(item['batch_id'] == batch['batch_id']
                   and item['request_commit'] == expected_commit
                   and item['manifest_sha256'] == expected_manifest_sha256
                   for item in RECORDED_SUITE)
    if not archived:
        require_platform(batch, bundle_dir)

    metas = {}
    for test in batch['tests']:
        metas[test['id']] = validate_test_meta(batch, test, manifest, bundle_dir)

    all_skipped_multinode = (
        bool(batch['tests'])
        and batch.get('requires', {}).get('nodes', 1) > 1
        and all(manifest['tests'][test['id']] == 'skipped_env' for test in batch['tests'])
    )
    if all_skipped_multinode:
        entries = []
        for test in batch['tests']:
            entries.append({
                'test': test['id'],
                'status': 'skipped_env',
                'verdict': 'hardware reason (skipped_env)',
                'coverage': coverage_class(batch, test),
                'ranks': test['ranks'],
                'launcher': test['launcher'],
                'topology': None,
                'reasons': metas[test['id']]['reasons'],
                'outputs': {},
            })
        return {
            'batch_id': batch['batch_id'],
            'request_commit': manifest.get('request_commit'),
            'manifest_sha256': manifest_sha256,
            'nodes': machine.get('nodes'),
            'gpus': len(machine.get('gpus', [])),
            'passed': False,
            'hardware_skipped': True,
            'results': entries,
        }

    judged = logical_judge._judge_outputs(batch, Path(bundle_dir), manifest, check_a8=not archived)
    by_id = {test['id']: test for test in batch['tests']}
    for entry in judged:
        test = by_id[entry['test']]
        meta = metas[entry['test']]
        entry['coverage'] = coverage_class(batch, test)
        entry['ranks'] = test['ranks']
        entry['launcher'] = test['launcher']
        entry['topology'] = meta.get('topology')
        entry['repeats'] = len(meta.get('runs', []))
        entry['wall_time_s'] = meta.get('wall_time_s')

    passed = bool(judged) and all(entry['verdict'] in ('equal', 'failed as predicted') for entry in judged)
    return {
        'batch_id': batch['batch_id'],
        'request_commit': manifest.get('request_commit'),
        'manifest_sha256': manifest_sha256,
        'nodes': machine.get('nodes'),
        'gpus': len(machine.get('gpus', [])),
        'passed': passed,
        'hardware_skipped': False,
        'results': judged,
    }


def extract_git_bundle(git_ref, batch_id, dest_dir, repo=ROOT):
    """Extract `results/<batch_id>` from a git ref such as `fork/gpu-results`."""
    raw = subprocess.check_output(
        ['git', '-C', str(repo), 'archive', git_ref, f'results/{batch_id}'],
        stderr=subprocess.PIPE,
    )
    with tempfile.NamedTemporaryFile() as archive_file:
        archive_file.write(raw)
        archive_file.flush()
        with tarfile.open(archive_file.name) as tf:
            tf.extractall(dest_dir, filter='data')
    return Path(dest_dir) / 'results' / batch_id


def judge_recorded_suite(suite_dir=None, git_ref=None, repo=ROOT):
    """Replay and judge all four recorded T03/T06 GPU result bundles."""
    require((suite_dir is None) != (git_ref is None), 'provide exactly one of suite_dir or git_ref')
    reports = []
    with tempfile.TemporaryDirectory(prefix='tutorial-03-06-suite-') as temp:
        for item in RECORDED_SUITE:
            batch_id = item['batch_id']
            if suite_dir is not None:
                bundle_dir = Path(suite_dir) / batch_id
            else:
                bundle_dir = extract_git_bundle(git_ref, batch_id, temp, repo=repo)
            report = judge_bundle(
                BATCHES / batch_id,
                bundle_dir,
                expected_commit=item['request_commit'],
                expected_manifest_sha256=item['manifest_sha256'],
            )
            report['tutorial'] = item['tutorial']
            report['issue'] = item['issue']
            report['result_commit'] = item['result_commit']
            reports.append(report)
    return {
        'passed': all(report['passed'] for report in reports),
        'batches': reports,
        'hardware_reason': 'physical 2-node execution requires.nodes=2 returns skipped_env (GPURUN_NODES=1; no second node arranged)',
        'out_of_scope': 'Tutorial 03a (AMD ROCSHMEM; user decision 2026-11-11)',
    }


def render_bundle(report):
    lines = [
        f"Batch {report['batch_id']} (nodes={report['nodes']}, gpus={report['gpus']}, "
        f"request_commit={report['request_commit']}, manifest_sha256={report['manifest_sha256'][:12]}...)"
    ]
    for entry in report['results']:
        extra = f", rank_status={entry['rank_status']}" if 'rank_status' in entry else ''
        lines.append(
            f"  {entry['test']}: {entry['verdict']} "
            f"[coverage={entry['coverage']}, status={entry['status']}, ranks={entry['ranks']}, "
            f"topology={entry['topology']}{extra}]"
        )
        for key, differences in entry['outputs'].items():
            if differences:
                detail = '; '.join(', '.join(f'{k} {v}' for k, v in d.items()) for d in differences)
                lines.append(f'    {key}: {detail}')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, help='Result bundle directory to judge')
    parser.add_argument('--batch', type=Path, default=BATCHES / 'tutorial-03-06',
                        help='Request batch directory (default: experiments/interp_gpu/batches/tutorial-03-06)')
    parser.add_argument('--request-commit', help='Expected 40-hex request commit in manifest.json')
    parser.add_argument('--suite-dir', type=Path, help='Directory containing all four recorded internode-logical-* bundles')
    parser.add_argument('--suite-ref', help='Git ref containing results/internode-logical-* (e.g. fork/gpu-results)')
    args = parser.parse_args(argv)

    if args.suite_dir or args.suite_ref:
        summary = judge_recorded_suite(suite_dir=args.suite_dir, git_ref=args.suite_ref)
        print('Historical replay only. No DL-03 platform evidence was recorded.')
        for report in summary['batches']:
            print(render_bundle(report))
        print(f"Hardware boundary: {summary['hardware_reason']}")
        print(f"Out of scope: {summary['out_of_scope']}")
        return 0 if summary['passed'] else 1

    if not args.bundle:
        parser.error('specify either --bundle or --suite-dir / --suite-ref')
    report = judge_bundle(args.batch, args.bundle, expected_commit=args.request_commit)
    print(render_bundle(report))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        raise SystemExit(2)
