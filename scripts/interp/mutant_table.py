"""Build the T01 request and compare E.2 with GPU outcomes for #147."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / 'scripts'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from eval import mutate
from experiments.interp_gpu.dist_tutorials import harness, judge
from gpurun import run
from gpurun.platform_facts import require_platform

BATCH = 'dist-mutants-001'
BATCH_DIR = judge.BATCH_DIR.parent / BATCH
CONTROL = 'tutorial01/fixed'
E1_SHA256 = 'a6a5fa6c3975484d6fcb65b0457172ee937cd0beceda2b442d533919bcd67b4a'
E2 = 'tests/lean/DistEvalMutants.lean'
QUEUE = 'VeriTile/Dist/Eval/Mutants/Queue.lean'
GEMM = 'VeriTile/Dist/Eval/Mutants/GlobalOperand.lean'
FAMILY = {mutate.QUEUE: 'T01', mutate.TAIL: 'A07', mutate.BARRIER: 'TileLang', mutate.GEMM: 'TileLang'}
# Key by source as well as operator. Two distinct fixtures remove a wait.
# Each entry names the E.2 result and, for rejections, its counterexample.
EVIDENCE = {
    (mutate.TAIL, 'remove-wait'): ('remove_wait_refuted', (QUEUE, 'removed_wait', 'earlySchedule, stale 0')),
    (mutate.QUEUE, 'narrow-scope'): ('narrow_refuted', (QUEUE, 'rounds', 'second empty handoff, S5 only')),
    (mutate.QUEUE, 'omit-fence'): ('omit_fence_limit', None),
    (mutate.TAIL, 'noncoherent-load'): ('noncoherent_load', None),
    (mutate.QUEUE, 'early-read'): ('early_read_refuted', (QUEUE, 'early_read', 'earlySchedule, stale 0')),
    (mutate.BARRIER, 'stage-modulus'): ('stage_modulus', None),
    (mutate.GEMM, 'global-operand'): ('refutes', (GEMM, 'fault', 'initial fault, empty schedule')),
    (mutate.TAIL, 'weaken-release'): ('weaken_release_refuted', (E2, 'a07Actors', '5 producer then 7 consumer steps, S4')),
    (mutate.QUEUE, 'remove-wait'): ('t01_remove_wait_refuted', (QUEUE, 't01_removed_wait', 'earlySchedule, stale 0')),
    (mutate.QUEUE, 'omit-shmem-fence'): ('omit_shmem_fence_limit', None),
}


def sources():
    """Check both patches against the signed records. Never execute patch text from a request."""
    records = mutate.generate()
    judge.require(records == mutate.OUTPUT.read_bytes() and sha256(records).hexdigest() == E1_SHA256,
                  'E.1 source, proposal or generator drift')
    variants = {(path, op): (text.encode(), classification)
                for op, path, _, text, classification, *_ in mutate.variants()}
    judge.require(variants.keys() == EVIDENCE.keys() and len(json.loads(records)) == len(variants),
                  'missing or duplicate E.1 row')
    return variants


def arguments(op, source):
    return dict(judge.T01_GEOMETRY, operator=op, mutant_sha256=sha256(source).hexdigest())


def build_batch():
    batch = run.load_batch(judge.BATCH_DIR)
    fixed = next(t for t in batch['tests'] if t['id'] == CONTROL)
    judge.require(fixed['launch'] == dict(judge.T01_GEOMETRY, variant='fixed'), 'unexpected T01 geometry')
    # Five repeats keep even 60 distinct rank payloads below the 100 MB result cap.
    tests = [dict(fixed, repeats=5)]
    for (path, op), (source, _) in sources().items():
        if path == mutate.QUEUE:
            tests.append(dict(tests[0], id=f'tutorial01/{op}', launch=arguments(op, source),
                              entry='scripts/interp/mutant_table.py::run_mutant'))
    return dict(batch, batch_id=BATCH, tests=tests, notes=[
        'One idle H800 NVLink pair. Run the fixed T01 control and five E.1 single-site mutants.',
        'Each test requests five fresh two-rank launches. A failed repeat stops that test.',
        'Missing waits and weaker ordering may cause hangs or wrong outputs. Preserve all statuses.',
    ])


def run_mutant(rank, ranks, inputs, outputs, launch):
    """GPU rank entry. Reuse the fixed host code with an isolated kernel loader."""
    op = launch['operator']
    source, _ = sources()[mutate.QUEUE, op]
    judge.require(ranks == 2 and launch == arguments(op, source), 'unexpected mutant or geometry')
    with tempfile.TemporaryDirectory() as tmp:
        # Triton's JIT needs an inspectable file through the end of the launch.
        path = Path(tmp) / f'{op}.py'
        path.write_bytes(source)

        def load(_variant):
            mod = harness._checked_definitions(path, launch['mutant_sha256'], op)
            return mod.producer_consumer_kernel

        harness._run_tutorial01(
            rank, ranks, inputs, outputs,
            dict(judge.T01_GEOMETRY, variant='fixed'),
            kernel_loader=load,
        )


def counts(report, bundle):
    """Count differing repeats, taking the union over all ranks and outputs."""
    result = {}
    for test in report['tests']:
        name = test['test']
        judge.require(not test.get('a8_failures'), f'{name}: {test.get("a8_failures")}')
        if test['status'] != 'ok':
            result[name] = (None, test['status'])
            continue
        # judge_bundle validates the tensor bytes, distinct counts and complete runs.
        bad = {key: {o['sha256'] for o in info['observed'] if not o['in_model_allowed']}
               for key, info in test['outputs'].items()}
        runs = json.loads((bundle / name / 'meta.json').read_text())['runs']
        hits = sum(any(r['outputs'][key] in hashes for key, hashes in bad.items()) for r in runs)
        result[name] = (hits, f'{hits}/{len(runs)}')
    judge.require(result[CONTROL][0] == 0, 'fixed control incomplete or outside the expected state')
    return result


def link(path, decl):
    for n, line in enumerate((ROOT / path).read_text().splitlines(), 1):
        if line.split()[:2] in (['theorem', decl], ['def', decl]):
            return f'[`{decl}`](../../../{path}#L{n})'
    raise ValueError(f'missing {path}: {decl}')


def table(results=None):
    lines = ['| Source | E.1 operator | E.2 verdict | Counterexample | GPU triggers / runs |',
             '| --- | --- | --- | --- | --- |']
    silent = []
    for key, (_, classification) in sources().items():
        path, op = key
        decl, witness = EVIDENCE[key]
        proof = link(GEMM if path == mutate.GEMM else E2, decl)
        verdict = 'rejected' if witness else classification
        if witness:
            file, replay, detail = witness
            reference = f'{link(file, replay)} ({detail})'
        else:
            reference = '—'
        rate = 'outside batch'
        if path == mutate.QUEUE:
            hits, rate = results[f'tutorial01/{op}'] if results else (None, 'not run')
            if witness and hits == 0:
                silent.append(f'- T01 `{op}` ({rate})')
        lines.append(f'| {FAMILY[path]} | `{op}` | {verdict} {proof} | {reference} | {rate} |')
    lines.extend(['', '### Rejected by E.2 with zero observed triggers in all requested runs', ''])
    lines.extend(silent or ['None with complete evidence.' if results else 'Pending GPU evidence.'])
    return '\n'.join(lines)


def verify():
    batch = judge.verify_batch(BATCH_DIR, expected=build_batch())
    for t in batch['tests']:
        run.load_entry(t['entry'], ROOT)
    return batch


def self_test():
    """No GPU imports or result publication. Exercise both rank entry and repeat aggregation."""
    import os
    import types
    from types import SimpleNamespace
    from unittest import TestCase, mock
    from experiments.interp_gpu.dist_tutorials.test_dist_tutorials import MOCK_KERNELS, _small_mock_batch

    check = TestCase()
    batch = verify()
    variants = sources()
    check.assertEqual(len(batch['tests']), 6)
    check.assertEqual(table().count('| rejected '), 6)
    check.assertEqual(table().count('`remove-wait`'), 2)
    check.assertNotIn('0/5', table())
    with tempfile.TemporaryDirectory() as utils_tmp:
        stub_utils = Path(utils_tmp) / 'utils.py'
        stub_bytes = b'# stub triton_dist/utils.py\n'
        stub_utils.write_bytes(stub_bytes)
        stub_sha = sha256(stub_bytes).hexdigest()
        tampered_utils = Path(utils_tmp) / 'tampered_utils.py'
        tampered_utils.write_bytes(b'# tampered triton_dist/utils.py\n')

        for test in batch['tests'][1:]:
            entry = run.load_entry(test['entry'], ROOT)
            launch = test['launch']
            with check.assertRaisesRegex(ValueError, 'unexpected mutant'):
                entry(0, 2, {}, {}, dict(launch, mutant_sha256='0' * 64))

            bad_pkg = types.ModuleType('triton_dist')
            bad_pkg.utils = lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError('parent attribute must not shadow triton_dist.utils')
            )
            bad_runtime = types.ModuleType('triton_dist.utils')
            bad_runtime.__file__ = str(tampered_utils)
            bad_runtime.NVSHMEM_SIGNAL_DTYPE = 'int64'
            bad_runtime.initialize_distributed = mock.Mock(
                side_effect=AssertionError('entered distributed init after bypassed verify_pinned_module')
            )
            bad_runtime.finalize_distributed = mock.Mock()
            bad_runtime.nvshmem_barrier_all_on_stream = mock.Mock()
            bad_runtime.nvshmem_create_tensor = mock.Mock()
            bad_runtime.nvshmem_free_tensor_sync = mock.Mock()
            with mock.patch.dict(sys.modules, {'torch': mock.Mock(), 'triton_dist': bad_pkg,
                                               'triton_dist.utils': bad_runtime}), \
                    mock.patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2'}), \
                    mock.patch.object(
                        harness, 'definitions',
                        side_effect=AssertionError('loaded mutant kernel after bypassed verify_pinned_module'),
                    ):
                with check.assertRaisesRegex(
                    ValueError,
                    r'installed triton_dist/utils\.py differs from Triton-distributed 7908e4ea',
                ):
                    entry(0, 2, {'send0': object()}, {'received': object(), 'signal': mock.Mock()}, launch)
            bad_runtime.initialize_distributed.assert_not_called()

            for rank in range(2):
                runtime = mock.MagicMock()
                runtime.__file__ = str(stub_utils)
                runtime.initialize_distributed.return_value = SimpleNamespace(rank=lambda: rank, size=lambda: 2)
                kernel = mock.MagicMock()
                seen = []

                def capture(path):
                    seen.append(path.read_bytes())
                    return SimpleNamespace(producer_consumer_kernel=kernel)

                with mock.patch.dict(sys.modules, {'torch': mock.Mock(), 'triton_dist.utils': runtime}), \
                        mock.patch.dict(os.environ, {'LOCAL_WORLD_SIZE': '2'}), \
                        mock.patch.object(harness, 'UTILS_SHA256', stub_sha), \
                        mock.patch.object(harness, 'definitions', side_effect=capture):
                    entry(rank, 2, {f'send{rank}': object()}, {'received': object(), 'signal': mock.Mock()}, launch)
                check.assertEqual(seen, [variants[mutate.QUEUE, launch['operator']][0]])
                kernel.__getitem__.return_value.assert_called_once()
                runtime.finalize_distributed.assert_called_once()

    # Tiny CPU-only protocol fixture. Perturb both outputs on both ranks in
    # the first repeat only. A per-output count would incorrectly yield 4/2.
    small = _small_mock_batch()
    small['tests'] = [dict(small['tests'][1], id=t['id']) for t in batch['tests']]
    small['tests'][1]['entry'] = 'mock_kernels.py::different'
    small['tests'][2]['entry'] = 'mock_kernels.py::wrong_signal'
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        request, bundle = root / 'batch', root / 'bundle'
        request.mkdir()
        (request / 'batch.json').write_text(json.dumps(small))
        (root / 'mock_kernels.py').write_text(MOCK_KERNELS + """
def different(rank, ranks, inputs, outputs, launch):
    run_t01(rank, ranks, inputs, outputs, launch)
    mark = HERE / f'done-{rank}'
    if not mark.exists():
        mark.touch()
        outputs['received'] = inputs[f'send{rank}']
        outputs['signal'] = _pack_i64([0] * launch['queue_size'])

def wrong_signal(rank, ranks, inputs, outputs, launch):
    run_t01(rank, ranks, inputs, outputs, launch)
    if rank == 1:
        outputs['signal'] = _pack_i64([0] * launch['queue_size'])
""")
        check.assertEqual(run.run_batch(request, bundle, env={'gpus': [], 'versions': {}}, root=root), 0)
        report = judge.judge_bundle(request, bundle, allow_mock=True)
        rates = counts(report, bundle)
        check.assertEqual(rates['tutorial01/narrow-scope'], (1, '1/2'))
        check.assertEqual(rates['tutorial01/omit-fence'], (2, '2/2'))
        with mock.patch.dict(report['tests'][1], a8_failures=['missing A8']):
            with check.assertRaisesRegex(ValueError, 'missing A8'):
                counts(report, bundle)
        check.assertEqual(table(rates).splitlines()[-2:], ['- T01 `early-read` (0/2)', '- T01 `remove-wait` (0/2)'])
        for status in ('timeout', 'skipped_env', 'runtime_error', 'compile_error'):
            next(t for t in report['tests'] if t['test'] == 'tutorial01/early-read')['status'] = status
            check.assertNotIn('- T01 `early-read`', table(counts(report, bundle)))
        report['tests'][0]['status'] = 'timeout'
        with check.assertRaisesRegex(ValueError, 'fixed control'):
            counts(report, bundle)
        with check.assertRaises(ValueError):
            judge.judge_bundle(request, bundle)  # A mock cannot serve as GPU evidence.
        next((bundle / CONTROL / 'out').rglob('*.tensor')).write_bytes(b'bad')
        with check.assertRaises(ValueError):
            judge.judge_bundle(request, bundle, allow_mock=True)
    print('CPU only: ten E.1 rows, five mutant entries on both ranks, mock bundle and negative controls passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--request', action='store_true', help='emit the canonical batch.json')
    mode.add_argument('--check', action='store_true', help='verify sources, batch, inputs and table')
    mode.add_argument('--self-test', action='store_true', help='run the CPU-only checks')
    mode.add_argument('--bundle', type=Path, help='judge a dist-mutants-001 result directory')
    parser.add_argument('--request-commit', help='required 40-hex request commit when judging a bundle')
    args = parser.parse_args()
    if (args.bundle is None) != (args.request_commit is None):
        parser.error('--bundle and --request-commit must be used together')
    if args.request:
        print(json.dumps(build_batch(), indent=2))
    elif args.self_test:
        self_test()
    elif args.check:
        verify()
        report = BATCH_DIR.parents[1] / 'reports' / f'{BATCH}.md'
        # A later report can fill in rates without changing the verifier columns.
        text = report.read_text()
        for row in table().splitlines()[2:12]:
            judge.require(row.rsplit('|', 2)[0] + '|' in text, f'report row drift: {row}')
        print(f'{BATCH}: sources, request, entries, input hashes and table verified')
    elif args.bundle is not None:
        batch = verify()
        require_platform(batch, args.bundle)
        report = judge.judge_bundle(BATCH_DIR, args.bundle, request_commit=args.request_commit)
        rates = counts(report, args.bundle)
        print(f"Request `{report['request_commit']}`. Fixed control {rates[CONTROL][1]}.\n")
        print(table(rates))
        return int(report['escalate'])
    else:
        print(table())
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, TypeError, KeyError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(2)
