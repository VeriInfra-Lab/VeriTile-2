"""CPU-only GPU evidence controls. No probe in these tests calls CUDA or nvidia-smi."""
import copy
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurun import dist, platform_facts as facts, run
from interp import compare_pair, report


class FakeCuda:
    def __init__(self):
        self.calls = []

    def cudaDeviceGetPCIBusId(self, buffer, size, index):
        buffer.value = [b'0000:0b:00.0', b'0000:0a:00.0'][index]
        return 0

    def cudaDeviceGetP2PAttribute(self, output, attribute, src, dst):
        self.calls.append((attribute, src, dst))
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = int(src > dst)
        return 0


INVENTORY = '0, 00000000:0A:00.0\n2, 00000000:0B:00.0\n3, 00000000:0C:00.0'
MATRIX = """     GPU0 GPU2 GPU3 CPU Affinity NUMA Affinity
GPU0 X    NV4 NODE 0-7 0
GPU2 NV4  X   SYS  0-7 0
GPU3 NODE SYS X    0-7 1
"""


def trace(rank):
    lines = ['Successfully initialized the transport: ibrc']
    for peer in range(2):
        lines.extend((f'[{rank}] reach {15 if rank == peer else 7} to peer {peer} over transport 0',
                      f'[{rank}] reach 16 to peer {peer} over transport 1'))
    lines.append(f'[{rank}] transport bitmap: 3')
    return ''.join('private-host:123:45 [0] NVSHMEM INFO ' + line + '\n' for line in lines)


class Evidence(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.batch = self.root / 'request'
        self.batch.mkdir()
        self.raw = self.root / 'raw'
        self.single = {'id': 'one', 'frontend': 'triton', 'launch': {'compile_options': {'fusion': False}},
                       'outputs': [], 'inputs': []}
        self.multi = dict(self.single, frontend='triton-dist', launcher='triton-dist', ranks=2, repeats=2)
        self.env = {'gpus': [{'sm': 90}, {'sm': 90}]}

    def request(self, test, mode):
        data = {'protocol': 1, 'batch_id': 'probe', 'mode': mode, 'tests': [test]}
        (self.batch / 'batch.json').write_text(json.dumps(data))
        return data

    def check_cli(self, expected):
        result = subprocess.run([sys.executable, '-m', 'gpurun', 'check-platform',
                                 self.batch, self.raw], cwd=self.root, env=run.child_env(),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, expected, result.stderr)
        if expected:
            self.assertIn('platform', result.stderr)

    def test_single_gpu_and_failure_metadata(self):
        batch = self.request(self.single, 'compare')
        with mock.patch.object(run, 'run_test', return_value={'status': 'compile_error'}), \
                mock.patch.object(facts, '_runtime', side_effect=AssertionError):
            run.run_batch(self.batch, self.raw, env={'gpus': [{'sm': 90}]})
        file = self.raw / 'one/meta.json'
        meta = json.loads(file.read_text())
        self.assertEqual(meta['status'], 'compile_error')
        self.assertEqual(meta['compile_options'], {'fusion': False})
        self.assertEqual(meta['platform'], {'devices': [0], 'nvlink': {}, 'nvshmem_transport': None,
                                            'cudaDevP2PAttrNativeAtomicSupported': {}})
        facts.require_platform(batch, self.raw)
        self.check_cli(0)
        del meta['platform']
        file.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'platform'):
            report.build(self.batch, self.raw, {})
        self.check_cli(2)

    def test_agree_rejects_deleted_evidence(self):
        case = dict(self.single, pair={'original': 'a.py::f', 'candidate': 'b.py::f'},
                    outputs=[{'name': 'y'}])
        self.request(case, 'agree')
        with mock.patch.object(run, 'run_test', return_value={'status': 'compile_error'}):
            run.run_batch(self.batch, self.raw, env={'gpus': [{'sm': 90}]})
        compare_pair.build(self.batch, self.raw)
        (self.raw / 'one/meta.json').write_text(json.dumps({'status': 'compile_error'}))
        with self.assertRaisesRegex(ValueError, 'platform'):
            compare_pair.build(self.batch, self.raw)

    def test_directed_probe_and_cuda_visibility_order(self):
        cuda = FakeCuda()
        with mock.patch.object(facts, '_runtime', return_value=cuda), \
                mock.patch.object(facts, '_smi', side_effect=[INVENTORY, MATRIX]):
            record = facts._probe(2)
        self.assertEqual(cuda.calls, [(3, 0, 1), (3, 1, 0)])
        self.assertEqual(record['cudaDevP2PAttrNativeAtomicSupported'], {'0->1': False, '1->0': True})
        self.assertEqual(record['nvlink'], {'0->1': 4, '1->0': 4})
        self.assertEqual(facts._links(['0000:0a:00.0', '0000:0c:00.0'], INVENTORY, MATRIX),
                         {'0->1': 0, '1->0': 0})
        with self.assertRaises(ValueError):
            facts._links(['0000:0a:00.0', '0000:0b:00.0'], INVENTORY, MATRIX.replace('NV4', 'N/A'))

    def test_ansi_underlined_gpu0_in_topology(self):
        # #1861: piped `nvidia-smi topo -m` starts its header with an ANSI underline, so the first
        # header token is `\x1b[4mGPU0`; the row labels stay plain (the traced shape).
        inventory = '0, 00000000:0A:00.0\n1, 00000000:0B:00.0'
        matrix = ('\t\x1b[4mGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\x1b[0m\n'
                  'GPU0\t X \tNV18\t0-47\t0\n'
                  'GPU1\tNV18\t X \t0-47\t0\n')
        self.assertEqual(facts._links(['0000:0b:00.0', '0000:0a:00.0'], inventory, matrix),
                         {'0->1': 18, '1->0': 18})

    def test_ansi_underlined_row_labels_in_topology(self):
        # Not the traced shape: escapes on the row labels as well are stripped the same way.
        inventory = '0, 00000000:0A:00.0\n1, 00000000:0B:00.0'
        matrix = ('\t\x1b[4mGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\x1b[0m\n'
                  '\x1b[4mGPU0\x1b[0m\t X \tNV18\t0-47\t0\n'
                  '\x1b[4mGPU1\x1b[0m\tNV18\t X \t0-47\t0\n')
        self.assertEqual(facts._links(['0000:0b:00.0', '0000:0a:00.0'], inventory, matrix),
                         {'0->1': 18, '1->0': 18})

    def test_one_participant_two_visible_gpus(self):
        data = self.request(self.single, 'compare')
        with mock.patch.object(run, 'run_test', return_value={'status': 'ok'}), \
                mock.patch.object(facts, '_runtime', return_value=FakeCuda()), \
                mock.patch.object(facts, '_smi', side_effect=[INVENTORY, MATRIX]):
            run.run_batch(self.batch, self.raw, env=self.env)
        platform = json.loads((self.raw / 'one/meta.json').read_text())['platform']
        self.assertEqual(platform['devices'], [0, 1])
        self.assertEqual(platform['nvlink'], {'0->1': 4, '1->0': 4})
        self.assertIsNone(platform['nvshmem_transport'])
        facts.require_platform(data, self.raw)
        (self.raw / 'env.json').write_text(json.dumps({'gpus': [{'sm': 90}] * 3}))
        with self.assertRaisesRegex(ValueError, 'participant list'):
            facts.require_platform(data, self.raw)

    def test_missing_probe_is_not_unsupported_or_ok(self):
        cuda = FakeCuda()
        cuda.cudaDeviceGetP2PAttribute = mock.Mock(return_value=1)
        with mock.patch.object(facts, '_runtime', return_value=cuda):
            meta = {'status': 'ok'}
            facts.record(self.multi, meta, self.env, {})
        self.assertEqual(meta['status'], 'runtime_error')
        self.assertIn('platform_error', meta)

    def test_rank_captures_actual_transport_output_privately(self):
        rank = {'RANK': '1', 'LOCAL_RANK': '1', 'WORLD_SIZE': '2'}
        def verify(*args):
            self.assertEqual(os.environ['NVSHMEM_DEBUG_SUBSYS'], 'INIT,TOPO')
            self.assertEqual(os.environ['NVSHMEM_DEBUG'], 'INFO')
            self.assertEqual(Path(os.environ['NVSHMEM_DEBUG_FILE']), self.root / 'run/nvshmem-1.log')
        test = dict(self.multi, entry='unused')
        with mock.patch.dict(os.environ, rank), mock.patch.dict(sys.modules, {'torch': mock.Mock()}), \
                mock.patch.object(run, 'read_spec', return_value=(test, self.root, {})), \
                mock.patch.object(run, 'call_entry', side_effect=verify) as call:
            dist.rank_body(self.root)
            call.assert_called_once()

    def test_transport_incomplete_ambiguous_or_wrong_rank(self):
        for text in ('', trace(1), trace(0) * 2, trace(0).replace('bitmap: 3', 'bitmap: 1'),
                     trace(0).replace('ibrc', 'unknown'), trace(0).replace('reach 7', 'missing')):
            with self.subTest(text=text), self.assertRaises((ValueError, KeyError)):
                facts._transport(text, 0, 2)
        with self.assertRaisesRegex(ValueError, 'without local mapping'):
            facts._transport(trace(0).replace('reach 15', 'reach 16'), 0, 2)
        p2p = '\n'.join(line for line in trace(0).splitlines()
                        if 'transport 1' not in line and 'initialized' not in line)
        self.assertEqual(facts._transport(p2p.replace('bitmap: 3', 'bitmap: 1'), 0, 2)['names'], ['P2P'])

    def test_real_bundle_entrypoint_and_deleted_facts(self):
        data = self.request(self.multi, 'dist')
        def fake_launcher(test, work):
            writes = []
            for rank in range(test['ranks']):
                for name, content in [(f'rank{rank}.exit', '0'), (f'nvshmem-{rank}.log', trace(rank))]:
                    writes.append(f'Path({str(work / "run" / name)!r}).write_text({content!r})')
            return [sys.executable, '-c', 'from pathlib import Path\n' + '\n'.join(writes)]
        with mock.patch.dict(dist.LAUNCHERS, {'triton-dist': fake_launcher}), \
                mock.patch.object(dist, 'launch_script', return_value='mock'), \
                mock.patch.object(facts, '_runtime', return_value=FakeCuda()), \
                mock.patch.object(facts, '_smi', side_effect=[INVENTORY, MATRIX]):
            self.assertEqual(run.run_batch(self.batch, self.raw, env=self.env, root=self.root), 0)
        file = self.raw / 'one/meta.json'
        meta = json.loads(file.read_text())
        self.assertEqual(meta['status'], 'ok')
        self.assertNotIn('private-host', file.read_text())
        self.assertFalse(list(self.raw.rglob('nvshmem-*.log')))
        self.assertEqual(meta['platform']['nvshmem_transport'][1][0],
                         {'names': ['P2P', 'IBRC'], 'reach': [[15, 16], [7, 16]], 'bitmap': 3})
        self.check_cli(0)
        for remove in [lambda p: p.pop('nvlink'),
                       lambda p: p['nvlink'].pop('1->0'),
                       lambda p: p['nvlink'].update({'0->1': 0}),
                       lambda p: p['cudaDevP2PAttrNativeAtomicSupported'].pop('0->1'),
                       lambda p: p['cudaDevP2PAttrNativeAtomicSupported'].update({'0->1': 0}),
                       lambda p: p.pop('nvshmem_transport'),
                       lambda p: p['nvshmem_transport'].pop(),
                       lambda p: p['nvshmem_transport'][1].pop(),
                       lambda p: p['nvshmem_transport'][0][0].pop('bitmap')]:
            bad = copy.deepcopy(meta)
            remove(bad['platform'])
            file.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'platform'):
                facts.require_platform(data, self.raw)
        self.check_cli(2)


class A8DecisionRule(unittest.TestCase):
    def _write_bundle(self, root, batch, atomic_map, *, drop_platform=False,
                      drop_atomic_map=False, drop_link=None, visible_gpus=None):
        raw = Path(root) / 'bundle'
        raw.mkdir(parents=True, exist_ok=True)
        ranks = max(t.get('ranks', 1) for t in batch['tests'])
        gpu_count = ranks if visible_gpus is None else visible_gpus
        devices = list(range(gpu_count))
        pairs = [f'{i}->{j}' for i in devices for j in devices if i != j]
        (raw / 'env.json').write_text(json.dumps({'gpus': [{'sm': 90}] * gpu_count}))
        manifest_tests = {}
        for test in batch['tests']:
            name = test['id']
            manifest_tests[name] = 'ok'
            tdir = raw / name
            tdir.mkdir(parents=True, exist_ok=True)
            meta = {'status': 'ok'}
            if not drop_platform:
                transport = None
                if facts.uses_nvshmem(test):
                    rank = {'names': ['P2P'], 'reach': [[1] for _ in range(test['ranks'])], 'bitmap': 1}
                    transport = [[rank for _ in range(test['ranks'])] for _ in range(test['repeats'])]
                platform = {
                    'devices': devices,
                    'nvlink': dict.fromkeys(pairs, 4),
                    'nvshmem_transport': transport,
                }
                if not drop_atomic_map:
                    amap = dict(atomic_map)
                    if drop_link is not None:
                        amap.pop(drop_link, None)
                    platform['cudaDevP2PAttrNativeAtomicSupported'] = amap
                meta['platform'] = platform
            (tdir / 'meta.json').write_text(json.dumps(meta))
        (raw / 'manifest.json').write_text(json.dumps({
            'protocol': 1,
            'batch_id': batch['batch_id'],
            'mode': batch['mode'],
            'tests': manifest_tests,
        }))
        (raw / 'DONE').write_text('')
        return raw

    def _dist_batch(self, tests):
        return {'protocol': 1, 'batch_id': 'a8-synthetic', 'mode': 'dist', 'tests': tests}

    def _test_spec(self, test_id, *, ranks=2, row=None, launch=None, assumptions=None, a8_links=None):
        spec = {
            'id': test_id,
            'frontend': 'triton-dist',
            'launcher': 'triton-dist',
            'ranks': ranks,
            'repeats': 1,
            'inputs': [],
            'outputs': [],
            'launch': dict(launch or {}),
        }
        if row is not None:
            spec['row'] = row
        if assumptions is not None:
            spec['assumptions'] = list(assumptions)
        if a8_links is not None:
            spec['a8_links'] = list(a8_links)
        return spec

    def test_authoritative_a8_row_set(self):
        rows = facts.a8_citing_rows()
        self.assertEqual(
            rows,
            frozenset({'K1', 'K10', 'K11', 'K12', 'K13', 'K14', 'K15', 'K16',
                       'K25', 'K26', 'K28', 'D2', 'D4', 'D5'}),
        )
        for non_a8 in ('K2', 'K3', 'K4', 'K6', 'K17', 'K18', 'K19', 'K21', 'D6'):
            self.assertNotIn(non_a8, rows)

    def test_synthetic_bundle_attribute_one_passes(self):
        batch = self._dist_batch([
            self._test_spec('t05/a8_case', row='K10'),
            self._test_spec('t07/non_a8_case', row='K17'),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            raw = self._write_bundle(tmp, batch, {'0->1': True, '1->0': True})
            facts.require_platform(batch, raw)
            results = facts.judge_a8_bundle(batch, raw)
            self.assertEqual(results, {'t05/a8_case': [], 't07/non_a8_case': []})

    def test_synthetic_bundle_attribute_zero_fails_with_a8_and_link(self):
        batch = self._dist_batch([
            self._test_spec('t05/a8_case', row='K10'),
            self._test_spec('t07/non_a8_case', row='K17'),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            raw = self._write_bundle(tmp, batch, {'0->1': False, '1->0': True})
            # DL-03 completeness still accepts a complete record with negative measurements.
            facts.require_platform(batch, raw)
            results = facts.judge_a8_bundle(batch, raw)
            self.assertEqual(len(results['t05/a8_case']), 1)
            msg = results['t05/a8_case'][0]
            self.assertIn('A8', msg)
            self.assertIn('0->1', msg)
            self.assertIn('reports 0', msg)
            self.assertNotIn('1->0', msg)
            # Non-A8 test is unaffected even when the link reports 0.
            self.assertEqual(results['t07/non_a8_case'], [])

    def test_synthetic_bundle_missing_attribute_fails(self):
        batch = self._dist_batch([self._test_spec('d2/a8_case', row='D2')])
        cases = (
            ('missing_link', dict(drop_link='0->1')),
            ('missing_atomic_map', dict(drop_atomic_map=True)),
            ('missing_platform', dict(drop_platform=True)),
        )
        for label, kwargs in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                raw = self._write_bundle(tmp, batch, {'0->1': True, '1->0': True}, **kwargs)
                with self.assertRaisesRegex(ValueError, r'platform.*A8.*0->1'):
                    facts.require_platform(batch, raw)
                failures = facts.judge_a8_bundle(batch, raw)['d2/a8_case']
                self.assertTrue(failures)
                self.assertTrue(
                    any('A8' in msg and '0->1' in msg and 'missing' in msg for msg in failures),
                    failures,
                )

    def test_used_links_scope_subset_of_visible_gpus_and_k1_ring(self):
        # 4 visible GPUs: NVLink pairs (0,1) and (2,3), PCIe across pairs (0->2 etc. = False).
        nvlink_pairs = {
            f'{i}->{j}': (i // 2 == j // 2)
            for i in range(4) for j in range(4) if i != j
        }
        batch = self._dist_batch([
            self._test_spec('d2/two_ranks', ranks=2, row='D2'),
            self._test_spec('d2/four_ranks', ranks=4, row='D2'),
            self._test_spec('t06/nvshmem_barrier', ranks=4, launch={'context': 'harness', 'barrier': 'nvshmem'}),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            raw = self._write_bundle(tmp, batch, nvlink_pairs, visible_gpus=4)
            facts.require_platform(batch, raw)
            results = facts.judge_a8_bundle(batch, raw)
            # 2-rank test only uses 0->1 and 1->0 (both True).
            self.assertEqual(results['d2/two_ranks'], [])
            # 4-rank test uses cross-pair links (0->2, etc. = False).
            self.assertTrue(any('A8' in msg and '0->2' in msg for msg in results['d2/four_ranks']))
            # T06 with NVSHMEM global barrier does not run K11/K15/K16.
            self.assertEqual(results['t06/nvshmem_barrier'], [])

        # K1 (T01) on 4 ranks uses ring links r -> (r + 1) % 4 only.
        ring_only = {f'{i}->{j}': (j == (i + 1) % 4) for i in range(4) for j in range(4) if i != j}
        k1_batch = self._dist_batch([self._test_spec('tutorial01/fixed', ranks=4)])
        with tempfile.TemporaryDirectory() as tmp:
            raw = self._write_bundle(tmp, k1_batch, ring_only, visible_gpus=4)
            self.assertEqual(facts.judge_a8_bundle(k1_batch, raw)['tutorial01/fixed'], [])
            broken_ring = dict(ring_only, **{'2->3': False})
            raw_bad = self._write_bundle(Path(tmp) / 'bad', k1_batch, broken_ring, visible_gpus=4)
            failures = facts.judge_a8_bundle(k1_batch, raw_bad)['tutorial01/fixed']
            self.assertEqual(len(failures), 1)
            self.assertIn('A8', failures[0])
            self.assertIn('2->3', failures[0])

    def test_explicit_a8_links_and_assumptions(self):
        batch = self._dist_batch([
            self._test_spec('custom/one_way', ranks=2, assumptions=['A8'], a8_links=['0->1']),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            raw_ok = self._write_bundle(Path(tmp) / 'ok', batch, {'0->1': True, '1->0': False})
            self.assertEqual(facts.judge_a8_bundle(batch, raw_ok)['custom/one_way'], [])
            raw_bad = self._write_bundle(Path(tmp) / 'bad', batch, {'0->1': False, '1->0': True})
            failures = facts.judge_a8_bundle(batch, raw_bad)['custom/one_way']
            self.assertEqual(len(failures), 1)
            self.assertIn('A8', failures[0])
            self.assertIn('0->1', failures[0])


class EarlyRuntimeErrorPlatformCheck(unittest.TestCase):
    """Issue #1977: one early runtime_error before NVSHMEM init must not reject a whole bundle."""

    def _valid_rank(self, ranks=2):
        return {'names': ['P2P'], 'reach': [[15] for _ in range(ranks)], 'bitmap': 1}

    def _valid_transport(self, repeats=3, ranks=2):
        return [[self._valid_rank(ranks) for _ in range(ranks)] for _ in range(repeats)]

    def _base_platform(self, transport, *, devices=(0, 1)):
        pairs = [f'{i}->{j}' for i in devices for j in devices if i != j]
        return {
            'devices': list(devices),
            'cudaDevP2PAttrNativeAtomicSupported': dict.fromkeys(pairs, True),
            'nvlink': dict.fromkeys(pairs, 8),
            'nvshmem_transport': transport,
        }

    def _test_spec(self, test_id, *, launcher='triton-dist', ranks=2, repeats=3, assumptions=None):
        spec = {
            'id': test_id,
            'frontend': 'triton-dist',
            'launcher': launcher,
            'ranks': ranks,
            'repeats': repeats,
            'inputs': [],
            'outputs': [],
        }
        if launcher == 'triton-dist-logical-nodes':
            spec['logical_nodes'] = 2
        if assumptions is not None:
            spec['assumptions'] = list(assumptions)
        return spec

    def _ok_meta(self, test):
        ranks = test['ranks']
        repeats = test['repeats']
        meta = {
            'status': 'ok',
            'ranks': ranks,
            'launcher': test['launcher'],
            'repeats': repeats,
            'runs': [
                {'status': 'ok', 'exit_code': 0, 'rank_status': ['ok'] * ranks, 'outputs': {}, 'wall_time_s': 1.0}
                for _ in range(repeats)
            ],
            'distinct': {},
            'platform': self._base_platform(self._valid_transport(repeats, ranks)),
        }
        if test['launcher'] == 'triton-dist-logical-nodes':
            meta.update(topology='logical-nodes', logical_nodes=test['logical_nodes'],
                        local_ranks=ranks // test['logical_nodes'])
        return meta

    def _early_error_meta(self, test, *, status='runtime_error', transport='EARLY', runs='EARLY', distinct=None):
        ranks = test['ranks']
        meta = {
            'status': status,
            'ranks': ranks,
            'launcher': test['launcher'],
            'repeats': test['repeats'],
            'distinct': {} if distinct is None else distinct,
            'platform': self._base_platform([None] if transport == 'EARLY' else transport),
        }
        if runs == 'EARLY':
            meta['runs'] = [{
                'status': status,
                'exit_code': 1,
                'rank_status': [status] * ranks,
                'outputs': {},
                'wall_time_s': 10.0,
            }]
        elif runs is not None:
            meta['runs'] = runs
        if test['launcher'] == 'triton-dist-logical-nodes':
            meta.update(topology='logical-nodes', logical_nodes=test['logical_nodes'],
                        local_ranks=ranks // test['logical_nodes'])
        return meta

    def _write_bundle(self, root, tests, metas):
        root = Path(root)
        batch_dir = root / 'request'
        raw_dir = root / 'raw'
        batch_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        batch = {'protocol': 1, 'batch_id': 'early-err-synthetic', 'mode': 'dist', 'tests': tests}
        (batch_dir / 'batch.json').write_text(json.dumps(batch))
        (raw_dir / 'env.json').write_text(json.dumps({'gpus': [{'sm': 90}, {'sm': 90}]}))
        manifest_tests = {}
        for test in tests:
            tid = test['id']
            tdir = raw_dir / tid
            tdir.mkdir(parents=True, exist_ok=True)
            meta = metas[tid]
            (tdir / 'meta.json').write_text(json.dumps(meta))
            manifest_tests[tid] = meta['status']
        (raw_dir / 'manifest.json').write_text(json.dumps({
            'protocol': 1,
            'batch_id': batch['batch_id'],
            'mode': 'dist',
            'tests': manifest_tests,
        }))
        (raw_dir / 'DONE').write_text('')
        return batch, batch_dir, raw_dir

    def _run_cli(self, batch_dir, raw_dir):
        return subprocess.run(
            [sys.executable, '-m', 'gpurun', 'check-platform', batch_dir, raw_dir],
            env=run.child_env(), capture_output=True, text=True,
        )

    def test_mixed_bundle_early_runtime_error_allows_judging_ok_tests(self):
        tests = [
            self._test_spec('d1/original/one_node/normal', assumptions=['A8']),
            self._test_spec('d1/original/logical_nodes/normal', launcher='triton-dist-logical-nodes'),
            self._test_spec('d1/fixed/one_node/normal'),
            self._test_spec('d2/original/normal'),
        ]
        metas = {
            'd1/original/one_node/normal': self._early_error_meta(tests[0]),
            'd1/original/logical_nodes/normal': self._early_error_meta(tests[1]),
            'd1/fixed/one_node/normal': self._ok_meta(tests[2]),
            'd2/original/normal': self._ok_meta(tests[3]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            batch, batch_dir, raw_dir = self._write_bundle(tmp, tests, metas)
            result = facts.require_platform(batch, raw_dir)
            self.assertEqual(result, {
                'd1/original/one_node/normal': 'runtime_error',
                'd1/original/logical_nodes/normal': 'runtime_error',
                'd1/fixed/one_node/normal': 'ok',
                'd2/original/normal': 'ok',
            })
            cli = self._run_cli(batch_dir, raw_dir)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn('d1/original/one_node/normal', cli.stderr)
            self.assertIn('d1/original/logical_nodes/normal', cli.stderr)
            self.assertNotIn('d1/fixed/one_node/normal', cli.stderr)

    def test_all_early_runtime_error_bundle_zero_nvshmem_reached_fails(self):
        t0 = self._test_spec('d1/original/one_node/normal')
        t1 = self._test_spec('d1/original/one_node/boundary')
        cases = (
            ('all_early_runtime_error', [t0, t1], {
                t0['id']: self._early_error_meta(t0),
                t1['id']: self._early_error_meta(t1),
            }),
            ('early_error_plus_skipped_env', [t0, t1], {
                t0['id']: self._early_error_meta(t0),
                t1['id']: {'status': 'skipped_env', 'reasons': ['needs 4 GPUs']},
            }),
        )
        for label, tests, metas in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                batch, batch_dir, raw_dir = self._write_bundle(tmp, tests, metas)
                with self.assertRaisesRegex(ValueError, 'platform'):
                    facts.require_platform(batch, raw_dir)
                cli = self._run_cli(batch_dir, raw_dir)
                self.assertEqual(cli.returncode, 2, cli.stderr)
                self.assertIn('platform', cli.stderr)

    def test_ok_test_with_null_or_partial_nvshmem_still_fails(self):
        t_good = self._test_spec('d2/original/normal')
        t_bad = self._test_spec('d1/fixed/one_node/normal')
        valid_row = [self._valid_rank(), self._valid_rank()]
        bad_transports = (
            ('null_list', [None]),
            ('null_in_repeat_2', [valid_row, None, valid_row]),
            ('missing_repeat', [valid_row, valid_row]),
            ('missing_rank', [[self._valid_rank()], valid_row, valid_row]),
            ('none_scalar', None),
        )
        for label, bad_transport in bad_transports:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                bad_meta = self._ok_meta(t_bad)
                bad_meta['platform']['nvshmem_transport'] = bad_transport
                batch, batch_dir, raw_dir = self._write_bundle(
                    tmp, [t_good, t_bad], {t_good['id']: self._ok_meta(t_good), t_bad['id']: bad_meta},
                )
                with self.assertRaisesRegex(ValueError, 'missing NVSHMEM rank or repeat'):
                    facts.require_platform(batch, raw_dir)
                cli = self._run_cli(batch_dir, raw_dir)
                self.assertEqual(cli.returncode, 2)

    def test_runtime_error_after_nvshmem_init_or_malformed_still_fails(self):
        t_good = self._test_spec('d2/original/normal')
        t_err = self._test_spec('d1/original/one_node/normal')
        valid_row = [self._valid_rank(), self._valid_rank()]
        cases = (
            ('partial_rank_after_init', self._early_error_meta(t_err, transport=[[self._valid_rank()]])),
            ('one_valid_repeat_of_three', self._early_error_meta(t_err, transport=[valid_row])),
            ('repeat1_ok_repeat2_null', self._early_error_meta(
                t_err,
                transport=[valid_row, None],
                runs=[
                    {'status': 'ok', 'exit_code': 0, 'rank_status': ['ok', 'ok'], 'outputs': {}, 'wall_time_s': 1.0},
                    {'status': 'runtime_error', 'exit_code': 1, 'rank_status': ['runtime_error', 'runtime_error'],
                     'outputs': {}, 'wall_time_s': 1.0},
                ],
            )),
            ('outputs_recorded_in_run', self._early_error_meta(
                t_err,
                runs=[{'status': 'runtime_error', 'exit_code': 1, 'rank_status': ['runtime_error', 'runtime_error'],
                       'outputs': {'rank0/y': 'a' * 64}, 'wall_time_s': 1.0}],
            )),
            ('distinct_non_empty', self._early_error_meta(t_err, distinct={'rank0/y': {'a' * 64: 1}})),
            ('none_scalar_transport', self._early_error_meta(t_err, transport=None)),
            ('empty_transport_list', self._early_error_meta(t_err, transport=[])),
            ('two_null_repeats', self._early_error_meta(t_err, transport=[None, None])),
            ('timeout_with_null', self._early_error_meta(t_err, status='timeout')),
            ('compile_error_with_null', self._early_error_meta(t_err, status='compile_error')),
        )
        for label, bad_meta in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                batch, batch_dir, raw_dir = self._write_bundle(
                    tmp, [t_good, t_err], {t_good['id']: self._ok_meta(t_good), t_err['id']: bad_meta},
                )
                with self.assertRaisesRegex(ValueError, 'invalid platform record'):
                    facts.require_platform(batch, raw_dir)
                cli = self._run_cli(batch_dir, raw_dir)
                self.assertEqual(cli.returncode, 2)

    def test_early_runtime_error_still_requires_base_gpu_platform_facts(self):
        t_good = self._test_spec('d2/original/normal')
        t_err = self._test_spec('d1/original/one_node/normal', assumptions=['A8'])
        mutations = (
            ('missing_platform', lambda m: m.pop('platform'), 'platform'),
            ('platform_error_flag', lambda m: m.update(platform_error='probe failed'), 'inconsistent or missing'),
            ('missing_nvlink', lambda m: m['platform'].pop('nvlink'), 'nvlink'),
            ('asymmetric_nvlink', lambda m: m['platform']['nvlink'].update({'0->1': 0}), 'asymmetric NVLink'),
            ('missing_a8_link', lambda m: m['platform']['cudaDevP2PAttrNativeAtomicSupported'].pop('0->1'), r'A8.*0->1'),
            ('wrong_devices', lambda m: m['platform'].update(devices=[0]), 'participant list'),
        )
        for label, mutate, pattern in mutations:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                bad_meta = self._early_error_meta(t_err)
                mutate(bad_meta)
                batch, _, raw_dir = self._write_bundle(
                    tmp, [t_good, t_err], {t_good['id']: self._ok_meta(t_good), t_err['id']: bad_meta},
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    facts.require_platform(batch, raw_dir)

    def test_all_skipped_env_nvshmem_bundle_still_passes(self):
        t0 = self._test_spec('d1/original/one_node/normal')
        metas = {t0['id']: {'status': 'skipped_env', 'reasons': ['needs 2 nodes']}}
        with tempfile.TemporaryDirectory() as tmp:
            batch, batch_dir, raw_dir = self._write_bundle(tmp, [t0], metas)
            self.assertEqual(facts.require_platform(batch, raw_dir), {t0['id']: 'skipped'})
            self.assertEqual(self._run_cli(batch_dir, raw_dir).returncode, 0)

    def test_end_to_end_runner_mixed_early_runtime_error_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch_dir = root / 'request'
            raw_dir = root / 'raw'
            batch_dir.mkdir()
            tests = [
                self._test_spec('early_fail', repeats=3),
                self._test_spec('passes_ok', repeats=3),
            ]
            batch = {'protocol': 1, 'batch_id': 'e2e-early-err', 'mode': 'dist', 'tests': tests}
            (batch_dir / 'batch.json').write_text(json.dumps(batch))

            def fake_launcher(test, work):
                writes = []
                if test['id'] == 'early_fail':
                    for rank in range(test['ranks']):
                        writes.append(f'Path({str(work / "run" / f"rank{rank}.exit")!r}).write_text("1")')
                    writes.append('raise SystemExit(1)')
                else:
                    for rank in range(test['ranks']):
                        for name, content in [(f'rank{rank}.exit', '0'), (f'nvshmem-{rank}.log', trace(rank))]:
                            writes.append(f'Path({str(work / "run" / name)!r}).write_text({content!r})')
                return [sys.executable, '-c', 'from pathlib import Path\n' + '\n'.join(writes)]

            env = {'gpus': [{'sm': 90}, {'sm': 90}]}
            with mock.patch.dict(dist.LAUNCHERS, {'triton-dist': fake_launcher}), \
                    mock.patch.object(dist, 'launch_script', return_value='mock'), \
                    mock.patch.object(facts, '_runtime', return_value=FakeCuda()), \
                    mock.patch.object(facts, '_smi', side_effect=[INVENTORY, MATRIX]):
                self.assertEqual(run.run_batch(batch_dir, raw_dir, env=env, root=root), 0)

            early_meta = json.loads((raw_dir / 'early_fail/meta.json').read_text())
            self.assertEqual(early_meta['status'], 'runtime_error')
            self.assertEqual(early_meta['platform']['nvshmem_transport'], [None])
            self.assertEqual(len(early_meta['runs']), 1)

            result = facts.require_platform(batch, raw_dir)
            self.assertEqual(result, {'early_fail': 'runtime_error', 'passes_ok': 'ok'})
            cli = self._run_cli(batch_dir, raw_dir)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertIn('early_fail', cli.stderr)

    def _timeout_meta(self, test, *, runs, transport):
        ranks = test['ranks']
        return {
            'status': 'timeout',
            'ranks': ranks,
            'launcher': test['launcher'],
            'repeats': test['repeats'],
            'runs': runs,
            'distinct': {},
            'platform': self._base_platform(transport),
        }

    def test_timeout_after_nvshmem_init_validates_executed_repeats(self):
        t_ok = self._test_spec('tutorial01/fixed', repeats=5, assumptions=['A8'])
        t_to = self._test_spec('tutorial01/remove-wait', repeats=5, assumptions=['A8'])
        valid_row = [self._valid_rank(), self._valid_rank()]
        ok_run = {'status': 'ok', 'exit_code': 0, 'rank_status': ['ok', 'ok'], 'outputs': {}, 'wall_time_s': 17.0}
        to_run = {'status': 'timeout', 'exit_code': None, 'rank_status': [None, None], 'outputs': {}, 'wall_time_s': 898.8}
        cases = (
            ('first_repeat_timeout', [to_run], [valid_row]),
            ('second_repeat_timeout', [ok_run, to_run], [valid_row, valid_row]),
            ('deadline_between_repeats', [ok_run, ok_run], [valid_row, valid_row]),
        )
        for label, runs_list, transport in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                metas = {
                    t_ok['id']: self._ok_meta(t_ok),
                    t_to['id']: self._timeout_meta(t_to, runs=runs_list, transport=transport),
                }
                batch, batch_dir, raw_dir = self._write_bundle(tmp, [t_ok, t_to], metas)
                result = facts.require_platform(batch, raw_dir)
                self.assertEqual(result, {t_ok['id']: 'ok', t_to['id']: 'timeout'})
                cli = self._run_cli(batch_dir, raw_dir)
                self.assertEqual(cli.returncode, 0, cli.stderr)
                self.assertIn(t_to['id'], cli.stderr)
                self.assertNotIn(t_ok['id'], cli.stderr)

    def test_timeout_nvshmem_mismatched_or_invalid_records_still_fail(self):
        t_ok = self._test_spec('tutorial01/fixed', repeats=5, assumptions=['A8'])
        t_to = self._test_spec('tutorial01/remove-wait', repeats=5, assumptions=['A8'])
        valid_row = [self._valid_rank(), self._valid_rank()]
        ok_run = {'status': 'ok', 'exit_code': 0, 'rank_status': ['ok', 'ok'], 'outputs': {}, 'wall_time_s': 17.0}
        to_run = {'status': 'timeout', 'exit_code': None, 'rank_status': [None, None], 'outputs': {}, 'wall_time_s': 898.8}
        err_run = {'status': 'runtime_error', 'exit_code': 1, 'rank_status': ['runtime_error', 'runtime_error'],
                   'outputs': {}, 'wall_time_s': 1.0}
        cases = (
            ('zero_transport_rows', [to_run], []),
            ('null_transport_row', [to_run], [None]),
            ('extra_transport_row', [to_run], [valid_row, valid_row]),
            ('missing_executed_transport_row', [ok_run, to_run], [valid_row]),
            ('missing_rank_in_executed_row', [to_run], [[self._valid_rank()]]),
            ('empty_runs_list', [], [valid_row]),
            ('runtime_error_run_with_timeout_status', [err_run], [valid_row]),
        )
        for label, runs_list, transport in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                metas = {
                    t_ok['id']: self._ok_meta(t_ok),
                    t_to['id']: self._timeout_meta(t_to, runs=runs_list, transport=transport),
                }
                batch, batch_dir, raw_dir = self._write_bundle(tmp, [t_ok, t_to], metas)
                with self.assertRaisesRegex(ValueError, 'invalid platform record'):
                    facts.require_platform(batch, raw_dir)
                cli = self._run_cli(batch_dir, raw_dir)
                self.assertEqual(cli.returncode, 2)

    def test_timeout_with_full_repeats_transport_remains_accepted(self):
        t_ok = self._test_spec('tutorial01/fixed', repeats=5, assumptions=['A8'])
        t_to = self._test_spec('tutorial01/remove-wait', repeats=5, assumptions=['A8'])
        valid_row = [self._valid_rank(), self._valid_rank()]
        ok_run = {'status': 'ok', 'exit_code': 0, 'rank_status': ['ok', 'ok'], 'outputs': {}, 'wall_time_s': 17.0}
        to_run = {'status': 'timeout', 'exit_code': None, 'rank_status': [None, None], 'outputs': {}, 'wall_time_s': 898.8}
        for label, runs_list in (('all_five_ok_runs', [ok_run] * 5), ('single_timeout_run', [to_run])):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                metas = {
                    t_ok['id']: self._ok_meta(t_ok),
                    t_to['id']: self._timeout_meta(t_to, runs=runs_list, transport=[valid_row] * 5),
                }
                batch, batch_dir, raw_dir = self._write_bundle(tmp, [t_ok, t_to], metas)
                result = facts.require_platform(batch, raw_dir)
                self.assertEqual(result, {t_ok['id']: 'ok', t_to['id']: 'ok'})
                cli = self._run_cli(batch_dir, raw_dir)
                self.assertEqual(cli.returncode, 0, cli.stderr)
