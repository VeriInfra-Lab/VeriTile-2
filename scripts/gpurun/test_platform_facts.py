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
