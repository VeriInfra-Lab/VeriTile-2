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
