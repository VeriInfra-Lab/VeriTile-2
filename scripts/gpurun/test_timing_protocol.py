"""Validation and mock-frontend self-check for the V4.2 timing protocol (#262).

Covers:
1. Schema and protocol-parameter validation of
   `experiments/interp_gpu/batches/timing-smoke-001/batch.json` through
   `gpurun.run.load_batch`.
2. Dispatch verification of `bench/examples/SoftmaxStable/launch.py` against
   a lightweight stub `SoftmaxStable` module (no GPU or torch required).
3. End-to-end `frontend: "mock"` self-check with the agreed V4.2 parameters
   (`warmup = 10`, `repeats = 51`), verifying bundle structure, sample counts,
   exact observed medians, absence of output tensors, and absence of GPU-side
   speedup or PASS/FAIL fields.
"""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run, timing
from interp import gen_inputs

BATCH_DIR = ROOT / 'experiments/interp_gpu/batches/timing-smoke-001'
LAUNCH_FILE = ROOT / 'bench/examples/SoftmaxStable/launch.py'
KERNEL_FILE = ROOT / 'bench/examples/SoftmaxStable/SoftmaxStable.py'

MOCK_SOFTMAX_HARNESS = '''
def naive_softmax(inputs, outputs, launch):
    assert 'xReg' in inputs and 'yReg' in outputs
    assert launch['B'] == 16 and launch['grid'] == [4]


def stable_softmax(inputs, outputs, launch):
    assert 'xReg' in inputs and 'yReg' in outputs
    assert launch['B'] == 16 and launch['grid'] == [4]
'''


class _FakeTensor:
    def __init__(self, shape, contiguous=True):
        self.shape = tuple(shape)
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous


class _FakeKernel:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def __getitem__(self, grid):
        def launcher(*args, **kwargs):
            self.calls.append((self.name, grid, args, kwargs))
        return launcher


class TimingProtocolSelfCheck(unittest.TestCase):
    def test_timing_smoke_001_matches_agreed_protocol(self):
        batch = run.load_batch(BATCH_DIR)
        self.assertEqual(batch['protocol'], 1)
        self.assertEqual(batch['batch_id'], 'timing-smoke-001')
        self.assertEqual(batch['mode'], 'timing')
        self.assertIsNone(batch['supersedes'])
        self.assertEqual(batch['requires'], {'sm': 90, 'gpus': 1, 'env': 'triton'})
        self.assertEqual(batch['timeout_s'], 600)
        self.assertEqual(len(batch['tests']), 1)

        test = batch['tests'][0]
        self.assertEqual(test['id'], 'triton/softmax_stable/4096x1024')
        self.assertEqual(test['frontend'], 'triton')
        self.assertEqual(test['warmup'], 10)
        self.assertEqual(test['repeats'], 51)
        self.assertEqual(test['pair'], {
            'original': 'bench/examples/SoftmaxStable/launch.py::naive_softmax',
            'candidate': 'bench/examples/SoftmaxStable/launch.py::stable_softmax',
        })
        self.assertEqual(test['launch'], {'grid': [4096], 'B': 1024, 'num_warps': 4})

        self.assertEqual(len(test['inputs']), 1)
        inp = test['inputs'][0]
        self.assertEqual(inp['name'], 'xReg')
        self.assertEqual(inp['dtype'], 'fp32')
        self.assertEqual(inp['shape'], [4096, 1024])
        self.assertEqual(inp['gen'], {'class': 'normal', 'seed': 4201})
        self.assertEqual(len(inp['sha256']), 64)
        self.assertEqual(int(inp['sha256'], 16) >= 0, True)

        self.assertEqual(len(test['outputs']), 1)
        out = test['outputs'][0]
        self.assertEqual(out['name'], 'yReg')
        self.assertEqual(out['dtype'], 'bf16')
        self.assertEqual(out['shape'], [4096, 1024])
        self.assertEqual(out['sentinel'], '0x7fcd')

        # Pair entry files and top-level kernel definitions must exist in the repo.
        launch_defs = {
            node.name for node in ast.parse(LAUNCH_FILE.read_text()).body
            if isinstance(node, ast.FunctionDef)
        }
        kernel_defs = {
            node.name for node in ast.parse(KERNEL_FILE.read_text()).body
            if isinstance(node, ast.FunctionDef)
        }
        for name in ('naive_softmax', 'stable_softmax'):
            self.assertIn(name, launch_defs)
            self.assertIn(name, kernel_defs)

    def test_launch_harness_dispatches_both_softmax_kernels(self):
        spec = importlib.util.spec_from_file_location('test_softmax_launch', LAUNCH_FILE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        calls = []
        fake_kernels = types.SimpleNamespace(
            naive_softmax=_FakeKernel('naive_softmax', calls),
            stable_softmax=_FakeKernel('stable_softmax', calls),
        )
        x = _FakeTensor((4096, 1024))
        y = _FakeTensor((4096, 1024))
        launch = {'grid': [4096], 'B': 1024, 'num_warps': 4}

        with mock.patch.object(mod, '_load_kernels', return_value=fake_kernels):
            mod.naive_softmax({'xReg': x}, {'yReg': y}, launch)
            mod.stable_softmax({'xReg': x}, {'yReg': y}, launch)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], 'naive_softmax')
        self.assertEqual(calls[1][0], 'stable_softmax')
        for _, grid, args, kwargs in calls:
            self.assertEqual(grid, (4096,))
            self.assertEqual(args, (x, y))
            self.assertEqual(kwargs, {'B': 1024, 'num_warps': 4})

        # Shape mismatch must be rejected before launching.
        bad_x = _FakeTensor((2048, 1024))
        with mock.patch.object(mod, '_load_kernels', return_value=fake_kernels):
            with self.assertRaises(ValueError):
                mod.naive_softmax({'xReg': bad_x}, {'yReg': y}, launch)

    def test_mock_frontend_self_check_with_agreed_warmup_and_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            root.mkdir()
            (root / 'mock_softmax.py').write_text(MOCK_SOFTMAX_HARNESS)
            batch_dir = root / 'timing-self-check'
            batch_dir.mkdir()
            out_dir = Path(tmp) / 'result'

            x = gen_inputs.generate('fp32', [4, 16], {'class': 'normal', 'seed': 4201})
            test_id = 'mock/softmax_stable/4x16'
            batch = {
                'protocol': 1,
                'batch_id': 'timing-self-check-001',
                'mode': 'timing',
                'supersedes': None,
                'requires': {},
                'timeout_s': 60,
                'tests': [
                    {
                        'id': test_id,
                        'frontend': 'mock',
                        'pair': {
                            'original': 'mock_softmax.py::naive_softmax',
                            'candidate': 'mock_softmax.py::stable_softmax',
                        },
                        'warmup': 10,
                        'repeats': 51,
                        'launch': {'grid': [4], 'B': 16, 'num_warps': 4},
                        'inputs': [
                            {
                                'name': 'xReg',
                                'dtype': 'fp32',
                                'shape': [4, 16],
                                'gen': {'class': 'normal', 'seed': 4201},
                                'sha256': x.sha256(),
                            }
                        ],
                        'outputs': [
                            {
                                'name': 'yReg',
                                'dtype': 'bf16',
                                'shape': [4, 16],
                                'sentinel': '0x7fcd',
                            }
                        ],
                    }
                ],
            }
            (batch_dir / 'batch.json').write_text(json.dumps(batch))

            code = run.run_batch(batch_dir, out_dir, env={'gpus': [], 'versions': {}}, root=root)
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / 'DONE').exists())

            manifest = json.loads((out_dir / 'manifest.json').read_text())
            self.assertEqual(manifest['mode'], 'timing')
            self.assertEqual(manifest['tests'], {test_id: 'ok'})

            meta_path = out_dir / test_id / 'meta.json'
            meta = json.loads(meta_path.read_text())
            self.assertEqual(meta['status'], 'ok')
            self.assertEqual(meta['warmup'], 10)
            self.assertEqual(meta['repeats'], 51)
            self.assertEqual(meta['order'], ['original', 'candidate'])
            self.assertEqual(meta['environment'], '../../../env.json')
            self.assertEqual(meta['outputs'], {})
            self.assertIsNone(meta['active'])
            self.assertEqual(list((out_dir / test_id).rglob('*.tensor')), [])

            for name in ('original', 'candidate'):
                rec = meta['timing'][name]
                self.assertEqual(len(rec['warmup_wall_times_s']), 10)
                self.assertEqual(len(rec['wall_times_s']), 51)
                self.assertIsInstance(rec['median_s'], float)
                self.assertEqual(rec['median_s'], sorted(rec['wall_times_s'])[25])

            # GPU result bundle must never contain speedup or PASS/FAIL judgments.
            raw = meta_path.read_text() + (out_dir / 'manifest.json').read_text()
            for forbidden in ('PASS', 'FAIL', 'speedup', 'verdict'):
                self.assertNotIn(forbidden, raw)

    def test_mock_child_exact_odd_median_51_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            root.mkdir()
            (root / 'mock_softmax.py').write_text(MOCK_SOFTMAX_HARNESS)
            work = root / 'work'
            work.mkdir()

            x = gen_inputs.generate('fp32', [4, 16], {'class': 'normal', 'seed': 4201})
            test = {
                'id': 'mock/softmax_stable/4x16',
                'frontend': 'mock',
                'pair': {
                    'original': 'mock_softmax.py::naive_softmax',
                    'candidate': 'mock_softmax.py::stable_softmax',
                },
                'warmup': 10,
                'repeats': 51,
                'launch': {'grid': [4], 'B': 16, 'num_warps': 4},
                'inputs': [
                    {
                        'name': 'xReg',
                        'dtype': 'fp32',
                        'shape': [4, 16],
                        'gen': {'class': 'normal', 'seed': 4201},
                        'sha256': x.sha256(),
                    }
                ],
                'outputs': [
                    {
                        'name': 'yReg',
                        'dtype': 'bf16',
                        'shape': [4, 16],
                        'sentinel': '0x7fcd',
                    }
                ],
            }
            run.write_inputs(test, work)
            (work / 'spec.json').write_text(json.dumps({'test': test, 'root': str(root)}))

            # Warmups are large (1000/2000) to confirm they never enter the median.
            durations = []
            for _ in range(10):
                durations.extend((1000.0, 2000.0))
            for i in range(51):
                durations.extend((float(i + 1), float(2 * (i + 1))))

            clock_values = []
            now = 0.0
            for d in durations:
                clock_values.extend((now, now + d))
                now += d

            with mock.patch.object(timing.time, 'perf_counter', side_effect=clock_values):
                timing.child(work)

            result = json.loads((work / 'timing.json').read_text())
            self.assertEqual(len(result['timing']['original']['warmup_wall_times_s']), 10)
            self.assertEqual(len(result['timing']['candidate']['warmup_wall_times_s']), 10)
            self.assertEqual(result['timing']['original']['median_s'], 26.0)
            self.assertEqual(result['timing']['candidate']['median_s'], 52.0)


if __name__ == '__main__':
    unittest.main()
