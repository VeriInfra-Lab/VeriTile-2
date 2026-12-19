"""CPU-only protocol fixtures for V3.2. No GPU evidence is produced."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import run
from interp import tensorfile

SOURCE = 'bench/equiv/layernorm_fusion/'
REQUEST = ROOT / 'experiments/interp_gpu/batches/v3-layernorm-001'
COMMIT = 'a' * 40


class Agreement(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.bundle = root = Path(temporary.name)
        self.batch = run.load_batch(REQUEST)
        self.check = run.load_entry(SOURCE + 'judge.py::judge', ROOT)
        self.tests = self.batch['tests']
        (root / 'DONE').touch()
        (root / 'env.json').write_text(json.dumps(dict(gpus=[dict(name='H800', sm=90)])))
        manifest = dict(protocol=1, mode='agree', batch_id=REQUEST.name, request_commit=COMMIT,
                        tests={t['id']: 'ok' for t in self.tests}, env_mismatch=[], limits_exceeded=False)
        (root / 'manifest.json').write_text(json.dumps(manifest))

    def emit(self, mutate=False):
        for test in self.tests:
            case = self.bundle / test['id']
            case.mkdir(parents=True, exist_ok=True)
            meta = dict(status='ok', inputs=run.write_inputs(test, case), outputs={},
                        platform=dict(devices=[0], nvlink={}, nvshmem_transport=None,
                                      cudaDevP2PAttrNativeAtomicSupported={}))
            for side in ('original', 'candidate'):
                path = side + '/y.tensor'
                (case / side).mkdir(exist_ok=True)
                data = bytearray.fromhex('0040 e040 1041 8040 4040 1041')
                if mutate is not False:
                    data[mutate] ^= 1
                tensor = tensorfile.Tensor('bf16', (6,), bytes(data))
                meta['outputs'][path] = tensorfile.write(case / path, tensor)
            (case / 'meta.json').write_text(json.dumps(meta))

    def test_result(self):
        self.assertEqual(run.load_entry(SOURCE + 'judge.py::verify', ROOT)(), self.tests[0])
        self.emit()
        self.assertTrue(self.check(self.bundle, COMMIT)['passed'])
        with self.assertRaises(ValueError):
            self.check(self.bundle, 'b' * 40)
        # A shared error is invisible to a peer-only comparison.
        for index in range(0, 12, 2):
            self.emit(index)
            self.assertFalse(self.check(self.bundle, COMMIT)['passed'])

    def test_padding_sentinel(self):
        from unittest.mock import patch
        self.tests[0]['outputs'][0]['sentinel'] = '0x0000'
        with patch.object(run, 'load_batch', return_value=self.batch):
            verify = run.load_entry(SOURCE + 'judge.py::verify', ROOT)
            with self.assertRaisesRegex(ValueError, 'output'):
                verify()

    def test_binding(self):
        from unittest.mock import MagicMock, patch
        for test in self.tests:
            for side, name in [('original', 'twoPassLayerNormKernel'), ('candidate', 'fusedLayerNormKernel')]:
                with self.subTest(side=side), patch.dict(sys.modules, {'triton': MagicMock(),
                                                                      'triton.language': MagicMock()}):
                    triton = sys.modules['triton']
                    kernels = {}
                    def jit(fn):
                        kernels[fn.__name__] = MagicMock()
                        return kernels[fn.__name__]
                    triton.jit.side_effect = jit
                    execute = run.load_entry(test['pair'][side], ROOT)
                    def buffer(spec):
                        t = MagicMock(shape=tuple(spec['shape']))
                        t.is_contiguous.return_value = True
                        t.float.return_value = t
                        return t
                    inputs = {s['name']: buffer(s) for s in test['inputs']}
                    out = buffer(test['outputs'][0])
                    execute(inputs, {'y': out}, test['launch'])
                    kernel = kernels[name]
                    for t in inputs.values():
                        t.float.assert_called_once_with()
                    kernel.__getitem__.assert_called_once_with((2,))
                    kernel.__getitem__.return_value.assert_called_once_with(
                        inputs['x'], inputs['gamma'], inputs['beta'], out, 2, 3, 3.0,
                        num_warps=1, enable_fp_fusion=False)
