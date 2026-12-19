"""CPU-only protocol fixtures for V3.3. No GPU evidence is produced."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from gpurun import run
from interp import tensorfile

SOURCE = 'bench/equiv/gemm_split_k/'
REQUEST = ROOT / 'experiments/interp_gpu/batches/v3-split-k-001'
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
                path = side + '/C.tensor'
                (case / side).mkdir(exist_ok=True)
                tensor = run.load_entry(SOURCE + 'judge.py::matrix', ROOT)(test)
                if mutate:
                    tensor = tensorfile.Tensor(tensor.dtype, tensor.shape, bytes(len(tensor.data)))
                meta['outputs'][path] = tensorfile.write(case / path, tensor)
            (case / 'meta.json').write_text(json.dumps(meta))

    def test_result(self):
        self.assertEqual(run.load_entry(SOURCE + 'judge.py::verify', ROOT)(), self.batch)
        self.assertEqual([(t['launch']['M'], t['launch']['N']) for t in self.tests],
                         [(1, 1), (3, 5), (32, 17)])
        self.emit()
        self.assertTrue(self.check(self.batch, self.bundle, COMMIT)['passed'])
        with self.assertRaises(ValueError):
            self.check(self.batch, self.bundle, 'b' * 40)
        # A shared error is invisible to a peer-only comparison.
        self.emit(True)
        self.assertFalse(self.check(self.batch, self.bundle, COMMIT)['passed'])

    def test_binding(self):
        from unittest.mock import MagicMock, patch
        for test in self.tests:
            for side, name in [('original', 'gemmKernel'), ('candidate', 'splitKernel')]:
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
                        return t
                    inputs = {s['name']: buffer(s) for s in test['inputs']}
                    out = buffer(test['outputs'][0])
                    execute(inputs, {'C': out}, test['launch'])
                    kernel = kernels[name]
                    m, n = test['launch']['M'], test['launch']['N']
                    out.zero_.assert_called_once_with()
                    kernel.__getitem__.assert_called_once_with((m*n, 1 if side == 'original' else 2))
                    kernel.__getitem__.return_value.assert_called_once_with(
                        inputs['A'], inputs['B'], out, n, num_warps=1, enable_fp_fusion=False)
