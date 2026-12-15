"""CPU-only checks of the FP-15 request, launch operands and judge."""
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from gpurun.run import load_entry
from interp.tensorfile import Tensor
import subnormal


def words(values, cols):
    data = b''.join(struct.pack('<f', val) * cols for val in values)
    return Tensor('int32', (16, cols) if cols > 1 else (16,), data)


def replace_row(outputs, name, row, word):
    t = outputs[name]
    cols = len(t.data) // (4 * 16)
    data = bytearray(t.data)
    for i in (row, row + 8):
        data[4 * cols * i:4 * cols * (i + 1)] = struct.pack('<I', word) * cols
    return dict(outputs, **{name: Tensor(t.dtype, t.shape, bytes(data))})


class SubnormalTests(unittest.TestCase):
    def setUp(self):
        # Exercise the entry as loaded by gpurun. Substitute only the GPU
        # boundary and calculate the finite results in host arithmetic.
        self.spec = json.loads(json.dumps(subnormal.test()))
        entry = load_entry(self.spec['entry'], Path(__file__).resolve().parents[4])
        self.assertEqual(self.spec['inputs'], [])
        self.assertEqual(self.spec['reference'], {'kind': 'none'})
        self.assertEqual(self.spec['repeats'], 1)
        out = {s['name']: SimpleNamespace(device='gpu') for s in self.spec['outputs']}

        def tensor(data, dtype, device):
            self.assertEqual((dtype, device), ('int32', 'gpu'))
            def view(fmt):
                self.assertEqual(fmt, 'float32')
                return [struct.unpack('<f', struct.pack('<i', x))[0] for x in data]
            return SimpleNamespace(view=view)

        def execute(x, y, u, v, e, a, b, *buffers, **options):
            self.assertEqual(buffers, tuple(out.values()))
            self.assertEqual(options, {'num_warps': 4, 'num_stages': 2})
            self.assertEqual(u[2], 2.0 ** -127)
            self.assertEqual(u[5], 2.0 ** -149)
            self.assertEqual(e[3], -88)
            for i in range(16):
                self.assertEqual(a[16*i:16*i+16], [u[i] if j == i else 0 for j in range(16)])
                self.assertEqual(b[16*i:16*i+16], [v[i]] * 16)
            mul = [p * q for p, q in zip(u, v)]
            self.outputs = {'add': words([p + q for p, q in zip(x, y)], 1),
                            'mul': words(mul, 1), 'exp': words(map(math.exp, e), 1),
                            'dot_default': words(mul, 16), 'dot_ieee': words(mul, 16)}
            meta = SimpleNamespace(enable_fp_fusion=True, default_dot_input_precision='tf32', **options)
            return SimpleNamespace(metadata=meta)

        torch = SimpleNamespace(tensor=tensor, int32='int32', float32='float32')
        triton = SimpleNamespace(jit=lambda fn: {(1,): execute}, language=object())
        log = io.StringIO()
        with patch.dict(os.environ, TRITON_F32_DEFAULT=''), patch.dict(sys.modules, {'triton': triton, 'triton.language': triton.language, 'torch': torch}), \
                redirect_stdout(log):
            entry({}, out, self.spec['launch'])
        meta = json.loads(log.getvalue().removeprefix('FP_CONTROL '))
        self.assertEqual(meta['default_dot_input_precision'], 'tf32')

    def test_gradual_and_rounding(self):
        report = json.loads(json.dumps(subnormal.classify(self.outputs)))
        for op in self.outputs:
            self.assertEqual(report[op]['result'], 'subnormal')
            if op == 'exp':
                self.assertEqual(report[op]['input'], 'indistinguishable_after_rounding')
            else:
                self.assertEqual(report[op]['input'], dict(left='preserved', right='preserved'))
        rounded = replace_row(self.outputs, 'dot_default', 5, 0)
        rounded = replace_row(rounded, 'dot_default', 7, 0x3f800000)
        dot = subnormal.classify(rounded)['dot_default']
        self.assertEqual(dot['input']['left'], 'preserved')
        self.assertEqual(dot['smallest_input_times_2^24'], 'zero')
        self.assertEqual(dot['one_plus_ulp_times_one'], 'rounded_to_one')

    def test_isolated_input_and_result_loss(self):
        for op in self.outputs:
            out = replace_row(self.outputs, op, 3, 0)
            self.assertEqual(subnormal.classify(out)[op]['result'], 'zero')
            if op != 'exp':
                out = replace_row(self.outputs, op, 2, 0x00800000 if op == 'add' else 0)
                data = subnormal.classify(out)[op]
                self.assertEqual(data['input'], dict(left='consistent_with_flush', right='preserved'))
                self.assertEqual(data['result'], 'subnormal')
            other = replace_row(self.outputs, op, 3, 0x3f800000)
            self.assertEqual(subnormal.classify(other)[op]['result'], 'unexpected')

    def test_corrupt_controls_rejected(self):
        for op in self.outputs:
            for row in (0, 1, 6):
                with self.subTest(op=op, row=row), self.assertRaises(ValueError):
                    subnormal.classify(replace_row(self.outputs, op, row, 0x3f400001))

    def test_corrupt_replica_and_shape_rejected(self):
        t = self.outputs['dot_ieee']
        for bad in (Tensor(t.dtype, (256,), t.data), Tensor('fp32', t.shape, t.data),
                    Tensor(t.dtype, t.shape, t.data[:-1] + b'\xff')):
            with self.assertRaises(ValueError):
                subnormal.classify(dict(self.outputs, dot_ieee=bad))
        with self.assertRaises(ValueError):
            subnormal.classify({})


if __name__ == '__main__':
    unittest.main()
