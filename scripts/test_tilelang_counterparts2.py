"""#2687 matched batch 2: compare the source texts in the Lean client with the pinned TileLang bodies."""
import ast
import hashlib
import re
import unittest

from scripts import transcribe_tilelang_roots as transcriber

LEAN = 'tests/lean/tilelang/PinnedCounterparts2.lean'
# Outside tilelang_roots: these refused texts are not users of the Persistent or use_swizzle placement models.
FIXTURES = transcriber.ROOT / 'scripts/fixtures/tilelang_counterparts'
PIN = transcriber.PIN
# name in the Lean client: (fixture, pinned path, Git blob, function, line of its decorator)
PINNED = {
    'softmax': ('online_softmax.py.txt', 'examples/online_softmax/online_softmax.py',
                '805a8f59cef5d367841cf811be5afe39dc36149a', 'softmax_kernel', 7),
    'persistent': ('example_gemm_persistent.py.txt', 'examples/gemm/example_gemm_persistent.py',
                   '19ecd093328c438be5819e3b833c0627c0080313', 'matmul_persistent', 35),
    'conv': ('example_convolution.py.txt', 'examples/convolution/example_convolution.py',
             '3ace19495d8786d7b083e380746459e140fb9db1', 'convolution', 19),
    'streamk': ('example_tilelang_gemm_streamk.py.txt',
                'examples/gemm_streamk/example_tilelang_gemm_streamk.py',
                '11822fda3b4a2fd850f656ffc08983f46a561921', 'tl_matmul_streamk', 57),
    'reduce': ('test_tilelang_language_reduce.py.txt',
               'testing/python/language/test_tilelang_language_reduce.py',
               'f60f12dae7e54ba91b824543e67bd43ec6d5401e', 'kernel', 479),
}
# The max specialization of the reduction test with batch 1 (the helper passes no keywords).
REDUCE_CALL = ('_reduce_op(T, op, src, dst, dim=1, batch=batch)', 'T.reduce_max(src, dst, dim=1)')
SM_NUM = ('sm_num = driver.get_num_sms()', 'sm_num = T.const("sm_num")')
AND_IF = [('if bx * block_M < M and by * block_N < N: {', 'if bx * block_M < M: {\n            if by * block_N < N: {'),
          ('T.copy(C_shared, C[bx * block_M, by * block_N])\n          }\n        }',
           'T.copy(C_shared, C[bx * block_M, by * block_N])\n            }\n          }\n        }')]
IM2COL = ('T.im2col(data, data_shared, by, k_iter, KH, S, D, P)',
          'T.copy(data[by * block_M, k_iter * block_K], data_shared)')
VIEWS = [('      kernel_flat = T.Tensor((KH * KW * C, F), dtype, kernel.data);\n', ''),
         ('      out_flat = T.Tensor((N * OH * OW, F), dtype, out.data);\n', ''),
         ('kernel_flat[', 'kernel['), ('out_flat[', 'out[')]
OUT_IDX = ('out_idx=-1', 'out_idx=[1]')
KERNEL_AS = ('with T.Kernel(1, threads=threads): {', 'with T.Kernel(1, threads=threads) as bx: {')
DISABLE_TMA = (', disable_tma=src_scope == "shared"', '')
# Each derived text in the Lean client: (its base, the replacements, its form).
DERIVED = {
    'softmaxControl': ('softmaxPinned', [('dtype: T.dtype=T.float16', 'dtype=T.float16')], 'Program'),
    'persistentConst': ('persistentPinned', [SM_NUM], 'String'),
    'persistentControl': ('persistentPinned', [SM_NUM, *AND_IF], 'Program'),
    'convNoIm2col': ('convPinned', [IM2COL], 'Program'),
    'convNoViews': ('convPinned', VIEWS, 'Program'),
    'convControl': ('convPinned', [IM2COL, *VIEWS], 'Program'),
    'streamkScale': ('streamkPinned', [('tilelang {', 'tilescale {')], 'String'),
    'reduceOutIdx': ('reducePinned', [OUT_IDX], 'String'),
    'reduceKernelAs': ('reducePinned', [OUT_IDX, KERNEL_AS], 'Program'),
    'reduceControl': ('reducePinned', [OUT_IDX, KERNEL_AS, DISABLE_TMA], 'Program'),
}


def blob(path, expected):
    data = (FIXTURES / path).read_bytes()
    digest = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    if digest != expected:
        raise AssertionError(f'{path}: expected Git blob {expected}, got {digest}')
    return data


def pinned_function(name):
    fixture, _, expected, function, line = PINNED[name]
    tree = ast.parse(blob(fixture, expected))
    found = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == function
             and f.decorator_list and f.decorator_list[0].lineno == line]
    if len(found) != 1:
        raise AssertionError(f'{fixture}: expected one {function} decorated at line {line}')
    return tree, found[0]


class PinnedCounterparts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (transcriber.ROOT / LEAN).read_text()

    def quoted(self, name):
        """A source string `r#"..."#` or a quoted Program, exactly as written in the Lean client."""
        strings = re.findall(rf'^def {name} : String := r#"(.*?)"#$', self.text, re.M | re.S)
        programs = re.findall(rf'^def {name} : Program := (tilelang \{{\n.*?\n\}})$', self.text, re.M | re.S)
        self.assertEqual(len(strings) + len(programs), 1, name)
        return (strings or programs)[0], 'String' if strings else 'Program'

    def test_header_cites_the_spans(self):
        sites = []
        for name, (fixture, path, _, _, line) in PINNED.items():
            _, function = pinned_function(name)
            span = f'{line}-{function.end_lineno}'
            if name == 'reduce':
                tree, _ = pinned_function(name)
                helper, = (f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == '_reduce_op')
                span = f'{helper.lineno}-{helper.end_lineno},{span}'
            sites.append(f'tile-ai/tilelang@{PIN} {path}:{span}')
        self.assertEqual(self.text.splitlines()[0], '-- Source: ' + '; '.join(sites))

    def test_pinned_bodies(self):
        for name in PINNED:
            with self.subTest(name=name):
                tree, function = pinned_function(name)
                # The parser refuses every pinned text except the convolution, which it admits as a Program.
                text, form = self.quoted(name + 'Pinned')
                self.assertEqual(form, 'Program' if name == 'conv' else 'String')
                expected = ast.unparse(function)
                if name == 'reduce':
                    self.assertEqual(expected.count(REDUCE_CALL[0]), 1)
                    expected = expected.replace(*REDUCE_CALL)
                got = ast.parse(transcriber.as_python(text)).body[0]
                self.assertEqual(ast.dump(got), ast.dump(ast.parse(expected).body[0]))

    def test_reduce_specialization(self):
        tree, _ = pinned_function('reduce')
        helper, = (f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == '_reduce_op')
        self.assertEqual(ast.unparse(helper.body[0]), "kwargs = {} if batch == 1 else {'batch': batch}")
        branch = helper.body[1].orelse[0]
        self.assertEqual(ast.unparse(branch.test), "op == 'max'")
        self.assertEqual(ast.unparse(branch.body), 'T.reduce_max(src, dst, dim=dim, **kwargs)')
        cases, = (s.value for s in tree.body if isinstance(s, ast.Assign)
                  and ast.unparse(s.targets[0]) == 'REDUCE_CASES')
        rows = [ast.unparse(c) for c in cases.elts]
        self.assertTrue(any(r.startswith("('max',") and r.endswith(', 1)') for r in rows))

    def test_derived_texts_change_only_the_named_constructs(self):
        for name, (base, pairs, form) in DERIVED.items():
            with self.subTest(name=name):
                text, actual = self.quoted(name)
                self.assertEqual(actual, form)
                expected, _ = self.quoted(base)
                for old, new in pairs:
                    self.assertEqual(expected.count(old), 1, old)
                    expected = expected.replace(old, new)
                self.assertEqual(text, expected)


if __name__ == '__main__':
    unittest.main()
