"""#2687 matched batch 4: compare the source texts in the Lean client with the pinned TileLang bodies."""
import ast
import hashlib
import re
import unittest

from scripts import transcribe_tilelang_roots as transcriber

LEAN = 'tests/lean/counterparts/TileLangBatch4.lean'
# Outside tilelang_roots: the linear attention files call T.use_swizzle, and these refused
# texts are not users of the placement models that scan that directory.
FIXTURES = transcriber.ROOT / 'scripts/fixtures/tilelang_batch4'
PIN = transcriber.PIN
# name in the Lean client: (fixture, pinned path, Git blob, function, line of its def)
PINNED = {
    'vs': ('example_vertical_slash_sparse_attn.py.txt',
           'examples/minference/example_vertical_slash_sparse_attn.py',
           '079f881791b5e124072806ab28688998a59e15d3', '_tl_vs_sparse_flashattn', 75),
    'linFwd': ('example_linear_attn_fwd.py.txt', 'examples/linear_attention/example_linear_attn_fwd.py',
               'fd64882d48091864984189c4bec9664ede5d35b3', 'tl_fused_chunk_fwd_kernel', 16),
    'linBwd': ('example_linear_attn_bwd.py.txt', 'examples/linear_attention/example_linear_attn_bwd.py',
               'e15c263060e6c44f99a89b815756fc980970c2c9', 'tl_fused_chunk_bwd_kernel', 13),
    'silu': ('kernel_zoo.py.txt', 'benchmark/compile_speed/kernel_zoo.py',
             'd11684465e24990af799a39e5d9f9486aabb9515', 'silu_gate', 134),
}

VS_HEADERS = (
    ('@T.macro def Prefetch(K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), '
     'K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), '
     'V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, '
     'column_index: T.SharedBuffer([vertical_size_round], int_dtype), column_count: T.int32, '
     'k: T.int32, bz: T.int32, by: T.int32): {',
     '@T.macro def Prefetch(K, V, K_shared, V_shared, stage, column_index, column_count, k, bz, by): {'),
    ('@T.macro def Compute(acc_s: T.FragmentBuffer([block_M, block_N], accum_dtype), '
     'acc_s_cast: T.FragmentBuffer([block_M, block_N], dtype), '
     'acc_o: T.FragmentBuffer([block_M, dim], accum_dtype), '
     'scores_max: T.FragmentBuffer([block_M], accum_dtype), '
     'scores_max_prev: T.FragmentBuffer([block_M], accum_dtype), k: T.int32, column_count: T.int32, '
     'Q_shared: T.SharedBuffer([block_M, dim], dtype), '
     'K_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), '
     'V_shared: T.SharedBuffer([num_stages, block_N, dim], dtype), stage: T.int32, '
     'scores_scale: T.FragmentBuffer([block_M], accum_dtype), '
     'scores_sum: T.FragmentBuffer([block_M], accum_dtype), '
     'logsum: T.FragmentBuffer([block_M], accum_dtype), count: T.int32): {',
     '@T.macro def Compute(acc_s, acc_s_cast, acc_o, scores_max, scores_max_prev, k, column_count, '
     'Q_shared, K_shared, V_shared, stage, scores_scale, scores_sum, logsum, count): {'),
)
LIN_STEPS = [
    ('NoAnnot', [('dtype: T.dtype=T.float16, scale: float=None', 'dtype=T.float16, scale=None', 1)]),
    ('NoNone', [('scale=None', 'scale=0', 1), ('if scale is None', 'if scale == 0', 1)]),
    ('NoReturn', [(' -> torch.Tensor', '', 1)]),
    ('Split', [('BK = BV = 64;', 'BK = 64;\n    BV = 64;', 1)]),
    ('Ceildiv', [('tilelang.cdiv(', 'T.ceildiv(', 3)]),
    ('Control', [('assert S % chunk_size == 0 and DK % BK == 0 and (DV % BV == 0);',
                  'assert S % chunk_size == 0;\n    assert DK % BK == 0;\n    assert DV % BV == 0;', 1)]),
]
SILU_DOC = '    """Fused SwiGLU activation: out = silu(gate) * up. FFN elementwise epilogue.""";\n'
SILU_X = 'x = g[i, j].astype("float32")'
SILU_OUT = '(x * (1.0 / (1.0 + T.exp2(-x * 1.44269504)))).astype(dtype)'
# Each derived text in the Lean client: (its base, the replacements with their counts, its form).
# A chain applies its steps in order, so each step starts from the previous one.
DERIVED = {
    'vsConst': ('vsPinned', [('vertical_size_round, slash_size_round = (tilelang.next_power_of_2(vertical_size), '
                              'tilelang.next_power_of_2(slash_size))',
                              'vertical_size_round, slash_size_round = T.const("vertical_size_round, slash_size_round")',
                              1)], 'String'),
    'vsFlat': ('vsConst', [('    def kernel_func(block_M, block_N, num_stages, threads): {\n', '', 1),
                           ('      return vs_sparse_flashattn_ws\n    };\n'
                            '    return kernel_func(block_M, block_N, num_stages, threads)',
                            '    return vs_sparse_flashattn_ws', 1)], 'String'),
    'vsMacroNames': ('vsFlat', [(old, new, 1) for old, new in VS_HEADERS], 'String'),
    'vsNoAsync': ('vsMacroNames', [(', prefer_async=True, annotations='
                                    '{"parallel_async_without_async_commit_wait": True}', '', 2)], 'String'),
    'vsParsed': ('vsNoAsync', [('(bi & 3) >> 1', '(bi % 4) // 2', 4)], 'Program'),
    'siluNoDoc': ('siluPinned', [(SILU_DOC, '', 1)], 'String'),
    'siluCast': ('siluNoDoc', [(SILU_X, 'x = T.cast(g[i, j], "float32")', 1),
                               (SILU_OUT, 'T.cast(x * (1.0 / (1.0 + T.exp2(-x * 1.44269504))), dtype)', 1)],
                 'Program'),
    'siluControl': ('siluNoDoc', [(SILU_X, 'x = g[i, j]', 1),
                                  (SILU_OUT, '(x * (1.0 / (1.0 + T.exp2(-x * 1.44269504))))', 1)], 'Program'),
}
for lin in ('linFwd', 'linBwd'):
    base = lin + 'Pinned'
    for step, pairs in LIN_STEPS:
        DERIVED[lin + step] = (base, pairs, 'Program' if step == 'Control' else 'String')
        base = lin + step


def blob(path, expected):
    data = (FIXTURES / path).read_bytes()
    digest = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    if digest != expected:
        raise AssertionError(f'{path}: expected Git blob {expected}, got {digest}')
    return data


def pinned_function(name):
    fixture, _, expected, function, line = PINNED[name]
    found = [f for f in ast.walk(ast.parse(blob(fixture, expected)))
             if isinstance(f, ast.FunctionDef) and f.name == function and f.lineno == line]
    if len(found) != 1:
        raise AssertionError(f'{fixture}: expected one {function} defined at line {line}')
    return found[0]


def apply(text, pairs):
    for old, new, count in pairs:
        if text.count(old) != count:
            raise AssertionError(f'expected {count} of {old!r}, found {text.count(old)}')
        text = text.replace(old, new)
    return text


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
        for name, (_, path, _, _, _) in PINNED.items():
            function = pinned_function(name)
            start = function.decorator_list[0].lineno if function.decorator_list else function.lineno
            sites.append(f'tile-ai/tilelang@{PIN} {path}:{start}-{function.end_lineno}')
        self.assertEqual(self.text.splitlines()[0], '-- Source: ' + '; '.join(sites))

    def test_pinned_bodies(self):
        for name in PINNED:
            with self.subTest(name=name):
                text, form = self.quoted(name + 'Pinned')
                self.assertEqual(form, 'String')
                got = ast.parse(transcriber.as_python(text)).body[0]
                self.assertEqual(ast.dump(got), ast.dump(pinned_function(name)))

    def test_derived_texts_change_only_the_named_constructs(self):
        for name, (base, pairs, form) in DERIVED.items():
            with self.subTest(name=name):
                text, actual = self.quoted(name)
                self.assertEqual(actual, form)
                self.assertEqual(text, apply(self.quoted(base)[0], pairs))

    def test_every_quoted_text_is_checked(self):
        names = set(re.findall(r'^def (\w+) : (?:String|Program) := ', self.text, re.M))
        self.assertEqual(names, {n + 'Pinned' for n in PINNED} | set(DERIVED))


if __name__ == '__main__':
    unittest.main()
