"""#2687 matched batch 3: compare the source texts in the Lean client with the pinned TileLang LayerNorm factories."""
import ast
import hashlib
import re
import unittest

from scripts import transcribe_tilelang_roots as transcriber

LEAN = 'tests/lean/tilelang/counterparts/LayerNorm.lean'
FIXTURE = 'layernorm.py.txt'
PINNED_PATH = 'examples/norm/layernorm.py'
BLOB = '76763733bbdcb38ae341a6ac64c750a4d2b6b4c0'
# name in the Lean client: (function, line of its decorator)
PINNED = {'fwd': ('_layernorm_fwd', 6), 'bwd': ('_layernorm_bwd', 61)}
# Each named construct of the Lean client: its replacements, and how often each occurs in the pinned text.
# A refused call is replaced by its parenthesized operand; the dtype operand of T.Cast is dropped.
OUT_F = [('out_idx=[-3, -2, -1]', 'out_idx=[3, 4, 5]', 1)]
OUT_B = [('out_idx=[-3]', 'out_idx=[5]', 1)]
FSTR = [('f"N=', '"N=', 1)]
CAST_F = [('T.Cast(accum_dtype, ', '(', 5), ('T.Cast(out_dtype, ', '(', 1)]
CAST_B = [('T.Cast(accum_dtype, ', '(', 5), ('T.Cast(in_dtype, ', '(', 1)]
RSQRT = [('T.rsqrt(', '(', 1)]
F32 = [('T.float32(', '(', 1)]
ORDER = [(', memory_order="relaxed")', ')', 2)]
# Each derived text in the Lean client: (its base, the named constructs it replaces, its form).
DERIVED = {
    'fwdAbsolute': ('fwdPinned', [OUT_F], 'Program'),
    'fwdKeepCast': ('fwdPinned', [OUT_F, RSQRT, F32], 'Program'),
    'fwdKeepRsqrt': ('fwdPinned', [OUT_F, CAST_F, F32], 'Program'),
    'fwdKeepFloat32': ('fwdPinned', [OUT_F, CAST_F, RSQRT], 'Program'),
    'fwdControl': ('fwdPinned', [OUT_F, CAST_F, RSQRT, F32], 'Program'),
    'bwdAbsolute': ('bwdPinned', [OUT_B], 'String'),
    'bwdPlainMessage': ('bwdPinned', [OUT_B, FSTR], 'Program'),
    'bwdKeepCast': ('bwdPinned', [OUT_B, FSTR, F32, ORDER], 'Program'),
    'bwdKeepFloat32': ('bwdPinned', [OUT_B, FSTR, CAST_B, ORDER], 'Program'),
    'bwdKeepOrder': ('bwdPinned', [OUT_B, FSTR, CAST_B, F32], 'Program'),
    'bwdControl': ('bwdPinned', [OUT_B, FSTR, CAST_B, F32, ORDER], 'Program'),
}
# The Lean theorem for each Program and the admission result it states.
ACCEPTED = {'fwdControl', 'fwdKeepRsqrt', 'bwdControl'}  # T.rsqrt is admitted since #2782


def pinned_tree():
    data = (transcriber.FIXTURES / FIXTURE).read_bytes()
    digest = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    if digest != BLOB:
        raise AssertionError(f'{FIXTURE}: expected Git blob {BLOB}, got {digest}')
    return ast.parse(data)


def pinned_function(tree, name):
    function, line = PINNED[name]
    found = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == function
             and f.decorator_list and f.decorator_list[0].lineno == line]
    if len(found) != 1:
        raise AssertionError(f'{FIXTURE}: expected one {function} decorated at line {line}')
    return found[0]


class PinnedLayerNorm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (transcriber.ROOT / LEAN).read_text()
        cls.tree = pinned_tree()

    def quoted(self, name):
        """A source string `r#"..."#` or a quoted Program, exactly as written in the Lean client."""
        strings = re.findall(rf'^def {name} : String := r#"(.*?)"#$', self.text, re.M | re.S)
        programs = re.findall(rf'^def {name} : Program := (tilelang \{{\n.*?\n\}})$', self.text, re.M | re.S)
        self.assertEqual(len(strings) + len(programs), 1, name)
        return (strings or programs)[0], 'String' if strings else 'Program'

    def test_header_cites_the_spans(self):
        spans = []
        for name, (_, line) in PINNED.items():
            spans.append(f'{line}-{pinned_function(self.tree, name).end_lineno}')
        site = f'tile-ai/tilelang@{transcriber.PIN} {PINNED_PATH}:{",".join(spans)}'
        self.assertEqual(self.text.splitlines()[0], '-- Source: ' + site)

    def test_pinned_bodies(self):
        for name in PINNED:
            with self.subTest(name=name):
                text, form = self.quoted(name + 'Pinned')
                self.assertEqual(form, 'String')
                got = ast.parse(transcriber.as_python(text)).body[0]
                self.assertEqual(ast.dump(got), ast.dump(pinned_function(self.tree, name)))

    def test_absolute_output_indices(self):
        # The pinned out_idx entries count from the end of main's parameter list.
        for name, groups in (('fwd', OUT_F), ('bwd', OUT_B)):
            with self.subTest(name=name):
                factory = pinned_function(self.tree, name)
                main, = (f for f in factory.body if isinstance(f, ast.FunctionDef))
                old, new, _ = groups[0]
                relative = ast.literal_eval(old.removeprefix('out_idx='))
                self.assertEqual(ast.unparse(factory.decorator_list[0].keywords[0].value), str(relative))
                self.assertEqual([len(main.args.args) + i for i in relative],
                                 ast.literal_eval(new.removeprefix('out_idx=')))

    def test_derived_texts_change_only_the_named_constructs(self):
        for name, (base, groups, form) in DERIVED.items():
            with self.subTest(name=name):
                text, actual = self.quoted(name)
                self.assertEqual(actual, form)
                expected, _ = self.quoted(base)
                for group in groups:
                    for old, new, count in group:
                        self.assertEqual(expected.count(old), count, old)
                        expected = expected.replace(old, new)
                self.assertEqual(text, expected)

    def test_admission_theorems(self):
        for name, (_, _, form) in DERIVED.items():
            if form != 'Program':
                continue
            with self.subTest(name=name):
                result = 'true' if name in ACCEPTED else 'false'
                suffix = 'accepted' if name in ACCEPTED else 'refused'
                theorem = f'theorem {name}_{suffix} : {name}.accepted = {result} := by decide +kernel'
                self.assertEqual(self.text.count(theorem), 1)
                self.assertEqual(f'#axiomsClean {name}_{suffix}' in self.text, name in ACCEPTED)


if __name__ == '__main__':
    unittest.main()
