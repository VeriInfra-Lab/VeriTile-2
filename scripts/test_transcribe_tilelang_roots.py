"""Exercise the two independent directions of the pinned TileLang transcriber."""
import ast
import hashlib
import unittest
from unittest.mock import patch

from scripts import transcribe_tilelang_roots as transcriber


class PinnedTranscription(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roots = transcriber.pinned_roots()
        cls.committed = transcriber.OUTPUT.read_bytes()

    def test_supplemental_counterparts(self):
        """#2687. Compare the two new quotations to pinned bodies, after binding the math callable."""
        def source(path, expected):
            blob = (transcriber.FIXTURES / path).read_bytes()
            self.assertEqual(hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest(), expected)
            return ast.parse(blob).body

        text = (transcriber.ROOT / 'tests/lean/TileLangCounterparts.lean').read_text()

        def recovered(name):
            start = f'def {name} : Program := '
            self.assertEqual(text.count(start), 1)
            quotation = text.split(start)[1].split('\n}\n', 1)[0] + '\n}'
            return ast.parse(transcriber.as_python(quotation)).body[0]

        add = source('example_elementwise_add.py.txt', 'eda451b908d31ead5c16f809c62b06156e92f4ce')
        kernel, = (f for f in add if isinstance(f, ast.FunctionDef) and f.name == 'elementwise_add')
        self.assertEqual(ast.dump(recovered('pinned')), ast.dump(kernel))

        math = source('test_math_fast_math.py.txt', '87484174678d866edaa58857b4a99697680ed734')
        host, = (f for f in math if isinstance(f, ast.FunctionDef) and f.name == 'run_single_arg_mathop_test')
        inner, = (f for f in host.body if isinstance(f, ast.FunctionDef) and f.name == 'main')
        table, = (s.value for s in math if isinstance(s, ast.Assign)
                  and ast.unparse(s.targets[0]) == 'SINGLE_ARG_MATHOPS')
        entries = {name.value: ast.unparse(func) for name, func in (pair.elts for pair in table.elts)}
        body = ast.unparse(inner)
        self.assertEqual(body.count('mathop_func('), 1)
        for op in ('sin', 'cos', 'exp2'):
            with self.subTest(op=op):
                self.assertEqual(entries[op], 'T.' + op)
                specialized = ast.parse(body.replace('mathop_func(', entries[op] + '(')).body[0]
                self.assertEqual(ast.dump(recovered(op + 'Kernel').body[0]), ast.dump(specialized))


    def test_layernorm_factories(self):
        blob = (transcriber.FIXTURES / 'layernorm.py.txt').read_bytes()
        self.assertEqual(hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest(),
                         '76763733bbdcb38ae341a6ac64c750a4d2b6b4c0')
        text = (transcriber.ROOT / 'tests/lean/TileLangLayerNorm.lean').read_text()
        for phase, arity, indices in [('fwd', 6, [3, 4, 5]), ('bwd', 8, [5])]:
            with self.subTest(phase=phase):
                kernel, = (f for f in ast.parse(blob).body if isinstance(f, ast.FunctionDef)
                           and f.name == '_layernorm_' + phase)
                if phase == 'bwd':
                    self.assertIsInstance(kernel.body[0], ast.Assert)
                    kernel.body[0].msg = ast.Constant('N must be a multiple of blk_m')
                main, = (f for f in kernel.body if isinstance(f, ast.FunctionDef))
                self.assertEqual(len(main.args.args), arity)
                outputs = ast.literal_eval(kernel.decorator_list[0].keywords[0].value)
                self.assertEqual([arity + i for i in outputs], indices)
                self.assertIn(f'run_cmd checkOutput {phase} "{outputs}" "{indices}"', text)
                start = f'private def {phase} := r#"'
                self.assertEqual(text.count(start), 1)
                quotation = text.split(start)[1].split('"#', 1)[0]
                recovered, = ast.parse(transcriber.as_python(quotation)).body
                self.assertEqual(ast.dump(recovered), ast.dump(kernel))

    def test_online_softmax(self):
        blob = (transcriber.FIXTURES / 'online_softmax.py.txt').read_bytes()
        self.assertEqual(hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest(),
                         '805a8f59cef5d367841cf811be5afe39dc36149a')
        text = (transcriber.ROOT / 'tests/lean/TileLangAttentionChecks.lean').read_text()
        start = 'private def softmaxSrc := r#"'
        self.assertEqual(text.count(start), 1)
        quotation = text.split(start)[1].split('"#', 1)[0]
        recovered, = ast.parse(transcriber.as_python(quotation)).body
        kernel, = (f for f in ast.parse(blob).body if isinstance(f, ast.FunctionDef)
                   and f.name == 'softmax_kernel')
        self.assertEqual(ast.dump(recovered), ast.dump(kernel))

    def test_more_roots(self):
        text = (transcriber.ROOT / 'tests/lean/TileLangMoreRoots.lean').read_text()
        cases = (
            (0, 'example_gemm_persistent.py', 'matmul_persistent', 36,
             '19ecd093328c438be5819e3b833c0627c0080313'),
            (1, 'example_tilelang_gemm_streamk.py', 'tl_matmul_streamk', 58,
             '11822fda3b4a2fd850f656ffc08983f46a561921'),
            (2, 'example_convolution.py', 'convolution', 20,
             '3ace19495d8786d7b083e380746459e140fb9db1'),
            (3, 'test_tilelang_language_reduce.py', 'kernel', 480,
             'f60f12dae7e54ba91b824543e67bd43ec6d5401e'),
            (4, 'example_vertical_slash_sparse_attn.py', '_tl_vs_sparse_flashattn', 75,
             '079f881791b5e124072806ab28688998a59e15d3'),
            (5, 'example_linear_attn_fwd.py', 'tl_fused_chunk_fwd_kernel', 16,
             'fd64882d48091864984189c4bec9664ede5d35b3'),
            (6, 'example_linear_attn_bwd.py', 'tl_fused_chunk_bwd_kernel', 13,
             'e15c263060e6c44f99a89b815756fc980970c2c9'),
            (7, 'kernel_zoo.py', 'silu_gate', 134,
             'd11684465e24990af799a39e5d9f9486aabb9515'),
        )
        for i, src, name, line, sha in cases:
            with self.subTest(src=src):
                blob = (transcriber.FIXTURES / (src + '.txt')).read_bytes()
                self.assertEqual(hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest(), sha)
                kernel, = (n for n in ast.walk(ast.parse(blob)) if isinstance(n, ast.FunctionDef)
                           and n.name == name and n.lineno == line)
                if name in ('tl_fused_chunk_fwd_kernel', 'tl_fused_chunk_bwd_kernel'):
                    kernel.returns = None
                if name == 'silu_gate':
                    self.assertIsNotNone(ast.get_docstring(kernel))
                    kernel.body.pop(0)
                start = f'private def root{i} := r#"'
                self.assertEqual(text.count(start), 1)
                term = text.split(start)[1].split('"#', 1)[0]
                recovered, = ast.parse(transcriber.as_python(term)).body
                self.assertEqual(ast.dump(recovered), ast.dump(kernel))

    def test_original_programs(self):
        self.assertEqual(transcriber.generate(self.roots), self.committed)
        transcriber.check_reverse(self.committed, self.roots)

    def test_stably_wrong_forward_printer(self):
        # At stage two, parity indices differ when the pinned ring size 2 is changed to 3.
        normal = transcriber.inline
        with patch.object(transcriber, "inline", lambda node: normal(node).replace("% num_stages", "% 3")):
            wrong = transcriber.generate(self.roots)
            self.assertEqual(wrong, transcriber.generate(self.roots))
        self.assertNotEqual(wrong, self.committed)
        with self.assertRaisesRegex(ValueError, "reverse transcription differs.*warp_specialize"):
            transcriber.check_reverse(wrong, self.roots)

    def test_original_undecorated_helper(self):
        # The declaration in the quotation is the real host helper, at its original scope.
        wrong = self.committed.replace(b"  def make_dq_layout", b"  @T.macro def make_dq_layout", 1)
        with self.assertRaisesRegex(ValueError, "reverse transcription differs.*flashattn_bwd_postprocess"):
            transcriber.check_reverse(wrong, self.roots)

    def test_selects_referenced_pure_helpers_by_name(self):
        module = ast.parse("""
def first(buf): return T.Layout(buf.shape, lambda i: i)
def second(buf): return T.Layout(buf.shape, lambda i, j: (j, i))
def unused(buf): raise RuntimeError()
def kernel(X):
    T.annotate_layout({X: second(X)})
    T.annotate_layout({X: first(X)})
""").body
        self.assertEqual([h.name for h in transcriber.referenced_layouts(module[-1], module)],
                         ["first", "second"])
        module[-1].body.append(ast.parse("unused(X)").body[0])
        with self.assertRaisesRegex(ValueError, "unsupported referenced layout helper unused"):
            transcriber.referenced_layouts(module[-1], module)

    def test_formatting_only_drift(self):
        # Reverse normalization ignores parentheses, while forward bytes still detect drift.
        parenthesized = self.committed.replace(b"num_stages = 2;", b"num_stages = (2);", 1)
        self.assertNotEqual(parenthesized, transcriber.generate(self.roots))
        transcriber.check_reverse(parenthesized, self.roots)


if __name__ == "__main__":
    unittest.main()
