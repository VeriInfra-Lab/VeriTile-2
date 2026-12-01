"""Compare every transcribed device statement with the original Python AST."""
import ast
from pathlib import Path
import re
import textwrap
import unittest


HERE = Path(__file__).resolve().parent


def normalized(stmts):
    return [ast.dump(stmt, include_attributes=False) for stmt in stmts]


def quoted_bodies(source):
    bodies = re.findall(r'with_triton_signature\s+\(\w+ precision\)\s+in\s+triton\s*\{([^{}]*)\}', source)
    return [ast.parse(textwrap.dedent(body).strip()).body for body in bodies]


class TranscriptionTest(unittest.TestCase):
    def test_device_statements(self):
        host = ast.parse((HERE / 'linear.py').read_text())
        kernels = {node.name: node for node in host.body if isinstance(node, ast.FunctionDef)}
        dot = kernels['_dot'].body
        choose = dot[-1]
        self.assertIsInstance(choose, ast.If)
        self.assertEqual(ast.dump(choose.test), ast.dump(ast.parse('addBias', mode='eval').body))
        expected = [dot[:-1] + choose.body, dot[:-1] + choose.orelse, kernels['_db'].body]
        actual = quoted_bodies((HERE / 'Kernels.lean').read_text())
        self.assertEqual(list(map(normalized, actual)), list(map(normalized, expected)))


if __name__ == '__main__':
    unittest.main()
