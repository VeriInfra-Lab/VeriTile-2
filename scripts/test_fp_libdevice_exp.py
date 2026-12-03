"""Library exp identity and the completed guarded softmax equivalence."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from lake_build_log import clean_output, fp_assumptions

ROOT = Path(__file__).resolve().parents[1]


class LibdeviceExpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run(['lake', 'build', 'bench.examples.SoftmaxStable.FPEquiv'],
                                cwd=ROOT, text=True, capture_output=True, timeout=300)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def check(self, source):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'LibdeviceCheck.lean'
            path.write_text(source)
            result = subprocess.run(['lake', 'env', 'lean', str(path)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('warning:', result.stdout)
        return result.stdout

    def test_nested_identity_precision_and_distinct_interpretations(self):
        clean_output('tests.lean.FPLibdeviceExp')

    def test_public_spec_uses_only_admitted_atoms(self):
        self.check('''
import bench.examples.SoftmaxStable.FPEquiv
open Lean Elab Command in
run_cmd do
  let env ← getEnv
  if env.contains `VeriTile.Bench.Examples.SoftmaxStableCorrect.naive_softmax_correct then
    throwError "FP specification imported its correctness counterpart"
''')
        output = fp_assumptions('bench.examples.SoftmaxStable.FPEquiv', 'softmax_stable_equiv')
        empirical, separator, strict = output.partition('Strict model certificates used by ')
        self.assertEqual(set(empirical.splitlines()[1:]), {
            '  add_assoc', '  mul_assoc',
            '  mul_distrib', '  cancel', '  add_zero',
            '  div_mul_rcp', '  mul_rcp_cancel', '  exp_sub(libdevice.exp)'})
        self.assertTrue(separator)
        for atom in ('addCommute', 'mulCommute', 'mulOne'):
            self.assertIn(f'ScalarArithmetic.Atom.{atom}', strict)


if __name__ == '__main__':
    unittest.main()
