"""Guarded scalar normalization and explicit reduction-tree regressions."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from lake_build_log import clean_output

ROOT = Path(__file__).resolve().parents[1]


class ScalarArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run(
            ['lake', 'build', 'VeriTile.Triton.Float.ScalarReduction',
             'VeriTile.Triton.Float.WelfordInduction', 'bench.examples.Welford.Proofs.FP'], cwd=ROOT,
            text=True, capture_output=True, timeout=300)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def lean(self, source):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ScalarCheck.lean'
            path.write_text(source)
            return subprocess.run(['lake', 'env', 'lean', str(path)], cwd=ROOT,
                                  text=True, capture_output=True, timeout=180)

    def test_domains_padding_precision_and_actual_atom_dependency(self):
        output = clean_output('tests.lean.FPScalarArithmetic')
        self.assertIn('FP assumptions used by used_distribution:\n  mul_distrib\n', output)
        self.assertNotIn('unresolved FP proof', output)
        self.assertNotIn('\n  add_assoc\n', output)

    def test_welford_steps_centering_and_count_conversion_boundary(self):
        clean_output('tests.lean.FPWelfordArithmetic')

    def test_schedule_rewrite_domains_padding_and_original_kernel_comparison(self):
        clean_output('tests.lean.FPReductionSchedule')

    def test_wrong_relation_or_precision_cannot_replace_the_selected_row(self):
        source = (ROOT / 'VeriTile/Triton/Float/ScalarArithmetic.lean').read_text()
        checks = (ROOT / 'tests/lean/FPScalarAdmission.lean').read_text()
        # Check the replacement module directly, without importing the original.
        checks = checks.replace('import VeriTile.Triton.Float.ScalarArithmetic\n', '', 1)
        baseline = self.lean(source + '\n' + checks)
        self.assertEqual(baseline.returncode, 0, baseline.stdout + baseline.stderr)
        for main, supplement, atom in (
            ('[ReportedAdmission.bf16_fp32_mul_distrib]', '[]', 'mulDistribute'),
            ('[ReportedAdmission.fp32_mul_assoc]', '[]', 'addAssociate'),
            ('[]', '[SupplementalAdmission.bf16_fp32_mul_rcp_cancel]', 'mulRcpCancel'),
        ):
            with self.subTest(atom=atom):
                modified = source.replace('ReportedAdmission.all', main).replace(
                    'SupplementalAdmission.all', supplement)
                result = self.lean(modified + f"\nopen VeriTile.Triton.FP.ScalarArithmetic\n"
                                   f"example : Atom.{atom}.Available := by decide\n")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('decide', result.stdout)



if __name__ == '__main__':
    unittest.main()
