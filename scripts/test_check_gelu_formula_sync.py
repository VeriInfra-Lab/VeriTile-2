"""Unit tests for scripts/check_gelu_formula_sync.py."""
from pathlib import Path
import shutil
import tempfile
import unittest

from check_gelu_formula_sync import ROOT, check_repo

SYNCED_FILES = (
    'VeriTile/Examples/ApproxGeLU/Kernel.lean',
    'VeriTile/Math/GeluTaylor20Cert.lean',
    'VeriTile/Examples/ApproxGeLU/Certified.lean',
    'VeriTile/Math/GeluTaylor20PolyDef.lean',
    'bench/nanogpt/gelu/Spec.lean',
)


def copy_fixture(dest: Path) -> None:
    for rel in SYNCED_FILES:
        src = ROOT / rel
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


class GeluFormulaSyncTests(unittest.TestCase):
    def test_current_repository_is_synchronized(self):
        self.assertEqual(check_repo(ROOT), [])

    def test_detects_approx_gelu_constant_drift_in_cert(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            copy_fixture(repo)
            cert = repo / 'VeriTile/Math/GeluTaylor20Cert.lean'
            text = cert.read_text(encoding='utf-8')
            mutated = text.replace('44715 / 1000000', '44716 / 1000000', 1)
            self.assertNotEqual(text, mutated)
            cert.write_text(mutated, encoding='utf-8')
            errors = check_repo(repo)
            self.assertEqual(len(errors), 1, errors)
            self.assertIn('approxGeLUScalar', errors[0])

    def test_detects_exact_gelu_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            copy_fixture(repo)
            kernel = repo / 'VeriTile/Examples/ApproxGeLU/Kernel.lean'
            text = kernel.read_text(encoding='utf-8')
            mutated = text.replace('Real.sqrt 2', 'Real.sqrt 3', 1)
            self.assertNotEqual(text, mutated)
            kernel.write_text(mutated, encoding='utf-8')
            errors = check_repo(repo)
            self.assertEqual(len(errors), 1, errors)
            self.assertIn('exactGeLUScalar', errors[0])

    def test_detects_dsl_kernel_constant_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            copy_fixture(repo)
            kernel = repo / 'VeriTile/Examples/ApproxGeLU/Kernel.lean'
            text = kernel.read_text(encoding='utf-8')
            mutated = text.replace('k       := 44715 / 1000000', 'k       := 44714 / 1000000', 1)
            self.assertNotEqual(text, mutated)
            kernel.write_text(mutated, encoding='utf-8')
            errors = check_repo(repo)
            self.assertEqual(len(errors), 1, errors)
            self.assertIn('approxGeLUKernel', errors[0])

    def test_detects_taylor20_polynomial_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            copy_fixture(repo)
            certified = repo / 'VeriTile/Examples/ApproxGeLU/Certified.lean'
            text = certified.read_text(encoding='utf-8')
            mutated = text.replace('58799578250044/168873512033139177', '58799578250045/168873512033139177', 1)
            self.assertNotEqual(text, mutated)
            certified.write_text(mutated, encoding='utf-8')
            errors = check_repo(repo)
            self.assertEqual(len(errors), 1, errors)
            self.assertIn('geluError_mid_taylor20', errors[0])

    def test_detects_nanogpt_spec_duplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            copy_fixture(repo)
            spec = repo / 'bench/nanogpt/gelu/Spec.lean'
            text = spec.read_text(encoding='utf-8')
            mutated = text.replace(
                'noncomputable def forward := exactGeLUScalarForCert',
                'noncomputable def forward (x : ℝ) : ℝ := x',
                1,
            )
            self.assertNotEqual(text, mutated)
            spec.write_text(mutated, encoding='utf-8')
            errors = check_repo(repo)
            self.assertEqual(len(errors), 1, errors)
            self.assertIn('bench/nanogpt/gelu/Spec.lean', errors[0])


if __name__ == '__main__':
    unittest.main()
