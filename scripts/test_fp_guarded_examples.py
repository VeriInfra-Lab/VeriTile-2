"""Actual rewrite operands, guarded admissions, and executable contexts."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = (
    "tests.lean.GuardedRewriteTactics",
    "tests.lean.FPReductionSchedule",
    "tests.lean.FPGuardedProgramIO",
)


class GuardedExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run(["lake", "build", *FIXTURES], cwd=ROOT,
                                text=True, capture_output=True, timeout=600)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def lean(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "GuardedExamples.lean"
            path.write_text(source)
            result = subprocess.run(["lake", "env", "lean", str(path)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_intermediate_domains_and_successful_runs(self):
        theorems = (
            "GuardedRewriteTacticTests.two_sites",
            "FPReductionScheduleTests.finite_endpoints_do_not_check_the_path",
            "VeriTile.Triton.FP.Structural.GuardedProgramRegression.successful_vs_failed_not_equivalent",
        )
        source = [f"import {module}" for module in FIXTURES]
        source.extend(f"#axiomsClean {theorem}" for theorem in theorems)
        output = self.lean("\n".join(source))
        for theorem in theorems:
            self.assertIn(f"{theorem}: axiom footprint ⊆ standard base", output)
        self.assertNotIn("warning:", output)

    def test_opaque_contextual_equivalence_remains_visible(self):
        output = self.lean('''
import VeriTile.Triton.Float.GuardedRewrite
import VeriTile.Meta.StatementAudit
open VeriTile Triton FP.GuardedRewrite
open scoped VeriTile.Spec
theorem opaqueContext (R : Spec.Assumptions FP.GuardedFragment) (a b : Program)
    (hs : Spec.ProgramSyntax.signature a = Spec.ProgramSyntax.signature b)
    (h : Equivalent R a b) : a ≡[R] b :=
  Spec.FloatingPoint.ofNumerical (structural := fun _ _ => False) rfl hs h
#print_fp_assumptions opaqueContext
''')
        self.assertIn("unresolved FP proof: h", output)
        self.assertNotIn("  none", output)


if __name__ == "__main__":
    unittest.main()
