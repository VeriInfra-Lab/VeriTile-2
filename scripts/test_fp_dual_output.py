"""Two-output FP contracts, execution boundaries and assumption reporting."""
from pathlib import Path
import subprocess
import unittest

from lake_build_log import clean_output

ROOT = Path(__file__).resolve().parents[1]


class FPDualOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = subprocess.run(
            ["lake", "build", "VeriTile.Triton.Float.ScheduledIO", "VeriTile.Meta.StatementAudit"],
            cwd=ROOT, text=True, capture_output=True, timeout=300)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def test_two_outputs_frames_signatures_and_assumption_reporting(self):
        output = clean_output("tests.lean.FPDualOutput")
        self.assertIn("FP assumptions used by", output)
        self.assertEqual(output[output.index("FP assumptions used by"):],
                         "FP assumptions used by reordered_outputs:\n  none\n"
                         "FP assumptions used by guarded_reordered_outputs:\n  none\n"
                         "FP assumptions used by opaque_guarded_outputs:\n"
                         "  unresolved FP proof: h (atomic assumptions unavailable)\n"
                         "FP assumptions used by scheduled_reordered_outputs:\n  none\n"
                         "FP assumptions used by opaque_scheduled_outputs:\n"
                         "  unresolved FP proof: h (atomic assumptions unavailable)\n")


if __name__ == "__main__":
    unittest.main()
