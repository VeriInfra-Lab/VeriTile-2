"""Exercise both public generator modes against an isolated manifest."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

GENERATOR = Path(__file__).with_name("gen_trust_report.py")


class TrustReportTest(unittest.TestCase):
    def test_annotations_follow_proven_library_theorems(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "scripts" / GENERATOR.name
            script.parent.mkdir()
            shutil.copyfile(GENERATOR, script)
            output = root / "VeriTile/Meta/TrustReport.lean"
            output.parent.mkdir(parents=True)
            generic = "[no instance for kernels whose atomics change the cell (#790)]"
            concrete = "[vacuous for nonzero atomic contributions, see #790]"
            rows = [
                ("b", "VeriTile/B.lean", "B.concrete", "proven", concrete + " details"),
                ("a", "VeriTile/A.lean", "A.generic", "proven", generic + " more"),
                ("c", "VeriTile/A.lean", "A.plain", "proven", "text with [internal detail]"),
                ("d", "VeriTile/A.lean", "A.projected", "projected", concrete),
                ("e", "bench/examples/E.lean", "E.external", "proven", generic),
            ]
            manifest = script.with_name("kernel-manifest.tsv")
            manifest.write_text("".join(
                "\t".join((key, path, name, "launch", status, "-", "-", "-", "-", note)) + "\n"
                for key, path, name, status, note in rows))

            def run(*args):
                return subprocess.run([sys.executable, script, *args], capture_output=True, text=True)

            self.assertNotEqual(run("--check").returncode, 0)
            self.assertFalse(output.exists())
            self.assertEqual(run().returncode, 0)
            report = output.read_text()
            self.assertEqual(report.split("-- VeriTile.A\n")[1].splitlines(), [
                "-- " + generic, "#axiomsClean A.generic", "#axiomsClean A.plain", "",
                "-- VeriTile.B", "-- " + concrete, "#axiomsClean B.concrete", "",
            ])
            self.assertEqual(run("--check").returncode, 0)
            stale = report.replace("-- " + generic, "-- " + concrete)
            output.write_text(stale)
            self.assertNotEqual(run("--check").returncode, 0)
            self.assertEqual(output.read_text(), stale)
            self.assertEqual(run().returncode, 0)
            self.assertEqual(output.read_text(), report)
