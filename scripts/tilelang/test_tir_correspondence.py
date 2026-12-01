"""Live acceptance test. Run with the pinned TileLang Python environment:

  python scripts/tilelang/test_tir_correspondence.py --checkout /path/to/tilelang
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from export_tir import EXCLUSIONS, PIN
from tir_correspondence import ROOT


SCRIPTS = Path(__file__).resolve().parent


def run(*args, env=None):
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, env=env)


# The three alternatives modify the imported real program, before public Program.bind.
ALTERED = """
import tests.lean.TileLangPinnedRoots
open VeriTile.TileLang

def alter (f : List Statement → List Statement) : Program :=
  let src := PinnedRoots.programs[7]!
  match src.definition with
  | .direct proc =>
    {src with definition := .direct {proc with body := proc.body.map fun
      | .kernel grid bs body => .kernel grid bs (f body)
      | st => st}}
  | _ => src

def dropCopy := alter List.dropLast

def changeScope := alter fun body => body.map fun
  | .assign dst (.call `T.alloc_fragment args) => .assign dst (.call `T.alloc_local args)
  | s => s

def shortLoop := alter fun body => body.map fun
  | .loop bs iter _ inner => .loop bs iter [.pos (.integer 1)] inner
  | s => s
"""


class Correspondence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = Path(cls.temp.name)
        cls.artifact = cls.out / "gemm.json"
        cls.export(cls.artifact)
        client = cls.out / "AlteredGemm.lean"
        client.write_text(ALTERED)
        # The alternate module has its own .olean at the root of LEAN_PATH.
        compiled = run("lake", "env", "lean", "-R", cls.out, "-o", client.with_suffix(".olean"), client)
        if compiled.returncode:
            raise RuntimeError(compiled.stdout + compiled.stderr)
        cls.client_env = os.environ.copy()
        cls.client_env["LEAN_PATH"] = os.pathsep.join(
            x for x in (str(cls.out), cls.client_env.get("LEAN_PATH")) if x)

    @classmethod
    def export(cls, output, *params):
        result = run(sys.executable, SCRIPTS / "export_tir.py", "--checkout", CHECKOUT,
                     "--output", output, *params)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def check(self, artifact, *options):
        return run(sys.executable, SCRIPTS / "tir_correspondence.py", "--checkout", CHECKOUT,
                   artifact, *options, env=self.client_env)

    def test_public_gemm(self):
        serialized = json.loads(self.artifact.read_text())
        self.assertEqual(serialized["pin"], PIN)
        self.assertEqual(serialized["excluded"], EXCLUSIONS)
        self.assertIn("tirx.PrimFunc", self.artifact.read_text())
        result = self.check(self.artifact)
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = json.loads(result.stdout)["structure"]
        self.assertEqual(actual["buffers"]["A_shared"], ["shared.dyn", [32, 16]])
        self.assertEqual(actual["launch"]["blockIdx.y"], 4)
        self.assertEqual(actual["body"][1][0:4], ["loop", "serial", 0, 4])
        self.assertEqual([e[0] for e in actual["body"][1][4]], ["copy", "copy", "gemm"])

    def test_second_instantiation(self):
        other = self.out / "other.json"
        self.export(other, "--dimensions", '{"M":81,"N":65,"K":47}',
                    "--bindings", '{"block_M":16,"block_N":32,"block_K":16}')
        result = self.check(other)
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = json.loads(result.stdout)["structure"]
        self.assertEqual(actual["buffers"]["A"], ["global", [81, 47]])
        self.assertEqual(actual["launch"]["blockIdx.y"], 6)
        self.assertEqual(actual["body"][1][3], 3)

    def test_deliberately_altered_lean_terms(self):
        for alternative, marker in (("dropCopy", "copy"), ("changeScope", "local.fragment"),
                                    ("shortLoop", "loop")):
            with self.subTest(alternative=alternative):
                result = self.check(self.artifact, "--lean-module", "AlteredGemm",
                                    "--lean-program", alternative)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("structural mismatch", result.stderr)
                self.assertIn(marker, result.stderr)

    def test_wrong_pin(self):
        obj = json.loads(self.artifact.read_text())
        obj["pin"] = "unverified"
        altered = self.out / "wrong-pin.json"
        altered.write_text(json.dumps(obj))
        result = self.check(altered)
        self.assertEqual(result.returncode, 1)
        self.assertIn("unexpected pin", result.stderr)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--checkout", required=True, type=Path)
    known, rest = args.parse_known_args()
    CHECKOUT = known.checkout
    unittest.main(argv=[sys.argv[0], *rest])
