"""Sign-off witness for the pinned pre-LowerTileOp structural comparison (#91).

The committed sequential_gemm.json fixes source/function, TileLang/TVM pins,
root 8, M/N/K=81/65/37, and block_M/block_N/block_K=16/32/8. No parameter
is universally quantified. Every dimension has a tail, and the three block
sizes, the 3 by 6 grid and the five serial k iterations are pairwise distinct
where they could be confused. The live second instantiation is the exactly
divisible 128/96/64 with 32/32/16. A and B are tensor placeholders with source
defaults fp16 and fp32 accumulation. Their elements are never sampled. bx/by/k
are bound indices. The observation is the launch, buffer map and ordered nested
operator tree with region start indices as affine forms in blockIdx.x/y and the
loop counter. The two independent edits below test order sensitivity and region
start sensitivity; no equality of numerical outputs is asserted.

Offline fixture regressions, plus live tests when a pinned checkout is provided:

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

if __package__:
    from .export_tir import EXCLUSIONS, PIN, TVM_PIN
    from .tir_correspondence import FIXTURE, ROOT, lean_buffer
else:
    from export_tir import EXCLUSIONS, PIN, TVM_PIN
    from tir_correspondence import FIXTURE, ROOT, lean_buffer

CHECKOUT = None


SCRIPTS = Path(__file__).resolve().parent


def run(*args, env=None):
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, env=env)


# The alternatives modify the imported real program before public Program.bind.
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

-- Keep the same two source buffers, copy operations, scopes and loop bounds.
def swapReads := alter fun body => body.map fun
  | .loop bs iter args (a :: b :: rest) => .loop bs iter args (b :: a :: rest)
  | s => s

-- At bx=1 and block_N=32 this redirects the final store from column 32 to 0.
def wrongColumn := alter fun body => body.map fun
  | .invoke `T.copy [.pos src, .pos (.index `C [row, .atIndex (.binary .mul (.ident `bx) (.ident `block_N))])] =>
      .invoke `T.copy [.pos src, .pos (.index `C [row, .atIndex (.integer 0)])]
  | s => s

#guard swapReads != PinnedRoots.programs[7]!
#guard wrongColumn != PinnedRoots.programs[7]!
"""


def ident(name):
    return {"ident": {"id": name}}


def mul(x, y):
    return {"binary": {"op": "mul", "x": x, "y": y}}


class LeanStarts(unittest.TestCase):
    """Offline start extraction on hand-built Lean JSON nodes (no Lean build)."""
    buffers = {"C": ["global", [81, 65]]}
    env = {"bx": "blockIdx.x", "by": "blockIdx.y"}

    def starts(self, *coords):
        node = {"index": {"buffer": "C", "coords": list(coords)}}
        return lean_buffer(node, self.buffers, {"M": 81}, self.env)

    def test_affine_starts(self):
        at = lambda v: {"atIndex": {"value": v}}
        self.assertEqual(self.starts(at(mul(ident("by"), {"integer": {"n": 16}})),
                                     at(mul({"integer": {"n": 32}}, ident("bx")))),
                         ["C", ["16*blockIdx.y", "32*blockIdx.x"]])
        self.assertEqual(lean_buffer(ident("C"), self.buffers, {}, {}), ["C", ["0", "0"]])

    def test_rejections(self):
        at = lambda v: {"atIndex": {"value": v}}
        cases = {"non-affine": at(mul(ident("bx"), ident("by"))),
                 "unsupported region start": at({"binary": {"op": "floorDiv", "x": ident("bx"),
                                                            "y": {"integer": {"n": 2}}}}),
                 "unbound index variable tx": at(ident("tx")),
                 "unsupported region coordinate": {"slice": {"start": None, "stop": None}}}
        for message, coord in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.starts(coord)


class Correspondence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = Path(cls.temp.name)
        cls.artifact = FIXTURE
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

    def check(self, artifact, *options, live=False):
        mode = ["--checkout", CHECKOUT] if live else ["--check"]
        return run(sys.executable, SCRIPTS / "tir_correspondence.py", *mode,
                   artifact, *options, env=self.client_env)

    def test_public_gemm(self):
        serialized = json.loads(self.artifact.read_text())
        self.assertEqual(serialized["pin"], PIN)
        self.assertEqual(serialized["excluded"], EXCLUSIONS)
        self.assertEqual(serialized["tvm"], TVM_PIN)
        result = self.check(self.artifact)
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = json.loads(result.stdout)["structure"]
        self.assertEqual(actual["buffers"]["A_shared"], ["shared.dyn", [16, 8]])
        self.assertEqual(actual["launch"]["blockIdx.x"], 3)
        self.assertEqual(actual["launch"]["blockIdx.y"], 6)
        self.assertEqual(actual["body"][1][0:4], ["loop", "serial", 0, 5])
        self.assertEqual([e[0] for e in actual["body"][1][4]], ["copy", "copy", "gemm"])
        self.assertEqual(actual["body"][1][4][0][1], ["A", ["16*blockIdx.y", "8*loop0"]])
        self.assertEqual(actual["body"][2][2], ["C", ["16*blockIdx.y", "32*blockIdx.x"]])

    def test_second_instantiation(self):
        if CHECKOUT is None:
            self.skipTest("requires the pinned live source build")
        replay = self.check(self.artifact, live=True)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        other = self.out / "other.json"
        self.export(other, "--dimensions", '{"M":128,"N":96,"K":64}',
                    "--bindings", '{"block_M":32,"block_N":32,"block_K":16}')
        result = self.check(other, live=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = json.loads(result.stdout)["structure"]
        self.assertEqual(actual["buffers"]["A"], ["global", [128, 64]])
        self.assertEqual(actual["launch"]["blockIdx.y"], 4)
        self.assertEqual(actual["body"][1][3], 4)
        self.assertEqual(actual["body"][1][4][1][1], ["B", ["16*loop0", "32*blockIdx.x"]])

    def test_deliberately_altered_lean_terms(self):
        for alternative, marker in (("dropCopy", "copy"), ("changeScope", "local.fragment"),
                                    ("shortLoop", "loop")):
            with self.subTest(alternative=alternative):
                result = self.check(self.artifact, "--lean-module", "AlteredGemm",
                                    "--lean-program", alternative)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("structural mismatch", result.stderr)
                self.assertIn(marker, result.stderr)

    def test_order_and_region_boundary(self):
        def compare(program):
            return self.check(self.artifact, "--lean-module", "AlteredGemm", "--lean-program",
                              program, live=CHECKOUT is not None)

        swapped = compare("swapReads")
        self.assertEqual(swapped.returncode, 1, swapped.stdout + swapped.stderr)
        self.assertIn("structural mismatch", swapped.stderr)
        self.assertIn("A_shared", swapped.stderr)
        self.assertIn("B_shared", swapped.stderr)

        # Region starts are observed (#91 D2), so the redirected store is rejected.
        redirected = compare("wrongColumn")
        self.assertEqual(redirected.returncode, 1, redirected.stdout + redirected.stderr)
        self.assertIn("structural mismatch", redirected.stderr)
        self.assertIn("32*blockIdx.x", redirected.stderr)
        self.assertGreater(json.loads(self.artifact.read_text())["structure"]["launch"]["blockIdx.x"], 1)

    def test_fixture_mutations(self):
        for mutation in ("launch", "loop", "start", "transpose_B", "clear_accum", "policy", "C_col"):
            with self.subTest(mutation=mutation):
                obj = json.loads(self.artifact.read_text())
                structure = obj["structure"]
                loop = structure["body"][1]
                if mutation == "launch":
                    axes = structure["launch"]
                    axes["blockIdx.x"], axes["blockIdx.y"] = axes["blockIdx.y"], axes["blockIdx.x"]
                elif mutation == "loop":
                    loop[3] += 1
                elif mutation == "start":
                    starts = loop[4][0][1][1]
                    starts.reverse()
                else:
                    loop[4][-1][-1][mutation] = 1
                altered = self.out / "altered.json"
                altered.write_text(json.dumps(obj))
                result = self.check(altered)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("structural mismatch", result.stderr)
                changed = [line for line in result.stderr.splitlines()
                           if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
                self.assertFalse(any("fill" in line or "0.0" in line for line in changed))

    def test_live_transpose_slot(self):
        if CHECKOUT is None:
            self.skipTest("requires the pinned live source build")
        raw = self.out / "transposed.json"
        self.export(raw)
        obj = json.loads(raw.read_text())
        nodes = obj["tir"]["nodes"]
        call, = [n["data"] for n in nodes if n["type"] == "tirx.Call"
                 and nodes[n["data"]["op"]]["data"] == "tl.tileop.gemm"]
        argv = nodes[call["args"]]["data"]
        original = nodes[argv[4]]
        self.assertEqual(original["data"]["value"], 0)
        # Add a fresh node so other uses of the zero literal are untouched.
        nodes.append({**original, "data": {**original["data"], "value": 1}})
        argv[4] = len(nodes) - 1
        raw.write_text(json.dumps(obj))
        result = self.check(raw, live=True)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("structural mismatch", result.stderr)
        self.assertIn("transpose_B", result.stderr)

    def test_wrong_pin(self):
        for field, diagnostic in (("pin", "unexpected pin"), ("tvm", "unexpected TVM gitlink"),
                                  ("sha256", "fixture source identity")):
            with self.subTest(field=field):
                obj = json.loads(self.artifact.read_text())
                obj[field] = "unverified"
                altered = self.out / "wrong-pin.json"
                altered.write_text(json.dumps(obj))
                result = self.check(altered)
                self.assertEqual(result.returncode, 1)
                self.assertIn(diagnostic, result.stderr)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--checkout", required=True, type=Path)
    known, rest = args.parse_known_args()
    CHECKOUT = known.checkout
    unittest.main(argv=[sys.argv[0], *rest])
