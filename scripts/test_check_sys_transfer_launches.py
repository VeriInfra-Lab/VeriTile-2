"""The ML1 site list (LIT-c10, #1462) on synthetic Lean files and one mutation of the real list."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_sys_transfer_launches import ROOT, allowlist, check

PROGRAM = "bench/dist/x/K/Program.lean"
LAUNCH = "bench/dist/x/K/Launch.lean"
PROGRAM_TEXT = """namespace K
def put : Event := .initiate ⟨[a], [b], true, some ⟨.delivered r, .add, 1, .shmem .release⟩⟩
def cas : Event := .access .update f (.atomic .sys .release)
end K
"""
LAUNCH_TEXT = """import bench.dist.x.K.Program
namespace K
def launch (w : CellWrites) : Launch Nat where
  program := prog
  reach := .ownRank
  cells := w
-- reach := .ownRank in a comment is not a launch
theorem uses (reach : ShmemReach) : P (f (reach := reach)) := sorry
def global (w : CellWrites) : Launch Nat where
  program := prog
  reach := .global
end K
"""
LISTED = {("launch", LAUNCH, "K.launch"): "test"}


class SysTransferLaunches(unittest.TestCase):
    def tree(self, files):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        for relative, text in files.items():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text(text)
        return root

    def run_check(self, files, listed=LISTED):
        problems, notes, hits = check(self.tree(files), listed)
        return problems, notes, [(k, f, d) for k, f, d, _, _ in hits]

    def test_listed_launch_passes(self):
        problems, notes, hits = self.run_check({PROGRAM: PROGRAM_TEXT, LAUNCH: LAUNCH_TEXT})
        self.assertEqual((problems, notes), ([], []))
        self.assertEqual(hits, [("launch", LAUNCH, "K.launch")])

    def test_mutation_global_to_own_rank_fails(self):
        text = LAUNCH_TEXT.replace("reach := .global", "reach := .ownRank")
        problems, _, _ = self.run_check({PROGRAM: PROGRAM_TEXT, LAUNCH: text})
        self.assertEqual(len(problems), 1, problems)
        self.assertRegex(problems[0], r"^bench/dist/x/K/Launch\.lean:11: unlisted launch site in K\.global ")

    def test_quantified_reach_counts(self):
        text = LAUNCH_TEXT.replace("reach := .global", "reach := r")
        problems, _, _ = self.run_check({PROGRAM: PROGRAM_TEXT, LAUNCH: text})
        self.assertEqual(len(problems), 1, problems)

    def test_needs_both_sys_and_transfer(self):
        for drop in (".atomic .sys .release", ".initiate ⟨[a], [b], true, some ⟨.delivered r, .add, 1, .shmem .release⟩⟩"):
            problems, notes, hits = self.run_check({PROGRAM: PROGRAM_TEXT.replace(drop, "x"), LAUNCH: LAUNCH_TEXT})
            self.assertEqual((problems, hits), ([], []))
            self.assertEqual(len(notes), 1, notes)  # the listed site is gone

    def test_sys_completion_inline_and_through_bump(self):
        text = """namespace T
def put (s d g : Addr) : Transfer :=
  ⟨[s], [d], Bool.true, some ⟨.word g, .set, 1, .atomic .sys .release⟩⟩
def sig : Bump := ⟨.word g, .set, 1, .atomic .sys .release⟩
def t2 : Transfer := ⟨[pS],[pD],false,some sig⟩
def t3 : Transfer := { src := [], dst := [p], nbi := true, completion := some ⟨c, .add, 1, .atomic .sys .release⟩ }
def ok : Transfer := ⟨[s], [d], true, some ⟨.word g, .set, 1, .shmem .release⟩⟩
end T
"""
        problems, _, hits = self.run_check({"tests/lean/dist/T.lean": text}, {})
        self.assertEqual(hits, [("sys-completion", "tests/lean/dist/T.lean", f"T.{d}") for d in ("put", "t2", "t3")])
        self.assertEqual(len(problems), 3, problems)

    def test_closed_completion_forms(self):
        """Each form is listed with `.sys` and not after the mutation to `.gpu`."""
        forms = {
            "param_bump": "def sysDone (g : Addr) : Bump := ⟨.word g, .set, 1, .atomic .sys .release⟩\n"
                          "def t : Transfer := ⟨[a], [b], true, some (sysDone g)⟩",
            "var_src": "def t (src : List Addr) : Transfer := ⟨src, [d], true, some ⟨.word g, .set, 1, .atomic .sys .release⟩⟩",
            "mode_def": "def rel : Mode := .atomic .sys .release\n"
                        "def t : Transfer := ⟨[a], [b], true, some ⟨.word g, .set, 1, rel⟩⟩",
            "struct_bump": "def t : Transfer := ⟨[a], [b], true,\n"
                           "  some { counter := .word g, op := .set, amount := 1, mode := .atomic .sys .release }⟩",
        }
        for label, body in forms.items():
            with self.subTest(label):
                text = f"namespace T\n{body}\nend T\n"
                _, _, hits = self.run_check({"tests/lean/dist/T.lean": text}, {})
                self.assertEqual(hits, [("sys-completion", "tests/lean/dist/T.lean", "T.t")])
                _, _, hits = self.run_check({"tests/lean/dist/T.lean": text.replace(".sys", ".gpu")}, {})
                self.assertEqual(hits, [])

    def test_closed_launch_forms(self):
        """`{ base with reach := … }` and the intra-node source spellings, each with a mutation."""
        with_launch = LAUNCH_TEXT.replace("end K", "def derived (r : ShmemReach) : Launch Nat := { launch w with reach := r }\nend K")
        problems, _, _ = self.run_check({PROGRAM: PROGRAM_TEXT, LAUNCH: with_launch})
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("in K.derived", problems[0])
        problems, _, _ = self.run_check({PROGRAM: PROGRAM_TEXT, LAUNCH: with_launch.replace("reach := r }", "reach := .global }")})
        self.assertEqual(problems, [])
        for spelling in ('dl.notify(p, peer, 1, comm_scope="intra_node")', "barrier_all_intra_node_atomic_cas_block(f)"):
            with self.subTest(spelling):
                program = PROGRAM_TEXT.replace(".atomic .sys .release", f"triton {{ {spelling} }}")
                problems, notes, _ = self.run_check({PROGRAM: program, LAUNCH: LAUNCH_TEXT})
                self.assertEqual((problems, notes), ([], []))
                mutated = program.replace("intra_node", "gpu_only")
                problems, notes, _ = self.run_check({PROGRAM: mutated, LAUNCH: LAUNCH_TEXT})
                self.assertEqual(len(notes), 1, notes)

    def test_real_tree_mutation(self):
        """Dropping the D3 entry from the real list leaves exactly that site unlisted."""
        listed = allowlist()
        key = ("launch", "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/RepairedModel.lean",
               "VeriTile.Bench.MoeAllToAllInterNode.RepairedModel.d3Launch")
        self.assertIn(key, listed)
        del listed[key]
        problems, notes, _ = check(ROOT, listed)
        self.assertEqual(notes, [])
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("unlisted launch site in VeriTile.Bench.MoeAllToAllInterNode.RepairedModel.d3Launch", problems[0])


if __name__ == "__main__":
    unittest.main()
