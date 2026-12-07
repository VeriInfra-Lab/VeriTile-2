"""The counting-edge allowlist (§5.9 Q4 (b)) on synthetic Lean snippets."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_counting_edges import check

FILE = "bench/dist/tutorials/T99/Proofs/Edge.lean"
EDGE = """namespace VeriTile.Bench.T99
theorem delivered_edge : HB l h p i j := by
  apply CountingEdge.hb
  refine ⟨a,.complete t,b,.delivered a,1,.shmem .release,.ge,1,.shmem .acquire,?_⟩
end VeriTile.Bench.T99
"""
MARKER = """theorem marker_edge : HB l h p i j := by
  have e : CountingEdge l h p i j := ⟨a,e,b,.word w,1,?_⟩
  exact CountingEdge.hb e
"""
ALLOWED = {(FILE, "VeriTile.Bench.T99.delivered_edge", "delivery"): "test"}


class CountingEdges(unittest.TestCase):
    def tree(self, files):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        for relative, text in files.items():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text(text)
        return root

    def problems(self, text, allowed=ALLOWED, name=FILE):
        return check(self.tree({name: text}), allowed)

    def test_listed_construction_passes(self):
        self.assertEqual(self.problems(EDGE), [])

    def test_new_construction_fails(self):
        text = EDGE.replace("end VeriTile", MARKER + "end VeriTile")
        problems = self.problems(text)
        self.assertEqual(len(problems), 2, problems)  # the `have` and the `CountingEdge.hb` on it
        self.assertTrue(all("unreviewed" in p and "marker_edge" in p for p in problems), problems)

    def test_new_direct_disjunct_fails(self):
        text = EDGE + "theorem direct : DirectHB l h p i j := ⟨x,y,hx,hy,lt,Or.inr (Or.inr (Or.inr (Or.inr e)))⟩\n"
        self.assertEqual(self.problems(text), [f"{FILE}:6: unreviewed unclassified counting edge in direct"])

    def test_other_disjuncts_and_binders_pass(self):
        text = EDGE + ("theorem later : DirectHB l h p i j := ⟨x,y,hx,hy,lt,.inr (.inr (.inr (.inr (.inr e))))⟩\n"
                       "theorem use (edge : CountingEdge l h p i j) : True := trivial\n"
                       "example : P := by right; right; right\n")
        self.assertEqual(self.problems(text), [])

    def test_comment_and_string_pass(self):
        text = EDGE + '-- apply CountingEdge.hb\n/- have e : CountingEdge l h p i j -/\ndef s := "CountingEdge.hb"\n'
        self.assertEqual(self.problems(text), [])

    def test_moved_lines_pass(self):
        text = EDGE.replace("theorem delivered_edge", "theorem helper : True := trivial\n\n\ntheorem delivered_edge")
        self.assertEqual(self.problems(text), [])

    def test_renamed_declaration_fails(self):
        problems = self.problems(EDGE.replace("delivered_edge", "renamed_edge"))
        self.assertEqual(problems, [
            f"{FILE}:3: unreviewed delivery counting edge in VeriTile.Bench.T99.renamed_edge",
            f"{FILE}: allowlisted delivery counting edge in VeriTile.Bench.T99.delivered_edge not found"])

    def test_removed_entry_fails(self):
        self.assertEqual(self.problems("namespace VeriTile.Bench.T99\nend VeriTile.Bench.T99\n"), [
            f"{FILE}: allowlisted delivery counting edge in VeriTile.Bench.T99.delivered_edge not found"])

    def test_tests_are_out_of_scope(self):
        self.assertEqual(self.problems(EDGE, {}, "tests/lean/dist/Edge.lean"), [])
        self.assertEqual(self.problems(EDGE, {}, "bench/dist/tests/Edge.lean"), [])


if __name__ == "__main__":
    unittest.main()
