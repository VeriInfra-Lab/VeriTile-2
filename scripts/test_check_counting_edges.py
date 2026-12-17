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

    def problems(self, text, allowed=ALLOWED, name=FILE, extra=None):
        return check(self.tree({name: text, **(extra or {})}), allowed)

    def assertNew(self, construction):
        """`construction`, as a new declaration after the listed one, fails as one unreviewed edge."""
        problems = self.problems(EDGE + f"theorem added : HB l h p i j := by\n  {construction}\n")
        self.assertEqual(len(problems), 1, problems)
        self.assertRegex(problems[0], r"^bench/.*:\d+: unreviewed \w+ counting edge in added$")

    def test_listed_construction_passes(self):
        self.assertEqual(self.problems(EDGE), [])

    def test_new_construction_fails(self):
        text = EDGE.replace("end VeriTile", MARKER + "end VeriTile")
        problems = self.problems(text)
        self.assertEqual(len(problems), 2, problems)  # the ascription and the `CountingEdge.hb` on it
        self.assertTrue(all("unreviewed" in p and "marker_edge" in p for p in problems), problems)

    def test_new_direct_disjunct_fails(self):
        text = EDGE + "theorem direct : DirectHB l h p i j := ⟨x,y,hx,hy,lt,Or.inr (Or.inr (Or.inr (Or.inr e)))⟩\n"
        self.assertEqual(self.problems(text), [f"{FILE}:6: unreviewed unclassified counting edge in direct"])

    def test_new_forms_fail(self):
        for construction in (
                "exact .single ⟨x,y,hx,hy,lt,Or.inr <| Or.inr <| Or.inr <| Or.inr e⟩",
                "exact .single ⟨x,y,hx,hy,lt,Or.inr $ Or.inr $ Or.inr $ Or.inr e⟩",
                "right\n  right\n  right\n  right\n  exact e",
                "right <;> right <;> right <;> right",
                "iterate 4 right",
                "right; iterate 3 right",
                "apply Or.inr\n  apply Or.inr\n  apply Or.inr\n  apply Or.inr\n  exact e",
                "refine .inr ?_\n  refine .inr ?_\n  refine .inr ?_\n  refine .inr ?_\n  exact e",
                "exact Or.intro_right _ (Or.intro_right _ (Or.intro_right _ (Or.intro_right _ e)))",
                "exact (show CountingEdge l h p i j from ⟨a,e,b,.word w,1,?_⟩).hb",
                "exact (⟨a,e,b,.word w,1,?_⟩ : CountingEdge l h p i j).hb",
                "exact @VeriTile.Dist.CountingEdge.hb _ l h p i j ⟨a,e,b,.word w,1,?_⟩"):
            with self.subTest(construction=construction):
                self.assertNew(construction)

    def test_second_construction_in_listed_declaration_fails(self):
        text = EDGE.replace("?_⟩\n", "?_⟩\n  apply CountingEdge.hb\n  exact ⟨a,e,b,.delivered a,1,?_⟩\n")
        self.assertEqual(self.problems(text), [
            f"{FILE}:3: unreviewed delivery counting edge in VeriTile.Bench.T99.delivered_edge"])

    def test_ascribed_variable_counts_once(self):
        listed = {(FILE, "marker_edge", "marker"): "test", **ALLOWED}
        self.assertEqual(self.problems(EDGE + MARKER.replace("CountingEdge.hb e", "e.hb"), listed), [])

    def test_expected_count_per_key(self):
        # One key matched twice, as in the D1 sites: the result type and the `have` ascription.
        text = EDGE + ("theorem twice : CountingEdge l h p i j := by\n"
                       "  have e : CountingEdge l h p i j := ⟨a,e,b,.word w,1,?_⟩\n  exact e\n")
        key = (FILE, "twice", "marker")
        self.assertEqual(self.problems(text, {key: ("test", 2), **ALLOWED}), [])
        self.assertEqual(self.problems(text, {key: "test", **ALLOWED}),
                         [f"{FILE}:6: unreviewed marker counting edge in twice"])
        self.assertEqual(self.problems(text, {key: ("test", 3), **ALLOWED}),
                         [f"{FILE}: allowlisted marker counting edge in twice not found"])

    def test_shmem_signal_word_not_classed_as_marker(self):
        sig = ("theorem sig_edge : HB l h p i j := by\n"
               "  have e : CountingEdge l h p i j := ⟨a,e,b,.word w,1,.shmem .release,.eq,8,.shmem .acquire,?_⟩\n"
               "  exact e.hb\n")
        self.assertEqual(self.problems(EDGE + sig, {(FILE, "sig_edge", "signal"): "test", **ALLOWED}), [])
        problems = self.problems(EDGE + sig, {(FILE, "sig_edge", "marker"): "wrong", **ALLOWED})
        self.assertTrue(any("unreviewed signal counting edge in sig_edge" in p for p in problems), problems)

    def test_other_disjuncts_and_binders_pass(self):
        text = EDGE + ("theorem later : DirectHB l h p i j := ⟨x,y,hx,hy,lt,.inr (.inr (.inr (.inr (.inr e))))⟩\n"
                       "theorem use (edge : CountingEdge l h p i j) : True := trivial\n"
                       "example : P := by right; right; right\n"
                       "example : P := by iterate 5 right\n"
                       "example : P := by apply Or.inr\n  apply Or.inr\n  apply Or.inr\n  apply Or.inr\n  apply Or.inr\n"
                       "example : P := by rcases h with left|right <;> omega\n")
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

    def test_unimported_tests_are_out_of_scope(self):
        self.assertEqual(self.problems(EDGE, {}, "tests/lean/dist/Edge.lean"), [])

    def test_imported_tests_are_in_scope(self):
        user = "import tests.lean.dist.Middle\n"
        middle = "import Mathlib\nimport «tests».lean.dist.Edge\n"
        problems = self.problems(user, {}, "bench/dist/User.lean",
                                 {"tests/lean/dist/Middle.lean": middle, "tests/lean/dist/Edge.lean": EDGE})
        self.assertEqual(problems, [
            "tests/lean/dist/Edge.lean:3: unreviewed delivery counting edge in VeriTile.Bench.T99.delivered_edge"])


if __name__ == "__main__":
    unittest.main()
