"""Unit and drift-detection tests for scripts/eval/cost_stats.py and reuse_rate.py."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
EVAL_DIR = SCRIPTS_DIR / "eval"
for path in (str(SCRIPTS_DIR), str(EVAL_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import check_ledger_summary  # noqa: E402
import check_source_trust  # noqa: E402
import cost_stats  # noqa: E402
import reuse_rate  # noqa: E402


class CommentStripperTests(unittest.TestCase):
    def test_nested_block_comments_line_comments_and_strings(self):
        sample = "\n".join(
            [
                "import VeriTile.Core -- import Fake.Mod",
                "/- outer comment",
                "   /- nested comment with \"unclosed quote",
                "      theorem fake_nested : True := trivial -/",
                "   theorem fake_outer : True := trivial",
                "-/",
                'def msg : String := "theorem fake_in_string -- not a comment"',
                "@[simp] private theorem real_thm : True := trivial",
                "noncomputable lemma real_lem : True := trivial",
                "#axiomsClean real_thm",
                "-- #axiomsClean commented_out",
            ]
        )
        stripped = reuse_rate.strip_lean_comments(sample)
        self.assertEqual(len(stripped.splitlines()), len(sample.splitlines()))
        self.assertEqual(reuse_rate.IMPORT_RE.findall(stripped), ["VeriTile.Core"])
        self.assertEqual(len(reuse_rate.THEOREM_RE.findall(stripped)), 2)
        self.assertEqual(len(reuse_rate.DEF_RE.findall(stripped)), 1)
        self.assertEqual(len(reuse_rate.AXIOMS_CLEAN_RE.findall(stripped)), 1)


class SyntheticReuseTests(unittest.TestCase):
    def _write(self, root: Path, rel: str, content: str) -> None:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content + "\n", encoding="utf-8")

    def test_synthetic_pairs_and_pr2312_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(
                root,
                "VeriTile/Core.lean",
                "def coreHelper : Nat := 1\ntheorem core_ok : coreHelper = 1 := rfl",
            )
            self._write(
                root,
                "bench/nanogpt/demo/Spec.lean",
                "import VeriTile.Core\ndef specFn (x : Nat) := x\ntheorem spec_id (x : Nat) : specFn x = x := rfl",
            )
            self._write(
                root,
                "bench/nanogpt/demo/triton/Correct.lean",
                "import bench.nanogpt.demo.Spec\ntheorem tri_ok : True := trivial",
            )
            self._write(
                root,
                "bench/nanogpt/demo/tilelang/Correct.lean",
                "import bench.nanogpt.demo.Spec\n/- theorem ignored : True := trivial -/\ntheorem tl_ok : True := trivial\ntheorem tl_ok2 : True := trivial",
            )
            self._write(
                root,
                "bench/examples/SoftmaxStable/RealCorrect.lean",
                "import VeriTile.Core\ndef smSpec := 0\ntheorem sm_correct : smSpec = 0 := rfl",
            )

            # Without #2312 Reuse.lean: pending status and exact demo pair counts.
            before = reuse_rate.collect_reuse(root)
            self.assertEqual(before["landed_pair_count"], 1)
            self.assertFalse(before["pr2312_softmax"]["present"])
            self.assertEqual(before["pr2312_softmax"]["status"], "pending #2312 landing")
            self.assertIsNone(before["pr2312_softmax"]["tilelang_code_lines"])

            demo = before["pairs"][0]
            self.assertEqual(demo["name"], "nanogpt/demo")
            self.assertEqual(demo["direct_shared_lines"], 3)
            self.assertEqual(demo["direct_shared_theorems"], 1)
            self.assertEqual(demo["tilelang_code_lines"], 3)
            self.assertEqual(demo["tilelang_theorems"], 2)
            self.assertEqual(demo["tilelang_direct_line_share_pct"], 50.0)
            self.assertEqual(demo["tilelang_direct_thm_share_pct"], 33.3)
            self.assertEqual(demo["shared_veritile_mod_count"], 1)

            # Add synthetic #2312 Reuse.lean: automatically detected and counted.
            self._write(
                root,
                "bench/tilelang/examples/softmax/Reuse.lean",
                "\n".join(
                    [
                        "import bench.examples.SoftmaxStable.RealCorrect",
                        "theorem tl_sm_reuse : smSpec = 0 := sm_correct",
                    ]
                ),
            )
            after = reuse_rate.collect_reuse(root)
            self.assertEqual(after["landed_pair_count"], 2)
            pr = after["pr2312_softmax"]
            self.assertTrue(pr["present"])
            self.assertTrue(pr["reuse_file_present"])
            self.assertEqual(pr["status"], "landed")
            self.assertEqual(pr["reuse_file_code_lines"], 2)
            self.assertEqual(pr["reuse_file_theorems"], 1)
            self.assertEqual(pr["direct_shared_lines"], 3)
            self.assertEqual(pr["direct_shared_theorems"], 1)
            self.assertEqual(pr["tilelang_direct_line_share_pct"], 60.0)
            self.assertEqual(pr["tilelang_direct_thm_share_pct"], 50.0)

            # Verify CLI --json output on synthetic root.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = reuse_rate.main(["--json", "--root", str(root)])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["landed_pair_count"], 2)


class RealRepoEvaluationTablesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = cost_stats.collect_all(ROOT)
        cls.rendered = cost_stats.render_markdown(cls.data)
        cls.doc_path = ROOT / "documents/eval/EvaluationTables.md"

    def test_evaluation_tables_matches_regeneration_byte_for_byte(self):
        self.assertTrue(self.doc_path.is_file(), "EvaluationTables.md must exist")
        self.assertEqual(
            self.doc_path.read_bytes(),
            self.rendered.encode("utf-8"),
            "documents/eval/EvaluationTables.md is out of date; run cost_stats.py --write",
        )

    def test_cli_check_passes_on_real_doc(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cost_stats.main(["--check", "--root", str(ROOT)])
        self.assertEqual(rc, 0)
        self.assertIn("up to date:", buf.getvalue())

    def test_red_mutating_any_number_breaks_check(self):
        original = self.rendered
        rendered_bytes = original.encode("utf-8")
        # Mutate distinct numeric cells across every major evaluation table.
        targets = [
            (
                f"| **Total** | **{self.data['coverage']['total_rows']}** |",
                f"| **Total** | **{self.data['coverage']['total_rows'] + 1}** |",
            ),
            (
                f"| **Total** | **{self.data['coverage']['findings']['total']}** |",
                f"| **Total** | **{self.data['coverage']['findings']['total'] + 1}** |",
            ),
            (
                f"- **E.2 tally ({self.data['mutants']['total_proposals']} proposals):**",
                f"- **E.2 tally ({self.data['mutants']['total_proposals'] + 1} proposals):**",
            ),
            (
                f"| **Total** | **{self.data['gpu_vs_verifier']['seq_full_001']['total']['cases']}** |",
                f"| **Total** | **{self.data['gpu_vs_verifier']['seq_full_001']['total']['cases'] + 1}** |",
            ),
            (
                f"| **Total** | **{self.data['lean_census']['total']['files']:,}** |",
                f"| **Total** | **{self.data['lean_census']['total']['files'] + 1:,}** |",
            ),
            (
                f"| Frozen signed statements (`FrozenStatements.tsv`) | {self.data['trust_base']['frozen_statements_total']:,} |",
                f"| Frozen signed statements (`FrozenStatements.tsv`) | {self.data['trust_base']['frozen_statements_total'] + 1:,} |",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_doc = Path(tmp) / "EvaluationTables.md"
            # Missing output file must fail.
            rc, msg = cost_stats.check_output(tmp_doc, rendered_bytes, root=ROOT)
            self.assertEqual(rc, 1)
            self.assertIn("missing generated file", msg)

            for idx, (before_str, after_str) in enumerate(targets):
                self.assertIn(before_str, original)
                mutated = original.replace(before_str, after_str, 1)
                self.assertNotEqual(mutated, original)
                tmp_doc.write_text(mutated, encoding="utf-8")
                if idx == 0:
                    # Full end-to-end CLI `--check` RED verification on mutated copy.
                    err_buf = io.StringIO()
                    with contextlib.redirect_stderr(err_buf):
                        rc = cost_stats.main(
                            ["--check", "--root", str(ROOT), "--output", str(tmp_doc)]
                        )
                    self.assertEqual(rc, 1)
                    self.assertIn("drift detected", err_buf.getvalue())
                else:
                    rc, msg = cost_stats.check_output(tmp_doc, rendered_bytes, root=ROOT)
                    self.assertEqual(rc, 1, f"drift not caught for {before_str!r}")
                    self.assertIn("drift detected", msg)

    def test_agrees_with_check_ledger_summary(self):
        ledger_text = (ROOT / "documents/TargetLedger.md").read_text(encoding="utf-8")
        self.assertEqual(check_ledger_summary.check_summary(ledger_text), [])
        self.assertEqual(check_ledger_summary.check_findings(ledger_text), [])

        cov = self.data["coverage"]
        self.assertEqual(
            cov["total_rows"], sum(g["rows"] for g in cov["groups"])
        )
        self.assertEqual(
            cov["total_rows"], sum(cov["totals_by_result"].values())
        )
        self.assertEqual(
            cov["total_rows"], sum(cov["connected_counts"].values())
        )
        self.assertEqual(cov["main26"]["total"], len(check_source_trust.ROWS))

        # Verify against TargetLedger.md Findings summary table directly.
        found_tables = list(check_ledger_summary.tables(ledger_text.splitlines()))
        findings_tbl = next(
            body for _, h, body in found_tables if h[:2] == ["Finding class", "Count"]
        )
        for row in findings_tbl[:-1]:
            cls_name = row[0].strip("`")
            expected_count = int(check_ledger_summary.strip_emphasis(row[1]))
            self.assertEqual(cov["findings"]["by_class"][cls_name], expected_count)
        expected_total = int(check_ledger_summary.strip_emphasis(findings_tbl[-1][1]))
        expected_bug = int(
            re.match(r"^\d+", check_ledger_summary.strip_emphasis(findings_tbl[-1][2])).group(0)
        )
        self.assertEqual(cov["findings"]["total"], expected_total)
        self.assertEqual(cov["findings"]["paper_bug_table_total"], expected_bug)

    def test_agrees_with_frozen_tables_and_source_trust(self):
        trb = self.data["trust_base"]
        frozen_stmts = check_ledger_summary.read_frozen_statements(
            ROOT / "documents/dist/FrozenStatements.tsv"
        )
        frozen_defs = check_ledger_summary.read_frozen_definitions(
            ROOT / "documents/dist/FrozenDefinitions.tsv"
        )
        self.assertEqual(trb["frozen_statements_total"], len(frozen_stmts))
        self.assertEqual(
            sum(trb["frozen_statements_by_prefix"].values()), len(frozen_stmts)
        )
        self.assertEqual(trb["frozen_definitions_total"], len(frozen_defs))

        dist_clients = check_source_trust.clients(
            (ROOT / "documents/dist/FrozenStatements.tsv").read_text(encoding="utf-8")
        )
        self.assertEqual(trb["source_trust_signed_clients"], len(dist_clients))
        self.assertEqual(trb["source_trust_ledger_rows"], len(check_source_trust.ROWS))
        self.assertEqual(
            trb["source_trust_clients_printing_none"]
            + trb["source_trust_clients_printing_assumptions"],
            trb["source_trust_signed_clients"],
        )

    def test_agrees_with_mutant_proposals(self):
        proposals = json.loads(
            (ROOT / "experiments/eval/mutants/proposals.json").read_text(encoding="utf-8")
        )
        mut = self.data["mutants"]
        self.assertEqual(mut["total_proposals"], len(proposals))
        self.assertEqual(len(mut["rows"]), len(proposals))
        self.assertEqual(sum(mut["by_e2_verdict"].values()), len(proposals))

    def test_reuse_is_consistent_with_pr2312_presence(self):
        pr = self.data["reuse"]["pr2312_softmax"]
        reuse_file = ROOT / reuse_rate.PR2312_REUSE_PATH
        self.assertEqual(pr["reuse_file_present"], reuse_file.is_file())
        if not reuse_file.is_file():
            self.assertEqual(pr["status"], "pending #2312 landing")
            self.assertIn("pending #2312 landing", self.rendered)
        else:
            self.assertEqual(pr["status"], "landed")
            self.assertIsNotNone(pr["reuse_file_code_lines"])

    def test_prospective_boundaries_and_no_local_leaks(self):
        self.assertIn("not recorded in repository state", self.rendered)
        forbidden = (
            "/" + "home/",
            "/" + "dev/" + "shm/",
            "/" + "tmp/",
            "local" + "host",
        )
        for token in forbidden:
            self.assertNotIn(token, self.rendered)


if __name__ == "__main__":
    unittest.main()
