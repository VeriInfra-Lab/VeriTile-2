#!/usr/bin/env python3
"""Unit tests for scripts/check_moe_coop_launch.py (DL-13 / #1698)."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_moe_coop_launch as checker  # noqa: E402


def _stage_minimal_repo(tmp_dir):
    tmp = Path(tmp_dir)
    needed = {checker.EVIDENCE_REL, checker.LEDGER_REL}
    for spec in checker.KERNEL_SPECS:
        needed.add(spec[2])
    for rel in needed:
        dst = tmp / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    return tmp


class MoeCoopLaunchTests(unittest.TestCase):
    def test_live_repo_passes(self):
        self.assertEqual(checker.check(ROOT), [])

    def test_rejects_missing_claim_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _stage_minimal_repo(tmp)
            doc = repo / checker.EVIDENCE_REL
            doc.write_text(doc.read_text().replace(checker.CLAIM_BOUNDARY, "omitted boundary"))
            errs = checker.check(repo)
            self.assertTrue(any("claim boundary" in e for e in errs), errs)

    def test_rejects_missing_cooperative_launch_only_in_ledger_row(self):
        for row_id in checker.AFFECTED_ROWS:
            with self.subTest(row=row_id), tempfile.TemporaryDirectory() as tmp:
                repo = _stage_minimal_repo(tmp)
                ledger = repo / checker.LEDGER_REL
                lines = ledger.read_text().splitlines()
                mutated = []
                for line in lines:
                    if line.startswith(f"| {row_id} "):
                        line = line.replace("cooperative launch only", "unrestricted launch")
                    mutated.append(line)
                ledger.write_text("\n".join(mutated) + "\n")
                errs = checker.check(repo)
                self.assertTrue(any(f"row {row_id}" in e and "cooperative launch only" in e for e in errs), errs)

    def test_rejects_missing_call_site_in_evidence_doc(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _stage_minimal_repo(tmp)
            doc = repo / checker.EVIDENCE_REL
            doc.write_text(doc.read_text().replace("`L308`", "`L999`"))
            errs = checker.check(repo)
            self.assertTrue(any("L308" in e for e in errs), errs)

    def test_rejects_missing_fallback_condition(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _stage_minimal_repo(tmp)
            doc = repo / checker.EVIDENCE_REL
            lines = doc.read_text().splitlines()
            mutated = [
                line.replace("unsafe_barrier_on_this_grid", "fallback_removed")
                if line.startswith("| D4 |") else line
                for line in lines
            ]
            doc.write_text("\n".join(mutated) + "\n")
            errs = checker.check(repo)
            self.assertTrue(any("unsafe_barrier_on_this_grid" in e for e in errs), errs)

    def test_rejects_source_line_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _stage_minimal_repo(tmp)
            d5_src = repo / "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py"
            d5_src.write_text(d5_src.read_text().replace("launch_cooperative_grid_options()", "no_coop_options()"))
            errs = checker.check(repo)
            self.assertTrue(any("moe_reduce_ar.py" in e and "L688" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
