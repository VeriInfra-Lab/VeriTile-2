#!/usr/bin/env python3
"""Unit tests for scripts/check_version_table.py (#1696)."""
from pathlib import Path
import re
import shutil
import tempfile
import unittest

import scripts.check_version_table as cvt

READ_FILES = (
    cvt.VERSION_TABLE,
    cvt.PRIMITIVE_SOURCES,
    cvt.LITMUS_TABLE,
    cvt.TILELANG_SUBSET,
    cvt.GPURUN_ENV,
    cvt.LEAN_TOOLCHAIN,
    cvt.LAKE_MANIFEST,
    cvt.SETUP_COMPARATOR,
    cvt.DIST_REPORT,
    cvt.SEQ_REPORT,
    cvt.TILELANG_REPORT,
)


def make_fixture(tmp_path):
    """Copy cited source files and stub relative link targets into tmp_path."""
    root = Path(tmp_path)
    for rel in READ_FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cvt.ROOT / rel, dst)
    vt_text = (root / cvt.VERSION_TABLE).read_text(encoding="utf-8")
    vt_dir = (root / cvt.VERSION_TABLE).parent
    for match in cvt.LINK_RE.finditer(vt_text):
        href = match.group(1).strip("<>").split("#", 1)[0]
        if not href or "://" in href or href.startswith("/"):
            continue
        target = (vt_dir / href).resolve()
        if target.is_relative_to(root.resolve()) and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("stub\n", encoding="utf-8")
    return root


class CheckVersionTableTests(unittest.TestCase):
    def test_repo_passes(self):
        self.assertEqual(cvt.check(cvt.ROOT), [])

    def test_fixture_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            self.assertEqual(cvt.check(root), [])

    def test_missing_version_table_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            (root / cvt.VERSION_TABLE).unlink()
            errors = cvt.check(root)
            self.assertTrue(any("missing canonical version table" in e for e in errors), errors)

    def test_missing_claim_boundary_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            vt = root / cvt.VERSION_TABLE
            vt.write_text(vt.read_text(encoding="utf-8").replace(cvt.CLAIM_BOUNDARY, "Other."), encoding="utf-8")
            errors = cvt.check(root)
            self.assertTrue(any("claim boundary" in e for e in errors), errors)

    def test_empty_mismatch_consequence_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            vt = root / cvt.VERSION_TABLE
            lines = vt.read_text(encoding="utf-8").splitlines()
            mutated = []
            done = False
            for line in lines:
                if not done and "`mismatch`" in line and line.startswith("| NVSHMEM device headers"):
                    parts = line.split("|")
                    parts[-2] = " — "
                    line = "|".join(parts)
                    done = True
                mutated.append(line)
            self.assertTrue(done)
            vt.write_text("\n".join(mutated) + "\n", encoding="utf-8")
            errors = cvt.check(root)
            self.assertTrue(any("empty or placeholder consequence" in e for e in errors), errors)

    def test_broken_version_pin_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            vt = root / cvt.VERSION_TABLE
            text = vt.read_text(encoding="utf-8")
            self.assertIn("`3.7.1` (patched bundled Triton", text)
            vt.write_text(
                text.replace("`3.7.1` (patched bundled Triton", "`3.6.0` (patched bundled Triton", 1),
                encoding="utf-8",
            )
            errors = cvt.check(root)
            self.assertTrue(any("missing '3.7.1'" in e for e in errors), errors)

    def test_broken_commit_hash_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            vt = root / cvt.VERSION_TABLE
            text = vt.read_text(encoding="utf-8")
            old = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"
            new = "0000000000000000000000000000000000000000"
            self.assertIn(old, text)
            vt.write_text(text.replace(old, new), encoding="utf-8")
            errors = cvt.check(root)
            self.assertTrue(any(old in e for e in errors), errors)

    def test_mismatch_downgraded_to_match_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            vt = root / cvt.VERSION_TABLE
            text = vt.read_text(encoding="utf-8")
            mutated = re.sub(
                r"(\| CUDA C\+\+ memory model / libcu\+\+[^\n]*\| )`mismatch`( \|)",
                r"\1`match`\2",
                text,
                count=1,
            )
            self.assertNotEqual(mutated, text)
            vt.write_text(mutated, encoding="utf-8")
            errors = cvt.check(root)
            self.assertTrue(any("libcu++ row must have status `mismatch`" in e for e in errors), errors)

    def test_missing_primitive_sources_item5_link_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            ps = root / cvt.PRIMITIVE_SOURCES
            text = ps.read_text(encoding="utf-8")
            mutated = text.replace("[VersionTable.md](VersionTable.md)", "VersionTable")
            self.assertNotEqual(mutated, text)
            ps.write_text(mutated, encoding="utf-8")
            errors = cvt.check(root)
            self.assertTrue(any("§10 item 5 must link" in e for e in errors), errors)

    def test_lean_toolchain_drift_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            (root / cvt.LEAN_TOOLCHAIN).write_text("leanprover/lean4:v4.30.0\n", encoding="utf-8")
            errors = cvt.check(root)
            self.assertTrue(any("v4.30.0" in e for e in errors), errors)

    def test_broken_relative_link_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            vt = root / cvt.VERSION_TABLE
            vt.write_text(
                vt.read_text(encoding="utf-8") + "\nSee [missing](DoesNotExist.md).\n",
                encoding="utf-8",
            )
            errors = cvt.check(root)
            self.assertTrue(any("broken relative link DoesNotExist.md" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
