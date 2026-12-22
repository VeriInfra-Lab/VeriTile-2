#!/usr/bin/env python3
"""Unit tests for scripts/check_tilescale_pins.py (#2602)."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import scripts.check_tilescale_pins as ctp

THIRD_SHA = "deadbeef0123456789abcdef0123456789abcdef"


def make_fixture(tmp_path):
    """Create a minimal clean repo fixture with only the two approved TileScale pins."""
    root = Path(tmp_path)
    for rel in (ctp.VERSION_TABLE, ctp.GPURUN_ENV, ctp.TARGETS_TSV):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ctp.ROOT / rel, dst)

    sample_batch = root / ctp.BATCHES_DIR / "sample-tilescale-001" / "batch.json"
    sample_batch.parent.mkdir(parents=True, exist_ok=True)
    sample_batch.write_text(
        json.dumps({"requires": {"env": "tilescale", "gpus": 2}}),
        encoding="utf-8",
    )

    sample_doc = root / "documents" / "sample_ref.md"
    sample_doc.parent.mkdir(parents=True, exist_ok=True)
    sample_doc.write_text(
        "See https://github.com/tile-ai/tilescale/blob/"
        f"{ctp.ALLOWED_TILESCALE_PINS[0]}/docs/distributed_api_reference.md "
        f"and tile-ai/tilescale@{ctp.ALLOWED_TILESCALE_PINS[1]}.\n",
        encoding="utf-8",
    )
    return root


class CheckTileScalePinsTests(unittest.TestCase):
    def test_repo_passes(self):
        self.assertEqual(ctp.check(ctp.ROOT), [])

    def test_fixture_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            self.assertEqual(ctp.check(root), [])

    def test_third_pin_in_blob_url_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            doc = root / "documents" / "sample_ref.md"
            doc.write_text(
                doc.read_text(encoding="utf-8")
                + f"Extra: https://github.com/tile-ai/tilescale/blob/{THIRD_SHA}/README.md\n",
                encoding="utf-8",
            )
            errors = ctp.check(root)
            self.assertTrue(
                any(THIRD_SHA in e and "third TileScale pin" in e for e in errors),
                errors,
            )

    def test_third_pin_in_at_citation_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            doc = root / "documents" / "sample_ref.md"
            doc.write_text(
                doc.read_text(encoding="utf-8") + f"Pin: tile-ai/tilescale@{THIRD_SHA[:8]}.\n",
                encoding="utf-8",
            )
            errors = ctp.check(root)
            self.assertTrue(
                any(THIRD_SHA[:8] in e and "third TileScale pin" in e for e in errors),
                errors,
            )

    def test_third_pin_in_gpurun_env_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            env_py = root / ctp.GPURUN_ENV
            text = env_py.read_text(encoding="utf-8")
            mutated = text.replace(
                "    'tilescale-deepep': ('tilelang', 'git9ba8a60', False),\n",
                "    'tilescale-deepep': ('tilelang', 'git9ba8a60', False),\n"
                f"    'tilescale-next': ('tilelang', 'git{THIRD_SHA[:7]}', False),\n",
                1,
            )
            self.assertNotEqual(mutated, text)
            env_py.write_text(mutated, encoding="utf-8")
            errors = ctp.check(root)
            self.assertTrue(
                any("tilescale-next" in e for e in errors),
                errors,
            )

    def test_third_pin_replacing_gpurun_pin_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            env_py = root / ctp.GPURUN_ENV
            text = env_py.read_text(encoding="utf-8")
            mutated = text.replace("git71e7145", f"git{THIRD_SHA[:7]}", 1)
            self.assertNotEqual(mutated, text)
            env_py.write_text(mutated, encoding="utf-8")
            errors = ctp.check(root)
            self.assertTrue(
                any(THIRD_SHA[:7] in e and "third TileScale pin" in e for e in errors),
                errors,
            )

    def test_third_pin_in_version_table_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            vt = root / ctp.VERSION_TABLE
            text = vt.read_text(encoding="utf-8")
            mutated = text.replace(
                "| TileScale (API pin) |",
                f"| TileScale (third pin) | `{THIRD_SHA}` | `0.0.3+cuda.git{THIRD_SHA[:8]}` | `mismatch` | Extra pin. |\n"
                "| TileScale (API pin) |",
                1,
            )
            self.assertNotEqual(mutated, text)
            vt.write_text(mutated, encoding="utf-8")
            errors = ctp.check(root)
            self.assertTrue(
                any(THIRD_SHA in e and "third TileScale pin" in e for e in errors),
                errors,
            )

    def test_third_pin_in_targets_tsv_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            tsv = root / ctp.TARGETS_TSV
            tsv.write_text(
                tsv.read_text(encoding="utf-8")
                + f"K-D\tTileScale\thttps://github.com/tile-ai/tilescale\t{THIRD_SHA}\texamples/x.py\textra target\n",
                encoding="utf-8",
            )
            errors = ctp.check(root)
            self.assertTrue(
                any(THIRD_SHA in e and "third TileScale pin" in e for e in errors),
                errors,
            )

    def test_third_env_in_batch_json_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            bj = root / ctp.BATCHES_DIR / "sample-tilescale-001" / "batch.json"
            bj.write_text(
                json.dumps({"requires": {"env": "tilescale-v3", "gpus": 2}}),
                encoding="utf-8",
            )
            errors = ctp.check(root)
            self.assertTrue(
                any("tilescale-v3" in e for e in errors),
                errors,
            )

    def test_missing_declared_limit_section_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_fixture(tmp)
            vt = root / ctp.VERSION_TABLE
            text = vt.read_text(encoding="utf-8")
            mutated = text.replace("## Declared limit: two TileScale pins (#2602)", "## Notes")
            self.assertNotEqual(mutated, text)
            vt.write_text(mutated, encoding="utf-8")
            errors = ctp.check(root)
            self.assertTrue(
                any("missing `## Declared limit: two TileScale pins (#2602)` section" in e for e in errors),
                errors,
            )


if __name__ == "__main__":
    unittest.main()
