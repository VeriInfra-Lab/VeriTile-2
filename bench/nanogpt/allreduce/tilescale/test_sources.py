"""Unit tests for TileScale DDP allreduce source correspondence and pinned blob checks."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_sources as cs


class TestTileScaleAllReduceSources(unittest.TestCase):
    def setUp(self) -> None:
        self.py_bytes = cs.PY_SOURCE.read_bytes()
        self.py_text = self.py_bytes.decode("utf-8")
        self.lean_text = cs.LEAN_KERNELS.read_text(encoding="utf-8")

    def test_pinned_blob_sha(self) -> None:
        self.assertEqual(cs.git_blob_sha(self.py_bytes), cs.PINNED_BLOB_SHA)
        cs.check_pinned_blob(self.py_bytes)

    def test_correspondence_passes(self) -> None:
        cs.check_correspondence(self.py_text, self.lean_text)

    def test_self_test_controls(self) -> None:
        n = cs.run_self_tests(self.py_bytes, self.py_text, self.lean_text)
        self.assertGreaterEqual(n, 9)

    def test_main_self_test_exit_zero(self) -> None:
        self.assertEqual(cs.main(["--self-test"]), 0)

    def test_live_tir_status_nonempty(self) -> None:
        status = cs.live_tir_export_status()
        self.assertTrue(status)
        self.assertIn("TIR", status)


if __name__ == "__main__":
    unittest.main()
