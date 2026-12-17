"""Mutate each input to the A0.2 correspondence gate independently."""
import unittest

from . import check_correspondence_corpus as corpus


class Corpus(unittest.TestCase):
    def test_drift(self):
        manifest = corpus.CENSUS.read_text(encoding="utf-8")
        table = corpus.TABLE.read_text(encoding="utf-8")
        lean = corpus.quotes.OUTPUT.read_bytes()
        self.assertEqual(corpus.check(manifest, table, lean), 9)
        for label, changed in (
            ("body", lean.replace(b"T.gemm(A_shared, B_shared,", b"T.gemm(B_shared, A_shared,", 1)),
            ("admission", lean.replace(b"pinnedRoot6.accepted = false", b"pinnedRoot6.accepted = true")),
        ):
            with self.subTest(label):
                self.assertNotEqual(changed, lean)
                with self.assertRaisesRegex(ValueError, "transcription"):
                    corpus.check(manifest, table, changed)
        for changed in ("\n".join(table.splitlines()[:-1]), table + table.splitlines()[1],
                        table.replace("K-N,V3", "V3"), table.replace("excluded by T1", "accepted")):
            with self.subTest(changed[-50:]), self.assertRaisesRegex(ValueError, "corpus"):
                corpus.check(manifest, changed, lean)
        with self.assertRaisesRegex(ValueError, "fixture mismatch"):
            corpus.check(manifest.replace("examples/gemm/example_gemm.py", "examples/new.py"),
                         table, lean)
        with self.assertRaisesRegex(ValueError, "revision"):
            corpus.check(manifest.replace(corpus.quotes.PIN, "old"), table, lean)
