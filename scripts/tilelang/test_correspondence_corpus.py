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

    def test_other_clients(self):
        inputs = (corpus.CENSUS.read_text(encoding="utf-8"),
                  corpus.TABLE.read_text(encoding="utf-8"), corpus.quotes.OUTPUT.read_bytes())
        files = dict(corpus.client_sources())
        corpus.check(*inputs, files.items())
        for client, root_idx in corpus.COPIES.items():
            path, def_name = client.split("::")
            if root_idx == 9:
                changed = files[path].replace("num_stages = 2;", "num_stages = 3;", 1)
            else:
                marker = f"def {def_name} : Program"
                pos = files[path].index(marker)
                swz = files[path].index("T.use_swizzle(10);", pos)
                changed = files[path][:swz] + "T.use_swizzle(8);" + files[path][swz + len("T.use_swizzle(10);"):]
            self.assertNotEqual(changed, files[path])
            with self.subTest(client), self.assertRaisesRegex(ValueError, f"pinned root {root_idx}"):
                corpus.check(*inputs, {**files, path: changed}.items())
        files["extra.lean"] = files["tests/lean/TileLangSync.lean"]
        with self.assertRaisesRegex(ValueError, "unregistered copy"):
            corpus.check(*inputs, files.items())
