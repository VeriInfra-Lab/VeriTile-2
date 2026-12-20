"""Mutate the fusedmoe sources one way each; the #1551 placement check must refuse every mutant."""
import unittest

from . import check_use_swizzle_placement as placement

SITE = "        T.use_swizzle(10)\n        T.clear(gate_logits_local)\n"
FIRST_BX_READ = "            T.copy(input[bx * block_token, k * block_dhidden], input_shared)\n"


class Placement(unittest.TestCase):
    def setUp(self):
        self.files, self.lean, self.tracked = placement.load()
        self.path = placement.SOURCES[0]
        self.text = self.files[self.path]
        self.assertIn(SITE, self.text)

    def refuse(self, changed: str, message: str):
        self.assertNotEqual(changed, self.text)
        with self.assertRaisesRegex(ValueError, message):
            placement.check({**self.files, self.path: changed}, self.lean, self.tracked)

    def test_pinned_sources_pass(self):
        self.assertEqual(placement.check(self.files, self.lean, self.tracked), 16)

    def test_two_use_swizzle(self):
        self.refuse(self.text.replace(SITE, "        T.use_swizzle(10)\n" + SITE, 1),
                    "2 T.use_swizzle calls")

    def test_use_swizzle_after_bx_read(self):
        moved = self.text.replace(SITE, "        T.clear(gate_logits_local)\n", 1)
        moved = moved.replace(FIRST_BX_READ, FIRST_BX_READ + "            T.use_swizzle(10)\n", 1)
        self.refuse(moved, "not a top-level statement")
        hoisted = self.text.replace(SITE, "        t0 = bx * block_token\n" + SITE, 1)
        self.refuse(hoisted, r"reads \['bx', 'by'\] before")

    def test_missing_use_swizzle(self):
        self.refuse(self.text.replace(SITE, "        T.clear(gate_logits_local)\n", 1),
                    "0 T.use_swizzle calls")

    def test_lean_quotation_mutant(self):
        lean_path = placement.LEAN_SOURCES[0]
        text = self.lean[lean_path]
        changed = text.replace("T.use_swizzle(10);", "T.use_swizzle(10); T.use_swizzle(10);", 1)
        self.assertNotEqual(changed, text)
        with self.assertRaisesRegex(ValueError, "2 T.use_swizzle calls"):
            placement.check(self.files, {**self.lean, lean_path: changed}, self.tracked)

    def test_unregistered_source(self):
        tracked = {**self.tracked, "bench/tilelang/new/k.py": self.text}
        with self.assertRaisesRegex(ValueError, "unregistered"):
            placement.check(self.files, self.lean, tracked)


if __name__ == "__main__":
    unittest.main()
