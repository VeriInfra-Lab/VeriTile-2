"""Controls on the same two Lean programs consumed by the placement check."""
import unittest

from scripts.tilelang import check_persistent_placement as placement


class PlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (placement.ROOT / placement.CLIENT).read_text()

    def test_real_launches(self):
        self.assertEqual(placement.check(self.text, {}), 2)

    def test_mutants(self):
        for old, new, reason in [
            ("T.Kernel(2,", "T.Kernel(4,", "wave_size"),
            ("T.Kernel(sm,", "T.Kernel(sm + 1,", "wave_size"),
            ("T.Kernel(2,", "T.Kernel(2, 2,", "one-dimensional"),
            ("2, bx, group_size", "2, 0, group_size", "enclosing block index"),
            ("sm, bx)", "sm, bx + 1)", "enclosing block index"),
            ("A[x * 3 + y]", "A[bx]", "used or rebound"),
            ("for x, y in", "for bx, y in", "used or rebound"),
            ("for x, y in", "bx = 1\n        for x, y in", "direct persistent loop"),
            ("2, bx, group_size", "2, bx, num_stages=2, group_size", "arguments"),
            ("persistentFixture :", "renamed :", "fixture roster"),
            ("in T.Persistent(", "in T.serial(", "one persistent loop"),
        ]:
            with self.subTest(replacement=new):
                self.assertIn(old, self.text)
                with self.assertRaisesRegex(ValueError, reason):
                    placement.check(self.text.replace(old, new, 1), {})

    def test_no_vacuous_pass(self):
        with self.assertRaisesRegex(ValueError, "fixture roster"):
            placement.check("", {})

    def test_unregistered_calls(self):
        for name in ("T.Persistent", "tl.Persistent", "tilelang.language.Persistent", "Persistent"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unregistered"):
                placement.check(self.text, {"another.py": f"for i in {name} ([5], 2, bx): pass"})
        alias = "from tilelang.language import Persistent as P\nfor i in P([5], 2, bx): pass"
        with self.assertRaisesRegex(ValueError, "unregistered"):
            placement.check(self.text, {"alias.py": alias})
        for binding in ("P = Persistent", "P=T.Persistent"):
            source = f"from tilelang.language import Persistent\n{binding}\nfor i in P([5], 2, bx): pass"
            with self.subTest(binding=binding), self.assertRaisesRegex(ValueError, "unregistered"):
                placement.check(self.text, {"rebound.py": source})
        self.assertEqual(placement.check(self.text, {"another.py": "P = PersistentOther"}), 2)
        self.assertEqual(placement.check(self.text, {"another.py": "NotPersistent()"}), 2)


if __name__ == "__main__":
    unittest.main()
