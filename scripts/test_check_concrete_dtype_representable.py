#!/usr/bin/env python3
"""Unit tests for scripts/check_concrete_dtype_representable.py (#1693, FP-07)."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import scripts.check_concrete_dtype_representable as checker


class RepresentabilityMathTests(unittest.TestCase):
    def test_bf16_integers(self) -> None:
        # All integers in [-256, 256] are exact in BF16.
        for v in (-256, -101, -99, -1, 0, 1, 42, 84, 230, 255, 256):
            self.assertTrue(checker.is_representable(Fraction(v), "bf16"), msg=f"bf16({v})")
        # In (256, 512], spacing is 2: even exact, odd not exact.
        self.assertFalse(checker.is_representable(Fraction(257), "bf16"))
        self.assertFalse(checker.is_representable(Fraction(-257), "bf16"))
        self.assertFalse(checker.is_representable(Fraction(261), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(258), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(270), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(512), "bf16"))
        # In (512, 1024], spacing is 4: 626 and 634 fail, 624 and 632 pass.
        self.assertFalse(checker.is_representable(Fraction(626), "bf16"))
        self.assertFalse(checker.is_representable(Fraction(634), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(624), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(632), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(784), "bf16"))

    def test_bf16_fractions_and_subnormals(self) -> None:
        self.assertTrue(checker.is_representable(Fraction(1, 2), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(-1, 8), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(5, 8), "bf16"))
        self.assertTrue(checker.is_representable(Fraction(255, 256), "bf16"))
        self.assertFalse(checker.is_representable(Fraction(257, 256), "bf16"))
        # Non-dyadic decimal 0.1 = 1/10 and 1/3 are never exact in binary FP.
        self.assertFalse(checker.is_representable(Fraction("0.1"), "bf16"))
        self.assertFalse(checker.is_representable(Fraction(1, 3), "bf16"))
        # Smallest positive BF16 subnormal is 2^-133.
        self.assertTrue(checker.is_representable(Fraction(1, 1 << 133), "bf16"))
        self.assertFalse(checker.is_representable(Fraction(1, 1 << 134), "bf16"))

    def test_fp16_boundaries(self) -> None:
        # All integers in [-2048, 2048] are exact in FP16.
        for v in (-2048, -1, 0, 1, 66, 1040, 2047, 2048):
            self.assertTrue(checker.is_representable(Fraction(v), "fp16"), msg=f"fp16({v})")
        # In (2048, 4096], spacing is 2: 2049 and 3575 fail, 2050 passes.
        self.assertFalse(checker.is_representable(Fraction(2049), "fp16"))
        self.assertFalse(checker.is_representable(Fraction(-2049), "fp16"))
        self.assertFalse(checker.is_representable(Fraction(3575), "fp16"))
        self.assertTrue(checker.is_representable(Fraction(2050), "fp16"))
        # Max finite FP16 is 65504; 65536 overflows.
        self.assertTrue(checker.is_representable(Fraction(65504), "fp16"))
        self.assertFalse(checker.is_representable(Fraction(65536), "fp16"))
        # Smallest positive FP16 subnormal is 2^-24.
        self.assertTrue(checker.is_representable(Fraction(1, 1 << 24), "fp16"))
        self.assertFalse(checker.is_representable(Fraction(1, 1 << 25), "fp16"))
        self.assertFalse(checker.is_representable(Fraction("0.1"), "fp16"))

    def test_fp32_boundaries(self) -> None:
        self.assertTrue(checker.is_representable(Fraction(16777216), "fp32"))
        self.assertFalse(checker.is_representable(Fraction(16777217), "fp32"))
        self.assertTrue(checker.is_representable(Fraction(-1), "fp32"))
        self.assertTrue(checker.is_representable(Fraction(1, 2), "fp32"))
        self.assertFalse(checker.is_representable(Fraction("0.1"), "fp32"))

    def test_fp8_formats(self) -> None:
        # OCP FP8 E4M3FN: integers up to 16 exact, 17 not exact, max finite 448.
        self.assertTrue(checker.is_representable(Fraction(16), "fp8_e4m3"))
        self.assertFalse(checker.is_representable(Fraction(17), "fp8_e4m3"))
        self.assertTrue(checker.is_representable(Fraction(448), "fp8_e4m3"))
        self.assertFalse(checker.is_representable(Fraction(480), "fp8_e4m3"))
        # FP8 E5M2: integers up to 8 exact, 9 not exact, max finite 57344.
        self.assertTrue(checker.is_representable(Fraction(8), "fp8_e5m2"))
        self.assertFalse(checker.is_representable(Fraction(9), "fp8_e5m2"))
        self.assertTrue(checker.is_representable(Fraction(57344), "fp8_e5m2"))
        self.assertFalse(checker.is_representable(Fraction(65536), "fp8_e5m2"))


class LeanScannerTests(unittest.TestCase):
    def test_rejects_inline_non_representable_bf16(self) -> None:
        src = """
        theorem bad :
            final.mem.cell (outAddr ⟨2, by decide⟩ Bool.true) = .of .bf16 (some 634) ∧
            final.mem.cell (outAddr ⟨3, by decide⟩ Bool.false) = .of .bf16 (some 626) := sorry
        """
        findings = checker.scan_text(src, "test.lean")
        self.assertEqual([(f.dtype, f.value) for f in findings], [("bf16", Fraction(634)), ("bf16", Fraction(626))])

    def test_rejects_typed_and_negative_and_fraction(self) -> None:
        src = """
        theorem bad :
            final.mem.cell (outCell 0 63) = .of .bf16 (some (261 : ℝ)) ∧
            final.mem.cell (cCell 0 128 0) = MemCell.of .fp16 (some (3575 : ℝ)) ∧
            final.mem.cell x = .of .bf16 (some (-257 : ℝ)) ∧
            final.mem.cell y = .of .fp16 (some (1 / 3)) := sorry
        """
        findings = checker.scan_text(src, "test.lean")
        self.assertEqual(
            [(f.dtype, f.value) for f in findings],
            [
                ("bf16", Fraction(261)),
                ("fp16", Fraction(3575)),
                ("bf16", Fraction(-257)),
                ("fp16", Fraction(1, 3)),
            ],
        )

    def test_accepts_representable_and_ignores_comments_and_if_conditions(self) -> None:
        src = """
        /-! Historical note: 626 and 634 were not BF16-representable.
            /- nested comment: .of .bf16 (some 626) -/ -/
        -- .of .bf16 (some 634)
        def init (p : Addr) : MemCell :=
          if p.offset = 259199 then .of .bf16 (some 84)
          else .of .bf16 (some (if p.offset = 626 then 230 else 0.5))
        theorem ok :
            f.mem.cell a = .of .bf16 (some (270 : ℝ)) ∧
            f.mem.cell b = MemCell.of .fp16 (some 2048) ∧
            (f.mem.cell c).readAs .fp16 = some (some 1040) ∧
            fp16Val (f.mem.cell d) = 48 := sorry
        """
        findings = checker.scan_text(src, "test.lean")
        self.assertEqual(findings, [])

    def test_rejects_non_representable_in_expected_table_def(self) -> None:
        src = """
        def expectedOut (r : Fin 2) : ℝ :=
          match r.val with
          | 0 => 84
          | _ => 626

        theorem check :
            ∀ r, f.mem.cell (outAddr r) = .of .bf16 (some (expectedOut r)) := sorry
        """
        findings = checker.scan_text(src, "test.lean")
        self.assertEqual([(f.dtype, f.value) for f in findings], [("bf16", Fraction(626))])

    def test_rejects_readAs_and_typed_helpers(self) -> None:
        src = """
        theorem bad_helpers :
            (f.mem.cell p).readAs .fp16 = some (some 2049) ∧
            f.mem.cell q = fp16Cell 3575 ∧
            fp16Val (f.mem.cell r) = 2049 := sorry
        """
        findings = checker.scan_text(src, "test.lean")
        self.assertEqual(
            [(f.dtype, f.value) for f in findings],
            [("fp16", Fraction(2049)), ("fp16", Fraction(3575)), ("fp16", Fraction(2049))],
        )

    def test_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "Good.lean"
            bad = Path(td) / "Bad.lean"
            good.write_text("theorem ok : c = .of .bf16 (some 230) := sorry\n", encoding="utf-8")
            bad.write_text("theorem ng : c = .of .bf16 (some 626) := sorry\n", encoding="utf-8")
            self.assertEqual(checker.main([str(good)]), 0)
            self.assertEqual(checker.main([str(bad)]), 1)


if __name__ == "__main__":
    unittest.main()
