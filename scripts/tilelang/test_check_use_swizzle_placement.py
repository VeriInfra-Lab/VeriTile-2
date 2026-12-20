"""Mutate the fusedmoe sources one way each; the #1551 placement check must refuse every mutant."""
import unittest

from . import check_use_swizzle_placement as placement

SITE = "        T.use_swizzle(10)\n        T.clear(gate_logits_local)\n"
FIRST_BX_READ = "            T.copy(input[bx * block_token, k * block_dhidden], input_shared)\n"
ROUTED_LEAN_PATH = "bench/tilelang/fusedmoe/Proofs/Routed.lean"
ROUTED_FIXTURE = "\n\n".join(
    f"""def {name} : Program := tilelang {{
  @tilelang.jit(pass_configs={{tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}}) def {fn}(dtype, group_sum, group_count, block_token=128): {{
    @T.prim_func def main(input: T.Tensor((group_sum, block_token), dtype)): {{
      with T.Kernel(group_count, 1, threads=256) as (bx, by): {{
        buf = T.alloc_fragment((block_token, block_token), dtype=dtype);
        T.use_swizzle(10);
        m_start_padded = bx * block_token;
        T.clear(buf)
      }}
    }};
    return main
  }}
}}"""
    for name, fn in (
        ("moeForwardRoutedStage1WrongExpertProgram", "moe_forward_tilelang_routed_stage1"),
        ("moeForwardRoutedStage2WrongExpertProgram", "moe_forward_tilelang_routed_stage2"),
        ("moeForwardRoutedStage2UnweightedProgram", "moe_forward_tilelang_routed_stage2"),
    )
)


class Placement(unittest.TestCase):
    def setUp(self):
        self.files, self.lean, self.tracked, self.tracked_lean = placement.load()
        self.path = placement.SOURCES[0]
        self.text = self.files[self.path]
        self.assertIn(SITE, self.text)

    def refuse(self, changed: str, message: str):
        self.assertNotEqual(changed, self.text)
        with self.assertRaisesRegex(ValueError, message):
            placement.check(
                {**self.files, self.path: changed},
                self.lean,
                self.tracked,
                self.tracked_lean,
            )

    def test_pinned_sources_pass(self):
        expected = 19 if ROUTED_LEAN_PATH in self.lean else 16
        self.assertEqual(
            placement.check(self.files, self.lean, self.tracked, self.tracked_lean),
            expected,
        )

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
            placement.check(
                self.files, {**self.lean, lean_path: changed}, self.tracked, self.tracked_lean
            )

    def test_routed_lean_quotations_pass_and_mutant_rejected(self):
        self.assertIn(ROUTED_LEAN_PATH, placement.LEAN_SOURCES)
        routed_text = self.lean.get(ROUTED_LEAN_PATH, ROUTED_FIXTURE)
        lean = {**self.lean, ROUTED_LEAN_PATH: routed_text}
        tracked_lean = {**self.tracked_lean, ROUTED_LEAN_PATH: routed_text}
        self.assertEqual(placement.check(self.files, lean, self.tracked, tracked_lean), 19)

        dup = routed_text.replace("T.use_swizzle(10);", "T.use_swizzle(10); T.use_swizzle(10);", 1)
        self.assertNotEqual(dup, routed_text)
        with self.assertRaisesRegex(ValueError, "2 T.use_swizzle calls"):
            placement.check(
                self.files, {**lean, ROUTED_LEAN_PATH: dup}, self.tracked, tracked_lean
            )

        dropped = routed_text.replace("T.use_swizzle(10);", "", 1)
        self.assertNotEqual(dropped, routed_text)
        with self.assertRaisesRegex(ValueError, "0 T.use_swizzle calls"):
            placement.check(
                self.files, {**lean, ROUTED_LEAN_PATH: dropped}, self.tracked, tracked_lean
            )

        hoisted = routed_text.replace(
            "T.use_swizzle(10);",
            "t0 = bx * block_token;\n        T.use_swizzle(10);",
            1,
        )
        self.assertNotEqual(hoisted, routed_text)
        with self.assertRaisesRegex(ValueError, r"reads \['bx', 'by'\] before"):
            placement.check(
                self.files, {**lean, ROUTED_LEAN_PATH: hoisted}, self.tracked, tracked_lean
            )

    def test_unregistered_source(self):
        tracked = {**self.tracked, "bench/tilelang/new/k.py": self.text}
        with self.assertRaisesRegex(ValueError, "unregistered"):
            placement.check(self.files, self.lean, tracked, self.tracked_lean)

    def test_unregistered_aliased_and_from_imported_sources(self):
        variants = {
            "qualified_tl": "import tilelang.language as tl\ntl.use_swizzle(10)\n",
            "full_module": "import tilelang.language\ntilelang.language.use_swizzle(10)\n",
            "module_alias": "import tilelang.language as my_tl\nmy_tl.use_swizzle(10)\n",
            "from_import_bare": "from tilelang.language import use_swizzle\nuse_swizzle(10)\n",
            "from_import_alias": "from tilelang.language import use_swizzle as swz\nswz(10)\n",
            "direct_assign_alias": "import tilelang.language as T\nswz = T.use_swizzle\nswz(10)\n",
        }
        for label, src in variants.items():
            with self.subTest(variant=label), self.assertRaisesRegex(ValueError, "unregistered"):
                placement.check(
                    self.files,
                    self.lean,
                    {**self.tracked, f"bench/tilelang/new/{label}.py": src},
                    self.tracked_lean,
                )

        # Negative controls: similar names and comment-only mentions must not trigger.
        expected = 19 if ROUTED_LEAN_PATH in self.lean else 16
        benign = {
            "other_name": "not_use_swizzle(10)\nT.not_use_swizzle(10)\n",
            "comment_only": "# tl.use_swizzle(10)\n# use_swizzle(10)\n",
        }
        for label, src in benign.items():
            with self.subTest(benign=label):
                self.assertEqual(
                    placement.check(
                        self.files,
                        self.lean,
                        {**self.tracked, f"bench/tilelang/new/{label}.py": src},
                        self.tracked_lean,
                    ),
                    expected,
                )

    def test_aliased_second_swizzle_in_registered_launch_rejected(self):
        for label, extra in (
            ("tl_alias", "        tl.use_swizzle(10)\n"),
            ("bare_call", "        use_swizzle(10)\n"),
        ):
            with self.subTest(extra=label):
                self.refuse(self.text.replace(SITE, extra + SITE, 1), "2 T.use_swizzle calls")
        from_aliased = (
            "from tilelang.language import use_swizzle as swz\n"
            + self.text.replace(SITE, "        swz(10)\n" + SITE, 1)
        )
        self.refuse(from_aliased, "2 T.use_swizzle calls")

    def test_unregistered_lean_source(self):
        for label, fixture in (
            ("T_qualified", ROUTED_FIXTURE),
            ("tl_alias", ROUTED_FIXTURE.replace("T.use_swizzle(10);", "tl.use_swizzle(10);")),
            ("bare_call", ROUTED_FIXTURE.replace("T.use_swizzle(10);", "use_swizzle(10);")),
        ):
            with self.subTest(lean_variant=label):
                tracked_lean = {
                    **self.tracked_lean,
                    f"bench/tilelang/new/{label}.lean": fixture,
                }
                with self.assertRaisesRegex(ValueError, "unregistered"):
                    placement.check(self.files, self.lean, self.tracked, tracked_lean)
        comment_only = {
            **self.tracked_lean,
            "bench/tilelang/new/Proof.lean": "-- mentions T.use_swizzle(10) only in comment\n",
            "bench/tilelang/new/ProofAlias.lean": "-- mentions tl.use_swizzle(10) only in comment\n",
        }
        expected = 19 if ROUTED_LEAN_PATH in self.lean else 16
        self.assertEqual(
            placement.check(self.files, self.lean, self.tracked, comment_only),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
