"""Unit tests for scripts/check_implicit_region_exceptions.py (#1273, #1339)."""
import re
import tempfile
import unittest
from pathlib import Path

from scripts import check_implicit_region_exceptions as mod


BASE_KERNELS = """
namespace VeriTile.Bench.MoeReduceAR
def nonPersistentPublish (a b : String) : Unit := ()
end VeriTile.Bench.MoeReduceAR
"""

BASE_MOE_RETURN = """
import bench.dist.moe.moe_reduce_ar.Kernels

theorem d5NonPersistentPublishNoRegionRoster :
    let publish := Bench.MoeReduceAR.nonPersistentPublish counter flag
    publish.regionPrograms args count initial source other w valid inputs = none := rfl
"""

VALID_D5_COUNTERCUT = """private def counterCut : Option Body := do
  let b := nonPersistentPublish "counter" "barrier"
  let .branch _ yes [] ← b.nodes[4]? | none
  return { b with nodes := yes }
"""

VALID_PRODUCER = (
    "import bench.dist.moe.moe_reduce_ar.Kernels\n"
    "open VeriTile.Bench.MoeReduceAR\n\n"
    + VALID_D5_COUNTERCUT
    + "\ndef inspect : Option Body := counterCut\n"
)

BASE_RS_KERNELS = (
    "namespace VeriTile.Bench.MoeReduceRS\n"
    "def nonPersistentPublish := ()\n"
    "end VeriTile.Bench.MoeReduceRS\n"
)

BASE_CONTROL = f"def {mod.E5_KERNEL} := ()\n"

VALID_E5_ROOT = """private def root (persistent : Bool) : Body :=
  let build := if persistent then MoE.D4.moe_gather_rs_grouped_gemm_persistent_kernel.kernel
                else MoE.D4.moe_gather_rs_grouped_gemm_kernel.kernel
  build "a" "b" "c" "scale" "gather" "expert" "rows" "counter" "ready"
    256 64 2 64 1 16384 256 1 256 1 (fun _ => 0)
"""

VALID_E5_COUNTERCUT = """def counterCut (persistent : Bool) : Option Body := do
  let b := root persistent
  let enclosing ← if persistent then do
      let .loop _ _ tile ← b.nodes[1]? | none
      pure tile
    else do
      let .branch _ tile [] ← b.nodes[3]? | none
      pure tile
  let .branch _ yes [] ← enclosing[if persistent then 4 else 5]? | none
  return {b with nodes := yes}
"""

VALID_E5_PRODUCER = VALID_E5_ROOT + "\n" + VALID_E5_COUNTERCUT


def _write_tree(root: Path, mapping: dict[str, str]) -> list[str]:
    files = []
    for rel, text in mapping.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        files.append(rel)
    return files


class D5NonPersistentCounterCutTests(unittest.TestCase):
    def _assert_d5_producer_rejected(self, bad_producer: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: bad_producer,
            })
            with self.assertRaisesRegex(ValueError, "private def counterCut"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def _assert_d5_return_rejected(self, bad_return: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: bad_return,
            })
            with self.assertRaisesRegex(ValueError, "d5NonPersistentPublishNoRegionRoster"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def _assert_e5_producer_rejected(self, bad_d4_prod: str, expected: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.PUBLISH: BASE_RS_KERNELS,
                mod.MOE: BASE_CONTROL,
                mod.PRODUCER: bad_d4_prod,
            })
            with self.assertRaisesRegex(ValueError, expected):
                mod.check_e5_countercut_only(root, files)

    def test_repo_passes(self):
        mod.check(mod.ROOT)

    def test_accepts_private_countercut_only(self):
        # Comments and whitespace formatting inside the pinned segment are allowed.
        formatted = VALID_PRODUCER.replace(
            'let b := nonPersistentPublish "counter" "barrier"',
            '-- reviewed slice\n  let b :=   nonPersistentPublish "counter" "barrier"',
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: formatted,
            })
            mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_accepts_without_producer_yet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
            })
            mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_ignores_d4_nonpersistent_in_unrelated_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: VALID_PRODUCER,
                "bench/dist/moe/moe_reduce_rs/Proofs/Other.lean": (
                    "import bench.dist.moe.moe_reduce_rs.Kernels\n"
                    "def ok := nonPersistentPublish \"c\" \"b\"\n"
                ),
            })
            mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_rejects_direct_importer_consumer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: VALID_PRODUCER,
                "bench/dist/moe/moe_reduce_ar/Proofs/Other.lean": (
                    "import bench.dist.moe.moe_reduce_ar.Kernels\n"
                    "def leak := nonPersistentPublish \"c\" \"b\"\n"
                ),
            })
            with self.assertRaisesRegex(ValueError, "counterCut-only"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_rejects_transitive_importer_consumer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: VALID_PRODUCER,
                "bench/dist/moe/moe_reduce_ar/Proofs/Mid.lean": (
                    "import bench.dist.moe.moe_reduce_ar.Kernels\n"
                    "def mid := 0\n"
                ),
                "tests/lean/dist/Leak.lean": (
                    "import bench.dist.moe.moe_reduce_ar.Proofs.Mid\n"
                    "def leak := nonPersistentPublish \"c\" \"b\"\n"
                ),
            })
            with self.assertRaisesRegex(ValueError, "counterCut-only"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_rejects_second_decl_in_producer(self):
        self._assert_d5_producer_rejected(
            VALID_PRODUCER + "\ndef leak := nonPersistentPublish \"c\" \"b\"\n"
        )

    def test_rejects_public_countercut_in_producer(self):
        self._assert_d5_producer_rejected(
            VALID_PRODUCER.replace("private def counterCut", "def counterCut")
        )

    def test_rejects_string_argument_change_in_pinned_segment(self):
        self._assert_d5_producer_rejected(
            VALID_PRODUCER.replace('"counter" "barrier"', '"other" "barrier"')
        )

    def test_rejects_attr_theorem_after_countercut_in_producer(self):
        self._assert_d5_producer_rejected(
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR\n\n"
            + VALID_D5_COUNTERCUT
            + "\n@[simp] theorem leak : nonPersistentPublish \"c\" \"b\" = () := rfl\n"
        )

    def test_rejects_open_renaming_in_producer_preamble(self):
        self._assert_d5_producer_rejected(
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR renaming nonPersistentPublish → np\n\n"
            + VALID_D5_COUNTERCUT
            + "\ndef leak : Unit := np \"c\" \"b\"\n"
        )

    def test_rejects_notation_and_public_shadow_countercut_in_producer(self):
        bare_producer = (
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR\n\n"
            + VALID_D5_COUNTERCUT
        )
        for bad_producer in [
            bare_producer + "\nnotation \"np\" => nonPersistentPublish\ndef leak := np \"c\" \"b\"\n",
            bare_producer + "\nlocal notation \"np\" => nonPersistentPublish\ndef leak := np \"c\" \"b\"\n",
            bare_producer + "\nopaque leak : Unit := nonPersistentPublish \"c\" \"b\"\n",
            bare_producer + "\nnamespace Shadow\ndef counterCut : Unit := nonPersistentPublish \"c\" \"b\"\nend Shadow\n",
        ]:
            self._assert_d5_producer_rejected(bad_producer)

    def test_rejects_indented_and_same_line_commands_in_producer_and_moereturn(self):
        bare_producer = (
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR\n\n"
            + VALID_D5_COUNTERCUT
        )
        for bad_producer in [
            # V: indented `def` under `counterCut`
            bare_producer + "  def leak : Unit := nonPersistentPublish \"c\" \"b\"\n",
            # W: indented `@[simp] theorem` under `counterCut`
            bare_producer + "  @[simp] theorem leak : nonPersistentPublish \"c\" \"b\" = () := rfl\n",
            # Y: second `def` on `counterCut` header line
            bare_producer.replace(
                "private def counterCut : Option Body := do",
                "private def counterCut : Option Body := do def leak := nonPersistentPublish \"c\" \"b\"",
            ),
        ]:
            self._assert_d5_producer_rejected(bad_producer)

        # X: indented `theorem` after `d5NonPersistentPublishNoRegionRoster` in MoeReturn.lean
        self._assert_d5_return_rejected(
            BASE_MOE_RETURN
            + "  theorem extra : True := by\n"
            + "    let _ := VeriTile.Bench.MoeReduceAR.nonPersistentPublish \"c\" \"b\"\n"
            + "    trivial\n"
        )

    # --- #1339 bypass classes (one test method per class) ---

    def test_rejects_def_later_on_body_line(self):
        # D5 Producer.lean: `def` appended to a body line
        self._assert_d5_producer_rejected(
            VALID_PRODUCER.replace(
                "return { b with nodes := yes }",
                'return { b with nodes := yes } def leak := nonPersistentPublish "c" "b"',
            )
        )
        # D5 MoeReturn.lean: `def` appended to a body line
        self._assert_d5_return_rejected(
            BASE_MOE_RETURN.replace(
                ":= rfl",
                ':= rfl def leak := Bench.MoeReduceAR.nonPersistentPublish "c" "b"',
            )
        )
        # D4 E5 Producer.lean: `def` appended to a body line of `root` and `counterCut`
        self._assert_e5_producer_rejected(
            VALID_E5_PRODUCER.replace(
                "(fun _ => 0)",
                f"(fun _ => 0) def leak := {mod.E5_KERNEL}",
            ),
            "private def root",
        )
        self._assert_e5_producer_rejected(
            VALID_E5_PRODUCER.replace(
                "return {b with nodes := yes}",
                "return {b with nodes := yes} def leak := root true",
            ),
            "counterCut",
        )

    def test_rejects_indented_modifier_and_meta_decls(self):
        # Indented `partial def`, `unsafe def`, `nonrec def`, `alias`, `irreducible_def`,
        # `notation3`, `elab_rules` inside D5 Producer.lean, MoeReturn.lean, and E5 Producer.lean
        indented_bypasses = [
            '  partial def leak := nonPersistentPublish "c" "b"\n',
            '  unsafe def leak := nonPersistentPublish "c" "b"\n',
            '  nonrec def leak := nonPersistentPublish "c" "b"\n',
            "  alias leak := nonPersistentPublish\n",
            '  irreducible_def leak := nonPersistentPublish "c" "b"\n',
            '  notation3 "np3" => nonPersistentPublish\n',
            "  elab_rules : command | `(command| np) => pure ()\n",
        ]
        bare_producer = (
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR\n\n"
            + VALID_D5_COUNTERCUT
        )
        for line in indented_bypasses:
            self._assert_d5_producer_rejected(bare_producer + line)
            self._assert_d5_return_rejected(BASE_MOE_RETURN + line)
            self._assert_e5_producer_rejected(
                VALID_E5_ROOT + line.replace("nonPersistentPublish", mod.E5_KERNEL) + "\n" + VALID_E5_COUNTERCUT,
                "private def root",
            )
            self._assert_e5_producer_rejected(
                VALID_E5_PRODUCER + line.replace("nonPersistentPublish", "root"),
                "counterCut",
            )

    def test_rejects_indented_run_cmd_and_eval_elabCommand(self):
        meta_lines = [
            "  run_cmd Lean.Elab.Command.elabCommand (← `(def leak := nonPersistentPublish))\n",
            "  #eval Lean.Elab.Command.elabCommand (← `(def leak := nonPersistentPublish))\n",
        ]
        bare_producer = (
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR\n\n"
            + VALID_D5_COUNTERCUT
        )
        for line in meta_lines:
            self._assert_d5_producer_rejected(bare_producer + line)
            self._assert_d5_return_rejected(BASE_MOE_RETURN + line)
            self._assert_e5_producer_rejected(
                VALID_E5_ROOT + line.replace("nonPersistentPublish", mod.E5_KERNEL) + "\n" + VALID_E5_COUNTERCUT,
                "private def root",
            )
            self._assert_e5_producer_rejected(
                VALID_E5_PRODUCER + line.replace("nonPersistentPublish", "root"),
                "counterCut",
            )

    def test_rejects_one_letter_user_commands(self):
        user_cmd_lines = [
            "  D leak := nonPersistentPublish\n",
            "  #d leak := nonPersistentPublish\n",
        ]
        bare_producer = (
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR\n\n"
            + VALID_D5_COUNTERCUT
        )
        for line in user_cmd_lines:
            self._assert_d5_producer_rejected(bare_producer + line)
            self._assert_d5_return_rejected(BASE_MOE_RETURN + line)
            self._assert_e5_producer_rejected(
                VALID_E5_ROOT + line.replace("nonPersistentPublish", mod.E5_KERNEL) + "\n" + VALID_E5_COUNTERCUT,
                "private def root",
            )
            self._assert_e5_producer_rejected(
                VALID_E5_PRODUCER + line.replace("nonPersistentPublish", "root"),
                "counterCut",
            )

    def test_rejects_public_root_in_e5(self):
        public_root = VALID_E5_PRODUCER.replace("private def root", "def root")
        self._assert_e5_producer_rejected(public_root, "private def root")

    def test_e5_col0_and_indented_same_line_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.PUBLISH: BASE_RS_KERNELS,
                mod.MOE: BASE_CONTROL,
                mod.PRODUCER: VALID_E5_PRODUCER,
            })
            mod.check_e5_countercut_only(root, files)

        for bad_d4_prod, expected in [
            # Attribute theorem referencing E5 kernel directly after `root`
            (
                VALID_E5_ROOT
                + f"@[simp] theorem leak : {mod.E5_KERNEL} = () := rfl\n"
                + VALID_E5_COUNTERCUT,
                "private def root",
            ),
            # Indented `def` under `root`
            (
                VALID_E5_ROOT
                + f"  def leak := {mod.E5_KERNEL}\n"
                + VALID_E5_COUNTERCUT,
                "private def root",
            ),
            # Same-line second `def` on `counterCut` header line
            (
                VALID_E5_ROOT
                + "\n"
                + VALID_E5_COUNTERCUT.replace(
                    "def counterCut (persistent : Bool) : Option Body := do",
                    "def counterCut (persistent : Bool) : Option Body := do def leak := root true",
                ),
                "counterCut",
            ),
            # Indented `theorem` under `counterCut` referencing `root`
            (
                VALID_E5_PRODUCER + "  theorem leak : root true = () := rfl\n",
                "counterCut",
            ),
            # `notation` after `counterCut` aliasing `root`
            (
                VALID_E5_PRODUCER + 'notation "r0" => root\n',
                "counterCut",
            ),
        ]:
            self._assert_e5_producer_rejected(bad_d4_prod, expected)

    def test_rejects_extra_use_in_moereturn(self):
        self._assert_d5_return_rejected(
            BASE_MOE_RETURN
            + "\ntheorem extra : True := by\n"
            + "  let _ := VeriTile.Bench.MoeReduceAR.nonPersistentPublish \"c\" \"b\"\n"
            + "  trivial\n"
        )

    def test_rejects_bare_use_in_moereturn_while_allowing_d4(self):
        ok_return = BASE_MOE_RETURN + (
            "\ntheorem d4Use : True := by\n"
            "  let _ := VeriTile.Bench.MoeReduceRS.nonPersistentPublish \"c\" \"b\"\n"
            "  trivial\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: ok_return,
            })
            mod.check_d5_nonpersistent_countercut_only(root, files)

        self._assert_d5_return_rejected(
            ok_return
            + "\nopen VeriTile.Bench.MoeReduceAR\n"
            + "theorem bareLeak : True := by\n"
            + "  let _ := nonPersistentPublish \"c\" \"b\"\n"
            + "  trivial\n"
        )



class Reading3CoverageTest(unittest.TestCase):
    """A13 reading 3: the option is set only on the allowlisted declarations."""

    def _root(self, extra_test=""):
        root = Path(tempfile.mkdtemp())
        on = f"set_option {mod.R3_OPTION} true in\n"
        tests = ("namespace VeriTile.Tests.CheckedLaneScope\n"
                 + "".join(f"{on}def {n} := ()\n" for n in ("r3EntryB", "r3EntryA", "r3GridExit", "r3GridExitAfterIf",
                                                            "r3C8Repaired", "r3C11Repaired"))
                 + f"{on}/-- error: x -/\n#guard_msgs in\nexample := ()\n" * 20
                 + extra_test + f"-- {mod.R3_MARKER}\nend VeriTile.Tests.CheckedLaneScope\n")
        texts = {mod.R3_TESTS: tests,
                 mod.D3_FIXED: ("namespace VeriTile.Bench.MoeAllToAllInterNode\n"
                                f"{on}def all_to_all_v_2d_inter_node_kernel := ()\n"
                                "end VeriTile.Bench.MoeAllToAllInterNode\n"),
                 "scripts/check_implicit_region_exceptions.py": f"{mod.R3_OPTION} {mod.R3_MARKER}\n",
                 "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/check_sources.py": f"{mod.R3_OPTION}\n",
                 "VeriTile/Dist/Frontend/TritonDist/Segments.lean": f"{mod.R3_OPTION} {mod.R3_MARKER}\n",
                 "VeriTile/Dist/Frontend/TritonDist/CheckedLaneScope.lean": f"{mod.R3_OPTION}\n",
                 mod.R3_BOTH: ("namespace VeriTile.Tests.WarpStridedPuts\n"
                               f"{on}set_option {mod.WARP_OPTION} true in\ndef r34C11 := ()\n"
                               "end VeriTile.Tests.WarpStridedPuts\n")}
        texts[mod.D3_MODULE] = texts[mod.D3_FIXED]
        for name, text in texts.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        return root, list(texts)

    def test_allowlist_passes(self):
        mod.check_reading3(*self._root())

    def test_unlisted_declaration_refused(self):
        root, files = self._root(f"set_option {mod.R3_OPTION} true in\ndef other := ()\n")
        with self.assertRaises(ValueError):
            mod.check_reading3(root, files)

    def test_option_named_elsewhere_refused(self):
        root, files = self._root()
        (root / "Other.lean").write_text(mod.R3_OPTION)
        with self.assertRaises(ValueError):
            mod.check_reading3(root, files + ["Other.lean"])


class ReadingB5CoverageTests(unittest.TestCase):
    """A13 reading (b′) Coverage gate (`check_reading_b5`)."""

    def _tree(self, root: Path, extra: dict[str, str] | None = None, guarded: int = 7) -> list[str]:
        on = f"set_option {mod.B5_OPTION} true in\n"
        client = f"{on}/-- error: x -/\n#guard_msgs in\nexample : Nat := 0\n"
        mapping = {
            mod.D3_FIXED: ("namespace VeriTile.Bench.MoeAllToAllInterNode\n"
                           f"{on}set_option {mod.R3_OPTION} true in\nset_option {mod.WARP_OPTION} true in\n"
                           "def all_to_all_v_2d_inter_node_kernel : Nat := 0\nend VeriTile.Bench.MoeAllToAllInterNode\n"),
            mod.R3_TESTS: ("namespace VeriTile.Tests.CheckedLaneScope\n"
                           f"{on}def implicitCloser : Nat := 0\n{on}def d3TokenCloser : Nat := 0\n"
                           + client * guarded + "end VeriTile.Tests.CheckedLaneScope\n"),
        }
        mapping[mod.D3_MODULE] = mapping[mod.D3_FIXED]
        for name in mod.B5_FILES - set(mapping):
            mapping[name] = f"-- names {mod.B5_OPTION}\n"
        mapping.update(extra or {})
        return _write_tree(root, mapping)

    def test_accepts_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mod.check_reading_b5(root, self._tree(root))

    def test_rejects_option_in_another_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = self._tree(root, {"tests/lean/dist/Other.lean": f"set_option {mod.B5_OPTION} true in\ndef k : Nat := 0\n"})
            with self.assertRaisesRegex(ValueError, "named outside the allowlist"):
                mod.check_reading_b5(root, files)

    def test_rejects_file_level_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = self._tree(root)
            path = root / mod.R3_TESTS
            path.write_text(f"set_option {mod.B5_OPTION} true\n" + path.read_text())
            with self.assertRaisesRegex(ValueError, "unexpected"):
                mod.check_reading_b5(root, files)

    def test_rejects_unlisted_declaration_and_unreviewed_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = self._tree(root, {mod.R3_TESTS: (f"namespace VeriTile.Tests.CheckedLaneScope\n"
                                                     f"set_option {mod.B5_OPTION} true in\ndef other : Nat := 0\n"
                                                     "end VeriTile.Tests.CheckedLaneScope\n")})
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                mod.check_reading_b5(root, files)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                mod.check_reading_b5(root, self._tree(root, guarded=8))


class WarpStridedCoverageTests(unittest.TestCase):
    """Reading 4 Coverage gate (`check_warp_strided`)."""

    def _tree(self, root: Path, extra: dict[str, str] | None = None, guarded: int = 31) -> list[str]:
        opt = mod.WARP_OPTION
        client = f"set_option {opt} true in\n/-- error: x -/\n#guard_msgs in\nexample : Nat := 0\n"
        mapping = {
            mod.D3_FIXED: (f"namespace VeriTile.Bench.MoeAllToAllInterNode\nset_option {opt} true in\n"
                           "def all_to_all_v_2d_inter_node_kernel : Nat := 0\nend VeriTile.Bench.MoeAllToAllInterNode\n"),
            mod.WARP_TESTS: ("namespace VeriTile.Tests.WarpStridedPuts\n"
                             f"set_option {opt} true in\ndef d3Exchange : Nat := 0\n"
                             f"set_option {opt} true in\ndef d3ExchangeRelayStore : Nat := 0\n"
                             f"set_option {opt} true in\ndef r34C11 : Nat := 0\n"
                             + client * guarded + "end VeriTile.Tests.WarpStridedPuts\n"),
        }
        mapping[mod.D3_MODULE] = mapping[mod.D3_FIXED]
        for name in mod.WARP_FILES - set(mapping):
            mapping[name] = f"-- names {opt}\n"
        mapping.update(extra or {})
        return _write_tree(root, mapping)

    def test_accepts_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mod.check_warp_strided(root, self._tree(root))

    def test_rejects_option_in_another_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = self._tree(root, {"tests/lean/dist/Other.lean": f"set_option {mod.WARP_OPTION} true in\ndef k : Nat := 0\n"})
            with self.assertRaisesRegex(ValueError, "named outside the allowlist"):
                mod.check_warp_strided(root, files)

    def test_rejects_file_level_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = self._tree(root)
            path = root / mod.WARP_TESTS
            path.write_text(f"set_option {mod.WARP_OPTION} true\n" + path.read_text())
            with self.assertRaisesRegex(ValueError, "unexpected"):
                mod.check_warp_strided(root, files)

    def test_rejects_unreviewed_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                mod.check_warp_strided(root, self._tree(root, guarded=32))


class WarpStridedMessageTests(unittest.TestCase):
    """Owner list 19: each reading-4 reverse control R1-R31 is refused with its own message."""

    def test_reverse_controls_have_distinct_messages(self):
        text = (mod.ROOT / mod.WARP_TESTS).read_text()
        found = re.findall(r"^-- R(\d+): .*\nset_option tritonDist\.warpStridedPuts true in\n"
                           r"/-- error: TritonDist: warp-strided puts \(reading 4\) require (.+) -/\n#guard_msgs in$",
                           text, re.M)
        self.assertEqual([int(n) for n, _ in found], list(range(1, 32)))
        self.assertEqual(len({m for _, m in found}), 31, [m for _, m in found])


if __name__ == "__main__":
    unittest.main()
