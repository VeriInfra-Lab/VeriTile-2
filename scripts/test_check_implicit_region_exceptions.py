"""Unit tests for scripts/check_implicit_region_exceptions.py (#1273)."""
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

theorem d5NonPersistentPublishNoRegionRoster : True := by
  let _ := VeriTile.Bench.MoeReduceAR.nonPersistentPublish "c" "b"
  trivial
"""

VALID_PRODUCER = """
import bench.dist.moe.moe_reduce_ar.Kernels
open VeriTile.Bench.MoeReduceAR

private def counterCut : Unit :=
  nonPersistentPublish "counter" "barrier"

def inspect : Unit := counterCut
"""


def _write_tree(root: Path, mapping: dict[str, str]) -> list[str]:
    files = []
    for rel, text in mapping.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        files.append(rel)
    return files


class D5NonPersistentCounterCutTests(unittest.TestCase):
    def test_repo_passes(self):
        mod.check(mod.ROOT)

    def test_accepts_private_countercut_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: VALID_PRODUCER,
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
        bad_producer = VALID_PRODUCER + "\ndef leak := nonPersistentPublish \"c\" \"b\"\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: bad_producer,
            })
            with self.assertRaisesRegex(ValueError, "private def counterCut"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_rejects_public_countercut_in_producer(self):
        public_producer = VALID_PRODUCER.replace("private def counterCut", "def counterCut")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: public_producer,
            })
            with self.assertRaisesRegex(ValueError, "private def counterCut"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_rejects_attr_theorem_after_countercut_in_producer(self):
        bad_producer = (
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR\n\n"
            "private def counterCut : Unit :=\n"
            "  nonPersistentPublish \"counter\" \"barrier\"\n\n"
            "@[simp] theorem leak : nonPersistentPublish \"c\" \"b\" = () := rfl\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: bad_producer,
            })
            with self.assertRaisesRegex(ValueError, "private def counterCut"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_rejects_open_renaming_in_producer_preamble(self):
        bad_producer = (
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR renaming nonPersistentPublish → np\n\n"
            "private def counterCut : Unit :=\n"
            "  VeriTile.Bench.MoeReduceAR.nonPersistentPublish \"counter\" \"barrier\"\n\n"
            "def leak : Unit := np \"c\" \"b\"\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: BASE_MOE_RETURN,
                mod.AR_PRODUCER: bad_producer,
            })
            with self.assertRaisesRegex(ValueError, "private def counterCut"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_rejects_notation_and_public_shadow_countercut_in_producer(self):
        # Put each bypass directly after `counterCut` (no trailing `def inspect`) so
        # a keyword-only splitter cannot accidentally hide it inside a later decl.
        bare_producer = (
            "import bench.dist.moe.moe_reduce_ar.Kernels\n"
            "open VeriTile.Bench.MoeReduceAR\n\n"
            "private def counterCut : Unit :=\n"
            "  nonPersistentPublish \"counter\" \"barrier\"\n"
        )
        for bad_producer in [
            bare_producer + "\nnotation \"np\" => nonPersistentPublish\ndef leak := np \"c\" \"b\"\n",
            bare_producer + "\nlocal notation \"np\" => nonPersistentPublish\ndef leak := np \"c\" \"b\"\n",
            bare_producer + "\nopaque leak : Unit := nonPersistentPublish \"c\" \"b\"\n",
            bare_producer + "\nnamespace Shadow\ndef counterCut : Unit := nonPersistentPublish \"c\" \"b\"\nend Shadow\n",
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                files = _write_tree(root, {
                    mod.AR_PUBLISH: BASE_KERNELS,
                    mod.MOE_RETURN: BASE_MOE_RETURN,
                    mod.AR_PRODUCER: bad_producer,
                })
                with self.assertRaisesRegex(ValueError, "private def counterCut"):
                    mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_rejects_indented_and_same_line_commands_in_producer_and_moereturn(self):
        # Review mutations V, W, Y on Producer.lean and X on MoeReturn.lean:
        for bad_producer in [
            # V: indented `def` under `counterCut`
            (
                "import bench.dist.moe.moe_reduce_ar.Kernels\n"
                "open VeriTile.Bench.MoeReduceAR\n\n"
                "private def counterCut : Unit :=\n"
                "  nonPersistentPublish \"counter\" \"barrier\"\n"
                "  def leak : Unit := nonPersistentPublish \"c\" \"b\"\n"
            ),
            # W: indented `@[simp] theorem` under `counterCut`
            (
                "import bench.dist.moe.moe_reduce_ar.Kernels\n"
                "open VeriTile.Bench.MoeReduceAR\n\n"
                "private def counterCut : Unit :=\n"
                "  nonPersistentPublish \"counter\" \"barrier\"\n"
                "  @[simp] theorem leak : nonPersistentPublish \"c\" \"b\" = () := rfl\n"
            ),
            # Y: second `def` on `counterCut` header line
            (
                "import bench.dist.moe.moe_reduce_ar.Kernels\n"
                "open VeriTile.Bench.MoeReduceAR\n\n"
                "private def counterCut : Unit := () def leak := nonPersistentPublish \"c\" \"b\"\n"
            ),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                files = _write_tree(root, {
                    mod.AR_PUBLISH: BASE_KERNELS,
                    mod.MOE_RETURN: BASE_MOE_RETURN,
                    mod.AR_PRODUCER: bad_producer,
                })
                with self.assertRaisesRegex(ValueError, "private def counterCut"):
                    mod.check_d5_nonpersistent_countercut_only(root, files)

        # X: indented `theorem` after `d5NonPersistentPublishNoRegionRoster` in MoeReturn.lean
        bad_return = BASE_MOE_RETURN + (
            "  theorem extra : True := by\n"
            "    let _ := VeriTile.Bench.MoeReduceAR.nonPersistentPublish \"c\" \"b\"\n"
            "    trivial\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: bad_return,
            })
            with self.assertRaisesRegex(ValueError, "d5NonPersistentPublishNoRegionRoster"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

    def test_e5_col0_and_indented_same_line_checks(self):
        base_rs_kernels = "namespace VeriTile.Bench.MoeReduceRS\ndef nonPersistentPublish := ()\nend VeriTile.Bench.MoeReduceRS\n"
        base_control = f"def {mod.E5_KERNEL} := ()\n"
        valid_d4_prod = (
            f"private def root (p : Bool) : Unit :=\n"
            f"  let _ := {mod.E5_KERNEL}\n"
            f"  ()\n\n"
            f"def counterCut (p : Bool) : Unit := root p\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.PUBLISH: base_rs_kernels,
                mod.MOE: base_control,
                mod.PRODUCER: valid_d4_prod,
            })
            mod.check_e5_countercut_only(root, files)

        for bad_d4_prod, expected in [
            # Attribute theorem referencing E5 kernel directly after `root`
            (
                f"private def root (p : Bool) : Unit := {mod.E5_KERNEL}\n"
                f"@[simp] theorem leak : {mod.E5_KERNEL} = () := rfl\n"
                f"def counterCut (p : Bool) : Unit := root p\n",
                "private def root",
            ),
            # Indented `def` under `root`
            (
                f"private def root (p : Bool) : Unit := {mod.E5_KERNEL}\n"
                f"  def leak := {mod.E5_KERNEL}\n"
                f"def counterCut (p : Bool) : Unit := root p\n",
                "private def root",
            ),
            # Same-line second `def` on `counterCut` header line
            (
                f"private def root (p : Bool) : Unit := {mod.E5_KERNEL}\n"
                f"def counterCut (p : Bool) : Unit := root p def leak := root true\n",
                "counterCut",
            ),
            # Indented `theorem` under `counterCut` referencing `root`
            (
                f"private def root (p : Bool) : Unit := {mod.E5_KERNEL}\n"
                f"def counterCut (p : Bool) : Unit := root p\n"
                f"  theorem leak : root true = () := rfl\n",
                "counterCut",
            ),
            # `notation` after `counterCut` aliasing `root`
            (
                f"private def root (p : Bool) : Unit := {mod.E5_KERNEL}\n"
                f"def counterCut (p : Bool) : Unit := root p\n"
                f"notation \"r0\" => root\n",
                "counterCut",
            ),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                files = _write_tree(root, {
                    mod.PUBLISH: base_rs_kernels,
                    mod.MOE: base_control,
                    mod.PRODUCER: bad_d4_prod,
                })
                with self.assertRaisesRegex(ValueError, expected):
                    mod.check_e5_countercut_only(root, files)

    def test_rejects_extra_use_in_moereturn(self):
        bad_return = BASE_MOE_RETURN + (
            "\ntheorem extra : True := by\n"
            "  let _ := VeriTile.Bench.MoeReduceAR.nonPersistentPublish \"c\" \"b\"\n"
            "  trivial\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: bad_return,
            })
            with self.assertRaisesRegex(ValueError, "d5NonPersistentPublishNoRegionRoster"):
                mod.check_d5_nonpersistent_countercut_only(root, files)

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

        bad_return = ok_return + (
            "\nopen VeriTile.Bench.MoeReduceAR\n"
            "theorem bareLeak : True := by\n"
            "  let _ := nonPersistentPublish \"c\" \"b\"\n"
            "  trivial\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = _write_tree(root, {
                mod.AR_PUBLISH: BASE_KERNELS,
                mod.MOE_RETURN: bad_return,
            })
            with self.assertRaisesRegex(ValueError, "d5NonPersistentPublishNoRegionRoster"):
                mod.check_d5_nonpersistent_countercut_only(root, files)


if __name__ == "__main__":
    unittest.main()
