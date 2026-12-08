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
        for bad_producer in [
            VALID_PRODUCER + "\nnotation \"np\" => nonPersistentPublish\ndef leak := np \"c\" \"b\"\n",
            VALID_PRODUCER + "\nopaque leak : Unit := nonPersistentPublish \"c\" \"b\"\n",
            VALID_PRODUCER + "\nnamespace Shadow\ndef counterCut : Unit := nonPersistentPublish \"c\" \"b\"\nend Shadow\n",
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
