"""Unit tests for tests/interp/check_example_bindings.py (#1494)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests/interp/check_example_bindings.py"


def load_module():
    spec = importlib.util.spec_from_file_location("check_example_bindings", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class CheckExampleBindingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_resolve_example_module_family_and_submodule(self):
        log_exp = self.mod.resolve_example_module(
            "VeriTile.Bench.Examples.LogExp.log_exp_guardedKernel", root=ROOT
        )
        self.assertEqual(log_exp, Path("bench/examples/LogExp/Kernels"))

        row_max = self.mod.resolve_example_module(
            "VeriTile.Bench.Examples.RowWiseMax.Kernels.row_wise_max_inlinedKernel", root=ROOT
        )
        self.assertEqual(row_max, Path("bench/examples/RowWiseMax/Kernels"))

    def test_resolve_rejects_bad_prefix_or_missing_file(self):
        with self.assertRaises(ValueError):
            self.mod.resolve_example_module("Other.RowWiseMax.Kernels.inlinedKernel", root=ROOT)
        with self.assertRaises(ValueError):
            self.mod.resolve_example_module(
                "VeriTile.Bench.Examples.NoSuchExample.Kernels.foo", root=ROOT
            )

    def test_verify_replacement_defined_rejects_missing_declaration(self):
        seen = []

        def fake_lookup(module_name, declaration, root):
            seen.append((module_name, declaration))
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr=f"uncaught exception: unknown kernel definition {declaration}\n",
            )

        missing = "VeriTile.Bench.Examples.RowWiseMax.Kernels.inlinedKernel"
        with self.assertRaises(ValueError) as ctx:
            self.mod.verify_replacement_defined("RowWiseMax", missing, root=ROOT, lookup=fake_lookup)
        self.assertIn("unknown kernel definition", str(ctx.exception))
        self.assertEqual(seen, [("bench.examples.RowWiseMax.Kernels", missing)])

    def test_check_cases_exits_nonzero_before_driver_on_missing_replacement(self):
        driver_called = []

        def fake_lookup(module_name, declaration, root):
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr=f"uncaught exception: unknown kernel definition {declaration}\n",
            )

        def fake_driver(mutant, root):
            driver_called.append(mutant)
            return SimpleNamespace(returncode=1, stdout="", stderr="should not run")

        missing = "VeriTile.Bench.Examples.RowWiseMax.Kernels.inlinedKernel"
        with self.assertRaises(SystemExit) as ctx:
            self.mod.check_cases(
                [("RowWiseMax", missing)],
                root=ROOT,
                verify=lambda n, r, root=ROOT: self.mod.verify_replacement_defined(
                    n, r, root=root, lookup=fake_lookup
                ),
                run_driver=fake_driver,
            )
        self.assertIn("unknown kernel definition", str(ctx.exception))
        self.assertEqual(driver_called, [])

    def test_check_missing_replacement_rejected_passes_when_lookup_fails(self):
        missing = "VeriTile.Bench.Examples.RowWiseMax.Kernels.inlinedKernel"
        self.mod.check_missing_replacement_rejected(
            "RowWiseMax",
            missing,
            root=ROOT,
            verify=lambda n, r, root=ROOT: self.mod.verify_replacement_defined(
                n,
                r,
                root=root,
                lookup=lambda m, d, _r: SimpleNamespace(
                    returncode=1, stdout="", stderr=f"unknown kernel definition {d}"
                ),
            ),
        )


if __name__ == "__main__":
    unittest.main()
