"""CPU-only unit tests for `tilelang-l71-flat-vector-add-001` (Issue #2585)."""
from __future__ import annotations

from contextlib import redirect_stderr
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load("test_l71_fv_runner", HERE / "runner.py")
JUDGE = _load("test_l71_fv_judge", HERE / "judge.py")
HELPERS = _load("test_l71_helpers", HERE.parent / "tilelang-examples-l71-triton-001" / "l71_test_helpers.py")
CASES = RUNNER.CASES

SHA = "a" * 40


class FlatVectorAddBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.tests_by_id = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_pins_and_check_cli(self):
        self.assertEqual(self.batch, RUNNER.build_batch())
        self.assertEqual(self.batch["batch_id"], "tilelang-l71-flat-vector-add-001")
        self.assertEqual(self.batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang"})
        self.assertEqual(len(self.batch["tests"]), 5)
        self.assertEqual(sum(1 for t in self.batch["tests"] if t["launch"]["control_kind"] == "negative"), 1)
        proc = subprocess.run([sys.executable, "-B", str(HERE / "runner.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for test in self.batch["tests"]:
            self.assertEqual(test["launch"]["compile_options"], {"tl.enable_fast_math": False})
            for inp in test["inputs"]:
                self.assertEqual(inp["sha256"], gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]).sha256())

    def test_source_pin_and_launch_validation(self):
        self.assertTrue(CASES.verify_pinned_source(CASES.FLAT_ADD_TL).is_file())
        with self.assertRaisesRegex(ValueError, "source_sha256 mismatch"):
            CASES.verify_pinned_source(CASES.FLAT_ADD_TL, "0" * 64)
        sample = self.tests_by_id["flat_vector_add/flat_vector_add/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "does not belong to family"):
            RUNNER.run({}, {}, {"case_id": "float_dtype_add/float_add/normal"})

    def test_all_5_cases_execute_on_cpu_stubs_and_compile_error_tagging(self):
        for test in self.batch["tests"]:
            spec = CASES.CASE_BY_ID[test["id"]]
            compile_calls, invoke_calls = [], []
            fake = HELPERS.make_fake_tilelang_modules(compile_calls, invoke_calls)
            inputs = {i["name"]: HELPERS.FakeTensor(i["shape"], "float32") for i in test["inputs"]}
            outputs = {o["name"]: HELPERS.FakeTensor(o["shape"], "float32") for o in test["outputs"]}
            refs = {o["name"]: HELPERS.FakeTensor(o["shape"], "float32") for o in test["outputs"]}
            with self.subTest(case=test["id"]), patch.dict(sys.modules, fake):
                RUNNER.run(inputs, outputs, test["launch"])
                RUNNER.reference(inputs, refs, test["launch"])
            self.assertEqual(compile_calls[0][0], spec["op"])
            self.assertEqual(compile_calls[0][2], {"tl.enable_fast_math": False})
            self.assertIsNotNone(outputs["out"].copied_from)
            self.assertIsNotNone(refs["out"].copied_from)

        test = self.tests_by_id["flat_vector_add/flat_vector_add/normal"]
        fake = HELPERS.make_fake_tilelang_modules([], [], fail_compile_for="flat_vector_add")
        inputs = {"x": HELPERS.FakeTensor((256,), "float32"), "y": HELPERS.FakeTensor((256,), "float32")}
        outputs = {"out": HELPERS.FakeTensor((256,), "float32")}
        with patch.dict(sys.modules, fake), redirect_stderr(io.StringIO()) as err:
            code = run.child_main(None, lambda _: RUNNER.run(inputs, outputs, test["launch"]))
        self.assertEqual(code, run.COMPILE_ERROR_EXIT)
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, err.getvalue())

    def test_lean_check_witness_and_real_negative_disagreement(self):
        numeric_torch = HELPERS.make_numeric_torch()
        with patch.dict(sys.modules, {"torch": numeric_torch}):
            xs, ys = [10.0, 1.0, -4.0], [5.0, 3.0, 4.0]
            out = HELPERS.NumericTensor([0.0, 0.0, 0.0], (3,), "float32")
            CASES.torch_reference(
                {"x": HELPERS.NumericTensor(xs, (3,), "float32"), "y": HELPERS.NumericTensor(ys, (3,), "float32")},
                {"out": out},
                CASES.CASE_BY_ID["flat_vector_add/flat_vector_add/normal"],
            )
            self.assertEqual(out.tolist(), [15.0, 4.0, 0.0])
            neg = CASES.negative_expected_values("flat_vector_sub", {"x": xs, "y": ys}, {"m": 3, "n": 3})
            self.assertEqual(neg["out"][1], -2.0)

            neg_test = self.tests_by_id["flat_vector_add/flat_vector_sub/normal"]
            neg_spec = CASES.CASE_BY_ID[neg_test["id"]]
            real_in = {
                inp["name"]: HELPERS.NumericTensor(
                    list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0]),
                    tuple(inp["shape"]),
                    "float32",
                )
                for inp in neg_test["inputs"]
            }
            pos_out = HELPERS.NumericTensor([0.0] * 256, (256,), "float32")
            CASES.torch_reference(real_in, {"out": pos_out}, neg_spec)
            pos_tensor = tensorfile.Tensor("fp32", (256,), CASES._pack_floats("fp32", pos_out.data))
            neg_tensor = CASES.negative_expected_tensors(neg_test, neg_spec)["out"]
            cmp_row = interp_compare.compare(neg_tensor, pos_tensor, neg_test["outputs"][0]["sentinel"])
            self.assertFalse(cmp_row["passed"])
            self.assertGreater(cmp_row["gate"], 0)

    def test_judge_clean_and_failure_paths(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "bundle"
            HELPERS.build_synthetic_tilelang_bundle(raw, self.batch, CASES, RUNNER.COMPILE_ERROR_TAG, SHA)
            report = JUDGE.judge(raw, SHA)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["positive_passed"], 4)
            self.assertEqual(report["negative_disagreed"], 1)
            self.assertIn("`expected_negative_disagreement`", JUDGE.render_markdown(report))
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA, "--format", "markdown"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            bad = Path(tmp) / "bad"
            HELPERS.build_synthetic_tilelang_bundle(
                bad,
                self.batch,
                CASES,
                RUNNER.COMPILE_ERROR_TAG,
                SHA,
                overrides={
                    "flat_vector_add/flat_vector_sub/normal": ("ok", 1.5, 1.5),
                    "flat_vector_add/flat_vector_add/normal": ("compile_error", None, None),
                },
            )
            bad_report = JUDGE.judge(bad, SHA)
            self.assertFalse(bad_report["all_passed"])
            by_id = {r["id"]: r["classification"] for r in bad_report["rows"]}
            self.assertEqual(by_id["flat_vector_add/flat_vector_sub/normal"], "unexpected_positive_match")
            self.assertEqual(by_id["flat_vector_add/flat_vector_add/normal"], "compile_rejected")

            (bad / "DONE").unlink()
            proc_bad = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(bad), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
