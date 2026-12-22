"""CPU-only unit tests for `tilelang-l71-adam-update-001` (Issue #2585)."""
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


RUNNER = _load("test_l71_adam_runner", HERE / "runner.py")
JUDGE = _load("test_l71_adam_judge", HERE / "judge.py")
HELPERS = _load("test_l71_helpers", HERE.parent / "tilelang-examples-l71-triton-001" / "l71_test_helpers.py")
CASES = RUNNER.CASES

SHA = "a" * 40


class AdamUpdateBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.tests_by_id = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_pins_and_check_cli(self):
        self.assertEqual(self.batch, RUNNER.build_batch())
        self.assertEqual(self.batch["batch_id"], "tilelang-l71-adam-update-001")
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
        self.assertTrue(CASES.verify_pinned_source(CASES.ADAM_TL).is_file())
        with self.assertRaisesRegex(ValueError, "source_sha256 mismatch"):
            CASES.verify_pinned_source(CASES.ADAM_TL, "0" * 64)
        sample = self.tests_by_id["adam_update/adam_update/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "does not belong to family"):
            RUNNER.run({}, {}, {"case_id": "flat_vector_add/flat_vector_add/normal"})

    def test_all_5_cases_execute_without_mutating_inputs_and_compile_error_tagging(self):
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
            self.assertFalse(inputs["p"].mutated, f"{test['id']} mutated caller p")
            self.assertFalse(inputs["exp_avg"].mutated, f"{test['id']} mutated caller exp_avg")
            for o in test["outputs"]:
                self.assertIsNotNone(outputs[o["name"]].copied_from)
                self.assertIsNotNone(refs[o["name"]].copied_from)

        test = self.tests_by_id["adam_update/adam_update/normal"]
        fake = HELPERS.make_fake_tilelang_modules([], [], fail_compile_for="adam_update")
        inputs = {i["name"]: HELPERS.FakeTensor(i["shape"], "float32") for i in test["inputs"]}
        outputs = {o["name"]: HELPERS.FakeTensor(o["shape"], "float32") for o in test["outputs"]}
        with patch.dict(sys.modules, fake), redirect_stderr(io.StringIO()) as err:
            code = run.child_main(None, lambda _: RUNNER.run(inputs, outputs, test["launch"]))
        self.assertEqual(code, run.COMPILE_ERROR_EXIT)
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, err.getvalue())

    def test_lean_check_witness_and_real_negative_disagreement(self):
        numeric_torch = HELPERS.make_numeric_torch()
        with patch.dict(sys.modules, {"torch": numeric_torch}):
            adam_spec = {
                "op": "adam_update",
                "params": {"m": 4, "n": 3, "lr": 0.25, "wd": 0.5, "beta1": 0.5, "beta2": 0.5},
            }
            p_out = HELPERS.NumericTensor([0.0] * 4, (4,), "float32")
            ea_out = HELPERS.NumericTensor([0.0] * 4, (4,), "float32")
            CASES.torch_reference(
                {
                    "p": HELPERS.NumericTensor([2.0, 4.0, 8.0, 99.0], (4,), "float32"),
                    "grad": HELPERS.NumericTensor([1.0, -2.0, 2.0], (3,), "float32"),
                    "exp_avg": HELPERS.NumericTensor([3.0, -4.0, -2.0, -55.0], (4,), "float32"),
                },
                {"p_out": p_out, "exp_avg_out": ea_out},
                adam_spec,
            )
            self.assertEqual(p_out.tolist(), [1.5, 3.75, 7.0, 99.0])
            self.assertEqual(ea_out.tolist(), [2.0, -3.0, 0.0, -55.0])
            neg_adam = CASES.negative_expected_values(
                "adam_update_wrong_sign",
                {"p": [2.0, 4.0, 8.0, 99.0], "grad": [1.0, -2.0, 2.0], "exp_avg": [3.0, -4.0, -2.0, -55.0]},
                adam_spec["params"],
            )
            self.assertEqual(neg_adam["p_out"][0], 2.0)

            neg_test = self.tests_by_id["adam_update/adam_update_wrong_sign/normal"]
            neg_spec = CASES.CASE_BY_ID[neg_test["id"]]
            real_in = {
                inp["name"]: HELPERS.NumericTensor(
                    list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0]),
                    tuple(inp["shape"]),
                    "float32",
                )
                for inp in neg_test["inputs"]
            }
            pos_outs = {
                o["name"]: HELPERS.NumericTensor([0.0] * 256, (256,), "float32")
                for o in neg_test["outputs"]
            }
            CASES.torch_reference(real_in, pos_outs, neg_spec)
            neg_tensors = CASES.negative_expected_tensors(neg_test, neg_spec)
            for out_spec in neg_test["outputs"]:
                name = out_spec["name"]
                pos_t = tensorfile.Tensor("fp32", (256,), CASES._pack_floats("fp32", pos_outs[name].data))
                cmp_row = interp_compare.compare(neg_tensors[name], pos_t, out_spec["sentinel"])
                if name == "p_out":
                    self.assertFalse(cmp_row["passed"])
                    self.assertGreater(cmp_row["gate"], 0)
                else:
                    self.assertTrue(cmp_row["passed"])

    def test_judge_clean_and_failure_paths(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "bundle"
            HELPERS.build_synthetic_tilelang_bundle(raw, self.batch, CASES, RUNNER.COMPILE_ERROR_TAG, SHA)
            report = JUDGE.judge(raw, SHA)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["positive_passed"], 4)
            self.assertEqual(report["negative_disagreed"], 1)

            bad = Path(tmp) / "bad"
            HELPERS.build_synthetic_tilelang_bundle(
                bad,
                self.batch,
                CASES,
                RUNNER.COMPILE_ERROR_TAG,
                SHA,
                overrides={"adam_update/adam_update_wrong_sign/normal": ("ok", 1.5, 1.5)},
            )
            bad_report = JUDGE.judge(bad, SHA)
            self.assertFalse(bad_report["all_passed"])
            by_id = {r["id"]: r["classification"] for r in bad_report["rows"]}
            self.assertEqual(by_id["adam_update/adam_update_wrong_sign/normal"], "unexpected_positive_match")


if __name__ == "__main__":
    unittest.main()
