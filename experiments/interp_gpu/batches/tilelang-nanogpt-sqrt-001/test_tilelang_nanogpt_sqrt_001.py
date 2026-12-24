"""CPU-only checks of the `tilelang-nanogpt-sqrt-001` request, harness helpers and judge."""
import ast
import json
from pathlib import Path
import contextlib
import io
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3] / "scripts")]

import judge
import runner
from gpurun import run as gpurun_run
from interp import tensorfile

BATCH = json.loads((HERE / "batch.json").read_text())
SHA = "b" * 40


def functions(path):
    tree = ast.parse((runner.ROOT / path).read_text())
    return {f.name: ast.unparse(f) for f in tree.body if isinstance(f, ast.FunctionDef)}


def fp32(shape, scale=1.0):
    n = 1
    for d in shape:
        n *= d
    return tensorfile.Tensor("fp32", shape, struct.pack(f"<{n}f", *[scale * (k % 7 + 1) for k in range(n)]))


class Request(unittest.TestCase):
    def test_batch_is_current(self):
        self.assertEqual(runner.main(["--check"]), 0)

    def test_restatements_change_only_the_power(self):
        # Each restated kernel is its original with `e ** 0.5` written `T.sqrt(e)`, nothing else.
        for family, kernel, _, _ in runner.KERNELS:
            with self.subTest(kernel=kernel):
                original = functions(runner.SOURCES[family]["original"])[kernel]
                restated = functions(runner.SOURCES[family]["restated"])[kernel]
                self.assertIn(" ** 0.5", original.replace("2.0 ** 0.5", ""))
                self.assertNotIn("**", restated.replace("2.0 ** 0.5", ""))
                self.assertIn("T.sqrt(", restated)
                undo = restated
                for a, b in (("T.sqrt(v1 / Cfg[5])", "(v1 / Cfg[5]) ** 0.5"),
                             ("T.sqrt(2.0 * Consts[1])", "(2.0 * Consts[1]) ** 0.5"),
                             ("T.sqrt(Total[0])", "Total[0] ** 0.5"),
                             ("T.sqrt(var + 1e-05)", "(var + 1e-05) ** 0.5")):
                    undo = undo.replace(a, b)
                self.assertEqual(undo, original)

    def test_rejection_is_read_from_the_exception_chain(self):
        try:
            try:
                raise TypeError("unsupported operand type(s) for ** or pow(): 'Div' and 'float'")
            except TypeError as inner:
                raise RuntimeError("eager builder failed") from inner
        except RuntimeError as error:
            self.assertIn(runner.POW_ERROR, runner.pow_rejection(error))
        self.assertIsNone(runner.pow_rejection(TypeError("some other type error")))
        self.assertIsNone(runner.pow_rejection(ValueError(runner.POW_ERROR)))


class Judge(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name)
        (self.raw / "DONE").touch()
        (self.raw / "env.json").write_text(json.dumps({"gpus": [{"name": "H800", "sm": 90}], "nodes": 1,
                                                        "versions": {"tilelang": "0.1.6+git35850c0"}}))
        self.manifest = {"protocol": 1, "mode": "compare", "batch_id": BATCH["batch_id"],
                         "request_commit": SHA, "env_mismatch": [], "limits_exceeded": [], "tests": {}}
        for test in BATCH["tests"]:
            self.fixture(test)
        patcher = mock.patch.object(judge, "require_platform", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def fixture(self, test, status=None, scale=1.0, stderr=None):
        kind = test["launch"]["kind"]
        status = status or ("ok" if kind == "restated" else "compile_error")
        directory = self.raw / test["id"]
        directory.mkdir(parents=True, exist_ok=True)
        inputs = {s["name"]: dict(match=True, sha256=s["sha256"], expected_sha256=s["sha256"])
                  for s in test["inputs"]}
        meta = {"status": status, "inputs": inputs, "outputs": {}, "repeats": 1}
        if status == "ok" and kind == "restated":
            for spec in test["outputs"]:
                for which, factor in (("out", scale), ("ref", 1.0)):
                    name = f"{which}/{spec['name']}.tensor"
                    (directory / which).mkdir(exist_ok=True)
                    meta["outputs"][name] = tensorfile.write(directory / name, fp32(spec["shape"], factor))
        if status == "compile_error":
            meta["exit_code"] = 3
            text = stderr if stderr is not None else (
                f"{runner.TAG}: {test['launch']['kernel']}: TypeError: {runner.POW_ERROR}: 'Div' and 'float'\n")
            (directory / "stderr.log").write_text(text)
        (directory / "meta.json").write_text(json.dumps(meta))
        self.manifest["tests"][test["id"]] = status
        (self.raw / "manifest.json").write_text(json.dumps(self.manifest))

    def test_pass(self):
        report = judge.judge(self.raw, SHA)
        self.assertEqual(report["verdict"], "PASS", report)
        result = subprocess.run([sys.executable, "-B", "-c",
                                 "import sys; sys.path.insert(0, sys.argv[1]); import judge; from unittest import mock; "
                                 "mock.patch.object(judge, 'require_platform').start(); "
                                 "raise SystemExit(judge.main(sys.argv[2:]))",
                                 str(HERE), str(self.raw), "--request-commit", SHA],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_wrong_restated_output_fails(self):
        # The positive branch must not pass by construction: a wrong output fails.
        restated = next(t for t in BATCH["tests"] if t["launch"]["kind"] == "restated")
        self.fixture(restated, scale=1.5)
        report = judge.judge(self.raw, SHA)
        self.assertEqual(report["tests"][restated["id"]]["verdict"], "FAIL")
        self.assertEqual(report["verdict"], "FAIL")

    def test_restated_compile_error_fails(self):
        restated = next(t for t in BATCH["tests"] if t["launch"]["kind"] == "restated")
        self.fixture(restated, status="compile_error", stderr="other\n")
        self.assertEqual(judge.judge(self.raw, SHA)["verdict"], "FAIL")

    def test_original_that_runs_fails(self):
        original = next(t for t in BATCH["tests"] if t["launch"]["kind"] == "original")
        self.fixture(original, status="runtime_error")
        report = judge.judge(self.raw, SHA)
        self.assertEqual(report["tests"][original["id"]]["verdict"], "FAIL")

    def test_original_that_compiles_is_compile_error_and_fails(self):
        # #2837 review follow-up (b): `SqrtBatchOriginalCompiled` contains `compil`, so gpurun exits
        # with its compile-error code; the stderr lacks the tagged rejection, so the judge says FAIL.
        original = next(t for t in BATCH["tests"] if t["launch"]["kind"] == "original")
        kernel = original["launch"]["kernel"]

        def body(_):
            raise runner.SqrtBatchOriginalCompiled(f"{kernel}: the original `**` kernel compiled")

        with contextlib.redirect_stderr(io.StringIO()) as err:
            code = gpurun_run.child_main(None, body)
        self.assertEqual(code, gpurun_run.COMPILE_ERROR_EXIT)
        self.assertEqual(code, 3)
        self.assertIn("SqrtBatchOriginalCompiled", err.getvalue())
        self.fixture(original, status="compile_error", stderr=err.getvalue())
        report = judge.judge(self.raw, SHA)
        self.assertEqual(report["tests"][original["id"]]["verdict"], "FAIL")
        self.assertEqual(report["verdict"], "FAIL")

    def test_original_rejected_for_another_reason_fails(self):
        original = next(t for t in BATCH["tests"] if t["launch"]["kind"] == "original")
        self.fixture(original, stderr="SomeCompileError: lowering failed\n")
        self.assertEqual(judge.judge(self.raw, SHA)["verdict"], "FAIL")

    def test_wrong_commit_is_invalid(self):
        with self.assertRaises(ValueError):
            judge.judge(self.raw, "c" * 40)


if __name__ == "__main__":
    unittest.main()
