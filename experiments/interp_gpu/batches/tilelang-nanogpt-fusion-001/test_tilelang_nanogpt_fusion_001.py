"""CPU tests of the request and judge. The bundles here are synthetic, never GPU evidence."""
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
from gpurun import env, run  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402
from interp.compare import decode  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location("tilelang_nanogpt_fusion_001_" + name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner, judge = load("runner"), load("judge")
COMMIT = "0" * 40


def cells(test, zeroed=None):
    """The float64 nanoGPT cells of a test, optionally with one input zeroed as on the device."""
    data = {}
    for spec in test["inputs"]:
        values = decode(gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"]))[0]
        data[spec["name"]] = [0.0] * len(values) if spec["name"] == zeroed else values
    launch = test["launch"]
    m, n, k = launch["m"], launch["n"], launch["k"]
    out = []
    for r in range(m):
        for c in range(n):
            z = sum(data["x"][r * k + q] * data["w"][c * k + q] for q in range(k)) + data["b"][c]
            out.append(z * (1 + math.erf(z / math.sqrt(2))) / 2 if launch["op"] == "linear_gelu"
                       else data["res"][r * n + c] + z)
    return tensorfile.Tensor("fp32", (m, n), struct.pack(f"<{len(out)}f", *out))


def bundle(path, honest_controls=True):
    batch = runner.build_batch()
    (path / "DONE").touch()
    module, version, _ = env.PINS["tilelang"]
    (path / "env.json").write_text(json.dumps(dict(gpus=[dict(sm=90)], versions={module: version})))
    status = {}
    for test in batch["tests"]:
        folder = path / test["id"]
        for kind in ("out", "ref"):
            (folder / kind).mkdir(parents=True, exist_ok=True)
        control = test["launch"]["control"] if honest_controls else None
        hashes = {"out/y.tensor": tensorfile.write(folder / "out/y.tensor", cells(test, control)),
                  "ref/y.tensor": tensorfile.write(folder / "ref/y.tensor", cells(test))}
        meta = dict(inputs=run.write_inputs(test, folder), outputs=hashes, status="ok", repeats=1,
                    compile_options=test["launch"]["compile_options"],
                    platform=dict(devices=[0], nvlink={}, cudaDevP2PAttrNativeAtomicSupported={},
                                  nvshmem_transport=None))
        (folder / "meta.json").write_text(json.dumps(meta))
        status[test["id"]] = "ok"
    (path / "manifest.json").write_text(json.dumps(dict(
        protocol=1, mode="compare", batch_id=batch["batch_id"], request_commit=COMMIT,
        limits_exceeded=[], env_mismatch=[], tests=status)))


class Batch(unittest.TestCase):
    def test_request(self):
        batch = run.load_batch(HERE)
        self.assertEqual(batch, runner.build_batch())
        self.assertEqual([t["id"] for t in batch["tests"]], [c[0] for c in runner.CASES])
        for test in batch["tests"]:
            self.assertEqual(test["launch"]["compile_options"], {"tl.enable_fast_math": False})
            runner.check_launch(test["launch"])

    def test_launch_pin(self):
        launch = dict(runner.build_batch()["tests"][0]["launch"], source_sha256="0" * 64)
        with self.assertRaises(ValueError):
            runner.check_launch(launch)

    def test_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle(Path(tmp))
            result = judge.judge(tmp, COMMIT)
            self.assertTrue(result["passed"], result)
            with self.assertRaises(ValueError):
                judge.judge(tmp, "1" * 40)

    def test_judge_rejects_controls_that_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle(Path(tmp), honest_controls=False)
            result = judge.judge(tmp, COMMIT)
            self.assertFalse(result["passed"])
            self.assertEqual({v["test"] for v in result["rows"] if not v["ok"]}, judge.CONTROLS)


if __name__ == "__main__":
    unittest.main()
