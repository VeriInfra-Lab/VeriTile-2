"""CPU-only protocol-1 fixtures for the D1 receiver judge."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import judge
from interp import tensorfile


HERE = Path(__file__).resolve().parent
BATCH = json.loads((HERE / "batch.json").read_text())
CONTROL, CANDIDATE = (test["id"] for test in BATCH["tests"])
SHA = "a" * 40
PLATFORM = {"devices": [0], "cudaDevP2PAttrNativeAtomicSupported": {},
            "nvlink": {}, "nvshmem_transport": None}
SOURCE = list(range(1, 25))
BLANK = [-127] * 24


def write_json(path, obj):
    path.write_text(json.dumps(obj))


def payload(dtype, elements):
    if dtype == "bf16":
        return b"".join(struct.pack("<f", v)[2:] for v in elements)
    code = {"int32": "i", "int64": "q"}[dtype]
    return struct.pack(f"<{len(elements)}{code}", *elements)


class ReceiverJudge(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name)
        (self.raw / "DONE").touch()
        write_json(self.raw / "env.json", {
            "gpus": [{"name": "H800", "sm": 90}], "nodes": 1,
            "versions": {"triton_dist": "0.1+git7908e4e"},
        })
        self.manifest = {"protocol": 1, "mode": "compare", "batch_id": BATCH["batch_id"],
                         "request_commit": SHA, "env_mismatch": [], "limits_exceeded": [],
                         "tests": {CONTROL: "ok", CANDIDATE: "ok"}}
        write_json(self.raw / "manifest.json", self.manifest)
        for test in BATCH["tests"]:
            self.fixture(test)

    def fixture(self, test, *, status="ok", sentinel=None, platform=PLATFORM, **changes):
        directory = self.raw / test["id"]
        (directory / "out").mkdir(parents=True, exist_ok=True)
        meta = {"status": status, "platform": platform, "outputs": {}, "inputs": {}, "repeats": 1}
        self.manifest["tests"][test["id"]] = status
        write_json(self.raw / "manifest.json", self.manifest)
        if status == "ok":
            n = test["launch"]["count"]
            p = 2 ** 30
            values = {
                "rows": [0, 1023, 1024, p - 1, p, n - 1, n, -p, 1023 - p, n - 1 - 2 * p, n - 2 * p, -1],
                "splits": [n, 0], "source": SOURCE, "before": BLANK,
                "after": SOURCE[:2] + BLANK[2:] if test["id"] == CONTROL else BLANK,
            }
            values.update(changes)
            for spec in test["outputs"]:
                name, dtype = spec["name"], spec["dtype"]
                data = payload(dtype, values[name])
                if name == sentinel:
                    mark = tensorfile.sentinel_bytes(dtype, spec["sentinel"])
                    data = data[:-len(mark)] + mark
                path = f"out/{name}.tensor"
                tensor = tensorfile.Tensor(dtype, spec["shape"], data)
                meta["outputs"][path] = tensorfile.write(directory / path, tensor)
        write_json(directory / "meta.json", meta)

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(HERE / "judge.py"), str(self.raw), *args],
                              capture_output=True, text=True, check=False)

    def test_confirmed_and_informational_groups(self):
        result = self.cli("--request-commit", SHA, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["verdict"], "confirmed")
        self.assertEqual(report["tests"][CONTROL]["verdict"], "copy observed")
        candidate = report["tests"][CANDIDATE]
        self.assertEqual(candidate["verdict"], "skip observed")
        self.assertEqual(candidate["row_zero"]["after"], [-127, -127])
        info = candidate["informational"]
        self.assertEqual([v["row"] for v in info["sign_boundary"]], [2**30 - 1, 2**30])
        self.assertEqual([v["row"] for v in info["tail"]], [2**31 - 1024, 2**31 - 1023])
        self.assertEqual([v["row"] for v in info["negative_padding"]],
                         [-2**30, 1023 - 2**30, -1024, -1023, -1])

    def test_refuted_when_candidate_copies_row_zero(self):
        self.fixture(BATCH["tests"][1], after=SOURCE[:2] + BLANK[2:])
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("receiver/candidate candidate refuted on hardware", result.stdout)
        self.assertIn("informational negative_padding", result.stdout)
        self.assertEqual(judge.judge_bundle(self.raw)["verdict"], "candidate refuted on hardware")

    def test_control_must_copy_both_columns(self):
        for first in ([-127, -127], [1, -127], [2, 1]):
            with self.subTest(first=first):
                self.fixture(BATCH["tests"][0], after=first + SOURCE[2:])
                report = judge.judge_bundle(self.raw)
                self.assertEqual(report["tests"][CONTROL]["verdict"], "inconclusive")
                self.assertEqual(report["tests"][CANDIDATE]["verdict"], "skip observed")
                self.assertEqual(report["verdict"], "inconclusive")

    def test_skip_requires_all_samples_and_baseline(self):
        candidate = BATCH["tests"][1]
        for ix in range(24):
            with self.subTest(index=ix):
                changed = BLANK.copy()
                changed[ix] = SOURCE[ix]
                self.fixture(candidate, after=changed)
                self.assertEqual(judge.judge_bundle(self.raw)["verdict"], "inconclusive")
        self.fixture(candidate, before=[0] * 24, after=[0] * 24)
        self.assertEqual(judge.judge_bundle(self.raw)["verdict"], "inconclusive")

    def test_sentinel_and_wrong_request_observations(self):
        for test in BATCH["tests"]:
            for case in ({"sentinel": "rows"}, {"sentinel": "splits"}, {"sentinel": "source"},
                         {"rows": list(range(12))}, {"splits": [test["launch"]["count"], 1]}):
                with self.subTest(test=test["id"], case=case):
                    self.fixture(test, **case)
                    report = judge.judge_bundle(self.raw)
                    self.assertEqual(report["tests"][test["id"]]["verdict"], "inconclusive")
                    self.assertEqual(report["verdict"], "inconclusive")
            self.fixture(test)

    def test_faults_are_inconclusive_even_with_stale_files(self):
        for test in BATCH["tests"]:
            for status in ("timeout", "runtime_error", "compile_error", "skipped_env", "input_mismatch"):
                with self.subTest(test=test["id"], status=status):
                    self.fixture(test, status=status)
                    report = judge.judge_bundle(self.raw)
                    self.assertEqual(report["tests"][test["id"]]["verdict"], "inconclusive")
                    self.assertEqual(report["verdict"], "inconclusive")
            self.fixture(test)

    def test_no_platform_no_verdict(self):
        self.fixture(BATCH["tests"][1], platform={})
        with self.assertRaisesRegex(ValueError, "invalid platform record"):
            judge.judge_bundle(self.raw)
        result = self.cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid platform record", result.stderr)

    def test_wrong_shape_with_consistent_hash_rejected(self):
        directory = self.raw / CONTROL
        path = directory / "out/after.tensor"
        meta = json.loads((directory / "meta.json").read_text())
        flat = tensorfile.Tensor("bf16", (24,), tensorfile.read(path).data)
        meta["outputs"]["out/after.tensor"] = tensorfile.write(path, flat)
        write_json(directory / "meta.json", meta)
        with self.assertRaisesRegex(ValueError, "shape"):
            judge.judge_bundle(self.raw)

    def test_corrupt_tensor_and_wrong_commit_rejected(self):
        self.assertEqual(self.cli("--request-commit", "b" * 40).returncode, 2)
        path = self.raw / CANDIDATE / "out/after.tensor"
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        with self.assertRaisesRegex(ValueError, "sha256"):
            judge.judge_bundle(self.raw)


if __name__ == "__main__":
    unittest.main()
