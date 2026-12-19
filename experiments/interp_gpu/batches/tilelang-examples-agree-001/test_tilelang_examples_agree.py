"""CPU-only unit tests for `tilelang-examples-agree-001` (Issue #235 Wave 1)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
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

from gpurun import agree, run  # noqa: E402
from gpurun.bundle import write_json  # noqa: E402
from interp import compare_pair, gen_inputs, tensorfile  # noqa: E402


def _load_local(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AGREE_RUNNER = _load_local("test_agree_runner", HERE / "runner.py")
AGREE_JUDGE = _load_local("test_agree_judge", HERE / "judge.py")
TL_DIR = HERE.parent / AGREE_RUNNER.TILELANG_COMPARE_BATCH_ID
TL_TEST = _load_local("test_tl_ex_helpers", TL_DIR / "test_tilelang_examples.py")
CASES = AGREE_RUNNER.CASES

SHA = "d" * 40


def _pack_constant(dtype: str, shape: list[int], value: float) -> bytes:
    n = tensorfile.count(shape)
    if dtype == "fp32":
        return struct.pack("<f", value) * n
    if dtype == "bf16":
        bits = struct.unpack("<I", struct.pack("<f", value))[0] >> 16
        return struct.pack("<H", bits) * n
    raise ValueError(f"unsupported dtype {dtype}")


class TileLangExamplesAgreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.tl_batch = run.load_batch(TL_DIR)
        cls.by_id = {t["id"]: t for t in cls.batch["tests"]}
        cls.tl_by_id = {t["id"]: t for t in cls.tl_batch["tests"]}

    def test_manifest_protocol_and_input_parity(self):
        self.assertEqual(self.batch, AGREE_RUNNER.build_batch())
        agree.check_request(self.batch)
        self.assertEqual(self.batch["batch_id"], "tilelang-examples-agree-001")
        self.assertEqual(self.batch["mode"], "agree")
        self.assertEqual(self.batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang"})
        self.assertEqual(len(self.batch["tests"]), 7)

        proc = subprocess.run(
            [sys.executable, "-B", str(HERE / "runner.py"), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        for pair_spec in CASES.AGREE_PAIRS:
            test = self.by_id[pair_spec["id"]]
            orig = self.tl_by_id[pair_spec["original_case_id"]]
            cand = self.tl_by_id[pair_spec["candidate_case_id"]]
            self.assertEqual(test["inputs"], orig["inputs"])
            self.assertEqual(test["inputs"], cand["inputs"])
            self.assertEqual(test["outputs"], orig["outputs"])
            self.assertEqual(test["outputs"], cand["outputs"])
            for inp in test["inputs"]:
                actual = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]).sha256()
                self.assertEqual(inp["sha256"], actual)

    def test_all_7_agree_pairs_execute_original_and_candidate(self):
        dtype_map = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
        for pair_spec in CASES.AGREE_PAIRS:
            test = self.by_id[pair_spec["id"]]
            compile_calls, invoke_calls = [], []
            fake = TL_TEST.make_fake_modules(compile_calls, invoke_calls)
            inputs = {
                inp["name"]: TL_TEST.FakeTensor(inp["shape"], dtype_map[inp["dtype"]])
                for inp in test["inputs"]
            }
            orig_out = {
                out["name"]: TL_TEST.FakeTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }
            cand_out = {
                out["name"]: TL_TEST.FakeTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }
            with self.subTest(pair=pair_spec["id"]), patch.dict(sys.modules, fake):
                AGREE_RUNNER.original(inputs, orig_out, test["launch"])
                n_orig = len(compile_calls)
                AGREE_RUNNER.candidate(inputs, cand_out, test["launch"])
            self.assertGreater(n_orig, 0)
            self.assertGreater(len(compile_calls), n_orig)
            self.assertIsNotNone(orig_out["out"].copied_from)
            self.assertIsNotNone(cand_out["out"].copied_from)

        sample = self.by_id["elementwise/vector_add_vs_commuted/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            AGREE_RUNNER.original({}, {}, {**sample, "source_sha256": "0" * 64})

    def _build_agree_bundle(self, raw: Path, overrides: dict | None = None):
        overrides = overrides or {}
        statuses = {}
        for test in self.batch["tests"]:
            tid = test["id"]
            status, orig_val, cand_val = overrides.get(tid, ("ok", 1.25, 1.25))
            statuses[tid] = status
            test_dir = raw / tid
            test_dir.mkdir(parents=True)
            inputs_meta = {
                inp["name"]: {"match": True, "sha256": inp["sha256"], "expected_sha256": inp["sha256"]}
                for inp in test["inputs"]
            }
            meta = {
                "status": status,
                "inputs": inputs_meta,
                "outputs": {},
                "repeats": 1,
                "compile_options": test["launch"]["compile_options"],
                "platform": {
                    "devices": [0],
                    "cudaDevP2PAttrNativeAtomicSupported": {},
                    "nvlink": {},
                    "nvshmem_transport": None,
                },
            }
            if status == "ok":
                out_spec, = test["outputs"]
                for side, val in (("original", orig_val), ("candidate", cand_val)):
                    rel = f"{side}/out.tensor"
                    (test_dir / side).mkdir()
                    t = tensorfile.Tensor(
                        out_spec["dtype"],
                        tuple(out_spec["shape"]),
                        _pack_constant(out_spec["dtype"], out_spec["shape"], val),
                    )
                    meta["outputs"][rel] = tensorfile.write(test_dir / rel, t)
            write_json(test_dir / "meta.json", meta)
        write_json(
            raw / "manifest.json",
            {
                "batch_id": self.batch["batch_id"],
                "protocol": 1,
                "mode": "agree",
                "env_mismatch": [],
                "limits_exceeded": [],
                "request_commit": SHA,
                "tests": statuses,
            },
        )
        write_json(raw / "env.json", {"gpus": [{"sm": 90}], "versions": {"tilelang": "0.1+git35850c0"}})
        (raw / "DONE").touch()

    def test_compare_pair_and_judge_cli(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_agree_bundle(raw)

            # Protocol's built-in interp.compare_pair works directly on this batch.
            built = compare_pair.build(HERE, raw)
            self.assertTrue(built["passed"])
            self.assertEqual(len(built["rows"]), 7)

            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["passed"])
            self.assertEqual(report["total_pairs"], 7)

            md = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "judge.py"),
                    str(raw),
                    "--request-commit",
                    SHA,
                    "--format",
                    "markdown",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(md.returncode, 0, md.stderr)
            self.assertIn("`tilelang-examples-agree-001`", md.stdout)

        # Mismatch fails with exit code 1; wrong commit fails with exit code 2.
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_agree_bundle(
                raw, overrides={"elementwise/fused_silu_vs_unfused/normal": ("ok", 1.25, 5.0)}
            )
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)

            bad = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", "0" * 40],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
