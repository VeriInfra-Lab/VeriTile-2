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

    def test_kl2_lean_value_witnesses_for_agreed_pairs(self):
        """Tie all 3 K-L.2 families in this agree batch to their concrete Lean value witnesses."""
        numeric_torch = TL_TEST.make_numeric_torch()

        def _run_ref(op: str, params: dict, inputs: dict, shape: tuple[int, ...], dtype: str):
            out = TL_TEST.NumericTensor([0] * tensorfile.count(shape), shape, dtype)
            with patch.dict(sys.modules, {"torch": numeric_torch}):
                CASES.torch_reference(inputs, {"out": out}, {"op": op, "params": params})
            return out.tolist()

        # VectorAdd: bench/tilelang/examples/elementwise/Check.lean:65-66,100-112 & 131-132,172-184
        for op in ("vector_add", "vector_add_commuted"):
            self.assertEqual(
                _run_ref(
                    op,
                    {"n": 3},
                    {
                        "x": TL_TEST.NumericTensor([10.0, 1.0, -4.0]),
                        "y": TL_TEST.NumericTensor([5.0, 3.0, 4.0]),
                    },
                    (3,),
                    "float32",
                ),
                [15.0, 4.0, 0.0],
                op,
            )
        for op in ("vector_add_tiled", "vector_add_tiled_commuted"):
            self.assertEqual(
                _run_ref(
                    op,
                    {"n": 4, "block": 4},
                    {
                        "x": TL_TEST.NumericTensor([1.0, 2.0, 3.0, 4.0]),
                        "y": TL_TEST.NumericTensor([10.0, 20.0, 30.0, 40.0]),
                    },
                    (4,),
                    "float32",
                ),
                [11.0, 22.0, 33.0, 44.0],
                op,
            )

        # FusedSiLU: bench/tilelang/examples/elementwise/Check.lean:216-218,271-284
        import math

        sig1 = 1.0 / (1.0 + math.exp(-1.0))
        expected_silu_1 = TL_TEST._to_bf16(2.0 + sig1)
        for op in ("fused_silu", "unfused_silu"):
            self.assertEqual(
                _run_ref(
                    op,
                    {"n": 2},
                    {
                        "x": TL_TEST.NumericTensor([0.0, 1.0]),
                        "gate": TL_TEST.NumericTensor([2.0, 1.0]),
                        "residual": TL_TEST.NumericTensor([5.0, 2.0]),
                    },
                    (2,),
                    "bfloat16",
                ),
                [5.0, expected_silu_1],
                op,
            )

        # FusedSwiglu: bench/tilelang/examples/elementwise/Check.lean:339-340,413-431
        sig2 = 1.0 / (1.0 + math.exp(-2.0))
        expected_sw1 = TL_TEST._to_bf16(TL_TEST._to_bf16(1.0 * sig1) * 2.0)
        expected_sw2 = TL_TEST._to_bf16(TL_TEST._to_bf16(2.0 * sig2) * (-3.0))
        for op in ("fused_swiglu", "unfused_swiglu"):
            self.assertEqual(
                _run_ref(
                    op,
                    {"m": 4, "n": 3},
                    {
                        "x": TL_TEST.NumericTensor([0.0, 1.0, 2.0]),
                        "y": TL_TEST.NumericTensor([7.0, 2.0, -3.0]),
                    },
                    (3,),
                    "bfloat16",
                ),
                [0.0, expected_sw1, expected_sw2],
                op,
            )

    def test_forbidden_outcome_every_pair_rejected_by_judge(self):
        """Injecting a mismatched candidate value into each of the 7 pairs fails the judge."""
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_agree_bundle(raw)
            baseline = AGREE_JUDGE.judge(raw, SHA)
            self.assertTrue(baseline["passed"])
            self.assertEqual(len(self.batch["tests"]), 7)

            checked = 0
            for test in self.batch["tests"]:
                tid = test["id"]
                out_spec, = test["outputs"]
                test_dir = raw / tid
                cand_path = test_dir / "candidate/out.tensor"
                meta_path = test_dir / "meta.json"
                orig_cand_bytes = cand_path.read_bytes()
                orig_meta_text = meta_path.read_text(encoding="utf-8")
                try:
                    bad_tensor = tensorfile.Tensor(
                        out_spec["dtype"],
                        tuple(out_spec["shape"]),
                        _pack_constant(out_spec["dtype"], out_spec["shape"], 5.0),
                    )
                    bad_digest = tensorfile.write(cand_path, bad_tensor)
                    meta = json.loads(orig_meta_text)
                    meta["outputs"]["candidate/out.tensor"] = bad_digest
                    write_json(meta_path, meta)

                    with self.subTest(pair=tid):
                        report = AGREE_JUDGE.judge(raw, SHA)
                        self.assertFalse(report["passed"])
                        row = next(r for r in report["rows"] if r["test"] == tid)
                        self.assertFalse(row["passed"])
                    checked += 1
                finally:
                    cand_path.write_bytes(orig_cand_bytes)
                    meta_path.write_text(orig_meta_text, encoding="utf-8")
            self.assertEqual(checked, 7)


if __name__ == "__main__":
    unittest.main()
