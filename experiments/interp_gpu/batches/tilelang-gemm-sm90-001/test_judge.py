"""Synthetic CPU unit tests for `tilelang-gemm-sm90-001/judge.py`."""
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
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]

from gpurun import run
from gpurun.bundle import write_json
from interp import gen_inputs, tensorfile
import judge
import runner

COMMIT_SHA = "a" * 40


def _fill_tensor(dtype, shape, value, *, sentinel_override=None):
    n = tensorfile.count(shape)
    if dtype == "fp32":
        elem = struct.pack("<f", float(value))
    elif dtype == "fp16":
        elem = struct.pack("<e", float(value))
    elif dtype == "bf16":
        elem = gen_inputs.encode_float("bf16", float(value))
    else:
        raise ValueError(f"unsupported dtype {dtype!r}")
    data = bytearray(elem * n)
    if sentinel_override is not None:
        mark = tensorfile.sentinel_bytes(dtype, sentinel_override)
        data[0:len(mark)] = mark
    return tensorfile.Tensor(dtype, shape, bytes(data))


class JudgeSyntheticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.cases = {t["id"]: t for t in cls.batch["tests"]}

    def _build_bundle(self, raw, overrides=None, *, commit=COMMIT_SHA, sm=90, tilelang_ver="0.1.15+cuda.git35850c06"):
        overrides = overrides or {}
        statuses = {}
        for test in self.batch["tests"]:
            tid = test["id"]
            cfg = overrides.get(tid, {"status": "ok", "out": 1.0, "ref": 1.0})
            status = cfg["status"]
            statuses[tid] = status
            tdir = raw / tid
            tdir.mkdir(parents=True)
            inputs = {
                inp["name"]: {
                    "match": True,
                    "sha256": inp["sha256"],
                    "expected_sha256": inp["sha256"],
                }
                for inp in test["inputs"]
            }
            meta = {
                "status": status,
                "inputs": inputs,
                "outputs": {},
                "repeats": 1,
                "platform": {
                    "devices": [0],
                    "cudaDevP2PAttrNativeAtomicSupported": {},
                    "nvlink": {},
                    "nvshmem_transport": None,
                },
            }
            if status == "ok":
                out_spec, = test["outputs"]
                for kind, val_key in (("out", "out"), ("ref", "ref")):
                    (tdir / kind).mkdir()
                    sentinel_ov = out_spec["sentinel"] if (kind == "out" and cfg.get("unwritten")) else None
                    tensor = _fill_tensor(
                        out_spec["dtype"],
                        out_spec["shape"],
                        cfg[val_key],
                        sentinel_override=sentinel_ov,
                    )
                    rel = f"{kind}/out.tensor"
                    meta["outputs"][rel] = tensorfile.write(tdir / rel, tensor)
            elif status == "compile_error":
                meta["exit_code"] = cfg.get("exit_code", run.COMPILE_ERROR_EXIT)
                if cfg.get("tagged", True):
                    cause = cfg.get("cause", "TVMError: unsupported operand scope on sm_90")
                    stderr = (
                        f"{cause}\n\n"
                        "The above exception was the direct cause of the following exception:\n\n"
                        f"{runner.COMPILE_ERROR_TAG} for {tid}\n"
                    )
                else:
                    stderr = "SomeOtherCompileError: untagged failure\n"
                if cfg.get("write_stderr", True):
                    (tdir / "stderr.log").write_text(stderr, encoding="utf-8")
            elif status in ("runtime_error", "timeout"):
                meta["exit_code"] = 1 if status == "runtime_error" else None
                (tdir / "stderr.log").write_text(f"{status}: synthetic detail\n", encoding="utf-8")
            write_json(tdir / "meta.json", meta)

        write_json(
            raw / "manifest.json",
            {
                "batch_id": runner.BATCH_ID,
                "protocol": 1,
                "mode": "compare",
                "env_mismatch": [],
                "limits_exceeded": [],
                "request_commit": commit,
                "tests": statuses,
            },
        )
        write_json(
            raw / "env.json",
            {
                "gpus": [{"name": "NVIDIA H800", "sm": sm}],
                "versions": {"tilelang": tilelang_ver},
            },
        )
        (raw / "DONE").touch()

    def _run_cli(self, raw, *, commit=COMMIT_SHA, fmt="json"):
        cmd = [
            sys.executable,
            "-B",
            str(HERE / "judge.py"),
            str(raw),
            "--request-commit",
            commit,
            "--format",
            fmt,
        ]
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_all_pass_deterministic_json_and_markdown(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            p1 = self._run_cli(raw, fmt="json")
            p2 = self._run_cli(raw, fmt="json")
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertEqual(p1.stdout, p2.stdout)
            report = json.loads(p1.stdout)
            self.assertEqual(report["total_cases"], 24)
            self.assertTrue(report["conservative_controls_passed"])
            self.assertTrue(report["all_clean"])
            self.assertEqual(report["counts"]["match_bit_identical"], 24)

            md1 = self._run_cli(raw, fmt="markdown")
            md2 = self._run_cli(raw, fmt="markdown")
            self.assertEqual(md1.returncode, 0, md1.stderr)
            self.assertEqual(md1.stdout, md2.stdout)
            self.assertIn("`tilelang-gemm-sm90-001`", md1.stdout)
            self.assertIn("`frag-copy-remap-thread-fp16`", md1.stdout)

    def test_compile_rejected_and_within_tolerance_still_clean(self):
        overrides = {
            # Non-conservative probes compile-rejected (tagged)
            "sr-nn-fp16-fp32": {"status": "compile_error", "tagged": True, "cause": "ValueError: B must be shared"},
            "rr-nn-fp16-fp32": {"status": "compile_error", "tagged": True, "cause": "ValueError: A and B cannot both be fragment"},
            "rs-tn-fp16-fp32": {"status": "compile_error", "tagged": True, "cause": "ValueError: rs WGMMA forbids transpose_A"},
            "frag-copy-remap-thread-fp16": {"status": "compile_error", "tagged": True, "cause": "ValueError: thread layout mismatch"},
            # Within-tolerance finite difference (1/128 = 0.0078125 < 0.01 + 0.01 * 1.0 = 0.02)
            "ss-nn-fp16-fp16": {"status": "ok", "out": 1.0 + 1 / 128, "ref": 1.0},
        }
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw, overrides)
            proc = self._run_cli(raw)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["conservative_controls_passed"])
            self.assertTrue(report["all_clean"])
            self.assertEqual(report["counts"]["compile_rejected"], 4)
            self.assertEqual(report["counts"]["match_within_tolerance"], 1)
            self.assertEqual(report["counts"]["match_bit_identical"], 19)
            rows = {r["id"]: r for r in report["rows"]}
            self.assertEqual(rows["sr-nn-fp16-fp32"]["error_summary"], "ValueError: B must be shared")
            self.assertEqual(rows["frag-copy-remap-thread-fp16"]["classification"], "compile_rejected")
            self.assertEqual(rows["ss-nn-fp16-fp16"]["classification"], "match_within_tolerance")
            self.assertGreater(rows["ss-nn-fp16-fp16"]["vs_torch"]["max_abs"], 0.0)

    def test_mismatches_untagged_compile_runtime_and_control_failure_exit_1(self):
        cases = [
            ("numerical_mismatch", {"rs-tn-fp16-fp16": {"status": "ok", "out": 2.0, "ref": 1.0}}, "rs-tn-fp16-fp16"),
            ("footprint_mismatch", {"ss-nn-bf16-fp32": {"status": "ok", "out": 1.0, "ref": 1.0, "unwritten": True}}, "ss-nn-bf16-fp32"),
            ("compile_error", {"sr-nn-fp16-fp16": {"status": "compile_error", "tagged": False}}, "sr-nn-fp16-fp16"),
            ("runtime_error", {"rr-nn-bf16-fp32": {"status": "runtime_error"}}, "rr-nn-bf16-fp32"),
            ("timeout", {"frag-copy-remap-reg-fp16": {"status": "timeout"}}, "frag-copy-remap-reg-fp16"),
            ("compile_rejected", {"ss-nn-fp16-fp32": {"status": "compile_error", "tagged": True}}, "ss-nn-fp16-fp32"),
        ]
        for expected_cls, overrides, target_id in cases:
            with self.subTest(expected=expected_cls, target=target_id), TemporaryDirectory() as tmp:
                raw = Path(tmp)
                self._build_bundle(raw, overrides)
                proc = self._run_cli(raw)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                report = json.loads(proc.stdout)
                self.assertFalse(report["all_clean"])
                rows = {r["id"]: r for r in report["rows"]}
                self.assertEqual(rows[target_id]["classification"], expected_cls)
                if target_id == "ss-nn-fp16-fp32":
                    self.assertFalse(report["conservative_controls_passed"])

    def test_invalid_evidence_exits_2(self):
        pinned = runner.build_batch()
        with patch.object(runner, "build_batch", return_value=pinned):
            # 1. Wrong request commit
            with TemporaryDirectory() as tmp:
                raw = Path(tmp)
                self._build_bundle(raw)
                self.assertEqual(self._run_cli(raw, commit="b" * 40).returncode, 2)

            # 2. Wrong GPU architecture (sm_80)
            with TemporaryDirectory() as tmp:
                raw = Path(tmp)
                self._build_bundle(raw, sm=80)
                self.assertEqual(self._run_cli(raw).returncode, 2)

            # 3. Wrong tilelang pin
            with TemporaryDirectory() as tmp:
                raw = Path(tmp)
                self._build_bundle(raw, tilelang_ver="0.1.15+cuda.gitdeadbeef")
                self.assertEqual(self._run_cli(raw).returncode, 2)

            # 4. Missing DONE marker
            with TemporaryDirectory() as tmp:
                raw = Path(tmp)
                self._build_bundle(raw)
                (raw / "DONE").unlink()
                self.assertEqual(self._run_cli(raw).returncode, 2)

            # 5. Missing DL-03 platform record
            with TemporaryDirectory() as tmp:
                raw = Path(tmp)
                self._build_bundle(raw)
                meta_path = raw / "ss-nn-fp16-fp32" / "meta.json"
                meta = json.loads(meta_path.read_text())
                meta["platform"] = {}
                write_json(meta_path, meta)
                self.assertEqual(self._run_cli(raw).returncode, 2)

            # 6. Corrupt output tensor bytes (SHA-256 mismatch)
            with TemporaryDirectory() as tmp:
                raw = Path(tmp)
                self._build_bundle(raw)
                (raw / "ss-nn-fp16-fp32" / "out" / "out.tensor").write_bytes(b"corrupt")
                self.assertEqual(self._run_cli(raw).returncode, 2)

            # 7. Missing stderr.log for compile_error
            with TemporaryDirectory() as tmp:
                raw = Path(tmp)
                self._build_bundle(raw, {"sr-nn-fp16-fp32": {"status": "compile_error", "write_stderr": False}})
                self.assertEqual(self._run_cli(raw).returncode, 2)


if __name__ == "__main__":
    unittest.main()
