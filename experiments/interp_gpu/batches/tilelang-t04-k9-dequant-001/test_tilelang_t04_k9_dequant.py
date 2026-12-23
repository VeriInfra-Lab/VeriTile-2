"""CPU-only unit tests for `tilelang-t04-k9-dequant-001` (Issue #2587 Part 3B)."""
from __future__ import annotations

from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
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


RUNNER = _load("test_t04_k9_runner", HERE / "runner.py")
JUDGE = _load("test_t04_k9_judge", HERE / "judge.py")
SRC = _load("test_t04_k9_src", ROOT / RUNNER.SOURCE_REL)

SHA = "c" * 40


def _round_bf16(val: float) -> float:
    raw = gen_inputs.encode_float("bf16", float(val))
    bits = struct.unpack("<H", raw)[0]
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


class _FakeTensor:
    def __init__(self, data, shape, dtype="float32"):
        self.data = [float(x) for x in data]
        self.shape = tuple(shape)
        self.dtype = dtype
        self.copied_from = None

    def to(self, dtype):
        if dtype == "bfloat16":
            return _FakeTensor([_round_bf16(x) for x in self.data], self.shape, dtype="bfloat16")
        return _FakeTensor(self.data, self.shape, dtype=dtype)

    def repeat_interleave(self, repeats: int, dim: int = 1):
        assert dim == 1 and len(self.shape) == 2
        m, ng = self.shape
        out = []
        for r in range(m):
            for g in range(ng):
                out.extend([self.data[r * ng + g]] * repeats)
        return _FakeTensor(out, (m, ng * repeats), self.dtype)

    def __mul__(self, other):
        return _FakeTensor([x * y for x, y in zip(self.data, other.data)], self.shape, self.dtype)

    def copy_(self, other):
        self.copied_from = other
        if isinstance(other, _FakeTensor):
            self.data = list(other.data)
        return self


def _make_fake_torch():
    mod = types.ModuleType("torch")
    mod.float32 = "float32"
    mod.bfloat16 = "bfloat16"
    return mod


def _make_fake_tilelang(compile_calls: list, invoke_calls: list, fail_compile_for: str | None = None):
    tl_mod = types.ModuleType("tilelang")
    lang_mod = types.ModuleType("tilelang.language")

    class PassConfigKey:
        TL_ENABLE_FAST_MATH = "tl.enable_fast_math"

    def jit(pass_configs=None):
        def _wrap(fn):
            class _JitWrapper:
                def compile(self, *args):
                    compile_calls.append((fn.__name__, args, pass_configs))
                    if fail_compile_for == fn.__name__:
                        raise RuntimeError("synthetic compile failure")
                    _inp, _scales, m, n, ng, gsize = args

                    def _exec(inp_arg, scales_arg):
                        invoke_calls.append((fn.__name__, inp_arg, scales_arg))
                        out = []
                        for r in range(m):
                            for c in range(n):
                                v = inp_arg.data[r * n + c]
                                if fn.__name__ == "dequant_neg_wrong_group":
                                    res = v * scales_arg.data[r * ng]
                                elif fn.__name__ == "dequant_neg_no_scale":
                                    res = v
                                else:
                                    res = v * scales_arg.data[r * ng + c // gsize]
                                out.append(_round_bf16(res))
                        return _FakeTensor(out, (m, n), "bfloat16")

                    return _exec

            return _JitWrapper()

        return _wrap

    tl_mod.PassConfigKey = PassConfigKey
    tl_mod.jit = jit
    return {"tilelang": tl_mod, "tilelang.language": lang_mod}


def _pos_ref_flat(test: dict, spec: dict) -> list[float]:
    p = spec["params"]
    m, n, ng, gsize = p["m"], p["n"], p["num_groups"], p["fp8_gsize"]
    if spec.get("t04_fp8_matched"):
        tc = RUNNER.t04_fp8_matched_expected_tensors(test, spec)["out"]
        return list(interp_compare.decode(tc)[0])
    in_map = {
        inp["name"]: list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0])
        for inp in test["inputs"]
    }
    inp_flat = in_map["input"]
    scales_flat = in_map["scales"]
    out = []
    for r in range(m):
        for c in range(n):
            out.append(inp_flat[r * n + c] * scales_flat[r * ng + c // gsize])
    return out


def _write_synthetic_bundle(raw: Path, batch: dict, overrides: dict | None = None) -> None:
    overrides = overrides or {}
    raw.mkdir(parents=True, exist_ok=True)
    env_data = {
        "python": "3.11.0",
        "os": "Ubuntu",
        "kernel": "6.8.0",
        "nodes": 1,
        "versions": {"torch": "2.6.0", "tilelang": f"0.1+git{RUNNER.TILELANG_PIN[:7]}"},
        "gpus": [{"name": "NVIDIA H800", "sm": 90}],
        "cuda": "12.4",
        "driver": "550.0",
    }
    (raw / "env.json").write_text(json.dumps(env_data, indent=2), encoding="utf-8")
    manifest = {
        "batch_id": batch["batch_id"],
        "protocol": batch["protocol"],
        "mode": batch["mode"],
        "request_commit": SHA,
        "started": "2026-12-23T00:00:00Z",
        "finished": "2026-12-23T00:01:00Z",
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": {},
    }
    for test in batch["tests"]:
        tid = test["id"]
        spec = RUNNER.CASE_BY_ID[tid]
        p = spec["params"]
        shape = (p["m"], p["n"])
        tdir = raw / tid
        tdir.mkdir(parents=True, exist_ok=True)
        in_meta = {
            inp["name"]: {"match": True, "sha256": inp["sha256"], "expected_sha256": inp["sha256"]}
            for inp in test["inputs"]
        }
        platform = {
            "devices": [0],
            "cudaDevP2PAttrNativeAtomicSupported": {},
            "nvlink": {},
            "nvshmem_transport": None,
        }
        mode = overrides.get(tid, "default")
        if mode in ("compile_rejected", "compile_error"):
            stderr_msg = (
                f"{RUNNER.COMPILE_ERROR_TAG} for {tid}\n" if mode == "compile_rejected" else "untagged compile failure\n"
            )
            (tdir / "stderr.log").write_text(stderr_msg, encoding="utf-8")
            meta = {
                "status": "compile_error",
                "exit_code": run.COMPILE_ERROR_EXIT,
                "repeats": 1,
                "inputs": in_meta,
                "outputs": {},
                "compile_options": dict(test["launch"]["compile_options"]),
                "platform": platform,
            }
            (tdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            manifest["tests"][tid] = "compile_error"
            continue

        ref_flat = _pos_ref_flat(test, spec)
        ref_tensor = RUNNER.pack_bf16(shape, ref_flat)
        if mode == "default":
            if spec["control_kind"] == "negative":
                out_tensor = RUNNER.negative_expected_tensors(test, spec)["out"]
            else:
                out_tensor = ref_tensor
        elif mode == "within_tol":
            # Perturb by a tiny amount inside BF16/Protocol-1 tolerance (1e-2 + 1e-2*|r|)
            perturbed = [v + 0.005 if i == 0 else v for i, v in enumerate(ref_flat)]
            out_tensor = RUNNER.pack_bf16(shape, perturbed)
        elif mode == "match_positive":
            out_tensor = ref_tensor
        elif mode == "wrong_values":
            out_tensor = RUNNER.pack_bf16(shape, [v + 12.5 for v in ref_flat])
        elif mode == "footprint_sentinel":
            out_tensor = tensorfile.filled("bf16", shape, RUNNER.BF16_SENTINEL)
        else:
            raise ValueError(f"unknown synthetic mode {mode!r}")

        (tdir / "out").mkdir(exist_ok=True)
        (tdir / "ref").mkdir(exist_ok=True)
        out_sha = tensorfile.write(tdir / "out" / "out.tensor", out_tensor)
        ref_sha = tensorfile.write(tdir / "ref" / "out.tensor", ref_tensor)
        meta = {
            "status": "ok",
            "repeats": 1,
            "inputs": in_meta,
            "outputs": {"out/out.tensor": out_sha, "ref/out.tensor": ref_sha},
            "compile_options": dict(test["launch"]["compile_options"]),
            "platform": platform,
        }
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest["tests"][tid] = "ok"

    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (raw / "DONE").write_text("", encoding="utf-8")


class K9DequantBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.tests_by_id = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_pins_and_check_cli(self):
        self.assertEqual(self.batch, RUNNER.build_batch())
        self.assertEqual(self.batch["batch_id"], "tilelang-t04-k9-dequant-001")
        self.assertEqual(
            self.batch["requires"],
            {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang", "free_memory_per_gpu_gib": 1},
        )
        self.assertEqual(len(self.batch["tests"]), 5)
        self.assertEqual(sum(1 for t in self.batch["tests"] if t["launch"]["control_kind"] == "negative"), 2)
        proc = subprocess.run([sys.executable, "-B", str(HERE / "runner.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for test in self.batch["tests"]:
            self.assertEqual(test["launch"]["compile_options"], {"tl.enable_fast_math": False})
            for inp in test["inputs"]:
                self.assertEqual(inp["sha256"], gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]).sha256())

    def test_source_pin_and_launch_validation(self):
        self.assertTrue(RUNNER.verify_pinned_source().is_file())
        with self.assertRaisesRegex(ValueError, "source_sha256 mismatch"):
            RUNNER.verify_pinned_source(expected_sha256="0" * 64)
        sample = self.tests_by_id["k9_dequant/dequant_kernel/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "unknown case_id"):
            RUNNER.run({}, {}, {"case_id": "bogus/case"})

    def test_all_cases_execute_on_cpu_stubs_and_compile_error_tagging(self):
        fake_torch = _make_fake_torch()
        for test in self.batch["tests"]:
            spec = RUNNER.CASE_BY_ID[test["id"]]
            p = spec["params"]
            compile_calls, invoke_calls = [], []
            fake_tl = _make_fake_tilelang(compile_calls, invoke_calls)
            in_map = {
                inp["name"]: (
                    list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0]),
                    tuple(inp["shape"]),
                )
                for inp in test["inputs"]
            }
            inputs = {k: _FakeTensor(vals, shp, "float32") for k, (vals, shp) in in_map.items()}
            outputs = {"out": _FakeTensor([0.0] * (p["m"] * p["n"]), (p["m"], p["n"]), "bfloat16")}
            refs = {"out": _FakeTensor([0.0] * (p["m"] * p["n"]), (p["m"], p["n"]), "bfloat16")}
            with self.subTest(case=test["id"]), patch.dict(sys.modules, {**fake_tl, "torch": fake_torch}):
                RUNNER.run(inputs, outputs, test["launch"])
                RUNNER.reference(inputs, refs, test["launch"])
            self.assertEqual(compile_calls[0][0], spec["op"])
            self.assertEqual(compile_calls[0][2], {"tl.enable_fast_math": False})
            self.assertIsNotNone(outputs["out"].copied_from)
            self.assertIsNotNone(refs["out"].copied_from)
            if spec["control_kind"] == "positive":
                self.assertEqual(outputs["out"].data, refs["out"].data)
            else:
                self.assertNotEqual(outputs["out"].data, refs["out"].data)

        test = self.tests_by_id["k9_dequant/dequant_kernel/normal"]
        fake_tl = _make_fake_tilelang([], [], fail_compile_for="dequant_kernel")
        inputs = {"input": _FakeTensor([1.0] * (16 * 256), (16, 256)), "scales": _FakeTensor([1.0] * 32, (16, 2))}
        outputs = {"out": _FakeTensor([0.0] * (16 * 256), (16, 256), "bfloat16")}
        with patch.dict(sys.modules, {**fake_tl, "torch": fake_torch}), redirect_stderr(io.StringIO()) as err:
            code = run.child_main(None, lambda _: RUNNER.run(inputs, outputs, test["launch"]))
        self.assertEqual(code, run.COMPILE_ERROR_EXIT)
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, err.getvalue())

    def test_lean_check_witness_and_real_negative_disagreement(self):
        # Matches bench/tilelang/tutorials/T04_local/Check.lean witness_k9_dequant_reversed,
        # witness_k9_neg_wrong_group, and witness_k9_neg_no_scale.
        inp_w = [[2.0, -4.0, 6.0, 8.0], [1.0, 5.0, -2.0, 4.0]]
        scales_w = [[0.5, 3.0], [2.0, 0.25]]
        self.assertEqual(SRC.run_dequant_ref(inp_w, scales_w, 2), [[1.0, -2.0, 18.0, 24.0], [2.0, 10.0, -0.5, 1.0]])
        self.assertEqual(SRC.run_dequant_neg_wrong_group_ref(inp_w, scales_w, 2)[0][2], 3.0)
        self.assertEqual(SRC.run_dequant_neg_no_scale_ref(inp_w, scales_w, 2)[0][2], 6.0)

        for neg_id in ("k9_dequant/dequant_neg_wrong_group/normal", "k9_dequant/dequant_neg_no_scale/normal"):
            neg_test = self.tests_by_id[neg_id]
            neg_spec = RUNNER.CASE_BY_ID[neg_id]
            p = neg_spec["params"]
            pos_tensor = RUNNER.pack_bf16((p["m"], p["n"]), _pos_ref_flat(neg_test, neg_spec))
            neg_tensor = RUNNER.negative_expected_tensors(neg_test, neg_spec)["out"]
            cmp_row = interp_compare.compare(neg_tensor, pos_tensor, RUNNER.BF16_SENTINEL)
            self.assertFalse(cmp_row["passed"], neg_id)
            self.assertGreater(cmp_row["gate"], 0, neg_id)

    def test_judge_all_classifications(self):
        with TemporaryDirectory() as tmp:
            # 1. Clean pass: match_bit_identical + match_within_tolerance + expected_negative_disagreement (x2)
            raw = Path(tmp) / "clean"
            _write_synthetic_bundle(
                raw,
                self.batch,
                overrides={"k9_dequant/dequant_kernel/multi_group": "within_tol"},
            )
            report = JUDGE.judge(raw, SHA)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["positive_passed"], 3)
            self.assertEqual(report["negative_disagreed"], 2)
            by_id = {r["id"]: r["classification"] for r in report["rows"]}
            self.assertEqual(by_id["k9_dequant/dequant_kernel/normal"], "match_bit_identical")
            self.assertEqual(by_id["k9_dequant/dequant_kernel/multi_group"], "match_within_tolerance")
            self.assertEqual(by_id["k9_dequant/dequant_kernel/t04_fp8_matched"], "match_bit_identical")
            self.assertEqual(by_id["k9_dequant/dequant_neg_wrong_group/normal"], "expected_negative_disagreement")
            self.assertEqual(by_id["k9_dequant/dequant_neg_no_scale/normal"], "expected_negative_disagreement")
            self.assertIn("`expected_negative_disagreement`", JUDGE.render_markdown(report))
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA, "--format", "markdown"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # 2. Positive numerical_mismatch + compile_rejected + unexpected_positive_match + negative_output_mismatch
            bad1 = Path(tmp) / "bad1"
            _write_synthetic_bundle(
                bad1,
                self.batch,
                overrides={
                    "k9_dequant/dequant_kernel/normal": "wrong_values",
                    "k9_dequant/dequant_kernel/multi_group": "compile_rejected",
                    "k9_dequant/dequant_neg_wrong_group/normal": "match_positive",
                    "k9_dequant/dequant_neg_no_scale/normal": "wrong_values",
                },
            )
            r1 = JUDGE.judge(bad1, SHA)
            self.assertFalse(r1["all_passed"])
            b1 = {r["id"]: r["classification"] for r in r1["rows"]}
            self.assertEqual(b1["k9_dequant/dequant_kernel/normal"], "numerical_mismatch")
            self.assertEqual(b1["k9_dequant/dequant_kernel/multi_group"], "compile_rejected")
            self.assertEqual(b1["k9_dequant/dequant_neg_wrong_group/normal"], "unexpected_positive_match")
            self.assertEqual(b1["k9_dequant/dequant_neg_no_scale/normal"], "negative_output_mismatch")

            # 3. footprint_mismatch + untagged compile_error
            bad2 = Path(tmp) / "bad2"
            _write_synthetic_bundle(
                bad2,
                self.batch,
                overrides={
                    "k9_dequant/dequant_kernel/normal": "footprint_sentinel",
                    "k9_dequant/dequant_kernel/multi_group": "compile_error",
                },
            )
            r2 = JUDGE.judge(bad2, SHA)
            self.assertFalse(r2["all_passed"])
            b2 = {r["id"]: r["classification"] for r in r2["rows"]}
            self.assertEqual(b2["k9_dequant/dequant_kernel/normal"], "footprint_mismatch")
            self.assertEqual(b2["k9_dequant/dequant_kernel/multi_group"], "compile_error")

            # 4. Incomplete bundle missing DONE -> exit 2
            (bad2 / "DONE").unlink()
            proc_bad = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(bad2), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_bad.returncode, 2)


    def test_t04_fp8_matched_rule_10_6(self):
        """Rule 10.6: t04_fp8_matched shares t04-fp8-001's exact input SHA-256 and offline BF16 model."""
        t04_batch = json.loads((ROOT / "experiments/interp_gpu/batches/t04-fp8-001/batch.json").read_text(encoding="utf-8"))
        t04_normal = next(t for t in t04_batch["tests"] if t["id"] == "t04_fp8/fixed/normal")
        t04_tc = next(i for i in t04_normal["inputs"] if i["name"] == "token_codes")

        k9_test = self.tests_by_id["k9_dequant/dequant_kernel/t04_fp8_matched"]
        k9_spec = RUNNER.CASE_BY_ID["k9_dequant/dequant_kernel/t04_fp8_matched"]
        k9_tc = next(i for i in k9_test["inputs"] if i["name"] == "token_codes")
        self.assertEqual(k9_tc["sha256"], t04_tc["sha256"])
        self.assertEqual(k9_tc["shape"], t04_tc["shape"])
        self.assertEqual(k9_tc["gen"], t04_tc["gen"])

        # Cross-check bit-for-bit against t04-fp8-001's offline judge model for rank 0
        t04_judge = _load("test_t04_fp8_judge_ref", ROOT / "experiments/interp_gpu/batches/t04-fp8-001/judge.py")
        tc_vals = list(interp_compare.decode(gen_inputs.generate(k9_tc["dtype"], k9_tc["shape"], k9_tc["gen"]))[0])
        expected_bytes = bytearray()
        for t in range(8):
            row_base = t * 512
            for grp in range(4):
                scale = t04_judge.GROUP_SCALES[(0 + t + grp) % len(t04_judge.GROUP_SCALES)]
                anchor_sign = -1.0 if (0 + t + grp) % 2 else 1.0
                expected_bytes += t04_judge._bf16_bytes_exact(anchor_sign * t04_judge.FP8_MAX_VAL * scale)
                for k in range(1, 128):
                    col = grp * 128 + k
                    elem_sign = -1.0 if (0 + t + col) % 2 else 1.0
                    expected_bytes += t04_judge._bf16_bytes_exact(elem_sign * tc_vals[row_base + col] * scale)
        k9_expected = RUNNER.t04_fp8_matched_expected_tensors(k9_test, k9_spec)["out"]
        self.assertEqual(k9_expected.data, bytes(expected_bytes))

        # Verify judge rejects a 1-byte drift from t04-fp8-001's offline model even if Torch ref also drifted
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_t04"
            _write_synthetic_bundle(bad, self.batch, overrides={"k9_dequant/dequant_kernel/t04_fp8_matched": "wrong_values"})
            rep = JUDGE.judge(bad, SHA)
            self.assertFalse(rep["all_passed"])
            row = next(r for r in rep["rows"] if r["id"] == "k9_dequant/dequant_kernel/t04_fp8_matched")
            self.assertEqual(row["classification"], "numerical_mismatch")
            self.assertFalse(row["vs_t04_fp8_model"]["out"]["bit_identical"])

if __name__ == "__main__":
    unittest.main()
