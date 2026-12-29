"""CPU-only unit tests for `tilelang-t04-k8-quant-001` (Issue #2587)."""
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


RUNNER = _load("test_t04_k8_runner", HERE / "runner.py")
JUDGE = _load("test_t04_k8_judge", HERE / "judge.py")
SRC = _load("test_t04_k8_src", ROOT / RUNNER.SOURCE_REL)

SHA = "d" * 40


def _round_bf16(val: float) -> float:
    raw = gen_inputs.encode_float("bf16", float(val))
    bits = struct.unpack("<H", raw)[0]
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def _round_f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


class _FakeSliceView:
    def __init__(self, parent: "_FakeTensor", start_row: int, stop_row: int):
        self.parent = parent
        self.start_row = start_row
        self.stop_row = stop_row
        assert len(parent.shape) == 2
        self.cols = parent.shape[1]

    def fill_(self, value: float):
        v = _round_f32(value)
        for r in range(self.start_row, self.stop_row):
            for c in range(self.cols):
                self.parent.data[r * self.cols + c] = v
        return self

    def copy_(self, other: "_FakeTensor"):
        expected = (self.stop_row - self.start_row) * self.cols
        assert len(other.data) == expected
        base = self.start_row * self.cols
        for i, v in enumerate(other.data):
            self.parent.data[base + i] = _round_f32(v)
        return self


class _FakeTensor:
    def __init__(self, data, shape, dtype="float32"):
        self.data = [float(x) for x in data]
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = "cpu"
        self.copied_from = None

    def clone(self):
        return _FakeTensor(list(self.data), self.shape, self.dtype)

    def to(self, dtype):
        if dtype == "bfloat16":
            return _FakeTensor([_round_bf16(x) for x in self.data], self.shape, dtype="bfloat16")
        if dtype == "float32":
            return _FakeTensor([_round_f32(x) for x in self.data], self.shape, dtype="float32")
        return _FakeTensor(list(self.data), self.shape, dtype=dtype)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeTensor(list(self.data), shape, self.dtype)

    def abs(self):
        return _FakeTensor([abs(x) for x in self.data], self.shape, self.dtype)

    def amax(self, dim: int = -1):
        assert dim == -1 and len(self.shape) == 3
        m, ng, gsize = self.shape
        out = []
        for r in range(m):
            for g in range(ng):
                base = (r * ng + g) * gsize
                out.append(max(self.data[base : base + gsize]))
        return _FakeTensor(out, (m, ng), self.dtype)

    def unsqueeze(self, dim: int):
        assert dim == -1
        return _FakeTensor(list(self.data), self.shape + (1,), self.dtype)

    def __mul__(self, other):
        if isinstance(other, _FakeTensor) and other.shape == ():
            s = other.data[0]
            return _FakeTensor([_round_f32(x * s) for x in self.data], self.shape, self.dtype)
        raise NotImplementedError

    def __truediv__(self, other):
        assert isinstance(other, _FakeTensor) and len(self.shape) == 3 and other.shape == (self.shape[0], self.shape[1], 1)
        m, ng, gsize = self.shape
        out = []
        for r in range(m):
            for g in range(ng):
                sc = other.data[r * ng + g]
                base = (r * ng + g) * gsize
                for j in range(gsize):
                    out.append(_round_f32(self.data[base + j] / sc))
        return _FakeTensor(out, self.shape, self.dtype)

    def __getitem__(self, key):
        assert isinstance(key, slice) and len(self.shape) == 2
        start = 0 if key.start is None else key.start
        stop = self.shape[0] if key.stop is None else key.stop
        return _FakeSliceView(self, start, stop)

    def copy_(self, other):
        self.copied_from = other
        if isinstance(other, _FakeTensor):
            self.data = list(other.data)
        return self


def _make_fake_torch():
    mod = types.ModuleType("torch")
    mod.float32 = "float32"
    mod.bfloat16 = "bfloat16"

    def tensor(val, dtype="float32", device=None):
        return _FakeTensor([_round_f32(val)], (), dtype=dtype)

    def full(shape, fill_value, dtype="float32", device=None):
        total = 1
        for d in shape:
            total *= d
        return _FakeTensor([_round_f32(fill_value)] * total, shape, dtype=dtype)

    mod.tensor = tensor
    mod.full = full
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
                    _inp, _out_scale, m, n, ng, gsize, grid_m, _scale_rows = args

                    def _exec(inp_arg, out_scale_arg):
                        invoke_calls.append((fn.__name__, inp_arg, out_scale_arg))
                        out = [0.0] * (m * n)
                        inv = _round_f32(RUNNER.FP8_MAX_INV)
                        for row in range(grid_m):
                            for g in range(ng):
                                if row < m:
                                    base = row * n + g * gsize
                                    grp = [_round_f32(inp_arg.data[base + j]) for j in range(gsize)]
                                else:
                                    grp = [0.0] * gsize
                                absmax = max(abs(x) for x in grp)
                                scale = absmax if fn.__name__ == "quant_neg_no_fp8_max_inv" else _round_f32(absmax * inv)
                                if row < m:
                                    base = row * n + g * gsize
                                    for j, x in enumerate(grp):
                                        out[base + j] = _round_f32(x / scale)
                                if row < m or fn.__name__ == "quant_neg_drop_scale_row_guard":
                                    out_scale_arg.data[row * ng + g] = scale
                        return _FakeTensor(out, (m, n), "float32")

                    return _exec

            return _JitWrapper()

        return _wrap

    tl_mod.PassConfigKey = PassConfigKey
    tl_mod.jit = jit
    return {"tilelang": tl_mod, "tilelang.language": lang_mod}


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
        "started": "2026-12-29T00:00:00Z",
        "finished": "2026-12-29T00:01:00Z",
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": {},
    }
    for test in batch["tests"]:
        tid = test["id"]
        spec = RUNNER.CASE_BY_ID[tid]
        p = spec["params"]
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

        pos_tensors = RUNNER.positive_expected_tensors(test, spec)
        ref_map = dict(pos_tensors)
        if mode == "default":
            out_map = RUNNER.negative_expected_tensors(test, spec) if spec["control_kind"] == "negative" else dict(pos_tensors)
        elif mode == "within_tol":
            out_vals = list(interp_compare.decode(pos_tensors["out"])[0])
            out_vals[0] = out_vals[0] + 0.001
            out_map = {"out": RUNNER.pack_fp32((p["m"], p["n"]), out_vals), "out_scale": pos_tensors["out_scale"]}
        elif mode == "match_positive":
            out_map = dict(pos_tensors)
        elif mode == "wrong_values":
            out_vals = [v + 25.0 for v in interp_compare.decode(pos_tensors["out"])[0]]
            sc_vals = [v + 25.0 for v in interp_compare.decode(pos_tensors["out_scale"])[0]]
            out_map = {
                "out": RUNNER.pack_fp32((p["m"], p["n"]), out_vals),
                "out_scale": RUNNER.pack_fp32((p["scale_rows"], p["num_groups"]), sc_vals),
            }
        elif mode == "forged_gpu_ref":
            # Both GPU `out` and GPU `ref` are forged identically to wrong values; dev-side ref must still reject.
            out_vals = [v + 25.0 for v in interp_compare.decode(pos_tensors["out"])[0]]
            forged_out = RUNNER.pack_fp32((p["m"], p["n"]), out_vals)
            out_map = {"out": forged_out, "out_scale": pos_tensors["out_scale"]}
            ref_map = {"out": forged_out, "out_scale": pos_tensors["out_scale"]}
        elif mode == "guard_overwritten":
            sc_vals = list(interp_compare.decode(pos_tensors["out_scale"])[0])
            sc_vals[p["m"] * p["num_groups"]] = 0.0
            out_map = {
                "out": pos_tensors["out"],
                "out_scale": RUNNER.pack_fp32((p["scale_rows"], p["num_groups"]), sc_vals),
            }
        elif mode == "guard_partial_clobber":
            neg_tensors = RUNNER.negative_expected_tensors(test, spec)
            sc_vals = list(interp_compare.decode(neg_tensors["out_scale"])[0])
            sc_vals[p["m"] * p["num_groups"]] = 123.0
            out_map = {
                "out": neg_tensors["out"],
                "out_scale": RUNNER.pack_fp32((p["scale_rows"], p["num_groups"]), sc_vals),
            }
        elif mode == "footprint_sentinel":
            out_map = {
                "out": tensorfile.filled("fp32", (p["m"], p["n"]), RUNNER.FP32_SENTINEL),
                "out_scale": pos_tensors["out_scale"],
            }
        elif mode == "missing_platform":
            out_map = RUNNER.negative_expected_tensors(test, spec) if spec["control_kind"] == "negative" else dict(pos_tensors)
            platform = None
        else:
            raise ValueError(f"unknown synthetic mode {mode!r}")

        (tdir / "out").mkdir(exist_ok=True)
        (tdir / "ref").mkdir(exist_ok=True)
        outputs_meta = {}
        for name in ("out", "out_scale"):
            outputs_meta[f"out/{name}.tensor"] = tensorfile.write(tdir / "out" / f"{name}.tensor", out_map[name])
            outputs_meta[f"ref/{name}.tensor"] = tensorfile.write(tdir / "ref" / f"{name}.tensor", ref_map[name])
        meta = {
            "status": "ok",
            "repeats": 1,
            "inputs": in_meta,
            "outputs": outputs_meta,
            "compile_options": dict(test["launch"]["compile_options"]),
        }
        if platform is not None:
            meta["platform"] = platform
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest["tests"][tid] = "ok"

    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (raw / "DONE").write_text("", encoding="utf-8")


class K8QuantBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.tests_by_id = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_pins_and_check_cli(self):
        self.assertEqual(self.batch, RUNNER.build_batch())
        self.assertEqual(self.batch["batch_id"], "tilelang-t04-k8-quant-001")
        self.assertEqual(
            self.batch["requires"],
            {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang", "free_memory_per_gpu_gib": 1},
        )
        self.assertEqual(len(self.batch["tests"]), 5)
        self.assertEqual(sum(1 for t in self.batch["tests"] if t["launch"]["control_kind"] == "positive"), 3)
        self.assertEqual(sum(1 for t in self.batch["tests"] if t["launch"]["control_kind"] == "negative"), 2)
        proc = subprocess.run([sys.executable, "-B", str(HERE / "runner.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for test in self.batch["tests"]:
            self.assertEqual(test["launch"]["compile_options"], {"tl.enable_fast_math": False})
            self.assertEqual(test["launch"]["source_sha256"], RUNNER.SOURCE_SHA256)
            for inp in test["inputs"]:
                self.assertEqual(inp["sha256"], gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]).sha256())

    def test_source_pin_and_launch_validation(self):
        self.assertTrue(RUNNER.verify_pinned_source().is_file())
        with self.assertRaisesRegex(ValueError, "source_sha256 mismatch"):
            RUNNER.verify_pinned_source(expected_sha256="0" * 64)
        sample = self.tests_by_id["k8_quant/quant_kernel/normal"]["launch"]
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
            inputs = {k: _FakeTensor(vals, shp, "bfloat16") for k, (vals, shp) in in_map.items()}
            outputs = {
                "out": _FakeTensor([-1.0] * (p["m"] * p["n"]), (p["m"], p["n"]), "float32"),
                "out_scale": _FakeTensor([-1.0] * (p["scale_rows"] * p["num_groups"]), (p["scale_rows"], p["num_groups"]), "float32"),
            }
            refs = {
                "out": _FakeTensor([-1.0] * (p["m"] * p["n"]), (p["m"], p["n"]), "float32"),
                "out_scale": _FakeTensor([-1.0] * (p["scale_rows"] * p["num_groups"]), (p["scale_rows"], p["num_groups"]), "float32"),
            }
            with self.subTest(case=test["id"]), patch.dict(sys.modules, {**fake_tl, "torch": fake_torch}):
                RUNNER.run(inputs, outputs, test["launch"])
                RUNNER.reference(inputs, refs, test["launch"])
            self.assertEqual(compile_calls[0][0], spec["op"])
            self.assertEqual(compile_calls[0][2], {"tl.enable_fast_math": False})
            self.assertIsNotNone(outputs["out"].copied_from)
            self.assertIsNotNone(outputs["out_scale"].copied_from)
            self.assertIsNotNone(refs["out"].copied_from)
            self.assertIsNotNone(refs["out_scale"].copied_from)
            if spec["control_kind"] == "positive":
                self.assertEqual(outputs["out"].data, refs["out"].data)
                self.assertEqual(outputs["out_scale"].data, refs["out_scale"].data)
                if p["scale_rows"] > p["m"]:
                    guard_slice = outputs["out_scale"].data[p["m"] * p["num_groups"] :]
                    self.assertTrue(all(v == RUNNER.GUARD_CANARY_F32 for v in guard_slice))
            elif spec["op"] == "quant_neg_drop_scale_row_guard":
                self.assertEqual(outputs["out"].data, refs["out"].data)
                self.assertNotEqual(outputs["out_scale"].data, refs["out_scale"].data)
                guard_slice = outputs["out_scale"].data[p["m"] * p["num_groups"] :]
                self.assertTrue(all(v == 0.0 for v in guard_slice))
            else:
                self.assertNotEqual(outputs["out"].data, refs["out"].data)
                self.assertNotEqual(outputs["out_scale"].data, refs["out_scale"].data)

        test = self.tests_by_id["k8_quant/quant_kernel/normal"]
        fake_tl = _make_fake_tilelang([], [], fail_compile_for="quant_kernel")
        inputs = {"input": _FakeTensor([1.0] * (16 * 256), (16, 256), "bfloat16")}
        outputs = {
            "out": _FakeTensor([0.0] * (16 * 256), (16, 256), "float32"),
            "out_scale": _FakeTensor([0.0] * 32, (16, 2), "float32"),
        }
        with patch.dict(sys.modules, {**fake_tl, "torch": fake_torch}), redirect_stderr(io.StringIO()) as err:
            code = run.child_main(None, lambda _: RUNNER.run(inputs, outputs, test["launch"]))
        self.assertEqual(code, run.COMPILE_ERROR_EXIT)
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, err.getvalue())

    def test_lean_check_witness_and_real_negative_disagreement(self):
        # Matches bench/tilelang/tutorials/T04_local/Check.lean:
        # witness_k8_quant_reversed, witness_k8_neg_drop_scale_row_guard_oob,
        # witness_k8_neg_drop_scale_row_guard_clobber, witness_k8_neg_no_fp8_max_inv.
        inp_w = [[224.0, -448.0, 112.0, 224.0], [-448.0, 0.0, 224.0, -896.0]]
        scale_init = [[0.0, 0.0], [0.0, 0.0], [77.0, 88.0]]
        out_pos, sc_pos = SRC.run_quant_ref(inp_w, 2, grid_m=3, scale_rows=3, scale_init=scale_init)
        self.assertEqual(sc_pos, [[1.0, 0.5], [1.0, 2.0], [77.0, 88.0]])
        self.assertEqual(out_pos, [[224.0, -448.0, 224.0, 448.0], [-448.0, 0.0, 112.0, -448.0]])

        with self.assertRaises(IndexError):
            SRC.run_quant_neg_drop_scale_row_guard_ref(inp_w, 2, grid_m=3, scale_rows=2)
        out_clob, sc_clob = SRC.run_quant_neg_drop_scale_row_guard_ref(
            inp_w, 2, grid_m=3, scale_rows=3, scale_init=scale_init
        )
        self.assertEqual(out_clob, out_pos)
        self.assertEqual(sc_clob[2], [0.0, 0.0])

        out_no_inv, sc_no_inv = SRC.run_quant_neg_no_fp8_max_inv_ref(
            inp_w, 2, grid_m=3, scale_rows=3, scale_init=scale_init
        )
        self.assertEqual(sc_no_inv[0][0], 448.0)
        self.assertEqual(out_no_inv[0][1], -1.0)

        # Verify actual batch negative controls deterministically fail the Protocol 1 gate on must_disagree_outputs.
        for neg_id in (
            "k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m",
            "k8_quant/quant_neg_no_fp8_max_inv/normal",
        ):
            neg_test = self.tests_by_id[neg_id]
            neg_spec = RUNNER.CASE_BY_ID[neg_id]
            pos_tensors = RUNNER.positive_expected_tensors(neg_test, neg_spec)
            neg_tensors = RUNNER.negative_expected_tensors(neg_test, neg_spec)
            for name in neg_spec["must_disagree_outputs"]:
                cmp_row = interp_compare.compare(neg_tensors[name], pos_tensors[name], RUNNER.FP32_SENTINEL)
                self.assertFalse(cmp_row["passed"], f"{neg_id}:{name}")
                self.assertGreater(cmp_row["gate"], 0, f"{neg_id}:{name}")
            for name in neg_spec["must_agree_outputs"]:
                cmp_row = interp_compare.compare(neg_tensors[name], pos_tensors[name], RUNNER.FP32_SENTINEL)
                self.assertTrue(cmp_row["bit_identical"], f"{neg_id}:{name}")

    def test_judge_all_classifications(self):
        with TemporaryDirectory() as tmp:
            # 1. Clean pass: match_bit_identical + match_within_tolerance + expected_negative_disagreement (x2)
            raw = Path(tmp) / "clean"
            _write_synthetic_bundle(
                raw,
                self.batch,
                overrides={"k8_quant/quant_kernel/normal": "within_tol"},
            )
            report = JUDGE.judge(raw, SHA)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["positive_passed"], 3)
            self.assertEqual(report["negative_disagreed"], 2)
            by_id = {r["id"]: r["classification"] for r in report["rows"]}
            self.assertEqual(by_id["k8_quant/quant_kernel/normal"], "match_within_tolerance")
            self.assertEqual(by_id["k8_quant/quant_kernel/oob_grid_m"], "match_bit_identical")
            self.assertEqual(by_id["k8_quant/quant_kernel/t04_fp8_matched"], "match_bit_identical")
            self.assertEqual(by_id["k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m"], "expected_negative_disagreement")
            self.assertEqual(by_id["k8_quant/quant_neg_no_fp8_max_inv/normal"], "expected_negative_disagreement")
            oob_row = next(r for r in report["rows"] if r["id"] == "k8_quant/quant_kernel/oob_grid_m")
            self.assertTrue(oob_row["guard_check"]["all_canary_preserved"])
            neg_oob_row = next(r for r in report["rows"] if r["id"] == "k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m")
            self.assertTrue(neg_oob_row["guard_check"]["all_clobbered_to_zero"])
            self.assertIn("`expected_negative_disagreement`", JUDGE.render_markdown(report))
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA, "--format", "markdown"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # 2. Positive numerical_mismatch, guard_overwritten, compile_rejected, unexpected_positive_match, negative_output_mismatch
            bad1 = Path(tmp) / "bad1"
            _write_synthetic_bundle(
                bad1,
                self.batch,
                overrides={
                    "k8_quant/quant_kernel/normal": "wrong_values",
                    "k8_quant/quant_kernel/oob_grid_m": "guard_overwritten",
                    "k8_quant/quant_kernel/t04_fp8_matched": "compile_rejected",
                    "k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m": "match_positive",
                    "k8_quant/quant_neg_no_fp8_max_inv/normal": "wrong_values",
                },
            )
            r1 = JUDGE.judge(bad1, SHA)
            self.assertFalse(r1["all_passed"])
            b1 = {r["id"]: r["classification"] for r in r1["rows"]}
            self.assertEqual(b1["k8_quant/quant_kernel/normal"], "numerical_mismatch")
            self.assertEqual(b1["k8_quant/quant_kernel/oob_grid_m"], "guard_overwritten")
            self.assertEqual(b1["k8_quant/quant_kernel/t04_fp8_matched"], "compile_rejected")
            self.assertEqual(b1["k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m"], "unexpected_positive_match")
            self.assertEqual(b1["k8_quant/quant_neg_no_fp8_max_inv/normal"], "negative_output_mismatch")

            # 3. footprint_mismatch + untagged compile_error + forged GPU ref caught by dev-side ref + partial clobber
            bad2 = Path(tmp) / "bad2"
            _write_synthetic_bundle(
                bad2,
                self.batch,
                overrides={
                    "k8_quant/quant_kernel/normal": "footprint_sentinel",
                    "k8_quant/quant_kernel/oob_grid_m": "forged_gpu_ref",
                    "k8_quant/quant_kernel/t04_fp8_matched": "compile_error",
                    "k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m": "guard_partial_clobber",
                },
            )
            r2 = JUDGE.judge(bad2, SHA)
            self.assertFalse(r2["all_passed"])
            b2 = {r["id"]: r["classification"] for r in r2["rows"]}
            self.assertEqual(b2["k8_quant/quant_kernel/normal"], "footprint_mismatch")
            self.assertEqual(b2["k8_quant/quant_kernel/oob_grid_m"], "numerical_mismatch")
            self.assertEqual(b2["k8_quant/quant_kernel/t04_fp8_matched"], "compile_error")
            self.assertEqual(b2["k8_quant/quant_neg_drop_scale_row_guard/oob_grid_m"], "negative_output_mismatch")

            # 4. Missing DL-03 platform record -> exit 2
            bad_plat = Path(tmp) / "bad_plat"
            _write_synthetic_bundle(
                bad_plat,
                self.batch,
                overrides={"k8_quant/quant_kernel/normal": "missing_platform"},
            )
            proc_plat = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(bad_plat), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_plat.returncode, 2)

            # 5. Incomplete bundle missing DONE -> exit 2
            (bad2 / "DONE").unlink()
            proc_bad = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(bad2), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_bad.returncode, 2)

    def test_t04_fp8_matched_rule_10_6(self):
        """Rule 10.6: t04_fp8_matched shares t04-fp8-001's exact input SHA-256 and offline FP8 quant model."""
        t04_batch = json.loads((ROOT / "experiments/interp_gpu/batches/t04-fp8-001/batch.json").read_text(encoding="utf-8"))
        t04_normal = next(t for t in t04_batch["tests"] if t["id"] == "t04_fp8/fixed/normal")
        t04_tc = next(i for i in t04_normal["inputs"] if i["name"] == "token_codes")

        k8_test = self.tests_by_id["k8_quant/quant_kernel/t04_fp8_matched"]
        k8_spec = RUNNER.CASE_BY_ID["k8_quant/quant_kernel/t04_fp8_matched"]
        k8_tc = next(i for i in k8_test["inputs"] if i["name"] == "token_codes")
        self.assertEqual(k8_tc["sha256"], t04_tc["sha256"])
        self.assertEqual(k8_tc["shape"], t04_tc["shape"])
        self.assertEqual(k8_tc["gen"], t04_tc["gen"])

        # Cross-check bit-for-bit against t04-fp8-001's offline judge model for rank 0
        t04_judge = _load("test_t04_fp8_judge_ref", ROOT / "experiments/interp_gpu/batches/t04-fp8-001/judge.py")
        tc_vals = list(interp_compare.decode(gen_inputs.generate(k8_tc["dtype"], k8_tc["shape"], k8_tc["gen"]))[0])
        expected_out_bytes = bytearray()
        expected_scale_bytes = bytearray()
        for t in range(8):
            row_base = t * 512
            for grp in range(4):
                scale = t04_judge.GROUP_SCALES[(0 + t + grp) % len(t04_judge.GROUP_SCALES)]
                expected_scale_bytes += struct.pack("<f", scale)
                anchor_sign = -1.0 if (0 + t + grp) % 2 else 1.0
                expected_out_bytes += struct.pack("<f", anchor_sign * t04_judge.FP8_MAX_VAL)
                for k in range(1, 128):
                    col = grp * 128 + k
                    elem_sign = -1.0 if (0 + t + col) % 2 else 1.0
                    expected_out_bytes += struct.pack("<f", elem_sign * float(tc_vals[row_base + col]))
        k8_expected = RUNNER.t04_fp8_matched_expected_tensors(k8_test, k8_spec)
        self.assertEqual(k8_expected["out"].data, bytes(expected_out_bytes))
        self.assertEqual(k8_expected["out_scale"].data, bytes(expected_scale_bytes))

        # Exact dual consistency: positive_expected_tensors matches t04_fp8_matched_expected_tensors bit-for-bit.
        k8_pos = RUNNER.positive_expected_tensors(k8_test, k8_spec)
        self.assertEqual(k8_pos["out"].data, k8_expected["out"].data)
        self.assertEqual(k8_pos["out_scale"].data, k8_expected["out_scale"].data)

        # Verify judge rejects drift from t04-fp8-001's offline model.
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_t04"
            _write_synthetic_bundle(bad, self.batch, overrides={"k8_quant/quant_kernel/t04_fp8_matched": "wrong_values"})
            rep = JUDGE.judge(bad, SHA)
            self.assertFalse(rep["all_passed"])
            row = next(r for r in rep["rows"] if r["id"] == "k8_quant/quant_kernel/t04_fp8_matched")
            self.assertEqual(row["classification"], "numerical_mismatch")
            self.assertFalse(row["vs_t04_fp8_model"]["out"]["bit_identical"])


if __name__ == "__main__":
    unittest.main()
