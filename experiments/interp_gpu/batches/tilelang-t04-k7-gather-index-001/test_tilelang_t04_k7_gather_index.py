"""CPU-only unit tests for `tilelang-t04-k7-gather-index-001` (Issue #2587 Part 3B)."""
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


RUNNER = _load("test_t04_k7_runner", HERE / "runner.py")
JUDGE = _load("test_t04_k7_judge", HERE / "judge.py")
SRC = _load("test_t04_k7_src", ROOT / RUNNER.SOURCE_REL)

SHA = "b" * 40


class _FakeTensor:
    def __init__(self, data, shape, dtype="int32"):
        self.data = list(data)
        self.shape = tuple(shape)
        self.dtype = dtype
        self.copied_from = None

    def flatten(self):
        return _FakeTensor(self.data, (len(self.data),), self.dtype)

    def argsort(self, stable=False):
        order = [idx for idx, _ in sorted(enumerate(self.data), key=lambda kv: kv[1])]
        return _FakeTensor(order, (len(order),), "int64")

    def to(self, dtype):
        return _FakeTensor(self.data, self.shape, dtype=dtype)

    def contiguous(self):
        return self

    def __getitem__(self, slc):
        sliced = self.data[slc]
        return _FakeTensor(sliced, (len(sliced),), self.dtype)

    def copy_(self, other):
        self.copied_from = other
        if isinstance(other, _FakeTensor):
            self.data = list(other.data)
        return self


def _make_fake_torch():
    mod = types.ModuleType("torch")
    mod.int32 = "int32"
    mod.int64 = "int64"

    def div(num, den, rounding_mode="floor"):
        assert rounding_mode == "floor"
        return _FakeTensor([x // den for x in num.data], num.shape, num.dtype)

    mod.div = div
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
                    _scatter, _total, topk, row_start, row_end, out_len = args

                    def _exec(scatter_arg):
                        invoke_calls.append((fn.__name__, scatter_arg))
                        if fn.__name__ == "gather_index_neg_no_topk_div":
                            vals = SRC.run_gather_index_neg_no_topk_div_ref(scatter_arg.data, topk, row_start, row_end)
                        else:
                            vals = SRC.run_gather_index_ref(scatter_arg.data, topk, row_start, row_end)
                        return _FakeTensor(vals, (out_len,), "int32")

                    return _exec

            return _JitWrapper()

        return _wrap

    tl_mod.PassConfigKey = PassConfigKey
    tl_mod.jit = jit
    return {"tilelang": tl_mod, "tilelang.language": lang_mod}


def _pack_i32(vals) -> tensorfile.Tensor:
    return tensorfile.Tensor("int32", (len(vals),), struct.pack(f"<{len(vals)}i", *vals))


def _pos_ref_vals(test: dict, spec: dict) -> list[int]:
    p = spec["params"]
    inp = test["inputs"][0]
    exp_flat = list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0])
    scatter = SRC.scatter_from_exp_indices(exp_flat)
    return SRC.run_gather_index_ref(scatter, p["topk"], p["row_start"], p["row_end"])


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

        ref_vals = _pos_ref_vals(test, spec)
        ref_tensor = _pack_i32(ref_vals)
        if mode == "default":
            if spec["control_kind"] == "negative":
                out_tensor = RUNNER.negative_expected_tensors(test, spec)["gather_index"]
            else:
                out_tensor = ref_tensor
        elif mode == "match_positive":
            out_tensor = ref_tensor
        elif mode == "wrong_values":
            out_tensor = _pack_i32([v + 13 for v in ref_vals])
        elif mode == "footprint_sentinel":
            out_tensor = tensorfile.filled("int32", (len(ref_vals),), RUNNER.INT32_SENTINEL)
        else:
            raise ValueError(f"unknown synthetic mode {mode!r}")

        (tdir / "out").mkdir(exist_ok=True)
        (tdir / "ref").mkdir(exist_ok=True)
        out_sha = tensorfile.write(tdir / "out" / "gather_index.tensor", out_tensor)
        ref_sha = tensorfile.write(tdir / "ref" / "gather_index.tensor", ref_tensor)
        meta = {
            "status": "ok",
            "repeats": 1,
            "inputs": in_meta,
            "outputs": {"out/gather_index.tensor": out_sha, "ref/gather_index.tensor": ref_sha},
            "compile_options": dict(test["launch"]["compile_options"]),
            "platform": platform,
        }
        (tdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest["tests"][tid] = "ok"

    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (raw / "DONE").write_text("", encoding="utf-8")


class K7GatherIndexBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.tests_by_id = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_pins_and_check_cli(self):
        self.assertEqual(self.batch, RUNNER.build_batch())
        self.assertEqual(self.batch["batch_id"], "tilelang-t04-k7-gather-index-001")
        self.assertEqual(
            self.batch["requires"],
            {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang", "free_memory_per_gpu_gib": 1},
        )
        self.assertEqual(len(self.batch["tests"]), 3)
        self.assertEqual(sum(1 for t in self.batch["tests"] if t["launch"]["control_kind"] == "negative"), 1)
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
        sample = self.tests_by_id["k7_gather_index/gather_index_kernel/normal"]["launch"]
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
            inp = test["inputs"][0]
            exp_flat = list(interp_compare.decode(gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]))[0])
            inputs = {"exp_indices": _FakeTensor(exp_flat, tuple(inp["shape"]), "int32")}
            outputs = {"gather_index": _FakeTensor([0] * p["out_len"], (p["out_len"],), "int32")}
            refs = {"gather_index": _FakeTensor([0] * p["out_len"], (p["out_len"],), "int32")}
            with self.subTest(case=test["id"]), patch.dict(sys.modules, {**fake_tl, "torch": fake_torch}):
                RUNNER.run(inputs, outputs, test["launch"])
                RUNNER.reference(inputs, refs, test["launch"])
            self.assertEqual(compile_calls[0][0], spec["op"])
            self.assertEqual(compile_calls[0][2], {"tl.enable_fast_math": False})
            self.assertIsNotNone(outputs["gather_index"].copied_from)
            self.assertIsNotNone(refs["gather_index"].copied_from)
            if spec["control_kind"] == "positive":
                self.assertEqual(outputs["gather_index"].data, refs["gather_index"].data)
            else:
                self.assertNotEqual(outputs["gather_index"].data, refs["gather_index"].data)

        test = self.tests_by_id["k7_gather_index/gather_index_kernel/normal"]
        fake_tl = _make_fake_tilelang([], [], fail_compile_for="gather_index_kernel")
        inputs = {"exp_indices": _FakeTensor([0] * 128, (32, 4))}
        outputs = {"gather_index": _FakeTensor([0] * 64, (64,))}
        with patch.dict(sys.modules, {**fake_tl, "torch": fake_torch}), redirect_stderr(io.StringIO()) as err:
            code = run.child_main(None, lambda _: RUNNER.run(inputs, outputs, test["launch"]))
        self.assertEqual(code, run.COMPILE_ERROR_EXIT)
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, err.getvalue())

    def test_lean_check_witness_and_real_negative_disagreement(self):
        # Matches bench/tilelang/tutorials/T04_local/Check.lean witness_k7_gather_index_reversed,
        # witness_k7_neg_drop_row_start, and witness_k7_neg_no_topk_div:
        # scatterIndex = [3, 1, 4, 5, 0, 2], topk = 2, rowStart = 2, rowEnd = 5 -> GatherIndex = [2, 0, 1].
        scatter = [3, 1, 4, 5, 0, 2]
        self.assertEqual(SRC.run_gather_index_ref(scatter, 2, 2, 5), [2, 0, 1])
        neg_drop = SRC.run_gather_index_neg_drop_row_start_ref(scatter, 2, 2, 5, [88, 0, 0, 0, 0])
        self.assertEqual(neg_drop[0], 88)
        self.assertEqual(neg_drop[2], 2)
        neg_notopk = SRC.run_gather_index_neg_no_topk_div_ref(scatter, 2, 2, 5)
        self.assertEqual(neg_notopk[0], 5)
        self.assertNotEqual(neg_notopk[0], 2)

        neg_test = self.tests_by_id["k7_gather_index/gather_index_neg_no_topk_div/normal"]
        neg_spec = RUNNER.CASE_BY_ID[neg_test["id"]]
        pos_tensor = _pack_i32(_pos_ref_vals(neg_test, neg_spec))
        neg_tensor = RUNNER.negative_expected_tensors(neg_test, neg_spec)["gather_index"]
        cmp_row = interp_compare.compare(neg_tensor, pos_tensor, RUNNER.INT32_SENTINEL)
        self.assertFalse(cmp_row["passed"])
        self.assertGreater(cmp_row["exact"], 0)

    def test_judge_all_classifications(self):
        with TemporaryDirectory() as tmp:
            # 1. Clean pass: match_bit_identical (x2) + expected_negative_disagreement (x1)
            raw = Path(tmp) / "clean"
            _write_synthetic_bundle(raw, self.batch)
            report = JUDGE.judge(raw, SHA)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["positive_passed"], 2)
            self.assertEqual(report["negative_disagreed"], 1)
            by_id = {r["id"]: r["classification"] for r in report["rows"]}
            self.assertEqual(by_id["k7_gather_index/gather_index_kernel/normal"], "match_bit_identical")
            self.assertEqual(by_id["k7_gather_index/gather_index_kernel/boundary"], "match_bit_identical")
            self.assertEqual(by_id["k7_gather_index/gather_index_neg_no_topk_div/normal"], "expected_negative_disagreement")
            self.assertIn("`expected_negative_disagreement`", JUDGE.render_markdown(report))
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA, "--format", "markdown"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            # 2. Positive numerical_mismatch + unexpected_positive_match + compile_rejected
            bad1 = Path(tmp) / "bad1"
            _write_synthetic_bundle(
                bad1,
                self.batch,
                overrides={
                    "k7_gather_index/gather_index_kernel/normal": "wrong_values",
                    "k7_gather_index/gather_index_kernel/boundary": "compile_rejected",
                    "k7_gather_index/gather_index_neg_no_topk_div/normal": "match_positive",
                },
            )
            r1 = JUDGE.judge(bad1, SHA)
            self.assertFalse(r1["all_passed"])
            b1 = {r["id"]: r["classification"] for r in r1["rows"]}
            self.assertEqual(b1["k7_gather_index/gather_index_kernel/normal"], "numerical_mismatch")
            self.assertEqual(b1["k7_gather_index/gather_index_kernel/boundary"], "compile_rejected")
            self.assertEqual(b1["k7_gather_index/gather_index_neg_no_topk_div/normal"], "unexpected_positive_match")

            # 3. Negative unmatched negative_output_mismatch + footprint_mismatch + untagged compile_error
            bad2 = Path(tmp) / "bad2"
            _write_synthetic_bundle(
                bad2,
                self.batch,
                overrides={
                    "k7_gather_index/gather_index_kernel/normal": "footprint_sentinel",
                    "k7_gather_index/gather_index_kernel/boundary": "compile_error",
                    "k7_gather_index/gather_index_neg_no_topk_div/normal": "wrong_values",
                },
            )
            r2 = JUDGE.judge(bad2, SHA)
            self.assertFalse(r2["all_passed"])
            b2 = {r["id"]: r["classification"] for r in r2["rows"]}
            self.assertEqual(b2["k7_gather_index/gather_index_kernel/normal"], "footprint_mismatch")
            self.assertEqual(b2["k7_gather_index/gather_index_kernel/boundary"], "compile_error")
            self.assertEqual(b2["k7_gather_index/gather_index_neg_no_topk_div/normal"], "negative_output_mismatch")

            # 4. Incomplete bundle missing DONE -> exit 2
            (bad2 / "DONE").unlink()
            proc_bad = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(bad2), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
