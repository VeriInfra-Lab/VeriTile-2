"""CPU-only unit tests for `tilelang-examples-l71-triton-001` and cross-front-end judge (#2585)."""
from __future__ import annotations

from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run  # noqa: E402
from gpurun.bundle import write_json  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402


def _load_local(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRITON_RUNNER = _load_local("test_l71_triton_runner", HERE / "runner.py")
JUDGE = _load_local("test_l71_triton_judge", HERE / "judge.py")
CASES = TRITON_RUNNER.CASES
TILELANG_DIR = HERE.parent / TRITON_RUNNER.PAIRED_TILELANG_BATCH_ID
TILELANG_RUNNER = _load_local("test_l71_tilelang_runner", TILELANG_DIR / "runner.py")

SHA_TR = "b" * 40
SHA_TL = "a" * 40


class FakeCudaTensor:
    """Minimal CPU tensor stub satisfying `AdamUpdateGridLaunch.update_fn_repaired` and Triton launches."""

    _NEXT_PTR = 4096

    def __init__(self, shape, dtype="float32", device="cuda:0"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.layout = "strided"
        self.is_cuda = True
        self.copied_from = None
        self.slice_copies = []
        self.mutated = False
        # Guarantee 16-byte alignment and disjoint byte ranges across distinct allocations.
        self._ptr = FakeCudaTensor._NEXT_PTR
        FakeCudaTensor._NEXT_PTR += max(4096, self.numel() * 4 + 256)

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def data_ptr(self):
        return self._ptr

    def is_contiguous(self):
        return True

    def is_neg(self):
        return False

    def contiguous(self):
        return self

    def clone(self):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def view(self, *shape):
        if shape == (-1,):
            return FakeCudaTensor((self.numel(),), self.dtype, self.device)
        return FakeCudaTensor(shape, self.dtype, self.device)

    def copy_(self, src):
        self.copied_from = src
        self.mutated = True
        return self

    def to(self, dtype):
        return FakeCudaTensor(self.shape, dtype, self.device)

    def amax(self, dim=-1, keepdim=False):
        return self

    def sum(self, dim=-1, keepdim=False):
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            length = max(0, (stop - start + (step - 1)) // step)
            sub = FakeCudaTensor((length, *self.shape[1:]), self.dtype, self.device)
            self.slice_copies.append((item, sub))
            return sub
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], slice):
            r_slice, c_slice = item
            r0, r1, rs = r_slice.indices(self.shape[0])
            c0, c1, cs = c_slice.indices(self.shape[1])
            rows = max(0, (r1 - r0 + (rs - 1)) // rs)
            cols = max(0, (c1 - c0 + (cs - 1)) // cs)
            sub = FakeCudaTensor((rows, cols), self.dtype, self.device)
            self.slice_copies.append((item, sub))
            return sub
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __setitem__(self, key, value):
        self.slice_copies.append((key, value))
        self.mutated = True

    def __add__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __sub__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __mul__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __truediv__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __rtruediv__(self, other):
        return FakeCudaTensor(self.shape, self.dtype, self.device)

    def __gt__(self, other):
        return FakeCudaTensor(self.shape, "bool", self.device)

    def __ne__(self, other):
        return FakeCudaTensor(self.shape, "bool", self.device)


def make_fake_triton_modules(launches):
    """Build pure-Python `torch`, `triton`, and `triton.language` stubs recording launches."""
    tl = ModuleType("triton.language")
    tl.__file__ = __file__

    class _Constexpr:
        def __init__(self, value=None):
            self.value = value

    tl.constexpr = _Constexpr
    tl.float32 = "float32"
    tl.float64 = "float64"
    tl.bfloat16 = "bfloat16"
    tl.uint64 = "uint64"

    class _Config:
        def __init__(self, kwargs, num_warps=4):
            self.kwargs = kwargs
            self.num_warps = num_warps

    class _JitKernel:
        def __init__(self, fn):
            self._fn = fn
            self.__name__ = fn.__name__

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                resolved_grid = grid({"BLOCK_SIZE": 128}) if callable(grid) else grid
                launches.append((self.__name__, resolved_grid, args, kwargs))
                for arg in args:
                    if isinstance(arg, FakeCudaTensor):
                        arg.mutated = True

            return _launch

    triton_mod = ModuleType("triton")
    triton_mod.__file__ = __file__
    triton_mod.language = tl
    triton_mod.Config = _Config
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.jit = lambda fn: _JitKernel(fn)
    triton_mod.autotune = lambda **_kw: (lambda fn: fn)

    torch_mod = ModuleType("torch")
    torch_mod.Tensor = FakeCudaTensor
    torch_mod.strided = "strided"
    torch_mod.float32 = "float32"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.no_grad = lambda: nullcontext()
    torch_mod.cuda = SimpleNamespace(device=lambda _dev: nullcontext(), synchronize=lambda: None)
    torch_mod.empty = lambda shape, dtype="float32", device="cuda:0": FakeCudaTensor(shape, dtype, device)
    torch_mod.zeros_like = lambda t: FakeCudaTensor(t.shape, t.dtype, t.device)
    torch_mod.full_like = lambda t, fill: FakeCudaTensor(t.shape, t.dtype, t.device)
    torch_mod.exp = lambda t: FakeCudaTensor(t.shape, t.dtype, t.device)
    torch_mod.sqrt = lambda t: FakeCudaTensor(t.shape, t.dtype, t.device)
    torch_mod.where = lambda cond, a, b: FakeCudaTensor(a.shape, a.dtype, a.device)

    return {"triton": triton_mod, "triton.language": tl, "torch": torch_mod}


def _pack_constant(dtype: str, shape: list[int], value: float) -> bytes:
    n = tensorfile.count(shape)
    if dtype == "fp32":
        return struct.pack("<f", value) * n
    if dtype == "bf16":
        return gen_inputs.encode_float("bf16", value) * n
    raise ValueError(f"unsupported dtype {dtype}")


class TileLangExamplesL71TritonBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr_batch = run.load_batch(HERE)
        cls.tl_batch = run.load_batch(TILELANG_DIR)
        cls.tr_by_id = {t["id"]: t for t in cls.tr_batch["tests"]}
        cls.tl_by_id = {t["id"]: t for t in cls.tl_batch["tests"]}

    def test_manifest_matches_generator_and_byte_identical_inputs_with_tilelang(self):
        self.assertEqual(self.tr_batch, TRITON_RUNNER.build_batch())
        self.assertEqual(self.tr_batch["batch_id"], "tilelang-examples-l71-triton-001")
        self.assertEqual(self.tr_batch["protocol"], 1)
        self.assertEqual(self.tr_batch["mode"], "compare")
        self.assertEqual(self.tr_batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "triton"})
        self.assertEqual(len(self.tr_batch["tests"]), 20)

        proc = subprocess.run(
            [sys.executable, "-B", str(HERE / "runner.py"), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        for spec in CASES.PAIRED_CASES:
            tid = spec["id"]
            tr_test = self.tr_by_id[tid]
            tl_test = self.tl_by_id[tid]
            self.assertEqual(tr_test["inputs"], tl_test["inputs"], f"{tid}: input SHA-256 parity mismatch")
            self.assertEqual(tr_test["outputs"], tl_test["outputs"], f"{tid}: output spec mismatch")
            if spec["family"] == "fused_layernorm":
                self.assertEqual(tr_test["launch"]["compile_options"], {"enable_fp_fusion": False})

    def test_all_20_paired_cases_execute_on_cpu_stubs(self):
        dtype_map = {"fp32": "float32", "bf16": "bfloat16"}
        for spec in CASES.PAIRED_CASES:
            test = self.tr_by_id[spec["id"]]
            launches = []
            fake = make_fake_triton_modules(launches)
            inputs = {
                inp["name"]: FakeCudaTensor(inp["shape"], dtype_map[inp["dtype"]])
                for inp in test["inputs"]
            }
            outputs = {
                out["name"]: FakeCudaTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }
            ref_outputs = {
                out["name"]: FakeCudaTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }

            with self.subTest(case=spec["id"]), patch.dict(sys.modules, fake):
                TRITON_RUNNER.run(inputs, outputs, test["launch"])
                TRITON_RUNNER.reference(inputs, ref_outputs, test["launch"])

            self.assertEqual(len(launches), 1, f"{spec['id']} expected exactly 1 Triton launch")
            kernel_name, _grid, args, kwargs = launches[0]
            if spec["family"] == "adam_update":
                self.assertFalse(inputs["p"].mutated, f"{spec['id']} mutated input p")
                self.assertFalse(inputs["exp_avg"].mutated, f"{spec['id']} mutated input exp_avg")
                self.assertIn(kernel_name, ("update_fn_kernel", "commuted_update"))
            if spec["family"] == "fused_layernorm":
                self.assertEqual(kwargs.get("enable_fp_fusion"), False)
                self.assertEqual(len(args), 7)
                self.assertEqual(args[4], spec["params"]["n"])
                self.assertEqual(args[5], spec["params"]["s"])
                self.assertEqual(args[6], spec["params"]["eps"])
            for out_spec in test["outputs"]:
                self.assertIsNotNone(ref_outputs[out_spec["name"]].copied_from)

    def test_rejects_launch_drift_and_unknown_case(self):
        sample = self.tr_by_id["flat_vector_add/flat_vector_add/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            TRITON_RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "unknown Triton paired case_id"):
            TRITON_RUNNER.run({}, {}, {"case_id": "flat_vector_add/flat_vector_sub/normal"})

    def _build_bundle(
        self,
        raw: Path,
        batch: dict,
        request_commit: str,
        *,
        is_tilelang: bool,
        overrides: dict | None = None,
        tagged: bool = True,
    ):
        overrides = overrides or {}
        statuses = {}
        for test in batch["tests"]:
            tid = test["id"]
            spec = CASES.CASE_BY_ID[tid]
            override = overrides.get(tid)
            status = override[0] if override is not None else "ok"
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
                "platform": {
                    "devices": [0],
                    "cudaDevP2PAttrNativeAtomicSupported": {},
                    "nvlink": {},
                    "nvshmem_transport": None,
                },
            }
            if "compile_options" in test["launch"]:
                meta["compile_options"] = test["launch"]["compile_options"]
            if status == "ok":
                out_val, ref_val = (override[1], override[2]) if override is not None else (1.5, 1.5)
                for out_spec in test["outputs"]:
                    name = out_spec["name"]
                    for kind, val in (("out", out_val), ("ref", ref_val)):
                        rel = f"{kind}/{name}.tensor"
                        (test_dir / kind).mkdir(exist_ok=True)
                        if val == "sentinel":
                            t = tensorfile.filled(out_spec["dtype"], out_spec["shape"], out_spec["sentinel"])
                        else:
                            t = tensorfile.Tensor(
                                out_spec["dtype"],
                                tuple(out_spec["shape"]),
                                _pack_constant(out_spec["dtype"], out_spec["shape"], float(val)),
                            )
                        meta["outputs"][rel] = tensorfile.write(test_dir / rel, t)
            elif status == "compile_error":
                meta["exit_code"] = run.COMPILE_ERROR_EXIT
                msg = (
                    f"{TILELANG_RUNNER.COMPILE_ERROR_TAG} for {tid}\n"
                    if (is_tilelang and tagged)
                    else "CompileFailure\n"
                )
                (test_dir / "stderr.log").write_text(msg, encoding="utf-8")
            elif status == "runtime_error":
                meta["exit_code"] = 1
                (test_dir / "stderr.log").write_text("RuntimeError: synthetic failure\n", encoding="utf-8")
            write_json(test_dir / "meta.json", meta)

        env_doc = {"gpus": [{"index": 0, "sm": 90, "name": "H800"}], "nodes": 1, "versions": {}}
        if is_tilelang:
            env_doc["versions"]["tilelang"] = f"0.1.7+cu128.git{CASES.TILELANG_PIN[:7]}"
        else:
            env_doc["versions"]["triton"] = CASES.TRITON_PIN
        write_json(
            raw / "manifest.json",
            {
                "batch_id": batch["batch_id"],
                "protocol": 1,
                "mode": "compare",
                "request_commit": request_commit,
                "limits_exceeded": False,
                "env_mismatch": False,
                "tests": statuses,
            },
        )
        write_json(raw / "env.json", env_doc)
        (raw / "DONE").write_text("ok\n", encoding="utf-8")

    def test_single_bundle_and_cross_frontend_agreement_pass(self):
        with TemporaryDirectory() as tmp:
            tr_raw = Path(tmp) / "triton"
            tl_raw = Path(tmp) / "tilelang"
            self._build_bundle(tr_raw, self.tr_batch, SHA_TR, is_tilelang=False)
            self._build_bundle(
                tl_raw,
                self.tl_batch,
                SHA_TL,
                is_tilelang=True,
                overrides={"float_dtype_softmax/stable_softmax/normal": ("ok", 1.50001, 1.5)},
            )

            tr_report = JUDGE.judge_triton(tr_raw, SHA_TR)
            self.assertTrue(tr_report["all_passed"])
            self.assertEqual(tr_report["total_cases"], 20)
            self.assertEqual(tr_report["counts"]["match_bit_identical"], 20)

            pair_report = JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
            self.assertTrue(pair_report["all_agreed"])
            self.assertEqual(pair_report["total_pairs"], 20)
            self.assertEqual(pair_report["counts"]["agree_bit_identical"], 19)
            self.assertEqual(pair_report["counts"]["agree_within_tolerance"], 1)
            self.assertIn("All agreed: `True`", JUDGE.render_markdown(pair_report))

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "judge.py"),
                    str(tr_raw),
                    "--request-commit",
                    SHA_TR,
                    "--tilelang-bundle",
                    str(tl_raw),
                    "--tilelang-request-commit",
                    SHA_TL,
                    "--format",
                    "markdown",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cross_frontend_classifies_failures(self):
        with TemporaryDirectory() as tmp:
            tr_raw = Path(tmp) / "triton"
            tl_raw = Path(tmp) / "tilelang"
            self._build_bundle(
                tr_raw,
                self.tr_batch,
                SHA_TR,
                is_tilelang=False,
                overrides={"flat_vector_add/flat_vector_add/normal": ("runtime_error", None, None)},
            )
            self._build_bundle(
                tl_raw,
                self.tl_batch,
                SHA_TL,
                is_tilelang=True,
                overrides={
                    "fused_layernorm/fused_layernorm/normal": ("compile_error", None, None),
                    "float_dtype_add/float_add/normal": ("ok", 1.5, 9.0),
                    "adam_update/adam_update/normal": ("ok", 9.0, 1.5),
                    "float_dtype_softmax/reciprocal_softmax/normal": ("ok", "sentinel", 1.5),
                },
            )

            report = JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
            self.assertFalse(report["all_agreed"])
            by_id = {row["id"]: row["classification"] for row in report["rows"]}
            self.assertEqual(by_id["flat_vector_add/flat_vector_add/normal"], "triton_failed")
            self.assertEqual(by_id["fused_layernorm/fused_layernorm/normal"], "tilelang_compile_rejected")
            self.assertEqual(by_id["float_dtype_add/float_add/normal"], "reference_drift")
            self.assertEqual(by_id["adam_update/adam_update/normal"], "numerical_mismatch")
            self.assertEqual(by_id["float_dtype_softmax/reciprocal_softmax/normal"], "footprint_mismatch")

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "judge.py"),
                    str(tr_raw),
                    "--request-commit",
                    SHA_TR,
                    "--tilelang-bundle",
                    str(tl_raw),
                    "--tilelang-request-commit",
                    SHA_TL,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)

            (tr_raw / "DONE").unlink()
            proc_bad = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(tr_raw), "--request-commit", SHA_TR],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
