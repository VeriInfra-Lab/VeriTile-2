"""CPU-only unit tests for `tilelang-examples-triton-001` and cross-front-end judging (#235)."""
from __future__ import annotations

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


TR_RUNNER = _load_local("test_tr_ex_runner", HERE / "runner.py")
TR_JUDGE = _load_local("test_tr_ex_judge", HERE / "judge.py")
TL_DIR = HERE.parent / TR_RUNNER.PAIRED_TILELANG_BATCH_ID
TL_RUNNER = _load_local("test_tl_ex_runner_for_tr", TL_DIR / "runner.py")
CASES = TR_RUNNER.CASES

SHA_TR = "a" * 40
SHA_TL = "c" * 40


class FakeStorage:
    def __init__(self, ptr, nbytes):
        self._ptr = ptr
        self._nbytes = nbytes

    def data_ptr(self):
        return self._ptr

    def nbytes(self):
        return self._nbytes


class FakeTritonTensor:
    """Minimal CUDA tensor stub satisfying Triton wrapper contract checks on CPU."""

    _next_ptr = 0x100000

    def __init__(self, shape, dtype="float32", data=None):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.layout = "strided"
        self.is_cuda = True
        self.device = SimpleNamespace(type="cuda", index=0)
        self.copied_from = None
        self._data = data
        self._elem_size = {"float32": 4, "float16": 2, "bfloat16": 2, "int32": 4, "int64": 8}[dtype]
        self._ptr = FakeTritonTensor._next_ptr
        span = max(1, self.numel()) * self._elem_size
        FakeTritonTensor._next_ptr += ((span + 4095) // 4096) * 4096
        self._storage = FakeStorage(self._ptr, span)

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def element_size(self):
        return self._elem_size

    def data_ptr(self):
        return self._ptr

    def untyped_storage(self):
        return self._storage

    def storage_offset(self):
        return 0

    def stride(self, dim=None):
        strides = []
        acc = 1
        for size in reversed(self.shape):
            strides.append(acc)
            acc *= max(1, size)
        strides.reverse()
        return tuple(strides) if dim is None else strides[dim]

    def is_contiguous(self):
        return True

    def is_neg(self):
        return False

    def is_conj(self):
        return False

    def contiguous(self):
        return self

    def float(self):
        return FakeTritonTensor(self.shape, "float32", self._data)

    def to(self, dtype=None, device=None):
        return FakeTritonTensor(self.shape, dtype or self.dtype, self._data)

    def clone(self):
        return FakeTritonTensor(self.shape, self.dtype, self._data)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        if self._data is not None:
            return list(self._data)
        return [0] * self.numel()

    def copy_(self, src):
        self.copied_from = src
        return self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return FakeTritonTensor(shape, self.dtype, self._data)

    def transpose(self, d0, d1):
        dims = list(self.shape)
        dims[d0], dims[d1] = dims[d1], dims[d0]
        return FakeTritonTensor(tuple(dims), self.dtype)

    def amax(self, dim=-1, keepdim=False):
        return self

    def sum(self, dim=-1, keepdim=False):
        return self

    def unsqueeze(self, dim):
        return self

    def clamp(self, lo, hi):
        return self

    def __getitem__(self, item):
        return FakeTritonTensor(self.shape, self.dtype)

    def __setitem__(self, key, value):
        pass

    def __add__(self, other):
        return FakeTritonTensor(self.shape, self.dtype)

    def __sub__(self, other):
        return FakeTritonTensor(self.shape, self.dtype)

    def __mul__(self, other):
        return FakeTritonTensor(self.shape, self.dtype)

    def __truediv__(self, other):
        return FakeTritonTensor(self.shape, self.dtype)

    def __floordiv__(self, other):
        return FakeTritonTensor(self.shape, self.dtype)

    def __neg__(self):
        return FakeTritonTensor(self.shape, self.dtype)

    def __matmul__(self, other):
        return FakeTritonTensor((self.shape[0], other.shape[1]), "float32")

    def __lt__(self, other):
        return FakeTritonTensor(self.shape, "int32")


def make_fake_triton_modules(kernel_calls):
    """Build pure-Python `torch` and `triton` stubs recording kernel launches."""
    class _Ctx:
        def __enter__(self):
            return None

        def __exit__(self, *_):
            return False

    class _Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                kernel_calls.append((self.fn.__name__, grid, args, kwargs))

            return _launch

    triton_mod = ModuleType("triton")
    triton_mod.jit = lambda fn=None, **_kw: _Kernel(fn) if fn is not None else _Kernel
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()

    tl_mod = ModuleType("triton.language")
    tl_mod.tensor = object
    tl_mod.constexpr = object
    tl_mod.int32 = "int32"
    tl_mod.int64 = "int64"
    tl_mod.float32 = "float32"
    tl_mod.float16 = "float16"
    tl_mod.bfloat16 = "bfloat16"
    extra_mod = ModuleType("triton.language.extra")
    cuda_mod = ModuleType("triton.language.extra.cuda")
    libdevice_mod = ModuleType("triton.language.extra.cuda.libdevice")
    cuda_mod.libdevice = libdevice_mod
    extra_mod.cuda = cuda_mod
    tl_mod.extra = extra_mod
    triton_mod.language = tl_mod

    torch_mod = ModuleType("torch")
    torch_mod.Tensor = FakeTritonTensor
    torch_mod.strided = "strided"
    torch_mod.contiguous_format = "contiguous_format"
    torch_mod.float32 = "float32"
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.int32 = "int32"
    torch_mod.int64 = "int64"
    torch_mod.get_default_dtype = lambda: "float32"
    torch_mod.cuda = SimpleNamespace(device=lambda _dev: _Ctx(), synchronize=lambda: None)
    torch_mod.empty = lambda *shape, dtype="float32", device="cuda:0": FakeTritonTensor(
        shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape,
        dtype,
    )
    torch_mod.empty_like = lambda t, dtype=None, memory_format=None: FakeTritonTensor(
        t.shape, dtype or t.dtype
    )
    torch_mod.tensor = lambda data, dtype="float32", device="cuda:0": FakeTritonTensor(
        (len(data),), dtype, data=data
    )
    torch_mod.zeros = lambda shape, dtype="float32", device="cuda:0": FakeTritonTensor(shape, dtype)
    torch_mod.ones = lambda shape, dtype="float32", device="cuda:0": FakeTritonTensor(shape, dtype)
    torch_mod.arange = lambda n, device="cuda:0", dtype="int64": FakeTritonTensor((n,), dtype)
    torch_mod.sigmoid = lambda x: x
    torch_mod.exp = lambda x: x
    torch_mod.exp2 = lambda x: x
    torch_mod.matmul = lambda a, b: FakeTritonTensor(a.shape, "float32")
    torch_mod.where = lambda cond, a, b: a

    return {
        "torch": torch_mod,
        "triton": triton_mod,
        "triton.language": tl_mod,
        "triton.language.extra": extra_mod,
        "triton.language.extra.cuda": cuda_mod,
        "triton.language.extra.cuda.libdevice": libdevice_mod,
    }


def _pack_constant(dtype: str, shape: list[int], value: float) -> bytes:
    n = tensorfile.count(shape)
    if dtype == "fp32":
        return struct.pack("<f", value) * n
    if dtype == "fp16":
        return struct.pack("<e", value) * n
    if dtype == "bf16":
        bits = struct.unpack("<I", struct.pack("<f", value))[0] >> 16
        return struct.pack("<H", bits) * n
    raise ValueError(f"unsupported dtype {dtype}")


class TritonCounterpartAndCrossFrontendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr_batch = run.load_batch(HERE)
        cls.tl_batch = run.load_batch(TL_DIR)
        cls.tr_by_id = {t["id"]: t for t in cls.tr_batch["tests"]}
        cls.tl_by_id = {t["id"]: t for t in cls.tl_batch["tests"]}

    def test_manifest_and_byte_identical_parity_with_tilelang(self):
        self.assertEqual(self.tr_batch, TR_RUNNER.build_batch())
        self.assertEqual(self.tr_batch["batch_id"], "tilelang-examples-triton-001")
        self.assertEqual(self.tr_batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "triton"})
        self.assertEqual(len(self.tr_batch["tests"]), 28)

        proc = subprocess.run(
            [sys.executable, "-B", str(HERE / "runner.py"), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        for tid, tr_test in self.tr_by_id.items():
            self.assertIn(tid, self.tl_by_id)
            tl_test = self.tl_by_id[tid]
            self.assertEqual(tr_test["inputs"], tl_test["inputs"], f"input drift on {tid}")
            self.assertEqual(tr_test["outputs"], tl_test["outputs"], f"output drift on {tid}")
            for inp in tr_test["inputs"]:
                actual = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]).sha256()
                self.assertEqual(inp["sha256"], actual)

    def test_all_28_triton_cases_execute_on_cpu_stubs(self):
        dtype_map = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "int32": "int32", "int64": "int64"}
        for spec in CASES.TRITON_PAIRED_CASES:
            test = self.tr_by_id[spec["id"]]
            calls = []
            fake = make_fake_triton_modules(calls)
            inputs = {}
            for inp in test["inputs"]:
                data = [2, 3, 4][: inp["shape"][0]] if inp["dtype"] in ("int32", "int64") else None
                inputs[inp["name"]] = FakeTritonTensor(inp["shape"], dtype_map[inp["dtype"]], data=data)
            outputs = {
                out["name"]: FakeTritonTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }
            ref_outputs = {
                out["name"]: FakeTritonTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }

            with self.subTest(case=spec["id"]), patch.dict(sys.modules, fake):
                TR_RUNNER.run(inputs, outputs, test["launch"])
                TR_RUNNER.reference(inputs, ref_outputs, test["launch"])

            self.assertTrue(calls, f"{spec['id']} launched no Triton kernel")
            if spec["op"] == "unfused_silu":
                self.assertEqual([c[0] for c in calls], ["silu_gate", "silu_activation", "silu_residual"])
            elif spec["op"] == "unfused_swiglu":
                self.assertEqual([c[0] for c in calls], ["silu_step", "mul_step"])
                for _, _, _, kw in calls:
                    self.assertFalse(kw["enable_fp_fusion"])
            elif spec["op"] == "fused_swiglu":
                self.assertEqual(calls[0][0], "swiglu_fused")
                self.assertFalse(calls[0][3]["enable_fp_fusion"])
            self.assertIsNotNone(ref_outputs["out"].copied_from)

    def test_tampered_launch_rejected(self):
        sample = self.tr_by_id["elementwise/vector_add/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            TR_RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})

    def _build_compare_bundle(
        self,
        batch: dict,
        raw: Path,
        commit: str,
        env_versions: dict,
        overrides: dict | None = None,
        *,
        compile_tag: str | None = None,
    ):
        overrides = overrides or {}
        statuses = {}
        for test in batch["tests"]:
            tid = test["id"]
            status, out_val, ref_val = overrides.get(tid, ("ok", 2.0, 2.0))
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
                out_spec, = test["outputs"]
                for kind, val in (("out", out_val), ("ref", ref_val)):
                    rel = f"{kind}/out.tensor"
                    (test_dir / kind).mkdir()
                    if val == "sentinel":
                        t = tensorfile.filled(out_spec["dtype"], out_spec["shape"], out_spec["sentinel"])
                    else:
                        t = tensorfile.Tensor(
                            out_spec["dtype"],
                            tuple(out_spec["shape"]),
                            _pack_constant(out_spec["dtype"], out_spec["shape"], val),
                        )
                    meta["outputs"][rel] = tensorfile.write(test_dir / rel, t)
            elif status == "compile_error":
                meta["exit_code"] = run.COMPILE_ERROR_EXIT
                msg = f"{compile_tag} for {tid}\n" if compile_tag else "CompileError\n"
                (test_dir / "stderr.log").write_text(msg, encoding="utf-8")
            write_json(test_dir / "meta.json", meta)
        write_json(
            raw / "manifest.json",
            {
                "batch_id": batch["batch_id"],
                "protocol": 1,
                "mode": "compare",
                "env_mismatch": [],
                "limits_exceeded": [],
                "request_commit": commit,
                "tests": statuses,
            },
        )
        write_json(raw / "env.json", {"gpus": [{"sm": 90}], "versions": env_versions})
        (raw / "DONE").touch()

    def test_single_and_cross_frontend_judge(self):
        with TemporaryDirectory() as tmp:
            tr_raw = Path(tmp) / "triton"
            tl_raw = Path(tmp) / "tilelang"
            self._build_compare_bundle(self.tr_batch, tr_raw, SHA_TR, {"triton": "3.5.1"})
            self._build_compare_bundle(
                self.tl_batch, tl_raw, SHA_TL, {"tilelang": "0.1+git35850c0"}, compile_tag=TL_RUNNER.COMPILE_ERROR_TAG
            )

            # Single-bundle Triton compare
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(tr_raw), "--request-commit", SHA_TR],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["total_cases"], 28)

            # Paired cross-front-end Triton <-> TileLang agreement
            pair_proc = subprocess.run(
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
            self.assertEqual(pair_proc.returncode, 0, pair_proc.stderr)
            pair_report = json.loads(pair_proc.stdout)
            self.assertTrue(pair_report["all_agreed"])
            self.assertEqual(pair_report["total_pairs"], 28)
            self.assertEqual(pair_report["counts"]["agree_bit_identical"], 28)

            # Markdown rendering
            md_proc = subprocess.run(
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
            self.assertEqual(md_proc.returncode, 0, md_proc.stderr)
            self.assertIn("Triton <-> TileLang Cross-Front-End Agreement", md_proc.stdout)

        # Disagreement, tolerance, compile rejection, and reference drift cases
        with TemporaryDirectory() as tmp:
            tr_raw = Path(tmp) / "triton"
            tl_raw = Path(tmp) / "tilelang"
            self._build_compare_bundle(
                self.tr_batch,
                tr_raw,
                SHA_TR,
                {"triton": "3.5.1"},
                overrides={
                    "elementwise/vector_add/normal": ("ok", 2.0, 2.0),
                    "families/softmax_triton3/unmasked_normal": ("ok", 2.0, 2.0),
                    "families/rotary_transform/fixed_normal": ("ok", 2.0, 2.0),
                    "elementwise/fused_silu/normal": ("ok", 9.0, 2.0),
                },
            )
            self._build_compare_bundle(
                self.tl_batch,
                tl_raw,
                SHA_TL,
                {"tilelang": "0.1+git35850c0"},
                overrides={
                    "elementwise/vector_add/normal": ("ok", 2.001, 2.0),
                    "families/softmax_triton3/unmasked_normal": ("ok", 5.0, 2.0),
                    "families/rotary_transform/fixed_normal": ("ok", 4.0, 4.0),
                    "families/matmul_triton1/normal": ("compile_error", None, None),
                },
                compile_tag=TL_RUNNER.COMPILE_ERROR_TAG,
            )
            report = TR_JUDGE.judge_cross_frontend(tr_raw, SHA_TR, tl_raw, SHA_TL)
            self.assertFalse(report["all_agreed"])
            rows = {r["id"]: r for r in report["rows"]}
            self.assertEqual(rows["elementwise/vector_add/normal"]["classification"], "agree_within_tolerance")
            self.assertEqual(rows["families/softmax_triton3/unmasked_normal"]["classification"], "numerical_mismatch")
            self.assertEqual(rows["families/rotary_transform/fixed_normal"]["classification"], "reference_drift")
            self.assertEqual(rows["families/matmul_triton1/normal"]["classification"], "tilelang_compile_rejected")
            self.assertEqual(rows["elementwise/fused_silu/normal"]["classification"], "triton_failed")


if __name__ == "__main__":
    unittest.main()
