"""CPU-only unit tests for `tilelang-examples-001` (Issue #235 Wave 1)."""
from __future__ import annotations

from contextlib import redirect_stderr
import importlib.util
import io
import json
import math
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


RUNNER = _load_local("test_tl_ex_runner", HERE / "runner.py")
JUDGE = _load_local("test_tl_ex_judge", HERE / "judge.py")
CASES = RUNNER.CASES

SHA = "a" * 40


class FakeTensor:
    """Minimal CPU tensor stub validating shapes, dtypes, copies, and slicing."""

    def __init__(self, shape, dtype="float32", device="cuda:0", data=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.copied_from = None
        self.slice_copies = []
        self._data = data

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def contiguous(self):
        return self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if shape == (-1,):
            shape = (self.numel(),)
        return FakeTensor(shape, self.dtype, self.device, self._data)

    def copy_(self, src):
        self.copied_from = src
        return self

    def float(self):
        return FakeTensor(self.shape, "float32", self.device, self._data)

    def to(self, dtype):
        return FakeTensor(self.shape, dtype, self.device, self._data)

    def clone(self):
        return FakeTensor(self.shape, self.dtype, self.device, self._data)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        if self._data is not None:
            return list(self._data)
        return [0] * self.numel()

    def transpose(self, d0, d1):
        dims = list(self.shape)
        dims[d0], dims[d1] = dims[d1], dims[d0]
        return FakeTensor(tuple(dims), self.dtype, self.device)

    def amax(self, dim=-1, keepdim=False):
        return self

    def sum(self, dim=-1, keepdim=False):
        return self

    def unsqueeze(self, dim):
        return self

    def clamp(self, lo, hi):
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            length = max(0, (stop - start + (step - 1)) // step)
            sub = FakeTensor((length, *self.shape[1:]), self.dtype, self.device)
            self.slice_copies.append((item, sub))
            return sub
        if isinstance(item, tuple) and item[0] is Ellipsis:
            sub = FakeTensor(self.shape, self.dtype, self.device)
            self.slice_copies.append((item, sub))
            return sub
        return FakeTensor(self.shape, self.dtype, self.device)

    def __setitem__(self, key, value):
        self.slice_copies.append((key, value))

    def __add__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __sub__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __mul__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __truediv__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __floordiv__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __neg__(self):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __matmul__(self, other):
        return FakeTensor((self.shape[0], other.shape[1]), "float32", self.device)

    def __lt__(self, other):
        return FakeTensor(self.shape, "bool", self.device)


def make_fake_modules(compile_calls, invoke_calls, *, fail_compile_for=None):
    """Build pure-Python `torch`, `tilelang`, and `tilelang.language` stubs."""
    lang = ModuleType("tilelang.language")
    lang.__file__ = __file__
    for name in ("float32", "float16", "bfloat16", "int32", "int64", "bool"):
        setattr(lang, name, name)
    lang.prim_func = lambda fn: fn

    class _PassConfigKey:
        TL_ENABLE_FAST_MATH = "tl.enable_fast_math"

    def _jit(*_args, **jit_kwargs):
        pass_configs = jit_kwargs.get("pass_configs", {})

        def _wrap(fn):
            if fn.__name__ == "rotary":
                def _rotary_factory(*args):
                    compile_calls.append((fn.__name__, args, pass_configs))
                    if fail_compile_for == fn.__name__:
                        raise RuntimeError("synthetic rotary compile failure")

                    def _run_rotary(*run_args):
                        invoke_calls.append((fn.__name__, run_args))

                    return _run_rotary

                return _rotary_factory

            class _EagerJit:
                __name__ = fn.__name__

                @staticmethod
                def compile(*args):
                    compile_calls.append((fn.__name__, args, pass_configs))
                    if fail_compile_for == fn.__name__:
                        raise RuntimeError(f"synthetic compile failure for {fn.__name__}")

                    def _compiled(*run_args):
                        invoke_calls.append((fn.__name__, run_args))
                        # Return a shape-appropriate FakeTensor matching each kernel's Out.
                        if fn.__name__ in ("fused_swiglu", "swiglu_silu_step", "swiglu_mul_step", "fused_swiglu_unmasked"):
                            m = args[-2]
                            return FakeTensor((m,), "bfloat16")
                        if fn.__name__ == "transpose":
                            m, d = args[-2], args[-1]
                            return FakeTensor((d, m), "float16")
                        if fn.__name__ == "product":
                            lz = args[-1]
                            return FakeTensor((lz,), "float32")
                        if fn.__name__ == "attention":
                            bh, n = args[-2], args[-1]
                            return FakeTensor((bh, n, 96), "bfloat16")
                        return FakeTensor(run_args[0].shape, run_args[0].dtype)

                    return _compiled

            return _EagerJit()

        return _wrap

    tile = ModuleType("tilelang")
    tile.__file__ = __file__
    tile.PassConfigKey = _PassConfigKey
    tile.jit = _jit
    tile.language = lang

    torch_mod = ModuleType("torch")
    torch_mod.float32 = "float32"
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.int32 = "int32"
    torch_mod.int64 = "int64"
    torch_mod.cuda = SimpleNamespace(synchronize=lambda: None)
    torch_mod.tensor = lambda data, dtype="float32", device="cuda:0": FakeTensor(
        (len(data),), dtype, device, data=data
    )
    torch_mod.zeros = lambda shape, dtype="float32", device="cuda:0": FakeTensor(shape, dtype, device)
    torch_mod.ones = lambda shape, dtype="float32", device="cuda:0": FakeTensor(shape, dtype, device)
    torch_mod.arange = lambda n, device="cuda:0", dtype="int64": FakeTensor((n,), dtype, device)
    torch_mod.sigmoid = lambda x: x
    torch_mod.exp = lambda x: x
    torch_mod.exp2 = lambda x: x
    torch_mod.matmul = lambda a, b: FakeTensor(a.shape, "float32")
    torch_mod.where = lambda cond, a, b: a

    return {"tilelang": tile, "tilelang.language": lang, "torch": torch_mod}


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


class TileLangExamplesBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.tests_by_id = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_matches_generator_and_pins(self):
        self.assertEqual(self.batch, RUNNER.build_batch())
        self.assertEqual(self.batch["batch_id"], "tilelang-examples-001")
        self.assertEqual(self.batch["protocol"], 1)
        self.assertEqual(self.batch["mode"], "compare")
        self.assertEqual(self.batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang"})
        self.assertEqual(len(self.batch["tests"]), 31)

        proc = subprocess.run(
            [sys.executable, "-B", str(HERE / "runner.py"), "--check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        for test in self.batch["tests"]:
            self.assertEqual(test["launch"]["compile_options"], {"tl.enable_fast_math": False})
            for inp in test["inputs"]:
                actual = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"]).sha256()
                self.assertEqual(inp["sha256"], actual, f"{test['id']}:{inp['name']}")

    def test_pinned_sources_and_tamper_rejection(self):
        for rel_path in CASES.SOURCE_PINS:
            path = CASES.verify_pinned_source(rel_path)
            self.assertTrue(path.is_file())
            with self.assertRaisesRegex(ValueError, "source_sha256 mismatch"):
                CASES.verify_pinned_source(rel_path, "0" * 64)

        with TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            target = fake_root / CASES.ELEM_TL
            target.parent.mkdir(parents=True)
            target.write_text("# tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source digest drift"):
                CASES.verify_pinned_source(CASES.ELEM_TL, root=fake_root)

        sample = self.tests_by_id["elementwise/vector_add/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "unknown case_id"):
            RUNNER.run({}, {}, {"case_id": "nonexistent/case"})

    def test_all_cases_execute_on_cpu_stubs(self):
        dtype_map = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "int32": "int32", "int64": "int64"}
        for spec in CASES.WAVE1_CASES:
            test = self.tests_by_id[spec["id"]]
            compile_calls = []
            invoke_calls = []
            fake = make_fake_modules(compile_calls, invoke_calls)
            inputs = {}
            for inp in test["inputs"]:
                data = [1, 2, 3][: inp["shape"][0]] if inp["dtype"] in ("int32", "int64") else None
                inputs[inp["name"]] = FakeTensor(inp["shape"], dtype_map[inp["dtype"]], data=data)
            outputs = {
                out["name"]: FakeTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }
            ref_outputs = {
                out["name"]: FakeTensor(out["shape"], dtype_map[out["dtype"]])
                for out in test["outputs"]
            }

            with self.subTest(case=spec["id"]), patch.dict(sys.modules, fake):
                RUNNER.run(inputs, outputs, test["launch"])
                RUNNER.reference(inputs, ref_outputs, test["launch"])

            self.assertTrue(compile_calls, f"{spec['id']} compiled no kernel")
            self.assertTrue(invoke_calls, f"{spec['id']} invoked no kernel")
            for fn_name, _args, pass_cfg in compile_calls:
                self.assertEqual(pass_cfg, {"tl.enable_fast_math": False}, f"{spec['id']}:{fn_name}")
            if spec["op"] == "unfused_silu":
                self.assertEqual([c[0] for c in compile_calls], ["silu_gate", "silu_activation", "silu_residual"])
            elif spec["op"] == "unfused_swiglu":
                self.assertEqual([c[0] for c in compile_calls], ["swiglu_silu_step", "swiglu_mul_step"])
            elif spec["op"] == "family_vector_addition":
                self.assertEqual(len(compile_calls), 2)
                self.assertEqual(len(outputs["out"].slice_copies), 2)
            elif spec["op"] == "family_rotary_transform":
                self.assertEqual(compile_calls[0][0], "rotary")
                if 2 * spec["params"]["half"] < spec["params"]["d"]:
                    self.assertTrue(outputs["out"].slice_copies or invoke_calls)
            else:
                self.assertIsNotNone(outputs["out"].copied_from)
            self.assertIsNotNone(ref_outputs["out"].copied_from)

    def test_compile_error_tagging_maps_to_exit_code_3(self):
        test = self.tests_by_id["families/matmul_triton1/normal"]
        compile_calls, invoke_calls = [], []
        fake = make_fake_modules(compile_calls, invoke_calls, fail_compile_for="product")
        inputs = {"x": FakeTensor((64, 64), "float32"), "y": FakeTensor((64, 64), "float32")}
        outputs = {"out": FakeTensor((64, 64), "float32")}

        def _body(_):
            RUNNER.run(inputs, outputs, test["launch"])

        with patch.dict(sys.modules, fake), redirect_stderr(io.StringIO()) as err:
            code = run.child_main(None, _body)
        self.assertEqual(code, run.COMPILE_ERROR_EXIT)
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, err.getvalue())

    def _build_bundle(self, raw: Path, overrides: dict | None = None, *, tagged: bool = True):
        overrides = overrides or {}
        statuses = {}
        for test in self.batch["tests"]:
            tid = test["id"]
            status, out_val, ref_val = overrides.get(tid, ("ok", 1.5, 1.5))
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
                msg = f"{RUNNER.COMPILE_ERROR_TAG} for {tid}\n" if tagged else "OtherCompileError\n"
                (test_dir / "stderr.log").write_text(msg, encoding="utf-8")
            elif status == "runtime_error":
                meta["exit_code"] = 1
                (test_dir / "stderr.log").write_text("RuntimeError: synthetic device failure\n", encoding="utf-8")
            write_json(test_dir / "meta.json", meta)
        write_json(
            raw / "manifest.json",
            {
                "batch_id": self.batch["batch_id"],
                "protocol": 1,
                "mode": "compare",
                "env_mismatch": [],
                "limits_exceeded": [],
                "request_commit": SHA,
                "tests": statuses,
            },
        )
        write_json(raw / "env.json", {"gpus": [{"sm": 90}], "versions": {"tilelang": "0.1+git35850c0"}})
        (raw / "DONE").touch()

    def test_judge_cli_and_classifications(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["total_cases"], 31)
            self.assertEqual(report["counts"]["match_bit_identical"], 31)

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
            self.assertIn("`tilelang-examples-001`", md.stdout)
            self.assertIn("`families/rotary_transform/varlen_perbatch_int64`", md.stdout)

        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(
                raw,
                overrides={
                    "elementwise/vector_add/normal": ("ok", 1.501, 1.5),
                    "elementwise/vector_sub/normal": ("ok", 9.0, 1.5),
                    "elementwise/fused_silu/normal": ("ok", "sentinel", 1.5),
                    "families/matmul_triton1/normal": ("compile_error", None, None),
                    "families/attention_fwd_triton2/normal": ("runtime_error", None, None),
                },
            )
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            report = json.loads(proc.stdout)
            rows = {r["id"]: r for r in report["rows"]}
            self.assertEqual(rows["elementwise/vector_add/normal"]["classification"], "match_within_tolerance")
            self.assertEqual(rows["elementwise/vector_sub/normal"]["classification"], "numerical_mismatch")
            self.assertEqual(rows["elementwise/fused_silu/normal"]["classification"], "footprint_mismatch")
            self.assertEqual(rows["families/matmul_triton1/normal"]["classification"], "compile_rejected")
            self.assertEqual(rows["families/attention_fwd_triton2/normal"]["classification"], "runtime_error")

    def test_judge_rejects_incomplete_or_tampered_bundle(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", "b" * 40],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2)

            (raw / "DONE").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                JUDGE.judge(raw, SHA)
            (raw / "DONE").touch()

            meta_path = raw / "elementwise/vector_add/normal/meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            write_json(meta_path, {**meta, "compile_options": {"tl.enable_fast_math": True}})
            with self.assertRaisesRegex(ValueError, "compile_options"):
                JUDGE.judge(raw, SHA)


if __name__ == "__main__":
    unittest.main()
