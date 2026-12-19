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


def _to_fp32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _to_fp16(v: float) -> float:
    return struct.unpack("<e", struct.pack("<e", float(v)))[0]


def _to_bf16(v: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        top = bits & 0xFFFF0000
        if (bits & 0x007FFFFF) != 0 and (top & 0x007F0000) == 0:
            top |= 0x00010000
        return struct.unpack("<f", struct.pack("<I", top))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded = (bits + rounding_bias) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def _cast_scalar(val, dtype: str):
    if dtype == "float32":
        return _to_fp32(val)
    if dtype == "float16":
        return _to_fp16(val)
    if dtype == "bfloat16":
        return _to_bf16(val)
    if dtype in ("int32", "int64"):
        return int(val)
    if dtype == "bool":
        return bool(val)
    raise ValueError(f"unsupported numeric dtype {dtype!r}")


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    out = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = acc
        acc *= shape[i]
    return tuple(out)


def _coords(shape: tuple[int, ...]):
    if not shape:
        yield ()
        return
    total = 1
    for d in shape:
        total *= d
    st = _strides(shape)
    for flat in range(total):
        rem = flat
        c = []
        for s in st:
            c.append(rem // s)
            rem %= s
        yield tuple(c)


def _broadcast_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    ra, rb = list(reversed(a)), list(reversed(b))
    n = max(len(ra), len(rb))
    out = []
    for i in range(n):
        da = ra[i] if i < len(ra) else 1
        db = rb[i] if i < len(rb) else 1
        if da != db and da != 1 and db != 1:
            raise ValueError(f"cannot broadcast {a} with {b}")
        out.append(max(da, db))
    return tuple(reversed(out))


def _bcast_index(coord: tuple[int, ...], shape: tuple[int, ...], st: tuple[int, ...]) -> int:
    offset = len(coord) - len(shape)
    flat = 0
    for i, dim in enumerate(shape):
        c = 0 if dim == 1 else coord[offset + i]
        flat += c * st[i]
    return flat


def _flatten_nested(data):
    if isinstance(data, (list, tuple)):
        if not data:
            return [], (0,)
        subs = [_flatten_nested(x) for x in data]
        sub_shape = subs[0][1]
        flat = []
        for f, s in subs:
            if s != sub_shape:
                raise ValueError("ragged nested sequence")
            flat.extend(f)
        return flat, (len(data),) + sub_shape
    return [data], ()


def _nest_flat(data: list, shape: tuple[int, ...]):
    if not shape:
        return data[0]
    if len(shape) == 1:
        return list(data)
    step = 1
    for d in shape[1:]:
        step *= d
    return [_nest_flat(data[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]


class NumericTensor:
    """Pure-Python numeric tensor for executing `cases.torch_reference` on CPU without PyTorch."""

    def __init__(self, data, shape=None, dtype: str = "float32", device: str = "cpu"):
        if shape is None:
            flat, inferred = _flatten_nested(data)
            self.shape = inferred
        else:
            self.shape = tuple(shape)
            flat = list(data)
        self.dtype = dtype
        self.device = device
        self.data = [_cast_scalar(v, dtype) for v in flat]

    def numel(self) -> int:
        return len(self.data)

    def tolist(self):
        return _nest_flat(self.data, self.shape)

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def clone(self):
        return NumericTensor(list(self.data), self.shape, self.dtype, self.device)

    def float(self):
        return NumericTensor(self.data, self.shape, "float32", self.device)

    def to(self, dtype):
        return NumericTensor(self.data, self.shape, dtype, self.device)

    def copy_(self, src):
        if src.shape != self.shape:
            raise ValueError(f"copy_ shape mismatch: {src.shape} != {self.shape}")
        self.data = [_cast_scalar(v, self.dtype) for v in src.data]
        return self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return NumericTensor(list(self.data), shape, self.dtype, self.device)

    def unsqueeze(self, dim: int):
        nd = len(self.shape) + 1
        d = dim + nd if dim < 0 else dim
        new_shape = self.shape[:d] + (1,) + self.shape[d:]
        return NumericTensor(list(self.data), new_shape, self.dtype, self.device)

    def transpose(self, d0: int, d1: int):
        nd = len(self.shape)
        a0 = d0 + nd if d0 < 0 else d0
        a1 = d1 + nd if d1 < 0 else d1
        new_shape = list(self.shape)
        new_shape[a0], new_shape[a1] = new_shape[a1], new_shape[a0]
        new_shape = tuple(new_shape)
        st = _strides(self.shape)
        out = []
        for coord in _coords(new_shape):
            src_c = list(coord)
            src_c[a0], src_c[a1] = src_c[a1], src_c[a0]
            flat = sum(src_c[i] * st[i] for i in range(nd))
            out.append(self.data[flat])
        return NumericTensor(out, new_shape, self.dtype, self.device)

    def _binary(self, other, fn, out_dtype=None):
        if not isinstance(other, NumericTensor):
            other = NumericTensor([other], (), self.dtype, self.device)
        bshape = _broadcast_shape(self.shape, other.shape)
        st_a, st_b = _strides(self.shape), _strides(other.shape)
        dtype = out_dtype or self.dtype
        out = [
            fn(self.data[_bcast_index(c, self.shape, st_a)], other.data[_bcast_index(c, other.shape, st_b)])
            for c in _coords(bshape)
        ]
        return NumericTensor(out, bshape, dtype, self.device)

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b)

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b)

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b)

    def __floordiv__(self, other):
        return self._binary(other, lambda a, b: a // b)

    def __neg__(self):
        return NumericTensor([-v for v in self.data], self.shape, self.dtype, self.device)

    def __lt__(self, other):
        return self._binary(other, lambda a, b: a < b, out_dtype="bool")

    def clamp(self, lo, hi):
        return NumericTensor([min(max(v, lo), hi) for v in self.data], self.shape, self.dtype, self.device)

    def amax(self, dim: int = -1, keepdim: bool = False):
        return self._reduce(dim, keepdim, max)

    def sum(self, dim: int = -1, keepdim: bool = False):
        return self._reduce(dim, keepdim, sum)

    def _reduce(self, dim: int, keepdim: bool, fn):
        nd = len(self.shape)
        ax = dim + nd if dim < 0 else dim
        out_shape = list(self.shape)
        if keepdim:
            out_shape[ax] = 1
        else:
            del out_shape[ax]
        out_shape = tuple(out_shape)
        st = _strides(self.shape)
        out = []
        for coord in _coords(out_shape):
            vals = []
            for k in range(self.shape[ax]):
                src = list(coord)
                if keepdim:
                    src[ax] = k
                else:
                    src.insert(ax, k)
                vals.append(self.data[sum(src[i] * st[i] for i in range(nd))])
            out.append(fn(vals))
        return NumericTensor(out, out_shape, self.dtype, self.device)

    def __matmul__(self, other):
        return _numeric_matmul(self, other)

    def _expand_index(self, item):
        items = item if isinstance(item, tuple) else (item,)
        axis_lists = []
        out_shape = []
        in_ax = 0
        for it in items:
            if it is None:
                axis_lists.append((None, [0]))
                out_shape.append(1)
            elif isinstance(it, slice):
                idxs = list(range(*it.indices(self.shape[in_ax])))
                axis_lists.append((in_ax, idxs))
                out_shape.append(len(idxs))
                in_ax += 1
            elif isinstance(it, NumericTensor):
                axis_lists.append((in_ax, [int(v) for v in it.data]))
                out_shape.append(len(it.data))
                in_ax += 1
            elif isinstance(it, int):
                idx = it + self.shape[in_ax] if it < 0 else it
                axis_lists.append((in_ax, [idx], "squeeze"))
                in_ax += 1
            else:
                raise TypeError(f"unsupported index {it!r}")
        while in_ax < len(self.shape):
            idxs = list(range(self.shape[in_ax]))
            axis_lists.append((in_ax, idxs))
            out_shape.append(len(idxs))
            in_ax += 1
        return axis_lists, tuple(out_shape)

    def __getitem__(self, item):
        axis_lists, out_shape = self._expand_index(item)
        st = _strides(self.shape)
        nd = len(self.shape)
        out = []
        for out_c in _coords(out_shape):
            src = [0] * nd
            oc_i = 0
            for entry in axis_lists:
                if len(entry) == 3:
                    src[entry[0]] = entry[1][0]
                elif entry[0] is None:
                    oc_i += 1
                else:
                    src[entry[0]] = entry[1][out_c[oc_i]]
                    oc_i += 1
            out.append(self.data[sum(src[i] * st[i] for i in range(nd))])
        return NumericTensor(out, out_shape, self.dtype, self.device)

    def __setitem__(self, key, value):
        axis_lists, dst_shape = self._expand_index(key)
        if not isinstance(value, NumericTensor):
            value = NumericTensor([value], (), self.dtype, self.device)
        st_dst = _strides(self.shape)
        st_val = _strides(value.shape)
        nd = len(self.shape)
        for out_c in _coords(dst_shape):
            src = [0] * nd
            oc_i = 0
            for entry in axis_lists:
                if len(entry) == 3:
                    src[entry[0]] = entry[1][0]
                elif entry[0] is None:
                    oc_i += 1
                else:
                    src[entry[0]] = entry[1][out_c[oc_i]]
                    oc_i += 1
            flat = sum(src[i] * st_dst[i] for i in range(nd))
            val = value.data[_bcast_index(out_c, value.shape, st_val)]
            self.data[flat] = _cast_scalar(val, self.dtype)


def _numeric_matmul(a: NumericTensor, b: NumericTensor) -> NumericTensor:
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
    batch_shape = a.shape[:-2]
    if b.shape[:-2] != batch_shape:
        raise ValueError(f"matmul batch mismatch: {a.shape} @ {b.shape}")
    m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
    out_shape = batch_shape + (m, n)
    st_a, st_b = _strides(a.shape), _strides(b.shape)
    out = []
    for bc in _coords(batch_shape):
        base_a = sum(bc[i] * st_a[i] for i in range(len(bc)))
        base_b = sum(bc[i] * st_b[i] for i in range(len(bc)))
        for r in range(m):
            for c in range(n):
                acc = 0.0
                for t in range(k):
                    va = a.data[base_a + r * st_a[-2] + t * st_a[-1]]
                    vb = b.data[base_b + t * st_b[-2] + c * st_b[-1]]
                    acc = _to_fp32(acc + _to_fp32(va * vb))
                out.append(acc)
    return NumericTensor(out, out_shape, "float32", a.device)


def make_numeric_torch():
    """Build a pure-Python `torch` module implementing real numerical math for `cases.torch_reference`."""
    torch_mod = ModuleType("torch")
    torch_mod.float32 = "float32"
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.int32 = "int32"
    torch_mod.int64 = "int64"
    torch_mod.bool = "bool"
    torch_mod.zeros = lambda shape, dtype="float32", device="cpu": NumericTensor(
        [0] * tensorfile.count(shape), tuple(shape), dtype, device
    )
    torch_mod.ones = lambda shape, dtype="float32", device="cpu": NumericTensor(
        [1] * tensorfile.count(shape), tuple(shape), dtype, device
    )
    torch_mod.arange = lambda n, device="cpu", dtype="int64": NumericTensor(
        list(range(n)), (n,), dtype, device
    )
    torch_mod.sigmoid = lambda t: NumericTensor(
        [1.0 / (1.0 + math.exp(-v)) for v in t.data], t.shape, "float32", t.device
    )
    torch_mod.exp = lambda t: NumericTensor(
        [math.exp(v) for v in t.data], t.shape, "float32", t.device
    )
    torch_mod.exp2 = lambda t: NumericTensor(
        [math.ldexp(1.0, int(v)) if float(v).is_integer() else 2.0 ** v for v in t.data],
        t.shape,
        "float32",
        t.device,
    )
    torch_mod.matmul = _numeric_matmul

    def _where(cond: NumericTensor, a: NumericTensor, b: NumericTensor) -> NumericTensor:
        bshape = _broadcast_shape(_broadcast_shape(cond.shape, a.shape), b.shape)
        st_c, st_a, st_b = _strides(cond.shape), _strides(a.shape), _strides(b.shape)
        out = [
            a.data[_bcast_index(c, a.shape, st_a)]
            if cond.data[_bcast_index(c, cond.shape, st_c)]
            else b.data[_bcast_index(c, b.shape, st_b)]
            for c in _coords(bshape)
        ]
        return NumericTensor(out, bshape, a.dtype, a.device)

    torch_mod.where = _where
    return torch_mod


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

    def test_torch_reference_matches_lean_value_witnesses(self):
        """Hand-checked Lean value ties for `cases.torch_reference` (PyTorch re-implementation).

        Every kernel with a concrete Lean output-value witness is checked directly against
        the exact numbers proved in Lean; families with symbolic theorems only (A1, B1, B2)
        are checked against their symbolic formulas with their stated boundaries noted.
        """
        numeric_torch = make_numeric_torch()

        def _run_ref(op: str, params: dict, inputs: dict, out_shape: tuple[int, ...], out_dtype: str):
            out = NumericTensor([0] * tensorfile.count(out_shape), out_shape, out_dtype)
            with patch.dict(sys.modules, {"torch": numeric_torch}):
                CASES.torch_reference(inputs, {"out": out}, {"op": op, "params": params})
            return out.tolist()

        # K-L.2 VectorAdd concrete witnesses:
        # bench/tilelang/examples/elementwise/Check.lean:65-66,100-112 (witness_vector_add_reversed)
        for op in ("vector_add", "vector_add_commuted"):
            got = _run_ref(
                op,
                {"n": 3},
                {"x": NumericTensor([10.0, 1.0, -4.0]), "y": NumericTensor([5.0, 3.0, 4.0])},
                (3,),
                "float32",
            )
            self.assertEqual(got, [15.0, 4.0, 0.0], op)

        # bench/tilelang/examples/elementwise/Check.lean:131-132,172-184 (witness_vector_add_tiled_reversed)
        for op in ("vector_add_tiled", "vector_add_tiled_commuted"):
            got = _run_ref(
                op,
                {"n": 4, "block": 4},
                {"x": NumericTensor([1.0, 2.0, 3.0, 4.0]), "y": NumericTensor([10.0, 20.0, 30.0, 40.0])},
                (4,),
                "float32",
            )
            self.assertEqual(got[0], 11.0, op)
            self.assertEqual(got[3], 44.0, op)
            self.assertEqual(got, [11.0, 22.0, 33.0, 44.0], op)

        # bench/tilelang/examples/elementwise/Check.lean:204-207 (witness_vector_sub_negative)
        got_sub = _run_ref(
            "vector_sub",
            {"n": 3},
            {"x": NumericTensor([10.0, 1.0, -4.0]), "y": NumericTensor([5.0, 3.0, 4.0])},
            (3,),
            "float32",
        )
        self.assertEqual(got_sub[1], -2.0)
        self.assertNotEqual(got_sub[1], 4.0)

        # K-L.2 FusedSiLU concrete witnesses:
        # bench/tilelang/examples/elementwise/Check.lean:216-218,271-284 (witness_fused_silu_reversed)
        sig1 = 1.0 / (1.0 + math.exp(-1.0))
        expected_silu_1_bf16 = _to_bf16(2.0 + sig1)
        for op in ("fused_silu", "unfused_silu"):
            got = _run_ref(
                op,
                {"n": 2},
                {
                    "x": NumericTensor([0.0, 1.0]),
                    "gate": NumericTensor([2.0, 1.0]),
                    "residual": NumericTensor([5.0, 2.0]),
                },
                (2,),
                "bfloat16",
            )
            self.assertEqual(got[0], 5.0, op)
            self.assertEqual(got[1], expected_silu_1_bf16, op)
            self.assertAlmostEqual(got[1], 2.0 + sig1, delta=1e-2)

        # bench/tilelang/examples/elementwise/Check.lean:324-327 (witness_fused_silu_no_residual_negative)
        got_no_res = _run_ref(
            "fused_silu_no_residual",
            {"n": 2},
            {
                "x": NumericTensor([0.0, 1.0]),
                "gate": NumericTensor([2.0, 1.0]),
                "residual": NumericTensor([5.0, 2.0]),
            },
            (2,),
            "bfloat16",
        )
        self.assertEqual(got_no_res[0], 0.0)
        self.assertNotEqual(got_no_res[0], 5.0)

        # K-L.2 FusedSwiglu concrete witnesses:
        # bench/tilelang/examples/elementwise/Check.lean:339-340,413-431 (witness_fused_swiglu_tail_reversed)
        sig2 = 1.0 / (1.0 + math.exp(-2.0))
        expected_sw1_bf16 = _to_bf16(_to_bf16(1.0 * sig1) * 2.0)
        expected_sw2_bf16 = _to_bf16(_to_bf16(2.0 * sig2) * (-3.0))
        for op in ("fused_swiglu", "unfused_swiglu"):
            got = _run_ref(
                op,
                {"m": 4, "n": 3},
                {"x": NumericTensor([0.0, 1.0, 2.0]), "y": NumericTensor([7.0, 2.0, -3.0])},
                (3,),
                "bfloat16",
            )
            self.assertEqual(got, [0.0, expected_sw1_bf16, expected_sw2_bf16], op)
            self.assertAlmostEqual(got[1], sig1 * 2.0, delta=1e-2)
            self.assertAlmostEqual(got[2], 2.0 * sig2 * (-3.0), delta=5e-2)

        # bench/tilelang/examples/elementwise/Check.lean:485-488 (witness_fused_swiglu_unmasked_negative)
        got_unmasked = _run_ref(
            "fused_swiglu_unmasked",
            {"m": 4, "n": 3},
            {"x": NumericTensor([0.0, 1.0, 2.0]), "y": NumericTensor([7.0, 2.0, -3.0])},
            (4,),
            "bfloat16",
        )
        self.assertEqual(got_unmasked[:3], [0.0, expected_sw1_bf16, expected_sw2_bf16])
        self.assertEqual(got_unmasked[3], 0.0)
        self.assertNotEqual(got_unmasked[3], 99.0)

        # K-L.6 A2 softmax_triton3 concrete witness:
        # bench/tilelang/examples/families/SoftmaxExecution.lean:448-469 (exampleState, masked_pair)
        got_softmax = _run_ref(
            "family_softmax_triton3",
            {"rows": 1, "n": 2, "masked": True},
            {"x": NumericTensor([[0.0, 1.0]]), "mask": NumericTensor([[0.0, -1.0]])},
            (1, 2),
            "float32",
        )
        self.assertEqual(got_softmax, [[0.5, 0.5]])

        # K-L.6 C1 attention_fwd_triton2 concrete witness:
        # bench/tilelang/examples/families/AttentionExecution.lean:404-411 (tail_key)
        q_zeros = NumericTensor([0.0] * (65 * 96), (1, 1, 65, 96), "float32")
        k_ones = NumericTensor([1.0] * (65 * 96), (1, 1, 65, 96), "float32")
        v_tail = [65.0 if j == 64 else 0.0 for j in range(65) for _ in range(96)]
        got_attn = _run_ref(
            "family_attention_fwd_triton2",
            {"z": 1, "h": 1, "n": 65, "d": 96},
            {
                "q": q_zeros,
                "k": k_ones,
                "v": NumericTensor(v_tail, (1, 1, 65, 96), "float32"),
                "qs": NumericTensor([[[1.0]]], dtype="float32"),
                "ks": NumericTensor([[[1.0, 1.0]]], dtype="float32"),
            },
            (1, 1, 65, 96),
            "bfloat16",
        )
        self.assertEqual(got_attn[0][0][64][95], 1.0)
        # Dropping the 65th tail key changes the output from 1 to 0 (AttentionExecution.lean:402-403).
        got_attn_drop = _run_ref(
            "family_attention_fwd_triton2",
            {"z": 1, "h": 1, "n": 64, "d": 96},
            {
                "q": NumericTensor([0.0] * (64 * 96), (1, 1, 64, 96), "float32"),
                "k": NumericTensor([1.0] * (64 * 96), (1, 1, 64, 96), "float32"),
                "v": NumericTensor([0.0] * (64 * 96), (1, 1, 64, 96), "float32"),
                "qs": NumericTensor([[[1.0]]], dtype="float32"),
                "ks": NumericTensor([[[1.0]]], dtype="float32"),
            },
            (1, 1, 64, 96),
            "bfloat16",
        )
        self.assertEqual(got_attn_drop[0][0][63][95], 0.0)

        # K-L.6 C2 rotary_transform concrete witness:
        # bench/tilelang/examples/families/RotaryExecution.lean:450-478 (exampleGeometry, exampleMemory, in_place)
        got_rotary = _run_ref(
            "family_rotary_transform",
            {
                "batch": 1,
                "tokens": 1,
                "heads": 1,
                "d": 5,
                "half": 2,
                "rows": 1,
                "fixed": 1,
                "shift": 0,
                "varlen": False,
                "per_batch": False,
                "interleaved": True,
                "conjugate": True,
            },
            {
                "x": NumericTensor([[[[1.0, 2.0, 3.0, 4.0, 5.0]]]], dtype="float32"),
                "cos": NumericTensor([[0.0, 0.0]], dtype="float32"),
                "sin": NumericTensor([[1.0, 1.0]], dtype="float32"),
            },
            (1, 1, 1, 5),
            "float32",
        )
        self.assertEqual(got_rotary, [[[[2.0, -1.0, 4.0, -3.0, 5.0]]]])

        # Stated-boundary K-L.6 families (no concrete Lean output-value witness in families/ yet;
        # checked against their landed symbolic Lean formulas in Bindings.lean):
        # A1: bench/tilelang/examples/families/Bindings.lean:16-30 (add, add_output)
        got_a1 = _run_ref(
            "family_vector_addition",
            {"n": 3},
            {"x": NumericTensor([10.0, 1.0, -4.0]), "y": NumericTensor([5.0, 3.0, 4.0])},
            (3,),
            "float32",
        )
        self.assertEqual(got_a1, [15.0, 4.0, 0.0])

        # B1: bench/tilelang/examples/families/Bindings.lean:40-53 (product, product_output)
        got_b1 = _run_ref(
            "family_matmul_triton1",
            {"m": 2, "n": 2, "k": 2},
            {"x": NumericTensor([[1.0, 2.0], [3.0, 4.0]]), "y": NumericTensor([[5.0, 6.0], [7.0, 8.0]])},
            (2, 2),
            "float32",
        )
        self.assertEqual(got_b1, [[19.0, 22.0], [43.0, 50.0]])

        # B2: bench/tilelang/examples/families/Bindings.lean:55-64 (transpose, transpose_output)
        got_b2 = _run_ref(
            "family_matrix_transpose",
            {"m": 2, "d": 3},
            {"x": NumericTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float16")},
            (3, 2),
            "float16",
        )
        self.assertEqual(got_b2, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])

    def test_forbidden_outcome_every_entry_rejected_by_judge(self):
        """Injecting a wrong output value into each of the 31 entries fails the judge."""
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            self._build_bundle(raw)
            baseline = JUDGE.judge(raw, SHA)
            self.assertTrue(baseline["all_passed"])
            self.assertEqual(len(self.batch["tests"]), 31)

            checked = 0
            # Baseline already validated unmocked build_batch(); reuse the verified manifest inside the 31-entry loop.
            with patch.object(JUDGE.RUNNER, "build_batch", return_value=self.batch):
                for test in self.batch["tests"]:
                    tid = test["id"]
                    out_spec, = test["outputs"]
                    test_dir = raw / tid
                    out_path = test_dir / "out/out.tensor"
                    meta_path = test_dir / "meta.json"
                    orig_out_bytes = out_path.read_bytes()
                    orig_meta_text = meta_path.read_text(encoding="utf-8")
                    try:
                        bad_tensor = tensorfile.Tensor(
                            out_spec["dtype"],
                            tuple(out_spec["shape"]),
                            _pack_constant(out_spec["dtype"], out_spec["shape"], 9.0),
                        )
                        bad_digest = tensorfile.write(out_path, bad_tensor)
                        meta = json.loads(orig_meta_text)
                        meta["outputs"]["out/out.tensor"] = bad_digest
                        write_json(meta_path, meta)

                        with self.subTest(case=tid):
                            report = JUDGE.judge(raw, SHA)
                            self.assertFalse(report["all_passed"])
                            row = next(r for r in report["rows"] if r["id"] == tid)
                            self.assertFalse(row["vs_torch"]["passed"])
                            self.assertEqual(row["classification"], "numerical_mismatch")
                            self.assertNotIn(row["classification"], JUDGE.PASSING_CLASSIFICATIONS)
                        checked += 1
                    finally:
                        out_path.write_bytes(orig_out_bytes)
                        meta_path.write_text(orig_meta_text, encoding="utf-8")
            self.assertEqual(checked, 31)


if __name__ == "__main__":
    unittest.main()
