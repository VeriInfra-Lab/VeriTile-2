"""CPU-only unit tests for `tilelang-examples-l71-001` (Issue #2585, List 71 10.3a)."""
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
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402


def _load_local(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = _load_local("test_tl_l71_runner", HERE / "runner.py")
JUDGE = _load_local("test_tl_l71_judge", HERE / "judge.py")
CASES = RUNNER.CASES

SHA = "a" * 40


class FakeTensor:
    """Minimal CPU tensor stub validating shapes, dtypes, copies, cloning, and slicing."""

    def __init__(self, shape, dtype="float32", device="cuda:0", data=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.copied_from = None
        self.slice_copies = []
        self.mutated = False
        self._data = list(data) if data is not None else None

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def contiguous(self):
        return self

    def clone(self):
        return FakeTensor(self.shape, self.dtype, self.device, self._data)

    def copy_(self, src):
        self.copied_from = src
        self.mutated = True
        return self

    def to(self, dtype):
        return FakeTensor(self.shape, dtype, self.device, self._data)

    def amax(self, dim=-1, keepdim=False):
        return self

    def sum(self, dim=-1, keepdim=False):
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            length = max(0, (stop - start + (step - 1)) // step)
            sub = FakeTensor((length, *self.shape[1:]), self.dtype, self.device)
            self.slice_copies.append((item, sub))
            return sub
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], slice):
            r_slice, c_slice = item
            r0, r1, rs = r_slice.indices(self.shape[0])
            c0, c1, cs = c_slice.indices(self.shape[1])
            rows = max(0, (r1 - r0 + (rs - 1)) // rs)
            cols = max(0, (c1 - c0 + (cs - 1)) // cs)
            sub = FakeTensor((rows, cols), self.dtype, self.device)
            self.slice_copies.append((item, sub))
            return sub
        return FakeTensor(self.shape, self.dtype, self.device)

    def __setitem__(self, key, value):
        self.slice_copies.append((key, value))
        self.mutated = True

    def __add__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __sub__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __mul__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __truediv__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __rtruediv__(self, other):
        return FakeTensor(self.shape, self.dtype, self.device)

    def __gt__(self, other):
        return FakeTensor(self.shape, "bool", self.device)

    def __ne__(self, other):
        return FakeTensor(self.shape, "bool", self.device)


def make_fake_modules(compile_calls, invoke_calls, *, fail_compile_for=None):
    """Build pure-Python `torch`, `tilelang`, and `tilelang.language` stubs."""
    lang = ModuleType("tilelang.language")
    lang.__file__ = __file__
    for name in ("float32", "float16", "bfloat16", "int32", "int64", "bool"):
        setattr(lang, name, name)
    lang.Tensor = lambda *args, **kwargs: object

    class _PassConfigKey:
        TL_ENABLE_FAST_MATH = "tl.enable_fast_math"

    def _jit(*_args, **jit_kwargs):
        pass_configs = jit_kwargs.get("pass_configs", {})

        def _wrap(fn):
            class _EagerJit:
                __name__ = fn.__name__

                @staticmethod
                def compile(*args):
                    compile_calls.append((fn.__name__, args, pass_configs))
                    if fail_compile_for == fn.__name__:
                        raise RuntimeError(f"synthetic compile failure for {fn.__name__}")

                    def _compiled(*run_args):
                        invoke_calls.append((fn.__name__, run_args))
                        if fn.__name__ in ("flat_vector_add", "flat_vector_add_commuted", "flat_vector_sub"):
                            m = args[-2]
                            return FakeTensor((m,), "float32")
                        if fn.__name__ in ("adam_update", "adam_update_commuted", "adam_update_wrong_sign"):
                            # Simulate in-place mutation of P and ExpAvg buffers passed to the kernel.
                            run_args[0].mutated = True
                            run_args[2].mutated = True
                            m = args[-2]
                            return FakeTensor((m,), "float32")
                        if fn.__name__ in ("two_pass_layernorm", "fused_layernorm", "layernorm_no_beta"):
                            m, s = args[-3], args[-1]
                            return FakeTensor((m, s), "bfloat16")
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
    torch_mod.zeros_like = lambda t: FakeTensor(t.shape, t.dtype, t.device)
    torch_mod.full_like = lambda t, fill: FakeTensor(t.shape, t.dtype, t.device)
    torch_mod.exp = lambda t: FakeTensor(t.shape, t.dtype, t.device)
    torch_mod.sqrt = lambda t: FakeTensor(t.shape, t.dtype, t.device)
    torch_mod.where = lambda cond, a, b: FakeTensor(a.shape, a.dtype, a.device)

    return {"tilelang": tile, "tilelang.language": lang, "torch": torch_mod}


# ---------------------------------------------------------------------------
# Pure-Python NumericTensor for running `cases.torch_reference` without PyTorch
# ---------------------------------------------------------------------------

def _to_fp32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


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
    if dtype == "bfloat16":
        return _to_bf16(val)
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

    def tolist(self):
        return _nest_flat(self.data, self.shape)

    def clone(self):
        return NumericTensor(list(self.data), self.shape, self.dtype, self.device)

    def to(self, dtype):
        return NumericTensor(self.data, self.shape, dtype, self.device)

    def copy_(self, src):
        if src.shape != self.shape:
            raise ValueError(f"copy_ shape mismatch: {src.shape} != {self.shape}")
        self.data = [_cast_scalar(v, self.dtype) for v in src.data]
        return self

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

    def __rtruediv__(self, other):
        lhs = NumericTensor([other], (), self.dtype, self.device)
        return lhs._binary(self, lambda a, b: a / b)

    def __gt__(self, other):
        return self._binary(other, lambda a, b: a > b, out_dtype="bool")

    def __ne__(self, other):
        return self._binary(other, lambda a, b: a != b, out_dtype="bool")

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

    def amax(self, dim: int = -1, keepdim: bool = False):
        return self._reduce(dim, keepdim, max)

    def sum(self, dim: int = -1, keepdim: bool = False):
        return self._reduce(dim, keepdim, sum)

    def _expand_index(self, item):
        items = item if isinstance(item, tuple) else (item,)
        axis_lists = []
        out_shape = []
        in_ax = 0
        for it in items:
            if isinstance(it, slice):
                idxs = list(range(*it.indices(self.shape[in_ax])))
                axis_lists.append((in_ax, idxs))
                out_shape.append(len(idxs))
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
                else:
                    src[entry[0]] = entry[1][out_c[oc_i]]
                    oc_i += 1
            flat = sum(src[i] * st_dst[i] for i in range(nd))
            val = value.data[_bcast_index(out_c, value.shape, st_val)]
            self.data[flat] = _cast_scalar(val, self.dtype)


def make_numeric_torch():
    """Build a pure-Python `torch` module implementing real numerical math for `cases.torch_reference`."""
    torch_mod = ModuleType("torch")
    torch_mod.float32 = "float32"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.bool = "bool"
    torch_mod.zeros_like = lambda t: NumericTensor([0.0] * len(t.data), t.shape, t.dtype, t.device)
    torch_mod.full_like = lambda t, fill: NumericTensor([fill] * len(t.data), t.shape, t.dtype, t.device)
    torch_mod.exp = lambda t: NumericTensor([math.exp(v) for v in t.data], t.shape, "float32", t.device)
    torch_mod.sqrt = lambda t: NumericTensor([math.sqrt(v) for v in t.data], t.shape, "float32", t.device)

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


def _pack_constant(dtype: str, shape: list[int], value: float) -> bytes:
    n = tensorfile.count(shape)
    if dtype == "fp32":
        return struct.pack("<f", value) * n
    if dtype == "bf16":
        return gen_inputs.encode_float("bf16", value) * n
    raise ValueError(f"unsupported dtype {dtype}")


class TileLangExamplesL71BatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = run.load_batch(HERE)
        cls.tests_by_id = {t["id"]: t for t in cls.batch["tests"]}

    def test_manifest_matches_generator_and_pins(self):
        self.assertEqual(self.batch, RUNNER.build_batch())
        self.assertEqual(self.batch["batch_id"], "tilelang-examples-l71-001")
        self.assertEqual(self.batch["protocol"], 1)
        self.assertEqual(self.batch["mode"], "compare")
        self.assertEqual(self.batch["requires"], {"sm": 90, "gpus": 1, "nodes": 1, "env": "tilelang"})
        self.assertEqual(len(self.batch["tests"]), 25)
        self.assertEqual(len(CASES.PAIRED_CASES), 20)
        self.assertEqual(len(CASES.NEGATIVE_CASES), 5)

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
        self.assertEqual(len(CASES.SOURCE_PINS), 10)
        for rel_path in CASES.SOURCE_PINS:
            path = CASES.verify_pinned_source(rel_path)
            self.assertTrue(path.is_file())
            with self.assertRaisesRegex(ValueError, "source_sha256 mismatch"):
                CASES.verify_pinned_source(rel_path, "0" * 64)

        with TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            target = fake_root / CASES.FLAT_ADD_TL
            target.parent.mkdir(parents=True)
            target.write_text("# tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source digest drift"):
                CASES.verify_pinned_source(CASES.FLAT_ADD_TL, root=fake_root)

        sample = self.tests_by_id["flat_vector_add/flat_vector_add/normal"]["launch"]
        with self.assertRaisesRegex(ValueError, "launch parameters drift"):
            RUNNER.run({}, {}, {**sample, "source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "unknown case_id"):
            RUNNER.run({}, {}, {"case_id": "nonexistent/case"})

    def test_all_25_cases_execute_on_cpu_stubs(self):
        dtype_map = {"fp32": "float32", "bf16": "bfloat16"}
        for spec in CASES.L71_CASES:
            test = self.tests_by_id[spec["id"]]
            compile_calls = []
            invoke_calls = []
            fake = make_fake_modules(compile_calls, invoke_calls)
            inputs = {
                inp["name"]: FakeTensor(inp["shape"], dtype_map[inp["dtype"]])
                for inp in test["inputs"]
            }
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

            self.assertEqual(len(compile_calls), 1, f"{spec['id']} compile count")
            self.assertEqual(len(invoke_calls), 1, f"{spec['id']} invoke count")
            fn_name, _args, pass_cfg = compile_calls[0]
            self.assertEqual(fn_name, spec["op"])
            self.assertEqual(pass_cfg, {"tl.enable_fast_math": False})
            for out_spec in test["outputs"]:
                self.assertIsNotNone(outputs[out_spec["name"]].copied_from)
                self.assertIsNotNone(ref_outputs[out_spec["name"]].copied_from)
            # In-place Adam kernels must clone inputs and never mutate caller inputs.
            if spec["family"] == "adam_update":
                self.assertFalse(inputs["p"].mutated, f"{spec['id']} mutated input p")
                self.assertFalse(inputs["exp_avg"].mutated, f"{spec['id']} mutated input exp_avg")

    def test_compile_error_tagging_maps_to_exit_code_3(self):
        test = self.tests_by_id["fused_layernorm/fused_layernorm/normal"]
        compile_calls, invoke_calls = [], []
        fake = make_fake_modules(compile_calls, invoke_calls, fail_compile_for="fused_layernorm")
        inputs = {
            "x": FakeTensor((4, 64), "float32"),
            "gamma": FakeTensor((64,), "float32"),
            "beta": FakeTensor((64,), "float32"),
        }
        outputs = {"out": FakeTensor((4, 64), "bfloat16")}

        def _body(_):
            RUNNER.run(inputs, outputs, test["launch"])

        with patch.dict(sys.modules, fake), redirect_stderr(io.StringIO()) as err:
            code = run.child_main(None, _body)
        self.assertEqual(code, run.COMPILE_ERROR_EXIT)
        self.assertIn(RUNNER.COMPILE_ERROR_TAG, err.getvalue())

    def test_concrete_lean_witnesses_tie_references(self):
        """Tie `cases.torch_reference` and `negative_expected_values` to all 5 Check.lean witnesses."""
        numeric_torch = make_numeric_torch()

        with patch.dict(sys.modules, {"torch": numeric_torch}):
            # 1. FlatVectorAdd (`flat_vector_add/Check.lean#L89-L103, L138-L141`)
            xs, ys = [10.0, 1.0, -4.0], [5.0, 3.0, 4.0]
            out = NumericTensor([0.0, 0.0, 0.0], (3,), "float32")
            CASES.torch_reference(
                {"x": NumericTensor(xs, (3,), "float32"), "y": NumericTensor(ys, (3,), "float32")},
                {"out": out},
                CASES.CASE_BY_ID["flat_vector_add/flat_vector_add/normal"],
            )
            self.assertEqual(out.tolist(), [15.0, 4.0, 0.0])
            neg_fv = CASES.negative_expected_values("flat_vector_sub", {"x": xs, "y": ys}, {"m": 3, "n": 3})
            self.assertEqual(neg_fv["out"][1], -2.0)
            self.assertNotEqual(neg_fv["out"][1], 4.0)

            # 2. FloatDTypeAdd (`float_dtype_add/Check.lean#L72-L84, L106-L109`)
            out2 = NumericTensor([0.0, 0.0, 0.0], (3,), "float32")
            CASES.torch_reference(
                {"x": NumericTensor(xs, (3,), "float32"), "y": NumericTensor(ys, (3,), "float32")},
                {"out": out2},
                CASES.CASE_BY_ID["float_dtype_add/float_add/normal"],
            )
            self.assertEqual(out2.tolist(), [15.0, 4.0, 0.0])
            neg_fa = CASES.negative_expected_values("float_sub", {"x": xs, "y": ys}, {"n": 3})
            self.assertEqual(neg_fa["out"][1], -2.0)

            # 3. AdamUpdateGridLaunch (`adam_update/Check.lean#L128-L144, L191-L194`)
            adam_spec = {
                "op": "adam_update",
                "params": {"m": 4, "n": 3, "lr": 0.25, "wd": 0.5, "beta1": 0.5, "beta2": 0.5},
            }
            p_out = NumericTensor([0.0] * 4, (4,), "float32")
            ea_out = NumericTensor([0.0] * 4, (4,), "float32")
            CASES.torch_reference(
                {
                    "p": NumericTensor([2.0, 4.0, 8.0, 99.0], (4,), "float32"),
                    "grad": NumericTensor([1.0, -2.0, 2.0], (3,), "float32"),
                    "exp_avg": NumericTensor([3.0, -4.0, -2.0, -55.0], (4,), "float32"),
                },
                {"p_out": p_out, "exp_avg_out": ea_out},
                adam_spec,
            )
            self.assertEqual(p_out.tolist(), [1.5, 3.75, 7.0, 99.0])
            self.assertEqual(ea_out.tolist(), [2.0, -3.0, 0.0, -55.0])
            neg_adam = CASES.negative_expected_values(
                "adam_update_wrong_sign",
                {"p": [2.0, 4.0, 8.0, 99.0], "grad": [1.0, -2.0, 2.0], "exp_avg": [3.0, -4.0, -2.0, -55.0]},
                adam_spec["params"],
            )
            self.assertEqual(neg_adam["p_out"][0], 2.0)
            self.assertNotEqual(neg_adam["p_out"][0], 1.5)
            self.assertEqual(neg_adam["exp_avg_out"], [2.0, -3.0, 0.0, -55.0])

            # 4. FloatDTypeSoftmax (`float_dtype_softmax/Check.lean#L79-L90, L114-L117`)
            sm_x = [[0.0, 0.0], [0.0, math.log(3.0)]]
            sm_out = NumericTensor([[0.0, 0.0], [0.0, 0.0]], dtype="float32")
            CASES.torch_reference(
                {"x": NumericTensor(sm_x, dtype="float32")},
                {"out": sm_out},
                CASES.CASE_BY_ID["float_dtype_softmax/stable_softmax/normal"],
            )
            got_sm = sm_out.tolist()
            self.assertAlmostEqual(got_sm[0][0], 0.5, places=6)
            self.assertAlmostEqual(got_sm[0][1], 0.5, places=6)
            self.assertAlmostEqual(got_sm[1][0], 0.25, places=6)
            self.assertAlmostEqual(got_sm[1][1], 0.75, places=6)
            neg_sm = CASES.negative_expected_values(
                "unnormalized_softmax_fp32",
                {"x": [0.0, 0.0, 0.0, math.log(3.0)]},
                {"m": 2, "b": 2},
            )
            self.assertAlmostEqual(neg_sm["out"][0], 1.0, places=6)
            self.assertAlmostEqual(neg_sm["out"][1], 1.0, places=6)

            # 5. FusedLayerNorm (`fused_layernorm/Check.lean#L133-L145, L170-L173`)
            ln_spec = {"op": "two_pass_layernorm", "params": {"m": 2, "n": 2, "s": 4, "eps": 3.0}}
            ln_out = NumericTensor([[0.0, 0.0], [0.0, 0.0]], dtype="bfloat16")
            CASES.torch_reference(
                {
                    "x": NumericTensor([[-1.0, 1.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0]], dtype="float32"),
                    "gamma": NumericTensor([2.0, 4.0], (2,), "float32"),
                    "beta": NumericTensor([5.0, -1.0], (2,), "float32"),
                },
                {"out": ln_out},
                ln_spec,
            )
            self.assertEqual(ln_out.tolist(), [[4.0, 1.0], [6.0, -3.0]])
            neg_ln = CASES.negative_expected_values(
                "layernorm_no_beta",
                {"x": [-1.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0], "gamma": [2.0, 4.0], "beta": [5.0, -1.0]},
                ln_spec["params"],
            )
            self.assertEqual(neg_ln["out"][:2], [-1.0, 2.0])

    def test_real_batch_inputs_negative_controls_strictly_disagree_with_positive_spec(self):
        """Verify all 5 negative controls disagree with the positive spec on real pinned inputs."""
        numeric_torch = make_numeric_torch()
        dtype_map = {"fp32": "float32", "bf16": "bfloat16"}
        with patch.dict(sys.modules, {"torch": numeric_torch}):
            for spec in CASES.NEGATIVE_CASES:
                test = self.tests_by_id[spec["id"]]
                inputs = {}
                for inp in test["inputs"]:
                    t = gen_inputs.generate(inp["dtype"], inp["shape"], inp["gen"])
                    vals = list(interp_compare.decode(t)[0])
                    inputs[inp["name"]] = NumericTensor(vals, tuple(inp["shape"]), dtype_map[inp["dtype"]])
                ref_outputs = {
                    out["name"]: NumericTensor([0.0] * tensorfile.count(out["shape"]), tuple(out["shape"]), dtype_map[out["dtype"]])
                    for out in test["outputs"]
                }
                CASES.torch_reference(inputs, ref_outputs, spec)
                neg_tensors = CASES.negative_expected_tensors(test, spec)

                for out_spec in test["outputs"]:
                    name = out_spec["name"]
                    pos_tensor = tensorfile.Tensor(
                        out_spec["dtype"],
                        tuple(out_spec["shape"]),
                        CASES._pack_floats(out_spec["dtype"], ref_outputs[name].data),
                    )
                    cmp_row = interp_compare.compare(neg_tensors[name], pos_tensor, out_spec["sentinel"])
                    self.assertEqual(cmp_row["footprint"], 0, f"{spec['id']}:{name}")
                    if name in spec["must_disagree_outputs"]:
                        self.assertFalse(cmp_row["passed"], f"{spec['id']}:{name} failed to disagree with positive spec")
                        self.assertGreater(cmp_row["gate"], 0, f"{spec['id']}:{name} gate count")
                    else:
                        self.assertTrue(cmp_row["passed"], f"{spec['id']}:{name} expected to match positive spec")

    def _build_bundle(self, raw: Path, overrides: dict | None = None, *, tagged: bool = True):
        overrides = overrides or {}
        statuses = {}
        for spec in CASES.L71_CASES:
            tid = spec["id"]
            test = self.tests_by_id[tid]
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
                "compile_options": test["launch"]["compile_options"],
                "platform": {
                    "devices": [0],
                    "cudaDevP2PAttrNativeAtomicSupported": {},
                    "nvlink": {},
                    "nvshmem_transport": None,
                },
            }
            if status == "ok":
                if override is not None:
                    _, out_mode, ref_mode = override
                elif spec["control_kind"] == "negative":
                    out_mode, ref_mode = "neg_expected", "const_ref"
                else:
                    out_mode, ref_mode = "const_1.5", "const_1.5"

                neg_map = (
                    CASES.negative_expected_tensors(test, spec)
                    if spec["control_kind"] == "negative"
                    else None
                )
                for out_spec in test["outputs"]:
                    name = out_spec["name"]
                    for kind, mode in (("out", out_mode), ("ref", ref_mode)):
                        rel = f"{kind}/{name}.tensor"
                        (test_dir / kind).mkdir(exist_ok=True)
                        if mode == "neg_expected":
                            t = neg_map[name]
                        elif mode == "const_ref":
                            # Choose a value guaranteed to differ from `neg_expected` on must_disagree outputs.
                            val = 123.5 if name in spec["must_disagree_outputs"] else 1.5
                            t = tensorfile.Tensor(
                                out_spec["dtype"],
                                tuple(out_spec["shape"]),
                                _pack_constant(out_spec["dtype"], out_spec["shape"], val),
                            )
                        elif mode == "sentinel":
                            t = tensorfile.filled(out_spec["dtype"], out_spec["shape"], out_spec["sentinel"])
                        elif isinstance(mode, (int, float)):
                            t = tensorfile.Tensor(
                                out_spec["dtype"],
                                tuple(out_spec["shape"]),
                                _pack_constant(out_spec["dtype"], out_spec["shape"], float(mode)),
                            )
                        elif mode == "const_1.5":
                            t = tensorfile.Tensor(
                                out_spec["dtype"],
                                tuple(out_spec["shape"]),
                                _pack_constant(out_spec["dtype"], out_spec["shape"], 1.5),
                            )
                        else:
                            raise ValueError(f"unknown mode {mode!r}")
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
                "request_commit": SHA,
                "limits_exceeded": False,
                "env_mismatch": False,
                "tests": statuses,
            },
        )
        write_json(
            raw / "env.json",
            {
                "gpus": [{"index": 0, "sm": 90, "name": "H800"}],
                "nodes": 1,
                "versions": {"tilelang": f"0.1.7+cu128.git{CASES.TILELANG_PIN[:7]}"},
            },
        )
        (raw / "DONE").write_text("ok\n", encoding="utf-8")

    def test_judge_clean_bundle_passes_with_expected_negative_disagreements(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "bundle"
            self._build_bundle(raw)
            report = JUDGE.judge(raw, SHA)
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["total_cases"], 25)
            self.assertEqual(report["passed_count"], 25)
            self.assertEqual(report["failed_count"], 0)
            self.assertEqual(report["counts"]["match_bit_identical"], 20)
            self.assertEqual(report["counts"]["expected_negative_disagreement"], 5)
            md = JUDGE.render_markdown(report)
            self.assertIn("`expected_negative_disagreement`", md)
            self.assertIn("All passed: `True`", md)

            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA, "--format", "markdown"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_judge_classifies_negative_and_positive_failures(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "bundle"
            self._build_bundle(
                raw,
                overrides={
                    "flat_vector_add/flat_vector_sub/normal": ("ok", 1.5, 1.5),
                    "float_dtype_add/float_sub/normal": ("ok", -999.0, 123.5),
                    "fused_layernorm/fused_layernorm/normal": ("compile_error", None, None),
                    "float_dtype_softmax/stable_softmax/normal": ("ok", "sentinel", 1.5),
                    "adam_update/adam_update/normal": ("runtime_error", None, None),
                },
            )
            report = JUDGE.judge(raw, SHA)
            self.assertFalse(report["all_passed"])
            by_id = {row["id"]: row["classification"] for row in report["rows"]}
            self.assertEqual(by_id["flat_vector_add/flat_vector_sub/normal"], "unexpected_positive_match")
            self.assertEqual(by_id["float_dtype_add/float_sub/normal"], "negative_output_mismatch")
            self.assertEqual(by_id["fused_layernorm/fused_layernorm/normal"], "compile_rejected")
            self.assertEqual(by_id["float_dtype_softmax/stable_softmax/normal"], "footprint_mismatch")
            self.assertEqual(by_id["adam_update/adam_update/normal"], "runtime_error")

            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)

    def test_judge_rejects_untagged_compile_error_and_incomplete_bundle(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "bundle"
            self._build_bundle(
                raw,
                overrides={"fused_layernorm/two_pass_layernorm/normal": ("compile_error", None, None)},
                tagged=False,
            )
            report = JUDGE.judge(raw, SHA)
            by_id = {row["id"]: row["classification"] for row in report["rows"]}
            self.assertEqual(by_id["fused_layernorm/two_pass_layernorm/normal"], "compile_error")

            (raw / "DONE").unlink()
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "judge.py"), str(raw), "--request-commit", SHA],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
