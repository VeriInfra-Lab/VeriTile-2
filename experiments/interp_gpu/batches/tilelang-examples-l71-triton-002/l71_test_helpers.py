"""Shared CPU-only test helpers for the List 71 (#2585) per-source TileLang batches.

Contains pure-Python tensor stubs (`FakeTensor`, `NumericTensor`), fake module
factories, and synthetic Protocol 1 bundle builders so every per-source batch test
suite runs with stdlib Python 3 alone.
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun import run  # noqa: E402
from gpurun.bundle import write_json  # noqa: E402
from interp import gen_inputs, tensorfile  # noqa: E402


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


def make_fake_tilelang_modules(compile_calls, invoke_calls, *, fail_compile_for=None):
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


def pack_constant(dtype: str, shape: list[int], value: float) -> bytes:
    n = tensorfile.count(shape)
    if dtype == "fp32":
        return struct.pack("<f", value) * n
    if dtype == "bf16":
        return gen_inputs.encode_float("bf16", value) * n
    raise ValueError(f"unsupported dtype {dtype}")


def build_synthetic_tilelang_bundle(
    raw: Path,
    batch: dict,
    cases_mod,
    compile_error_tag: str,
    request_commit: str,
    *,
    overrides: dict | None = None,
    tagged: bool = True,
) -> None:
    """Write a complete synthetic Protocol-1 raw result bundle for one per-source TileLang batch."""
    overrides = overrides or {}
    statuses = {}
    for test in batch["tests"]:
        tid = test["id"]
        spec = cases_mod.CASE_BY_ID[tid]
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
                cases_mod.negative_expected_tensors(test, spec)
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
                        val = 123.5 if name in spec["must_disagree_outputs"] else 1.5
                        t = tensorfile.Tensor(
                            out_spec["dtype"],
                            tuple(out_spec["shape"]),
                            pack_constant(out_spec["dtype"], out_spec["shape"], val),
                        )
                    elif mode == "sentinel":
                        t = tensorfile.filled(out_spec["dtype"], out_spec["shape"], out_spec["sentinel"])
                    elif isinstance(mode, (int, float)):
                        t = tensorfile.Tensor(
                            out_spec["dtype"],
                            tuple(out_spec["shape"]),
                            pack_constant(out_spec["dtype"], out_spec["shape"], float(mode)),
                        )
                    elif mode == "const_1.5":
                        t = tensorfile.Tensor(
                            out_spec["dtype"],
                            tuple(out_spec["shape"]),
                            pack_constant(out_spec["dtype"], out_spec["shape"], 1.5),
                        )
                    else:
                        raise ValueError(f"unknown mode {mode!r}")
                    meta["outputs"][rel] = tensorfile.write(test_dir / rel, t)
        elif status == "compile_error":
            meta["exit_code"] = run.COMPILE_ERROR_EXIT
            msg = f"{compile_error_tag} for {tid}\n" if tagged else "OtherCompileError\n"
            (test_dir / "stderr.log").write_text(msg, encoding="utf-8")
        elif status == "runtime_error":
            meta["exit_code"] = 1
            (test_dir / "stderr.log").write_text("RuntimeError: synthetic device failure\n", encoding="utf-8")
        write_json(test_dir / "meta.json", meta)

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
    write_json(
        raw / "env.json",
        {
            "gpus": [{"index": 0, "sm": 90, "name": "H800"}],
            "nodes": 1,
            "versions": {"tilelang": f"0.1.7+cu128.git{cases_mod.TILELANG_PIN[:7]}"},
        },
    )
    (raw / "DONE").write_text("ok\n", encoding="utf-8")
