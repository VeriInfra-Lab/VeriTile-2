#!/usr/bin/env python3
"""CPU-only self-tests for protocol-1 GPU batch `moe-reduce-002` (Issue #2085).

No GPU, torch, triton, or triton_dist installation required.
"""
import contextlib
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS = ROOT / "scripts"
for p in (str(ROOT), str(SCRIPTS), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

COMMIT = "c" * 40


def _shape_of(nested):
    shape = []
    cur = nested
    while isinstance(cur, list):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    return tuple(shape)


def _clone_nested(val):
    if isinstance(val, list):
        return [_clone_nested(x) for x in val]
    return val


def _map_nested(val, fn):
    if isinstance(val, list):
        return [_map_nested(x, fn) for x in val]
    return fn(val)


def _flatten(val):
    if isinstance(val, list):
        out = []
        for x in val:
            out.extend(_flatten(x))
        return out
    return [val]


def _reshape_flat(flat, shape):
    if len(shape) == 1:
        return list(flat)
    step = 1
    for d in shape[1:]:
        step *= d
    return [_reshape_flat(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


def _repeat_interleave_nested(nested, count, dim):
    if dim == 0:
        out = []
        for item in nested:
            for _ in range(count):
                out.append(_clone_nested(item))
        return out
    return [_repeat_interleave_nested(item, count, dim - 1) for item in nested]


def _set_slice_nested(nested, indices, value):
    head, *rest = indices
    if isinstance(head, slice):
        r = range(*head.indices(len(nested)))
        if not rest:
            for i in r:
                nested[i] = _map_nested(nested[i], lambda _x: value) if isinstance(nested[i], list) else value
        else:
            for i in r:
                _set_slice_nested(nested[i], rest, value)
    else:
        if not rest:
            nested[head] = value
        else:
            _set_slice_nested(nested[head], rest, value)


class _FakeTensor:
    """Data-carrying stand-in for a CUDA torch.Tensor in CPU unit tests."""

    def __init__(self, shape, dtype="bf16", data=None, device="cuda:0", log=None, name="tensor"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.data = data
        self.device = device
        self.is_cuda = True
        self._log = log if log is not None else []
        self._name = name

    @classmethod
    def from_nested(cls, nested, dtype="bf16", device="cuda:0", log=None, name="tensor"):
        return cls(_shape_of(nested), dtype, _clone_nested(nested), device, log, name)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def itemsize(self):
        return 2 if self.dtype in ("bf16", "fp16") else 4

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def stride(self, dim):
        s = 1
        for d in self.shape[dim + 1:]:
            s *= d
        return s

    def contiguous(self):
        return self

    def to(self, dtype):
        new_data = _clone_nested(self.data) if self.data is not None else None
        if new_data is not None and dtype in ("fp32", "bf16", "fp16"):
            new_data = _map_nested(new_data, float)
        return _FakeTensor(self.shape, dtype, new_data, self.device, self._log, self._name)

    def zero_(self):
        if self.data is not None:
            self.data = _map_nested(self.data, lambda _x: 0.0 if self.dtype in ("bf16", "fp16", "fp32") else 0)
        self._log.append(f"{self._name}.zero_")
        return self

    def copy_(self, other):
        self.data = _clone_nested(other.data)
        self._log.append(f"{self._name}.copy_")
        return self

    def repeat_interleave(self, count, dim=0):
        shape = list(self.shape)
        shape[dim] *= count
        new_data = _repeat_interleave_nested(self.data, count, dim) if self.data is not None else None
        return _FakeTensor(tuple(shape), self.dtype, new_data, self.device, self._log, self._name)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if -1 in shape:
            known = 1
            for d in shape:
                if d != -1:
                    known *= d
            total = self.numel()
            shape = tuple(total // known if d == -1 else d for d in shape)
        new_data = _reshape_flat(_flatten(self.data), shape) if self.data is not None else None
        return _FakeTensor(shape, self.dtype, new_data, self.device, self._log, self._name)

    def view(self, *shape):
        return self.reshape(*shape)

    def __mul__(self, other):
        new_data = _map_nested(self.data, lambda x: x * other) if self.data is not None else None
        return _FakeTensor(self.shape, self.dtype, new_data, self.device, self._log, self._name)

    def __sub__(self, other):
        new_data = _map_nested(self.data, lambda x: x - other) if self.data is not None else None
        return _FakeTensor(self.shape, self.dtype, new_data, self.device, self._log, self._name)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            sub_data = _clone_nested(self.data[idx]) if self.data is not None else None
            return _FakeTensor(self.shape[1:], self.dtype, sub_data, self.device, self._log, self._name)
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            new_len = max(0, (stop - start + (step - 1)) // step)
            sub_data = _clone_nested(self.data[idx]) if self.data is not None else None
            return _FakeTensor((new_len, *self.shape[1:]), self.dtype, sub_data, self.device, self._log, self._name)
        return self

    def __setitem__(self, idx, value):
        if self.data is None:
            return
        if not isinstance(idx, tuple):
            idx = (idx,)
        _set_slice_nested(self.data, list(idx), value)


class _FakeStream:
    def __init__(self, name, log):
        self.name = name
        self._log = log

    def wait_stream(self, other):
        self._log.append(f"{self.name}.wait_stream({other.name})")


class _FakeKernel:
    def __init__(self, fn, compiled_coop=True):
        self._fn = fn
        self.compiled_coop = compiled_coop
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            return types.SimpleNamespace(
                metadata=types.SimpleNamespace(launch_cooperative_grid=self.compiled_coop)
            )

        return launch


def _make_fake_runtime(tmp_dir, event_log, *, triton_version="3.3.0", support_coop=True, compiled_coop=True):
    """Build mocked torch, triton, and triton_dist modules with pinned SHA-256 files."""
    cur_stream = _FakeStream("current_stream", event_log)

    @contextlib.contextmanager
    def _stream_ctx(s):
        event_log.append(f"enter({s.name})")
        try:
            yield
        finally:
            event_log.append(f"exit({s.name})")

    torch_mod = types.ModuleType("torch")
    torch_mod.dtype = str
    torch_mod.Tensor = _FakeTensor
    torch_mod.bfloat16 = "bf16"
    torch_mod.float16 = "fp16"
    torch_mod.float32 = "fp32"
    torch_mod.int32 = "int32"
    torch_mod.int64 = "int64"
    torch_mod.int8 = "int8"

    def _zeros(shape, dtype="int32", device="cuda:0"):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        fill = 0.0 if dtype in ("bf16", "fp16", "fp32") else 0
        flat = [fill] * (1 if not shape else eval("*".join(str(d) for d in shape)))
        return _FakeTensor(shape, dtype, _reshape_flat(flat, shape), device, event_log, name=f"zeros{shape}")

    def _ones(shape, dtype="fp32", device="cuda:0"):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        fill = 1.0 if dtype in ("bf16", "fp16", "fp32") else 1
        flat = [fill] * (1 if not shape else eval("*".join(str(d) for d in shape)))
        return _FakeTensor(shape, dtype, _reshape_flat(flat, shape), device, event_log, name=f"ones{shape}")

    def _empty(shape, dtype="bf16", device="cuda:0"):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        return _FakeTensor(shape, dtype, None, device, event_log, name=f"empty{shape}")

    torch_mod.zeros = _zeros
    torch_mod.ones = _ones
    torch_mod.zeros_like = lambda t: _zeros(t.shape, t.dtype, t.device)
    torch_mod.empty = _empty
    torch_mod.tensor = lambda vals, dtype="int32", device="cuda:0": _FakeTensor(
        (len(vals),), dtype, list(vals), device, event_log, name="tensor"
    )
    torch_mod.cuda = types.SimpleNamespace(
        Stream=lambda priority=0: _FakeStream(f"reduce_stream(p={priority})", event_log),
        current_stream=lambda: cur_stream,
        stream=_stream_ctx,
        current_device=lambda: 0,
        synchronize=lambda: event_log.append("cuda.synchronize"),
        get_device_properties=lambda _dev: types.SimpleNamespace(multi_processor_count=132),
        get_device_capability=lambda: (9, 0),
    )

    triton_mod = types.ModuleType("triton")
    triton_mod.__version__ = triton_version

    def _jit(fn=None, **_kw):
        if fn is not None:
            return _FakeKernel(fn, compiled_coop=compiled_coop)
        return lambda inner: _FakeKernel(inner, compiled_coop=compiled_coop)

    triton_mod.jit = _jit
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.next_power_of_2 = lambda n: 1 << (max(1, int(n)) - 1).bit_length()

    class _FakeConfig:
        def __init__(self, kwargs, num_warps=4, num_stages=2):
            self.kwargs = dict(kwargs)
            self.num_warps = num_warps
            self.num_stages = num_stages

        def all_kwargs(self):
            return {**self.kwargs, "num_warps": self.num_warps, "num_stages": self.num_stages}

    triton_mod.Config = _FakeConfig

    tl_mod = types.ModuleType("triton.language")
    tl_mod.constexpr = object
    triton_mod.language = tl_mod

    td_mod = types.ModuleType("triton_dist")
    td_mod.jit = _jit
    td_lang = types.ModuleType("triton_dist.language")
    td_extra = types.ModuleType("triton_dist.language.extra")
    td_lang_extra = types.ModuleType("triton_dist.language.extra.language_extra")
    for name in ("__syncthreads", "atomic_add", "tid", "st", "ld"):
        setattr(td_lang_extra, name, lambda *a, **k: None)
    td_extra.language_extra = td_lang_extra
    td_lang.extra = td_extra

    td_utils = types.ModuleType("triton_dist.utils")
    utils_file = Path(tmp_dir) / "utils.py"
    utils_file.write_text("# mock triton_dist/utils.py\n")
    td_utils.__file__ = str(utils_file)
    td_utils.NVSHMEM_SIGNAL_DTYPE = "uint64"
    td_utils.support_launch_cooperative_grid = lambda: support_coop
    td_utils.launch_cooperative_grid_options = lambda: (
        {"launch_cooperative_grid": True} if support_coop else {}
    )
    td_utils.nvshmem_barrier_all_on_stream = lambda _s: event_log.append("nvshmem_barrier")
    td_utils.nvshmem_create_tensor = lambda shape, dtype: _zeros(shape, dtype)
    td_utils.nvshmem_free_tensor_sync = lambda _t: event_log.append("nvshmem_free")
    td_utils.initialize_distributed = lambda: types.SimpleNamespace(
        rank=lambda: int(os.environ.get("RANK", "0")),
        size=lambda: int(os.environ.get("WORLD_SIZE", "2")),
    )
    td_utils.finalize_distributed = lambda: event_log.append("finalize_distributed")

    td_kernels = types.ModuleType("triton_dist.kernels")
    td_nvidia = types.ModuleType("triton_dist.kernels.nvidia")

    common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
    common_file = Path(tmp_dir) / "common_ops.py"
    common_file.write_text("# mock common_ops.py\n")
    common_ops.__file__ = str(common_file)
    common_ops.barrier_on_this_grid = lambda *a, **k: None

    td_moe_utils = types.ModuleType("triton_dist.kernels.nvidia.moe_utils")
    moe_utils_src = ROOT / "bench/dist/moe/moe_reduce_rs/moe_utils.py"
    moe_utils_body = moe_utils_src.read_bytes().split(b"\n", 3)[3]
    moe_utils_file = Path(tmp_dir) / "moe_utils.py"
    moe_utils_file.write_bytes(moe_utils_body)
    td_moe_utils.__file__ = str(moe_utils_file)
    td_moe_utils.calc_gather_scatter_index_triton = lambda ce, ne, bm: (
        _FakeTensor((ne,), "int32"),
        _FakeTensor(ce.shape, "int32"),
        _FakeTensor((ce.numel() + ne * bm,), "int32"),
        _FakeTensor((ce.numel() // bm + ne,), "int32"),
        _FakeTensor((1,), "int32"),
    )

    td_nvidia.common_ops = common_ops
    td_nvidia.moe_utils = td_moe_utils
    td_kernels.nvidia = td_nvidia
    td_mod.language = td_lang
    td_mod.utils = td_utils
    td_mod.kernels = td_kernels

    modules = {
        "torch": torch_mod,
        "triton": triton_mod,
        "triton.language": tl_mod,
        "triton_dist": td_mod,
        "triton_dist.language": td_lang,
        "triton_dist.language.extra": td_extra,
        "triton_dist.language.extra.language_extra": td_lang_extra,
        "triton_dist.utils": td_utils,
        "triton_dist.kernels": td_kernels,
        "triton_dist.kernels.nvidia": td_nvidia,
        "triton_dist.kernels.nvidia.common_ops": common_ops,
        "triton_dist.kernels.nvidia.moe_utils": td_moe_utils,
    }
    pins = {
        "TD_UTILS_SHA256": sha256(utils_file.read_bytes()).hexdigest(),
        "TD_COMMON_OPS_SHA256": sha256(common_file.read_bytes()).hexdigest(),
    }
    return modules, pins


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _pack_int32(vals):
    return Tensor("int32", (len(vals),), struct.pack(f"<{len(vals)}i", *vals))


def _make_valid_env():
    return {
        "nodes": 1,
        "python": "3.11.9",
        "cuda": "12.6",
        "driver": "550.90.07",
        "gpus": [
            {"index": 0, "name": "NVIDIA H800 80GB HBM3", "sm": 90},
            {"index": 1, "name": "NVIDIA H800 80GB HBM3", "sm": 90},
        ],
        "versions": {
            "torch": "2.6.0",
            "triton": "3.3.0",
            "triton_dist": "0.1.0+git7908e4ea",
            "nvshmem_library": "3.6.5",
            "nvshmem_bindings": "0.1.0",
        },
        "env": "triton-dist",
        "triton_dist": True,
    }


def _build_synthetic_bundle(
    bundle_dir,
    batch,
    *,
    overrides=None,
    status_overrides=None,
    a8_ok=True,
    request_commit=COMMIT,
    env_override=None,
    env_mismatch=None,
):
    """Build a complete protocol-1 result bundle for `moe-reduce-002`."""
    overrides = overrides or {}
    status_overrides = status_overrides or {}
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _write_json(bundle_dir / "env.json", env_override if env_override is not None else _make_valid_env())

    manifest = {
        "batch_id": batch["batch_id"],
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "env_mismatch": list(env_mismatch) if env_mismatch is not None else [],
        "limits_exceeded": [],
        "tests": {},
    }

    for test in batch["tests"]:
        tid = test["id"]
        tdir = bundle_dir / tid
        status = status_overrides.get(tid, "ok")

        if status == "skipped_env":
            meta = {"status": "skipped_env", "reasons": ["no visible H800 sm_90 GPUs"]}
            _write_json(tdir / "meta.json", meta)
            manifest["tests"][tid] = "skipped_env"
            continue

        if status != "ok":
            plat = platform_record(test)
            if status == "runtime_error":
                plat["nvshmem_transport"] = [None]
            meta = {
                "status": status,
                "ranks": test["ranks"],
                "launcher": test["launcher"],
                "repeats": test["repeats"],
                "inputs": {
                    spec["name"]: {
                        "expected_sha256": spec["sha256"],
                        "sha256": spec["sha256"],
                        "match": True,
                    }
                    for spec in test["inputs"]
                },
                "runs": [{"status": status, "exit_code": 1, "rank_status": [status] * test["ranks"]}],
                "distinct": {},
                "platform": plat,
                "wall_time_s": 0.2,
            }
            _write_json(tdir / "meta.json", meta)
            manifest["tests"][tid] = status
            continue

        refs = judge.reference_outputs(test)
        runs = []
        distinct = {}
        for rep in range(test["repeats"]):
            outputs_map = {}
            for r in range(test["ranks"]):
                lm_vals = [r, test["ranks"], 3, 3, 1, 1, 1, judge.EXPECT_USE_COOP, judge.EXPECT_GRID_X, 1]
                lm_tensor = _pack_int32(lm_vals)
                red_tensor = refs[r]

                if (tid, rep, r, "launch_mode") in overrides:
                    lm_tensor = overrides[(tid, rep, r, "launch_mode")]
                if (tid, rep, r, "reduced") in overrides:
                    red_tensor = overrides[(tid, rep, r, "reduced")]

                for name, tensor in (("launch_mode", lm_tensor), ("reduced", red_tensor)):
                    key = f"rank{r}/{name}"
                    digest = tensor.sha256()
                    out_path = tdir / "out" / key / f"{digest}.tensor"
                    if not out_path.exists():
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        tensorfile.write(out_path, tensor)
                    outputs_map[key] = digest
                    distinct.setdefault(key, {})
                    distinct[key][digest] = distinct[key].get(digest, 0) + 1

            runs.append({
                "status": "ok",
                "exit_code": 0,
                "rank_status": ["ok"] * test["ranks"],
                "outputs": outputs_map,
                "wall_time_s": 0.5,
            })

        plat = platform_record(test)
        if not a8_ok:
            plat["cudaDevP2PAttrNativeAtomicSupported"]["0->1"] = False

        meta = {
            "status": "ok",
            "ranks": test["ranks"],
            "launcher": test["launcher"],
            "repeats": test["repeats"],
            "inputs": {
                spec["name"]: {
                    "expected_sha256": spec["sha256"],
                    "sha256": spec["sha256"],
                    "match": True,
                }
                for spec in test["inputs"]
            },
            "runs": runs,
            "distinct": distinct,
            "platform": plat,
            "wall_time_s": 1.5,
        }
        _write_json(tdir / "meta.json", meta)
        manifest["tests"][tid] = "ok"

    _write_json(bundle_dir / "manifest.json", manifest)
    (bundle_dir / "DONE").write_text("")
    return bundle_dir


def _decoded_inputs_as_fake_tensors(test):
    """Build `_FakeTensor` inputs matching `gpurun`'s generated tensors for `test`."""
    out = {}
    for spec in test["inputs"]:
        tensor = gen_inputs.generate(spec["dtype"], spec["shape"], spec["gen"])
        vals, _ = interp_compare.decode(tensor)
        nested = _reshape_flat([int(v) for v in vals], tuple(spec["shape"]))
        out[spec["name"]] = _FakeTensor.from_nested(nested, dtype=spec["dtype"], name=spec["name"])
    return out


class BatchManifestAndPinTests(unittest.TestCase):
    def test_batch_json_matches_builder_and_passes_gpurun_load(self):
        on_disk = json.loads((HERE / "batch.json").read_text())
        rebuilt = judge.build_batch_spec()
        self.assertEqual(on_disk, rebuilt)

        loaded = gpurun_run.load_batch(HERE)
        self.assertEqual(loaded["batch_id"], "moe-reduce-002")
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["mode"], "dist")
        self.assertIsNone(loaded["supersedes"])
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual(
            [t["id"] for t in loaded["tests"]],
            [
                "d5/original/control_k64",
                "d5/original/ktail_k72",
                "d5/original/ktail_k65",
                "d5/fixed/control_k64",
                "d5/fixed/ktail_k72",
                "d5/fixed/ktail_k65",
            ],
        )

    def test_pinned_d5_repo_files_match_exact_sha256(self):
        self.assertEqual(harness.D5_ORIG_SHA256, judge.D5_ORIG_SHA256)
        self.assertEqual(harness.D5_FIXED_SHA256, judge.D5_FIXED_SHA256)
        harness.verify_pinned_file(harness.D5_ORIG_PATH, harness.D5_ORIG_SHA256, "D5 original")
        harness.verify_pinned_file(harness.D5_FIXED_PATH, harness.D5_FIXED_SHA256, "D5 fixed")
        # Also verify the vendored moe_utils body matches TD_MOE_UTILS_SHA256.
        moe_utils_body = (ROOT / "bench/dist/moe/moe_reduce_rs/moe_utils.py").read_bytes().split(b"\n", 3)[3]
        self.assertEqual(sha256(moe_utils_body).hexdigest(), harness.TD_MOE_UTILS_SHA256)

    def test_verify_pinned_module_positive_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod_file = Path(tmp) / "pinned_mod.py"
            mod_file.write_bytes(b"VALUE = 1\n")
            digest = sha256(mod_file.read_bytes()).hexdigest()

            mod = types.ModuleType("triton_dist.fake")
            mod.__file__ = str(mod_file)
            self.assertEqual(harness.verify_pinned_module(mod, digest, "fake"), digest)

            with self.assertRaisesRegex(ValueError, "differs from Triton-distributed 7908e4ea"):
                harness.verify_pinned_module(mod, "0" * 64, "fake")

            with self.assertRaisesRegex(TypeError, "is not a module"):
                harness.verify_pinned_module(lambda: None, digest, "shadowed")

            no_file = types.ModuleType("triton_dist.no_file")
            with self.assertRaisesRegex(ValueError, "has no __file__"):
                harness.verify_pinned_module(no_file, digest, "no_file")


class ExactInputAndReferenceTests(unittest.TestCase):
    def setUp(self):
        self.batch = gpurun_run.load_batch(HERE)
        self.by_id = {t["id"]: t for t in self.batch["tests"]}

    def test_exact_inputs_and_zero_filled_reference_for_k64_k72_k65(self):
        for tid, expected_k in (
            ("d5/fixed/control_k64", 64),
            ("d5/fixed/ktail_k72", 72),
            ("d5/fixed/ktail_k65", 65),
        ):
            with self.subTest(test_id=tid):
                test = self.by_id[tid]
                x_r, w_r, ce_r = judge.build_exact_logical_inputs(test)
                # Every element of x and w must be exact -1 or +1 (never 0).
                for r in range(2):
                    experts_seen = set()
                    for t in range(16):
                        for s in range(2):
                            experts_seen.add(ce_r[r][t][s])
                            row = x_r[r][t][s]
                            self.assertEqual(len(row), expected_k)
                            self.assertTrue(all(v in (-1, 1) for v in row))
                            self.assertEqual(row[8:48], [1] * 40)
                            self.assertEqual(row[48:64], [-1] * 16)
                    self.assertEqual(experts_seen, {0, 1, 2, 3})
                    for e in range(4):
                        self.assertEqual(len(w_r[r][e]), expected_k)
                        for k in range(expected_k):
                            self.assertTrue(all(v in (-1, 1) for v in w_r[r][e][k]))
                            if 8 <= k < 64:
                                self.assertEqual(w_r[r][e][k], [1] * 8)

                refs = judge.reference_outputs(test)
                self.assertEqual(refs[0].shape, (32, 512))
                self.assertEqual(refs[0].data, refs[1].data)
                vals, _ = interp_compare.decode(refs[0])
                # All values must be exact integers in [32, 160] (non-constant across outputs).
                self.assertTrue(all(v == int(v) and 32 <= v <= 160 for v in vals))
                self.assertGreater(len(set(vals)), 4)

    def test_nonzero_ktail_leakage_leaves_k64_invariant_and_shifts_k72_and_k65(self):
        # K = 64 has 0 masked-off K-tail lanes -> invariant to any tail fill.
        ctrl = self.by_id["d5/fixed/control_k64"]
        ctrl_zero = judge.compute_d5_reference(ctrl)
        ctrl_fill = judge.compute_d5_reference(ctrl, tail_a_fill=1, tail_b_fill=1)
        ctrl_reuse = judge.compute_d5_reference(ctrl, reuse_k0_tail=True)
        self.assertEqual(ctrl_zero[0].data, ctrl_fill[0].data)
        self.assertEqual(ctrl_zero[0].data, ctrl_reuse[0].data)

        # K = 72 has 56 masked-off K-tail lanes (lanes 8..63):
        # reusing k=0 lanes 8..63 adds (+40 - 16) = +24 per slot -> +96 in final output!
        t72 = self.by_id["d5/fixed/ktail_k72"]
        ref72_zero = judge.compute_d5_reference(t72)
        ref72_reuse = judge.compute_d5_reference(t72, reuse_k0_tail=True)
        self.assertNotEqual(ref72_zero[0].data, ref72_reuse[0].data)
        v0, _ = interp_compare.decode(ref72_zero[0])
        v1, _ = interp_compare.decode(ref72_reuse[0])
        diffs72 = [b - a for a, b in zip(v0, v1)]
        self.assertEqual(set(diffs72), {96.0})

        # K = 65 has 63 masked-off K-tail lanes (lanes 1..63):
        # reusing k=0 lanes 1..63 adds >= +17 per slot -> >= +68 in final output!
        t65 = self.by_id["d5/fixed/ktail_k65"]
        ref65_zero = judge.compute_d5_reference(t65)
        ref65_reuse = judge.compute_d5_reference(t65, reuse_k0_tail=True)
        self.assertNotEqual(ref65_zero[0].data, ref65_reuse[0].data)
        u0, _ = interp_compare.decode(ref65_zero[0])
        u1, _ = interp_compare.decode(ref65_reuse[0])
        diffs65 = [b - a for a, b in zip(u0, u1)]
        self.assertTrue(all(68.0 <= d <= 124.0 for d in diffs65))

    def test_harness_expand_exact_inputs_matches_judge_reference_builder(self):
        """Cross-check `harness._expand_exact_inputs` against `judge.build_exact_logical_inputs`."""
        with tempfile.TemporaryDirectory() as tmp:
            mods, _pins = _make_fake_runtime(tmp, [])
            fake_torch = mods["torch"]
            for tid in ("d5/fixed/control_k64", "d5/fixed/ktail_k72", "d5/fixed/ktail_k65"):
                test = self.by_id[tid]
                geom = harness._validate_geometry(test["launch"])
                fake_inputs = _decoded_inputs_as_fake_tensors(test)
                x_r, w_r, ce_r = judge.build_exact_logical_inputs(test)
                for rank in (0, 1):
                    x_t, w_t, ce_t, ew_t = harness._expand_exact_inputs(fake_torch, rank, fake_inputs, geom)
                    self.assertEqual(x_t.shape, (64, geom["K"]))
                    self.assertEqual(w_t.shape, (4, geom["K"], 512))
                    self.assertEqual(ce_t.shape, (32, 2))
                    self.assertEqual(ew_t.shape, (64,))
                    self.assertEqual(ew_t.data, [1.0] * 64)

                    # Spot-check every logical token & column expansion against pure-Python reference.
                    for t_log in range(16):
                        for rep in range(2):
                            tok = t_log * 2 + rep
                            self.assertEqual(ce_t.data[tok], ce_r[rank][t_log])
                            for s in range(2):
                                row_idx = tok * 2 + s
                                self.assertEqual(x_t.data[row_idx], [float(v) for v in x_r[rank][t_log][s]])
                    for e in range(4):
                        for k in range(geom["K"]):
                            expected_cols = [float(v) for v in w_r[rank][e][k] for _ in range(64)]
                            self.assertEqual(w_t.data[e][k], expected_cols)


class HarnessExecutionAndPinGuardTests(unittest.TestCase):
    def setUp(self):
        self.batch = gpurun_run.load_batch(HERE)
        self.by_id = {t["id"]: t for t in self.batch["tests"]}

    def test_run_d5_original_and_fixed_across_k64_k72_k65(self):
        for tid in (
            "d5/original/control_k64",
            "d5/original/ktail_k72",
            "d5/fixed/control_k64",
            "d5/fixed/ktail_k72",
            "d5/fixed/ktail_k65",
        ):
            with self.subTest(test_id=tid), tempfile.TemporaryDirectory() as tmp:
                test = self.by_id[tid]
                event_log = []
                mods, pins = _make_fake_runtime(tmp, event_log)
                fake_inputs = _decoded_inputs_as_fake_tensors(test)
                outputs = {
                    "launch_mode": _FakeTensor((10,), "int32", [0] * 10, log=event_log, name="launch_mode"),
                    "reduced": _FakeTensor((32, 512), "bf16", [[0.0] * 512 for _ in range(32)], log=event_log, name="reduced"),
                }
                env = {"RANK": "0", "WORLD_SIZE": "2", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "2"}
                with mock.patch.dict(sys.modules, mods), \
                        mock.patch.dict(os.environ, env), \
                        mock.patch.object(harness, "TD_UTILS_SHA256", pins["TD_UTILS_SHA256"]), \
                        mock.patch.object(harness, "TD_COMMON_OPS_SHA256", pins["TD_COMMON_OPS_SHA256"]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    harness.run(0, 2, fake_inputs, outputs, test["launch"])
                self.assertEqual(outputs["launch_mode"].data, [0, 2, 3, 3, 1, 1, 1, 1, 32, 1])
                self.assertIn("finalize_distributed", event_log)

    def test_tampered_installed_modules_or_d5_files_refused_before_distributed_init(self):
        test = self.by_id["d5/fixed/ktail_k72"]
        env = {"RANK": "0", "WORLD_SIZE": "2", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "2"}
        outputs = {
            "launch_mode": _FakeTensor((10,), "int32"),
            "reduced": _FakeTensor((32, 512), "bf16"),
        }

        for target in ("utils", "common_ops", "moe_utils", "d5_fixed"):
            with self.subTest(tampered=target), tempfile.TemporaryDirectory() as tmp:
                event_log = []
                mods, pins = _make_fake_runtime(tmp, event_log)
                mods["triton_dist.utils"].initialize_distributed = mock.Mock(
                    side_effect=AssertionError("entered initialize_distributed despite SHA-256 mismatch")
                )

                utils_pin = pins["TD_UTILS_SHA256"]
                common_pin = pins["TD_COMMON_OPS_SHA256"]
                moe_pin = harness.TD_MOE_UTILS_SHA256
                d5_path = harness.D5_FIXED_PATH
                if target == "utils":
                    utils_pin = "0" * 64
                    pattern = r"triton_dist/utils\.py differs"
                elif target == "common_ops":
                    common_pin = "0" * 64
                    pattern = r"triton_dist/kernels/nvidia/common_ops\.py differs"
                elif target == "moe_utils":
                    moe_pin = "0" * 64
                    pattern = r"triton_dist/kernels/nvidia/moe_utils\.py differs"
                else:
                    tampered = Path(tmp) / "moe_reduce_ar_fixed.py"
                    tampered.write_bytes(b"# tampered d5\n")
                    d5_path = tampered
                    pattern = r"D5 repaired moe_reduce_ar_fixed\.py SHA-256 mismatch"

                with mock.patch.dict(sys.modules, mods), \
                        mock.patch.dict(os.environ, env), \
                        mock.patch.object(harness, "TD_UTILS_SHA256", utils_pin), \
                        mock.patch.object(harness, "TD_COMMON_OPS_SHA256", common_pin), \
                        mock.patch.object(harness, "TD_MOE_UTILS_SHA256", moe_pin), \
                        mock.patch.object(harness, "D5_FIXED_PATH", d5_path), \
                        contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, pattern):
                        harness.run(0, 2, {}, outputs, test["launch"])
                mods["triton_dist.utils"].initialize_distributed.assert_not_called()


class JudgeVerdictTests(unittest.TestCase):
    def setUp(self):
        self.batch = gpurun_run.load_batch(HERE)
        self.by_id = {t["id"]: t for t in self.batch["tests"]}

    def test_observed_consistent_when_all_controls_and_ktails_match_zero_filled_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(Path(tmp) / "bundle", self.batch)
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["verdict"], "observed_consistent")
            self.assertEqual(report["variants"]["D5/original"]["verdict"], "observed_consistent")
            self.assertEqual(report["variants"]["D5/fixed"]["verdict"], "observed_consistent")
            for entry in report["tests"]:
                self.assertEqual(entry["observation"], "observed_consistent")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bdir), "--request-commit", COMMIT])
            self.assertEqual(rc, 0)
            self.assertIn("`observed_consistent`", buf.getvalue())

    def test_observed_inconsistent_when_ktail_leaks_and_control_passes(self):
        t72 = self.by_id["d5/fixed/ktail_k72"]
        leaked = judge.compute_d5_reference(t72, reuse_k0_tail=True)[0]
        overrides = {
            ("d5/fixed/ktail_k72", rep, r, "reduced"): leaked
            for rep in range(3)
            for r in range(2)
        }
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(Path(tmp) / "bundle", self.batch, overrides=overrides)
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["verdict"], "observed_inconsistent")
            self.assertEqual(report["variants"]["D5/fixed"]["verdict"], "observed_inconsistent")
            self.assertEqual(report["variants"]["D5/original"]["verdict"], "observed_consistent")

            t_rep = next(e for e in report["tests"] if e["id"] == "d5/fixed/ktail_k72")
            self.assertEqual(t_rep["observation"], "observed_inconsistent")
            self.assertIn("ktail_value_diff", t_rep["classes"])
            obs0 = t_rep["outputs"]["rank0/reduced"]["observed"][0]["detail"]
            self.assertEqual(obs0["diff_elements"], 32 * 512)
            self.assertEqual(obs0["max_abs_diff"], 96.0)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bdir), "--request-commit", COMMIT, "--json"])
            self.assertEqual(rc, 1)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["verdict"], "observed_inconsistent")

    def test_observed_inconsistent_on_flaky_ktail_repeats(self):
        t65 = self.by_id["d5/original/ktail_k65"]
        leaked = judge.compute_d5_reference(t65, reuse_k0_tail=True)[0]
        # Only repeat 1 on rank 0 leaks -> flaky + value diff -> observed_inconsistent.
        overrides = {("d5/original/ktail_k65", 1, 0, "reduced"): leaked}
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(Path(tmp) / "bundle", self.batch, overrides=overrides)
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["verdict"], "observed_inconsistent")
            self.assertEqual(report["variants"]["D5/original"]["verdict"], "observed_inconsistent")
            t_rep = next(e for e in report["tests"] if e["id"] == "d5/original/ktail_k65")
            self.assertIn("flaky", t_rep["classes"])

    def test_unavailable_when_gpu_skipped_env(self):
        status_overrides = {t["id"]: "skipped_env" for t in self.batch["tests"]}
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                status_overrides=status_overrides,
                env_mismatch=["no visible GPUs"],
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["verdict"], "unavailable")
            self.assertEqual(report["variants"]["D5/original"]["verdict"], "unavailable")
            self.assertEqual(report["variants"]["D5/fixed"]["verdict"], "unavailable")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bdir), "--request-commit", COMMIT])
            self.assertEqual(rc, 1)

    def test_unavailable_when_control_k64_fails_even_if_ktail_differs(self):
        # Perturb control_k64 on BOTH variants and ktail_k72 on fixed -> control failed => unavailable!
        ctrl_orig = judge.reference_outputs(self.by_id["d5/original/control_k64"])[0]
        ctrl_bad_bytes = bytearray(ctrl_orig.data)
        ctrl_bad_bytes[0:2] = gen_inputs.encode_float("bf16", 1.0)
        ctrl_bad = Tensor("bf16", ctrl_orig.shape, bytes(ctrl_bad_bytes))
        leaked = judge.compute_d5_reference(self.by_id["d5/fixed/ktail_k72"], reuse_k0_tail=True)[0]

        overrides = {}
        for rep in range(3):
            for r in range(2):
                overrides[("d5/original/control_k64", rep, r, "reduced")] = ctrl_bad
                overrides[("d5/fixed/control_k64", rep, r, "reduced")] = ctrl_bad
                overrides[("d5/fixed/ktail_k72", rep, r, "reduced")] = leaked

        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(Path(tmp) / "bundle", self.batch, overrides=overrides)
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["variants"]["D5/original"]["verdict"], "unavailable")
            self.assertEqual(report["variants"]["D5/fixed"]["verdict"], "unavailable")
            self.assertEqual(report["verdict"], "unavailable")

    def test_unavailable_on_runtime_error_launch_mode_a8_or_sentinel(self):
        # 1. A8 P2P native atomic unsupported -> unavailable.
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(Path(tmp) / "bundle", self.batch, a8_ok=False)
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["verdict"], "unavailable")
            self.assertIn("platform_a8", report["tests"][0]["classes"])

        # 2. Bad launch_mode (grid_x=16 instead of 32) on control -> unavailable.
        bad_lm = _pack_int32([0, 2, 3, 3, 1, 1, 1, 1, 16, 1])
        overrides = {("d5/fixed/control_k64", 0, 0, "launch_mode"): bad_lm}
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(Path(tmp) / "bundle", self.batch, overrides=overrides)
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["variants"]["D5/fixed"]["verdict"], "unavailable")
            self.assertEqual(report["verdict"], "unavailable")

        # 3. Unfilled sentinel in reduced -> unavailable.
        sent = tensorfile.filled("bf16", (32, 512), "0x7fcd")
        overrides = {("d5/fixed/ktail_k72", 0, 0, "reduced"): sent}
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(Path(tmp) / "bundle", self.batch, overrides=overrides)
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["variants"]["D5/fixed"]["verdict"], "unavailable")
            self.assertEqual(report["verdict"], "unavailable")

        # 4. Runtime error on ktail_k65 with no inconsistency -> unavailable.
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(
                Path(tmp) / "bundle",
                self.batch,
                status_overrides={"d5/fixed/ktail_k65": "runtime_error"},
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=COMMIT)
            self.assertEqual(report["variants"]["D5/fixed"]["verdict"], "unavailable")
            self.assertEqual(report["verdict"], "unavailable")

    def test_bundle_errors_return_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _build_synthetic_bundle(Path(tmp) / "bundle", self.batch)
            # Wrong request commit -> exit 2.
            with contextlib.redirect_stderr(io.StringIO()):
                rc = judge.main([str(bdir), "--request-commit", "a" * 40])
            self.assertEqual(rc, 2)

            # Missing DONE -> exit 2.
            (bdir / "DONE").unlink()
            with contextlib.redirect_stderr(io.StringIO()):
                rc = judge.main([str(bdir), "--request-commit", COMMIT])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
