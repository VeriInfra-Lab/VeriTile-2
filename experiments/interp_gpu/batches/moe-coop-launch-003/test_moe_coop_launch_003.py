#!/usr/bin/env python3
"""CPU self-tests for batch `moe-coop-launch-003` (batch schema, pins, harness, judge).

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

BATCH_DIR = Path(__file__).resolve().parent
ROOT = BATCH_DIR.parents[3]
SCRIPTS = ROOT / "scripts"
for p in (str(SCRIPTS), str(ROOT), str(BATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

_ITEMSIZE = {"int32": 4, "int64": 8, "fp16": 2, "bf16": 2}


def _prod(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


class _FakeTensor:
    """Minimal flat-storage stand-in for a torch.Tensor on CPU unit tests."""

    def __init__(self, buf, shape, dtype, device="cuda:0", offset=0):
        self._buf = buf
        self._offset = int(offset)
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = str(device).startswith("cuda")
        self.itemsize = _ITEMSIZE.get(dtype, 4)

    @classmethod
    def zeros(cls, shape, dtype, device="cuda:0"):
        shape = tuple(int(d) for d in shape)
        fill = 0 if dtype in ("int32", "int64") else 0.0
        return cls([fill] * _prod(shape), shape, dtype, device=device)

    @classmethod
    def from_list(cls, vals, dtype, device="cuda:0"):
        vals = list(vals)
        return cls(vals, (len(vals),), dtype, device=device)

    def dim(self):
        return len(self.shape)

    def numel(self):
        return _prod(self.shape)

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def flatten(self):
        return _FakeTensor(self._buf, (self.numel(),), self.dtype, self.device, self._offset)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if shape == (-1,):
            return self.flatten()
        return _FakeTensor(self._buf, shape, self.dtype, self.device, self._offset)

    def to(self, dtype):
        conv = int if dtype in ("int32", "int64") else float
        vals = [conv(v) for v in self._flat_values()]
        return _FakeTensor(vals, self.shape, dtype, self.device, 0)

    def unsqueeze(self, axis):
        if axis != 1 or len(self.shape) != 1:
            raise NotImplementedError("only unsqueeze(1) on 1D fake tensor is supported")
        return _FakeTensor(self._buf, (self.shape[0], 1), self.dtype, self.device, self._offset)

    def expand(self, nrows, ncols):
        if self.shape != (nrows, 1):
            raise NotImplementedError("only (nrows, 1) -> (nrows, ncols) expand is supported")
        rows = self._flat_values()
        out = []
        for v in rows:
            out.extend([v] * ncols)
        return _FakeTensor(out, (nrows, ncols), self.dtype, self.device, 0)

    def zero_(self):
        fill = 0 if self.dtype in ("int32", "int64") else 0.0
        for i in range(self.numel()):
            self._buf[self._offset + i] = fill
        return self

    def fill_(self, val):
        for i in range(self.numel()):
            self._buf[self._offset + i] = val
        return self

    def copy_(self, other):
        vals = other._flat_values()
        if len(vals) != self.numel():
            raise ValueError(f"copy_ length mismatch: {len(vals)} != {self.numel()}")
        for i, v in enumerate(vals):
            self._buf[self._offset + i] = v
        return self

    def _flat_values(self):
        return self._buf[self._offset:self._offset + self.numel()]

    def to_rows(self):
        if len(self.shape) == 1:
            return list(self._flat_values())
        nrows, ncols = self.shape
        flat = self._flat_values()
        return [flat[r * ncols:(r + 1) * ncols] for r in range(nrows)]

    def __getitem__(self, key):
        if len(self.shape) == 1:
            n = self.shape[0]
            if isinstance(key, slice):
                start, stop, step = key.indices(n)
                if step != 1:
                    raise NotImplementedError("strided slices not supported")
                return _FakeTensor(self._buf, (stop - start,), self.dtype, self.device, self._offset + start)
            idx = key if key >= 0 else n + key
            return self._buf[self._offset + idx]
        if len(self.shape) == 2 and isinstance(key, tuple) and isinstance(key[0], slice) and key[1] == slice(None):
            nrows, ncols = self.shape
            start, stop, step = key[0].indices(nrows)
            if step != 1:
                raise NotImplementedError("strided row slices not supported")
            return _FakeTensor(
                self._buf,
                (stop - start, ncols),
                self.dtype,
                self.device,
                self._offset + start * ncols,
            )
        raise NotImplementedError(f"unsupported fake tensor indexing: {key!r} on shape {self.shape}")


def _make_fake_torch():
    mod = types.ModuleType("torch")
    mod.Tensor = _FakeTensor
    mod.dtype = str
    mod.int32 = "int32"
    mod.int64 = "int64"
    mod.float16 = "fp16"
    mod.bfloat16 = "bf16"
    mod.cuda = types.SimpleNamespace(
        synchronize=lambda: None,
        current_stream=lambda: object(),
        Stream=object,
        streams=types.SimpleNamespace(Stream=object),
    )
    mod.arange = lambda start, end, dtype=None, device="cuda:0": _FakeTensor.from_list(
        range(start, end), dtype, device=device
    )
    mod.full = lambda shape, fill, dtype=None, device="cuda:0": _FakeTensor(
        [fill] * _prod(shape), shape, dtype, device=device
    )
    mod.empty = lambda shape, dtype=None, device="cuda:0", pin_memory=False: _FakeTensor.zeros(
        shape, dtype, device=device
    )
    mod.zeros = lambda shape, dtype=None, device="cuda:0", pin_memory=False: _FakeTensor.zeros(
        shape, dtype, device=device
    )
    mod.tensor = lambda vals, dtype=None, device="cuda:0": _FakeTensor.from_list(vals, dtype, device=device)
    return mod


class _FakeKernel:
    """Stub for `@triton.jit` / `@triton_dist.jit` kernels that executes a CPU callback."""

    def __init__(self, fn, compiled_coop, on_launch):
        self.fn = fn
        self.compiled_coop = compiled_coop
        self.on_launch = on_launch

    def __getitem__(self, grid):
        def call(*args, **kwargs):
            self.on_launch(self.fn.__name__, grid, args, kwargs)
            return types.SimpleNamespace(metadata=types.SimpleNamespace(launch_cooperative_grid=self.compiled_coop))

        return call


def _write_pack_bf16(rows):
    words = []
    for row in rows:
        for val in row:
            bits = struct.unpack("<I", struct.pack("<f", float(val)))[0] >> 16
            words.append(bits)
    return tensorfile.Tensor("bf16", [len(rows), len(rows[0])], struct.pack(f"<{len(words)}H", *words))


def _write_pack_fp16(rows):
    words = []
    for row in rows:
        for val in row:
            bits = struct.unpack("<H", struct.pack("<e", float(val)))[0]
            words.append(bits)
    return tensorfile.Tensor("fp16", [len(rows), len(rows[0])], struct.pack(f"<{len(words)}H", *words))


def _write_pack_int32(vals):
    return tensorfile.Tensor("int32", [len(vals)], struct.pack(f"<{len(vals)}i", *vals))


def _write_pack_int64(vals):
    return tensorfile.Tensor("int64", [len(vals)], struct.pack(f"<{len(vals)}q", *vals))


def _write_tensor_blob(test_dir, rank, name, tensor):
    out_dir = test_dir / "out" / f"rank{rank}" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "tmp.tensor"
    tensorfile.write(tmp, tensor)
    digest = sha256(tmp.read_bytes()).hexdigest()
    final = out_dir / f"{digest}.tensor"
    tmp.replace(final)
    return digest


def _make_synthetic_bundle(
    root,
    *,
    d2_lm_override=None,
    d6_lm_override=None,
    omit_done=False,
    bad_exchanged=False,
    bad_copied=False,
    bad_barrier=False,
    atomic_override=None,
    drop_platform_for=(),
):
    bundle = Path(root)
    bundle.mkdir(parents=True, exist_ok=True)
    batch = json.loads((BATCH_DIR / "batch.json").read_text())
    (bundle / "manifest.json").write_text(json.dumps({"batch_id": batch["batch_id"], "protocol": 1}))
    (bundle / "env.json").write_text(json.dumps({"gpus": [{"sm": 90}, {"sm": 90}]}))
    if not omit_done:
        (bundle / "DONE").write_text("ok\n")

    for test in batch["tests"]:
        tid = test["id"]
        tdir = bundle / tid
        tdir.mkdir(parents=True, exist_ok=True)
        runs = []
        for _ in range(test["repeats"]):
            outputs = {}
            for r in range(test["ranks"]):
                if tid == "d2_v1/coop_launch":
                    lm = [r, 2, 3, 7, 1, 1, 1, -1, 2, 1]
                    if d2_lm_override is not None:
                        lm = list(d2_lm_override(r, lm))
                    outputs[f"rank{r}/launch_mode"] = _write_tensor_blob(tdir, r, "launch_mode", _write_pack_int32(lm))
                    exp_ex = judge.expected_d2_exchanged(r, 2, 2, 2, 64)
                    if bad_exchanged and r == 0:
                        exp_ex[0][0] = -1.0
                    outputs[f"rank{r}/exchanged"] = _write_tensor_blob(tdir, r, "exchanged", _write_pack_bf16(exp_ex))
                else:
                    lm = [r, 2, 3, 7, 1, 1, 1, 1, 16, 1]
                    if d6_lm_override is not None:
                        lm = list(d6_lm_override(r, lm))
                    outputs[f"rank{r}/launch_mode"] = _write_tensor_blob(tdir, r, "launch_mode", _write_pack_int32(lm))
                    exp_cp = judge.expected_d6_copied(r, 8, 64)
                    if bad_copied and r == 1:
                        exp_cp[0][0] = -1.0
                    outputs[f"rank{r}/copied"] = _write_tensor_blob(tdir, r, "copied", _write_pack_fp16(exp_cp))
                    bar = judge.expected_d6_barrier(r, 2)
                    if bad_barrier and r == 1:
                        bar = [0, 0]
                    outputs[f"rank{r}/barrier"] = _write_tensor_blob(tdir, r, "barrier", _write_pack_int64(bar))
            runs.append({"status": "ok", "rank_status": ["ok", "ok"], "outputs": outputs})
        meta = {
            "status": "ok",
            "ranks": test["ranks"],
            "launcher": test["launcher"],
            "runs": runs,
        }
        if tid not in drop_platform_for:
            platform = platform_record(test)
            if atomic_override is not None:
                platform["cudaDevP2PAttrNativeAtomicSupported"] = dict(atomic_override)
            meta["platform"] = platform
        (tdir / "meta.json").write_text(json.dumps(meta))
    return bundle


def _build_stub_packages(tmp_path, triton_version, rank, ranks, on_launch):
    stub_files = {}
    for name in ("utils.py", "common_ops.py"):
        p = tmp_path / name
        p.write_text(f"# stub {name}\n")
        stub_files[name] = (p, sha256(p.read_bytes()).hexdigest())

    major, minor = harness.parse_version_major_minor(triton_version)
    coop_ok = (major, minor) >= (3, 3)

    def make_jit(fn=None, **kw):
        if fn is None:
            return lambda inner: _FakeKernel(inner, coop_ok, on_launch)
        return _FakeKernel(fn, coop_ok, on_launch)

    fake_torch = _make_fake_torch()
    fake_triton = types.ModuleType("triton")
    fake_triton.__version__ = triton_version
    fake_triton.jit = make_jit
    fake_triton.cdiv = lambda a, b: (a + b - 1) // b
    fake_tl = types.ModuleType("triton.language")
    fake_tl.constexpr = object

    td_root = types.ModuleType("triton_dist")
    td_root.jit = make_jit
    td_utils = types.ModuleType("triton_dist.utils")
    td_utils.__file__ = str(stub_files["utils.py"][0])
    td_utils.NVSHMEM_SIGNAL_DTYPE = "int64"
    td_utils.support_launch_cooperative_grid = lambda: coop_ok
    td_utils.launch_cooperative_grid_options = lambda: ({"launch_cooperative_grid": True} if coop_ok else {})
    td_utils.initialize_distributed = lambda: None
    td_utils.finalize_distributed = lambda: None
    td_utils.nvshmem_create_tensor = lambda shape, dtype: _FakeTensor.zeros(shape, dtype, device=f"cuda:{rank}")
    td_utils.nvshmem_create_tensors = lambda shape, dtype, _rank, local_ranks: [
        _FakeTensor.zeros(shape, dtype, device=f"cuda:{i}") for i in range(local_ranks)
    ]
    td_utils.nvshmem_free_tensor_sync = lambda _t: None
    td_utils.nvshmem_barrier_all_on_stream = lambda _s: None

    common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
    common_ops.__file__ = str(stub_files["common_ops.py"][0])
    common_ops.barrier_on_this_grid = lambda *a, **kw: None
    common_ops.barrier_all_intra_node_atomic_cas_block = lambda *a, **kw: None
    common_ops._set_signal_cuda = lambda *a, **kw: None
    common_ops.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()

    allgather_mod = types.ModuleType("triton_dist.kernels.nvidia.allgather")
    allgather_mod.AllGatherMethod = types.SimpleNamespace(Auto="auto")
    allgather_mod.cp_engine_producer_all_gather_inter_node = lambda *a, **kw: None
    allgather_mod.cp_engine_producer_all_gather_intra_node = lambda *a, **kw: None
    allgather_mod.get_auto_all_gather_method = lambda *a, **kw: "auto"

    swizzle_gemm_rs = types.ModuleType("triton_dist.kernels.nvidia.gemm_rs_threadblock_swizzle")
    swizzle_gemm_rs.warp_prefix_sum_kernel = lambda *a, **kw: None

    swizzle_ag_moe = types.ModuleType("triton_dist.kernels.nvidia.threadblock_swizzle_ag_moe_triton")
    swizzle_ag_moe.threadblock_swizzle_ag_moe_kernel = lambda *a, **kw: None

    td_lang = types.ModuleType("triton_dist.language")
    td_lang_extra = types.ModuleType("triton_dist.language.extra")
    td_lang_extra.libshmem_device = types.SimpleNamespace()
    td_lang_extra_mod = types.ModuleType("triton_dist.language.extra.language_extra")
    td_lang_extra_mod.__syncthreads = lambda: None
    td_cuda = types.ModuleType("triton_dist.language.extra.cuda")
    td_cuda_extra = types.ModuleType("triton_dist.language.extra.cuda.language_extra")
    for sym in ("__syncthreads", "ld", "st", "tid", "laneid", "__shfl_sync_i32", "membar"):
        setattr(td_cuda_extra, sym, lambda *a, **kw: None)

    td_tools = types.ModuleType("triton_dist.tools")
    td_profiler = types.ModuleType("triton_dist.tools.profiler")
    td_profiler.Profiler = types.SimpleNamespace()
    td_profiler.alloc_profiler_buffer = lambda max_num_profile_slots=1: _FakeTensor.zeros((1,), "int32")
    td_profiler.export_to_perfetto_trace = lambda *a, **kw: None

    pkgs = {
        "torch": fake_torch,
        "triton": fake_triton,
        "triton.language": fake_tl,
        "triton_dist": td_root,
        "triton_dist.utils": td_utils,
        "triton_dist.language": td_lang,
        "triton_dist.language.extra": td_lang_extra,
        "triton_dist.language.extra.language_extra": td_lang_extra_mod,
        "triton_dist.language.extra.cuda": td_cuda,
        "triton_dist.language.extra.cuda.language_extra": td_cuda_extra,
        "triton_dist.kernels": types.ModuleType("triton_dist.kernels"),
        "triton_dist.kernels.nvidia": types.ModuleType("triton_dist.kernels.nvidia"),
        "triton_dist.kernels.nvidia.common_ops": common_ops,
        "triton_dist.kernels.nvidia.allgather": allgather_mod,
        "triton_dist.kernels.nvidia.gemm_rs_threadblock_swizzle": swizzle_gemm_rs,
        "triton_dist.kernels.nvidia.threadblock_swizzle_ag_moe_triton": swizzle_ag_moe,
        "triton_dist.tools": td_tools,
        "triton_dist.tools.profiler": td_profiler,
    }
    return pkgs, stub_files


class BatchSchemaTests(unittest.TestCase):
    def test_batch_loads_under_gpurun(self):
        batch = gpurun_run.load_batch(BATCH_DIR)
        self.assertEqual(batch["protocol"], 1)
        self.assertEqual(batch["batch_id"], "moe-coop-launch-003")
        self.assertIsNone(batch["supersedes"])
        self.assertEqual(batch["mode"], "dist")
        self.assertEqual(batch["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual([t["id"] for t in batch["tests"]], ["d2_v1/coop_launch", "d6_copy_barrier/coop_launch"])
        notes_text = " ".join(batch["notes"]).lower()
        self.assertIn("launch selection only", notes_text)
        self.assertIn("residency", notes_text)
        self.assertIn("ordering meaning of the grid barrier", notes_text)
        for t in batch["tests"]:
            self.assertEqual(t["ranks"], 2)
            self.assertEqual(t["launcher"], "triton-dist")
            self.assertEqual(t["repeats"], 2)
            self.assertTrue(t["entry"].startswith("experiments/interp_gpu/batches/moe-coop-launch-003/"), t["entry"])
            fn = gpurun_run.load_entry(t["entry"], ROOT)
            self.assertTrue(callable(fn), t["entry"])


class PinVerificationTests(unittest.TestCase):
    def test_pinned_repaired_files_exist_and_match_sha256(self):
        d2_orig = ROOT / "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py"
        d6_orig = ROOT / "bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py"
        self.assertTrue(harness.D2_FIXED_PATH.is_file())
        self.assertTrue(harness.D6_FIXED_PATH.is_file())
        self.assertEqual(sha256(harness.D2_FIXED_PATH.read_bytes()).hexdigest(), harness.D2_FIXED_SHA256)
        self.assertEqual(sha256(harness.D6_FIXED_PATH.read_bytes()).hexdigest(), harness.D6_FIXED_SHA256)
        self.assertNotEqual(sha256(d2_orig.read_bytes()).hexdigest(), harness.D2_FIXED_SHA256)
        self.assertNotEqual(sha256(d6_orig.read_bytes()).hexdigest(), harness.D6_FIXED_SHA256)

    def test_sha256_mismatch_fails_before_executing_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / "tampered.py"
            tampered.write_text('raise AssertionError("tampered module must never execute")\n')
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                harness.verify_pinned_file(tampered, "0" * 64, "tampered.py")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                harness.load_pinned_module(tampered, "0" * 64, "test_tampered_mod", "tampered.py")

    def test_harness_rejects_mismatched_repaired_file_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            init_called = []
            pkgs, stub_files = _build_stub_packages(tmp_path, "3.7.1", 0, 2, lambda *_a: None)
            pkgs["triton_dist.utils"].initialize_distributed = lambda: init_called.append(True)
            with mock.patch.dict(sys.modules, pkgs), \
                 mock.patch.dict(os.environ, {"LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "2"}), \
                 mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                 mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]):
                with mock.patch.object(harness, "D2_FIXED_SHA256", "0" * 64):
                    outputs = {
                        "launch_mode": _FakeTensor.zeros((10,), "int32"),
                        "exchanged": _FakeTensor.zeros((8, 64), "bf16"),
                    }
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        harness.run_d2_v1(
                            0, 2, {}, outputs,
                            {"row": "D2", "ne": 2, "tokens_per_split": 2, "token_len": 64, "grid_size": 2, "major_align": 1},
                        )
                with mock.patch.object(harness, "D6_FIXED_SHA256", "0" * 64):
                    outputs = {
                        "launch_mode": _FakeTensor.zeros((10,), "int32"),
                        "copied": _FakeTensor.zeros((8, 64), "fp16"),
                        "barrier": _FakeTensor.zeros((2,), "int64"),
                    }
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        harness.run_d6_copy_barrier(0, 2, {}, outputs, {"row": "D6", "rows": 8, "K": 64})
            self.assertEqual(init_called, [])


class HarnessTests(unittest.TestCase):
    def _run_real_repaired_module(self, triton_version, target, rank=0):
        ranks = 2
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            launched = []

            def on_launch(kernel_name, grid, args, kwargs):
                launched.append((kernel_name, grid, kwargs))
                if kernel_name == "all_to_all_v_2d_kernel":
                    ne = kwargs["num_expert_per_rank"]
                    token_len = kwargs["token_stride"]
                    tokens_per_split = 2
                    nsplits = ranks * ne
                    out_splits = kwargs["out_splits_offsets"]
                    local_off = kwargs["local_split_offset"]
                    recv_data = kwargs["recv_data"]
                    for i in range(nsplits):
                        out_splits._buf[out_splits._offset + i] = tokens_per_split
                        local_off._buf[local_off._offset + i] = i * tokens_per_split
                    expected_rows = judge.expected_d2_exchanged(rank, ranks, ne, tokens_per_split, token_len)
                    flat = [val for row in expected_rows for val in row]
                    for idx, val in enumerate(flat):
                        recv_data._buf[recv_data._offset + idx] = val
                elif kernel_name == "_copy_and_reset_and_barrier_all_kernel":
                    local_data_ptr, out_data_ptr, _n, barrier_ptr, k_rank, num_ranks = args[:6]
                    out_data_ptr.copy_(local_data_ptr.flatten())
                    for j in range(num_ranks):
                        barrier_ptr._buf[barrier_ptr._offset + j] = 1 if j == k_rank else 0

            pkgs, stub_files = _build_stub_packages(tmp_path, triton_version, rank, ranks, on_launch)
            out_buf = io.StringIO()
            with mock.patch.dict(sys.modules, pkgs), \
                 mock.patch.dict(os.environ, {"LOCAL_RANK": str(rank), "LOCAL_WORLD_SIZE": str(ranks)}), \
                 mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                 mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                 contextlib.redirect_stdout(out_buf):
                if target == "d2":
                    outputs = {
                        "launch_mode": _FakeTensor.zeros((10,), "int32", device=f"cuda:{rank}"),
                        "exchanged": _FakeTensor.zeros((8, 64), "bf16", device=f"cuda:{rank}"),
                    }
                    harness.run_d2_v1(
                        rank, ranks, {}, outputs,
                        {"row": "D2", "ne": 2, "tokens_per_split": 2, "token_len": 64, "grid_size": 2, "major_align": 1},
                    )
                    self.assertEqual(
                        Path(sys.modules["moe_coop_launch_003_d2_fixed"].__file__).resolve(),
                        harness.D2_FIXED_PATH.resolve(),
                    )
                    return outputs, out_buf.getvalue(), launched
                outputs = {
                    "launch_mode": _FakeTensor.zeros((10,), "int32", device=f"cuda:{rank}"),
                    "copied": _FakeTensor.zeros((8, 64), "fp16", device=f"cuda:{rank}"),
                    "barrier": _FakeTensor.zeros((2,), "int64", device=f"cuda:{rank}"),
                }
                harness.run_d6_copy_barrier(rank, ranks, {}, outputs, {"row": "D6", "rows": 8, "K": 64})
                self.assertEqual(
                    Path(sys.modules["moe_coop_launch_003_d6_fixed"].__file__).resolve(),
                    harness.D6_FIXED_PATH.resolve(),
                )
                return outputs, out_buf.getvalue(), launched

    def test_d2_repaired_cooperative_and_fallback_versions(self):
        for rank in (0, 1):
            outputs, log_coop, launched = self._run_real_repaired_module("3.7.1", "d2", rank=rank)
            self.assertEqual(outputs["launch_mode"].to_rows(), [rank, 2, 3, 7, 1, 1, 1, -1, 2, 1])
            self.assertEqual(outputs["exchanged"].to_rows(), judge.expected_d2_exchanged(rank, 2, 2, 2, 64))
            self.assertIn(f"moe-coop-launch rank {rank}:", log_coop)
            self.assertEqual([item[0] for item in launched], ["all_to_all_v_2d_kernel"])
        outputs_fb, _, _ = self._run_real_repaired_module("3.2.0", "d2", rank=0)
        self.assertEqual(outputs_fb["launch_mode"].to_rows(), [0, 2, 3, 2, 0, 0, -1, -1, 2, 0])

    def test_d6_repaired_cooperative_and_fallback_versions(self):
        for rank in (0, 1):
            outputs, log_coop, launched = self._run_real_repaired_module("3.7.1", "d6", rank=rank)
            self.assertEqual(outputs["launch_mode"].to_rows(), [rank, 2, 3, 7, 1, 1, 1, 1, 16, 1])
            self.assertEqual(outputs["copied"].to_rows(), judge.expected_d6_copied(rank, 8, 64))
            self.assertEqual(outputs["barrier"].to_rows(), judge.expected_d6_barrier(rank, 2))
            self.assertIn(f"moe-coop-launch rank {rank}:", log_coop)
            self.assertEqual([item[0] for item in launched], ["_copy_and_reset_and_barrier_all_kernel"])
        outputs_fb, _, _ = self._run_real_repaired_module("3.2.0", "d6", rank=0)
        self.assertEqual(outputs_fb["launch_mode"].to_rows(), [0, 2, 3, 2, 0, 0, -1, 1, 16, 0])


class JudgeTests(unittest.TestCase):
    def test_passing_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp)
            ok, report = judge.judge_bundle(bundle)
            self.assertTrue(ok, report)
            self.assertEqual(report["batch_id"], "moe-coop-launch-003")

    def test_rejects_non_cooperative_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, d2_lm_override=lambda _r, lm: lm[:6] + [-1] + lm[7:])
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertTrue(any("launch_cooperative_grid=-1" in e for e in report["errors"]))

    def test_rejects_compiled_coop_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, d6_lm_override=lambda _r, lm: lm[:9] + [0])
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertTrue(any("metadata.launch_cooperative_grid is False" in e for e in report["errors"]))

    def test_rejects_d2_singleton_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, d2_lm_override=lambda _r, lm: lm[:8] + [1] + lm[9:])
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertTrue(any("grid_x=1 != 2" in e for e in report["errors"]))

    def test_rejects_closed_form_mismatches_and_missing_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, omit_done=True, bad_exchanged=True, bad_copied=True, bad_barrier=True)
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertTrue(any("DONE" in e for e in report["errors"]))
            self.assertTrue(any("exchanged tensor mismatch" in e for e in report["errors"]))
            self.assertTrue(any("copied tensor mismatch" in e for e in report["errors"]))
            self.assertTrue(any("barrier" in e for e in report["errors"]))

    def test_a8_decision_rule_d2_attribute_1_0_missing_and_d6_unaffected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, atomic_override={"0->1": False, "1->0": True})
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertFalse(report["tests"]["d2_v1/coop_launch"]["ok"])
            self.assertTrue(
                any("A8" in e and "0->1" in e and "reports 0" in e for e in report["tests"]["d2_v1/coop_launch"]["errors"])
            )
            self.assertTrue(report["tests"]["d6_copy_barrier/coop_launch"]["ok"])

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, atomic_override={"1->0": True})
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertFalse(report["tests"]["d2_v1/coop_launch"]["ok"])
            self.assertTrue(
                any("A8" in e and "0->1" in e and "missing" in e for e in report["tests"]["d2_v1/coop_launch"]["errors"])
            )

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, drop_platform_for=("d2_v1/coop_launch",))
            ok, report = judge.judge_bundle(bundle)
            self.assertFalse(ok)
            self.assertFalse(report["tests"]["d2_v1/coop_launch"]["ok"])
            self.assertTrue(
                any("A8" in e and "0->1" in e and "missing" in e for e in report["tests"]["d2_v1/coop_launch"]["errors"])
            )


if __name__ == "__main__":
    unittest.main()
