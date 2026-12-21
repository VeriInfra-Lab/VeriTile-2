#!/usr/bin/env python3
"""CPU-only self-tests for protocol-1 GPU batch `moe-a2a-004` (Issue #2498).

No GPU, torch, triton, or triton_dist installation required.
"""
import ast
from collections import Counter, defaultdict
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
for _p in (str(SCRIPTS), str(ROOT), str(BATCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from gpurun.platform_facts import test_cites_a8  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

SAMPLE_COMMIT = "a" * 40


class _FakeTensor:
    """Minimal CPU stand-in for torch.Tensor in harness unit tests."""

    def __init__(self, data, dtype, device="cuda:0"):
        self.data = data
        self.dtype = dtype
        self.device = device

    @property
    def shape(self):
        if not isinstance(self.data, list):
            return ()
        if not self.data or not isinstance(self.data[0], list):
            return (len(self.data),)
        if not self.data[0] or not isinstance(self.data[0][0], list):
            return (len(self.data), len(self.data[0]))
        return (len(self.data), len(self.data[0]), len(self.data[0][0]))

    def dim(self):
        return len(self.shape)

    def size(self, axis):
        return self.shape[axis]

    def numel(self):
        total = 1
        for d in self.shape:
            total *= d
        return total

    def to(self, dtype):
        return _FakeTensor(_deepcopy_list(self.data), dtype, self.device)

    def contiguous(self):
        return self

    def zero_(self):
        self.data = _zeros_like(self.data)
        return self

    def copy_(self, other):
        src = other.data if isinstance(other, _FakeTensor) else other
        if isinstance(self.data, list) and isinstance(src, list):
            self.data[:] = _deepcopy_list(src)
        else:
            self.data = src
        return self

    def item(self):
        return int(self.data)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return _FakeSliceView(self, key)
        val = self.data[key]
        if isinstance(val, list):
            return _FakeTensor(val, self.dtype, self.device)
        return val


class _FakeSliceView(_FakeTensor):
    """Writable top-level slice view backed by a parent `_FakeTensor`."""

    def __init__(self, parent, sl):
        self._parent = parent
        self._slice = sl
        super().__init__(parent.data[sl], parent.dtype, parent.device)

    def copy_(self, other):
        src = other.data if isinstance(other, _FakeTensor) else other
        self._parent.data[self._slice] = _deepcopy_list(src)
        self.data = self._parent.data[self._slice]
        return self


def _deepcopy_list(obj):
    if isinstance(obj, list):
        return [_deepcopy_list(x) for x in obj]
    return obj


def _zeros_like(obj):
    if isinstance(obj, list):
        return [_zeros_like(x) for x in obj]
    return 0


def _make_zeros(shape):
    if len(shape) == 1:
        return [0] * shape[0]
    return [_make_zeros(shape[1:]) for _ in range(shape[0])]


def _make_fake_torch(cur_device=0):
    mod = types.ModuleType("torch")
    mod.int8 = "int8"
    mod.int32 = "int32"
    mod.int64 = "int64"
    mod.bfloat16 = "bf16"
    mod.cuda = types.SimpleNamespace(
        synchronize=lambda: None,
        current_device=lambda: cur_device,
        current_stream=lambda: "stream0",
    )
    mod.tensor = lambda vals, dtype=None, device=None: _FakeTensor(
        _deepcopy_list(vals), dtype, device or f"cuda:{cur_device}"
    )
    mod.zeros = lambda shape, dtype=None, device=None: _FakeTensor(
        _make_zeros(tuple(shape)), dtype, device or f"cuda:{cur_device}"
    )
    mod.empty = lambda shape, dtype=None, device=None: _FakeTensor(
        _make_zeros(tuple(shape)), dtype, device or f"cuda:{cur_device}"
    )
    return mod


class _FakeKernel:
    def __init__(self, compiled_coop=True):
        self.compiled_coop = compiled_coop
        self.seen = []

    def __getitem__(self, grid):
        def call(*args, **kwargs):
            self.seen.append((grid, dict(kwargs)))
            return types.SimpleNamespace(
                metadata=types.SimpleNamespace(launch_cooperative_grid=self.compiled_coop)
            )
        return call


def _write_tensor_blob(test_dir, rank, name, tensor):
    out_dir = test_dir / "out" / f"rank{rank}" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = tensor.sha256()
    path = out_dir / f"{digest}.tensor"
    if not path.is_file():
        tensorfile.write(path, tensor)
    return digest


def _sample_env():
    return {
        "nodes": 1,
        "python": "3.11.9",
        "cuda": "12.6",
        "driver": "565.57.01",
        "gpus": [
            {"name": "NVIDIA H800 PCIe", "sm": 90, "memory_mb": 81559},
            {"name": "NVIDIA H800 PCIe", "sm": 90, "memory_mb": 81559},
        ],
        "versions": {
            "torch": "2.8.0+cu126",
            "triton": "3.7.1",
            "triton_dist": "3.7.1+git7908e4ea",
            "nvshmem_library": "3.6.5",
            "nvshmem_bindings": "0.3.0",
        },
        "env": "triton-dist",
    }


def _make_synthetic_bundle(
    root,
    *,
    omit_done=False,
    env_override=None,
    test_overrides=None,
    atomic_overrides=None,
    drop_platform_for=(),
    short_repeats_for=None,
    status_overrides=None,
    request_commit=SAMPLE_COMMIT,
):
    bundle = Path(root)
    bundle.mkdir(parents=True, exist_ok=True)
    batch = json.loads((BATCH_DIR / "batch.json").read_text())
    env_info = _sample_env()
    if env_override:
        env_info.update(env_override)
    (bundle / "env.json").write_text(json.dumps(env_info))

    manifest_tests = {}
    test_overrides = test_overrides or {}
    atomic_overrides = atomic_overrides or {}
    short_repeats_for = short_repeats_for or {}
    status_overrides = status_overrides or {}

    for test in batch["tests"]:
        tid = test["id"]
        tdir = bundle / tid
        tdir.mkdir(parents=True, exist_ok=True)

        forced_status = status_overrides.get(tid)
        if forced_status is not None:
            meta = {
                "status": forced_status,
                "ranks": test["ranks"],
                "launcher": test["launcher"],
                "repeats": test["repeats"],
                "runs": [],
            }
            if forced_status == "skipped_env":
                meta["reasons"] = ["missing GPU"]
            elif forced_status == "runtime_error":
                plat = platform_record({**test, "repeats": 1})
                plat["nvshmem_transport"] = [None]
                meta["platform"] = plat
                meta["runs"] = [{"status": "runtime_error", "exit_code": 1, "rank_status": ["runtime_error", "runtime_error"], "outputs": {}}]
            elif forced_status == "timeout":
                plat = platform_record({**test, "repeats": 1})
                meta["platform"] = plat
                meta["runs"] = [{"status": "timeout", "exit_code": None, "rank_status": [None, None], "outputs": {}}]
            (tdir / "meta.json").write_text(json.dumps(meta))
            manifest_tests[tid] = forced_status
            continue

        expected_per_rank = judge.expected_d2_outputs(test)
        req_repeats = test["repeats"]
        short_cfg = short_repeats_for.get(tid)
        if isinstance(short_cfg, int):
            len_runs = short_cfg
            meta_repeats = short_cfg
            fail_repeat = None
        elif isinstance(short_cfg, dict):
            len_runs = short_cfg.get("len_runs", req_repeats)
            meta_repeats = short_cfg.get("meta_repeats", req_repeats)
            fail_repeat = short_cfg.get("fail_repeat")
        else:
            len_runs = req_repeats
            meta_repeats = req_repeats
            fail_repeat = None

        runs = []
        distinct = defaultdict(Counter)
        for rep in range(len_runs):
            outputs = {}
            for r in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    if name == "launch_mode":
                        vals = [r, 2, 3, 7, 1, 1, 1, -1, int(test["launch"]["grid_size"]), 1]
                        tensor = judge._pack_int32(vals)
                    else:
                        tensor = expected_per_rank[r][name]
                    override_key = (tid, rep, r, name)
                    if override_key in test_overrides:
                        tensor = test_overrides[override_key]
                    digest = _write_tensor_blob(tdir, r, name, tensor)
                    key = f"rank{r}/{name}"
                    outputs[key] = digest
                    distinct[key][digest] += 1
            if fail_repeat is not None and rep == fail_repeat:
                runs.append({
                    "status": "runtime_error",
                    "exit_code": 1,
                    "rank_status": ["ok", "runtime_error"],
                    "outputs": outputs,
                })
            else:
                runs.append({
                    "status": "ok",
                    "exit_code": 0,
                    "rank_status": ["ok"] * test["ranks"],
                    "outputs": outputs,
                })

        meta = {
            "status": "ok",
            "ranks": test["ranks"],
            "launcher": test["launcher"],
            "repeats": meta_repeats,
            "inputs": {
                spec["name"]: {
                    "expected_sha256": spec["sha256"],
                    "sha256": spec["sha256"],
                    "match": True,
                }
                for spec in test["inputs"]
            },
            "runs": runs,
            "distinct": {k: dict(v) for k, v in distinct.items()},
        }
        if tid not in drop_platform_for:
            plat = platform_record(test)
            if tid in atomic_overrides:
                plat["cudaDevP2PAttrNativeAtomicSupported"].update(atomic_overrides[tid])
            meta["platform"] = plat

        (tdir / "meta.json").write_text(json.dumps(meta))
        manifest_tests[tid] = "ok"

    manifest = {
        "protocol": 1,
        "batch_id": judge.BATCH_ID,
        "mode": "dist",
        "request_commit": request_commit,
        "env_mismatch": [],
        "limits_exceeded": [],
        "tests": manifest_tests,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    if not omit_done:
        (bundle / "DONE").write_text("ok\n")
    return bundle


def _mutate_bf16_word(tensor, row, col, new_word):
    nrows, ncols = tensor.shape
    words = list(struct.unpack(f"<{nrows * ncols}H", tensor.data))
    words[row * ncols + col] = new_word
    return tensorfile.Tensor("bf16", (nrows, ncols), struct.pack(f"<{len(words)}H", *words))


class BatchManifestAndPinTests(unittest.TestCase):
    def test_batch_json_loads_and_matches_builder(self):
        loaded = gpurun_run.load_batch(BATCH_DIR)
        built = judge.build_batch_spec()
        self.assertEqual(loaded, built)
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["batch_id"], "moe-a2a-004")
        self.assertEqual(loaded["mode"], "dist")
        self.assertIsNone(loaded["supersedes"])
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual([t["id"] for t in loaded["tests"]], ["d2/fixed/normal", "d2/fixed/boundary"])
        for test in loaded["tests"]:
            self.assertEqual(test["ranks"], 2)
            self.assertEqual(test["launcher"], "triton-dist")
            self.assertEqual(test["repeats"], 10)
            self.assertEqual(test["launch"]["row"], "D2")
            self.assertEqual(test["launch"]["variant"], "fixed")
            self.assertEqual(test["launch"]["major_align"], 1)
            self.assertEqual(test["launch"]["rounds"], 2)
            self.assertTrue(test_cites_a8(loaded, test))

    def test_inputs_match_moe_a2a_002_d2_geometry(self):
        b004 = json.loads((BATCH_DIR / "batch.json").read_text())
        b002 = json.loads((BATCH_DIR.parent / "moe-a2a-002" / "batch.json").read_text())
        by002 = {t["id"]: t for t in b002["tests"]}
        for kind in ("normal", "boundary"):
            t004 = next(t for t in b004["tests"] if t["id"] == f"d2/fixed/{kind}")
            t002 = by002[f"d2/original/{kind}"]
            self.assertEqual(t004["inputs"], t002["inputs"])
            for field in ("ne", "k", "token_len", "grid_size", "overflow_factor", "max_out_tokens", "splits_r0", "splits_r1", "rounds"):
                self.assertEqual(t004["launch"][field], t002["launch"][field])

    def test_pinned_d2_fixed_source_sha256_matches_disk(self):
        self.assertTrue(harness.D2_FIXED_PATH.is_file())
        actual = sha256(harness.D2_FIXED_PATH.read_bytes()).hexdigest()
        self.assertEqual(actual, harness.D2_FIXED_SHA256)
        harness.verify_pinned_file(harness.D2_FIXED_PATH, harness.D2_FIXED_SHA256, "D2 fixed")

    def test_judge_has_no_torch_or_numpy_imports(self):
        tree = ast.parse((BATCH_DIR / "judge.py").read_text())
        forbidden = {"torch", "numpy", "triton", "triton_dist"}
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in forbidden:
                        found.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".", 1)[0]
                if mod in forbidden:
                    found.append(node.module)
        self.assertEqual(found, [])


class HarnessMockTests(unittest.TestCase):
    def _build_runtime_mocks(self, tmp_dir, *, utils_bytes=None, common_bytes=None, shadow_parents=False):
        utils_path = tmp_dir / "utils.py"
        common_path = tmp_dir / "common_ops.py"
        utils_path.write_bytes(b"utils-pin" if utils_bytes is None else utils_bytes)
        common_path.write_bytes(b"common-pin" if common_bytes is None else common_bytes)

        td_pkg = types.ModuleType("triton_dist")
        kernels_pkg = types.ModuleType("triton_dist.kernels")
        nvidia_pkg = types.ModuleType("triton_dist.kernels.nvidia")

        td_utils = types.ModuleType("triton_dist.utils")
        td_utils.__file__ = str(utils_path)
        td_utils.support_launch_cooperative_grid = lambda: True
        td_utils.launch_cooperative_grid_options = lambda: {"launch_cooperative_grid": True}
        td_utils.nvshmem_barrier_all_on_stream = mock.Mock()
        td_utils.finalize_distributed = mock.Mock()

        common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
        common_ops.__file__ = str(common_path)

        if shadow_parents:
            td_pkg.utils = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("shadowed utils"))
            nvidia_pkg.common_ops = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("shadowed common_ops"))
        else:
            td_pkg.utils = td_utils
            nvidia_pkg.common_ops = common_ops

        fake_triton = types.ModuleType("triton")
        fake_triton.__version__ = "3.7.1"

        modules = {
            "triton": fake_triton,
            "triton_dist": td_pkg,
            "triton_dist.utils": td_utils,
            "triton_dist.kernels": kernels_pkg,
            "triton_dist.kernels.nvidia": nvidia_pkg,
            "triton_dist.kernels.nvidia.common_ops": common_ops,
        }
        return (
            modules,
            td_utils,
            sha256(utils_path.read_bytes()).hexdigest(),
            sha256(common_path.read_bytes()).hexdigest(),
        )

    def _run_d2_harness_for_test(self, test, rank, *, shadow_parents=False):
        launch = test["launch"]
        ne = launch["ne"]
        nsplits = 2 * ne
        token_len = launch["token_len"]
        max_out = launch["max_out_tokens"]
        expected = judge.expected_d2_outputs(test)

        # Build input fake tensors from regenerated inputs
        inputs_map = judge._regenerate_input_map(test)
        fake_torch = _make_fake_torch(cur_device=rank)
        fake_inputs = {
            "tokens_r0": _FakeTensor(judge._unpack_int8_3d(inputs_map["tokens_r0"], test["inputs"][0]["shape"]), "int8"),
            "tokens_r1": _FakeTensor(judge._unpack_int8_3d(inputs_map["tokens_r1"], test["inputs"][1]["shape"]), "int8"),
        }
        fake_outputs = {
            "topology": _FakeTensor([-0x80000000] * 6, "int32"),
            "launch_mode": _FakeTensor([-0x80000000] * 10, "int32"),
            "d2_meta": _FakeTensor([-0x80000000] * 4, "int32"),
            "offsets_r0": _FakeTensor([-0x80000000] * nsplits, "int32"),
            "offsets_r1": _FakeTensor([-0x80000000] * nsplits, "int32"),
            "source_offset_r0": _FakeTensor([-0x80000000] * nsplits, "int32"),
            "source_offset_r1": _FakeTensor([-0x80000000] * nsplits, "int32"),
            "out_r0": _FakeTensor([[0x7FCD] * token_len for _ in range(max_out)], "bf16"),
            "out_r1": _FakeTensor([[0x7FCD] * token_len for _ in range(max_out)], "bf16"),
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            modules, td_utils, utils_sha, common_sha = self._build_runtime_mocks(
                tmp_dir, shadow_parents=shadow_parents
            )
            modules["torch"] = fake_torch
            td_utils.initialize_distributed = mock.Mock(
                return_value=types.SimpleNamespace(rank=lambda: rank, size=lambda: 2)
            )

            # Build fake D2 module simulating create_context + all_to_all_vdev_2d
            d2_mod = types.ModuleType("moe_a2a_004_d2_fixed")
            fake_kernel = _FakeKernel(compiled_coop=True)
            d2_mod.all_to_all_v_2d_kernel = fake_kernel
            round_counter = [0]
            ctx_holder = {}

            def fake_create_context(**kwargs):
                psum_elems = 2 * ((nsplits + 31) // 32)
                ctx = types.SimpleNamespace(
                    nsplits=nsplits,
                    data_meta_buf=_FakeTensor([0] * (2 * max_out * token_len), "bf16"),
                    local_offset_buf=_FakeTensor([0] * nsplits, "int32"),
                    combine_splits_offsets=_FakeTensor([0] * (2 * nsplits), "int32"),
                    partial_sum_buf=_FakeTensor([0] * psum_elems, "int32"),
                    finalize=mock.Mock(),
                )
                ctx_holder["ctx"] = ctx
                return ctx

            def fake_all_to_all_vdev_2d(ctx, input=None, output=None, in_splits=None,
                                        copy_to_symm_buffer=True, major_align=1, grid_size=None, profiling=False):
                r_idx = round_counter[0]
                round_counter[0] += 1
                # Trigger observer with cooperative launch options as _fixed.py does
                d2_mod.all_to_all_v_2d_kernel[(grid_size,)](launch_cooperative_grid=True)
                off_name = f"offsets_r{r_idx}"
                out_name = f"out_r{r_idx}"
                exp_off = judge._unpack_int32(expected[rank][off_name])
                ctx.local_offset_buf.copy_(exp_off)
                ctx.combine_splits_offsets[nsplits:2 * nsplits].copy_(exp_off)
                exp_words = judge._unpack_bf16_words_2d(expected[rank][out_name])
                output.copy_(exp_words)
                meta_vals = judge._unpack_int32(expected[rank]["d2_meta"])
                ntok = meta_vals[1] if r_idx == 0 else meta_vals[2]
                return output, _FakeTensor(ntok, "int32")

            d2_mod.create_context = fake_create_context
            d2_mod.all_to_all_vdev_2d = fake_all_to_all_vdev_2d

            env = {
                "WORLD_SIZE": "2",
                "LOCAL_WORLD_SIZE": "2",
                "LOCAL_RANK": str(rank),
            }
            with (
                mock.patch.dict(sys.modules, modules),
                mock.patch.dict(os.environ, env),
                mock.patch.object(harness, "UTILS_SHA256", utils_sha),
                mock.patch.object(harness, "COMMON_OPS_SHA256", common_sha),
                mock.patch.object(harness, "load_pinned_module", return_value=d2_mod),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    harness.run(rank, 2, fake_inputs, fake_outputs, launch)

            ctx_holder["ctx"].finalize.assert_called_once_with()
            td_utils.finalize_distributed.assert_called_once_with()

        return fake_outputs, expected[rank]

    def test_harness_runs_normal_and_boundary_for_both_ranks_under_shadowing(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        for test in batch["tests"]:
            for rank in (0, 1):
                with self.subTest(test_id=test["id"], rank=rank):
                    outs, exp = self._run_d2_harness_for_test(test, rank, shadow_parents=True)
                    self.assertEqual(outs["topology"].data, judge._unpack_int32(exp["topology"]))
                    self.assertEqual(outs["d2_meta"].data, judge._unpack_int32(exp["d2_meta"]))
                    self.assertEqual(outs["offsets_r0"].data, judge._unpack_int32(exp["offsets_r0"]))
                    self.assertEqual(outs["offsets_r1"].data, judge._unpack_int32(exp["offsets_r1"]))
                    self.assertEqual(outs["source_offset_r0"].data, judge._unpack_int32(exp["source_offset_r0"]))
                    self.assertEqual(outs["source_offset_r1"].data, judge._unpack_int32(exp["source_offset_r1"]))
                    self.assertEqual(outs["out_r0"].data, judge._unpack_bf16_words_2d(exp["out_r0"]))
                    self.assertEqual(outs["out_r1"].data, judge._unpack_bf16_words_2d(exp["out_r1"]))
                    self.assertEqual(
                        outs["launch_mode"].data,
                        [rank, 2, 3, 7, 1, 1, 1, -1, int(test["launch"]["grid_size"]), 1],
                    )

    def test_tampered_pinned_modules_and_fixed_source_rejected_before_init(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        test = batch["tests"][0]
        launch = test["launch"]
        dummy_outputs = {"out_r0": types.SimpleNamespace(device="cuda:0")}
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. Tampered triton_dist.utils
            modules, td_utils, _utils_sha, common_sha = self._build_runtime_mocks(
                tmp_dir, utils_bytes=b"tampered-utils"
            )
            modules["torch"] = _make_fake_torch(0)
            td_utils.initialize_distributed = mock.Mock(
                side_effect=AssertionError("must not reach initialize_distributed on tampered utils")
            )
            with (
                mock.patch.dict(sys.modules, modules),
                mock.patch.dict(os.environ, env),
                mock.patch.object(harness, "COMMON_OPS_SHA256", common_sha),
            ):
                with self.assertRaisesRegex(ValueError, "triton_dist/utils.py"):
                    harness.run(0, 2, {}, dummy_outputs, launch)

            # 2. Tampered triton_dist.kernels.nvidia.common_ops
            modules, td_utils, utils_sha, _common_sha = self._build_runtime_mocks(
                tmp_dir, common_bytes=b"tampered-common"
            )
            modules["torch"] = _make_fake_torch(0)
            td_utils.initialize_distributed = mock.Mock(
                side_effect=AssertionError("must not reach initialize_distributed on tampered common_ops")
            )
            with (
                mock.patch.dict(sys.modules, modules),
                mock.patch.dict(os.environ, env),
                mock.patch.object(harness, "UTILS_SHA256", utils_sha),
            ):
                with self.assertRaisesRegex(ValueError, "common_ops.py"):
                    harness.run(0, 2, {}, dummy_outputs, launch)

            # 3. Tampered vendored all_to_all_vdev_2d_offset_fixed.py
            tampered_fixed = tmp_dir / "all_to_all_vdev_2d_offset_fixed.py"
            tampered_fixed.write_bytes(b"# tampered fixed source\n")
            modules, td_utils, utils_sha, common_sha = self._build_runtime_mocks(tmp_dir)
            modules["torch"] = _make_fake_torch(0)
            td_utils.initialize_distributed = mock.Mock(
                side_effect=AssertionError("must not reach initialize_distributed on tampered fixed file")
            )
            with (
                mock.patch.dict(sys.modules, modules),
                mock.patch.dict(os.environ, env),
                mock.patch.object(harness, "UTILS_SHA256", utils_sha),
                mock.patch.object(harness, "COMMON_OPS_SHA256", common_sha),
                mock.patch.object(harness, "D2_FIXED_PATH", tampered_fixed),
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    harness.run(0, 2, {}, dummy_outputs, launch)

    def test_harness_rejects_out_of_scope_major_align(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        bad_launch = dict(batch["tests"][1]["launch"], major_align=4)
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        with mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(ValueError, "major_align <= 1"):
                harness.run(0, 2, {}, {}, bad_launch)


class ReferenceAndJudgeTests(unittest.TestCase):
    def test_exact_reference_boundary_offsets_and_empty_expert_rows(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        boundary = next(t for t in batch["tests"] if t["id"] == "d2/fixed/boundary")
        exp = judge.expected_d2_outputs(boundary)

        # Round 0: rank 0 has empty expert 0 ([0, 0]), rank 1 has trailing zero split ([..., 0])
        self.assertEqual(judge._unpack_int32(exp[0]["offsets_r0"]), [0, 0, 0, 1, 3, 5])
        self.assertEqual(judge._unpack_int32(exp[0]["source_offset_r0"]), [0, 0, 0, 1, 3, 5])
        self.assertEqual(judge._unpack_int32(exp[1]["offsets_r0"]), [0, 1, 3, 3, 4, 6])
        self.assertEqual(judge._unpack_int32(exp[1]["source_offset_r0"]), [0, 1, 3, 3, 4, 6])

        # Round 1: rank 1 has empty expert 0 ([0, 0])
        self.assertEqual(judge._unpack_int32(exp[0]["offsets_r1"]), [0, 2, 3, 4, 4, 4])
        self.assertEqual(judge._unpack_int32(exp[1]["offsets_r1"]), [0, 0, 0, 2, 3, 4])
        self.assertEqual(judge._unpack_int32(exp[0]["d2_meta"]), [2, 6, 6, 2])
        self.assertEqual(judge._unpack_int32(exp[1]["d2_meta"]), [2, 6, 6, 2])

    def test_clean_10_repeat_bundle_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertTrue(report["passed"])
            self.assertEqual(report["verdict"], "pass")
            self.assertEqual(report["rows"]["D2"], {"verdict": "pass", "classes": []})
            for entry in report["tests"]:
                self.assertEqual(entry["verdict"], "pass")
                self.assertEqual(entry["repeats_completed"], 10)
                self.assertEqual(entry["repeats_requested"], 10)
                self.assertEqual(entry["classes"], [])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), "--batch", str(BATCH_DIR), "--request-commit", SAMPLE_COMMIT])
            self.assertEqual(rc, 0)
            self.assertIn("d2/fixed/normal", buf.getvalue())
            self.assertIn("d2/fixed/boundary", buf.getvalue())

            jbuf = io.StringIO()
            with contextlib.redirect_stdout(jbuf):
                jrc = judge.main([str(bundle), "--batch", str(BATCH_DIR), "--json"])
            self.assertEqual(jrc, 0)
            parsed = json.loads(jbuf.getvalue())
            self.assertTrue(parsed["passed"])

    def test_short_repeats_is_inconclusive_and_exits_1(self):
        cases = (
            ("fewer_runs", 5),
            ("meta_repeats_short", {"len_runs": 10, "meta_repeats": 7}),
            ("failed_repeat_inside_runs", {"len_runs": 10, "meta_repeats": 10, "fail_repeat": 4}),
        )
        for label, short_cfg in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                bundle = _make_synthetic_bundle(tmp, short_repeats_for={"d2/fixed/boundary": short_cfg})
                report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
                self.assertFalse(report["passed"])
                self.assertEqual(report["verdict"], "inconclusive")
                t = next(e for e in report["tests"] if e["id"] == "d2/fixed/boundary")
                self.assertEqual(t["verdict"], "inconclusive")
                self.assertEqual(t["classes"], ["short_repeats"])
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = judge.main([str(bundle), "--batch", str(BATCH_DIR)])
                self.assertEqual(rc, 1)

    def test_untouched_sentinel_rejected_on_every_output_tensor(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        normal = batch["tests"][0]
        for spec in normal["outputs"]:
            name = spec["name"]
            with self.subTest(output=name), tempfile.TemporaryDirectory() as tmp:
                if spec["dtype"] == "bf16":
                    # Inject a single sentinel word inside an otherwise valid tensor
                    exp = judge.expected_d2_outputs(normal)[0][name]
                    bad = _mutate_bf16_word(exp, 0, 3, judge.BF16_SENTINEL_WORD)
                else:
                    bad = tensorfile.filled(spec["dtype"], spec["shape"], spec["sentinel"])
                overrides = {("d2/fixed/normal", rep, 0, name): bad for rep in range(10)}
                bundle = _make_synthetic_bundle(tmp, test_overrides=overrides)
                report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
                self.assertFalse(report["passed"])
                self.assertEqual(report["verdict"], "mismatch")
                t = next(e for e in report["tests"] if e["id"] == "d2/fixed/normal")
                self.assertIn("sentinel_untouched", t["classes"])

    def test_one_ulp_row_mismatch_detected_with_row_col_location(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        normal = batch["tests"][0]
        exp_out = judge.expected_d2_outputs(normal)[1]["out_r1"]
        orig_word = judge._unpack_bf16_words_2d(exp_out)[2][5]
        # Perturb by 1 ULP in BF16 representation
        bad = _mutate_bf16_word(exp_out, 2, 5, orig_word ^ 1)
        with tempfile.TemporaryDirectory() as tmp:
            overrides = {("d2/fixed/normal", rep, 1, "out_r1"): bad for rep in range(10)}
            bundle = _make_synthetic_bundle(tmp, test_overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            t = next(e for e in report["tests"] if e["id"] == "d2/fixed/normal")
            self.assertEqual(t["verdict"], "mismatch")
            self.assertIn("value_mismatch", t["classes"])
            detail = t["outputs"]["rank1/out_r1"]["observed"][0]["detail"]
            self.assertIn("row=2 col=5", detail)

    def test_source_offset_writeback_mismatch_rejected(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        boundary = batch["tests"][1]
        exp_so = judge._unpack_int32(judge.expected_d2_outputs(boundary)[0]["source_offset_r0"])
        exp_so[-1] += 1
        bad = judge._pack_int32(exp_so)
        with tempfile.TemporaryDirectory() as tmp:
            overrides = {("d2/fixed/boundary", rep, 0, "source_offset_r0"): bad for rep in range(10)}
            bundle = _make_synthetic_bundle(tmp, test_overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            t = next(e for e in report["tests"] if e["id"] == "d2/fixed/boundary")
            self.assertIn("value_mismatch", t["classes"])

    def test_flaky_repeat_rejected(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        normal = batch["tests"][0]
        exp_out = judge.expected_d2_outputs(normal)[0]["out_r0"]
        orig_word = judge._unpack_bf16_words_2d(exp_out)[0][0]
        bad = _mutate_bf16_word(exp_out, 0, 0, orig_word ^ 1)
        with tempfile.TemporaryDirectory() as tmp:
            # Only repeat 7 differs
            overrides = {("d2/fixed/normal", 7, 0, "out_r0"): bad}
            bundle = _make_synthetic_bundle(tmp, test_overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            t = next(e for e in report["tests"] if e["id"] == "d2/fixed/normal")
            self.assertIn("flaky", t["classes"])
            self.assertIn("value_mismatch", t["classes"])
            self.assertEqual(t["outputs"]["rank0/out_r0"]["distinct_count"], 2)

    def test_launch_mode_non_cooperative_rejected(self):
        bad_lm = judge._pack_int32([0, 2, 3, 7, 1, 1, 0, -1, 2, 0])
        with tempfile.TemporaryDirectory() as tmp:
            overrides = {("d2/fixed/normal", rep, 0, "launch_mode"): bad_lm for rep in range(10)}
            bundle = _make_synthetic_bundle(tmp, test_overrides=overrides)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            t = next(e for e in report["tests"] if e["id"] == "d2/fixed/normal")
            self.assertIn("launch_mode", t["classes"])

    def test_a8_native_atomic_failure_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, atomic_overrides={"d2/fixed/normal": {"0->1": False}})
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            t = next(e for e in report["tests"] if e["id"] == "d2/fixed/normal")
            self.assertIn("platform_a8", t["classes"])
            self.assertTrue(t["a8_failures"])

    def test_missing_dl03_platform_raises_bundle_error_and_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, drop_platform_for=("d2/fixed/normal",))
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = judge.main([str(bundle), "--batch", str(BATCH_DIR)])
            self.assertEqual(rc, 2)

    def test_missing_done_and_wrong_commit_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, omit_done=True)
            with self.assertRaisesRegex(judge.BundleError, "DONE"):
                judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, request_commit="b" * 40)
            with self.assertRaisesRegex(judge.BundleError, "request_commit"):
                judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)

    def test_non_ok_gpu_statuses_fail_cleanly(self):
        for status, exp_class in (("runtime_error", "runtime"), ("timeout", "liveness"), ("skipped_env", "environment")):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                bundle = _make_synthetic_bundle(tmp, status_overrides={"d2/fixed/boundary": status})
                report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
                self.assertFalse(report["passed"])
                t = next(e for e in report["tests"] if e["id"] == "d2/fixed/boundary")
                self.assertIn(exp_class, t["classes"])


if __name__ == "__main__":
    unittest.main()
