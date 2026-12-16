#!/usr/bin/env python3
"""CPU-only self-tests for protocol-1 GPU batch `moe-reduce-001` (Issue #1923).

No GPU, torch, triton, or triton_dist installation required.
"""
import contextlib
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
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
from gpurun import platform_facts, run as gpurun_run  # noqa: E402
from interp import compare as interp_compare, gen_inputs, tensorfile  # noqa: E402
from interp.tensorfile import Tensor  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402

COMMIT = "b" * 40


class _FakeTensor:
    """Minimal stand-in for a CUDA torch.Tensor in CPU unit tests."""

    def __init__(self, shape, dtype="bf16", data=None, device="cuda:0", log=None, name="tensor"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.data = data
        self.device = device
        self.is_cuda = True
        self._log = log if log is not None else []
        self._name = name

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
        return _FakeTensor(self.shape, dtype, self.data, self.device, self._log, self._name)

    def zero_(self):
        self._log.append(f"{self._name}.zero_")
        return self

    def copy_(self, other):
        self.data = other.data
        self._log.append(f"{self._name}.copy_")
        return self

    def repeat_interleave(self, count, dim=0):
        shape = list(self.shape)
        shape[dim] *= count
        return _FakeTensor(tuple(shape), self.dtype, self.data, self.device, self._log, self._name)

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
        return _FakeTensor(shape, self.dtype, self.data, self.device, self._log, self._name)

    def view(self, *shape):
        return self.reshape(*shape)

    def __mul__(self, _other):
        return _FakeTensor(self.shape, self.dtype, self.data, self.device, self._log, self._name)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            return _FakeTensor(self.shape[1:], self.dtype, self.data, self.device, self._log, self._name)
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            new_len = max(0, (stop - start + (step - 1)) // step)
            return _FakeTensor((new_len, *self.shape[1:]), self.dtype, self.data, self.device, self._log, self._name)
        return self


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
    # Write temp module files matching the exact 7908e4ea SHA-256 constants? No, we patch
    # verify_pinned_module OR write dummy files and test pin checking separately.
    # Better: use real vendored moe_utils body for td_moe_utils, and create stub files
    # while patching ONLY the two non-vendored triton_dist hashes if needed, OR test
    # pin checks explicitly in dedicated tests and verify real digest logic.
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
        return _FakeTensor(shape, dtype, None, device, event_log, name=f"zeros{shape}")

    def _empty(shape, dtype="bf16", device="cuda:0"):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        return _FakeTensor(shape, dtype, None, device, event_log, name=f"empty{shape}")

    torch_mod.zeros = _zeros
    torch_mod.zeros_like = lambda t: _FakeTensor(t.shape, t.dtype, None, t.device, event_log, name="zeros_like")
    torch_mod.empty = _empty
    torch_mod.tensor = lambda vals, dtype="int32", device="cuda:0": _FakeTensor(
        (len(vals),), dtype, list(vals), device, event_log, name="tensor"
    )
    torch_mod.sum = lambda t, dim=0, out=None: out if out is not None else t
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
    triton_mod.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()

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
    td_lang_extra.__syncthreads = lambda: None
    td_lang_extra.atomic_add = lambda *a, **k: 0
    td_lang_extra.tid = lambda *a, **k: 0
    td_lang_extra.st = lambda *a, **k: None
    td_lang_extra.ld = lambda *a, **k: 0
    td_extra.language_extra = td_lang_extra
    td_extra.libshmem_device = types.SimpleNamespace()
    td_lang.extra = td_extra

    td_utils = types.ModuleType("triton_dist.utils")
    utils_file = Path(tmp_dir) / "td_utils.py"
    utils_file.write_text("# mock triton_dist/utils.py\n")
    td_utils.__file__ = str(utils_file)
    td_utils.NVSHMEM_SIGNAL_DTYPE = "int64"
    td_utils.has_fullmesh_nvlink = lambda: True
    td_utils.support_launch_cooperative_grid = lambda: support_coop
    td_utils.launch_cooperative_grid_options = lambda: (
        {"launch_cooperative_grid": True} if support_coop else {}
    )
    td_utils.nvshmem_barrier_all_on_stream = lambda s: event_log.append(f"nvshmem_barrier({s.name})")
    td_utils.nvshmem_create_tensor = lambda shape, dtype: _FakeTensor(shape, dtype, None, "cuda:0", event_log, name=f"symm{shape}")
    td_utils.nvshmem_free_tensor_sync = lambda t: event_log.append(f"nvshmem_free({t._name})")
    td_utils.initialize_distributed = lambda: types.SimpleNamespace(
        rank=lambda: int(os.environ["RANK"]),
        size=lambda: int(os.environ["WORLD_SIZE"]),
    )
    td_utils.finalize_distributed = lambda: event_log.append("finalize_distributed")

    td_kernels = types.ModuleType("triton_dist.kernels")
    td_nvidia = types.ModuleType("triton_dist.kernels.nvidia")

    common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
    common_file = Path(tmp_dir) / "common_ops.py"
    common_file.write_text("# mock common_ops.py\n")
    common_ops.__file__ = str(common_file)
    common_ops.barrier_on_this_grid = lambda *a, **k: None
    common_ops.barrier_all_intra_node_atomic_cas_block = lambda *a, **k: None

    td_moe_utils = types.ModuleType("triton_dist.kernels.nvidia.moe_utils")
    # Write the real stripped body of vendored moe_utils.py so its SHA-256 matches TD_MOE_UTILS_SHA256!
    moe_utils_body = harness.D4_MOE_UTILS_PATH.read_bytes().split(b"\n", 3)[3]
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
    td_moe_utils.calc_gather_scatter_index_v2_triton = td_moe_utils.calc_gather_scatter_index_triton
    td_moe_utils.reduce_topk_non_tma_kernel = _FakeKernel(lambda *a, **k: None, compiled_coop=compiled_coop)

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


def _build_synthetic_bundle(bundle_dir, batch, *, overrides=None, a8_ok=True, request_commit=COMMIT):
    """Build a complete valid protocol-1 result bundle for `moe-reduce-001`."""
    overrides = overrides or {}
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _write_json(bundle_dir / "env.json", _make_valid_env())

    manifest = {
        "batch_id": batch["batch_id"],
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "env_mismatch": [],
        "limits_exceeded": [],
        "tests": {},
    }

    for test in batch["tests"]:
        tid = test["id"]
        tdir = bundle_dir / tid
        launch = test["launch"]
        row, path = launch["row"], launch["path"]
        expect_use_coop, expect_grid_x = judge.PATH_LAUNCH_EXPECTATIONS[(row, path)]
        refs = judge.reference_outputs(test)

        runs = []
        distinct = {}
        for rep in range(test["repeats"]):
            outputs_map = {}
            for r in range(test["ranks"]):
                lm_vals = [r, test["ranks"], 3, 3, 1, 1, 1, expect_use_coop, expect_grid_x, 1]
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


class TestMoeReduce001Batch(unittest.TestCase):
    def test_batch_json_matches_builder_and_schema(self):
        actual = gpurun_run.load_batch(HERE)
        expected = judge.build_batch_spec()
        self.assertEqual(actual, expected)
        self.assertEqual(actual["protocol"], 1)
        self.assertEqual(actual["batch_id"], "moe-reduce-001")
        self.assertEqual(actual["mode"], "dist")
        self.assertIsNone(actual["supersedes"])
        self.assertEqual(actual["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})

        ids = [t["id"] for t in actual["tests"]]
        expected_ids = [
            "d4/original/a2a/normal",
            "d4/original/a2a/boundary",
            "d4/fixed/a2a/normal",
            "d4/fixed/a2a/boundary",
            "d4/original/ring/normal",
            "d4/original/ring/boundary",
            "d4/fixed/ring/normal",
            "d4/fixed/ring/boundary",
            "d5/original/allreduce/normal",
            "d5/original/allreduce/boundary",
            "d5/fixed/allreduce/normal",
            "d5/fixed/allreduce/boundary",
        ]
        self.assertEqual(ids, expected_ids)

        for test in actual["tests"]:
            self.assertEqual(test["ranks"], 2)
            self.assertGreaterEqual(test["repeats"], 3)
            self.assertEqual(test["launcher"], "triton-dist")
            self.assertEqual(test["entry"], "experiments/interp_gpu/batches/moe-reduce-001/harness.py::run")
            self.assertTrue(platform_facts.test_cites_a8(actual, test), f"{test['id']} must resolve as A8-citing")
            with tempfile.TemporaryDirectory() as tmp:
                checks = gpurun_run.write_inputs(test, Path(tmp))
                self.assertTrue(all(v["match"] for v in checks.values()), f"{test['id']} input hash mismatch")

            # Verify every expert receives at least 1 token on this routing tensor.
            ce_spec = next(s for s in test["inputs"] if s["name"] == "chosen_experts")
            ce_vals, _ = interp_compare.decode(gen_inputs.generate(ce_spec["dtype"], ce_spec["shape"], ce_spec["gen"]))
            num_e = test["launch"]["num_experts"]
            for e in range(num_e):
                self.assertGreater(ce_vals.count(e), 0, f"{test['id']}: expert {e} received 0 tokens")

    def test_required_notes_and_word_hygiene(self):
        batch = json.loads((HERE / "batch.json").read_text())
        readme = (HERE / "README.md").read_text()
        notes_joined = "\n".join(batch["notes"])

        for text, label in ((notes_joined, "batch.json notes"), (readme, "README.md")):
            self.assertIn("matching repeats do not show race freedom", text.lower(), label)
            self.assertIn("not an fp claim", text.lower(), label)
            self.assertIn("not predicted", text.lower(), label)
            self.assertIn("1677", text, label)
            self.assertIn("1691", text, label)
            self.assertIn("F07", text, label)
            self.assertIn("F08", text, label)
            self.assertIn("F09", text, label)
            self.assertIn("F10", text, label)
            self.assertIn("stale_flag_allows_early_scatter", text, label)
            self.assertIn("original_release_counter_not_drf", text, label)
            self.assertIn("source_missing_grid_barrier_race", text, label)
            self.assertIn("unrepaired_counter_not_drf", text, label)
            self.assertIn("predicted", text.lower(), label)

        # Never call any original-kernel finding a "bug", and never leak local paths.
        for fname in ("batch.json", "README.md", "harness.py", "judge.py"):
            content = (HERE / fname).read_text()
            self.assertIsNone(
                re.search(r"\bbugs?\b", content, re.IGNORECASE),
                f"{fname} must not use the word 'bug'",
            )
            for forbidden in ("/home/", "/tmp/", "/mnt/", "/Users/"):
                self.assertNotIn(forbidden, content, f"{fname} must not contain local path {forbidden!r}")

    def test_pinned_repository_hashes_and_mismatch_rejection(self):
        pins = [
            (harness.D4_ORIG_PATH, harness.D4_ORIG_SHA256, "D4 original"),
            (harness.D4_FIXED_PATH, harness.D4_FIXED_SHA256, "D4 fixed"),
            (harness.D4_MOE_UTILS_PATH, harness.D4_MOE_UTILS_SHA256, "D4 moe_utils"),
            (harness.D5_ORIG_PATH, harness.D5_ORIG_SHA256, "D5 original"),
            (harness.D5_FIXED_PATH, harness.D5_FIXED_SHA256, "D5 fixed"),
        ]
        for path, digest, label in pins:
            self.assertEqual(harness.verify_pinned_file(path, digest, label), path)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                harness.verify_pinned_file(path, "0" * 64, label)

        # Verify stripped body of vendored moe_utils.py matches TD_MOE_UTILS_SHA256.
        body = harness.D4_MOE_UTILS_PATH.read_bytes().split(b"\n", 3)[3]
        self.assertEqual(sha256(body).hexdigest(), harness.TD_MOE_UTILS_SHA256)

        with tempfile.TemporaryDirectory() as tmp:
            mod_file = Path(tmp) / "fake_mod.py"
            mod_file.write_text("x = 1\n")
            mod = types.SimpleNamespace(__file__=str(mod_file))
            with self.assertRaisesRegex(ValueError, "differs from Triton-distributed 7908e4ea"):
                harness.verify_pinned_module(mod, "f" * 64, "fake_mod.py")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                harness.load_module(mod_file, "f" * 64, "tmp_bad_mod", "bad_mod")

    def test_harness_runs_all_variants_and_records_launch_mode(self):
        batch = judge.build_batch_spec()
        # Run one representative test per (row, variant, path) — all 6 combinations.
        cases = [
            ("d4/original/a2a/normal", 1, 16),
            ("d4/fixed/a2a/normal", 1, 16),
            ("d4/original/ring/normal", -1, 6),
            ("d4/fixed/ring/normal", -1, 6),
            ("d5/original/allreduce/normal", 1, 32),
            ("d5/fixed/allreduce/normal", 1, 32),
        ]
        for test_id, exp_use_coop, exp_grid_x in cases:
            test = next(t for t in batch["tests"] if t["id"] == test_id)
            launch = test["launch"]
            with self.subTest(test_id=test_id), tempfile.TemporaryDirectory() as tmp:
                event_log = []
                modules, pin_overrides = _make_fake_runtime(tmp, event_log)
                inputs = {
                    spec["name"]: _FakeTensor(spec["shape"], spec["dtype"])
                    for spec in test["inputs"]
                }
                outputs = {
                    spec["name"]: _FakeTensor(spec["shape"], spec["dtype"], name=spec["name"])
                    for spec in test["outputs"]
                }
                env = {"RANK": "1", "WORLD_SIZE": "2", "LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2"}
                stdout = io.StringIO()
                with mock.patch.dict(sys.modules, modules), \
                        mock.patch.dict(os.environ, env), \
                        mock.patch.object(harness, "TD_UTILS_SHA256", pin_overrides["TD_UTILS_SHA256"]), \
                        mock.patch.object(harness, "TD_COMMON_OPS_SHA256", pin_overrides["TD_COMMON_OPS_SHA256"]), \
                        contextlib.redirect_stdout(stdout):
                    harness.run(1, 2, inputs, outputs, launch)

                self.assertEqual(
                    outputs["launch_mode"].data,
                    [1, 2, 3, 3, 1, 1, 1, exp_use_coop, exp_grid_x, 1],
                )
                self.assertIn("launch_mode=", stdout.getvalue())
                self.assertIn("finalize_distributed", event_log)

                # Verify D4 fixed resets gemm_done_flag BEFORE reduce_stream.wait_stream,
                # whereas D4 original calls reduce_stream.wait_stream BEFORE gemm_done_flag.zero_().
                if launch["row"] == "D4":
                    wait_idx = event_log.index("reduce_stream(p=-1).wait_stream(current_stream)")
                    # gemm_done_flag has shape (8,) -> zeros(8,).zero_
                    zero_indices = [i for i, e in enumerate(event_log) if e == "zeros(8,).zero_"]
                    self.assertTrue(zero_indices, f"missing gemm_done_flag.zero_ in {event_log}")
                    if launch["variant"] == "fixed":
                        self.assertLess(zero_indices[0], wait_idx)
                    else:
                        self.assertGreater(zero_indices[0], wait_idx)

    def test_harness_rejects_bad_env_and_selectors(self):
        env = {"RANK": "0", "WORLD_SIZE": "2", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1"}
        with mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(ValueError, "single-node launch"):
                harness.run(0, 2, {}, {}, {"row": "D4"})
        with self.assertRaisesRegex(ValueError, "unsupported row"):
            harness.run(0, 2, {}, {}, {"row": "D9"})

    def test_judge_passes_on_valid_bundle(self):
        batch = judge.build_batch_spec()
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_synthetic_bundle(Path(tmp) / "bundle", batch)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertTrue(report["passed"], report)
            self.assertTrue(report["repaired_passed"])
            self.assertEqual(len(report["tests"]), 12)
            for entry in report["tests"]:
                self.assertEqual(entry["verdict"], "pass", entry)
                self.assertEqual(entry["classes"], [])
                for out_info in entry["outputs"].values():
                    self.assertTrue(out_info["repeat_bit_identical"])
                    self.assertEqual(out_info["distinct_count"], 1)

            # Verify CLI exit code 0 in both markdown and JSON modes.
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = judge.main([str(bundle), "--batch", str(HERE), "--request-commit", COMMIT])
            self.assertEqual(rc, 0)
            self.assertIn("moe-reduce-001", out_buf.getvalue())

            json_buf = io.StringIO()
            with contextlib.redirect_stdout(json_buf):
                rc = judge.main([str(bundle), "--batch", str(HERE), "--request-commit", COMMIT, "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(json_buf.getvalue())
            self.assertTrue(parsed["passed"])

    def test_judge_reports_tolerance_only_discrepancy_without_failing(self):
        batch = judge.build_batch_spec()
        tid = "d4/fixed/a2a/normal"
        test = next(t for t in batch["tests"] if t["id"] == tid)
        ref0 = judge.reference_outputs(test)[0]
        vals, _ = interp_compare.decode(ref0)

        # Within comparator tolerance gate: nudge element 0 by +0.004 (< 1e-2).
        nudged_ok = bytearray(ref0.data)
        ok_word = judge._bf16_bits(vals[0] + 0.004).to_bytes(2, "little")
        nudged_ok[0:2] = ok_word
        t_ok = Tensor("bf16", ref0.shape, bytes(nudged_ok))
        overrides_ok = {(tid, rep, 0, "reduced"): t_ok for rep in range(3)}
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_synthetic_bundle(Path(tmp) / "bundle", batch, overrides=overrides_ok)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertTrue(report["passed"], report)
            self.assertTrue(report["repaired_passed"])
            entry_ok = next(e for e in report["tests"] if e["id"] == tid)
            self.assertEqual(entry_ok["verdict"], "pass")
            self.assertEqual(entry_ok["classes"], [])

        # Exceeds 1e-2 + 1e-2 * |ref| gate, but stays within TOLERANCE_BAND = (0.1, 0.05),
        # with bit-identical repeats, valid launch_mode, zero footprint/NaN/Inf, valid A8.
        nudged_tol = bytearray(ref0.data)
        tol_word = judge._bf16_bits(vals[0] + 0.05).to_bytes(2, "little")
        nudged_tol[0:2] = tol_word
        t_tol = Tensor("bf16", ref0.shape, bytes(nudged_tol))
        overrides_tol = {(tid, rep, 0, "reduced"): t_tol for rep in range(3)}
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_synthetic_bundle(Path(tmp) / "bundle", batch, overrides=overrides_tol)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertTrue(report["passed"], report)
            self.assertTrue(report["repaired_passed"], report)
            self.assertEqual(report["summary"]["D4/fixed"]["verdict"], "tolerance_discrepancy")
            self.assertEqual(report["summary"]["D4/fixed"]["classes"], ["tolerance"])
            self.assertEqual(report["summary"]["D4/fixed"]["numerical_discrepancy_ref"], "#1677-#1691")

            entry = next(e for e in report["tests"] if e["id"] == tid)
            self.assertEqual(entry["verdict"], "tolerance_discrepancy")
            self.assertNotEqual(entry["verdict"], "mismatch")
            self.assertEqual(entry["classes"], ["tolerance"])
            self.assertEqual(entry["numerical_discrepancy_ref"], "#1677-#1691")
            self.assertTrue(entry["outputs"]["rank0/reduced"]["repeat_bit_identical"])

            md_buf = io.StringIO()
            with contextlib.redirect_stdout(md_buf):
                rc = judge.main([str(bundle), "--batch", str(HERE), "--request-commit", COMMIT])
            self.assertEqual(rc, 0)
            self.assertIn("tolerance_discrepancy", md_buf.getvalue())
            self.assertIn("#1677-#1691", md_buf.getvalue())

            json_buf = io.StringIO()
            with contextlib.redirect_stdout(json_buf):
                rc = judge.main([str(bundle), "--batch", str(HERE), "--request-commit", COMMIT, "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(json_buf.getvalue())
            self.assertTrue(parsed["repaired_passed"])

    def test_judge_rejects_large_deviation_exceeding_tolerance_band_as_semantics(self):
        batch = judge.build_batch_spec()
        tid = "d4/fixed/a2a/normal"
        test = next(t for t in batch["tests"] if t["id"] == tid)
        ref0 = judge.reference_outputs(test)[0]
        vals, _ = interp_compare.decode(ref0)

        # Concrete large deviation (+2.0) strictly above TOLERANCE_BAND (0.1 + 0.05 * max|ref| ~ 0.14),
        # while staying finite and non-sentinel so classification relies on TOLERANCE_BAND.
        nudged_sem = bytearray(ref0.data)
        sem_word = judge._bf16_bits(vals[0] + 2.0).to_bytes(2, "little")
        nudged_sem[0:2] = sem_word
        t_sem = Tensor("bf16", ref0.shape, bytes(nudged_sem))
        overrides_sem = {(tid, rep, 0, "reduced"): t_sem for rep in range(3)}
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_synthetic_bundle(Path(tmp) / "bundle", batch, overrides=overrides_sem)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertFalse(report["passed"])
            self.assertFalse(report["repaired_passed"])
            entry = next(e for e in report["tests"] if e["id"] == tid)
            self.assertEqual(entry["verdict"], "mismatch")
            self.assertEqual(entry["classes"], ["semantics"])
            self.assertNotIn("tolerance", entry["classes"])
            self.assertNotIn("numerical_discrepancy_ref", entry)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle), "--batch", str(HERE), "--request-commit", COMMIT])
            self.assertEqual(rc, 1)

    def test_judge_rejects_sentinel_footprint_and_nan_inf_as_semantics(self):
        batch = judge.build_batch_spec()
        tid = "d5/fixed/allreduce/normal"
        test = next(t for t in batch["tests"] if t["id"] == tid)
        ref0 = judge.reference_outputs(test)[0]

        # Sentinel footprint violation (0x7fcd unwritten sentinel in element 0)
        sent_buf = bytearray(ref0.data)
        sent_buf[0:2] = (0x7FCD).to_bytes(2, "little")
        t_sent = Tensor("bf16", ref0.shape, bytes(sent_buf))
        overrides_sent = {(tid, rep, 0, "reduced"): t_sent for rep in range(3)}

        # NaN violation (0x7fc0 quiet NaN in element 0)
        nan_buf = bytearray(ref0.data)
        nan_buf[0:2] = (0x7FC0).to_bytes(2, "little")
        t_nan = Tensor("bf16", ref0.shape, bytes(nan_buf))
        overrides_nan = {(tid, rep, 0, "reduced"): t_nan for rep in range(3)}

        for label, ov in (("sentinel", overrides_sent), ("nan", overrides_nan)):
            with self.subTest(kind=label), tempfile.TemporaryDirectory() as tmp:
                bundle = _build_synthetic_bundle(Path(tmp) / "bundle", batch, overrides=ov)
                report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
                self.assertFalse(report["passed"])
                self.assertFalse(report["repaired_passed"])
                entry = next(e for e in report["tests"] if e["id"] == tid)
                self.assertEqual(entry["verdict"], "mismatch")
                self.assertEqual(entry["classes"], ["semantics"])
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = judge.main([str(bundle), "--batch", str(HERE), "--request-commit", COMMIT])
                self.assertEqual(rc, 1)

    def test_judge_rejects_non_bit_identical_repeat_even_within_tolerance(self):
        batch = judge.build_batch_spec()
        tid = "d5/fixed/allreduce/normal"
        test = next(t for t in batch["tests"] if t["id"] == tid)
        ref0 = judge.reference_outputs(test)[0]
        vals, _ = interp_compare.decode(ref0)

        # Repeat 2 differs by a tiny within-tolerance amount (+0.004) from repeats 0 & 1.
        nudged = bytearray(ref0.data)
        alt_word = judge._bf16_bits(vals[0] + 0.004).to_bytes(2, "little")
        if alt_word == nudged[0:2]:
            alt_word = judge._bf16_bits(vals[0] + 0.008).to_bytes(2, "little")
        nudged[0:2] = alt_word
        t_alt = Tensor("bf16", ref0.shape, bytes(nudged))

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_synthetic_bundle(
                Path(tmp) / "bundle", batch, overrides={(tid, 2, 0, "reduced"): t_alt},
            )
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertFalse(report["passed"])
            entry = next(e for e in report["tests"] if e["id"] == tid)
            self.assertEqual(entry["verdict"], "mismatch")
            self.assertIn("flaky", entry["classes"])
            self.assertFalse(entry["outputs"]["rank0/reduced"]["repeat_bit_identical"])
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle), "--batch", str(HERE), "--request-commit", COMMIT])
            self.assertEqual(rc, 1)

    def test_judge_rejects_bad_launch_mode_and_a8_failure(self):
        batch = judge.build_batch_spec()
        # Non-cooperative launch_mode on D5
        tid = "d5/fixed/allreduce/boundary"
        bad_lm = _pack_int32([0, 2, 3, 2, 0, 0, 0, 1, 32, 0])
        overrides = {(tid, rep, 0, "launch_mode"): bad_lm for rep in range(3)}
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_synthetic_bundle(Path(tmp) / "b1", batch, overrides=overrides)
            report = judge.judge_bundle(HERE, bundle, request_commit=COMMIT)
            self.assertFalse(report["passed"])
            entry = next(e for e in report["tests"] if e["id"] == tid)
            self.assertIn("launch_mode", entry["classes"])

            # A8 native atomic failure
            bundle_a8 = _build_synthetic_bundle(Path(tmp) / "b2", batch, a8_ok=False)
            report_a8 = judge.judge_bundle(HERE, bundle_a8, request_commit=COMMIT)
            self.assertFalse(report_a8["passed"])
            self.assertTrue(all("platform_a8" in e["classes"] for e in report_a8["tests"]))

    def test_judge_bundle_errors_return_exit_2(self):
        batch = judge.build_batch_spec()
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _build_synthetic_bundle(Path(tmp) / "bundle", batch)
            (bundle / "DONE").unlink()
            with contextlib.redirect_stderr(io.StringIO()):
                rc = judge.main([str(bundle), "--batch", str(HERE)])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
