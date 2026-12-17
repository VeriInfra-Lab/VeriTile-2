#!/usr/bin/env python3
"""CPU-only self-tests for protocol-1 GPU batch `moe-a2a-002` (Issue #1976; supersedes `moe-a2a-001`).

No GPU, torch, triton, or triton_dist installation required.
"""
from collections import Counter, defaultdict
import contextlib
from hashlib import sha256
import importlib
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

    def fill_(self, val):
        self.data = _fill_like(self.data, val)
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


def _fill_like(obj, val):
    if isinstance(obj, list):
        return [_fill_like(x, val) for x in obj]
    return val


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
    mod.tensor = lambda vals, dtype=None, device=None: _FakeTensor(_deepcopy_list(vals), dtype, device or f"cuda:{cur_device}")
    mod.zeros = lambda shape, dtype=None, device=None: _FakeTensor(_make_zeros(tuple(shape)), dtype, device or f"cuda:{cur_device}")
    mod.empty = lambda shape, dtype=None, device=None: _FakeTensor(_make_zeros(tuple(shape)), dtype, device or f"cuda:{cur_device}")
    return mod


class _FakeKernel:
    def __init__(self, compiled_coop=False):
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
        "driver": "560.35.03",
        "gpus": [
            {"name": "NVIDIA H800 PCIe", "sm": 90, "memory_mb": 81559},
            {"name": "NVIDIA H800 PCIe", "sm": 90, "memory_mb": 81559},
        ],
        "versions": {
            "torch": "2.8.0+cu126",
            "triton": "3.7.1",
            "triton_dist": "0.1.0+git7908e4e",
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
    drop_logical_meta_for=(),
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

    for test in batch["tests"]:
        tid = test["id"]
        row = test["launch"]["row"]
        tdir = bundle / tid
        tdir.mkdir(parents=True, exist_ok=True)
        expected_per_rank = (
            judge.expected_d1_outputs(test) if row == "D1" else judge.expected_d2_outputs(test)
        )
        runs = []
        distinct = defaultdict(Counter)
        for rep in range(test["repeats"]):
            outputs = {}
            for r in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    if name == "launch_mode":
                        if row == "D2":
                            vals = [r, 2, 3, 7, 1, 1, 1, -1, int(test["launch"]["grid_size"]), 1]
                        else:
                            vals = [r, 2, 3, 7, 1, 1, -1, -1, int(test["launch"]["num_sm"]), 0]
                        tensor = judge._pack_int32(vals)
                    elif name == "copy_launch_mode":
                        vals = [r, 2, 3, 7, 1, 1, -1, -1, test["ranks"], 0]
                        tensor = judge._pack_int32(vals)
                    else:
                        tensor = expected_per_rank[r][name]
                    if tid in test_overrides:
                        tensor = test_overrides[tid](rep, r, name, tensor)
                    digest = _write_tensor_blob(tdir, r, name, tensor)
                    key = f"rank{r}/{name}"
                    outputs[key] = digest
                    distinct[key][digest] += 1
            runs.append({
                "status": "ok",
                "exit_code": 0,
                "wall_time_s": 1.0,
                "rank_status": ["ok", "ok"],
                "outputs": outputs,
            })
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
            "distinct": {k: dict(v) for k, v in distinct.items()},
            "wall_time_s": 3.0,
        }
        if test["launcher"] == judge.LOGICAL_LAUNCHER and tid not in drop_logical_meta_for:
            meta["topology"] = "logical-nodes"
            meta["logical_nodes"] = test["logical_nodes"]
            meta["local_ranks"] = test["ranks"] // test["logical_nodes"]
        if tid not in drop_platform_for:
            plat = platform_record(test)
            if tid in atomic_overrides:
                plat["cudaDevP2PAttrNativeAtomicSupported"] = dict(atomic_overrides[tid])
            meta["platform"] = plat
        (tdir / "meta.json").write_text(json.dumps(meta))
        manifest_tests[tid] = "ok"

    manifest = {
        "batch_id": batch["batch_id"],
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": manifest_tests,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    if not omit_done:
        (bundle / "DONE").write_text("")
    return bundle


class BatchSchemaTests(unittest.TestCase):
    def test_batch_matches_generator_and_loads(self):
        generated = judge.build_batch_spec()
        on_disk = json.loads((BATCH_DIR / "batch.json").read_text())
        self.assertEqual(on_disk, generated)

        loaded = gpurun_run.load_batch(BATCH_DIR)
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["batch_id"], "moe-a2a-002")
        self.assertEqual(loaded["mode"], "dist")
        self.assertEqual(loaded["supersedes"], "moe-a2a-001")
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})

        expected_ids = [
            "d1/original/one_node/normal",
            "d1/original/one_node/boundary",
            "d1/original/logical_nodes/normal",
            "d1/original/logical_nodes/boundary",
            "d1/fixed/one_node/normal",
            "d1/fixed/one_node/boundary",
            "d1/fixed/logical_nodes/normal",
            "d1/fixed/logical_nodes/boundary",
            "d2/original/normal",
            "d2/original/boundary",
            "d2/aligned/normal",
            "d2/aligned/boundary",
        ]
        self.assertEqual([t["id"] for t in loaded["tests"]], expected_ids)
        for test in loaded["tests"]:
            self.assertEqual(test["ranks"], 2)
            self.assertEqual(test["repeats"], 3)
            self.assertEqual(test["launch"]["rounds"], 2)
            self.assertEqual(test["entry"], judge.ENTRY)
            self.assertIn(test["id"], judge.PREDICTED_VERDICTS)
            judge._regenerate_input_map(test)

    def test_tests_and_pins_match_superseded_batch(self):
        prev_batch = json.loads((BATCH_DIR.parent / "moe-a2a-001" / "batch.json").read_text())
        curr_batch = json.loads((BATCH_DIR / "batch.json").read_text())
        self.assertEqual(curr_batch["protocol"], prev_batch["protocol"])
        self.assertEqual(curr_batch["mode"], prev_batch["mode"])
        self.assertEqual(curr_batch["requires"], prev_batch["requires"])
        self.assertEqual(curr_batch["timeout_s"], prev_batch["timeout_s"])
        self.assertEqual(len(curr_batch["tests"]), len(prev_batch["tests"]))
        for curr_t, prev_t in zip(curr_batch["tests"], prev_batch["tests"]):
            curr_norm = dict(curr_t)
            prev_norm = dict(prev_t)
            self.assertEqual(curr_norm.pop("entry"), "experiments/interp_gpu/batches/moe-a2a-002/harness.py::run")
            self.assertEqual(prev_norm.pop("entry"), "experiments/interp_gpu/batches/moe-a2a-001/harness.py::run")
            self.assertEqual(curr_norm, prev_norm)

    def test_notes_and_wording_hygiene(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        notes_text = "\n".join(batch["notes"])
        self.assertIn("Matching repeats do not show race freedom", notes_text)
        self.assertIn("Predicted verdicts", notes_text)

        readme = (BATCH_DIR / "README.md").read_text()
        self.assertIn("Matching repeats do not show race freedom", readme)

        forbidden = "b" + "ug"
        leaks = ("/" + "home/", "/" + "tmp/", "/" + "users/")
        for name in ("batch.json", "README.md", "harness.py", "judge.py", "test_moe_a2a_002.py"):
            text = (BATCH_DIR / name).read_text().lower()
            self.assertNotIn(forbidden, text, f"forbidden wording found in {name}")
            for leak in leaks:
                self.assertNotIn(leak, text, f"local path leak {leak!r} found in {name}")

    def test_a8_classification_matches_k11_usage(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        by_id = {t["id"]: t for t in batch["tests"]}
        for tid in ("d1/original/one_node/normal", "d1/original/one_node/boundary"):
            self.assertTrue(test_cites_a8(batch, by_id[tid]), tid)
        for tid in (
            "d1/original/logical_nodes/normal",
            "d1/original/logical_nodes/boundary",
            "d1/fixed/one_node/normal",
            "d1/fixed/one_node/boundary",
            "d1/fixed/logical_nodes/normal",
            "d1/fixed/logical_nodes/boundary",
        ):
            self.assertFalse(test_cites_a8(batch, by_id[tid]), tid)
        for tid in ("d2/original/normal", "d2/original/boundary", "d2/aligned/normal", "d2/aligned/boundary"):
            self.assertTrue(test_cites_a8(batch, by_id[tid]), tid)


class SourcePinTests(unittest.TestCase):
    def test_vendored_files_match_pinned_sha256(self):
        harness.verify_pinned_file(harness.D1_ORIG_PATH, harness.D1_ORIG_SHA256, "D1 original")
        harness.verify_pinned_file(harness.D1_FIXED_PATH, harness.D1_FIXED_SHA256, "D1 fixed")
        harness.verify_pinned_file(harness.D2_ORIG_PATH, harness.D2_ORIG_SHA256, "D2 original")
        harness.verify_pinned_file(harness.D2_ALIGNED_PATH, harness.D2_ALIGNED_SHA256, "D2 aligned")

    def test_corrupted_sha256_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            harness.verify_pinned_file(harness.D1_FIXED_PATH, "0" * 64, "D1 fixed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            harness.verify_pinned_file(harness.D2_ALIGNED_PATH, "f" * 64, "D2 aligned")

        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "utils.py"
            stub.write_text("# tampered\n")
            mod = types.ModuleType("triton_dist.utils")
            mod.__file__ = str(stub)
            with self.assertRaisesRegex(ValueError, "differs from Triton-distributed 7908e4ea"):
                harness.verify_pinned_module(mod, harness.UTILS_SHA256, "triton_dist/utils.py")

    def test_verify_pinned_module_rejects_non_module_and_missing_file(self):
        def shadowing_fn():
            return None

        with self.assertRaisesRegex(TypeError, "is not a module"):
            harness.verify_pinned_module(
                shadowing_fn, harness.D1_ORIG_SHA256, "triton_dist/kernels/nvidia/all_to_all_single_2d.py"
            )
        no_file_mod = types.ModuleType("triton_dist.kernels.nvidia.all_to_all_single_2d")
        with self.assertRaisesRegex(ValueError, "no __file__"):
            harness.verify_pinned_module(
                no_file_mod, harness.D1_ORIG_SHA256, "triton_dist/kernels/nvidia/all_to_all_single_2d.py"
            )


class ReferenceTests(unittest.TestCase):
    def test_aligned_scan_empty_row_and_reuse(self):
        # W=2, ne=3, A=4 with empty expert 0: [0, 0, 1, 2, 2, 1] -> [0, 0, 4, 5, 8, 10]
        self.assertEqual(
            judge._aligned_excl_scan([0, 0, 1, 2, 2, 1], 3, 2, 4),
            [0, 0, 4, 5, 8, 10],
        )
        self.assertEqual(
            judge._aligned_excl_scan([1, 2, 0, 1, 2, 0], 3, 2, 4),
            [0, 1, 4, 4, 8, 10],
        )
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        by_id = {t["id"]: t for t in batch["tests"]}
        exp_orig = judge.expected_d2_outputs(by_id["d2/original/boundary"])
        exp_algn = judge.expected_d2_outputs(by_id["d2/aligned/boundary"])
        self.assertEqual(judge._unpack_int32(exp_orig[0]["d2_meta"]), [2, 11, 10, 2])
        self.assertEqual(judge._unpack_int32(exp_algn[0]["d2_meta"]), [3, 11, 10, 2])
        self.assertEqual(judge._unpack_int32(exp_algn[1]["d2_meta"]), [3, 10, 11, 2])
        self.assertEqual(judge._unpack_int32(exp_algn[0]["offsets_r0"]), [0, 0, 4, 5, 8, 10])
        self.assertEqual(judge._unpack_int32(exp_algn[0]["offsets_r1"]), [0, 2, 4, 5, 8, 8])
        # Round 0 and round 1 outputs are distinct (positive vs negative exact integer payloads).
        self.assertNotEqual(exp_algn[0]["out_r0"].data, exp_algn[0]["out_r1"].data)


class HarnessTests(unittest.TestCase):
    def _drive_d1(self, test_id, rank, *, harness_mod=None, shadow_attrs=()):
        target_harness = harness if harness_mod is None else harness_mod
        shadow_set = set(shadow_attrs)
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        test = next(t for t in batch["tests"] if t["id"] == test_id)
        launch = test["launch"]
        is_logical = test["launcher"] == judge.LOGICAL_LAUNCHER
        local_world = 1 if is_logical else 2
        local_rank = 0 if is_logical else rank
        expected = judge.expected_d1_outputs(test)[rank]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_files = {}
            for name in ("utils.py", "common_ops.py", "d1_inst.py"):
                p = tmp_path / name
                p.write_text(f"# stub {name}\n")
                stub_files[name] = (p, sha256(p.read_bytes()).hexdigest())

            fake_torch = _make_fake_torch(cur_device=local_rank)
            triton_mod = types.ModuleType("triton")
            triton_mod.__version__ = "3.7.1"
            triton_mod.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()

            td_pkg = types.ModuleType("triton_dist")
            td_kernels = types.ModuleType("triton_dist.kernels")
            td_nvidia = types.ModuleType("triton_dist.kernels.nvidia")
            td_pkg.kernels = td_kernels
            td_kernels.nvidia = td_nvidia

            td_utils = types.ModuleType("triton_dist.utils")
            td_utils.__file__ = str(stub_files["utils.py"][0])
            td_utils.support_launch_cooperative_grid = lambda: True
            td_utils.launch_cooperative_grid_options = lambda: {"launch_cooperative_grid": True}
            td_utils.initialize_distributed = lambda: types.SimpleNamespace(rank=lambda: rank, size=lambda: 2)
            td_utils.finalize_distributed = lambda: None
            td_utils.nvshmem_barrier_all_on_stream = lambda *a, **k: None

            common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
            common_ops.__file__ = str(stub_files["common_ops.py"][0])

            d1_inst = types.ModuleType("triton_dist.kernels.nvidia.all_to_all_single_2d")
            d1_inst.__file__ = str(stub_files["d1_inst.py"][0])

            def _shadow_fn(*a, **k):
                raise AssertionError("parent-package function must not be bound as submodule")

            # Simulate parent-package attributes exporting functions with the same name as submodules.
            td_pkg.utils = _shadow_fn if "utils" in shadow_set else td_utils
            td_nvidia.common_ops = _shadow_fn if "common_ops" in shadow_set else common_ops
            td_nvidia.all_to_all_single_2d = (
                _shadow_fn if "all_to_all_single_2d" in shadow_set else d1_inst
            )

            send_kernel = _FakeKernel(compiled_coop=False)
            copy_kernel = _FakeKernel(compiled_coop=False)

            # Build fake loaded D1 module replicating the exact host branch logic.
            d1_mod = types.ModuleType("fake_d1")
            d1_mod.all_to_all_single_2d_kernel = send_kernel
            d1_mod.cp_from_recv_buf = copy_kernel
            d1_mod.nvshmem_barrier_all_on_stream = td_utils.nvshmem_barrier_all_on_stream

            class FakeCtx:
                def __init__(self, max_m, hidden_dim, rank, world_size, dtype, local_world_size=8):
                    self.max_m = max_m
                    self.hidden_dim = hidden_dim
                    self.rank = rank
                    self.world_size = world_size
                    self.local_world_size = local_world_size
                    self.finalized = False

                def finalize(self):
                    self.finalized = True

            d1_mod.AllToAllSingle2DContext = FakeCtx

            call_idx = [0]

            def fake_all_to_all_single_2d(ctx, inp, out_view, in_splits, out_splits, num_sm):
                d1_mod.all_to_all_single_2d_kernel[(num_sm,)](num_warps=32)
                if launch["variant"] == "fixed":
                    is_intra = False
                    d1_mod.nvshmem_barrier_all_on_stream()
                else:
                    is_intra = ctx.world_size <= ctx.local_world_size
                    if not is_intra:
                        d1_mod.nvshmem_barrier_all_on_stream()
                d1_mod.cp_from_recv_buf[(ctx.world_size,)](IS_INTRA_NODE=is_intra, num_warps=32)
                if launch["variant"] == "fixed":
                    d1_mod.nvshmem_barrier_all_on_stream()
                call_idx[0] += 1
                n_recv = sum(out_splits.data)
                out_view.copy_([[1] * ctx.hidden_dim for _ in range(n_recv)])
                return out_view

            d1_mod.all_to_all_single_2d = fake_all_to_all_single_2d

            reg_inputs = judge._regenerate_input_map(test)
            inputs = {
                "tokens_r0": _FakeTensor(judge._unpack_int8_3d(reg_inputs["tokens_r0"], test["inputs"][0]["shape"]), "int8"),
                "tokens_r1": _FakeTensor(judge._unpack_int8_3d(reg_inputs["tokens_r1"], test["inputs"][1]["shape"]), "int8"),
            }
            outputs = {
                "topology": _FakeTensor([0] * 6, "int32"),
                "launch_mode": _FakeTensor([0] * 10, "int32"),
                "copy_launch_mode": _FakeTensor([0] * 10, "int32"),
                "d1_path": _FakeTensor([0] * 4, "int32"),
                "out_r0": _FakeTensor(_make_zeros((launch["max_out_rows"], launch["hidden_dim"])), "bf16"),
                "out_r1": _FakeTensor(_make_zeros((launch["max_out_rows"], launch["hidden_dim"])), "bf16"),
            }

            fake_mods = {
                "torch": fake_torch,
                "triton": triton_mod,
                "triton_dist": td_pkg,
                "triton_dist.utils": td_utils,
                "triton_dist.kernels": td_kernels,
                "triton_dist.kernels.nvidia": td_nvidia,
                "triton_dist.kernels.nvidia.common_ops": common_ops,
                "triton_dist.kernels.nvidia.all_to_all_single_2d": d1_inst,
            }
            env = {
                "RANK": str(rank),
                "WORLD_SIZE": "2",
                "LOCAL_RANK": str(local_rank),
                "LOCAL_WORLD_SIZE": str(local_world),
            }
            with mock.patch.dict(sys.modules, fake_mods), \
                 mock.patch.dict(os.environ, env), \
                 mock.patch.object(target_harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                 mock.patch.object(target_harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                 mock.patch.object(target_harness, "D1_ORIG_SHA256", stub_files["d1_inst.py"][1]), \
                 mock.patch.object(target_harness, "load_pinned_module", return_value=d1_mod):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    target_harness.run(rank, 2, inputs, outputs, launch)

            self.assertEqual(outputs["topology"].data, judge._unpack_int32(expected["topology"]))
            self.assertEqual(outputs["d1_path"].data, judge._unpack_int32(expected["d1_path"]))
            self.assertEqual(outputs["launch_mode"].data, [rank, 2, 3, 7, 1, 1, -1, -1, launch["num_sm"], 0])
            self.assertEqual(outputs["copy_launch_mode"].data, [rank, 2, 3, 7, 1, 1, -1, -1, 2, 0])
            # Original bindings were restored after run.
            self.assertIs(d1_mod.all_to_all_single_2d_kernel, send_kernel)
            self.assertIs(d1_mod.cp_from_recv_buf, copy_kernel)

    def test_d1_harness_paths_both_ranks(self):
        for tid in (
            "d1/original/one_node/normal",
            "d1/original/logical_nodes/boundary",
            "d1/fixed/one_node/boundary",
            "d1/fixed/logical_nodes/normal",
        ):
            for rank in (0, 1):
                with self.subTest(test=tid, rank=rank):
                    self._drive_d1(tid, rank)

    def test_d1_original_loads_submodule_when_parent_package_exports_function(self):
        """Regression for #1961/#1976: parent package attribute shadowing must not break D1 pin verification."""
        for shadow_attrs in (
            ("all_to_all_single_2d",),
            ("utils", "common_ops", "all_to_all_single_2d"),
        ):
            for tid in ("d1/original/one_node/normal", "d1/original/logical_nodes/boundary"):
                for rank in (0, 1):
                    with self.subTest(shadow_attrs=shadow_attrs, test=tid, rank=rank):
                        self._drive_d1(tid, rank, shadow_attrs=shadow_attrs)

    def test_real_on_disk_package_shadowed_submodule_import(self):
        """Verify importlib.import_module resolves the submodule on a real package tree exporting the function."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "triton_dist"
            nv = pkg / "kernels" / "nvidia"
            nv.mkdir(parents=True)
            (pkg / "__init__.py").write_text("")
            (pkg / "kernels" / "__init__.py").write_text("")
            d1_file = nv / "all_to_all_single_2d.py"
            d1_file.write_text("def all_to_all_single_2d():\n    return 'fn'\n")
            (nv / "__init__.py").write_text(
                "from .all_to_all_single_2d import all_to_all_single_2d\n"
            )
            expected_sha = sha256(d1_file.read_bytes()).hexdigest()

            saved_mods = {
                k: sys.modules.pop(k)
                for k in list(sys.modules)
                if k == "triton_dist" or k.startswith("triton_dist.")
            }
            sys.path.insert(0, str(root))
            try:
                importlib.invalidate_caches()
                loaded_mod = harness.import_installed_module(
                    "triton_dist.kernels.nvidia.all_to_all_single_2d"
                )
                parent_pkg = sys.modules["triton_dist.kernels.nvidia"]
                # Confirm the parent package attribute is indeed the shadowing function.
                self.assertTrue(callable(parent_pkg.all_to_all_single_2d))
                self.assertNotIsInstance(parent_pkg.all_to_all_single_2d, types.ModuleType)
                # Confirm import_installed_module returned the actual submodule with __file__.
                self.assertIsInstance(loaded_mod, types.ModuleType)
                self.assertEqual(Path(loaded_mod.__file__).resolve(), d1_file.resolve())
                self.assertEqual(
                    harness.verify_pinned_module(
                        loaded_mod, expected_sha, "triton_dist/kernels/nvidia/all_to_all_single_2d.py"
                    ),
                    expected_sha,
                )
            finally:
                sys.path.remove(str(root))
                for k in list(sys.modules):
                    if k == "triton_dist" or k.startswith("triton_dist."):
                        sys.modules.pop(k, None)
                sys.modules.update(saved_mods)

    def _drive_d2(self, test_id, rank, *, shadow_parent_attrs=False):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        test = next(t for t in batch["tests"] if t["id"] == test_id)
        launch = test["launch"]
        expected = judge.expected_d2_outputs(test)[rank]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_files = {}
            for name in ("utils.py", "common_ops.py", "d2_inst.py"):
                p = tmp_path / name
                p.write_text(f"# stub {name}\n")
                stub_files[name] = (p, sha256(p.read_bytes()).hexdigest())

            fake_torch = _make_fake_torch(cur_device=rank)
            triton_mod = types.ModuleType("triton")
            triton_mod.__version__ = "3.7.1"

            td_pkg = types.ModuleType("triton_dist")
            td_kernels = types.ModuleType("triton_dist.kernels")
            td_nvidia = types.ModuleType("triton_dist.kernels.nvidia")
            td_pkg.kernels = td_kernels
            td_kernels.nvidia = td_nvidia

            td_utils = types.ModuleType("triton_dist.utils")
            td_utils.__file__ = str(stub_files["utils.py"][0])
            td_utils.support_launch_cooperative_grid = lambda: True
            td_utils.launch_cooperative_grid_options = lambda: {"launch_cooperative_grid": True}
            td_utils.initialize_distributed = lambda: types.SimpleNamespace(rank=lambda: rank, size=lambda: 2)
            td_utils.finalize_distributed = lambda: None
            td_utils.nvshmem_barrier_all_on_stream = lambda *a, **k: None

            common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
            common_ops.__file__ = str(stub_files["common_ops.py"][0])

            d2_inst = types.ModuleType("triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset")
            d2_inst.__file__ = str(stub_files["d2_inst.py"][0])

            if shadow_parent_attrs:
                td_pkg.utils = lambda *a, **k: None
                td_nvidia.common_ops = lambda *a, **k: None
                td_nvidia.all_to_all_vdev_2d_offset = lambda *a, **k: None
            else:
                td_pkg.utils = td_utils
                td_nvidia.common_ops = common_ops
                td_nvidia.all_to_all_vdev_2d_offset = d2_inst

            d2_kernel = _FakeKernel(compiled_coop=True)
            d2_mod = types.ModuleType("fake_d2")
            d2_mod.all_to_all_v_2d_kernel = d2_kernel

            psum_elems = judge._expected_d2_partial_sum_elems(launch["variant"], 2, launch["ne"])
            nsplits = 2 * launch["ne"]

            class FakeD2Ctx:
                def __init__(self):
                    self.data_meta_buf = _FakeTensor([99] * 16, "bf16")
                    self.partial_sum_buf = _FakeTensor([0] * psum_elems, "int32")
                    self.local_offset_buf = _FakeTensor([0] * nsplits, "int32")
                    self.finalized = False

                def finalize(self):
                    self.finalized = True

            d2_mod.create_context = lambda **kw: FakeD2Ctx()
            call_idx = [0]

            def fake_vdev(ctx, **kw):
                d2_mod.all_to_all_v_2d_kernel[(kw["grid_size"],)](
                    **td_utils.launch_cooperative_grid_options(), num_warps=32
                )
                r_idx = call_idx[0]
                call_idx[0] += 1
                off_key = "offsets_r0" if r_idx == 0 else "offsets_r1"
                ctx.local_offset_buf.copy_(judge._unpack_int32(expected[off_key]))
                ntok = judge._unpack_int32(expected["d2_meta"])[1 + r_idx]
                return kw["output"], _FakeTensor(ntok, "int32")

            d2_mod.all_to_all_vdev_2d = fake_vdev

            reg_inputs = judge._regenerate_input_map(test)
            inputs = {
                "tokens_r0": _FakeTensor(judge._unpack_int8_3d(reg_inputs["tokens_r0"], test["inputs"][0]["shape"]), "int8"),
                "tokens_r1": _FakeTensor(judge._unpack_int8_3d(reg_inputs["tokens_r1"], test["inputs"][1]["shape"]), "int8"),
            }
            outputs = {
                "topology": _FakeTensor([0] * 6, "int32"),
                "launch_mode": _FakeTensor([0] * 10, "int32"),
                "d2_meta": _FakeTensor([0] * 4, "int32"),
                "offsets_r0": _FakeTensor([0] * nsplits, "int32"),
                "offsets_r1": _FakeTensor([0] * nsplits, "int32"),
                "out_r0": _FakeTensor(_make_zeros((launch["max_out_tokens"], launch["token_len"])), "bf16"),
                "out_r1": _FakeTensor(_make_zeros((launch["max_out_tokens"], launch["token_len"])), "bf16"),
            }

            fake_mods = {
                "torch": fake_torch,
                "triton": triton_mod,
                "triton_dist": td_pkg,
                "triton_dist.utils": td_utils,
                "triton_dist.kernels": td_kernels,
                "triton_dist.kernels.nvidia": td_nvidia,
                "triton_dist.kernels.nvidia.common_ops": common_ops,
                "triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset": d2_inst,
            }
            env = {
                "RANK": str(rank),
                "WORLD_SIZE": "2",
                "LOCAL_RANK": str(rank),
                "LOCAL_WORLD_SIZE": "2",
            }
            with mock.patch.dict(sys.modules, fake_mods), \
                 mock.patch.dict(os.environ, env), \
                 mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                 mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                 mock.patch.object(harness, "D2_ORIG_SHA256", stub_files["d2_inst.py"][1]), \
                 mock.patch.object(harness, "load_pinned_module", return_value=d2_mod):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    harness.run(rank, 2, inputs, outputs, launch)

            self.assertEqual(outputs["topology"].data, judge._unpack_int32(expected["topology"]))
            self.assertEqual(outputs["d2_meta"].data, judge._unpack_int32(expected["d2_meta"]))
            self.assertEqual(outputs["offsets_r0"].data, judge._unpack_int32(expected["offsets_r0"]))
            self.assertEqual(outputs["offsets_r1"].data, judge._unpack_int32(expected["offsets_r1"]))
            self.assertEqual(outputs["launch_mode"].data, [rank, 2, 3, 7, 1, 1, 1, -1, launch["grid_size"], 1])
            self.assertIs(d2_mod.all_to_all_v_2d_kernel, d2_kernel)

    def test_d2_harness_paths_both_ranks(self):
        for tid in ("d2/original/normal", "d2/original/boundary", "d2/aligned/boundary"):
            for rank in (0, 1):
                with self.subTest(test=tid, rank=rank):
                    self._drive_d2(tid, rank)

    def test_d2_original_loads_submodule_when_parent_package_exports_function(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                self._drive_d2("d2/original/normal", rank, shadow_parent_attrs=True)

    def test_harness_rejects_bad_arguments(self):
        with self.assertRaisesRegex(ValueError, "unsupported row"):
            harness.run(0, 2, {}, {}, {"row": "D3"})
        with self.assertRaisesRegex(ValueError, "unsupported D1 variant"):
            harness.run(0, 2, {}, {}, {"row": "D1", "variant": "bogus", "rounds": 2})
        with self.assertRaisesRegex(ValueError, "single-node launch"):
            with mock.patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "1", "LOCAL_RANK": "0"}):
                harness.run(1, 2, {}, {}, {"row": "D2", "variant": "aligned", "rounds": 2})


class JudgeTests(unittest.TestCase):
    def test_clean_bundle_passes_and_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertTrue(report["passed"], report)
            self.assertEqual(report["rows"]["D1"]["verdict"], "pass")
            self.assertEqual(report["rows"]["D2"]["verdict"], "pass")
            md = judge.render_markdown(report)
            self.assertIn("matching repeats do not show race freedom", md.lower())
            self.assertIn("d2/aligned/boundary", md)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle), "--request-commit", SAMPLE_COMMIT])
            self.assertEqual(rc, 0)

    def test_perturbed_output_fails_with_exit_1(self):
        def flip_one_word(rep, rank, name, tensor):
            if rank == 1 and name == "out_r1":
                data = bytearray(tensor.data)
                data[0] ^= 0x01
                return tensorfile.Tensor(tensor.dtype, tensor.shape, bytes(data))
            return tensor

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, test_overrides={"d1/fixed/logical_nodes/boundary": flip_one_word})
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["passed"])
            rec = next(t for t in report["tests"] if t["id"] == "d1/fixed/logical_nodes/boundary")
            self.assertEqual(rec["verdict"], "mismatch")
            self.assertIn("value_mismatch", rec["classes"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle)])
            self.assertEqual(rc, 1)

    def test_non_bit_identical_repeat_fails_flaky_with_exit_1(self):
        def perturb_repeat_2(rep, rank, name, tensor):
            if rep == 2 and rank == 0 and name == "out_r0":
                data = bytearray(tensor.data)
                data[2] ^= 0x04
                return tensorfile.Tensor(tensor.dtype, tensor.shape, bytes(data))
            return tensor

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, test_overrides={"d2/aligned/boundary": perturb_repeat_2})
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["passed"])
            rec = next(t for t in report["tests"] if t["id"] == "d2/aligned/boundary")
            self.assertEqual(rec["verdict"], "mismatch")
            self.assertIn("flaky", rec["classes"])
            self.assertTrue(rec["outputs"]["rank0/out_r0"]["flaky"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bundle)])
            self.assertEqual(rc, 1)

    def test_sentinel_output_classified(self):
        def leave_sentinel(rep, rank, name, tensor):
            if rank == 0 and name == "out_r0":
                return tensorfile.filled(tensor.dtype, tensor.shape, "0x7fcd")
            return tensor

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, test_overrides={"d1/fixed/one_node/normal": leave_sentinel})
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["passed"])
            rec = next(t for t in report["tests"] if t["id"] == "d1/fixed/one_node/normal")
            self.assertIn("sentinel", rec["classes"])

    def test_launch_mode_checks_enforced(self):
        def non_coop_d2(rep, rank, name, tensor):
            if rank == 0 and name == "launch_mode":
                return judge._pack_int32([rank, 2, 3, 2, 0, 0, -1, -1, 2, 0])
            return tensor

        def wrong_grid_d1(rep, rank, name, tensor):
            if rank == 1 and name == "copy_launch_mode":
                return judge._pack_int32([rank, 2, 3, 7, 1, 1, -1, -1, 4, 0])
            return tensor

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                test_overrides={
                    "d2/aligned/normal": non_coop_d2,
                    "d1/fixed/one_node/normal": wrong_grid_d1,
                },
            )
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["passed"])
            rec_d2 = next(t for t in report["tests"] if t["id"] == "d2/aligned/normal")
            rec_d1 = next(t for t in report["tests"] if t["id"] == "d1/fixed/one_node/normal")
            self.assertIn("launch_mode", rec_d2["classes"])
            self.assertIn("launch_mode", rec_d1["classes"])

    def test_a8_failure_detected_for_d1_intra_and_d2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                atomic_overrides={
                    "d1/original/one_node/normal": {"0->1": False, "1->0": True},
                    "d2/aligned/boundary": {"0->1": True, "1->0": False},
                },
            )
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["passed"])
            rec_d1 = next(t for t in report["tests"] if t["id"] == "d1/original/one_node/normal")
            rec_d2 = next(t for t in report["tests"] if t["id"] == "d2/aligned/boundary")
            self.assertIn("platform_a8", rec_d1["classes"])
            self.assertIn("platform_a8", rec_d2["classes"])

    def test_dl03_and_env_and_logical_meta_errors_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, drop_platform_for=("d2/aligned/normal",))
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle)
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                self.assertEqual(judge.main([str(bundle)]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, omit_done=True)
            with self.assertRaisesRegex(judge.BundleError, "DONE"):
                judge.judge_bundle(BATCH_DIR, bundle)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                env_override={"gpus": [{"name": "NVIDIA A100", "sm": 80}, {"name": "NVIDIA A100", "sm": 80}]},
            )
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, drop_logical_meta_for=("d1/fixed/logical_nodes/normal",))
            with self.assertRaisesRegex(judge.BundleError, "logical-nodes"):
                judge.judge_bundle(BATCH_DIR, bundle)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, request_commit=SAMPLE_COMMIT)
            with self.assertRaisesRegex(judge.BundleError, "request_commit mismatch"):
                judge.judge_bundle(BATCH_DIR, bundle, request_commit="b" * 40)


if __name__ == "__main__":
    unittest.main()
