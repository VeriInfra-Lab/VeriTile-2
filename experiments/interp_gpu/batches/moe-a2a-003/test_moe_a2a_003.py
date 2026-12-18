#!/usr/bin/env python3
"""CPU-only self-tests for protocol-1 GPU batch `moe-a2a-003` (Issue #2076; Refs #2014).

No GPU, torch, triton, or triton_dist installation required.
"""
import ast
from collections import Counter, defaultdict
import contextlib
import copy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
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
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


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


def _apply_peer_r1_overwrite(test, dst_rank, ref_out_r0):
    """Overwrite peer's overlapping round-0 rows in `out_r0` with peer's round-1 rows."""
    rows = judge._unpack_bf16_rows(ref_out_r0)
    cands = judge.expected_round1_overwrite_candidates(test, dst_rank)
    for row_idx, cand in enumerate(cands):
        if cand is not None and cand["src_rank"] != dst_rank:
            rows[row_idx] = list(cand["words"])
    flat = [w for row in rows for w in row]
    return tensorfile.Tensor(
        "bf16",
        tuple(ref_out_r0.shape),
        struct.pack(f"<{len(flat)}H", *flat),
    )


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
        tdir = bundle / tid
        tdir.mkdir(parents=True, exist_ok=True)
        expected_per_rank = judge.expected_d1_outputs(test)
        runs = []
        distinct = defaultdict(Counter)
        for rep in range(test["repeats"]):
            outputs = {}
            for r in range(test["ranks"]):
                for spec in test["outputs"]:
                    name = spec["name"]
                    if name == "launch_mode":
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
            "wall_time_s": 10.0,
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
        self.assertEqual(loaded["batch_id"], "moe-a2a-003")
        self.assertEqual(loaded["mode"], "dist")
        self.assertIsNone(loaded["supersedes"])
        self.assertEqual(loaded["requires"], {"sm": 90, "gpus": 2, "nodes": 1, "env": "triton-dist"})
        self.assertEqual(loaded["timeout_s"], 1200)

        expected_ids = [
            "d1/original/one_node/normal",
            "d1/original/one_node/boundary",
            "d1/original/logical_nodes/normal",
            "d1/original/logical_nodes/boundary",
            "d1/trailing_only/one_node/normal",
            "d1/trailing_only/one_node/boundary",
            "d1/trailing_only/logical_nodes/normal",
            "d1/trailing_only/logical_nodes/boundary",
            "d1/fixed/logical_nodes/normal",
            "d1/fixed/logical_nodes/boundary",
        ]
        self.assertEqual([t["id"] for t in loaded["tests"]], expected_ids)
        for test in loaded["tests"]:
            self.assertEqual(test["ranks"], 2)
            self.assertEqual(test["repeats"], 10)
            self.assertGreaterEqual(test["repeats"], 10)
            self.assertEqual(test["launch"]["rounds"], 2)
            self.assertEqual(test["entry"], judge.ENTRY)
            self.assertIn(test["id"], judge.PREDICTED_VERDICTS)
            judge._regenerate_input_map(test)

    def test_d1_inputs_shapes_and_seeds_match_moe_a2a_002(self):
        prev_batch = json.loads((BATCH_DIR.parent / "moe-a2a-002" / "batch.json").read_text())
        curr_batch = json.loads((BATCH_DIR / "batch.json").read_text())
        prev_by_id = {t["id"]: t for t in prev_batch["tests"]}
        for test in curr_batch["tests"]:
            ref_id = test["id"].replace("/trailing_only/", "/original/")
            prev_t = prev_by_id[ref_id]
            self.assertEqual(test["inputs"], prev_t["inputs"], test["id"])
            self.assertEqual(test["outputs"], prev_t["outputs"], test["id"])
            self.assertEqual(test["launcher"], prev_t["launcher"], test["id"])
            self.assertEqual(test.get("logical_nodes"), prev_t.get("logical_nodes"), test["id"])
            curr_launch = dict(test["launch"])
            prev_launch = dict(prev_t["launch"])
            curr_launch.pop("variant")
            prev_launch.pop("variant")
            self.assertEqual(curr_launch, prev_launch, test["id"])

    def test_notes_setup_statement_and_wording_hygiene(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        notes_text = "\n".join(batch["notes"])
        self.assertIn("Matching repeats do not show race freedom", notes_text)
        self.assertIn("Predicted verdicts", notes_text)
        self.assertIn("One physical host, one idle NVLink pair of two H800 GPUs (sm_90)", notes_text)

        readme = (BATCH_DIR / "README.md").read_text()
        self.assertIn("Matching repeats do not show race freedom", readme)
        self.assertIn(
            "One physical host, one idle NVLink pair of two H800 GPUs (sm_90), with **two logical nodes** "
            "(launcher `triton-dist-logical-nodes`, `logical_nodes` 2, `local_ranks` 1, context built with "
            "`local_world_size = 1`). There is no physical inter-node run, and the batch claims no "
            "inter-node coverage. Environment `triton-dist` at `7908e4ea`, as pinned in `moe-a2a-002`.",
            readme,
        )

        forbidden_words = ("b" + "ug", "def" + "ect")
        leaks = ("/" + "home/", "/" + "tmp/", "/" + "users/")
        files_to_check = [
            BATCH_DIR / "batch.json",
            BATCH_DIR / "README.md",
            BATCH_DIR / "harness.py",
            BATCH_DIR / "judge.py",
            BATCH_DIR / "test_moe_a2a_003.py",
            BATCH_DIR / "all_to_all_single_2d_trailing_only.patch",
            harness.D1_TRAILING_ONLY_PATH,
            harness.D1_TRAILING_ONLY_PATH.with_name(harness.D1_TRAILING_ONLY_PATH.name + ".attribution"),
        ]
        for path in files_to_check:
            text = path.read_text().lower()
            for word in forbidden_words:
                self.assertNotIn(word, text, f"forbidden wording {word!r} found in {path.name}")
            for leak in leaks:
                self.assertNotIn(leak, text, f"local path leak {leak!r} found in {path.name}")

    def test_a8_classification_matches_k11_usage(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        by_id = {t["id"]: t for t in batch["tests"]}
        for tid in (
            "d1/original/one_node/normal",
            "d1/original/one_node/boundary",
            "d1/trailing_only/one_node/normal",
            "d1/trailing_only/one_node/boundary",
        ):
            self.assertTrue(test_cites_a8(batch, by_id[tid]), tid)
        for tid in (
            "d1/original/logical_nodes/normal",
            "d1/original/logical_nodes/boundary",
            "d1/trailing_only/logical_nodes/normal",
            "d1/trailing_only/logical_nodes/boundary",
            "d1/fixed/logical_nodes/normal",
            "d1/fixed/logical_nodes/boundary",
        ):
            self.assertFalse(test_cites_a8(batch, by_id[tid]), tid)


class SourcePinAndMinimalPatchTests(unittest.TestCase):
    def test_vendored_files_and_patch_match_pinned_sha256(self):
        harness.verify_pinned_file(harness.D1_ORIG_PATH, harness.D1_ORIG_SHA256, "D1 original")
        harness.verify_pinned_file(
            harness.D1_TRAILING_ONLY_PATH, harness.D1_TRAILING_ONLY_SHA256, "D1 trailing_only"
        )
        harness.verify_pinned_file(
            harness.D1_TRAILING_ONLY_PATCH_PATH,
            harness.D1_TRAILING_ONLY_PATCH_SHA256,
            "D1 trailing_only patch",
        )
        harness.verify_pinned_file(harness.D1_FIXED_PATH, harness.D1_FIXED_SHA256, "D1 fixed")

    def test_trailing_only_patch_applies_cleanly_and_matches_exact_sha256(self):
        orig_bytes = harness.D1_ORIG_PATH.read_bytes()
        expected_bytes = harness.D1_TRAILING_ONLY_PATH.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            target = tdir / "all_to_all_single_2d.py"
            target.write_bytes(orig_bytes)
            subprocess.run(
                ["git", "apply", "--no-index", str(harness.D1_TRAILING_ONLY_PATCH_PATH)],
                cwd=tdir,
                check=True,
                env={**os.environ, "GIT_CEILING_DIRECTORIES": str(tdir.resolve().parent)},
            )
            applied = target.read_bytes()
        self.assertEqual(applied, expected_bytes)
        self.assertEqual(sha256(applied).hexdigest(), harness.D1_TRAILING_ONLY_SHA256)

    def test_trailing_only_ast_delta_is_only_trailing_barrier(self):
        """AST proof that `trailing_only` adds ONLY the trailing barrier and keeps everything else identical."""
        orig_ast = ast.parse(harness.D1_ORIG_PATH.read_text())
        trail_ast = ast.parse(harness.D1_TRAILING_ONLY_PATH.read_text())

        mutated = copy.deepcopy(orig_ast)
        host_fns = [
            n for n in ast.walk(mutated)
            if isinstance(n, ast.FunctionDef) and n.name == "all_to_all_single_2d"
        ]
        self.assertEqual(len(host_fns), 1)
        host_fn = host_fns[0]
        new_body = []
        inserted = 0
        for stmt in host_fn.body:
            if isinstance(stmt, ast.Return) and ast.unparse(stmt) == "return output_tensor":
                new_body.append(ast.parse("nvshmem_barrier_all_on_stream()").body[0])
                inserted += 1
            new_body.append(stmt)
        self.assertEqual(inserted, 1)
        host_fn.body = new_body
        self.assertEqual(ast.dump(mutated), ast.dump(trail_ast))

    def test_harness_pins_every_triton_dist_import_with_64hex_constant(self):
        """Static check matching PR #2064 rules: direct import_module + immediate verify_pinned_module."""
        src = (BATCH_DIR / "harness.py").read_text()
        tree = ast.parse(src)
        const_strings = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    const_strings[stmt.targets[0].id] = stmt.value.value

        checked_imports = []

        def scan_block(stmts):
            for idx, stmt in enumerate(stmts):
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    val = stmt.value
                    if (
                        isinstance(val, ast.Call)
                        and isinstance(val.func, ast.Attribute)
                        and isinstance(val.func.value, ast.Name)
                        and val.func.value.id == "importlib"
                        and val.func.attr == "import_module"
                        and val.args
                        and isinstance(val.args[0], ast.Constant)
                        and isinstance(val.args[0].value, str)
                        and val.args[0].value.startswith("triton_dist")
                    ):
                        var_name = stmt.targets[0].id
                        self.assertLess(idx + 1, len(stmts), f"missing verify_pinned_module after {var_name}")
                        nxt = stmts[idx + 1]
                        self.assertIsInstance(nxt, ast.Expr)
                        self.assertIsInstance(nxt.value, ast.Call)
                        self.assertIsInstance(nxt.value.func, ast.Name)
                        self.assertEqual(nxt.value.func.id, "verify_pinned_module")
                        self.assertIsInstance(nxt.value.args[0], ast.Name)
                        self.assertEqual(nxt.value.args[0].id, var_name)
                        hash_node = nxt.value.args[1]
                        self.assertIsInstance(hash_node, ast.Name)
                        digest = const_strings.get(hash_node.id, "")
                        self.assertRegex(digest, HEX64_RE)
                        checked_imports.append((val.args[0].value, var_name, hash_node.id))
                for child_attr in ("body", "orelse", "finalbody"):
                    child = getattr(stmt, child_attr, None)
                    if isinstance(child, list):
                        scan_block(child)

        scan_block(tree.body)
        self.assertEqual(
            [m for m, _, _ in checked_imports],
            [
                "triton_dist.utils",
                "triton_dist.kernels.nvidia.common_ops",
                "triton_dist.kernels.nvidia.all_to_all_single_2d",
            ],
        )

    def test_corrupted_sha256_and_invalid_modules_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            harness.verify_pinned_file(harness.D1_TRAILING_ONLY_PATH, "0" * 64, "D1 trailing_only")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            harness.verify_pinned_file(harness.D1_TRAILING_ONLY_PATCH_PATH, "1" * 64, "D1 trailing_only patch")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            harness.verify_pinned_file(harness.D1_FIXED_PATH, "f" * 64, "D1 fixed")

        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "utils.py"
            stub.write_text("# tampered\n")
            mod = types.ModuleType("triton_dist.utils")
            mod.__file__ = str(stub)
            with self.assertRaisesRegex(ValueError, "differs from Triton-distributed 7908e4ea"):
                harness.verify_pinned_module(mod, harness.UTILS_SHA256, "triton_dist/utils.py")

        with self.assertRaisesRegex(TypeError, "is not a module"):
            harness.verify_pinned_module(
                lambda: None, harness.D1_ORIG_SHA256, "triton_dist/kernels/nvidia/all_to_all_single_2d.py"
            )
        no_file_mod = types.ModuleType("triton_dist.kernels.nvidia.all_to_all_single_2d")
        with self.assertRaisesRegex(ValueError, "no __file__"):
            harness.verify_pinned_module(
                no_file_mod, harness.D1_ORIG_SHA256, "triton_dist/kernels/nvidia/all_to_all_single_2d.py"
            )


class HarnessTests(unittest.TestCase):
    def _build_fake_env(self, test, rank, tmp_path, *, shadow_attrs=(), tamper_target=None):
        launch = test["launch"]
        shadow_set = set(shadow_attrs)
        is_logical = test["launcher"] == judge.LOGICAL_LAUNCHER
        local_world = 1 if is_logical else 2
        local_rank = 0 if is_logical else rank

        stub_files = {}
        for name in ("utils.py", "common_ops.py", "d1_inst.py"):
            p = tmp_path / name
            p.write_text(f"# stub {name}\n")
            stub_files[name] = (p, sha256(p.read_bytes()).hexdigest())
        if tamper_target in stub_files:
            stub_files[tamper_target][0].write_text("# tampered!\n")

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
        td_utils.initialize_distributed = mock.Mock(
            return_value=types.SimpleNamespace(rank=lambda: rank, size=lambda: 2)
        )
        td_utils.finalize_distributed = mock.Mock()
        td_utils.nvshmem_barrier_all_on_stream = lambda *a, **k: None

        common_ops = types.ModuleType("triton_dist.kernels.nvidia.common_ops")
        common_ops.__file__ = str(stub_files["common_ops.py"][0])

        d1_inst = types.ModuleType("triton_dist.kernels.nvidia.all_to_all_single_2d")
        d1_inst.__file__ = str(stub_files["d1_inst.py"][0])

        def _shadow_fn(*a, **k):
            raise AssertionError("parent-package function must not be bound as submodule")

        td_pkg.utils = _shadow_fn if "utils" in shadow_set else td_utils
        td_nvidia.common_ops = _shadow_fn if "common_ops" in shadow_set else common_ops
        td_nvidia.all_to_all_single_2d = (
            _shadow_fn if "all_to_all_single_2d" in shadow_set else d1_inst
        )

        send_kernel = _FakeKernel(compiled_coop=False)
        copy_kernel = _FakeKernel(compiled_coop=False)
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

        def fake_all_to_all_single_2d(ctx, inp, out_view, in_splits, out_splits, num_sm):
            d1_mod.all_to_all_single_2d_kernel[(num_sm,)](num_warps=32)
            variant = launch["variant"]
            if variant == "fixed":
                is_intra = False
                d1_mod.nvshmem_barrier_all_on_stream()
            else:
                is_intra = ctx.world_size <= ctx.local_world_size
                if not is_intra:
                    d1_mod.nvshmem_barrier_all_on_stream()
            d1_mod.cp_from_recv_buf[(ctx.world_size,)](IS_INTRA_NODE=is_intra, num_warps=32)
            if variant in ("trailing_only", "fixed"):
                d1_mod.nvshmem_barrier_all_on_stream()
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
        return stub_files, fake_mods, env, td_utils, d1_mod, send_kernel, copy_kernel, inputs, outputs

    def _drive_d1(self, test_id, rank, *, shadow_attrs=()):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        test = next(t for t in batch["tests"] if t["id"] == test_id)
        launch = test["launch"]
        expected = judge.expected_d1_outputs(test)[rank]

        with tempfile.TemporaryDirectory() as tmp:
            stub_files, fake_mods, env, _, d1_mod, send_kernel, copy_kernel, inputs, outputs = (
                self._build_fake_env(test, rank, Path(tmp), shadow_attrs=shadow_attrs)
            )
            with mock.patch.dict(sys.modules, fake_mods), \
                 mock.patch.dict(os.environ, env), \
                 mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                 mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                 mock.patch.object(harness, "D1_ORIG_SHA256", stub_files["d1_inst.py"][1]), \
                 mock.patch.object(harness, "load_pinned_module", return_value=d1_mod):
                with contextlib.redirect_stdout(io.StringIO()):
                    harness.run(rank, 2, inputs, outputs, launch)

            self.assertEqual(outputs["topology"].data, judge._unpack_int32(expected["topology"]))
            self.assertEqual(outputs["d1_path"].data, judge._unpack_int32(expected["d1_path"]))
            self.assertEqual(outputs["launch_mode"].data, [rank, 2, 3, 7, 1, 1, -1, -1, launch["num_sm"], 0])
            self.assertEqual(outputs["copy_launch_mode"].data, [rank, 2, 3, 7, 1, 1, -1, -1, 2, 0])
            self.assertIs(d1_mod.all_to_all_single_2d_kernel, send_kernel)
            self.assertIs(d1_mod.cp_from_recv_buf, copy_kernel)

    def test_d1_harness_paths_all_variants_and_ranks(self):
        for tid in (
            "d1/original/one_node/normal",
            "d1/original/logical_nodes/boundary",
            "d1/trailing_only/one_node/normal",
            "d1/trailing_only/one_node/boundary",
            "d1/trailing_only/logical_nodes/normal",
            "d1/trailing_only/logical_nodes/boundary",
            "d1/fixed/logical_nodes/normal",
            "d1/fixed/logical_nodes/boundary",
        ):
            for rank in (0, 1):
                with self.subTest(test=tid, rank=rank):
                    self._drive_d1(tid, rank)

    def test_d1_original_resists_parent_package_shadowing(self):
        for tid in ("d1/original/one_node/normal", "d1/original/logical_nodes/boundary"):
            for rank in (0, 1):
                with self.subTest(test=tid, rank=rank):
                    self._drive_d1(tid, rank, shadow_attrs=("utils", "common_ops", "all_to_all_single_2d"))

    def test_run_rejects_tampered_installed_and_vendored_sources_before_dist_init(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        by_id = {t["id"]: t for t in batch["tests"]}

        # 1. Tampered installed modules
        for tid, tamper_name, regex in (
            ("d1/original/logical_nodes/normal", "utils.py", r"triton_dist/utils\.py"),
            ("d1/trailing_only/logical_nodes/normal", "common_ops.py", r"common_ops\.py"),
            ("d1/original/logical_nodes/normal", "d1_inst.py", r"all_to_all_single_2d\.py"),
        ):
            with self.subTest(tamper=tamper_name), tempfile.TemporaryDirectory() as tmp:
                test = by_id[tid]
                stub_files, fake_mods, env, td_utils, _, _, _, inputs, outputs = (
                    self._build_fake_env(test, 0, Path(tmp), tamper_target=tamper_name)
                )
                with mock.patch.dict(sys.modules, fake_mods), \
                     mock.patch.dict(os.environ, env), \
                     mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                     mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                     mock.patch.object(harness, "D1_ORIG_SHA256", stub_files["d1_inst.py"][1]):
                    with self.assertRaisesRegex(ValueError, regex):
                        harness.run(0, 2, inputs, outputs, test["launch"])
                td_utils.initialize_distributed.assert_not_called()

        # 2. Tampered vendored trailing_only wrapper, patch, and fixed wrapper
        for tid, path_attr, label_re in (
            ("d1/trailing_only/logical_nodes/normal", "D1_TRAILING_ONLY_PATH", "D1 trailing_only SHA-256 mismatch"),
            ("d1/trailing_only/logical_nodes/normal", "D1_TRAILING_ONLY_PATCH_PATH", "D1 trailing_only patch SHA-256 mismatch"),
            ("d1/fixed/logical_nodes/normal", "D1_FIXED_PATH", "D1 fixed SHA-256 mismatch"),
        ):
            with self.subTest(tamper=path_attr), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                tampered_file = tmp_path / "tampered.py"
                tampered_file.write_text("# tampered vendored file\n")
                test = by_id[tid]
                stub_files, fake_mods, env, td_utils, _, _, _, inputs, outputs = (
                    self._build_fake_env(test, 0, tmp_path)
                )
                with mock.patch.dict(sys.modules, fake_mods), \
                     mock.patch.dict(os.environ, env), \
                     mock.patch.object(harness, "UTILS_SHA256", stub_files["utils.py"][1]), \
                     mock.patch.object(harness, "COMMON_OPS_SHA256", stub_files["common_ops.py"][1]), \
                     mock.patch.object(harness, path_attr, tampered_file):
                    with self.assertRaisesRegex(ValueError, label_re):
                        harness.run(0, 2, inputs, outputs, test["launch"])
                td_utils.initialize_distributed.assert_not_called()

    def test_harness_rejects_bad_arguments(self):
        with self.assertRaisesRegex(ValueError, "unsupported row"):
            harness.run(0, 2, {}, {}, {"row": "D2"})
        with self.assertRaisesRegex(ValueError, "unsupported D1 variant"):
            harness.run(0, 2, {}, {}, {"row": "D1", "variant": "other", "rounds": 2})
        with self.assertRaisesRegex(ValueError, "rounds == 2"):
            harness.run(0, 2, {}, {}, {"row": "D1", "variant": "trailing_only", "rounds": 3})


class JudgeTests(unittest.TestCase):
    def test_all_passing_bundle_exits_0_but_flags_logical_original_outside_mismatch_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp)
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertTrue(report["passed"], report)
            self.assertFalse(report["all_within_predictions"])
            self.assertEqual(report["rows"]["D1"]["verdict"], "pass")
            by_id = {t["id"]: t for t in report["tests"]}
            for tid in (
                "d1/original/one_node/normal",
                "d1/original/one_node/boundary",
                "d1/trailing_only/one_node/normal",
                "d1/trailing_only/one_node/boundary",
                "d1/trailing_only/logical_nodes/normal",
                "d1/trailing_only/logical_nodes/boundary",
                "d1/fixed/logical_nodes/normal",
                "d1/fixed/logical_nodes/boundary",
            ):
                self.assertTrue(by_id[tid]["matches_prediction"], tid)
            for tid in ("d1/original/logical_nodes/normal", "d1/original/logical_nodes/boundary"):
                self.assertFalse(by_id[tid]["matches_prediction"], tid)
            md = judge.render_markdown(report)
            self.assertIn("matching repeats do not show race freedom", md.lower())
            self.assertIn("d1/trailing_only/logical_nodes/boundary", md)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle), "--request-commit", SAMPLE_COMMIT])
            self.assertEqual(rc, 0)

    def test_predicted_round1_payload_signature_bundle_matches_all_predictions(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        by_id = {t["id"]: t for t in batch["tests"]}
        norm_test = by_id["d1/original/logical_nodes/normal"]
        bnd_test = by_id["d1/original/logical_nodes/boundary"]

        def overwrite_norm(rep, rank, name, tensor):
            # Alternate which rank sees peer round-1 rows across the 10 repeats (flaky + signature).
            if name == "out_r0" and ((rep % 2 == 0 and rank == 1) or (rep % 2 == 1 and rank == 0)):
                return _apply_peer_r1_overwrite(norm_test, rank, tensor)
            return tensor

        def overwrite_bnd(rep, rank, name, tensor):
            # Consistent rank 0 overwrite across all 10 repeats (value_mismatch + signature).
            if name == "out_r0" and rank == 0:
                return _apply_peer_r1_overwrite(bnd_test, rank, tensor)
            return tensor

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                test_overrides={
                    "d1/original/logical_nodes/normal": overwrite_norm,
                    "d1/original/logical_nodes/boundary": overwrite_bnd,
                },
            )
            report = judge.judge_bundle(BATCH_DIR, bundle, request_commit=SAMPLE_COMMIT)
            self.assertFalse(report["passed"])
            self.assertTrue(report["all_within_predictions"], report)
            rep_by_id = {t["id"]: t for t in report["tests"]}

            norm_rec = rep_by_id["d1/original/logical_nodes/normal"]
            self.assertEqual(norm_rec["verdict"], "mismatch")
            self.assertEqual(norm_rec["classes"], ["flaky", "round1_payload_signature", "value_mismatch"])
            self.assertTrue(norm_rec["matches_prediction"])
            self.assertEqual(norm_rec["round1_payload_signature"]["signature_repeats"], 10)
            self.assertEqual(norm_rec["round1_payload_signature"]["non_signature_out_r0_digests"], 0)

            bnd_rec = rep_by_id["d1/original/logical_nodes/boundary"]
            self.assertEqual(bnd_rec["verdict"], "mismatch")
            self.assertEqual(bnd_rec["classes"], ["round1_payload_signature", "value_mismatch"])
            self.assertTrue(bnd_rec["matches_prediction"])
            self.assertEqual(bnd_rec["round1_payload_signature"]["signature_repeats"], 10)

            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle), "--request-commit", SAMPLE_COMMIT])
            self.assertEqual(rc, 1)

    def test_non_round1_mismatch_on_logical_original_is_not_classified_as_signature(self):
        batch = json.loads((BATCH_DIR / "batch.json").read_text())
        bnd_test = next(t for t in batch["tests"] if t["id"] == "d1/original/logical_nodes/boundary")

        def flip_arbitrary_word(rep, rank, name, tensor):
            if rank == 0 and name == "out_r0":
                data = bytearray(tensor.data)
                data[0] ^= 0x01
                return tensorfile.Tensor(tensor.dtype, tensor.shape, bytes(data))
            return tensor

        def mixed_r1_plus_arbitrary(rep, rank, name, tensor):
            if rank == 0 and name == "out_r0":
                overwritten = _apply_peer_r1_overwrite(bnd_test, rank, tensor)
                data = bytearray(overwritten.data)
                # Corrupt row 2 (beyond the 2-row round-1 overlap) with an arbitrary bit flip.
                row2_byte = 2 * int(bnd_test["launch"]["hidden_dim"]) * 2
                data[row2_byte] ^= 0x01
                return tensorfile.Tensor(tensor.dtype, tensor.shape, bytes(data))
            return tensor

        for label, override_fn in (
            ("pure_arbitrary", flip_arbitrary_word),
            ("mixed_r1_plus_arbitrary", mixed_r1_plus_arbitrary),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                bundle = _make_synthetic_bundle(
                    tmp, test_overrides={"d1/original/logical_nodes/boundary": override_fn}
                )
                report = judge.judge_bundle(BATCH_DIR, bundle)
                rec = next(t for t in report["tests"] if t["id"] == "d1/original/logical_nodes/boundary")
                self.assertEqual(rec["verdict"], "mismatch")
                self.assertIn("value_mismatch", rec["classes"])
                self.assertNotIn("round1_payload_signature", rec["classes"])
                self.assertFalse(rec["matches_prediction"])
                self.assertEqual(rec["round1_payload_signature"]["non_signature_out_r0_digests"], 1)

    def test_trailing_only_and_fixed_mismatches_and_flaky_fail_with_exit_1(self):
        def flip_rep9(rep, rank, name, tensor):
            if rep == 9 and rank == 1 and name == "out_r1":
                data = bytearray(tensor.data)
                data[0] ^= 0x04
                return tensorfile.Tensor(tensor.dtype, tensor.shape, bytes(data))
            return tensor

        def leave_sentinel(rep, rank, name, tensor):
            if rank == 0 and name == "out_r0":
                return tensorfile.filled(tensor.dtype, tensor.shape, "0x7fcd")
            return tensor

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                test_overrides={
                    "d1/trailing_only/logical_nodes/boundary": flip_rep9,
                    "d1/fixed/logical_nodes/normal": leave_sentinel,
                },
            )
            report = judge.judge_bundle(BATCH_DIR, bundle)
            self.assertFalse(report["passed"])
            self.assertFalse(report["all_within_predictions"])
            by_id = {t["id"]: t for t in report["tests"]}
            self.assertIn("flaky", by_id["d1/trailing_only/logical_nodes/boundary"]["classes"])
            self.assertFalse(by_id["d1/trailing_only/logical_nodes/boundary"]["matches_prediction"])
            self.assertIn("sentinel", by_id["d1/fixed/logical_nodes/normal"]["classes"])
            self.assertFalse(by_id["d1/fixed/logical_nodes/normal"]["matches_prediction"])
            with contextlib.redirect_stdout(io.StringIO()):
                rc = judge.main([str(bundle)])
            self.assertEqual(rc, 1)

    def test_launch_mode_and_a8_failures_detected(self):
        def wrong_grid(rep, rank, name, tensor):
            if rank == 1 and name == "copy_launch_mode":
                return judge._pack_int32([rank, 2, 3, 7, 1, 1, -1, -1, 4, 0])
            return tensor

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(
                tmp,
                test_overrides={"d1/fixed/logical_nodes/normal": wrong_grid},
                atomic_overrides={
                    "d1/original/one_node/normal": {"0->1": False, "1->0": True},
                    "d1/trailing_only/one_node/boundary": {"0->1": True, "1->0": False},
                },
            )
            report = judge.judge_bundle(BATCH_DIR, bundle)
            by_id = {t["id"]: t for t in report["tests"]}
            self.assertIn("launch_mode", by_id["d1/fixed/logical_nodes/normal"]["classes"])
            self.assertIn("platform_a8", by_id["d1/original/one_node/normal"]["classes"])
            self.assertIn("platform_a8", by_id["d1/trailing_only/one_node/boundary"]["classes"])

    def test_dl03_and_bundle_integrity_errors_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, drop_platform_for=("d1/trailing_only/logical_nodes/normal",))
            with self.assertRaises(judge.BundleError):
                judge.judge_bundle(BATCH_DIR, bundle)
            with contextlib.redirect_stderr(io.StringIO()):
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
            bundle = _make_synthetic_bundle(tmp, drop_logical_meta_for=("d1/trailing_only/logical_nodes/normal",))
            with self.assertRaisesRegex(judge.BundleError, "logical-nodes"):
                judge.judge_bundle(BATCH_DIR, bundle)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(tmp, request_commit=SAMPLE_COMMIT)
            with self.assertRaisesRegex(judge.BundleError, "request_commit mismatch"):
                judge.judge_bundle(BATCH_DIR, bundle, request_commit="b" * 40)


if __name__ == "__main__":
    unittest.main()
