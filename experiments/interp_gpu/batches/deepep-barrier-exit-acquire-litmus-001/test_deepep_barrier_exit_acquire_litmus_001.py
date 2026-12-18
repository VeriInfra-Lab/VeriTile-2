"""CPU-only self-test for protocol-1 GPU litmus batch `deepep-barrier-exit-acquire-litmus-001` (Issue #2132)."""
import ast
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
for _p in (str(ROOT), str(SCRIPTS), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.interp_gpu.smoke.platform_fixture import platform_record  # noqa: E402
from gpurun import run as gpurun_run  # noqa: E402
from interp import tensorfile  # noqa: E402
import harness  # noqa: E402
import judge  # noqa: E402
import kernels  # noqa: E402

REQ_COMMIT = "a" * 40


def _pack_int32(values):
    return tensorfile.Tensor("int32", (len(values),), struct.pack(f"<{len(values)}i", *values))


def _pack_int64(values):
    return tensorfile.Tensor("int64", (len(values),), struct.pack(f"<{len(values)}q", *values))


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def _build_synthetic_bundle(
    bundle_dir,
    *,
    request_commit=REQ_COMMIT,
    stale_by_test=None,
    other_mismatch_by_test=None,
    warmup_mismatch_by_test=None,
    anchor_mismatch_by_test=None,
    status_by_test=None,
    a8_override_by_test=None,
    witness_override_by_test=None,
    config_override_by_test=None,
    topology_override_by_test=None,
    env_overrides=None,
    write_done=True,
    drop_platform_for=None,
):
    """Build a valid protocol-1 result bundle using real tensorfile framing and DL-03 metadata."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    batch = judge.build_batch_spec()

    stale_by_test = stale_by_test or {}
    other_mismatch_by_test = other_mismatch_by_test or {}
    warmup_mismatch_by_test = warmup_mismatch_by_test or {}
    anchor_mismatch_by_test = anchor_mismatch_by_test or {}
    status_by_test = status_by_test or {}
    a8_override_by_test = a8_override_by_test or {}
    witness_override_by_test = witness_override_by_test or {}
    config_override_by_test = config_override_by_test or {}
    topology_override_by_test = topology_override_by_test or {}

    env_info = {
        "python": "3.12.3",
        "os": "Ubuntu 24.04",
        "kernel": "6.8.0",
        "nodes": 1,
        "cuda": "12.8",
        "driver": "560.35.03",
        "gpus": [
            {"name": "NVIDIA H800 80GB HBM3", "sm": 90},
            {"name": "NVIDIA H800 80GB HBM3", "sm": 90},
        ],
        "versions": {
            "torch": "2.6.0",
            "triton": None,
            "triton_dist": None,
            "tilelang": "0.1.7.post1+cuda.git9ba8a605",
            "nvshmem_library": None,
            "nvshmem_bindings": None,
        },
    }
    if env_overrides:
        env_info.update(env_overrides)
    _write_json(bundle_dir / "env.json", env_info)

    manifest_tests = {}
    for test in batch["tests"]:
        tid = test["id"]
        launch = test["launch"]
        status = status_by_test.get(tid, "ok")
        manifest_tests[tid] = status
        test_dir = bundle_dir / tid
        test_dir.mkdir(parents=True, exist_ok=True)

        plat = platform_record(test)
        if tid in a8_override_by_test:
            plat["cudaDevP2PAttrNativeAtomicSupported"].update(a8_override_by_test[tid])

        if status != "ok":
            meta = {"status": status}
            if status != "skipped_env" and tid != drop_platform_for:
                meta["platform"] = plat
            _write_json(test_dir / "meta.json", meta)
            continue

        n_trials = launch["n_trials"]
        n_rounds = launch["n_rounds"]
        n_sectors = launch["n_sectors"]
        sector_words = launch["sector_words"]
        total_words = n_sectors * sector_words
        payload_per_trial = n_sectors * (sector_words - 1)
        exp_trials = (n_rounds // 2) * n_trials
        exp_cells = exp_trials * payload_per_trial

        runs = []
        distinct = {}
        for rep_idx in range(test["repeats"]):
            outputs_map = {}
            for rank in range(test["ranks"]):
                topo = list(topology_override_by_test.get(tid, [rank, 2, 2, 1, rank, rank]))
                cfg = list(
                    config_override_by_test.get(
                        tid, judge._expected_config(rank, 2, launch)
                    )
                )

                stale_init = 0
                other_mis = 0
                warmup_mis = 0
                anchor_mis = 0
                if rep_idx == 0 and rank == 1:
                    stale_init = stale_by_test.get(tid, 0)
                    other_mis = other_mismatch_by_test.get(tid, 0)
                    warmup_mis = warmup_mismatch_by_test.get(tid, 0)
                    anchor_mis = anchor_mismatch_by_test.get(tid, 0)

                stale_cells = stale_init + other_mis
                stale_trials = 1 if stale_cells > 0 else 0
                stats = [
                    exp_trials,
                    exp_cells,
                    stale_trials,
                    stale_cells,
                    stale_init,
                    other_mis,
                    warmup_mis,
                    anchor_mis,
                ]

                if stale_cells == 0:
                    witness = [-1, -1, -1, -1, -1, -1, -1]
                else:
                    # Rank 1 is reader in even rounds (writer_rank == 0).
                    w_round = 0
                    w_trial = 3
                    w_word = 9  # sector 1, offset 1 (non-anchor payload word)
                    flat_off = w_trial * total_words + w_word
                    w_exp = harness.WRITE_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + flat_off
                    w_init = harness.INIT_TAG_BASE + w_round * harness.ROUND_TAG_STRIDE + flat_off
                    w_obs = w_init if other_mis == 0 else -1
                    witness = [w_round, w_trial, w_word, w_word // sector_words, w_exp, w_obs, w_init]
                if tid in witness_override_by_test and rep_idx == 0 and rank == 1:
                    witness = list(witness_override_by_test[tid])

                tensors = {
                    "topology": _pack_int32(topo),
                    "config": _pack_int32(cfg),
                    "stats": _pack_int64(stats),
                    "first_witness": _pack_int64(witness),
                }
                for name, tensor in tensors.items():
                    key = f"rank{rank}/{name}"
                    digest = tensor.sha256()
                    outputs_map[key] = digest
                    counts = distinct.setdefault(key, {})
                    counts[digest] = counts.get(digest, 0) + 1
                    tpath = test_dir / "out" / key / f"{digest}.tensor"
                    if not tpath.exists():
                        tpath.parent.mkdir(parents=True, exist_ok=True)
                        tensorfile.write(tpath, tensor)

            runs.append({
                "status": "ok",
                "exit_code": 0,
                "wall_time_s": 1.25,
                "rank_status": ["ok", "ok"],
                "outputs": outputs_map,
            })

        meta = {
            "status": "ok",
            "ranks": test["ranks"],
            "launcher": test["launcher"],
            "repeats": test["repeats"],
            "inputs": {},
            "runs": runs,
            "distinct": distinct,
            "wall_time_s": 3.75,
        }
        if tid != drop_platform_for:
            meta["platform"] = plat
        _write_json(test_dir / "meta.json", meta)

    manifest = {
        "batch_id": judge.BATCH_ID,
        "protocol": 1,
        "mode": "dist",
        "request_commit": request_commit,
        "started": "2026-12-18T00:00:00Z",
        "finished": "2026-12-18T00:02:00Z",
        "env_mismatch": [],
        "limits_exceeded": False,
        "tests": manifest_tests,
    }
    _write_json(bundle_dir / "manifest.json", manifest)
    if write_done:
        (bundle_dir / "DONE").write_text("")
    return batch


def _get_inner_prim_func(tree, outer_name):
    """Extract the inner `@T.prim_func` FunctionDef AST inside `outer_name`."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == outer_name:
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef):
                    return stmt
    raise AssertionError(f"inner prim_func not found inside {outer_name}")


def _call_name(stmt):
    """Return dotted attribute name for an Expr(Call(...)) statement, or None."""
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return None
    fn = stmt.value.func
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
        return f"{fn.value.id}.{fn.attr}"
    return None


def _call_arg0_name(stmt):
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and stmt.value.args:
        arg0 = stmt.value.args[0]
        if isinstance(arg0, ast.Name):
            return arg0.id
    return None


def _trial_loop_body(prim_fn):
    """Find the `for trial in T.serial(n_trials):` loop body inside a prim_func."""
    for node in ast.walk(prim_fn):
        if (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "trial"
        ):
            return node.body
    raise AssertionError(f"trial loop not found in {prim_fn.name}")


class _FakeTensor:
    """Minimal NumPy-free 1D/2D tensor supporting harness.py CPU mocked execution."""

    def __init__(self, data, shape, dtype="int32", device="cuda:0"):
        self.data = list(data)
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def copy_(self, other):
        if isinstance(other, _FakeTensor):
            self.data = list(other.data)
        else:
            self.data = list(other)
        return self

    def zero_(self):
        self.data = [0] * len(self.data)
        return self

    def fill_(self, val):
        self.data = [val] * len(self.data)
        return self

    def reshape(self, *shape):
        return _FakeTensor(self.data, shape, self.dtype, self.device)

    def unsqueeze(self, dim):
        assert dim == 0 and len(self.shape) == 1
        return _FakeTensor(self.data, (1, self.shape[0]), self.dtype, self.device)

    def expand(self, rows, cols):
        assert self.shape == (1, cols)
        return _FakeTensor(self.data * rows, (rows, cols), self.dtype, self.device)

    def _binary(self, other, op):
        if isinstance(other, _FakeTensor):
            return _FakeTensor([op(a, b) for a, b in zip(self.data, other.data)], self.shape, "bool", self.device)
        return _FakeTensor([op(a, other) for a in self.data], self.shape, "bool", self.device)

    def __add__(self, other):
        if isinstance(other, _FakeTensor):
            return _FakeTensor([a + b for a, b in zip(self.data, other.data)], self.shape, self.dtype, self.device)
        return _FakeTensor([a + other for a in self.data], self.shape, self.dtype, self.device)

    def __mod__(self, other):
        return _FakeTensor([a % other for a in self.data], self.shape, self.dtype, self.device)

    def __eq__(self, other):
        return self._binary(other, lambda a, b: a == b)

    def __ne__(self, other):
        return self._binary(other, lambda a, b: a != b)

    def __invert__(self):
        return _FakeTensor([not a for a in self.data], self.shape, "bool", self.device)

    def __and__(self, other):
        return self._binary(other, lambda a, b: bool(a) and bool(b))

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2:
            r, c = key
            rows, cols = self.shape
            if isinstance(r, slice) and r == slice(None) and isinstance(c, _FakeTensor):
                selected_cols = [i for i, flag in enumerate(c.data) if flag]
                out = []
                for row in range(rows):
                    base = row * cols
                    for col in selected_cols:
                        out.append(self.data[base + col])
                return _FakeTensor(out, (rows, len(selected_cols)), self.dtype, self.device)
            if isinstance(r, int) and isinstance(c, int):
                return _FakeTensor([self.data[r * cols + c]], (), self.dtype, self.device)
        raise NotImplementedError(f"unsupported index {key!r}")

    def sum(self):
        return _FakeTensor([sum(1 if x is True else (0 if x is False else x) for x in self.data)], (), "int64", self.device)

    def any(self, dim=1):
        assert dim == 1 and len(self.shape) == 2
        rows, cols = self.shape
        out = [any(self.data[r * cols:(r + 1) * cols]) for r in range(rows)]
        return _FakeTensor(out, (rows,), "bool", self.device)

    def nonzero(self, as_tuple=False):
        assert not as_tuple and len(self.shape) == 1
        idxs = [i for i, v in enumerate(self.data) if v]
        return _FakeTensor(idxs, (len(idxs), 1), "int64", self.device)

    def item(self):
        assert len(self.data) == 1
        return self.data[0]


class BatchManifestTests(unittest.TestCase):
    def test_batch_json_matches_builder_and_passes_gpurun(self):
        loaded = gpurun_run.load_batch(HERE)
        built = judge.build_batch_spec()
        self.assertEqual(loaded, built)
        self.assertEqual(loaded["batch_id"], "deepep-barrier-exit-acquire-litmus-001")
        self.assertEqual(loaded["protocol"], 1)
        self.assertEqual(loaded["mode"], "dist")
        self.assertEqual(
            loaded["requires"],
            {"sm": 90, "gpus": 2, "nodes": 1, "env": "tilescale-deepep"},
        )
        self.assertEqual(len(loaded["tests"]), 5)
        for test in loaded["tests"]:
            self.assertEqual(test["frontend"], "tilescale")
            self.assertEqual(test["launcher"], "tilescale-deepep")
            self.assertEqual(test["ranks"], 2)
            self.assertEqual(test["repeats"], 3)
            self.assertEqual(test["launch"]["tilescale_commit"], harness.TILESCALE_COMMIT)
            self.assertEqual(test["launch"]["sync_h_sha256"], harness.SYNC_H_SHA256)

    def test_write_batch_cli_regenerates_identical_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main(["--write-batch", "--batch", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertEqual(
                (out_dir / "batch.json").read_text(),
                (HERE / "batch.json").read_text(),
            )

    def test_neutral_protocol1_wording_in_readme_and_batch_notes(self):
        readme = (HERE / "README.md").read_text()
        notes = "\n".join(judge.build_batch_spec()["notes"])
        for text in (readme, notes):
            self.assertIn(harness.TILESCALE_COMMIT, text)
            self.assertIn(harness.SYNC_H_SHA256, text)
            self.assertIn("observed_consistent", text)
            self.assertIn("observed_inconsistent", text)
            self.assertIn("unavailable", text)
            self.assertNotRegex(text.lower(), r"\b(bug|defect)\b")


class PinnedSourcesAndRuntimeTests(unittest.TestCase):
    def test_repo_pinned_sources_pass_and_detect_tampering(self):
        digests = harness.verify_pinned_sources()
        self.assertEqual(digests["b11_barrier_blocks_then_load.py"], harness.LIT_B11_SHA256)
        self.assertEqual(digests["deepep_v1/source-sha256.json"], harness.DEEPEP_SOURCE_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / harness.LIT_B11_REL
            p.parent.mkdir(parents=True)
            p.write_text("# tampered\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                harness.verify_pinned_sources(root)

    def test_modules_json_pins_are_well_formed(self):
        pins = harness.load_module_pins(HERE)
        self.assertEqual(pins["tilescale_commit"], harness.TILESCALE_COMMIT)
        self.assertGreaterEqual(len(pins["modules"]), 10)
        for digest in list(pins["modules"].values()) + list(pins["checkout_files"].values()):
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_load_pinned_runtime_verifies_modules_templates_and_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            checkout = tmp_path / "tilescale_repo"
            batch_dir = tmp_path / "batch"
            batch_dir.mkdir()

            mod_names = list(harness.load_module_pins(HERE)["modules"].keys())
            fake_modules = {}
            mod_hashes = {}
            for name in mod_names:
                rel = Path(*name.split("."))
                if name in ("tilelang", "tilelang.jit", "tilelang.distributed", "tilelang.language", "tilelang.language.distributed"):
                    fpath = checkout / rel / "__init__.py"
                else:
                    fpath = checkout / rel.with_suffix(".py")
                fpath.parent.mkdir(parents=True, exist_ok=True)
                content = f"# fake {name}\n".encode()
                fpath.write_bytes(content)
                mod_hashes[name] = sha256(content).hexdigest()
                mod = types.ModuleType(name)
                mod.__file__ = str(fpath)
                fake_modules[name] = mod

            checkout_files = {}
            for rel, expected in harness.load_module_pins(HERE)["checkout_files"].items():
                fpath = checkout / rel
                fpath.parent.mkdir(parents=True, exist_ok=True)
                content = f"// fake {rel}\n".encode()
                fpath.write_bytes(content)
                checkout_files[rel] = sha256(content).hexdigest()

            (batch_dir / "modules.json").write_text(json.dumps({
                "tilescale_commit": harness.TILESCALE_COMMIT,
                "modules": mod_hashes,
                "checkout_files": checkout_files,
            }))

            with mock.patch.object(harness, "SYNC_H_SHA256", checkout_files["src/tl_templates/cuda/sync.h"]), \
                    mock.patch.object(harness, "LDST_H_SHA256", checkout_files["src/tl_templates/cuda/ldst.h"]), \
                    mock.patch.object(harness, "DISPATCH_PY_SHA256", checkout_files["examples/distributed/deepseek_deepep/intranode/dispatch.py"]), \
                    mock.patch.object(harness.importlib, "import_module", side_effect=fake_modules.__getitem__):
                tl_mod, lang_mod, dist_mod = harness.load_pinned_runtime(batch_dir)
                self.assertIs(tl_mod, fake_modules["tilelang"])
                self.assertIs(lang_mod, fake_modules["tilelang.language"])
                self.assertIs(dist_mod, fake_modules["tilelang.distributed.utils"])

                # Tampering with sync.h must fail closed.
                (checkout / "src/tl_templates/cuda/sync.h").write_bytes(b"// tampered\n")
                with self.assertRaisesRegex(ValueError, "tilescale:src/tl_templates/cuda/sync.h SHA-256 mismatch"):
                    harness.load_pinned_runtime(batch_dir)

                # Restore sync.h, then tamper with an imported tilelang module.
                (checkout / "src/tl_templates/cuda/sync.h").write_bytes(b"// fake src/tl_templates/cuda/sync.h\n")
                Path(fake_modules["tilelang.language.builtin"].__file__).write_bytes(b"# tampered builtin\n")
                with self.assertRaisesRegex(ValueError, "tilelang.language.builtin SHA-256 mismatch"):
                    harness.load_pinned_runtime(batch_dir)


class KernelSourceAndCudaInvariantTests(unittest.TestCase):
    def setUp(self):
        self.tree = ast.parse((HERE / "kernels.py").read_text(), filename="kernels.py")

    def test_direct_pair_ast_diff_is_exactly_post_barrier_fence_sys(self):
        plain_fn = _get_inner_prim_func(self.tree, "build_lit_b11_direct_plain_exit")
        ctrl_fn = _get_inner_prim_func(self.tree, "build_lit_b11_direct_acquire_exit_control")

        plain_body = _trial_loop_body(plain_fn)
        ctrl_body = _trial_loop_body(ctrl_fn)

        # Locate T.barrier_blocks(handoff_barrier) in both trial loops.
        p_idx = [i for i, s in enumerate(plain_body) if _call_name(s) == "T.barrier_blocks" and _call_arg0_name(s) == "handoff_barrier"]
        c_idx = [i for i, s in enumerate(ctrl_body) if _call_name(s) == "T.barrier_blocks" and _call_arg0_name(s) == "handoff_barrier"]
        self.assertEqual(len(p_idx), 1)
        self.assertEqual(len(c_idx), 1)
        p_bar, c_bar = p_idx[0], c_idx[0]
        self.assertEqual(p_bar, c_bar)

        # Plain-exit must go straight from T.barrier_blocks(handoff_barrier) to reader plain load (`if rank != writer_rank`).
        self.assertIsInstance(plain_body[p_bar + 1], ast.If)
        self.assertNotIn("T.fence_sys", ast.dump(plain_body[p_bar + 1]))

        # Control must insert exactly [T.fence_sys(), T.sync_threads()] immediately after T.barrier_blocks(handoff_barrier).
        self.assertEqual(_call_name(ctrl_body[c_bar + 1]), "T.fence_sys")
        self.assertEqual(_call_name(ctrl_body[c_bar + 2]), "T.sync_threads")

        # Removing those two statements from control makes the ASTs strictly identical.
        stripped_ctrl = ctrl_body[:c_bar + 1] + ctrl_body[c_bar + 3:]
        self.assertEqual([ast.dump(s) for s in plain_body], [ast.dump(s) for s in stripped_ctrl])

    def test_l1_stress_pair_ast_diff_is_exactly_post_barrier_fence_sys(self):
        plain_fn = _get_inner_prim_func(self.tree, "build_lit_b11_l1_stress_plain_exit")
        ctrl_fn = _get_inner_prim_func(self.tree, "build_lit_b11_l1_stress_acquire_exit_control")

        plain_body = _trial_loop_body(plain_fn)
        ctrl_body = _trial_loop_body(ctrl_fn)

        p_idx = [i for i, s in enumerate(plain_body) if _call_name(s) == "T.barrier_blocks" and _call_arg0_name(s) == "handoff_barrier"]
        c_idx = [i for i, s in enumerate(ctrl_body) if _call_name(s) == "T.barrier_blocks" and _call_arg0_name(s) == "handoff_barrier"]
        self.assertEqual(len(p_idx), 1)
        self.assertEqual(len(c_idx), 1)
        p_bar, c_bar = p_idx[0], c_idx[0]
        self.assertEqual(p_bar, c_bar)

        self.assertIsInstance(plain_body[p_bar + 1], ast.If)
        self.assertEqual(_call_name(ctrl_body[c_bar + 1]), "T.fence_sys")
        self.assertEqual(_call_name(ctrl_body[c_bar + 2]), "T.sync_threads")

        stripped_ctrl = ctrl_body[:c_bar + 1] + ctrl_body[c_bar + 3:]
        self.assertEqual([ast.dump(s) for s in plain_body], [ast.dump(s) for s in stripped_ctrl])

    def test_sync_blocks_control_differs_only_by_handoff_barrier_call(self):
        plain_fn = _get_inner_prim_func(self.tree, "build_lit_b11_l1_stress_plain_exit")
        sync_fn = _get_inner_prim_func(self.tree, "build_lit_b11_l1_stress_sync_blocks_control")

        plain_body = _trial_loop_body(plain_fn)
        sync_body = _trial_loop_body(sync_fn)
        self.assertEqual(len(plain_body), len(sync_body))

        diffs = [
            i for i, (a, b) in enumerate(zip(plain_body, sync_body))
            if ast.dump(a) != ast.dump(b)
        ]
        self.assertEqual(len(diffs), 1)
        idx = diffs[0]
        self.assertEqual(_call_name(plain_body[idx]), "T.barrier_blocks")
        self.assertEqual(_call_arg0_name(plain_body[idx]), "handoff_barrier")
        self.assertEqual(_call_name(sync_body[idx]), "T.sync_blocks")
        self.assertEqual(_call_arg0_name(sync_body[idx]), "handoff_barrier")

    def test_verify_generated_cuda_enforces_exact_fence_and_barrier_sequence(self):
        plain_cuda = """
        #include <tl_templates/cuda/sync.h>
        extern "C" __global__ void k() {
          tl::barrier_blocks(off0, r, 2);
          tl::memory_fence_sys();
          __syncthreads();
          tl::st<Semantic::WEAK, Scope::GPU, false>(p, v);
          tl::barrier_blocks(off1, r, 2);
          captured[i] = payload[i];
        }
        """
        ctrl_cuda = """
        #include <tl_templates/cuda/sync.h>
        extern "C" __global__ void k() {
          tl::barrier_blocks(off0, r, 2);
          tl::memory_fence_sys();
          __syncthreads();
          tl::st<Semantic::WEAK, Scope::GPU, false>(p, v);
          tl::barrier_blocks(off1, r, 2);
          tl::memory_fence_sys();
          __syncthreads();
          captured[i] = payload[i];
        }
        """
        sync_cuda = """
        #include <tl_templates/cuda/sync.h>
        extern "C" __global__ void k() {
          tl::barrier_blocks(off0, r, 2);
          tl::memory_fence_sys();
          __syncthreads();
          tl::st<Semantic::WEAK, Scope::GPU, false>(p, v);
          tl::barrier_blocks<false>(off1, r, 2);
          captured[i] = payload[i];
        }
        """
        for v in ("direct_plain_exit", "l1_stress_plain_exit"):
            kernels.verify_generated_cuda(v, plain_cuda)
            with self.assertRaises(ValueError):
                kernels.verify_generated_cuda(v, ctrl_cuda)
            with self.assertRaises(ValueError):
                kernels.verify_generated_cuda(v, sync_cuda)

        for v in ("direct_acquire_exit_control", "l1_stress_acquire_exit_control"):
            kernels.verify_generated_cuda(v, ctrl_cuda)
            with self.assertRaises(ValueError):
                kernels.verify_generated_cuda(v, plain_cuda)

        kernels.verify_generated_cuda("l1_stress_sync_blocks_control", sync_cuda)
        with self.assertRaises(ValueError):
            kernels.verify_generated_cuda("l1_stress_sync_blocks_control", plain_cuda)


class MockedHarnessRunTests(unittest.TestCase):
    def _small_launch(self, variant):
        spec = harness.VARIANT_SPECS[variant]
        return {
            "variant": variant,
            "tilescale_commit": harness.TILESCALE_COMMIT,
            "sync_h_sha256": harness.SYNC_H_SHA256,
            "num_ctas": spec["num_ctas"],
            "threads": 128,
            "n_sectors": 16,
            "sector_words": 8,
            "n_trials": 4,
            "n_rounds": 2,
            "writer_delay_step": spec["writer_delay_step"],
            "use_barrier_blocks": spec["use_barrier_blocks"],
            "exit_acquire_fence": spec["exit_acquire_fence"],
            "enable_l1_stress": spec["enable_l1_stress"],
        }

    def test_validate_launch_accepts_all_variants_and_rejects_mismatch(self):
        env = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "0"}
        with mock.patch.dict(os.environ, env, clear=False):
            for test in judge.build_batch_spec()["tests"]:
                cfg = harness.validate_launch(0, 2, test["launch"])
                self.assertEqual(cfg["variant"], test["launch"]["variant"])

            bad = dict(judge.build_batch_spec()["tests"][0]["launch"], exit_acquire_fence=True)
            with self.assertRaisesRegex(ValueError, "disagree with VARIANT_SPECS"):
                harness.validate_launch(0, 2, bad)

            bad_pin = dict(judge.build_batch_spec()["tests"][0]["launch"], sync_h_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "sync_h_sha256"):
                harness.validate_launch(0, 2, bad_pin)

    def _run_mocked(self, variant, *, inject_stale_word=None, inject_other_word=None, inject_anchor_corrupt=False):
        launch = self._small_launch(variant)
        n_trials = launch["n_trials"]
        total_words = launch["n_sectors"] * launch["sector_words"]
        sector_words = launch["sector_words"]

        fake_torch = types.ModuleType("torch")
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"
        fake_torch.tensor = lambda vals, dtype="int32", device="cuda:0": _FakeTensor(vals, (len(vals),), dtype, device)
        fake_torch.empty = lambda shape, dtype="int32", device="cuda:0": _FakeTensor([0] * (shape[0] * shape[1] if len(shape) == 2 else shape[0]), shape, dtype, device)
        fake_torch.zeros = lambda shape, dtype="int32", device="cuda:0": _FakeTensor([0] * (shape[0] * shape[1] if len(shape) == 2 else shape[0]), shape, dtype, device)
        fake_torch.full = lambda shape, fill_value, dtype="int32", device="cuda:0": _FakeTensor([fill_value] * shape[0], shape, dtype, device)
        fake_torch.arange = lambda n, dtype="int32", device="cuda:0": _FakeTensor(list(range(n)), (n,), dtype, device)
        fake_torch.cuda = types.SimpleNamespace(
            current_device=lambda: 1,
            synchronize=lambda: None,
        )

        destroyed = []
        barriers = []
        fake_dist = types.ModuleType("torch.distributed")
        fake_dist.barrier = lambda grp: barriers.append(grp)
        fake_dist.destroy_process_group = lambda: destroyed.append(True)
        fake_torch.distributed = fake_dist

        init_env_seen = {}

        class _FakeGroup:
            def rank(self):
                return 1

            def size(self):
                return 2

        def fake_init_dist(rank, ranks):
            init_env_seen["RANK"] = os.environ.get("RANK")
            init_env_seen["WORLD_SIZE"] = os.environ.get("WORLD_SIZE")
            return rank, ranks, _FakeGroup()

        freed = []

        class _FakeAlloc:
            def _free(self):
                freed.append(True)

        fake_alloc = _FakeAlloc()

        def fake_tl_tensor(shape, dtype, device="cuda", allocator=None):
            assert allocator is fake_alloc
            size = shape[0] * shape[1] if len(shape) == 2 else shape[0]
            return _FakeTensor([0] * size, shape, dtype, "cuda:1")

        cuda_by_variant = {
            "direct_plain_exit": "tl::barrier_blocks(a); tl::memory_fence_sys(); tl::barrier_blocks(b);",
            "direct_acquire_exit_control": "tl::barrier_blocks(a); tl::memory_fence_sys(); tl::barrier_blocks(b); tl::memory_fence_sys();",
            "l1_stress_plain_exit": "tl::barrier_blocks(a); tl::memory_fence_sys(); tl::barrier_blocks(b);",
            "l1_stress_acquire_exit_control": "tl::barrier_blocks(a); tl::memory_fence_sys(); tl::barrier_blocks(b); tl::memory_fence_sys();",
            "l1_stress_sync_blocks_control": "tl::barrier_blocks(a); tl::memory_fence_sys(); tl::barrier_blocks<false>(b);",
        }

        class _FakeKernel:
            def __init__(self):
                self.inited_with = None

            def get_kernel_source(self):
                return cuda_by_variant[variant]

            def initialize(self, allocator=None):
                self.inited_with = allocator

            def __call__(self, rank, writer_rank, write_tag, payload, ready_b, handoff_b, warmup_sink, captured, *extra):
                if rank != writer_rank:
                    # Simulate Phase 1 warmup reading initial values, then Phase 3 reading updated payload.
                    warmup_sink.copy_(payload)
                    new_data = list(payload.data)
                    for t in range(n_trials):
                        for w in range(total_words):
                            if w % sector_words != 0:
                                new_data[t * total_words + w] = write_tag + t * total_words + w
                    if inject_stale_word is not None:
                        t_i, w_i = inject_stale_word
                        new_data[t_i * total_words + w_i] = payload.data[t_i * total_words + w_i]
                    if inject_other_word is not None:
                        t_i, w_i = inject_other_word
                        new_data[t_i * total_words + w_i] = -1
                    if inject_anchor_corrupt:
                        new_data[0] = 999
                    captured.data = new_data

        fake_kernel = _FakeKernel()
        fake_tl = types.SimpleNamespace(
            get_allocator=lambda **kw: fake_alloc,
            tensor=fake_tl_tensor,
            compile=lambda pf, pass_configs=None: fake_kernel,
        )
        fake_dist_utils = types.SimpleNamespace(init_dist=fake_init_dist)

        outputs = {
            "topology": _FakeTensor([0] * 6, (6,), "int32", "cuda:1"),
            "config": _FakeTensor([0] * 11, (11,), "int32", "cuda:1"),
            "stats": _FakeTensor([0] * 8, (8,), "int64", "cuda:1"),
            "first_witness": _FakeTensor([0] * 7, (7,), "int64", "cuda:1"),
        }

        env = {"RANK": "1", "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": "1"}
        fake_builders = {v: (lambda *a, **kw: "fake_prim_func") for v in harness.VARIANT_SPECS}
        fake_kernels_mod = types.SimpleNamespace(
            KERNEL_BUILDERS=fake_builders,
            verify_generated_cuda=kernels.verify_generated_cuda,
        )

        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}), \
                mock.patch.object(harness, "load_pinned_runtime", return_value=(fake_tl, object(), fake_dist_utils)), \
                mock.patch.object(harness, "load_kernels_module", return_value=fake_kernels_mod):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                harness.run(1, 2, {}, outputs, launch)
            self.assertEqual(os.environ["RANK"], "1")
            self.assertEqual(os.environ["WORLD_SIZE"], "2")

        self.assertIsNone(init_env_seen["RANK"])
        self.assertIsNone(init_env_seen["WORLD_SIZE"])
        self.assertIs(fake_kernel.inited_with, fake_alloc)
        self.assertEqual(freed, [True])
        self.assertEqual(destroyed, [True])
        return outputs

    def test_mocked_run_clean_and_stale_witness_recording(self):
        clean = self._run_mocked("l1_stress_plain_exit")
        self.assertEqual(clean["topology"].data, [1, 2, 2, 1, 1, 1])
        self.assertEqual(clean["stats"].data, [4, 4 * 16 * 7, 0, 0, 0, 0, 0, 0])
        self.assertEqual(clean["first_witness"].data, [-1, -1, -1, -1, -1, -1, -1])

        stale = self._run_mocked("l1_stress_plain_exit", inject_stale_word=(2, 9))
        self.assertEqual(stale["stats"].data, [4, 4 * 16 * 7, 1, 1, 1, 0, 0, 0])
        flat_off = 2 * 128 + 9
        self.assertEqual(
            stale["first_witness"].data,
            [
                0,
                2,
                9,
                1,
                harness.WRITE_TAG_BASE + flat_off,
                harness.INIT_TAG_BASE + flat_off,
                harness.INIT_TAG_BASE + flat_off,
            ],
        )

        other = self._run_mocked("direct_plain_exit", inject_other_word=(1, 3), inject_anchor_corrupt=True)
        self.assertEqual(other["stats"].data, [4, 4 * 16 * 7, 1, 1, 0, 1, 0, 1])

    def test_compile_failure_raises_litmus_compile_error(self):
        fake_tl = types.SimpleNamespace(compile=mock.Mock(side_effect=RuntimeError("boom")))
        fake_kernels = types.SimpleNamespace(
            KERNEL_BUILDERS={"direct_plain_exit": lambda *a: "pf"},
            verify_generated_cuda=lambda *a: None,
        )
        cfg = {
            "variant": "direct_plain_exit",
            "n_trials": 4,
            "n_sectors": 16,
            "sector_words": 8,
            "threads": 128,
            "num_ctas": 1,
            "writer_delay_step": 0,
        }
        with self.assertRaises(harness.LitmusCompileError):
            harness._compile_variant(fake_tl, object(), fake_kernels, cfg)


class OfflineJudgeTests(unittest.TestCase):
    def test_all_consistent_with_sensitivity_triggered_exits_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(
                bdir,
                stale_by_test={"lit_b11_l1_stress/sync_blocks_control": 17},
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
            self.assertEqual(report["batch_verdict"], "observed_consistent")
            self.assertTrue(report["ok"])
            self.assertFalse(report["candidate_reproduced"])
            self.assertTrue(report["sensitivity"]["sensitivity_demonstrated"])
            self.assertEqual(report["sensitivity"]["negative_control_verdict"], "observed_inconsistent")
            self.assertEqual(report["pairs"]["lit_b11_direct"]["verdict"], "observed_consistent")
            self.assertEqual(report["pairs"]["lit_b11_l1_stress"]["verdict"], "observed_consistent")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bdir), "--request-commit", REQ_COMMIT, "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["batch_verdict"], "observed_consistent")

            md = judge.render_markdown(report)
            self.assertIn("observed_consistent", md)
            self.assertIn("lit_b11_l1_stress/sync_blocks_control", md)

    def test_candidate_reproduction_reports_observed_inconsistent_and_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(
                bdir,
                stale_by_test={
                    "lit_b11_l1_stress/plain_exit": 5,
                    "lit_b11_l1_stress/sync_blocks_control": 42,
                },
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
            self.assertEqual(report["batch_verdict"], "observed_inconsistent")
            self.assertFalse(report["ok"])
            self.assertTrue(report["candidate_reproduced"])
            self.assertEqual(report["pairs"]["lit_b11_l1_stress"]["verdict"], "observed_inconsistent")
            self.assertEqual(report["pairs"]["lit_b11_direct"]["verdict"], "observed_consistent")

            stress_entry = next(e for e in report["tests"] if e["id"] == "lit_b11_l1_stress/plain_exit")
            self.assertEqual(stress_entry["verdict"], "observed_inconsistent")
            self.assertEqual(stress_entry["totals"]["stale_init_sentinel_cells"], 5)
            self.assertEqual(len(stress_entry["first_witnesses"]), 1)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = judge.main([str(bdir), "--request-commit", REQ_COMMIT])
            self.assertEqual(rc, 1)
            self.assertIn("Batch verdict: `observed_inconsistent`", buf.getvalue())

    def test_strong_control_stale_marks_unavailable_and_invalidates_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(
                bdir,
                stale_by_test={
                    "lit_b11_l1_stress/plain_exit": 10,
                    "lit_b11_l1_stress/acquire_exit_control": 1,
                },
            )
            report = judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
            self.assertEqual(report["batch_verdict"], "unavailable")
            self.assertFalse(report["ok"])
            self.assertFalse(report["candidate_reproduced"])
            self.assertEqual(report["pairs"]["lit_b11_l1_stress"]["verdict"], "unavailable")
            ctrl = next(e for e in report["tests"] if e["id"] == "lit_b11_l1_stress/acquire_exit_control")
            self.assertEqual(ctrl["verdict"], "unavailable")
            self.assertEqual(ctrl["detail"], "control_anomaly")
            self.assertTrue(ctrl["control_anomaly"])

    def test_protocol_errors_and_a8_failures_report_unavailable(self):
        cases = (
            ("other_mismatch", {"other_mismatch_by_test": {"lit_b11_direct/plain_exit": 1}}, "protocol_error"),
            ("warmup_mismatch", {"warmup_mismatch_by_test": {"lit_b11_direct/plain_exit": 2}}, "protocol_error"),
            ("anchor_mismatch", {"anchor_mismatch_by_test": {"lit_b11_direct/plain_exit": 1}}, "protocol_error"),
            ("bad_config", {"config_override_by_test": {"lit_b11_direct/plain_exit": [0] * 11}}, "protocol_error"),
            ("bad_topology", {"topology_override_by_test": {"lit_b11_direct/plain_exit": [0, 1, 1, 1, 0, 0]}}, "protocol_error"),
            ("a8_false", {"a8_override_by_test": {"lit_b11_direct/plain_exit": {"0->1": False}}}, "a8_failure"),
            ("non_ok_status", {"status_by_test": {"lit_b11_direct/plain_exit": "runtime_error"}}, "non_ok_status"),
            ("skipped_env", {"status_by_test": {"lit_b11_direct/plain_exit": "skipped_env"}}, "skipped_env"),
        )
        for name, kwargs, expected_detail in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                bdir = Path(tmp) / "bundle"
                _build_synthetic_bundle(bdir, **kwargs)
                report = judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
                entry = next(e for e in report["tests"] if e["id"] == "lit_b11_direct/plain_exit")
                self.assertEqual(entry["verdict"], "unavailable")
                self.assertEqual(entry["detail"], expected_detail)
                self.assertEqual(report["batch_verdict"], "unavailable")
                self.assertFalse(report["ok"])

    def test_corrupt_or_incomplete_bundle_raises_bundle_error_and_exits_2(self):
        # Missing DONE
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(bdir, write_done=False)
            with self.assertRaisesRegex(judge.BundleError, "DONE"):
                judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = judge.main([str(bdir), "--request-commit", REQ_COMMIT])
            self.assertEqual(rc, 2)

        # Wrong request_commit
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(bdir)
            with self.assertRaisesRegex(judge.BundleError, "request_commit"):
                judge.judge_bundle(HERE, bdir, request_commit="b" * 40)

        # Missing DL-03 platform record
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(bdir, drop_platform_for="lit_b11_direct/plain_exit")
            with self.assertRaisesRegex(judge.BundleError, "platform"):
                judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)

        # Wrong tilelang pin in env.json
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            _build_synthetic_bundle(
                bdir,
                env_overrides={
                    "versions": {
                        "torch": "2.6.0",
                        "tilelang": "0.1.7+cuda.git71e7145",
                    }
                },
            )
            with self.assertRaisesRegex(judge.BundleError, "batch.requires"):
                judge.judge_bundle(HERE, bdir, request_commit=REQ_COMMIT)


if __name__ == "__main__":
    unittest.main()
